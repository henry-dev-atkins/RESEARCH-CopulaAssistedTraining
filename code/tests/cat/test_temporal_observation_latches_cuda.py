"""Device tests for temporal observation failure boundaries."""

from __future__ import annotations

import pytest
import torch

from cat.estimators.base import _EstimatorRuntime
from cat.estimators.temporal_fill import (
    CumulativeMeanEstimator, EMAEstimator, LastExactEstimator, MaxLookbackMeanEstimator,
)
from cat.options import EstimatorOptions


pytestmark = pytest.mark.cuda
ESTIMATORS = (LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator)


def _make(estimator_type: type) -> object:
    """Allocate the real estimator and its selector-owned status."""
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    return estimator_type(4, options=EstimatorOptions(name=estimator_type.method_name),
                          runtime=_EstimatorRuntime(device=torch.device("cuda"), fatal_selector_status=status))


def _observe(estimator: object, count: int, step: int, value: float = 3.0) -> None:
    """Submit one compact observation, with poisoned unused entries."""
    indices = torch.tensor([0, 2, -99, -99], dtype=torch.int64, device="cuda")
    values = torch.tensor([value, value + 1, float("nan"), float("nan")], device="cuda")
    estimator.observe(indices, torch.tensor(count, dtype=torch.int64, device="cuda"), values, step=step)


def _state(estimator: object) -> dict[str, torch.Tensor]:
    """Copy committed state at the test's synchronisation boundary."""
    return dict(estimator.snapshot_state()["state"])


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
@pytest.mark.parametrize("latch", ["selector", "estimator", "both"])
@pytest.mark.parametrize("count", [-1, 5, 2])
def test_preset_failure_suppresses_full_observation(estimator_type: type, latch: str, count: int) -> None:
    """Preset latches prevent even invalid counts from touching committed state."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    before = _state(estimator)
    estimator.first_failed_step.fill_(1)
    if latch in ("selector", "both"):
        estimator.fatal_selector_status.fill_(7)
    if latch in ("estimator", "both"):
        estimator.fatal_estimator_status.fill_(8)
    _observe(estimator, count, 2, 99.0)
    _observe(estimator, 2, 3, 100.0)
    after = _state(estimator)
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert estimator.fatal_selector_status.item() == (7 if latch in ("selector", "both") else 0)
    assert estimator.fatal_estimator_status.item() == (8 if latch in ("estimator", "both") else 0)
    assert estimator.first_failed_step.item() == 1


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
@pytest.mark.parametrize("count", [-1, 5])
def test_invalid_count_latches_and_preserves_prefix(estimator_type: type, count: int) -> None:
    """Invalid counts record the first step and block later observations."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    before = _state(estimator)
    _observe(estimator, count, 1)
    _observe(estimator, 2, 2, 77.0)
    after = _state(estimator)
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert estimator.fatal_selector_status.item() == 0
    assert estimator.fatal_estimator_status.item() == 4
    assert estimator.first_failed_step.item() == 1


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
def test_zero_count_and_successful_compact_observation(estimator_type: type) -> None:
    """Valid compact observations update only selected coordinates."""
    estimator = _make(estimator_type)
    before = _state(estimator)
    _observe(estimator, 0, 0)
    assert all(torch.equal(before[key], value) for key, value in _state(estimator).items())
    _observe(estimator, 2, 1)
    state = _state(estimator)
    values = torch.tensor([3.0, 0.0, 4.0, 0.0])
    observed = torch.tensor([True, False, True, False])
    counts = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
    if estimator_type is LastExactEstimator:
        expected = {"last_value": values, "observed": observed}
    elif estimator_type is CumulativeMeanEstimator:
        expected = {"mean": values, "count": counts}
    elif estimator_type is EMAEstimator:
        expected = {"ema": values, "observed": observed}
    else:
        history = torch.zeros((4, 8), dtype=torch.float32)
        history[:, 0] = values
        expected = {"history": history, "running_sum": values,
                    "write_position": counts, "valid_count": counts}
    assert state.keys() == expected.keys()
    for key, value in state.items():
        assert torch.equal(value, expected[key]), key
    assert estimator.fatal_estimator_status.item() == 0


def test_cat_step_commit_reports_observation_failure(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed observation retains the previous real CAT and recorder prefix."""
    from types import SimpleNamespace

    from tests.cat.test_step import _step
    from cat.options import DistributionOptions, SelectorOptions
    from cat.step import build_cat_step
    from experiments.measurements import UnifiedMeasurements

    template = _step()
    recorder = UnifiedMeasurements(tmp_path, event_capacity=2,
                                   workload=SimpleNamespace(model=template._model))

    def exact_values(batch, prediction, loss, *, exact_out, **kwargs):
        del batch, prediction, loss, kwargs
        exact_out.fill_(2.0)

    step = build_cat_step(template._model, options=template._options,
                          selector=SelectorOptions(name="random", unit="flat_parameter"),
                          estimator=EstimatorOptions(name="last_exact"),
                          distribution=DistributionOptions(), loss_fn=template._loss_fn,
                          exact_values_fn=exact_values, recorder=recorder)
    recorder.bind_cat_capacity(step._selected_index_capacity(), energy_applicable=step._energy_applicable)

    def completed_prefix():
        report = dict(step.report())
        report["completed_global_step"] += 1
        return report

    recorder.bind_execution_report(completed_prefix)
    recorder.begin_trajectory()
    estimator = step._estimator
    batch = torch.ones(1, 2, device="cuda")
    step.step(batch, global_step=0)
    recorder.record_completed_work(step=0, examples=1, tokens=0)
    recorder.snapshot_boundary()
    before = _state(estimator)
    assert torch.equal(before["last_value"], torch.tensor([2.0, 2.0]))
    assert torch.equal(before["observed"], torch.tensor([True, True]))
    assert step.report()["completed_global_step"] == 0

    invalid_count = torch.tensor(3, dtype=torch.int64, device="cuda")
    real_observe = estimator.observe
    calls = []

    def inject_observation(indices, count, values, *, step):
        calls.append((indices, count, values, step))
        return real_observe(indices, invalid_count, values, step=step)

    monkeypatch.setattr(estimator, "observe", inject_observation)
    step.step(batch, global_step=1)
    recorder.record_completed_work(step=1, examples=1, tokens=0)
    recorder.end_trajectory(outcome="failed")

    assert len(calls) == 1
    assert calls[0][0] is step._geometry.active_indices
    assert calls[0][1] is step._geometry.active_count
    assert calls[0][2] is step._geometry.exact_values
    assert calls[0][3] == 1
    report = step.report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == 1
    assert report["estimator_error"] == 4
    assert estimator.first_failed_step.item() == 1
    assert completed_prefix()["completed_global_step"] == 1
    assert recorder._last_flushed_completed_step == 1
    assert set(recorder._flushed_step_rows) == {0}
    assert 1 not in recorder._step_outcomes
    after = _state(estimator)
    assert all(torch.equal(before[key], after[key]) for key in before)
    with pytest.raises(RuntimeError, match="failed CAT transaction"):
        step.snapshot_state()
