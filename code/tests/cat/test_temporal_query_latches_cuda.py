"""Device checks for guarded temporal query operations."""

from __future__ import annotations

import pytest
import torch

from tests.cat.test_temporal_observation_latches_cuda import ESTIMATORS, _make, _observe, _state
from cat.estimators.base import _EstimatorRuntime
from cat.options import EstimatorOptions

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
@pytest.mark.parametrize("latch", ["selector", "estimator", "both"])
def test_preset_latches_preserve_query_output(estimator_type: type, latch: str) -> None:
    """A pre-existing device failure prevents all query writes."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    before = _state(estimator)
    estimator.estimate_out.fill_(17)
    estimator.first_failed_step.fill_(1)
    if latch in ("selector", "both"):
        estimator.fatal_selector_status.fill_(7)
    if latch in ("estimator", "both"):
        estimator.fatal_estimator_status.fill_(8)
    indices = torch.tensor([0, 2, -99, -99], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    result = estimator.estimate(indices, count, indices, count, estimator.estimate_out, step=2)
    assert result.values is estimator.estimate_out
    assert result.values.tolist() == [17, 17, 17, 17]
    assert estimator.first_failed_step.item() == 1
    assert all(torch.equal(before[name], value) for name, value in _state(estimator).items())


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
@pytest.mark.parametrize("latch", ["selector", "estimator", "both"])
@pytest.mark.parametrize("active,dormant", [(-1, 2), (5, 2), (2, -1), (2, 5)])
def test_preset_latches_preserve_invalid_counts(
    estimator_type: type, latch: str, active: int, dormant: int,
) -> None:
    """Preset failures take precedence over invalid active or dormant counts."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    before = _state(estimator)
    estimator.estimate_out.fill_(17)
    estimator.first_failed_step.fill_(1)
    if latch in ("selector", "both"):
        estimator.fatal_selector_status.fill_(7)
    if latch in ("estimator", "both"):
        estimator.fatal_estimator_status.fill_(8)
    indices = torch.arange(4, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(active, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(dormant, dtype=torch.int64, device="cuda")
    result = estimator.estimate(indices, active_count, indices, dormant_count, estimator.estimate_out, step=2)
    assert result.values is estimator.estimate_out
    assert result.values.tolist() == [17, 17, 17, 17]
    assert estimator.fatal_selector_status.item() == (7 if latch in ("selector", "both") else 0)
    assert estimator.fatal_estimator_status.item() == (8 if latch in ("estimator", "both") else 0)
    assert estimator.first_failed_step.item() == 1
    assert all(torch.equal(before[name], value) for name, value in _state(estimator).items())


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
def test_full_count_returns_observed_and_unobserved_values(estimator_type: type) -> None:
    """A full-domain query reads committed values and leaves all state unchanged."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    _observe(estimator, 2, 1)
    before = _state(estimator)
    estimator.estimate_out.fill_(17)
    indices = torch.arange(4, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    result = estimator.estimate(indices, active_count, indices, dormant_count, estimator.estimate_out, step=2)
    assert result.values is estimator.estimate_out
    assert result.values.tolist() == pytest.approx([3, 0, 4, 0])
    assert estimator.fatal_selector_status.item() == 0
    assert estimator.fatal_estimator_status.item() == 0
    assert estimator.first_failed_step.item() == -1
    assert all(torch.equal(before[name], value) for name, value in _state(estimator).items())


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
@pytest.mark.parametrize("active,dormant,index", [(-1, 2, 0), (5, 2, 0), (2, -1, 0), (2, 5, 0), (2, 2, -1), (2, 2, 4)])
def test_invalid_query_preserves_output_and_records_first_failure(
    estimator_type: type, active: int, dormant: int, index: int,
) -> None:
    """Invalid counted query inputs latch code four before output changes."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    before = _state(estimator)
    estimator.estimate_out.fill_(17)
    indices = torch.tensor([0, index, -99, -99], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(active, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(dormant, dtype=torch.int64, device="cuda")
    estimator.estimate(indices, active_count, indices, dormant_count, estimator.estimate_out, step=3)
    estimator.estimate(indices, active_count, indices, dormant_count, estimator.estimate_out, step=4)
    assert estimator.estimate_out.tolist() == [17, 17, 17, 17]
    assert estimator.fatal_estimator_status.item() == 4
    assert estimator.first_failed_step.item() == 3
    assert all(torch.equal(before[name], value) for name, value in _state(estimator).items())


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
def test_query_returns_counted_values_and_preserves_suffix(estimator_type: type) -> None:
    """Only the selected prefix is written and unobserved coordinates yield zero."""
    estimator = _make(estimator_type)
    _observe(estimator, 2, 0)
    estimator.estimate_out.fill_(17)
    indices = torch.tensor([2, 1, -99, -99], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    result = estimator.estimate(indices, active_count, indices, dormant_count, estimator.estimate_out, step=1)
    assert result.values is estimator.estimate_out
    assert result.values.tolist() == [4, 0, 17, 17]
    dormant_count.zero_()
    estimator.estimate(indices, active_count, indices, dormant_count, estimator.estimate_out, step=2)
    assert result.values.tolist() == [4, 0, 17, 17]


@pytest.mark.parametrize("estimator_type", ESTIMATORS)
def test_late_invalid_index_cannot_partially_write(estimator_type: type) -> None:
    """A late invalid coordinate is rejected before any block writes."""
    estimator = estimator_type(300, options=EstimatorOptions(name=estimator_type.method_name),
                               runtime=_EstimatorRuntime(device=torch.device("cuda")))
    indices = torch.arange(300, dtype=torch.int64, device="cuda")
    indices[299] = 300
    count = torch.tensor(300, dtype=torch.int64, device="cuda")
    estimator.estimate_out.fill_(17)
    estimator.estimate(indices, count, indices, count, estimator.estimate_out, step=5)
    assert torch.all(estimator.estimate_out == 17).item()
    assert estimator.fatal_estimator_status.item() == 4
    assert estimator.first_failed_step.item() == 5


def test_cat_step_failed_query_retains_previous_prefix(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real failed query suppresses observation and confirmed-step commit."""
    from types import SimpleNamespace
    from cat.options import DistributionOptions, SelectorOptions
    from cat.step import build_cat_step
    from experiments.measurements import UnifiedMeasurements
    from tests.cat.test_step import _step

    template = _step(active_count=1)
    recorder = UnifiedMeasurements(tmp_path, event_capacity=2, workload=SimpleNamespace(model=template._model))

    def exact_values(batch, prediction, loss, *, exact_out, **kwargs):
        del batch, prediction, loss, kwargs
        exact_out.fill_(2)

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
    batch = torch.ones(1, 2, device="cuda")
    step.step(batch, global_step=0)
    recorder.record_completed_work(step=0, examples=1, tokens=0)
    recorder.snapshot_boundary()
    estimator = step._estimator
    before = _state(estimator)
    invalid = torch.tensor(3, dtype=torch.int64, device="cuda")
    original = estimator.estimate

    def inject(active, active_count, dormant, dormant_count, exact, *, step):
        return original(active, invalid, dormant, dormant_count, exact, step=step)

    monkeypatch.setattr(estimator, "estimate", inject)
    step.step(batch, global_step=1)
    recorder.record_completed_work(step=1, examples=1, tokens=0)
    recorder.end_trajectory(outcome="failed")
    report = step.report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == 1
    assert report["estimator_error"] == 4
    assert estimator.first_failed_step.item() == 1
    assert recorder._last_flushed_completed_step == 1
    assert set(recorder._flushed_step_rows) == {0}
    assert all(torch.equal(before[name], value) for name, value in _state(estimator).items())
