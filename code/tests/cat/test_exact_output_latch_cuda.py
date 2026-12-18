"""Device contracts for CAT exact-output initialisation and validation."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.step import CATStep, _build_configured_optimiser
from experiments.measurements import UnifiedMeasurements
from tests.cat.test_step import _step


pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def load_native() -> None:
    """Load the extension built from the current native source."""
    ensure_lowrank_extension_loaded()


@pytest.mark.parametrize("selector,estimator", [(0, 0), (7, 0), (0, 9), (7, 9)])
def test_initialisation_preserves_latched_bytes(selector: int, estimator: int) -> None:
    """A clear pair fills all values and either fatal latch preserves every byte."""
    values = torch.tensor([1.0, -2.0, 3.0], device="cuda")
    before = values.view(torch.uint8).clone()
    selector_status = torch.tensor(selector, dtype=torch.int32, device="cuda")
    estimator_status = torch.tensor(estimator, dtype=torch.int32, device="cuda")
    torch.ops.CAT.prepare_exact_output_out(values, selector_status, estimator_status)
    if selector or estimator:
        assert torch.equal(values.view(torch.uint8), before)
    else:
        assert torch.isnan(values).all().item()
    assert selector_status.item() == selector
    assert estimator_status.item() == estimator


@pytest.mark.parametrize("which", ["selector", "estimator"])
def test_earlier_device_failure_blocks_initialisation(which: str) -> None:
    """A same-stream device failure precedes the fill without a host status read."""
    values = torch.tensor([1.0, 2.0, 3.0], device="cuda")
    before = values.view(torch.uint8).clone()
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    if which == "selector":
        invalid_count = torch.tensor(-1, dtype=torch.int64, device="cuda")
        torch.ops.CAT.validate_exact_values_out(values, invalid_count, selector, estimator)
    else:
        source = torch.zeros(3, device="cuda")
        observed = torch.zeros(3, dtype=torch.bool, device="cuda")
        indices = torch.arange(3, device="cuda")
        invalid_count = torch.tensor(-1, dtype=torch.int64, device="cuda")
        valid_count = torch.tensor(1, dtype=torch.int64, device="cuda")
        scratch = torch.empty_like(values)
        failed = torch.full((), -1, dtype=torch.int64, device="cuda")
        torch.ops.CAT.last_exact_query_compact_out(
            source, observed, invalid_count, indices, valid_count, scratch,
            selector, estimator, failed, 1)
    torch.ops.CAT.prepare_exact_output_out(values, selector, estimator)
    assert torch.equal(values.view(torch.uint8), before)
    assert selector.item() == (8 if which == "selector" else 0)
    assert estimator.item() == (4 if which == "estimator" else 0)


@pytest.mark.parametrize("count,unwritten", [(2, False), (2, True), (0, False)])
def test_counted_validation_after_initialisation(count: int, unwritten: bool) -> None:
    """The validator detects unwritten active values and ignores a poisoned suffix."""
    values = torch.full((4,), 5.0, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    indices = torch.tensor([1, 3, -99, -99], device="cuda")
    active_count = torch.tensor(count, dtype=torch.int64, device="cuda")

    def acquire(*args, exact_out, active_indices, active_count, **kwargs):
        del args, active_indices, active_count, kwargs
        if count:
            exact_out[0] = 11.0
            if not unwritten:
                exact_out[1] = 13.0

    step = SimpleNamespace(_geometry=SimpleNamespace(exact_values=values),
                           _selector=SimpleNamespace(fatal_selector_status=selector),
                           _estimator=SimpleNamespace(fatal_estimator_status=estimator),
                           _exact_values_fn=acquire, _recorder=None)
    CATStep._call_exact(step, None, None, None, indices, active_count, 0)
    torch.ops.CAT.validate_exact_values_out(values, active_count, selector, estimator)
    assert selector.item() == (8 if unwritten else 0)
    assert estimator.item() == 0
    assert torch.isnan(values[2:]).all().item()


@pytest.mark.parametrize("case", ["dtype", "device", "stride", "overlap"])
def test_initialisation_rejects_invalid_operands(case: str) -> None:
    """Reject invalid output or status storage before a device write."""
    values = torch.ones(4, device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    if case == "dtype":
        values = values.double()
    elif case == "device":
        selector = selector.cpu()
    elif case == "stride":
        values = torch.ones(8, device="cuda")[::2]
    else:
        selector = values[:1].view(torch.int32).reshape(())
    before = values.clone()
    with pytest.raises(RuntimeError):
        torch.ops.CAT.prepare_exact_output_out(values, selector, estimator)
    assert torch.equal(values, before)


def test_unwritten_value_fails_before_scientific_commit() -> None:
    """An unwritten active value sets status eight before the first update."""
    step = _step(dimension=4, active_count=2, estimator_name="last_exact")
    before_model = [p.detach().clone() for _, p in step._geometry.parameters]
    before_values = step._estimator.last_value.clone()
    before_observed = step._estimator.observed.clone()

    def acquire(*args, exact_out, **kwargs):
        del args, kwargs
        exact_out[0] = 2.0

    step._exact_values_fn = acquire
    step.step(torch.ones(1, 4, device="cuda"), global_step=0)
    report = step.report()
    assert report["runtime_error"] == 8
    assert report["first_failed_step"] == 0
    assert report["completed_global_step"] == -1
    assert all(torch.equal(p, before) for (_, p), before in zip(step._geometry.parameters, before_model))
    assert torch.equal(step._estimator.last_value, before_values)
    assert torch.equal(step._estimator.observed, before_observed)


@pytest.mark.parametrize("which", ["selector", "estimator"])
def test_transaction_retains_prefix_after_earlier_failure(which: str, tmp_path) -> None:
    """A guarded producer leaves the exact output and scientific state unchanged."""
    step = _step(dimension=4, active_count=2, estimator_name="last_exact")
    options = replace(step._options, optimizer=replace(step._options.optimizer, rule="momentum", momentum=0.9))
    step._optimiser = _build_configured_optimiser(
        step._model, options, step._geometry, step._selector.fatal_selector_status,
                                  step._estimator.fatal_estimator_status)
    recorder = UnifiedMeasurements(tmp_path, event_capacity=3, workload=SimpleNamespace(model=step._model))
    step._recorder = recorder
    recorder.bind_cat_capacity(step._selected_index_capacity(), energy_applicable=step._energy_applicable)

    def completed_prefix():
        report = dict(step.report())
        report["completed_global_step"] += 1
        return report

    recorder.bind_execution_report(completed_prefix)
    recorder.begin_trajectory()
    source = torch.tensor([1., 2., 3., 4.], device="cuda")
    observed = torch.ones(4, dtype=torch.bool, device="cuda")
    zero = torch.zeros((), dtype=torch.int64, device="cuda")
    initial_count = torch.full((), 2, dtype=torch.int64, device="cuda")
    query_failed = torch.full((), -1, dtype=torch.int64, device="cuda")
    selector = step._selector.fatal_selector_status
    estimator = step._estimator.fatal_estimator_status

    def acquire(*args, active_indices, active_count, exact_out, global_step, **kwargs):
        del args, kwargs
        torch.ops.CAT.last_exact_query_compact_out(
            source, observed, initial_count, active_indices, active_count, exact_out,
            selector, estimator, query_failed, global_step)

    step._exact_values_fn = acquire
    batch = torch.ones(1, 4, device="cuda")
    step.step(batch, global_step=0)
    recorder.record_completed_work(step=0, examples=1, tokens=0)
    recorder.snapshot_boundary()
    before_values = step._geometry.exact_values.view(torch.uint8).clone()
    before_model = [p.detach().clone() for _, p in step._geometry.parameters]
    before_state = [step._estimator.last_value.clone(), step._estimator.observed.clone()]
    before_momentum = [value.clone() for value in step._optimiser.momentum_buffers]
    assert len(before_momentum) > 0
    invalid = torch.tensor(-1, dtype=torch.int64, device="cuda")
    if which == "selector":
        torch.ops.CAT.validate_exact_values_out(step._geometry.exact_values, invalid, selector, estimator)
    else:
        scratch = torch.empty_like(source)
        indices = torch.arange(4, device="cuda")
        torch.ops.CAT.last_exact_query_compact_out(
            source, observed, invalid, indices, zero, scratch, selector, estimator, query_failed, 1)
    step.step(batch, global_step=1)
    torch.cuda.current_stream().synchronize()
    recorder.end_trajectory(outcome="failed")
    report = step.report()
    assert report["completed_global_step"] == 0
    assert report["first_failed_step"] == 1
    assert report["runtime_error"] == (8 if which == "selector" else None)
    assert report["estimator_error"] == (4 if which == "estimator" else None)
    assert torch.equal(step._geometry.exact_values.view(torch.uint8), before_values)
    assert all(torch.equal(p, before) for (_, p), before in zip(step._geometry.parameters, before_model))
    assert torch.equal(step._estimator.last_value, before_state[0])
    assert torch.equal(step._estimator.observed, before_state[1])
    assert all(torch.equal(value, before) for value, before in zip(step._optimiser.momentum_buffers, before_momentum))
    assert set(recorder._flushed_step_rows) == {0}
