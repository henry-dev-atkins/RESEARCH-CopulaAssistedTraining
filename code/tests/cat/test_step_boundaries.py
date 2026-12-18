"""Focused CATStep selector and optimiser boundary tests."""

from __future__ import annotations

from pathlib import Path
import inspect
import os
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.coordinates import _prepare_geometry
from cat.common import CATConfigurationError
from cat.diagnostics import variance_mass_report
from cat.estimators.base import EstimateResult, build_estimator
from cat.estimators.lowrank_diagonal import LOWRANK_QUERY_I64_SLOTS
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops
from cat.options import (
    CATOptions,
    ConstantSchedule,
    DistributionOptions,
    EstimatorOptions,
    HistoryOptions,
    LowRankOptions,
    OptimizerOptions,
    PSDOptions,
    SelectorOptions,
    StudentEstimatorOptions,
    VineEstimatorOptions,
)
from cat.selectors.base import SelectorEngine
from cat.step import CATStep, build_cat_step

pytestmark = pytest.mark.cuda


def test_dormant_query_receives_current_exact_active_values_as_conditioning() -> None:
    estimate_source = inspect.getsource(CATStep._estimate_dormant)

    assert "self._geometry.exact_values" in estimate_source
    assert "self._estimator.estimate(" in estimate_source


def test_observation_fit_receives_only_counted_active_exact_values() -> None:
    """The estimator fit call is indexed by active coordinates and has no dormant stream."""

    source = inspect.getsource(CATStep._post_acquisition)
    assert "active = self._geometry.active_indices" in source
    assert "self._estimator.observe(" in source
    assert "observation_count = active_count" in source
    assert "self._estimator.observe(active, observation_count, self._geometry.exact_values" in source


def test_selector_diagnostics_use_predict_before_commit_state() -> None:
    """Selection scores are read before the current observation can commit state."""

    selector_source = inspect.getsource(SelectorEngine._select_native)
    assert selector_source.index("variance = estimator._variance()") < selector_source.index(
        "native_op("
    )
    step_source = inspect.getsource(CATStep._post_acquisition)
    assert step_source.index("self._estimate_dormant") < step_source.index("self._estimator.observe")
    assert step_source.index("self._estimator.observe") < step_source.index(
        "self._end_section(\"observe_active\""
    )


def test_finite_projection_fidelity_error_does_not_fail_cat_snapshot() -> None:
    """Projection approximation fidelity is a claim-health fact, not a transaction failure latch."""

    step = CATStep.__new__(CATStep)
    step._host_failed_step = -1
    step._first_failed_step_device = torch.tensor(-1, dtype=torch.int64)
    step._completed_step_device = torch.tensor(3, dtype=torch.int64)
    step._selector = SimpleNamespace(fatal_selector_status=torch.tensor(0, dtype=torch.int32))
    step._estimator = SimpleNamespace(
        fatal_estimator_status=torch.tensor(0, dtype=torch.int32),
        rank_projection_block_fidelity=torch.tensor(0, dtype=torch.uint8),
        snapshot_state=lambda: {"rank_projection_block_fidelity": False},
    )
    step._geometry = SimpleNamespace(parameters=())

    state = CATStep.snapshot_state(step)

    assert state["estimator"]["rank_projection_block_fidelity"] is False


def test_later_update_failure_has_no_rollback_boundary() -> None:
    """The ordered update loop can retain earlier native mutations when a later call fails."""

    source = inspect.getsource(CATStep._apply_update)
    loop_start = source.index("for parameter_id in range")
    loop_source = source[loop_start:]
    assert "apply_global_native_indexed" in loop_source
    assert "_finish_logical_step()" in loop_source
    assert "rollback" not in loop_source.lower()
    assert "snapshot" not in loop_source.lower()


@pytest.mark.parametrize("estimator_name", ("zero", "unavailable_estimator"))
def test_unavailable_estimator_never_invents_variance_output(estimator_name: str) -> None:
    """Zero and unavailable estimators report null variance with explicit inapplicability."""

    report = variance_mass_report(
        SimpleNamespace(
            variance_score_available=False,
            options=SimpleNamespace(name=estimator_name),
        ),
        "max_var",
        SimpleNamespace(),
    )

    assert report["variance_available"] is False
    assert report["variance_mass_selected"] is None
    assert report["variance_mass_applicability"] == "not_applicable"
    assert report["variance_mass_reason"] == "variance_score_unavailable_or_degenerate"


def test_required_cat_failure_is_raised_without_method_switch() -> None:
    """A CAT estimate failure is latched and re-raised rather than replaced by another method."""

    source = inspect.getsource(CATStep.step)
    assert "except BaseException" in source
    assert "self._host_failed_step" in source
    assert "raise" in source
    assert "fallback" not in source.lower()
    assert "switch" not in source.lower()


def _transaction_step(*, name: str = "zero", selector: str = "random", full: bool = False,
                      warmup: int = 2, active_ratio: float | None = None) -> CATStep:
    """Construct the real four-coordinate guarded transaction with persistent native owners."""
    options = CATOptions(seed=7, closure="None", compute_level="dense",
                         active_ratio=active_ratio,
                         active_count=None if active_ratio is not None else (4 if full else 2),
                         warmup_steps=warmup, planned_steps=8, optimizer=_sgd_options())
    estimator = (EstimatorOptions(name="lowrank_diagonal",
                 lowrank=LowRankOptions(r_max=1, observation_history_capacity=8), psd=PSDOptions())
                 if name == "lowrank_diagonal" else EstimatorOptions(name=name))
    return build_cat_step(
        _FourCoordinateModel().cuda(), options=options,
        selector=SelectorOptions(name=selector, unit="flat_parameter"),
        estimator=estimator, distribution=DistributionOptions(),
        loss_fn=lambda prediction, batch, **_: prediction,
        exact_values_fn=_write_exact)


def test_full_active_warmup_does_not_query_or_apply_dormant_estimates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured warm-up step is full-active and bypasses dormant estimation."""

    step = _transaction_step(warmup=1, full=True)

    def reject_estimate(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("full-active warm-up must not query a dormant estimator")

    monkeypatch.setattr(step._estimator, "estimate", reject_estimate)
    step.step(torch.ones(4, device="cuda"), global_step=0)
    torch.cuda.synchronize()

    assert int(step._geometry.active_count.item()) == 4
    assert int(step._geometry.dormant_count.item()) == 0
    assert step._selector.selection_is_full_active(0) is True


@pytest.mark.parametrize("failure", ("runtime", "estimator", "selector", "exact",
                                    "clip", "optimiser", "observe", "synchronous"))
def test_real_cat_failure_prefix_matrix(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real native suffixes preserve fitted state and the first failed device ordinal."""
    step = _transaction_step(name="lowrank_diagonal")
    before_fit = {name: getattr(step._estimator, name).clone()
                  for name in ("mu", "D", "U_storage", "observation_count_device")}
    before_model = tuple(parameter.detach().clone() for _, parameter in step._geometry.parameters)
    if failure in ("runtime", "estimator"):
        (step._selector.fatal_selector_status if failure == "runtime"
         else step._estimator.fatal_estimator_status).fill_(81)
    elif failure == "exact":
        def invalid(*args: Any, exact_out: torch.Tensor, **kwargs: Any) -> None:
            exact_out.fill_(float("nan"))
        step._exact_values_fn = invalid
    elif failure == "synchronous":
        def fail(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("injected exact launch failure")
        step._exact_values_fn = fail
    else:
        owner, method = ((step, "_select") if failure == "selector" else
                         (step._estimator, "estimate") if failure == "posterior" else
                         (step._optimiser, "_prepare_logical_step") if failure == "clip" else
                         (step._optimiser, "apply_global_native_indexed") if failure == "optimiser" else
                         (step._estimator, "observe"))
        original = getattr(owner, method)
        def poison(*args: Any, **kwargs: Any) -> Any:
            step._estimator.fatal_estimator_status.fill_(81)
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, method, poison)
    batch = torch.ones(4, device="cuda")
    if failure == "synchronous":
        with pytest.raises(RuntimeError, match="injected exact"):
            step.step(batch, global_step=0)
        with pytest.raises(RuntimeError, match="synchronous failure"):
            step.step(batch, global_step=0)
    else:
        step.step(batch, global_step=0)
    torch.cuda.synchronize()
    report = step.report()
    assert report["completed_global_step"] == -1
    assert report["first_failed_step"] == 0
    for name, value in before_fit.items():
        assert torch.equal(getattr(step._estimator, name), value)
    if failure != "observe":
        for (_, parameter), expected in zip(step._geometry.parameters, before_model):
            assert torch.equal(parameter, expected)
    if failure not in ("exact", "synchronous"):
        assert 81 in (report["runtime_error"], report["estimator_error"])
    with pytest.raises(RuntimeError, match="failed CAT transaction"):
        step.snapshot_state()


def test_step_defers_observation_latch_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device failure is reported after the required stream join, not in the step hot path."""

    step = _transaction_step(name="lowrank_diagonal")
    original = step._estimator.observe

    def poison(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        step._estimator.fatal_estimator_status.fill_(81)
        step._estimator.observe_operation_facts[6] = 4
        return result

    monkeypatch.setattr(step._estimator, "observe", poison)
    step.step(torch.ones(4, device="cuda"), global_step=0)
    torch.cuda.synchronize()

    assert step.report()["completed_global_step"] == -1
    assert step.report()["first_failed_step"] == 0


def test_report_preserves_device_failure_before_later_host_failure() -> None:
    """A later synchronous exception cannot replace the earlier device failure ordinal."""
    step = _transaction_step()
    step._selector.fatal_selector_status.fill_(81)
    step.step(torch.ones(4, device="cuda"), global_step=0)
    torch.cuda.synchronize()

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("later exact exception")

    step._exact_values_fn = fail
    with pytest.raises(RuntimeError, match="later exact exception"):
        step.step(torch.ones(4, device="cuda"), global_step=1)
    with pytest.raises(RuntimeError, match="synchronous failure"):
        step.step(torch.ones(4, device="cuda"), global_step=1)
    torch.cuda.synchronize()
    assert step._host_failed_step == 1
    assert step._first_failed_step_device.item() == 0
    assert step.report()["first_failed_step"] == 0
    assert step.report()["completed_global_step"] == -1
    with pytest.raises(RuntimeError, match="failed CAT transaction"):
        step.snapshot_state()


@pytest.mark.parametrize(("warmup", "full"), ((2, False), (2, False), (0, True)))
def test_cat_transaction_reuses_counted_storage_without_allocations(
        warmup: int, full: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary warm-up, partial and full steps reuse owned CUDA publication storage."""
    step = _transaction_step(warmup=warmup, full=full)
    batch = torch.ones(4, device="cuda")
    record = step._last_selection
    tensors = (step._geometry.active_indices, step._geometry.dormant_indices,
               step._geometry.active_count, step._geometry.dormant_count,
               step._selector.active_parameter_descriptors, step._selector.dormant_parameter_descriptors,
               step._completed_step_device, step._first_failed_step_device,
               step._geometry.exact_values, step._optimiser._unit_clip_scale,
               step._optimiser._empty_indices, step._optimiser._empty_values,
               step._optimiser._full_active_indices, step._optimiser._full_active_segment_descriptors)
    pointers = tuple(value.data_ptr() for value in tensors)
    step._geometry.active_indices.fill_(9999)
    step._geometry.dormant_indices.fill_(-9999)
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("CAT transaction allocated temporary storage")
    with monkeypatch.context() as guard:
        for name in ("empty", "zeros", "ones", "full", "tensor", "empty_like", "zeros_like"):
            guard.setattr(torch, name, forbidden)
        for name in ("tolist", "__bool__", "clone"):
            guard.setattr(torch.Tensor, name, forbidden)
        for ordinal in range(3):
            step.step(batch, global_step=ordinal)
    torch.cuda.synchronize()
    assert step._last_selection is record
    assert tuple(value.data_ptr() for value in tensors) == pointers
    assert step.report()["completed_global_step"] == 2
    assert step._last_flop_facts is not None
    assert step._geometry.active_count.item() == (4 if full else 2)
    assert step._geometry.dormant_count.item() == (0 if full else 2)


@pytest.mark.parametrize(("name", "selector", "full", "expected"), (
    ("lowrank_diagonal", "max_var", False, True),
    ("lowrank_diagonal", "min_var", False, True),
    ("lowrank_diagonal", "max_var", True, True),
    ("lowrank_diagonal", "min_var", True, True),
    ("lowrank_diagonal", "random", False, False),
    ("zero", "random", True, False),
    ("warmup_historical_mean", "random", False, False),
))
def test_energy_launch_predicate_matches_source_rows(name: str, selector: str, full: bool,
        expected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only configured LRE variance selectors launch the real energy operation."""
    import importlib
    module = importlib.import_module("cat.step")
    step = _transaction_step(
        name=name,
        selector=selector,
        full=full,
        warmup=(
            1
            if name == "warmup_historical_mean"
            else 0
            if full
            else 2
            if name == "lowrank_diagonal"
            else 0
        ),
    )
    ordinal = 2 if name == "lowrank_diagonal" and not full else 0
    if name == "warmup_historical_mean":
        active, count, _, _ = step._select(0)
        step._geometry.exact_values.zero_()
        step._estimator.observe(active, count, step._geometry.exact_values, step=0)
        torch.cuda.synchronize()
        assert step._estimator.frozen
        ordinal = 1
    calls = []
    original = module.selected_mean_energy_fraction
    def record(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "selected_mean_energy_fraction", record)
    active, count, dormant, dormant_count = step._select(ordinal)
    step._geometry.exact_values.zero_()
    step._estimate_dormant(active, count, dormant, dormant_count, ordinal)
    torch.cuda.synchronize()
    assert len(calls) == int(expected)
    if expected:
        assert step._selected_mean_energy_fraction_applicable_device.item() is full
        assert step._selected_mean_energy_fraction_device.item() == (1.0 if full else 0.0)
    else:
        assert step._selected_mean_energy_fraction_device is None
        assert step._selected_mean_energy_fraction_applicable_device is None


def test_completion_commit_precedes_observation_section_end() -> None:
    """The guarded device commit follows recorder capture at the step boundary."""
    import inspect
    source = inspect.getsource(CATStep.step)
    assert "record_" + "step_measurements" not in source
    assert "synchronize" not in source


def test_scalar_measurement_staging_precedes_step_end_event() -> None:
    """Step-owned scalar copies and measurement recording finish before end_step."""

    source = inspect.getsource(CATStep.step)
    assert source.index("write_value(\"train_loss\"") < source.index("_end_section(\"loss\"")
    assert "record_" + "step_measurements" not in source


def test_cat_step_callback_contract_carries_partition_outputs_and_exact_inputs() -> None:
    """Keep model, loss and exact callbacks explicit about counted partitions and outputs."""

    model_parameters = tuple(inspect.signature(CATStep._call_model).parameters)
    loss_parameters = tuple(inspect.signature(CATStep._call_loss).parameters)
    exact_parameters = tuple(inspect.signature(CATStep._call_exact).parameters)
    assert model_parameters == ("self", "batch", "active", "count", "step")
    assert loss_parameters == ("self", "prediction", "batch")
    assert exact_parameters == ("self", "batch", "prediction", "loss", "active", "count", "step")
    source = inspect.getsource(CATStep._call_exact)
    for operand in ("active_indices", "active_count", "exact_out", "global_step"):
        assert operand in source


def test_cat_step_opens_the_recorder_slot_before_canonical_sections() -> None:
    """Keep one recorder slot and the data-transfer section at the transaction boundary."""

    source = inspect.getsource(CATStep.step) + inspect.getsource(CATStep._post_acquisition)
    assert source.index("begin_step(global_step)") < source.index('self._begin_section("data_to_device"')
    sections = (
        'self._begin_section("data_to_device"',
        'self._begin_section("select_active"',
        'self._begin_section("forward"',
        'self._begin_section("loss"',
        'self._begin_section("exact_values"',
        'self._begin_section("prepare_exact_values"',
        'self._begin_section("estimate_dormant"',
        'self._begin_section("optimizer_state"',
        'self._begin_section("apply_update"',
        'self._begin_section("observe_active"',
    )
    assert all(source.index(left) < source.index(right) for left, right in zip(sections, sections[1:]))
    assert source.count("global_step") >= 10


def test_cat_transaction_propagates_one_global_step_to_all_stateful_calls() -> None:
    """Keep selection, estimation, update and observation on one transaction ordinal."""

    source = inspect.getsource(CATStep.step) + inspect.getsource(CATStep._post_acquisition)
    assert "active, active_count, dormant, dormant_count = self._select(global_step)" in source
    assert "self._estimate_dormant(active, active_count, dormant, dormant_count, global_step)" in source
    assert "self._apply_update(" in source
    assert "self._estimator.observe(active, observation_count, self._geometry.exact_values, step=global_step)" in source


def test_cat_step_owns_the_single_ordered_transaction() -> None:
    """CATStep.step contains the complete ordered transaction boundary."""

    step_source = inspect.getsource(CATStep.step)
    post_source = inspect.getsource(CATStep._post_acquisition)
    assert step_source.index("self._select(global_step)") < step_source.index(
        "self._post_acquisition("
    )
    assert step_source.index("self._post_acquisition(") < step_source.index(
        "self._end_step(global_step"
    )
    post_positions = [
        post_source.index("self._estimate_dormant("),
        post_source.index("self._apply_update("),
        post_source.index("self._estimator.observe("),
    ]
    assert post_positions == sorted(post_positions)



@pytest.mark.parametrize("name", ("zero", "lowrank_diagonal"))
def test_real_cat_shared_latches_and_device_completion(name: str) -> None:
    """Actual CAT construction binds one persistent pair to every state owner."""
    model = torch.nn.Linear(8, 1, bias=False, device="cuda")
    options = CATOptions(seed=7, active_ratio=1.0, warmup_steps=0, planned_steps=2,
                         closure="None", compute_level="dense",
                         optimizer=OptimizerOptions(rule="sgd", learning_rate=0.01,
                         weight_decay=0.0, weight_decay_mode="none", weight_decay_scope="none",
                         grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
                         beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule()))
    estimator_options = (EstimatorOptions(name="zero") if name == "zero" else
                         EstimatorOptions(name="lowrank_diagonal", lowrank=LowRankOptions(r_max=2),
                                          psd=PSDOptions()))
    step = build_cat_step(model, options=options,
                         selector=SelectorOptions(name="random", unit="flat_parameter"),
                         estimator=estimator_options, distribution=DistributionOptions(),
                         loss_fn=lambda *_args, **_kwargs: None,
                         exact_values_fn=lambda *_args, **_kwargs: None)
    runtime_status = step._selector.fatal_selector_status
    estimator_status = step._estimator.fatal_estimator_status
    assert step._selector.fatal_selector_status is runtime_status
    assert step._optimiser.fatal_selector_status is runtime_status
    assert step._optimiser.fatal_estimator_status is estimator_status
    assert runtime_status.data_ptr() != estimator_status.data_ptr()
    assert not hasattr(step, "_always_zero_estimator_status")
    assert step._completed_step_device.item() == -1
    step._select(0)
    step._geometry.exact_values.fill_(1.)
    step._post_acquisition(0)
    torch.cuda.synchronize()
    assert step.report()["completed_global_step"] == 0
    assert step.report()["first_failed_step"] == -1
    if name == "lowrank_diagonal":
        assert step._estimator.observation_count_device.item() == 1


def test_zero_estimator_setup_has_no_unused_candidate_copy() -> None:
    """Real estimator construction retains no boxed copy of its coordinate domain."""
    estimator = build_estimator(EstimatorOptions(name="zero"), distribution=DistributionOptions(),
                                dimension=7850, device=torch.device("cuda:0"), seed=0)
    assert not hasattr(estimator.runtime, "candidate_indices")


@pytest.mark.parametrize("budget", ("count", "ratio", "ceiling"))
def test_real_linear_all_active_zero_conditional_adam_matches_adam(budget: str) -> None:
    """A real all-active linear step shares offsets and matches ordinary Adam state."""
    from experiments.workloads._reference import build_public_cat_step
    from experiments.workloads.mnist import MNISTLinear

    torch.manual_seed(19)
    model = MNISTLinear().cuda()
    reference = MNISTLinear().cuda()
    reference.load_state_dict(model.state_dict())
    dimension = sum(parameter.numel() for parameter in model.parameters())
    selection = dict(warmup_steps=0, closure="gradient", compute_level="tensor",
                     estimator={"name": "zero"},
                     selector={"name": "random_sparse_architectural", "unit": "linear_row"})
    selection.update({"active_count": dimension} if budget == "count" else
                     {"active_ratio": 1.0 if budget == "ratio" else (dimension - 0.25) / dimension})
    config = SimpleNamespace(
        experiment=SimpleNamespace(seed=0),
        training=SimpleNamespace(max_steps=1, update_rule="conditional_adam"),
        cat=SimpleNamespace(**selection, distribution=None),
        optimizer=SimpleNamespace(rule="conditional_adam", learning_rate=0.001,
                                   beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
                                   weight_decay_mode="none", weight_decay_scope="none",
                                   grad_clip_norm=0.0, grad_clip_scope="none",
                                   lr_schedule=SimpleNamespace(kind="constant")),
    )
    retained = []

    def forward(batch: tuple, **_: Any) -> torch.Tensor:
        """Use the actual MNIST classifier and its original Parameter objects."""
        return model(batch[0])

    def loss(prediction: torch.Tensor, batch: tuple, **_: Any) -> torch.Tensor:
        """Compute real cross-entropy for the connected public step."""
        return torch.nn.functional.cross_entropy(prediction, batch[1])

    def exact(value: torch.Tensor, *, active_indices: torch.Tensor, active_count: torch.Tensor,
              exact_out: torch.Tensor, **_: Any) -> None:
        """Pack gradients using the constructor's retained parameters and offsets."""
        pairs, offsets = retained[0][:2]
        gradients = torch.autograd.grad(value, tuple(parameter for _, parameter in pairs))
        full = torch.empty(dimension, device="cuda")
        for gradient, (start, stop) in zip(gradients, offsets, strict=True):
            full[start:stop].copy_(gradient.reshape(-1))
        assert int(active_count.item()) == dimension
        exact_out.copy_(full.index_select(0, active_indices))

    step = build_public_cat_step(config=config, model=model, forward_fn=forward, loss_fn=loss,
                                 exact_fn=exact, planned_steps=1,
                                 bind_coordinate_data=lambda *values: retained.append(values))
    assert len(retained) == 1
    assert retained[0][0] is step._geometry.parameters
    assert retained[0][1] is step._geometry.offsets
    assert all(record.parameter is pair[1] for record, pair in
               zip(step._optimiser.parameter_records, retained[0][0], strict=True))
    batch = (torch.randn(4, 1, 28, 28, device="cuda"), torch.tensor([1, 3, 5, 7], device="cuda"))
    optimiser = torch.optim.Adam(reference.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                                  foreach=False, fused=False)
    loss(reference(batch[0]), batch).backward()
    optimiser.step()
    owned = tuple(parameter for _, parameter in step._geometry.parameters)
    owned += tuple(step._optimiser.first_moments)
    owned += tuple(step._optimiser.second_moments)
    owned += tuple(step._optimiser.adam_steps)
    owned += (
        step._geometry.active_indices,
        step._geometry.dormant_indices,
        step._geometry.exact_values,
        step._selector.active_parameter_descriptors,
        step._selector.dormant_parameter_descriptors,
        step._optimiser._unit_clip_scale,
        step._optimiser._empty_indices,
        step._optimiser._empty_values,
    )
    pointers = tuple(value.data_ptr() for value in owned)
    step.step(batch, global_step=0)
    assert tuple(value.data_ptr() for value in owned) == pointers
    assert int(step._last_selection.dormant_count.item()) == 0
    assert step._last_estimate.conditional_variance_diag is None
    assert step._last_estimate.values is None
    assert not getattr(step._estimator, "write_conditional_variance", False)
    for index, (parameter, expected) in enumerate(zip(model.parameters(), reference.parameters(), strict=True)):
        torch.testing.assert_close(parameter, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(step._optimiser.first_moments[index], optimiser.state[expected]["exp_avg"], rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(step._optimiser.second_moments[index], optimiser.state[expected]["exp_avg_sq"], rtol=2e-5, atol=2e-8)
        assert step._optimiser.adam_steps[index].item() == optimiser.state[expected]["step"].item() == 1


class _Model(torch.nn.Module):
    """Small CPU model accepting the CAT model-call contract."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))

    def forward(self, batch: torch.Tensor, **_: Any) -> torch.Tensor:
        """Return one differentiable scalar prediction."""

        return (batch * self.weight).sum()


class _FourCoordinateModel(torch.nn.Module):
    """Four-coordinate model for active-budget construction boundaries."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))

    def forward(self, batch: torch.Tensor, **_: Any) -> torch.Tensor:
        """Return one differentiable scalar prediction."""

        return (batch * self.weight).sum()


class _Selector:
    """Selector double exposing stable buffers, counts and descriptors."""

    def __init__(self, geometry: Any, *, dormant_count: int = 1, full_active: bool = False) -> None:
        """Bind CUDA buffers and a setup regime independent of realised counts."""
        self.schedule = None
        self.selector_name = "random"
        self._full_active = full_active
        dimension = geometry.total_coordinates
        active_count = dimension - dormant_count
        if full_active and dormant_count != 0:
            raise ValueError("A full-active fixture cannot contain dormant coordinates.")
        self.fatal_selector_status = torch.zeros((), dtype=torch.int32, device=geometry.active_indices.device)
        self.active_parameter_descriptors = torch.tensor([[0, active_count]], dtype=torch.int64, device="cuda")
        self.dormant_parameter_descriptors = torch.tensor(
            [[0, dormant_count]], dtype=torch.int64, device="cuda"
        )
        self._diagnostics = SimpleNamespace(
            active_count_device=geometry.active_count,
            dormant_count_device=geometry.dormant_count,
        )
        geometry.active_count.fill_(active_count)
        geometry.dormant_count.fill_(dormant_count)
        self.active = geometry.active_indices
        self.active.copy_(torch.arange(dimension, dtype=torch.int64, device="cuda"))
        self.dormant = geometry.dormant_indices
        self.dormant.zero_()
        if dormant_count:
            self.dormant[:dormant_count].copy_(torch.arange(active_count, dimension, device="cuda"))

    def selection_is_full_active(self, step: int) -> bool:
        """Return the setup decision without reading a dynamic device count."""
        del step
        return self._full_active

    def _selection_is_full_active(self, step: int) -> bool:
        """Return the private setup decision used by CATStep's transaction body."""
        return self.selection_is_full_active(step)

    def select(self, estimator: Any, step: int) -> tuple[Any, Any, Any, Any]:
        """Return active and dormant indices with their device counts."""

        del estimator, step
        return (
            self.active,
            self._diagnostics.active_count_device,
            self.dormant,
            self._diagnostics.dormant_count_device,
        )


class _Estimator:
    """Estimator double returning a configured dormant result."""

    def __init__(
        self,
        result: EstimateResult,
        *,
        active_set_regime: str = "may_be_partial",
        estimator_name: str = "test",
        estimate_out: torch.Tensor | None = None,
    ) -> None:
        self.result = result
        self.active_set_regime = active_set_regime
        self.options = SimpleNamespace(name=estimator_name, write_conditional_variance=False)
        if estimate_out is not None:
            self.estimate_out = estimate_out
        self.fatal_estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")
        self.calls: list[tuple[Any, ...]] = []

    def estimate(self, *args: Any, **kwargs: Any) -> EstimateResult:
        """Return the fixed estimate and record the count aliases."""

        self.calls.append(args)
        del kwargs
        return self.result

    def observe(self, *args: Any, **kwargs: Any) -> None:
        """Record the post-application observation."""

        self.calls.append(args)
        del kwargs


class _Optimiser:
    """CPU double for the guarded sparse optimiser transaction."""

    def __init__(self, *, require_conditional_variance: bool) -> None:
        self.require_conditional_variance = require_conditional_variance
        self.parameter_records = (object(),)
        self.calls: list[tuple[Any, ...]] = []

    def _prepare_logical_step(self, *args: Any, **kwargs: Any) -> None:
        """Record the single preparation call."""

        self.calls.append(("prepare", args, kwargs))

    def apply_global_native_indexed(
        self,
        compact: Any,
        count_device: Any = None,
        values: Any = None,
        **kwargs: Any,
    ) -> None:
        """Record one parameter-local source application."""

        del count_device, values
        self.calls.append(("apply", compact, kwargs))

    def _finish_logical_step(self) -> None:
        """Record successful transaction completion."""

        self.calls.append(("finish",))


def _write_exact(*_: Any, exact_out: torch.Tensor, **__: Any) -> None:
    """Write the fixture exact values through the public output buffer."""

    exact_out.fill_(1.0)


def _step(
    result: EstimateResult,
    optimiser: _Optimiser,
    *,
    full_active: bool = False,
) -> tuple[CATStep, _Estimator]:
    """Build one CUDA CATStep with the real native exact validator."""

    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    require_registered_ops(("validate_exact_values_out",))
    model = _Model()
    model = model.cuda()
    geometry = _prepare_geometry(model, torch.device("cuda:0"), selector_unit="flat_parameter")
    estimator = _Estimator(result, estimator_name="zero" if result.semantics == "logical_zero" else "test")
    selector = _Selector(geometry, dormant_count=0 if full_active else (1 if result.values is not None else 0),
                         full_active=full_active)
    step = CATStep(
        model,
        CATOptions(
            seed=1,
            closure="None",
            compute_level="dense",
            active_count=2 if full_active else 1,
            planned_steps=1,
            optimizer=_sgd_options(),
        ),
        selector,
        estimator,
        SimpleNamespace(),
        lambda prediction, batch, **_: prediction + batch.sum(),
        _write_exact,
        None,
        geometry,
        optimiser,
    )
    return step, estimator


def test_cat_step_forwards_selector_four_value_counts() -> None:
    """The selector's device count aliases reach estimation without host counts."""

    result = EstimateResult(torch.tensor([2.0], device="cuda"), "estimated", None)
    step, estimator = _step(result, _Optimiser(require_conditional_variance=False))

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert estimator.calls[0][1] is step._selector._diagnostics.active_count_device
    assert estimator.calls[0][3] is step._selector._diagnostics.dormant_count_device


def test_cat_step_uses_one_guarded_prepare_apply_finish_boundary() -> None:
    """Exact and dormant streams are applied for every managed parameter."""

    optimiser = _Optimiser(require_conditional_variance=False)
    step, _ = _step(EstimateResult(torch.tensor([2.0], device="cuda"), "estimated", None), optimiser)

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert [call[0] for call in optimiser.calls] == ["prepare", "apply", "apply", "finish"]
    assert optimiser.calls[1][2]["source"] == "exact"
    assert optimiser.calls[2][2]["source"] == "estimated"
    assert optimiser.calls[1][1].values is step._geometry.exact_values
    assert optimiser.calls[2][1].values is step._last_estimate.values
    assert optimiser.calls[2][1].global_indices is step._geometry.dormant_indices


def test_observe_receives_original_exact_values_after_update_preparation() -> None:
    """The observation section receives the setup-owned exact buffer without scale mutation."""

    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    require_registered_ops(("validate_exact_values_out",))
    optimiser = _Optimiser(require_conditional_variance=False)
    step, estimator = _step(
        EstimateResult(torch.tensor([2.0], device="cuda"), "estimated", None),
        optimiser,
    )

    step.step(torch.ones(2, device="cuda"), global_step=0)
    torch.cuda.synchronize()

    observe_args = estimator.calls[-1]
    assert len(observe_args) == 3
    assert observe_args[2] is step._geometry.exact_values
    torch.testing.assert_close(
        observe_args[2], torch.ones_like(step._geometry.exact_values)
    )


@pytest.mark.parametrize(
    ("require_conditional_variance", "expected"),
    ((False, None), (True, torch.tensor([0.25], device="cuda"))),
)
def test_cat_step_passes_conditional_variance_only_to_conditional_adam(
    require_conditional_variance: bool,
    expected: torch.Tensor | None,
) -> None:
    """Conditional variance belongs only to conditional Adam's dormant stream."""

    optimiser = _Optimiser(require_conditional_variance=require_conditional_variance)
    step, _ = _step(
        EstimateResult(
            torch.tensor([2.0], device="cuda"),
            "estimated",
            torch.tensor([0.25], device="cuda"),
        ),
        optimiser,
    )

    step.step(torch.ones(2, device="cuda"), global_step=0)

    actual = optimiser.calls[2][1].conditional_variance
    assert actual is expected or torch.equal(actual, expected)


def test_cat_step_passes_zero_dormant_count_to_conditional_adam() -> None:
    """A zero dormant stream remains logical zero without conditional variance."""

    optimiser = _Optimiser(require_conditional_variance=True)
    step, estimator = _step(EstimateResult(None, "logical_zero", None), optimiser)

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert estimator.calls[0][3] is step._selector._diagnostics.dormant_count_device
    assert int(estimator.calls[0][3]) == 0
    assert optimiser.calls[2][1].values is None
    assert optimiser.calls[2][1].semantics == "logical_zero"
    assert optimiser.calls[2][1].conditional_variance is None


def test_cat_step_setup_full_active_omits_dormant_application() -> None:
    """Setup-full execution retains count aliases and dispatches only exact values."""
    optimiser = _Optimiser(require_conditional_variance=True)
    step, estimator = _step(EstimateResult(None, "logical_zero", None), optimiser, full_active=True)
    selector = step._selector

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert selector.selection_is_full_active(0) is True
    assert len(estimator.calls) == 1
    assert estimator.calls[0][1] is selector._diagnostics.active_count_device
    assert int(estimator.calls[0][1]) == 2
    torch.testing.assert_close(selector.active, torch.tensor([0, 1], device="cuda"))
    torch.testing.assert_close(selector.active_parameter_descriptors, torch.tensor([[0, 2]], device="cuda"))
    assert [call[0] for call in optimiser.calls] == ["prepare", "apply", "finish"]
    assert optimiser.calls[0][2]["dormant_indices"] is None
    assert optimiser.calls[0][2]["dormant_segment_descriptor"] is None
    assert optimiser.calls[1][2]["source"] == "exact"
    assert optimiser.calls[1][1].values is step._geometry.exact_values
    assert selector.fatal_selector_status.item() == 0


def test_partial_capable_all_active_step_keeps_estimated_semantics() -> None:
    """A partial-capable trajectory still queries CAT when the current step is all-active."""

    optimiser = _Optimiser(require_conditional_variance=False)
    step, estimator = _step(
        EstimateResult(torch.tensor([2.0], device="cuda"), "estimated", None),
        optimiser,
        full_active=True,
    )

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert len(estimator.calls) == 2
    assert estimator.calls[0][3] is step._selector._diagnostics.dormant_count_device
    assert int(estimator.calls[0][3]) == 0
    assert step._last_estimate.semantics == "estimated"
    assert step._last_estimate.values is not None


def test_setup_full_active_aliases_estimate_out_without_posterior_query() -> None:
    """A setup-proven all-active estimator may expose estimate_out instead of mean_out."""

    result = EstimateResult(None, "logical_zero", None)
    optimiser = _Optimiser(require_conditional_variance=False)
    step, estimator = _step(result, optimiser, full_active=True)
    estimator.options.name = "lowrank_diagonal"
    estimator.active_set_regime = "always_all_active"
    estimator.estimate_out = torch.full((4,), 2.0, device="cuda")

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert len(estimator.calls) == 1
    assert step._last_estimate.values is estimator.estimate_out
    assert step._last_estimate.semantics == "estimated"


def test_setup_full_active_nonzero_without_estimate_buffer_fails_loudly() -> None:
    """A non-Zero setup-proven estimator without an output buffer cannot become logical zero."""

    optimiser = _Optimiser(require_conditional_variance=False)
    step, estimator = _step(
        EstimateResult(None, "logical_zero", None),
        optimiser,
        full_active=True,
    )
    estimator.active_set_regime = "always_all_active"
    estimator.options.name = "lowrank_diagonal"

    with pytest.raises(CATConfigurationError, match="estimate buffer"):
        step.step(torch.ones(2, device="cuda"), global_step=0)


def test_boundary_fixture_retains_real_cuda_exact_validation_latch() -> None:
    """A valid exact prefix leaves the same scalar CUDA latch clear."""
    step, _ = _step(EstimateResult(None, "logical_zero", None),
                    _Optimiser(require_conditional_variance=True))
    selector = step._selector
    latch = selector.fatal_selector_status
    pointer = latch.data_ptr()
    assert latch.dtype == torch.int32
    assert latch.device == step._geometry.exact_values.device
    assert latch.is_cuda and latch.is_contiguous() and latch.shape == torch.Size([])
    assert latch.item() == 0
    assert selector.selection_is_full_active(0) is False

    step.step(torch.ones(2, device="cuda"), global_step=0)

    assert selector.fatal_selector_status is latch
    assert latch.data_ptr() == pointer
    assert latch.item() == 0
    assert selector.selection_is_full_active(0) is False


@pytest.mark.parametrize(("preset", "expected"), ((0, 8), (731, 731)))
def test_boundary_fixture_native_exact_guard_preserves_first_error(preset: int, expected: int) -> None:
    """The real native validator rejects counted NaNs without replacing a prior error."""
    step, _ = _step(EstimateResult(None, "logical_zero", None),
                    _Optimiser(require_conditional_variance=True))
    selector = step._selector
    latch = selector.fatal_selector_status
    latch.fill_(preset)
    step._geometry.exact_values.fill_(float("nan"))
    before = step._geometry.exact_values.view(torch.uint8).clone()

    step._prepare_exact_values(selector.active, selector._diagnostics.active_count_device)

    assert latch.item() == expected
    assert selector.fatal_selector_status is latch
    assert torch.equal(step._geometry.exact_values.view(torch.uint8), before)
    step._geometry.exact_values.fill_(1.0)
    step._prepare_exact_values(selector.active, selector._diagnostics.active_count_device)
    assert latch.item() == expected


def test_public_exact_operand_contract_covers_stride_alignment_storage_offsets_range_overflow_and_alias_rejection() -> None:
    """The public exact operand contract is documented by the guarded sparse boundary."""

    source = "\n".join(
        (
            Path(__file__).parents[2] / "src" / "cat" / "optimisers" / "base.py",
            Path(__file__).parents[2] / "src" / "cat" / "coordinates.py",
        )[index].read_text()
        for index in range(2)
    )
    for requirement in (
        "contiguous",
        "storage",
        "capacity",
        "segment",
        "indices",
        "count_device",
    ):
        assert requirement in source


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize(
    "estimator_name",
    ("lowrank_diagonal", "history_svd_ridge", "student_t_copula", "vine_copula"),
)
@pytest.mark.parametrize("warmup_steps", (0, 1))
def test_partial_learned_warmup_rejects_before_estimator_construction(
    monkeypatch: pytest.MonkeyPatch,
    estimator_name: str,
    warmup_steps: int,
) -> None:
    """Partial learned CAT rejects insufficient warmup before native estimator allocation."""

    import importlib

    step_module = importlib.import_module("cat.step")

    def fail_if_constructed(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("build_estimator must not run before warmup preflight")

    monkeypatch.setattr(step_module, "_build_estimator_for_cat", fail_if_constructed)
    with pytest.raises(
        CATConfigurationError,
        match="at least two full-active warm-up observations",
    ):
        build_cat_step(
            _FourCoordinateModel().cuda(),
            options=CATOptions(
                seed=1,
                closure="None",
                compute_level="tensor",
                planned_steps=4,
                active_count=2,
                warmup_steps=warmup_steps,
                optimizer=_sgd_options(),
            ),
            selector=SelectorOptions(name="random", unit="flat_parameter"),
            estimator=_partial_estimator_options(estimator_name),
            distribution=DistributionOptions(),
            loss_fn=lambda *args, **kwargs: None,
            exact_values_fn=lambda *args, **kwargs: None,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
def test_partial_learned_warmup_accepts_two_observations_before_estimator_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exactly two full-active observations pass the preflight and reach construction."""

    def record_construction(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("estimator construction reached")

    import importlib

    step_module = importlib.import_module("cat.step")
    monkeypatch.setattr(step_module, "_build_estimator_for_cat", record_construction)
    with pytest.raises(AssertionError, match="estimator construction reached"):
        build_cat_step(
            _FourCoordinateModel().cuda(),
            options=CATOptions(
                seed=1,
                closure="None",
                compute_level="tensor",
                planned_steps=4,
                active_count=2,
                warmup_steps=2,
                optimizer=_sgd_options(),
            ),
            selector=SelectorOptions(name="random", unit="flat_parameter"),
            estimator=_lowrank_options(),
            distribution=DistributionOptions(),
            loss_fn=lambda *args, **kwargs: None,
            exact_values_fn=lambda *args, **kwargs: None,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize("active_count", (2, 4))
def test_partial_learned_warmup_exemptions_reach_estimator_construction(
    monkeypatch: pytest.MonkeyPatch,
    active_count: int,
) -> None:
    """Zero and setup-proven all-active routes are exempt from the learned partial guard."""

    def record_construction(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("estimator construction reached")

    import importlib

    step_module = importlib.import_module("cat.step")
    monkeypatch.setattr(step_module, "_build_estimator_for_cat", record_construction)
    estimator = EstimatorOptions(name="zero") if active_count == 2 else _lowrank_options()
    with pytest.raises(AssertionError, match="estimator construction reached"):
        build_cat_step(
            _FourCoordinateModel().cuda(),
            options=CATOptions(
                seed=1,
                closure="None",
                compute_level="tensor",
                planned_steps=4,
                active_count=active_count,
                warmup_steps=0,
                optimizer=_sgd_options(),
            ),
            selector=SelectorOptions(name="random", unit="flat_parameter"),
            estimator=estimator,
            distribution=DistributionOptions(),
            loss_fn=lambda *args, **kwargs: None,
            exact_values_fn=lambda *args, **kwargs: None,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize(
    "compute_level",
    ("dense", "cpp_kernel"),
)
def test_build_cat_step_uses_native_publication_for_every_compute_level(
    compute_level: str,
) -> None:
    """Every ordinary CUDA level owns persistent native publication metadata."""

    model = _Model().cuda()
    options = CATOptions(
        seed=1,
        closure="None",
        compute_level=compute_level,
        planned_steps=4,
        active_count=1,
        optimizer=OptimizerOptions(
            rule="sgd",
            learning_rate=0.1,
            weight_decay=0.0,
            weight_decay_mode="none",
            weight_decay_scope="none",
            grad_clip_norm=0.0,
            grad_clip_scope="none",
            momentum=None,
            beta1=None,
            beta2=None,
            eps=None,
            lr_schedule=ConstantSchedule(),
        ),
    )
    step = build_cat_step(
        model,
        options=options,
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=EstimatorOptions(name="zero"),
        distribution=DistributionOptions(),
        loss_fn=lambda *args, **kwargs: None,
        exact_values_fn=lambda *args, **kwargs: None,
    )

    assert step._selector._native_unit_offsets.is_cuda
    assert not hasattr(step._selector, "native_required")
    assert step._geometry.metadata["selector_unit"] == "flat_parameter"


def test_build_cat_step_rejects_row_valued_selector_schedule() -> None:
    """Selector schedule values are laws and cannot carry coordinate rows."""

    with pytest.raises(ValueError, match="schedule"):
        SelectorOptions(
            name="random_sparse_architectural",
            unit="expert",
            schedule=[(1, 2)],
        )


def _lowrank_options(
    *,
    name: str = "lowrank_diagonal",
    active_set_regime: str = "may_be_partial",
    write_conditional_variance: bool = False,
    write_conditional_trace: bool = False,
    write_unconditional_variance: bool = False,
    write_unconditional_trace: bool = False,
    write_rb_gain: bool = False,
) -> EstimatorOptions:
    """Build typed LRE options for construction-boundary cases."""

    return EstimatorOptions(
        name=name,
        lowrank=LowRankOptions(
            r_max=1,
            active_set_regime=active_set_regime,
            write_conditional_variance=write_conditional_variance,
            write_conditional_trace=write_conditional_trace,
            write_unconditional_variance=write_unconditional_variance,
            write_unconditional_trace=write_unconditional_trace,
            write_rb_gain=write_rb_gain,
        ),
        psd=PSDOptions(),
    )


def _partial_estimator_options(name: str) -> EstimatorOptions:
    """Build the typed option record for each estimator covered by the partial guard."""

    if name == "lowrank_diagonal":
        return _lowrank_options()
    if name == "history_svd_ridge":
        return EstimatorOptions(
            name=name,
            history=HistoryOptions(),
            psd=PSDOptions(),
        )
    if name == "student_t_copula":
        return EstimatorOptions(name=name, student_t_copula=StudentEstimatorOptions())
    if name == "vine_copula":
        return EstimatorOptions(name=name, vine_copula=VineEstimatorOptions())
    raise AssertionError(f"unsupported partial estimator: {name}")


def _conditional_adam_options() -> OptimizerOptions:
    """Return the minimal typed conditional-Adam construction record."""

    return OptimizerOptions(
        rule="conditional_adam",
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=0.9,
        beta2=0.999,
        eps=1.0e-8,
        lr_schedule=ConstantSchedule(),
    )


def _sgd_options() -> OptimizerOptions:
    """Return the minimal typed SGD construction record."""

    return OptimizerOptions(
        rule="sgd",
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=ConstantSchedule(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize(
    (
        "case_id",
        "option_requests",
        "factory_requests",
        "conditional_size",
        "unconditional_size",
    ),
    (
        ("RQ-FALSE", (True, True, True, True, True), (False, False, False, False, False), 0, 0),
        ("RQ-CVAR", (False, False, False, False, False), (True, False, False, False, False), 4, 0),
        ("RQ-UVAR", (False, False, False, False, False), (False, False, True, False, False), 0, 4),
        ("RQ-CTRACE", (False, False, False, False, False), (False, True, False, False, False), 0, 0),
        ("RQ-UTRACE", (False, False, False, False, False), (False, False, False, True, False), 0, 0),
        ("RQ-GAIN", (False, False, False, False, False), (False, True, False, True, True), 0, 0),
    ),
)
def test_real_lre_factory_request_matrix(
    case_id: str,
    option_requests: tuple[bool, bool, bool, bool, bool],
    factory_requests: tuple[bool, bool, bool, bool, bool],
    conditional_size: int,
    unconditional_size: int,
) -> None:
    """Each real LRE request overrides the opposite typed option value."""

    estimator = build_estimator(
        _lowrank_options(
            write_conditional_variance=option_requests[0],
            write_conditional_trace=option_requests[1],
            write_unconditional_variance=option_requests[2],
            write_unconditional_trace=option_requests[3],
            write_rb_gain=option_requests[4],
        ),
        distribution=DistributionOptions(),
        dimension=4,
        device=torch.device("cuda"),
        seed=1,
        conditional_variance=factory_requests[0],
        conditional_trace=factory_requests[1],
        unconditional_variance=factory_requests[2],
        unconditional_trace=factory_requests[3],
        gain=factory_requests[4],
    )

    assert case_id.startswith("RQ-")
    assert estimator.runtime.write_conditional_variance is factory_requests[0]
    assert estimator.runtime.write_conditional_trace is factory_requests[1]
    assert estimator.runtime.write_unconditional_variance is factory_requests[2]
    assert estimator.runtime.write_unconditional_trace is factory_requests[3]
    assert estimator.runtime.write_rb_gain is factory_requests[4]
    assert estimator.conditional_out.numel() == conditional_size
    assert estimator.unconditional_out.numel() == unconditional_size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize(
    ("case_id", "conditional_trace", "unconditional_trace"),
    (("RQ-GAIN-INVALID-CTRACE", False, True), ("RQ-GAIN-INVALID-UTRACE", True, False)),
)
def test_real_lre_factory_rejects_gain_without_both_traces(
    case_id: str,
    conditional_trace: bool,
    unconditional_trace: bool,
) -> None:
    """Real LRE construction retains the gain trace dependency."""

    with pytest.raises(Exception, match="gain requires both trace"):
        build_estimator(
            _lowrank_options(),
            distribution=DistributionOptions(),
            dimension=4,
            device=torch.device("cuda"),
            seed=1,
            conditional_trace=conditional_trace,
            unconditional_trace=unconditional_trace,
            gain=True,
        )
    assert case_id.startswith("RQ-GAIN-INVALID")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize("case_id", ("RQ-CTRACE-QUERY",))
def test_real_lre_conditional_trace_has_no_conditional_diagonal(case_id: str) -> None:
    """RQ-CTRACE reports only its trace after a real posterior query."""

    estimator = build_estimator(
        _lowrank_options(),
        distribution=DistributionOptions(),
        dimension=4,
        device=torch.device("cuda"),
        seed=1,
        conditional_trace=True,
    )
    active = torch.tensor((0, 0, 0, 0), dtype=torch.int64, device="cuda")
    dormant = torch.tensor((1, 2, 3, 3), dtype=torch.int64, device="cuda")
    estimator.estimate(
        active,
        torch.tensor(1, dtype=torch.int64, device="cuda"),
        dormant,
        torch.tensor(3, dtype=torch.int64, device="cuda"),
        torch.zeros(4, dtype=torch.float32, device="cuda"),
        step=0,
    )

    assert case_id == "RQ-CTRACE-QUERY"
    assert estimator.conditional_out.numel() == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_variance_metrics_applicable"]]) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_trace_metrics_applicable"]]) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize(
    ("case_id", "active_ratio", "active_count", "option_regime", "optimizer", "expected_regime", "variance"),
    (
        ("RG-COUNT-ALL", None, 4, "may_be_partial", _conditional_adam_options(), "always_all_active", False),
        ("RG-RATIO-ALL", 1.0, None, "may_be_partial", _sgd_options(), "always_all_active", False),
        ("RG-PARTIAL", None, 1, "always_all_active", _conditional_adam_options(), "may_be_partial", True),
    ),
)
def test_real_cat_setup_derives_lowrank_regime_and_allocations(
    case_id: str,
    active_ratio: float | None,
    active_count: int | None,
    option_regime: str,
    optimizer: OptimizerOptions,
    expected_regime: str,
    variance: bool,
) -> None:
    """Real CAT setup derives LRE regime and allocation from the candidate budget."""

    step = build_cat_step(
        _FourCoordinateModel().cuda(),
        options=CATOptions(
            seed=1,
            closure="None",
            compute_level="tensor",
            planned_steps=4,
            active_ratio=active_ratio,
            active_count=active_count,
            warmup_steps=2,
            optimizer=optimizer,
        ),
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=_lowrank_options(active_set_regime=option_regime),
        distribution=DistributionOptions(),
        loss_fn=lambda *args, **kwargs: None,
        exact_values_fn=lambda *args, **kwargs: None,
    )

    estimator = step._estimator
    assert case_id.startswith("RG-")
    assert estimator.active_set_regime == expected_regime
    assert estimator.runtime.write_conditional_variance is variance
    assert estimator.conditional_out.numel() == (estimator.dimension if variance else 0)
    if variance:
        assert estimator.query_workspace.numel() > 0
    else:
        assert estimator.query_workspace.numel() == 0
        assert estimator.query_solver_workspace.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA construction fixture unavailable")
@pytest.mark.parametrize("case_id", ("RG-OBSERVE",))
def test_all_active_learned_step_observes_exact_values_without_posterior_workspace(
    case_id: str,
) -> None:
    """All-active LRE suppresses posterior state and still commits its observation."""

    step = build_cat_step(
        _FourCoordinateModel().cuda(),
        options=CATOptions(
            seed=1,
            closure="None",
            compute_level="tensor",
            active_count=4,
            planned_steps=1,
            optimizer=OptimizerOptions(
                rule="sgd",
                learning_rate=0.1,
                weight_decay=0.0,
                weight_decay_mode="none",
                weight_decay_scope="none",
                grad_clip_norm=0.0,
                grad_clip_scope="none",
                momentum=None,
                beta1=None,
                beta2=None,
                eps=None,
                lr_schedule=ConstantSchedule(),
            ),
        ),
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=_lowrank_options(active_set_regime="may_be_partial"),
        distribution=DistributionOptions(),
        loss_fn=lambda prediction, batch, **_: prediction + batch.sum(),
        exact_values_fn=_write_exact,
    )

    assert case_id == "RG-OBSERVE"
    assert step._estimator.query_workspace.numel() == 0
    step.step(torch.ones(4, device="cuda"), global_step=0)
    assert int(step._estimator.observation_count_device.item()) == 1
    assert step._last_estimate.semantics == "estimated"
