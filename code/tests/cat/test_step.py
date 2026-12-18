"""Public CAT step transaction contracts."""

from __future__ import annotations

from types import SimpleNamespace
import inspect
import os

import pytest
import torch

from cat.recording import StepRecorder
from cat.step import CATStep, _report_value
from cat.diagnostics import variance_mass_report
from cat.kernels.build import ensure_lowrank_extension_loaded


pytestmark = pytest.mark.cuda


def test_cat_step_keeps_setup_geometry_private() -> None:
    """Setup geometry remains private to the CAT transaction boundary."""

    step = _step()

    assert not hasattr(step, "geometry")


def test_cat_step_keeps_transaction_recorder_private() -> None:
    """The recorder remains private to the CAT transaction boundary."""

    step = object.__new__(CATStep)
    recorder = SimpleNamespace()
    step._recorder = recorder

    assert not hasattr(step, "recorder")


def test_replay_primary_failure_survives_recorder_cleanup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    step = object.__new__(CATStep)
    recorder = SimpleNamespace(begin_step=lambda _step: None,
                               end_step=lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("cleanup")))
    selector = SimpleNamespace(
        warmup_steps=0,
        _set_selection_context=lambda **_kwargs: None,
        _clear_selection_context=lambda: None,
        fatal_selector_status=None,
    )
    geometry = SimpleNamespace(
        parameter_bindings=(),
        total_coordinates=1,
        active_indices=torch.zeros(1, dtype=torch.int64),
        active_count=torch.zeros((), dtype=torch.int64),
        exact_values=torch.zeros(1),
    )
    step._recorder = recorder
    step._selector = selector
    step._geometry = geometry
    step._estimator = SimpleNamespace(fatal_estimator_status=None)
    step._host_failed_step = -1
    step._replay_partition_is_full = False
    step._next_submitted_step = 0
    step._publish_replay_partition = lambda *_args: None
    step._post_acquisition = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("primary"))

    with pytest.raises(RuntimeError, match="primary") as caught:
        step._replay_exact_updates([{"local_step": 0, "active_indices": torch.zeros(1, dtype=torch.int64),
                                     "exact_values": torch.zeros(1)}])

    assert any("cleanup" in note for note in caught.value.__notes__)


def test_variance_score_report_normalises_candidate_mass_and_labels_fidelity() -> None:
    """Variance diagnostics report a candidate-normalised ratio and heuristic fidelity label."""

    estimator = SimpleNamespace(
        variance_score_available=True,
        options=SimpleNamespace(name="lowrank_diagonal"),
        rank_projection_block_fidelity=torch.tensor(0, dtype=torch.uint8, device="cuda"),
    )
    diagnostics = SimpleNamespace(
        requested_variance_mass_device=torch.tensor(10.0, dtype=torch.float64, device="cuda"),
        selected_variance_mass_device=torch.tensor(3.0, dtype=torch.float64, device="cuda"),
    )

    report = variance_mass_report(estimator, "max_var", diagnostics)

    assert report["variance_mass_selected"] == pytest.approx(0.3)
    assert report["variance_mass_interpretation"] == "heuristic_only"
    assert report["variance_mass_applicability"] == "applicable"
    assert report["variance_mass_reason"] is None
    assert report["variance_source_estimator"] == "lowrank_diagonal"
    assert report["variance_available"] is True


def test_variance_score_report_uses_captured_pre_observation_fidelity() -> None:
    """The report labels the score with the fidelity captured before observation."""

    estimator = SimpleNamespace(
        variance_score_available=True,
        options=SimpleNamespace(name="lowrank_diagonal"),
        rank_projection_block_fidelity=torch.tensor(1, dtype=torch.uint8, device="cuda"),
    )
    diagnostics = SimpleNamespace(
        requested_variance_mass_device=torch.tensor(10.0, dtype=torch.float64, device="cuda"),
        selected_variance_mass_device=torch.tensor(3.0, dtype=torch.float64, device="cuda"),
    )

    report = variance_mass_report(
        estimator,
        "max_var",
        diagnostics,
        fidelity_device=torch.tensor(0, dtype=torch.uint8, device="cuda"),
    )

    assert report["variance_mass_interpretation"] == "heuristic_only"


def test_variance_score_report_rejects_degenerate_candidate_mass() -> None:
    """Zero candidate variance reports an unavailable score without division."""

    estimator = SimpleNamespace(
        variance_score_available=True,
        options=SimpleNamespace(name="lowrank_diagonal"),
        rank_projection_block_fidelity=torch.tensor(1, dtype=torch.uint8, device="cuda"),
    )
    diagnostics = SimpleNamespace(
        requested_variance_mass_device=torch.tensor(0.0, dtype=torch.float64, device="cuda"),
        selected_variance_mass_device=torch.tensor(0.0, dtype=torch.float64, device="cuda"),
    )

    report = variance_mass_report(estimator, "max_var", diagnostics)

    assert report["variance_mass_selected"] is None
    assert report["variance_mass_applicability"] == "not_applicable"
    assert report["variance_mass_reason"] == "variance_score_unavailable_or_degenerate"


def test_quantum_schedule_publishes_persistent_partition() -> None:
    """Scheduled rows publish into retained buffers and matching parameter descriptors."""
    step = _step()
    step._cat_selection_schedule_device = (
        torch.tensor([[1, -1], [0, 1]], dtype=torch.int64, device="cuda"),
        torch.tensor([1, 2], dtype=torch.int64, device="cuda"))
    owned = (step._geometry.active_indices, step._geometry.active_count,
             step._geometry.dormant_indices, step._geometry.dormant_count)
    pointers = tuple(value.data_ptr() for value in owned)
    for ordinal, expected in enumerate(([1], [0, 1])):
        active, count, dormant, dormant_count = step._select(ordinal)
        torch.cuda.synchronize()
        assert tuple(value.data_ptr() for value in (active, count, dormant, dormant_count)) == pointers
        assert active.data_ptr() != step._cat_selection_schedule_device[0][ordinal].data_ptr()
        assert active[:int(count.item())].tolist() == expected
        assert dormant[:int(dormant_count.item())].tolist() == ([0] if ordinal == 0 else [])
        assert step._selector.active_parameter_descriptors.tolist() == [[0, len(expected)]]
        assert step._selector.dormant_parameter_descriptors.tolist() == [[0, 2-len(expected)]]



def test_quantum_setup_rows_publish_canonical_multi_unit_prefixes() -> None:
    """Actual VQC setup preserves seeded membership in canonical counted storage."""
    from dataclasses import replace
    import random
    from cat.common import derive_seed
    from cat.options import SelectorOptions, EstimatorOptions, DistributionOptions
    from cat.step import build_cat_step
    from experiments.workloads.quantum import VQC252Model

    template = _step()
    options = replace(template._options, active_count=26, planned_steps=8)
    step = build_cat_step(VQC252Model(root_seed=11), options=options,
        selector=SelectorOptions(name="random_sparse_architectural", unit="quantum_parameter"),
        estimator=EstimatorOptions(name="zero"), distribution=DistributionOptions(),
        loss_fn=template._loss_fn, exact_values_fn=template._exact_values_fn)
    pointers = tuple(value.data_ptr() for value in (step._geometry.active_indices,
        step._geometry.dormant_indices, step._geometry.active_count, step._geometry.dormant_count))
    for ordinal in range(8):
        units = list(step._geometry.units)
        random.Random(derive_seed(options.seed, "selector", ordinal)).shuffle(units)
        expected = sorted(index for unit in units[:26] for index in unit.flat_indices)
        active, count, dormant, dormant_count = step._select(ordinal)
        torch.cuda.synchronize()
        assert step._selector.fatal_selector_status.item() == 0
        assert active[:count.item()].tolist() == expected
        assert dormant[:dormant_count.item()].tolist() == sorted(set(range(252)) - set(expected))
        assert tuple(value.data_ptr() for value in (active, dormant, count, dormant_count)) == pointers
        assert step._selector.active_parameter_descriptors.tolist() == [
            [0, sum(index < 12 for index in expected)],
            [sum(index < 12 for index in expected), sum(index >= 12 for index in expected)]]


def _step(*, recorder: StepRecorder | None = None, dimension: int = 2,
          estimator_name: str = "zero", selector_name: str = "random",
          active_count: int | None = None, warmup_steps: int = 0) -> CATStep:
    """Construct actual native owners for the CUDA transaction fixture."""
    from cat.step import build_cat_step
    from cat.options import CATOptions, SelectorOptions, EstimatorOptions, DistributionOptions
    from cat.options import LowRankOptions, PSDOptions, OptimizerOptions, ConstantSchedule

    ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )

    class Model(torch.nn.Linear):
        """Linear model accepting the public counted CAT call arguments."""
        def forward(self, input_value: torch.Tensor, **_: object) -> torch.Tensor:
            return super().forward(input_value)

    model = Model(dimension, 1, bias=False).cuda()
    estimator = (
        EstimatorOptions(name="zero")
        if estimator_name == "zero"
        else (
            EstimatorOptions(name=estimator_name, lowrank=LowRankOptions(r_max=1), psd=PSDOptions())
            if estimator_name in {"lowrank_diagonal", "history_svd_ridge"}
            else EstimatorOptions(name=estimator_name)
        )
    )
    return build_cat_step(
        model, options=CATOptions(seed=1, closure="None", compute_level="dense",
            active_count=dimension if active_count is None else active_count,
            warmup_steps=warmup_steps, planned_steps=3,
            optimizer=OptimizerOptions(rule="sgd", learning_rate=0.01, weight_decay=0.,
                weight_decay_mode="none", weight_decay_scope="none", grad_clip_norm=0.,
                grad_clip_scope="none", momentum=None, beta1=None, beta2=None, eps=None,
                lr_schedule=ConstantSchedule())),
        selector=SelectorOptions(name=selector_name, unit="flat_parameter"),
        estimator=estimator, distribution=DistributionOptions(),
        loss_fn=lambda prediction, batch, **_: prediction.sum() + batch.sum(),
        exact_values_fn=lambda batch, prediction, loss, *, exact_out, **_: (exact_out.zero_(), None)[1],
        recorder=recorder)


def test_step_is_monotonic_and_returns_detached_outputs() -> None:
    """One step returns detached outputs and rejects skipped ordinals."""

    recorder = StepRecorder(None)
    step = _step(recorder=recorder)
    batch = torch.ones(1, 2, requires_grad=True, device="cuda")

    output = step.step(batch, global_step=0)

    assert output.global_step == 0
    assert output.record_slot == -1
    assert output.prediction.requires_grad is False
    assert output.loss.requires_grad is False
    assert step.report()["completed_global_step"] == 0
    assert step.report()["first_failed_step"] == -1
    with pytest.raises(ValueError, match="strictly monotonic"):
        step.step(batch, global_step=2)


def test_setup_returns_one_configured_step_without_running_training() -> None:
    """Construction selects one configured optimiser and does not execute a batch."""

    step = _step()

    assert isinstance(step, CATStep)
    assert step._optimiser.__class__.__name__ == "SGDOptimiser"
    assert step._next_submitted_step == 0
    assert step.report()["completed_global_step"] == -1
    assert step.report()["first_failed_step"] == -1


def test_setup_does_not_call_bound_model_or_loss_functions() -> None:
    """Setup allocates the transaction and leaves supplied computation functions untouched."""

    calls = {"loss": 0, "exact": 0}

    def loss(prediction: torch.Tensor, batch: torch.Tensor, **_: object) -> torch.Tensor:
        calls["loss"] += 1
        return prediction.sum() + batch.sum()

    def exact(*_: object, exact_out: torch.Tensor, **__: object) -> None:
        calls["exact"] += 1
        exact_out.zero_()

    from cat.step import build_cat_step
    from cat.options import CATOptions, DistributionOptions, EstimatorOptions, OptimizerOptions
    from cat.options import ConstantSchedule, SelectorOptions

    model = torch.nn.Linear(2, 1, bias=False).cuda()
    before = tuple(parameter.detach().clone() for parameter in model.parameters())
    build_cat_step(
        model,
        options=CATOptions(
            seed=1,
            closure="None",
            compute_level="dense",
            active_count=2,
            planned_steps=2,
            optimizer=OptimizerOptions(
                rule="sgd", learning_rate=0.01, weight_decay=0.0,
                weight_decay_mode="none", weight_decay_scope="none",
                grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
                beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule()),
        ),
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=EstimatorOptions(name="zero"),
        distribution=DistributionOptions(),
        loss_fn=loss,
        exact_values_fn=exact,
    )

    assert calls == {"loss": 0, "exact": 0}
    assert all(torch.equal(parameter, original) for parameter, original in zip(model.parameters(), before, strict=True))


def test_snapshot_state_contains_scientific_state_without_restart_state() -> None:
    """Snapshots copy model and estimator state without exposing optimiser restart state."""

    step = _step()
    state = step.snapshot_state()

    assert set(state) == {"model", "estimator", "completed_global_step"}
    assert state["completed_global_step"] == -1
    assert tuple(state["model"]) == tuple(name for name, _ in step._geometry.parameters)
    assert "optimiser" not in state
    assert "optimizer" not in state
    assert "rng" not in state
    assert "dataloader" not in state


def test_snapshot_state_owns_model_and_estimator_tensor_copies() -> None:
    """Later live updates cannot overwrite scientific snapshot tensors."""

    step = _step(dimension=4, estimator_name="lowrank_diagonal")
    state = step.snapshot_state()
    model_name, parameter = step._geometry.parameters[0]
    model_snapshot = state["model"][model_name].clone()
    estimator_snapshot = state["estimator"]["mu"].clone()

    with torch.no_grad():
        parameter.add_(1.0)
        step._estimator.mu.add_(1.0)

    torch.testing.assert_close(state["model"][model_name], model_snapshot)
    torch.testing.assert_close(state["estimator"]["mu"], estimator_snapshot)
    assert not torch.equal(state["model"][model_name], parameter)
    assert not torch.equal(state["estimator"]["mu"], step._estimator.mu.detach().cpu())


def test_report_values_are_owned_host_copies() -> None:
    """Changing a converted report cannot mutate its device source tensors."""

    source = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
    report = _report_value({"values": source, "nested": {"value": source[:1]}})

    with pytest.raises(TypeError, match="CAT reports are immutable"):
        report["values"][0] = 99
    with pytest.raises(TypeError, match="CAT reports are immutable"):
        report["nested"]["value"] = 88

    assert source.tolist() == [1, 2]


def test_segment_descriptor_arrays_remain_private_setup_storage() -> None:
    """The public CAT step exposes no descriptor records or second mapping object."""

    source = inspect.getsource(CATStep)
    assert "def active_segment_descriptors" not in source
    assert "def dormant_segment_descriptors" not in source
    assert "def _segment_descriptors" in source


def test_batch_transfer_recurses_only_through_declared_containers() -> None:
    """The CAT boundary transfers tensors recursively without changing scalar leaves."""

    source = inspect.getsource(CATStep._move_batch)
    for token in ("torch.Tensor", "isinstance(batch, tuple)", "isinstance(batch, list)", "isinstance(batch, dict)"):
        assert token in source
    assert "return batch" in source


def test_step_records_first_failure_and_closes_slot() -> None:
    """A failed transaction records the first failed ordinal and closes recording."""

    recorder = StepRecorder(None)
    step = _step(recorder=recorder)

    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("exact failure")

    step._exact_values_fn = fail
    with pytest.raises(RuntimeError, match="exact failure"):
        step.step(torch.ones(1, 2, device="cuda"), global_step=0)

    assert step.report()["first_failed_step"] == 0
    assert step.report()["completed_global_step"] == -1


def test_step_does_not_pass_host_selection_row_to_exact_callback() -> None:
    """A setup schedule supplies counted device rows directly to the callback."""

    captured: list[tuple[int, ...]] = []
    step = _step()
    step._options = SimpleNamespace(planned_steps=2)
    step._cat_selection_schedule_device = (
        torch.tensor([[1, 0], [0, 1]], dtype=torch.int64, device="cuda"),
        torch.tensor([1, 2], dtype=torch.int64, device="cuda"),
    )

    def exact(*_: object, active_indices: torch.Tensor, active_count: torch.Tensor,
              exact_out: torch.Tensor, **__: object) -> None:
        exact_out.zero_()
        captured.append(tuple(active_indices[: int(active_count.item())].tolist()))

    step._exact_values_fn = exact
    step.step(torch.ones(1, 2, device="cuda"), global_step=0)
    step.step(torch.ones(1, 2, device="cuda"), global_step=1)

    assert captured == [(1,), (0, 1)]


@pytest.mark.parametrize(("values", "count", "code"), (
    ([2.0, float("nan")], 1, 0),
    ([float("nan"), 2.0], 1, 8),
    ([float("nan"), float("inf")], 0, 0),
    ([1.0, 2.0], -1, 8),
    ([1.0, 2.0], 3, 8),
))
def test_exact_validation_cuda_prefix(values: list[float], count: int, code: int) -> None:
    """The real CATStep validator checks only the counted prefix without writes."""
    step = _step()
    step._geometry.exact_values.copy_(torch.tensor(values, device="cuda"))
    before = step._geometry.exact_values.view(torch.uint8).clone()
    step._geometry.active_count.fill_(count)
    step._prepare_exact_values(step._geometry.active_indices, step._geometry.active_count)
    assert step._selector.fatal_selector_status.item() == code
    assert torch.equal(step._geometry.exact_values.view(torch.uint8), before)


def test_dormant_energy_caller_uses_selector_candidates() -> None:
    """The actual LRE mean excludes a forced coordinate from energy accounting."""
    step = _step(
        dimension=4,
        estimator_name="lowrank_diagonal",
        selector_name="max_var",
        active_count=2,
        warmup_steps=2,
    )
    step._estimator.mu.copy_(torch.tensor([0., 0., 4., 0.], device="cuda"))
    step._estimator.D.fill_(1.)
    step._geometry.active_indices.copy_(torch.tensor([0, 1, -1, -1], device="cuda"))
    step._geometry.dormant_indices.copy_(torch.tensor([2, 3, -1, -1], device="cuda"))
    step._geometry.exact_values.copy_(torch.tensor([1000.0, 3.0, float("nan"), float("nan")], device="cuda"))
    step._selector.candidate_indices_tensor = torch.tensor([1, 2], device="cuda")
    step._geometry.active_count.fill_(2)
    step._geometry.dormant_count.fill_(2)
    step._estimate_dormant(step._geometry.active_indices, step._geometry.active_count,
                          step._geometry.dormant_indices, step._geometry.dormant_count, 0)
    assert step._selected_mean_energy_fraction_device.item() == pytest.approx(9.0 / 25.0)
    assert step._selected_mean_energy_fraction_applicable_device.item() is True


def test_full_active_lowrank_reuses_estimate_buffer_before_sparse_route() -> None:
    """Full-active LowRank steps retain estimated semantics without a dormant query."""
    step = _step(
        dimension=4,
        estimator_name="lowrank_diagonal",
        active_count=2,
        warmup_steps=2,
    )
    observed: list[int] = []
    original_observe = step._estimator.observe

    def fail_estimate(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("full-active warm-up must not query dormant coordinates")

    def record_observe(*args: object, **kwargs: object) -> None:
        observed.append(1)
        original_observe(*args, **kwargs)

    step._estimator.estimate = fail_estimate
    step._estimator.observe = record_observe
    step.step(torch.ones(1, 4, device="cuda"), global_step=0)

    assert observed == [1]
    assert step._last_estimate.semantics == "estimated"
    assert step._last_estimate.values is step._estimator.mean_out


def test_cat_step_reads_private_quantum_schedule_host_at_setup_only() -> None:
    """CAT setup owns the private quantum host tuple before execution."""

    import inspect
    from cat import step as cat_step_module

    source = inspect.getsource(cat_step_module.CATStep.__init__)
    assert "_cat_selection_schedule_host" in source
    assert "_cat_selection_schedule_device" in source
    assert "all_indices = set(" not in source
    assert "difference(row)" not in source


def test_cat_step_has_no_late_recorder_binding_mutator() -> None:
    """Recorder ownership is fixed by CAT construction."""

    assert not hasattr(CATStep, "bind_recorder")


def test_cat_step_returns_persistent_schedule_device_aliases_without_host_reads() -> None:
    """Scheduled CAT selection returns persistent device row aliases."""

    import inspect
    from cat import step as cat_step_module

    source = inspect.getsource(cat_step_module.CATStep._select)
    assert "_cat_selection_schedule_device" in source
    assert ".cpu()" not in source
    assert ".item()" not in source


def test_scheduled_full_active_rows_use_the_existing_full_active_path() -> None:
    """Scheduled warmup rows avoid revalidating a partition already known to be full-active."""

    import inspect
    from cat import step as cat_step_module

    source = inspect.getsource(cat_step_module.CATStep._select)
    assert "_select_all_active" in source
    assert "selection_is_full_active" in source


def test_setup_schedule_is_limited_to_the_declared_quantum_exception() -> None:
    """Ordinary selector routes do not receive a transported setup schedule."""

    import inspect
    from cat import step as cat_step_module

    source = inspect.getsource(cat_step_module._private_quantum_schedule)
    assert '"quantum_parameter", "vqc_vine_window", "vine_d8_window"' in source
    assert 'getattr(selector, "selector_unit", None)' in source
    assert "return None" in source


def test_report_mapping_is_deferred_and_step_dispatch_is_explicit() -> None:
    """Numerical mappings are created at report time, never used to dispatch a step."""

    from experiments import runner

    report_source = inspect.getsource(CATStep.report)
    step_source = inspect.getsource(CATStep.step)
    dispatch_source = inspect.getsource(runner._build_workload)
    assert '"completed_global_step"' in report_source
    assert '"operations"' in report_source
    assert "Mapping" not in step_source
    assert "protocol_id" in dispatch_source
    assert "getattr(" not in dispatch_source
    assert "importlib" not in dispatch_source


def test_distribution_is_consumed_inside_estimator_query_not_prediction_stage() -> None:
    """Keep the probability law inside estimator construction and querying."""

    import inspect
    from cat.step import build_cat_step

    build_source = inspect.getsource(build_cat_step)
    estimate_source = inspect.getsource(CATStep._estimate_dormant)
    assert "distribution=distribution" in build_source
    assert "self._estimator.estimate(" in estimate_source
    assert "_call_model(" not in estimate_source
    assert "_call_loss(" not in estimate_source


def test_production_fit_uses_exact_active_and_estimated_dormant_streams_only() -> None:
    """The CAT transaction passes exact active values and estimator output to the optimiser."""

    import inspect
    from cat.step import CATStep

    estimate_source = inspect.getsource(CATStep._estimate_dormant)
    apply_source = inspect.getsource(CATStep._apply_update)
    assert "self._geometry.exact_values" in estimate_source
    assert "estimated_operation.values = estimate.values" in apply_source
    assert "source=\"estimated\"" in apply_source
    assert "diagnostic" not in apply_source
    assert "current dormant" not in apply_source


@pytest.mark.parametrize("warmup", [0, 2])
def test_cat_step_passes_configured_warmup_to_lre_report(warmup: int) -> None:
    """Public setup retains configured steps separately from native observation counts."""
    from cat.step import build_cat_step
    from cat.options import CATOptions, SelectorOptions, EstimatorOptions, DistributionOptions
    from cat.options import LowRankOptions, PSDOptions, OptimizerOptions, ConstantSchedule
    model = torch.nn.Linear(8, 1, bias=False).cuda()
    optimiser = OptimizerOptions(
        rule="sgd", learning_rate=0.01, weight_decay=0.0, weight_decay_mode="none",
        weight_decay_scope="none", grad_clip_norm=0.0, grad_clip_scope="none",
        momentum=None, beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule(),
    )
    def loss(prediction: torch.Tensor, batch: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Return a scalar for the setup-bound ordinary linear model."""
        return prediction.sum()
    def exact(*args: object, exact_out: torch.Tensor, **kwargs: object) -> None:
        """Write the supplied exact buffer without exposing geometry."""
        exact_out.zero_()
    step = build_cat_step(model,
        options=CATOptions(seed=0, closure="None", compute_level="cpp_kernel", active_ratio=1.0,
                           warmup_steps=warmup, optimizer=optimiser, planned_steps=3),
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=EstimatorOptions(name="lowrank_diagonal", lowrank=LowRankOptions(r_max=1), psd=PSDOptions()),
        distribution=DistributionOptions(name="gaussian_mvn"), loss_fn=loss, exact_values_fn=exact)
    report = step._estimator.report()
    assert report["warmup_steps_configured"] == warmup
    assert report["observation_count"] == report["warmup_observation_count"] == report["sparse_observation_count"] == 0
    assert step._estimator.runtime.expected_warmup_observations == warmup


def test_warmup_keeps_selected_index_capacity_compact() -> None:
    """Full-active warm-up rows do not require full-domain partial-row storage."""

    step = _step(dimension=8, active_count=2, warmup_steps=2)

    assert step._selected_index_capacity() == 2
