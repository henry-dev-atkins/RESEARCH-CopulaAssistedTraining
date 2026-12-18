"""Public CAT surface tests."""

from __future__ import annotations

import json
import inspect
from dataclasses import fields, is_dataclass
from pathlib import Path

import cat
import pytest
from cat.common import CATConfigurationError


def test_cat_options_requires_an_active_budget() -> None:
    """Incomplete CAT options must fail before setup can begin."""

    with pytest.raises(ValueError, match="exactly one active budget"):
        cat.CATOptions(seed=1, closure="None", compute_level="tensor", planned_steps=1)


def test_cat_options_requires_an_optimizer() -> None:
    """CAT options must include the update rule owned by the CAT transaction."""

    with pytest.raises(ValueError, match="optimizer must be OptimizerOptions"):
        cat.CATOptions(
            seed=1,
            closure="None",
            compute_level="tensor",
            planned_steps=1,
            active_count=1,
        )


def test_cat_options_requires_planned_steps() -> None:
    """CAT construction must receive its planned trajectory length explicitly."""

    with pytest.raises(TypeError):
        cat.CATOptions(seed=1, closure="None", compute_level="tensor", active_count=1)


def test_estimate_result_does_not_duplicate_counted_step_operands() -> None:
    """Keep counted indices, counts and exact values owned by the CAT caller."""

    assert tuple(field.name for field in fields(cat.EstimateResult)) == (
        "values",
        "semantics",
        "conditional_variance_diag",
    )
    result = cat.EstimateResult(None, "logical_zero", None)
    assert not hasattr(result, "active_indices")
    assert not hasattr(result, "dormant_indices")
    assert not hasattr(result, "active_count")
    assert not hasattr(result, "dormant_count")
    assert not hasattr(result, "exact_active")


def test_zero_estimator_uses_literal_zero_logical_stream() -> None:
    """ZeroEstimator emits no materialised values and labels the stream explicitly."""

    source = Path("src/cat/estimators/zero.py").read_text(encoding="utf-8")
    assert "return self._result(None, semantics=\"logical_zero\")" in source
    assert "return self._result(None, semantics=\"estimated\")" not in source


def test_vine_estimator_does_not_advertise_conditional_variance() -> None:
    """Vine marginal variance remains distinct from the unavailable conditional variance product."""

    vine = Path("src/cat/estimators/vine_copula.py").read_text(encoding="utf-8")
    base = Path("src/cat/estimators/base.py").read_text(encoding="utf-8")
    assert "variance_score_available = False" in vine
    assert "conditional_variance_available: bool = False" in base
    assert "conditional_variance_available = True" not in vine


def test_estimation_uses_one_closed_result_and_direct_cat_consumption() -> None:
    """Keep the estimator boundary as one result record with direct CAT consumption."""

    from cat.estimators.base import EstimateResult
    from cat.step import CATStep

    assert EstimateResult.__subclasses__() == []
    assert tuple(field.name for field in fields(EstimateResult)) == (
        "values",
        "semantics",
        "conditional_variance_diag",
    )
    source = inspect.getsource(CATStep._estimate_dormant)
    assert "self._estimator.estimate(" in source
    assert "EstimateResult(" not in source
    assert "interleave" not in source.lower()
    assert "result_conversion" not in source.lower()


def test_cat_step_moves_the_batch_before_selection_and_model_execution() -> None:
    """The authoritative transaction owns one device batch before CAT selection."""

    from cat.step import CATStep

    source = inspect.getsource(CATStep.step)
    move = source.index("device_batch = self._move_batch(batch, self._geometry.exact_values.device)")
    selection = source.index("active, active_count, dormant, dormant_count = self._select(global_step)")
    model = source.index("prediction = self._call_model(device_batch, active, active_count, global_step)")
    assert move < selection < model


def test_cat_step_selection_returns_counted_partition_from_selector() -> None:
    """The CAT boundary asks the selector for active and dormant counted operands."""

    from cat.step import CATStep

    source = inspect.getsource(CATStep._select)
    assert "return select(self._estimator, step)" in source
    selector_branch = source[source.index("select = getattr"):source.index("return (", source.index("select = getattr"))]
    assert "return select(self._estimator, step)" in selector_branch


def test_public_api_is_small() -> None:
    """Expose the compact CAT public ABI."""

    assert cat.__all__ == [
        "CATOptions",
        "SelectorOptions",
        "EstimatorOptions",
        "DistributionOptions",
        "CATStep",
        "StepOutputs",
        "StepRecorder",
        "build_cat_step",
        "Estimator",
        "EstimateResult",
        "build_estimator",
        "ops",
    ]


def test_distribution_package_exports_only_the_interface() -> None:
    import cat.distributions as distributions

    assert distributions.__all__ == ["Distribution"]
    assert not hasattr(distributions, "GaussianDistribution")
    assert not hasattr(distributions, "StudentTDistribution")
    assert not hasattr(distributions, "VineCopulaDistribution")


def test_public_construction_option_records_are_typed_dataclasses() -> None:
    for option_type in (
        cat.CATOptions,
        cat.SelectorOptions,
        cat.EstimatorOptions,
        cat.DistributionOptions,
    ):
        assert is_dataclass(option_type)
        assert fields(option_type)
        assert option_type.__dataclass_params__.frozen is True


def test_estimator_interface_exposes_counted_operations_and_reports() -> None:
    from cat.distributions.base import Distribution
    from cat.estimators.base import Estimator

    assert tuple(inspect.signature(Estimator.estimate).parameters) == (
        "self", "A", "n_A", "S", "n_S", "g_A", "step"
    )
    assert tuple(inspect.signature(Estimator.observe).parameters) == (
        "self", "A", "n_A", "g_A", "step"
    )
    assert tuple(inspect.signature(Estimator.report).parameters) == ("self",)
    assert tuple(inspect.signature(Distribution.conditional_mean).parameters) == (
        "self", "estimator", "A", "n_A", "S", "n_S", "g_A"
    )


def test_runtime_implementation_types_use_the_section_seven_public_names() -> None:
    expected = {
        "CATStep",
        "StepOutputs",
        "StepRecorder",
        "Estimator",
        "EstimateResult",
        "build_cat_step",
        "build_estimator",
    }
    assert expected <= set(cat.__all__)
    assert not {
        name
        for name in vars(cat)
        if any(term in name.lower() for term in ("mapping", "supportplan", "lifecycle"))
    }


def test_public_api_does_not_expose_typing_helpers() -> None:
    """Keep helper imports out of the top-level public module namespace."""

    assert "Any" not in vars(cat)


def test_flops_is_not_a_top_level_lazy_export() -> None:
    """Reject a top-level compatibility export for the flops submodule."""

    with pytest.raises(AttributeError):
        cat.__getattr__("flops")


def test_runtime_rejects_cpu_execution_and_cpu_tensor_fallbacks() -> None:
    """Require CUDA-only execution at both runner and estimator boundaries."""

    from cat.estimators import base as estimator_base
    from experiments import runner

    runner_source = inspect.getsource(runner.run_experiment)
    estimator_source = inspect.getsource(estimator_base.require_cuda_tensor)
    assert "only 'cuda' is supported" in runner_source
    assert "CPU fallback is unsupported" in estimator_source


def test_cat_construction_and_optimiser_boundaries_reject_cpu_execution() -> None:
    from cat.optimisers import base as optimiser_base
    from cat.step import build_cat_step

    step_source = inspect.getsource(build_cat_step)
    optimiser_source = inspect.getsource(optimiser_base)
    assert 'if device.type != "cuda"' in step_source
    assert "CPU fallback is unsupported" in optimiser_source


def test_optimiser_package_does_not_export_concrete_implementations() -> None:
    import cat.optimisers as optimisers

    assert not hasattr(optimisers, "AdamWOptimiser")
    assert not hasattr(optimisers, "ConditionalAdamOptimiser")
    assert not hasattr(optimisers, "SGDOptimiser")


def test_estimator_package_does_not_export_concrete_implementations() -> None:
    import cat.estimators as estimators

    assert not hasattr(estimators, "HistorySVDRidgeEstimator")
    assert not hasattr(estimators, "LowRankDiagonalEstimator")
    assert not hasattr(estimators, "ZeroEstimator")


@pytest.mark.parametrize(
    "name",
    [
        "DenseGlobalValues",
        "EstimateResult",
    ],
)
def test_helper_records_are_not_top_level_lazy_exports(name: str) -> None:
    """Keep concrete helper records inside cat.cat."""

    with pytest.raises(AttributeError):
        cat.__getattr__(name)


def test_build_cat_step_signature_is_explicit() -> None:
    """Require the current model and computation boundary."""
    assert tuple(inspect.signature(cat.build_cat_step).parameters) == (
        "model",
        "options",
        "selector",
        "estimator",
        "distribution",
        "loss_fn",
        "exact_values_fn",
        "recorder",
    )


def test_build_cat_step_signature_has_the_declared_typed_boundary() -> None:
    """Require every declared construction argument and the CATStep return type."""

    signature = inspect.signature(cat.build_cat_step)
    parameters = tuple(signature.parameters.values())
    assert parameters[0].name == "model"
    assert parameters[0].annotation == "torch.nn.Module"
    assert tuple(parameter.name for parameter in parameters[1:]) == (
        "options",
        "selector",
        "estimator",
        "distribution",
        "loss_fn",
        "exact_values_fn",
        "recorder",
    )
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in parameters[1:])
    assert signature.return_annotation == "CATStep"


def test_build_cat_step_is_exported_from_the_public_cat_package() -> None:
    """Keep the documented CAT construction entry point importable from cat."""

    from cat import build_cat_step

    assert build_cat_step is cat.build_cat_step


def test_reference_workload_binds_the_complete_public_cat_step_boundary() -> None:
    """Keep the reference workload wired through the typed CAT construction boundary."""

    from experiments.workloads._reference import build_public_cat_step

    source = inspect.getsource(build_public_cat_step)
    assert "cat_step = build_cat_step(" in source
    for argument in (
        "options=options",
        "selector=selector",
        "estimator=estimator",
        "distribution=distribution",
        "loss_fn=public_loss",
        "exact_values_fn=public_exact",
        "recorder=recorder",
    ):
        assert argument in source


def test_build_estimator_signature_has_the_declared_diagnostic_boundary() -> None:
    """Require the public estimator factory to expose only diagnostic inputs."""

    signature = inspect.signature(cat.build_estimator)
    assert tuple(signature.parameters) == (
        "options",
        "distribution",
        "dimension",
        "device",
        "seed",
        "conditional_variance",
        "conditional_trace",
        "unconditional_variance",
        "unconditional_trace",
        "gain",
    )
    assert signature.parameters["options"].annotation == "EstimatorOptions"
    assert signature.parameters["dimension"].annotation == "int"
    assert signature.parameters["device"].annotation == "torch.device"
    assert signature.parameters["seed"].annotation == "int"
    assert signature.return_annotation == "Estimator"
    for name in (
        "conditional_variance",
        "conditional_trace",
        "unconditional_variance",
        "unconditional_trace",
        "gain",
    ):
        assert signature.parameters[name].default is False


def test_non_lowrank_estimators_declare_variance_score_unavailable() -> None:
    """Keep variance-score reporting disabled for estimators without marginal scores."""

    from cat.estimators.known_law import KnownLawConditionalEstimator
    from cat.estimators.student_t_copula import StudentTCopulaEstimator
    from cat.estimators.vine_copula import VineCopulaEstimator

    for estimator in (
        KnownLawConditionalEstimator,
        StudentTCopulaEstimator,
        VineCopulaEstimator,
    ):
        assert estimator.variance_score_available is False


def test_estimators_expose_a_closed_interface() -> None:
    """Keep concrete estimators limited to the four lifecycle operations."""

    from cat.estimators.history_svd_ridge import HistorySVDRidgeEstimator
    from cat.estimators.lowrank_diagonal import LowRankDiagonalEstimator
    from cat.estimators.student_t_copula import StudentTCopulaEstimator
    from cat.estimators.temporal_fill import TemporalFillEstimator
    from cat.estimators.vine_copula import VineCopulaEstimator
    from cat.estimators.warmup_historical_mean import WarmupHistoricalMeanEstimator

    for estimator in (LowRankDiagonalEstimator, HistorySVDRidgeEstimator,
                      StudentTCopulaEstimator, VineCopulaEstimator,
                      TemporalFillEstimator, WarmupHistoricalMeanEstimator):
        public = {
            name for name, value in estimator.__dict__.items()
            if callable(value) and not name.startswith("_")
        }
        assert public <= {"estimate", "observe", "report", "snapshot_state"}


def test_estimator_is_the_abstract_estimation_interface() -> None:
    """Keep the estimator base as an abstract interface rather than a concrete route."""

    from abc import ABC
    from cat.estimators.base import Estimator

    assert issubclass(Estimator, ABC)
    assert inspect.isabstract(Estimator)
    assert {name for name, value in Estimator.__dict__.items() if getattr(value, "__isabstractmethod__", False)} == {
        "estimate",
        "observe",
        "report",
        "snapshot_state",
    }


def test_estimator_observation_signature_is_count_bearing() -> None:
    """Require exact active values and a keyword-only logical step for observation."""

    from cat.estimators.base import Estimator

    signature = inspect.signature(Estimator.observe)
    assert tuple(signature.parameters) == ("self", "A", "n_A", "g_A", "step")
    assert signature.parameters["step"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["step"].annotation == "int"
    assert signature.return_annotation == "None"


def test_estimator_has_no_public_telemetry_hook() -> None:
    """Estimator telemetry remains behind the CAT-owned private boundary."""

    from cat.estimators.base import Estimator

    assert "capture_step_telemetry" not in Estimator.__dict__
    assert "_capture_step_telemetry" not in Estimator.__dict__


def test_cat_step_exposes_only_execution_and_report_operations() -> None:
    """Keep CATStep internals behind its three declared public operations."""

    from cat.step import CATStep

    public_callables = {
        name for name, value in CATStep.__dict__.items()
        if callable(value) and not name.startswith("_")
    }
    assert public_callables == {
        "step", "report", "snapshot_state",
    }
    assert not any(
        name in CATStep.__dict__
        for name in (
            "selector", "options", "estimator", "recorder", "geometry",
            "optimiser",
            "last_selection", "last_estimate", "last_flop_facts",
            "resident_update_stream_tensors", "active_schedule_digest",
            "active_schedule_digest_device", "first_failed_step_device",
        )
    )
    assert {
        name for name in dir(CATStep)
        if name in {
            "selector", "options", "estimator", "optimiser", "recorder", "geometry",
            "last_selection", "last_estimate", "last_flop_facts",
            "resident_update_stream_tensors", "fatal_selector_status", "fatal_estimator_status",
            "execution_report", "selected_index_capacity", "energy_applicable",
            "set_selection_context", "clear_selection_context", "selection_is_full_active",
            "borrow_estimator_observation_workspace", "check_replay_device_failure",
        }
    } == set()


def test_report_value_rejects_non_string_mapping_keys() -> None:
    """Report conversion must not collapse distinct keys during string conversion."""

    from cat.step import _report_value

    with pytest.raises(CATConfigurationError, match="mapping keys must be strings"):
        _report_value({1: "integer", "1": "string"})


def test_report_value_returns_json_compatible_immutable_values() -> None:
    """Converted report values remain serialisable while rejecting mutation."""

    from cat.step import _report_value

    report = _report_value({"values": [1, {"nested": 2}]})
    assert json.loads(json.dumps(report)) == {"values": [1, {"nested": 2}]}
    with pytest.raises(TypeError, match="CAT reports are immutable"):
        report["values"].append(3)


def test_cat_reports_are_immutable_at_the_public_boundary() -> None:
    """Top-level CAT reports reject mutation as well as nested values."""

    from cat.step import _report_value

    report = _report_value({"completed_global_step": 1})
    with pytest.raises(TypeError, match="CAT reports are immutable"):
        report["completed_global_step"] = 2


def test_selector_exposes_only_selection_operation() -> None:
    """Keep selector scheduling and native buffers behind the CAT boundary."""

    from cat.selectors.base import SelectorEngine

    public_callables = {
        name for name, value in SelectorEngine.__dict__.items()
        if callable(value) and not name.startswith("_")
    }
    assert public_callables == {
        "select",
        "selection_is_full_active",
        "set_selection_context",
        "active_schedule_digest",
    }
    assert "clear_selection_context" not in SelectorEngine.__dict__


def test_step_recorder_hides_event_and_slot_controls() -> None:
    """Keep recorder lifecycle and raw CUDA event ownership private."""

    from cat.recording import StepRecorder

    public_callables = {
        name for name, value in StepRecorder.__dict__.items()
        if callable(value) and not name.startswith("_")
    }
    assert public_callables == {
        "begin_step", "begin_section", "add_flops", "write_value", "end_section", "end_step",
        "capture_exact", "exact_capture_for_step", "release_slot",
    }
    assert not any(
        name in StepRecorder.__dict__
        for name in (
            "begin_estimate_event", "record_estimate_operation_succeeded",
            "end_estimate_event", "begin_observe_event", "record_observe_operation_succeeded",
            "end_observe_event", "boundary_events", "estimate_events", "observe_events",
            "protocol_events",
        )
    )


def test_compact_index_domain_is_not_public() -> None:
    """Keep compact coordinate mapping private to CAT geometry setup."""

    import cat.index_domain as index_domain

    assert not hasattr(index_domain, "CompactIndexDomain")
    assert not hasattr(index_domain, "IndexRun")
    assert set(index_domain.__all__) == {"compact_domain", "domains_partition", "index_tensor"}


def test_sparse_optimiser_hides_alternate_mutation_routes() -> None:
    """Keep one public CAT application route on the sparse optimiser."""

    from cat.optimisers.base import SparseUpdateApplier

    public_callables = {
        name for name, value in SparseUpdateApplier.__dict__.items()
        if callable(value) and not name.startswith("_")
    }
    assert public_callables == {"apply_global_native_indexed"}


def test_estimator_conditional_variance_capability_defaults_false() -> None:
    """Keep conditional variance unavailable unless an estimator explicitly owns it."""

    from cat.estimators.base import Estimator
    from cat.estimators.known_law import KnownLawConditionalEstimator

    assert Estimator.conditional_variance_available is False
    assert KnownLawConditionalEstimator.conditional_variance_available is True


def test_no_claim_bearing_cat_path_constructs_dense_global_values() -> None:
    """The CAT construction path does not create dense global value carriers."""

    import cat.step as runtime_module

    source = inspect.getsource(runtime_module.build_cat_step)
    forbidden = "Dense" + "GlobalValues("

    assert forbidden not in source


def test_cat_application_uses_indexed_operands_without_dense_concatenation() -> None:
    """CAT applies parameter-local streams directly through indexed calls."""

    import cat.step as runtime_module

    source = inspect.getsource(runtime_module.CATStep._apply_update)
    assert "apply_global_native_indexed" in source
    assert "torch.cat" not in source
    assert "torch.stack" not in source
