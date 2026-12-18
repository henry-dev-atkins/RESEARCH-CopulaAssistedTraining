"""Schema-1.1 parser and pre-construction support tests."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, asdict, replace
import inspect
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from experiments import config as config_module
from experiments import runner
from experiments.config import (
    ConfigError,
    DataConfig,
    HeldoutGradientDiagnosticConfig,
    ModelConfig,
    ResolvedConfig,
    TrainingConfig,
    UseCaseConfig,
    _validate_cat_cross_fields,
    load_and_validate_config,
    load_toml,
    resolve_extends,
    serialize_resolved_toml_utf8,
    validate_resolved_config,
)
from diagnostics.graph_scaling import load_graph_scaling_config
from diagnostics.graph_scaling import GraphScalingConfig
from experiments.workloads._reference import loss_scale, public_cat_options


BASELINE_TIMING = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
CAT_TIMING = Path(
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml"
)
ZERO_CAT_TIMING = Path(
    "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml"
)
HELDOUT_PRODUCER_TIMING = Path("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
FASHION_MLP_TIMING = Path("configs/test-suite/fashion_mlp/reference_condition/experiment.toml")
VQC252_TIMING = Path("configs/test-suite/quantum_vqc/reference_condition/experiment.toml")
VQC252_VINE_TIMING = Path(
    "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml"
)
VQC120_TIMING = Path(
    "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml"
)
FULL_CONTROL_TIMING = Path("configs/paper-suite/synthetic_gradient_quadratic/full_exact_sgd/seed0/experiment.toml")
CIFAR10_KD_BASELINE_TIMING = Path("configs/test-suite/cifar10_kd/baseline_torch/experiment.toml")
CIFAR10_LOSS_SAMPLING_TIMING = Path(
    "configs/paper-suite/cifar10_loss_sampling/loss_prioritised_sampler_baseline_cpp/seed0/experiment.toml"
)
CIFAR10_RESNET18_TIMING = Path(
    "configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml"
)
FEDERATED_CIFAR10_TIMING = Path(
    "configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml"
)
MOVIELENS_TIMING = Path("configs/test-suite/movielens_dlrm/reference_condition/experiment.toml")
HELDOUT_GRADIENT_TIMING = Path("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml")
STUDENT_TIMING = Path(
    "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula"
    "/reference_condition/experiment.toml"
)
STUDENT_MNIST49_TIMING = Path(
    "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"
)
VINE_TIMING = Path(
    "configs/test-suite/non_gaussian/vine_d8_synthetic"
    "/reference_condition/experiment.toml"
)
MOE_TIMING = Path("configs/test-suite/moe_wikitext2/reference_condition/experiment.toml")
MOE_GLOBAL_PAPER = Path("configs/paper-suite/moe_wikitext2/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml")
MOE_STRATIFIED_PAPER = Path("configs/paper-suite/moe_wikitext2/cat_ar0p5_lre_random_parameter_cpp_kernel/seed0/experiment.toml")
current_FIXTURE_ROOT = Path("tests/fixtures/config/current")
HELDOUT_FIXTURE = current_FIXTURE_ROOT / "heldout/heldout.toml"
GRAPH_SCALING_FIXTURE = current_FIXTURE_ROOT / "graph_scaling/mask_after_backward.toml"

current_VALID_FIXTURES = (
    current_FIXTURE_ROOT / "gaussian/experiment.toml",
    current_FIXTURE_ROOT / "history/experiment.toml",
    current_FIXTURE_ROOT / "heldout_producer/experiment.toml",
    current_FIXTURE_ROOT / "heldout/experiment.toml",
    current_FIXTURE_ROOT / "vine/experiment.toml",
    Path(
        "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula"
        "/reference_condition/experiment.toml"
    ),
    Path(
        "configs/test-suite/non_gaussian/vine_d8_synthetic"
        "/reference_condition/experiment.toml"
    ),
)


def test_moe_schedule_accepts_global_and_stratified_only_for_expert_architectural_selection() -> None:
    """The two explicit MoE schedule laws load on their prescribed paper routes."""

    global_config = load_and_validate_config(MOE_GLOBAL_PAPER)
    stratified_config = load_and_validate_config(MOE_STRATIFIED_PAPER)
    assert global_config.cat.selector["schedule"] == "global"
    assert stratified_config.cat.selector["schedule"] == "stratified"


def test_moe_schedule_is_preserved_in_typed_public_selector_options() -> None:
    """The validated MoE schedule reaches the public selector construction boundary."""

    global_config = load_and_validate_config(MOE_GLOBAL_PAPER)
    stratified_config = load_and_validate_config(MOE_STRATIFIED_PAPER)
    global_config = replace(
        global_config,
        training=replace(global_config.training, steps_per_epoch=1),
    )
    stratified_config = replace(
        stratified_config,
        training=replace(stratified_config.training, steps_per_epoch=1),
    )
    _, global_selector, _, _ = public_cat_options(global_config)
    _, stratified_selector, _, _ = public_cat_options(stratified_config)
    assert global_selector.schedule == "global"
    assert stratified_selector.schedule == "stratified"


def test_federated_config_accepts_spec_serialization_literal() -> None:
    """The federated parser accepts the current specification's wire format name."""

    config = load_and_validate_config(FEDERATED_CIFAR10_TIMING)
    assert config.federated.serialization == "indexed_fp32"


def test_direct_generated_update_is_reserved_for_generated_update_protocols() -> None:
    """Keep direct generated updates out of ordinary differentiable workloads."""

    accepted = validate_resolved_config(_resolved_doc(STUDENT_TIMING), source_config=STUDENT_TIMING)
    assert accepted.training.loss == "direct_generated_update"
    generated = validate_resolved_config(_resolved_doc(FULL_CONTROL_TIMING), source_config=FULL_CONTROL_TIMING)
    assert generated.training.loss == "direct_generated_update"

    ordinary = _resolved_doc(BASELINE_TIMING)
    ordinary["training"]["loss"] = "direct_generated_update"
    with pytest.raises(ConfigError, match="reserved for generated-update diagnostics"):
        validate_resolved_config(ordinary, source_config=BASELINE_TIMING)


def test_student_target_has_closed_distribution_and_estimator_constants() -> None:
    """Pin the runnable Student target to its fixed probability-law constants."""

    config = load_and_validate_config(STUDENT_TIMING)
    assert config.cat.distribution == {
        "name": "student_t_copula",
        "student_t_copula": {
            "nu": 5,
            "uniform_clip": 1.0e-6,
            "conditional_samples": 64,
        },
    }
    assert config.cat.estimator == {
        "name": "student_t_copula",
        "student_t_copula": {
            "history_window": 256,
            "minimum_pair_support": 16,
            "refit_interval_steps": 1,
        },
    }


def test_moe_schedule_rejects_missing_invalid_and_inapplicable_values() -> None:
    """The parser rejects missing, invalid, and non-MoE schedule laws."""

    document = _resolved_doc(MOE_GLOBAL_PAPER)
    del document["CAT"]["selector"]["schedule"]
    with pytest.raises(ConfigError, match="explicit schedule"):
        validate_resolved_config(document, source_config=MOE_GLOBAL_PAPER)
    document = _resolved_doc(MOE_GLOBAL_PAPER)
    document["CAT"]["selector"]["schedule"] = "cyclic"
    with pytest.raises(ConfigError, match="global or stratified"):
        validate_resolved_config(document, source_config=MOE_GLOBAL_PAPER)
    document = _resolved_doc(CAT_TIMING)
    document["CAT"]["selector"]["schedule"] = "global"
    with pytest.raises(ConfigError, match="valid only"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_history_estimator_rejects_lowrank_settings() -> None:
    """History-SVD configuration cannot silently reuse the low-rank estimator table."""

    document = _doc(
        Path(
            "configs/paper-suite/linear_mnist/"
            "cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed0/experiment.toml"
        )
    )
    document["CAT"]["estimator"]["lowrank"] = dict(
        _doc(CAT_TIMING)["CAT"]["estimator"]["lowrank"]
    )
    with pytest.raises(ConfigError, match="history_svd_ridge has an invalid shape"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_variance_selector_requires_two_full_active_warmup_steps() -> None:
    """Partial covariance selection cannot start before two committed observations."""

    document = _resolved_doc(CAT_TIMING)
    document["CAT"]["selector"]["name"] = "max_var"
    document["CAT"]["warmup_steps"] = 1
    with pytest.raises(ConfigError, match="two full-active warmup steps"):
        validate_resolved_config(document, source_config=CAT_TIMING)

    document["CAT"]["warmup_steps"] = 2
    validate_resolved_config(document, source_config=CAT_TIMING)


def test_cat_closure_uses_the_closed_current_enum() -> None:
    """CAT closure validation accepts only parameter, gradient, or None."""

    source = inspect.getsource(config_module._validate_cat)
    assert '{"parameter", "gradient", "None"}' in source

    document = _resolved_doc(CAT_TIMING)
    document["CAT"]["closure"] = "unsupported"
    with pytest.raises(ConfigError, match="CAT.closure is unsupported"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_cat_compute_level_uses_the_closed_current_enum() -> None:
    """CAT compute validation accepts only dense, tensor, or cpp_kernel."""

    source = inspect.getsource(config_module._validate_cat)
    assert '{"dense", "tensor", "cpp_kernel"}' in source

    document = _resolved_doc(CAT_TIMING)
    document["CAT"]["compute_level"] = "unsupported"
    with pytest.raises(ConfigError, match="CAT.compute_level is unsupported"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_public_cat_options_keep_closure_and_compute_as_independent_execution_fields() -> None:
    """Typed CAT options preserve omission scope and exact implementation separately."""

    config = load_and_validate_config(CAT_TIMING)
    options, selector, estimator, distribution = public_cat_options(config)

    assert options.closure == config.cat.closure
    assert options.compute_level == config.cat.compute_level
    assert selector.name == config.cat.selector["name"]
    assert estimator.name == config.cat.estimator["name"]
    assert distribution.name == config.cat.distribution["name"]
    assert not hasattr(options, "claim_permission")


def test_cat_cross_field_validation_rejects_unauthorised_combinations() -> None:
    """Selector, estimator and distribution fields are validated as one contract."""

    def base(*, protocol: str = "mnist_linear") -> tuple[dict, dict]:
        return (
            {
                "enabled": True,
                "closure": "gradient",
                "compute_level": "cpp_kernel",
                "warmup_steps": 0,
                "active_ratio": 0.1,
                "selector": {"name": "random", "unit": "flat_parameter"},
                "estimator": {"name": "zero"},
            },
            {"protocol_id": protocol},
        )

    cases: list[tuple[dict, dict]] = []
    cat, use_case = base()
    cat["selector"] = {"name": "max_var", "unit": "flat_parameter"}
    cases.append((cat, use_case))
    cat, use_case = base(protocol="moe_wikitext2")
    cat.update({"closure": "parameter", "active_ratio": 0.25})
    cat["selector"] = {"name": "random_sparse_architectural", "unit": "expert"}
    cases.append((cat, use_case))
    cat, use_case = base(protocol="mnist_linear")
    cat["estimator"] = {"name": "student_t_copula"}
    cat["distribution"] = {"name": "student_t_copula"}
    cases.append((cat, use_case))
    cat, use_case = base(protocol="student_mnist49")
    cat["estimator"] = {"name": "student_t_copula"}
    cat["distribution"] = {"name": "student_t_copula"}
    cat["selector"] = {"name": "max_var", "unit": "flat_parameter"}
    cases.append((cat, use_case))
    cat, use_case = base()
    cat["distribution"] = {"name": "student_t_copula"}
    cases.append((cat, use_case))
    cat, use_case = base()
    cat["selector"] = {"name": "random_sparse_architectural", "unit": "coordinate"}
    cases.append((cat, use_case))
    cat, use_case = base(protocol="moe_wikitext2")
    cat["selector"] = {"name": "random_sparse_architectural", "unit": "expert"}
    cases.append((cat, use_case))
    cat, use_case = base()
    cat["selector"]["schedule"] = "global"
    cases.append((cat, use_case))
    cat, use_case = base()
    cat["selector"] = {"name": "cyclic", "unit": "expert"}
    cases.append((cat, use_case))

    for cat, use_case in cases:
        with pytest.raises(ConfigError):
            _validate_cat_cross_fields(
                use_case=use_case,
                cat=cat,
                optimizer={"rule": "sgd"},
                training={},
            )

current_INVALID_FIXTURES = (
    (current_FIXTURE_ROOT / "invalid/old_schema/experiment.toml", "unknown key"),
    (current_FIXTURE_ROOT / "invalid/unknown_root/experiment.toml", "unknown key"),
)
INSTRUMENTATION_INVENTORY_ROOTS = (
    Path("configs/paper-suite"),
    Path("configs/test-suite"),
    Path("configs/diagnostics/temporal_fill"),
)


def test_temporal_fill_rejects_a_gradient_closure() -> None:
    """Temporal-fill diagnostics cannot silently become neural gradient CAT runs."""

    path = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    document = _resolved_doc(path)
    document["CAT"]["closure"] = "gradient"

    with pytest.raises(ConfigError, match="temporal-fill requires closure='None'"):
        validate_resolved_config(document, source_config=path)


def test_temporal_fill_rejects_a_non_linear_mnist_use_case() -> None:
    path = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    document = _resolved_doc(path)
    document["use_case"] = {
        "name": "heldout_linear_mnist",
        "protocol_id": "heldout_linear_mnist",
    }

    with pytest.raises(ConfigError, match="linear_mnist use case"):
        validate_resolved_config(document, source_config=path)


def test_temporal_fill_rejects_non_dense_compute() -> None:
    path = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    document = _resolved_doc(path)
    document["CAT"]["compute_level"] = "tensor"

    with pytest.raises(ConfigError, match="compute_level='dense'"):
        validate_resolved_config(document, source_config=path)


def test_temporal_fill_rejects_an_unlisted_estimator() -> None:
    path = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    document = _resolved_doc(path)
    document["CAT"]["estimator"]["name"] = "history_svd_ridge"
    document["CAT"]["estimator"]["history"] = {
        "history_length": 8,
        "rank": 2,
        "ridge": 1e-6,
    }

    with pytest.raises(ConfigError, match="declared temporal-fill estimator"):
        validate_resolved_config(document, source_config=path)


def test_lowrank_requires_the_declared_gaussian_distribution() -> None:
    document = _doc(CAT_TIMING)
    document["CAT"].pop("distribution")

    with pytest.raises(ConfigError, match="lowrank_diagonal requires CAT.distribution"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("warmup_steps", 31, "warmup_steps=32"),
        ("active_ratio", 0.2, "active_ratio=0.1"),
    ),
)
def test_temporal_fill_requires_its_fixed_budget_and_warmup(
    field: str, value: object, message: str
) -> None:
    path = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    document = _resolved_doc(path)
    document["CAT"][field] = value

    with pytest.raises(ConfigError, match=message):
        validate_resolved_config(document, source_config=path)


def test_temporal_fill_requires_its_architectural_selector() -> None:
    path = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    document = _resolved_doc(path)
    document["CAT"]["selector"]["unit"] = "conv_out_channel"

    with pytest.raises(ConfigError, match="selector.unit='linear_row'"):
        validate_resolved_config(document, source_config=path)


def _instrumentation_case_name_from_route(route: str) -> str:
    """Return the closed instrumentation case name for one route."""

    if not route.startswith("static_support/"):
        return route
    parts = route.split("/")
    assert len(parts) == 5
    return f"{parts[1]}__{parts[2]}__{parts[3]}__{parts[4]}"


def _ordinary_time_claim_prefixes() -> dict[str, tuple[str, str, str]]:
    """Parse ordinary configs and return their required instrumentation prefixes."""

    prefixes: dict[str, tuple[str, str, str]] = {}
    for root in INSTRUMENTATION_INVENTORY_ROOTS:
        for path in sorted(root.rglob("*.toml")):
            config = load_and_validate_config(path)
            if isinstance(config, GraphScalingConfig):
                continue
            if not isinstance(config, ResolvedConfig):
                continue
            if config.cat is None and config.control is None:
                continue
            protocol_id = config.use_case.protocol_id
            if config.cat is None:
                control = config.control
                assert control is not None
                compute_level = "torch"
                if control.kind == "baseline_cpp":
                    compute_level = "cpp_kernel"
                route = f"{protocol_id}__{control.kind}"
                if (
                    protocol_id == "heldout_linear_mnist"
                    and control.kind == "producer"
                    and config.baseline_execution == "baseline_torch"
                ):
                    prefixes["heldout_linear_mnist__baseline_torch"] = (
                        protocol_id,
                        "heldout_linear_mnist__baseline_torch",
                        "torch",
                    )
            else:
                route = f"{protocol_id}__cat"
                compute_level = str(config.cat.compute_level)
            prefixes[_instrumentation_case_name_from_route(route)] = (
                protocol_id,
                route,
                compute_level,
            )
    return prefixes


def _doc(path: Path) -> dict:
    return dict(load_toml(path))


def _resolved_doc(path: Path) -> dict:
    return copy.deepcopy(resolve_extends(path, load_toml(path)))


@pytest.mark.parametrize("fixture", (BASELINE_TIMING, CAT_TIMING))
def test_current_configuration_shape_is_closed_at_each_implementation_boundary(
    fixture: Path,
) -> None:
    """Validate the current root and implementation tables before construction."""

    document = _resolved_doc(fixture)
    config = validate_resolved_config(document, source_config=fixture)

    assert set(document) <= config_module._ROOT_KEYS
    assert {"experiment", "use_case", "data", "model", "training", "optimizer"} <= set(document)
    assert set(document["experiment"]) <= {"seed", "device", "name"}
    assert set(document["use_case"]) == {"name", "protocol_id"}
    assert set(document["training"]) >= {"max_steps", "precision"}
    assert set(document["training"]["precision"]) == {"policy"}
    assert set(document["optimizer"]) >= {
        "rule", "learning_rate", "weight_decay", "grad_clip_norm",
        "grad_clip_scope", "weight_decay_mode", "weight_decay_scope", "lr_schedule",
    }
    if config.cat is None:
        assert set(document["control"]) <= {"kind", "compute_level"}
    else:
        assert set(document["CAT"]) >= {"enabled", "closure", "compute_level", "warmup_steps", "selector", "estimator"}
        assert set(document["CAT"]["selector"]) <= {"name", "unit", "schedule"}
        assert set(document["CAT"]["estimator"]) >= {"name"}
        distribution = document["CAT"].get("distribution")
        if distribution is not None:
            assert set(distribution) >= {"name"}
            assert set(distribution) <= {"name", "student_t_copula", "vine_copula"}


def test_vine_extension_120_is_rejected_as_an_unsupported_distribution_alias() -> None:
    document = _resolved_doc(VINE_TIMING)
    document["CAT"]["distribution"]["name"] = "vine_extension_120"

    with pytest.raises(ConfigError, match="CAT.distribution.name is unsupported"):
        validate_resolved_config(document, source_config=VINE_TIMING)


def test_incomplete_configuration_does_not_receive_scientific_defaults() -> None:
    document = _resolved_doc(BASELINE_TIMING)
    del document["training"]["epochs"]
    with pytest.raises(ConfigError, match="missing required key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)

    document = _resolved_doc(CAT_TIMING)
    del document["CAT"]["active_ratio"]
    with pytest.raises(ConfigError, match="active_ratio or active_count"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize(
    ("fixture", "protocol_id"),
    (
        (STUDENT_MNIST49_TIMING, "student_mnist49"),
        (VINE_TIMING, "vine_d8_synthetic"),
        (VQC252_VINE_TIMING, "quantum_vqc_vine_252"),
        (HELDOUT_PRODUCER_TIMING, "heldout_linear_mnist"),
        (HELDOUT_GRADIENT_TIMING, "heldout_linear_mnist"),
    ),
)
def test_named_validation_routes_bind_to_their_current_protocol(fixture: Path, protocol_id: str) -> None:
    """Keep named student, quantum-vine and held-out routes bound to one protocol."""

    config = load_and_validate_config(fixture)

    assert config.use_case.protocol_id == protocol_id
    if fixture == VQC252_VINE_TIMING:
        assert config.cat.selector["unit"] == "vqc_vine_window"
    elif fixture == STUDENT_MNIST49_TIMING:
        assert config.cat.selector["unit"] == "linear_row"
    elif fixture == VINE_TIMING:
        assert config.cat.selector["unit"] == "vine_d8_window"
    elif fixture == HELDOUT_PRODUCER_TIMING:
        assert config.control.kind == "producer"
    else:
        assert config.diagnostic.kind == "heldout_gradient"


def test_vision_protocols_have_explicit_runner_workload_bindings() -> None:
    """Keep each vision protocol bound to its own workload family."""

    source = inspect.getsource(runner._build_workload)
    expected = {
        "mnist_linear": "build_mnist_workload",
        "fashion_linear": "build_fashion_mnist_workload",
        "mnist_mlp": "build_mnist_workload",
        "fashion_mlp": "build_fashion_mnist_workload",
        "mnist_convnet": "build_mnist_workload",
        "fashion_convnet": "build_fashion_mnist_workload",
        "cifar10_resnet18": "build_cifar10_workload",
    }
    for protocol_id, builder in expected.items():
        assert f'"{protocol_id}"' in source
        assert builder in source


def _write_doc(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialize_resolved_toml_utf8(document))


def test_valid_committed_baseline_toml_parses_from_runner_authority() -> None:
    config = load_and_validate_config(BASELINE_TIMING)
    assert config.control.kind == "baseline_torch"
    assert config.cat is None


def test_baseline_control_does_not_enter_cat_condition_surface() -> None:
    document = _resolved_doc(BASELINE_TIMING)

    config = validate_resolved_config(document, source_config=BASELINE_TIMING)

    assert document["CAT"] == {"enabled": False}
    assert config.cat is None
    assert config.control.kind == "baseline_torch"


def test_missing_control_or_cat_is_rejected_before_condition_lookup() -> None:
    document = _resolved_doc(BASELINE_TIMING)
    document.pop("control")
    document.pop("CAT")

    with pytest.raises(ConfigError, match=r"one of \[control\] or \[CAT\] is required"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_unsupported_cat_condition_tuple_is_rejected() -> None:
    document = _resolved_doc(CAT_TIMING)
    document["CAT"]["selector"]["unit"] = "attention_head"

    with pytest.raises(ConfigError, match="unsupported CAT condition tuple"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_cat_condition_validation_has_no_fallback_branch() -> None:
    """Closed CAT combinations fail at the literal validator without fallback dispatch."""

    source = inspect.getsource(config_module.validate_resolved_config)
    assert "unsupported CAT condition tuple" in source
    assert "fallback" not in source.lower()


def test_cat_condition_rejection_uses_literal_tuple_membership() -> None:
    """Keep unsupported CAT combinations on the closed tuple boundary."""

    source = inspect.getsource(validate_resolved_config)
    assert "if condition not in ALLOWED_CONDITIONS:" in source
    assert "exclusion_reason" not in source
    assert "permission_matrix" not in source


def test_config_parser_has_no_runtime_cat_or_validation_dependencies() -> None:
    """Keep schema validation independent from CAT construction and evidence state."""

    source = Path("src/experiments/config.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(?:from|import)\s+(?:cat|torch)\b", source, re.MULTILINE)
    for forbidden in ("build_extension", "inspect.signature", "certificate", "permission_matrix"):
        assert forbidden not in source


def test_experiment_runtime_has_no_research_claim_classifier_or_permission_store(
    repository_root: Path,
) -> None:
    """Experiment runtime code does not classify claims or store permission matrices."""

    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (repository_root / "src" / "experiments").rglob("*.py")
    )
    forbidden = (
        "permission_matrix",
        "research_claim_classifier",
        "claim_classification",
        "claim_classifier",
        "permission_store",
    )
    assert not [term for term in forbidden if term in source]


def test_embedding_diagnostic_does_not_change_movielens_ownership() -> None:
    """The existing MovieLens dimension-tile condition remains the sole DLRM selector row."""

    config = load_and_validate_config(MOVIELENS_TIMING)
    assert config.use_case.protocol_id == "movielens_dlrm"
    assert config.cat.selector["unit"] == "embedding_dimension_tile"


@pytest.mark.parametrize("kind", ("full_exact", "producer", "teacher_prerequisite"))
def test_linear_mnist_rejects_control_kinds_owned_by_other_protocols(kind: str) -> None:
    document = _doc(BASELINE_TIMING)
    document["control"] = {"kind": kind}

    with pytest.raises(ConfigError) as exc_info:
        validate_resolved_config(
            document,
            source_config=BASELINE_TIMING,
        )

    message = str(exc_info.value)
    assert "mnist_linear" in message
    assert kind in message


def test_temporal_fill_lowrank_psd_policy_uses_declared_rescue_defaults() -> None:
    """The active temporal-fill LRE configuration keeps the declared PSD policy."""
    path = Path(
        "configs/diagnostics/temporal_fill/linear_mnist/"
        "lowrank_diagonal/seed0/experiment.toml"
    )
    config = load_and_validate_config(path)

    assert config.cat.estimator["psd"]["on_failure"] == "rescue"
    assert config.cat.estimator["psd"]["jitter_initial"] == pytest.approx(1e-6)
    assert config.cat.estimator["psd"]["project_small_matrices"] is True
    expected = {
        "jitter_multiplier": 10.0,
        "jitter_max": 1e-2,
        "d_min": 1e-8,
        "d_max": 1e6,
        "condition_warn": 1e8,
        "condition_fail": 1e12,
        "solve_clamp_fraction_warn": 0.05,
        "solve_clamp_fraction_fail": 0.50,
        "cond_var_abs_tol": 1e-10,
        "cond_var_rel_tol": 1e-6,
    }
    for name, value in expected.items():
        assert config.cat.estimator["psd"][name] == pytest.approx(value)


@pytest.mark.parametrize(
    ("path", "kind"),
    (
        (FULL_CONTROL_TIMING, "full_exact"),
        (HELDOUT_PRODUCER_TIMING, "producer"),
    ),
)
def test_allowed_special_control_fixtures_keep_their_control_kind(
    path: Path,
    kind: str,
) -> None:
    config = load_and_validate_config(path)

    assert config.control.kind == kind


def test_cifar10_kd_accepts_teacher_prerequisite_control_kind() -> None:
    document = _doc(CIFAR10_KD_BASELINE_TIMING)
    document["control"] = {"kind": "teacher_prerequisite"}

    config = validate_resolved_config(
        document,
        source_config=CIFAR10_KD_BASELINE_TIMING,
    )

    assert config.control.kind == "teacher_prerequisite"




def test_valid_committed_zero_cat_toml_is_distribution_free() -> None:
    config = load_and_validate_config(ZERO_CAT_TIMING)

    assert config.cat.estimator["name"] == "zero"
    assert config.cat.distribution is None




def test_zero_estimator_rejects_distribution_block() -> None:
    document = _doc(ZERO_CAT_TIMING)
    document["CAT"]["distribution"] = {"name": "gaussian_mvn", "mean": "cumulative"}

    with pytest.raises(ConfigError, match="distribution-free|unknown key"):
        validate_resolved_config(document, source_config=ZERO_CAT_TIMING)


@pytest.mark.parametrize("selector", ["max_var", "min_var"])
def test_zero_estimator_rejects_variance_selectors(selector: str) -> None:
    document = _doc(ZERO_CAT_TIMING)
    document["CAT"]["selector"]["name"] = selector

    with pytest.raises(ConfigError, match="Zero estimator"):
        validate_resolved_config(document, source_config=ZERO_CAT_TIMING)


def test_random_selector_requires_flat_parameter_coordinates() -> None:
    document = _doc(CAT_TIMING)
    document["CAT"]["selector"]["name"] = "random"

    with pytest.raises(ConfigError, match="random selector requires flat_parameter"):
        validate_resolved_config(
            document,
            source_config=CAT_TIMING,
        )


def test_random_sparse_architectural_rejects_flat_parameter_coordinates() -> None:
    document = load_toml(
        Path("configs/test-suite/synthetic_gradient_quadratic/reference_condition/experiment.toml")
    )
    document["CAT"]["selector"]["name"] = "random_sparse_architectural"

    with pytest.raises(ConfigError, match="natural aggregate selector unit"):
        validate_resolved_config(
            document,
            source_config=Path(
                "configs/test-suite/synthetic_gradient_quadratic/reference_condition/experiment.toml"
            ),
        )


def test_selector_rejects_aggregate_policy_table() -> None:
    """Aggregate selection remains an invariant route, not a configurable policy table."""

    document = _doc(CAT_TIMING)
    document["CAT"]["selector"]["aggregate"] = {"minimum_per_stratum": 1}

    with pytest.raises(ConfigError, match=r"unknown key\(s\) in CAT\.selector"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_lowrank_rank_zero_is_valid_for_lre() -> None:
    """LRE parser accepts the spec-permitted zero-rank state."""

    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["lowrank"]["r_max"] = 0

    config = validate_resolved_config(document, source_config=CAT_TIMING)

    assert config.cat.estimator["name"] == "lowrank_diagonal"
    assert config.cat.estimator["lowrank"]["r_max"] == 0



@pytest.mark.parametrize("value", (-1.0, 1.0, float("nan"), float("inf"), True))
@pytest.mark.parametrize("field", ("momentum", "beta1", "beta2"))
def test_optimizer_rejects_invalid_decay_coefficients(field: str, value: object) -> None:
    """Reject invalid optimiser coefficients through the resolved parser."""
    document = _doc(CAT_TIMING)
    if field != "momentum":
        document["optimizer"]["rule"] = "adamw"
        document["optimizer"].pop("momentum")
        document["optimizer"].update(beta1=0.9, beta2=0.999, eps=1e-8, adam_bias_correction=True)
    document["optimizer"][field] = value

    with pytest.raises(ConfigError, match=f"optimizer.{field}"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("field", ("weight_decay", "grad_clip_norm"))
@pytest.mark.parametrize("value", (-1.0, float("nan"), float("inf"), True))
def test_optimizer_rejects_invalid_nonnegative_scales(field: str, value: object) -> None:
    """Weight decay and clipping scales must be finite nonnegative numbers."""

    document = _doc(CAT_TIMING)
    document["optimizer"][field] = value

    with pytest.raises(ConfigError, match=f"optimizer.{field}"):
        validate_resolved_config(document, source_config=CAT_TIMING)
@pytest.mark.parametrize("value", (0.0, -1.0, float("nan"), float("inf"), True))
def test_optimizer_rejects_invalid_epsilon(value: object) -> None:
    """Reject nonpositive or nonfinite Adam epsilon before construction."""
    document = _doc(CAT_TIMING)
    document["optimizer"]["rule"] = "adamw"
    document["optimizer"].pop("momentum")
    document["optimizer"].update(beta1=0.9, beta2=0.999, eps=value, adam_bias_correction=True)

    with pytest.raises(ConfigError, match="optimizer.eps"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize(
                        ("changes", "field"),
                        (
                            ({"weight_decay_mode": "invalid"}, "weight_decay_mode"),
                            ({"weight_decay_scope": "invalid"}, "weight_decay_scope"),
                            ({"grad_clip_scope": "invalid"}, "grad_clip_scope"),
                            ({"weight_decay_mode": "coupled"}, "weight_decay_mode"),
                            ({"weight_decay_scope": "all_trainable"}, "weight_decay_scope"),
                            ({"grad_clip_scope": "exact_only"}, "grad_clip_scope"),
                        ),
                        )
def test_optimizer_rejects_incompatible_zero_scopes(changes: dict[str, str], field: str) -> None:
    """Zero decay and clipping must have matching inactive scopes."""
    document = _doc(CAT_TIMING)
    document["optimizer"].update(changes)

    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize(
                        ("field", "value"),
                            (("warmup_steps", -1),),
                        )
def test_cat_rejects_invalid_warmup_and_dense_materialisation(
                                                            field: str,
                                                            value: object,
                                                            monkeypatch: pytest.MonkeyPatch,
                                                            ) -> None:
    """Reject invalid CAT settings before model metadata or native setup."""
    document = _doc(CAT_TIMING)
    document["CAT"][field] = value

    def forbid_setup(*args: object, **kwargs: object) -> None:
        """Fail if invalid settings reach model metadata or native setup."""
        pytest.fail("invalid configuration reached model or native setup")

    monkeypatch.setattr(runner, "lowrank_memory_metadata_for_config", forbid_setup, raising=False)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", forbid_setup)
    with pytest.raises(ConfigError, match=f"CAT.{field}"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_lowrank_rank_rejects_negative_config() -> None:
    """LRE parser rejects negative rank before estimator construction."""

    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["lowrank"]["r_max"] = -1

    with pytest.raises(ConfigError, match="r_max"):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_lowrank_rank_rejects_workspace_saturation_boundary() -> None:
    """LRE preflight rejects the rank at and beyond the fixed 2*r_max+1 boundary."""

    document = _resolved_doc(CAT_TIMING)
    document["CAT"]["estimator"]["lowrank"]["r_max"] = 3925

    with pytest.raises(ConfigError, match=r"2 \* r_max \+ 1 < parameter_count"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("policy", ("fail", "rescue"))
def test_lowrank_psd_on_failure_accepts_native_policies(policy: str) -> None:
    """LRE parser accepts both native PSD failure policies."""

    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["psd"]["on_failure"] = policy

    config = validate_resolved_config(document, source_config=CAT_TIMING)

    assert config.cat.estimator["psd"]["on_failure"] == policy


def test_lowrank_psd_on_failure_rejects_unknown_policy() -> None:
    """LRE parser rejects unsupported PSD failure policy values."""

    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["psd"]["on_failure"] = "ignore"

    with pytest.raises(ConfigError, match="on_failure"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize(
                        ("field", "value"),
                        (
                            ("enabled", False), ("jitter_multiplier", 1.0),
                            ("d_min", 2e6), ("condition_warn", 2e12),
                            ("solve_clamp_fraction_warn", 0.6),
                            ("solve_clamp_fraction_fail", 1.1),
                        ),
                        )
def test_lowrank_psd_rejects_invalid_policy_relations(field: str, value: object) -> None:
    """Reject PSD settings whose bounds or policies contradict each other."""
    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["psd"][field] = value

    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("value", (-1.0, float("nan"), float("inf"), True))
@pytest.mark.parametrize(
                        ("table", "field"),
                        tuple(("lowrank", field) for field in (
                                "residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol",
                                "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol",
                                )) + tuple(("psd", field) for field in (
                                "jitter_initial", "jitter_multiplier", "jitter_max", "d_min", "d_max",
                                "condition_warn", "condition_fail", "solve_clamp_fraction_warn",
                                "solve_clamp_fraction_fail", "cond_var_abs_tol", "cond_var_rel_tol",
                                )),
                        )
def test_lowrank_psd_rejects_invalid_numeric_fields(table: str, field: str, value: object) -> None:
    """All lowrank and PSD numerical fields reject invalid scalar inputs."""
    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"][table][field] = value

    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_lowrank_psd_accepts_zero_tolerances_and_empty_jitter_sequence() -> None:
    """Zero tolerances and an empty rescue sequence remain explicit valid choices."""
    document = _doc(CAT_TIMING)
    lowrank = document["CAT"]["estimator"]["lowrank"]
    for field in (
                "residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol",
                "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol",
                ):
        lowrank[field] = 0.0
    psd = document["CAT"]["estimator"]["psd"]
    psd.update(d_min=0.0, jitter_max=0.0, solve_clamp_fraction_warn=0.0,
               solve_clamp_fraction_fail=0.0, cond_var_abs_tol=0.0, cond_var_rel_tol=0.0,
               project_small_matrices=False)

    config = validate_resolved_config(document, source_config=CAT_TIMING)

    assert config.cat.estimator["psd"]["jitter_max"] == 0.0


@pytest.mark.parametrize(
                        ("fixture", "field"),
                        ((CAT_TIMING, "student_t_copula"), (CAT_TIMING, "vine_copula"),
                         (current_FIXTURE_ROOT / "history/experiment.toml", "student_t_copula"),
                         (current_FIXTURE_ROOT / "history/experiment.toml", "vine_copula")),
                        )
def test_estimator_rejects_nonselected_tables(fixture: Path, field: str) -> None:
    """Reject inapplicable estimator tables even with the selected table present."""
    document = _resolved_doc(fixture)
    document["CAT"]["estimator"][field] = {}

    with pytest.raises(ConfigError, match="CAT.estimator"):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize(
                        ("fixture", "field"),
                        ((STUDENT_TIMING, "vine_copula"), (VINE_TIMING, "student_t_copula")),
                        )
def test_distribution_rejects_nonselected_tables(fixture: Path, field: str) -> None:
    """A selected copula cannot carry settings for another distribution."""
    document = _resolved_doc(fixture)
    document["CAT"]["distribution"][field] = {}

    with pytest.raises(ConfigError, match="CAT.distribution"):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize(
                        ("schedule", "field"),
                        (
                            ({"kind": "cosine", "min_learning_rate": 1.0}, "min_learning_rate"),
                            ({"kind": "linear_warmup_epochs_cosine", "warmup_epochs": 1,
                              "warmup_start_factor": 1.0, "min_learning_rate": 0.0}, "warmup_start_factor"),
                            ({"kind": "linear_warmup_epochs_cosine", "warmup_epochs": 1,
                              "warmup_start_factor": 0.0, "min_learning_rate": 1.0}, "min_learning_rate"),
                            ({"kind": "linear_warmup_fraction_linear_decay", "warmup_fraction": 1.0,
                              "start_learning_rate": 0.0, "final_learning_rate": 0.0}, "warmup_fraction"),
                        ),
                        )
def test_schedule_rejects_invalid_boundary_relations(schedule: dict[str, object], field: str) -> None:
    """Reject schedule endpoints inconsistent with the base rate or warmup law."""
    document = _doc(CAT_TIMING)
    document["optimizer"]["lr_schedule"] = schedule

    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_optimizer_requires_one_strict_learning_rate_schedule_table() -> None:
    """Require the base rate and its tagged schedule as one closed contract."""

    document = _doc(CAT_TIMING)
    del document["optimizer"]["lr_schedule"]

    with pytest.raises(ConfigError, match="optimizer.*lr_schedule"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("mutation", ("optimizer_extra", "schedule_extra", "schedule_kind"))
def test_optimizer_rejects_unknown_fields_and_schedule_kinds(mutation: str) -> None:
    """Keep optimizer fields and learning-rate schedules closed to the declared contract."""

    document = _doc(CAT_TIMING)
    if mutation == "optimizer_extra":
        document["optimizer"]["unexpected"] = 1
        expected = "unexpected"
    elif mutation == "schedule_extra":
        document["optimizer"]["lr_schedule"]["unexpected"] = 1
        expected = "unexpected"
    else:
        document["optimizer"]["lr_schedule"] = {"kind": "step"}
        expected = "unsupported optimizer.lr_schedule.kind"

    with pytest.raises(ConfigError, match=expected):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize(
    ("rule", "field"),
    (("sgd", "momentum"), ("momentum", "beta1"), ("adamw", "momentum")),
)
def test_optimizer_rejects_inapplicable_rule_fields(rule: str, field: str) -> None:
    """Optimizer tables must contain fields for the selected rule only."""

    document = _doc(CAT_TIMING)
    optimizer = document["optimizer"]
    optimizer["rule"] = rule
    if rule == "momentum":
        optimizer["momentum"] = 0.9
        optimizer.pop("beta1", None)
    elif rule == "adamw":
        optimizer.pop("momentum", None)
        optimizer.update(beta1=0.9, beta2=0.999, eps=1.0e-8, adam_bias_correction=True)
    optimizer[field] = 0.1 if field != "adam_bias_correction" else True

    with pytest.raises(ConfigError, match=f"optimizer.{field}"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("update_rule", ("momentum", "adamw"))
def test_optimizer_accepts_zero_momentum_and_betas(update_rule: str) -> None:
    """Zero coefficients remain valid for momentum and Adam."""
    document = _doc(CAT_TIMING)
    document["optimizer"]["rule"] = update_rule
    document["optimizer"]["momentum"] = 0.0
    if update_rule == "adamw":
        document["optimizer"].pop("momentum")
        document["optimizer"].update(beta1=0.0, beta2=0.0, eps=1e-8, adam_bias_correction=True)

    config = validate_resolved_config(document, source_config=CAT_TIMING)

    assert config.optimizer.rule == update_rule


@pytest.mark.parametrize(
                        ("fixture", "schedule"),
                        ((CIFAR10_KD_BASELINE_TIMING, {"kind": "cosine", "min_learning_rate": 1e-5}),
                         (MOE_TIMING, {"kind": "linear_warmup_epochs_cosine", "warmup_epochs": 5,
                                       "warmup_start_factor": 0.001, "min_learning_rate": 1e-5}),
                             ),
                        )
def test_schedule_accepts_valid_zero_endpoints(fixture: Path, schedule: dict[str, object]) -> None:
    """The schedule parser preserves valid zero endpoints and start factors."""
    document = _doc(fixture)
    document["optimizer"]["lr_schedule"] = schedule

    config = validate_resolved_config(document, source_config=fixture)

    assert {key: value for key, value in asdict(config.optimizer.lr_schedule).items() if value is not None} == schedule


@pytest.mark.parametrize(
    ("fixture", "schedule", "field"),
    (
        (BASELINE_TIMING, {"kind": "cosine", "min_learning_rate": 0.0}, "kind"),
        (MOE_TIMING, {"kind": "linear_warmup_epochs_cosine", "warmup_epochs": 4,
                      "warmup_start_factor": 0.001, "min_learning_rate": 1e-5}, "warmup_epochs"),
        (MOE_TIMING, {"kind": "linear_warmup_epochs_cosine", "warmup_epochs": 5,
                      "warmup_start_factor": 0.001, "min_learning_rate": 2e-5}, "min_learning_rate"),
        (Path("configs/test-suite/bert_glue_full/reference_condition/experiment.toml"),
         {"kind": "cosine", "min_learning_rate": 1e-5}, "kind"),
        (Path("configs/test-suite/bert_glue_full/reference_condition/experiment.toml"),
         {"kind": "linear_warmup_fraction_linear_decay", "warmup_fraction": 0.2,
          "start_learning_rate": 0.0, "final_learning_rate": 0.0}, "warmup_fraction"),
        (CIFAR10_KD_BASELINE_TIMING, {"kind": "constant"}, "kind"),
        (CIFAR10_KD_BASELINE_TIMING, {"kind": "cosine", "min_learning_rate": 2e-5}, "min_learning_rate"),
        (CIFAR10_LOSS_SAMPLING_TIMING, {"kind": "constant"}, "kind"),
        (CIFAR10_LOSS_SAMPLING_TIMING, {"kind": "cosine", "min_learning_rate": 2e-5}, "min_learning_rate"),
    ),
)
def test_schedule_is_owned_by_protocol(
    fixture: Path,
    schedule: dict[str, object],
    field: str,
) -> None:
    """Reject schedule families and fixed values outside each protocol card."""
    document = _resolved_doc(fixture)
    document["optimizer"]["lr_schedule"] = schedule

    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize(
    "fixture",
    (
        BASELINE_TIMING,
        MOE_TIMING,
        Path("configs/test-suite/bert_glue_full/reference_condition/experiment.toml"),
        CIFAR10_KD_BASELINE_TIMING,
        CIFAR10_LOSS_SAMPLING_TIMING,
    ),
)
def test_protocol_schedule_tuples_accept_exact_values(fixture: Path) -> None:
    """Accept each protocol's committed schedule tuple without rewriting it."""
    document = _resolved_doc(fixture)
    config = validate_resolved_config(document, source_config=fixture)
    assert {key: value for key, value in asdict(config.optimizer.lr_schedule).items() if value is not None} == document["optimizer"]["lr_schedule"]


@pytest.mark.parametrize("fixture", (BASELINE_TIMING, MOE_TIMING))
def test_protocol_precision_tuples_accept_exact_values(fixture: Path) -> None:
    """Accept the exact FP32 or WikiText mixed precision tuple."""
    document = _resolved_doc(fixture)
    config = validate_resolved_config(document, source_config=fixture)
    assert config.training.precision.policy == document["training"]["precision"]["policy"]


def test_allowed_condition_labels_are_literal_strings_not_boolean_fields() -> None:
    """Closed condition identities remain literal labels in the configuration contract."""

    assert config_module.ALLOWED_CONDITIONS
    assert all(
        all(type(component) is str for component in condition)
        for condition in config_module.ALLOWED_CONDITIONS
    )


@pytest.mark.parametrize(
    ("fixture", "policy"),
    (
        (BASELINE_TIMING, "fp16_mixed_static"),
        (MOE_TIMING, "fp32"),
    ),
)
def test_precision_policy_is_owned_by_protocol(
    fixture: Path,
    policy: str,
) -> None:
    """Reject the opposite precision family for ordinary and WikiText protocols."""
    document = _resolved_doc(fixture)
    document["training"]["precision"] = {"policy": policy}

    with pytest.raises(ConfigError, match="precision|protocol"):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize("fixture", (BASELINE_TIMING, MOE_TIMING))
def test_precision_table_rejects_inapplicable_fields(fixture: Path) -> None:
    """The precision table accepts only its declared policy field."""

    document = _resolved_doc(fixture)
    document["training"]["precision"]["loss_scale"] = 1024.0

    with pytest.raises(ConfigError, match="training.precision"):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize("location", ("training", "precision"))
def test_precision_rejects_free_form_autocast_and_scaler_keys(location: str) -> None:
    """Precision is controlled only by the closed policy field and fixed scale."""

    document = _doc(CAT_TIMING)
    target = document["training"] if location == "training" else document["training"]["precision"]
    target["use_amp" if location == "training" else "scaler"] = True

    with pytest.raises(ConfigError, match="training"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("fixture", (BASELINE_TIMING, MOE_TIMING))
def test_precision_rejects_tf32_for_both_protocol_families(fixture: Path) -> None:
    """Both precision families require TF32 to remain disabled."""
    document = _resolved_doc(fixture)
    document["training"]["allow_tf32"] = True

    with pytest.raises(ConfigError, match="allow_tf32|precision"):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize(
    ("policy", "expected"),
    (("fp32", 1.0), ("fp16_mixed_static", 1024.0)),
)
def test_precision_scale_is_code_owned(policy: str, expected: float) -> None:
    """Precision policy selects the fixed implementation scale without TOML input."""
    config = SimpleNamespace(
        training=SimpleNamespace(precision=SimpleNamespace(policy=policy))
    )

    assert loss_scale(config) == expected


@pytest.mark.parametrize("field", ("jitter_initial", "d_max", "condition_warn", "condition_fail"))
def test_lowrank_psd_rejects_zero_positive_bounds(field: str) -> None:
    """Strictly positive PSD bounds remain distinct from nonnegative tolerances."""
    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["psd"][field] = 0.0

    with pytest.raises(ConfigError, match=field):
        validate_resolved_config(document, source_config=CAT_TIMING)


def test_lowrank_psd_accepts_equal_ordered_bounds() -> None:
    """Ordered diagonal, condition and fraction bounds include equality."""
    document = _doc(CAT_TIMING)
    document["CAT"]["estimator"]["psd"].update(
                                            d_min=1.0, d_max=1.0,
                                            condition_warn=1.0, condition_fail=1.0,
                                            solve_clamp_fraction_warn=1.0,
                                            solve_clamp_fraction_fail=1.0,
                                            )

    assert validate_resolved_config(document, source_config=CAT_TIMING).cat is not None


def test_heldout_producer_declares_checkpoint_contract() -> None:
    config = load_and_validate_config(HELDOUT_PRODUCER_TIMING)
    assert config.use_case.protocol_id == "heldout_linear_mnist"
    assert config.training.snapshot_role == "heldout_gradient_producer"


def test_extends_resolution_deep_merges_ordered_parent_list(repository_root: Path) -> None:
    parent = _doc(BASELINE_TIMING)
    test_root = repository_root / "temp" / "tests" / f"extends_{uuid4().hex}"
    base = test_root / "base.toml"
    override = test_root / "override.toml"
    child = test_root / "child" / "experiment.toml"
    _write_doc(base, parent)
    _write_doc(override, {"experiment": {"seed": 5}, "training": {"max_steps": 3}})
    child.parent.mkdir(parents=True)
    child.write_text(
        'extends = ["../base.toml", "../override.toml"]\n[experiment]\nname = "extended_name"\nseed = 7\n',
        encoding="utf-8",
    )
    resolved = resolve_extends(child, load_toml(child))
    config = validate_resolved_config(resolved, source_config=child)
    assert config.experiment.name == "extended_name"
    assert config.experiment.seed == 7
    assert config.training.max_steps == 3
    assert config.training.precision.policy == "fp32"


def test_extends_rejects_scalar_parent(repository_root: Path) -> None:
    test_root = repository_root / "temp" / "tests" / f"extends_scalar_{uuid4().hex}"
    child = test_root / "experiment.toml"
    child.parent.mkdir(parents=True)
    child.write_text('extends = "base.toml"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="extends must be an ordered list"):
        resolve_extends(child, load_toml(child))


def test_extends_rejects_non_list_parent_value(repository_root: Path) -> None:
    test_root = repository_root / "temp" / "tests" / f"extends_non_list_{uuid4().hex}"
    child = test_root / "experiment.toml"
    child.parent.mkdir(parents=True)
    child.write_text("extends = 3\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="extends must be an ordered list"):
        resolve_extends(child, load_toml(child))


def test_extends_rejects_non_string_list_entry(repository_root: Path) -> None:
    test_root = repository_root / "temp" / "tests" / f"extends_non_string_{uuid4().hex}"
    child = test_root / "experiment.toml"
    child.parent.mkdir(parents=True)
    child.write_text("extends = [3]\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="extends entries must be relative string paths"):
        resolve_extends(child, load_toml(child))


def test_extends_rejects_absolute_parent(repository_root: Path) -> None:
    test_root = repository_root / "temp" / "tests" / f"extends_absolute_{uuid4().hex}"
    child = test_root / "experiment.toml"
    child.parent.mkdir(parents=True)
    child.write_text(f'extends = ["{BASELINE_TIMING.resolve().as_posix()}"]\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="extends entries must be relative"):
        resolve_extends(child, load_toml(child))


def test_extends_rejects_outside_repository_parent(repository_root: Path) -> None:
    test_root = repository_root / "temp" / "tests" / f"extends_outside_{uuid4().hex}"
    child = test_root / "experiment.toml"
    child.parent.mkdir(parents=True)
    child.write_text('extends = ["../../../../../outside.toml"]\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="extends entries must stay inside the repository"):
        resolve_extends(child, load_toml(child))


def test_extends_rejects_cycles(repository_root: Path) -> None:
    test_root = repository_root / "temp" / "tests" / f"extends_cycle_{uuid4().hex}"
    first = test_root / "first.toml"
    second = test_root / "second.toml"
    first.parent.mkdir(parents=True)
    first.write_text('extends = ["second.toml"]\n', encoding="utf-8")
    second.write_text('extends = ["first.toml"]\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="extends cycle detected"):
        resolve_extends(first, load_toml(first))


@pytest.mark.parametrize("schema", ["0.8", "0.9", "1.1"])
def test_rejects_removed_schema_version(schema: str) -> None:
    document = _doc(BASELINE_TIMING)
    document["schema_version"] = schema
    with pytest.raises(ConfigError, match=r"unknown key\(s\) in root: \['schema_version'\]"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_accepts_missing_schema_version() -> None:
    document = _doc(BASELINE_TIMING)
    assert isinstance(validate_resolved_config(document, source_config=BASELINE_TIMING), ResolvedConfig)


def test_rejects_removed_reproducibility_table() -> None:
    document = _doc(BASELINE_TIMING)
    document["reproducibility"] = {"seed_python": True}

    with pytest.raises(ConfigError, match=r"unknown key\(s\) in root: \['reproducibility'\]"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_rejects_removed_parity_override_table() -> None:
    """All-active parity tolerances remain fixed implementation constants."""

    document = _doc(BASELINE_TIMING)
    document["parity"] = {"absolute_tolerance": 1.0}

    with pytest.raises(ConfigError, match=r"unknown key\(s\) in root: \['parity'\]"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_all_active_parity_fixture_uses_fixed_specification_tolerances() -> None:
    """The direct all-active parity fixture keeps §11.2.1 tolerances literal."""

    source = Path("tests/workloads/test_cifar10_workload.py").read_text(encoding="utf-8")

    assert "rtol=1e-5, atol=1e-7" in source
    assert "rtol=4e-4, atol=4e-5" not in source


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_rejects_root_seed_outside_uint64_range(seed: int) -> None:
    document = _doc(BASELINE_TIMING)
    document["experiment"]["seed"] = seed

    with pytest.raises(ConfigError, match=r"experiment.seed must be in \[0, 2\^64\)"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


@pytest.mark.parametrize("seed", ["7", 7.0, True])
def test_rejects_non_integer_root_seed(seed: object) -> None:
    document = _doc(BASELINE_TIMING)
    document["experiment"]["seed"] = seed

    with pytest.raises(ConfigError, match="experiment.seed must be an integer"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_accepts_root_seed_uint64_edges() -> None:
    document = _doc(BASELINE_TIMING)
    document["experiment"]["seed"] = 0
    assert validate_resolved_config(document, source_config=BASELINE_TIMING).experiment.seed == 0

    document = _doc(BASELINE_TIMING)
    document["experiment"]["seed"] = 2**64 - 1
    assert validate_resolved_config(document, source_config=BASELINE_TIMING).experiment.seed == 2**64 - 1


def test_cat_cannot_define_a_second_configurable_seed() -> None:
    """The trajectory root is the only seed accepted by the closed schema."""

    document = _doc(BASELINE_TIMING)
    document["CAT"]["seed"] = 17

    with pytest.raises(ConfigError, match=r"unknown key\(s\) in CAT: \['seed'\]"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_data_subset_accepts_current_nested_contract() -> None:
    document = _doc(BASELINE_TIMING)
    document["data"]["subset"] = {
        "train_examples": 8,
        "val_examples": 4,
        "selection": "first_after_seeded_shuffle",
    }

    config = validate_resolved_config(document, source_config=BASELINE_TIMING)

    assert config.data is not None
    assert config.data.subset is not None
    assert config.data.subset.train_examples == 8
    assert config.data.subset.val_examples == 4
    assert config.data.subset.selection == "first_after_seeded_shuffle"


@pytest.mark.parametrize(
    "key",
    ["shortened_" + "train_rows", "shortened_" + "validation_rows"],
)
def test_data_rejects_old_top_level_subset_keys(key: str) -> None:
    document = _doc(BASELINE_TIMING)
    document["data"][key] = 1

    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


@pytest.mark.parametrize(
    ("subset", "message"),
    (
        (
            {"train_examples": 8, "val_examples": 4},
            "missing required key",
        ),
        (
            {
                "train_examples": 8,
                "val_examples": 4,
                "selection": "first",
            },
            "data.subset.selection",
        ),
        (
            {
                "train_examples": 0,
                "val_examples": 4,
                "selection": "first_after_seeded_shuffle",
            },
            "data.subset.train_examples",
        ),
    ),
)
def test_data_subset_rejects_malformed_nested_contract(
    subset: dict[str, object],
    message: str,
) -> None:
    document = _doc(BASELINE_TIMING)
    document["data"]["subset"] = subset

    with pytest.raises(ConfigError, match=message):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_rejects_unknown_root_key_and_run_table() -> None:
    document = _doc(BASELINE_TIMING)
    document["extra"] = True
    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)
    document = _doc(BASELINE_TIMING)
    document["run"] = {"mode": "timing"}
    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_model_card_rejects_unused_neural_field() -> None:
    """Closed model cards reject neural fields outside the declared protocol shape."""

    document = _doc(BASELINE_TIMING)
    document["model"]["hidden_units"] = 128
    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_test_suite_metadata_is_rejected_as_retired_root_metadata() -> None:
    document = _doc(BASELINE_TIMING)
    document["test_suite"] = {
        "paper_" + "sibling": "configs/paper-suite/linear_mnist/baseline_torch/seed0/experiment.toml",
    }

    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)




def test_rejects_legacy_measurement_table() -> None:
    document = _doc(BASELINE_TIMING)
    document["measurement"] = {"measurement_" + "runtype": "timing"}
    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_rejects_legacy_root_run_type() -> None:
    document = _doc(BASELINE_TIMING)
    document["run_type"] = "timing"
    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)




def test_run_experiment_has_no_public_product_selector() -> None:
    signature = inspect.signature(runner.run_experiment)
    source = inspect.getsource(runner.run_experiment)

    assert "product" not in signature.parameters
    assert "measurement_" + "runtype=product" not in source
    assert "required_artifacts_for_product(\n        product" not in source


def test_rejects_old_product_basename(tmp_path: Path) -> None:
    bad = tmp_path / ("timing" + ".toml")
    _write_doc(bad, _doc(BASELINE_TIMING))
    with pytest.raises(ConfigError, match="experiment.toml"):
        load_and_validate_config(bad)


def test_rejects_non_cuda_device() -> None:
    document = _doc(BASELINE_TIMING)
    document["experiment"]["device"] = "cpu"
    with pytest.raises(ConfigError, match="device"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)
    with pytest.raises(ConfigError, match="unsupported device"):
        load_and_validate_config(BASELINE_TIMING, device="cpu")


@pytest.mark.parametrize(
    "mutation",
    ("device", "precision", "estimator", "model", "protocol"),
)
def test_invalid_requested_implementation_fails_without_substitution(mutation: str) -> None:
    """Invalid implementation choices fail validation instead of selecting another route."""

    document = _doc(CAT_TIMING)
    if mutation == "device":
        document["experiment"]["device"] = "cpu"
    elif mutation == "precision":
        document["training"]["precision"] = {"policy": "fp16_mixed_static"}
    elif mutation == "estimator":
        document["CAT"]["estimator"]["name"] = "unsupported_estimator"
    elif mutation == "model":
        document["model"]["name"] = "unsupported_model"
    else:
        document["use_case"]["protocol_id"] = "unsupported_protocol"

    if mutation == "model":
        config = validate_resolved_config(document, source_config=CAT_TIMING)
        from cat.common import CATConfigurationError
        from experiments.workloads.mnist import _require_linear_image_config

        with pytest.raises(CATConfigurationError):
            _require_linear_image_config(config, allowed_use_cases={"linear_mnist"})
    else:
        with pytest.raises(ConfigError):
            validate_resolved_config(document, source_config=CAT_TIMING)


def test_inventory_mode_preserves_explicit_support_truth() -> None:
    # This formerly unsupported fixture is now one of the exact claim-bearing cells.
    load_and_validate_config(FASHION_MLP_TIMING)


def test_vqc252_static_support_uses_the_declared_parameter_shift_contract() -> None:
    config = load_and_validate_config(VQC252_TIMING)
    assert config.use_case.name == "quantum_vqc"
    assert config.use_case.protocol_id == "twomoons_vqc252"
    assert config.model is not None
    assert config.model.name == "vqc_252"
    assert config.quantum.parameter_shift is True


@pytest.mark.parametrize("selector", ["max_var", "min_var"])
def test_vqc252_rejects_variance_selector_substitution(selector: str) -> None:
    """VQC paper routes do not admit variance selectors."""

    document = copy.deepcopy(_doc(VQC252_TIMING))
    document["CAT"]["selector"]["name"] = selector

    with pytest.raises(ConfigError, match="VQC|random_sparse_architectural|selector"):
        validate_resolved_config(document, source_config=VQC252_TIMING)


def test_vqc252_vine_uses_parameter_shift_quantum_contract() -> None:
    document = copy.deepcopy(_doc(VQC252_VINE_TIMING))

    config = validate_resolved_config(document, source_config=VQC252_VINE_TIMING)

    assert config.use_case.protocol_id == "quantum_vqc_vine_252"
    assert config.quantum.parameter_shift is True


def test_vqc252_vine_uses_fixed_shot_and_sgd_contract() -> None:
    config = load_and_validate_config(VQC252_VINE_TIMING)

    assert config.quantum.shots_per_expectation == 1_000
    assert config.quantum.parameter_shift is True
    assert config.optimizer.rule == "sgd"
    assert config.optimizer.learning_rate == pytest.approx(0.01)
    assert config.optimizer.weight_decay == pytest.approx(0.0)
    assert config.optimizer.grad_clip_norm == pytest.approx(0.0)


def test_vqc120_uses_parameter_shift_quantum_contract() -> None:
    document = copy.deepcopy(_doc(VQC120_TIMING))

    config = validate_resolved_config(document, source_config=VQC120_TIMING)

    assert config.use_case.protocol_id == "synthetic_binary_vqc120"
    assert config.quantum.parameter_shift is True


def test_vqc252_rejects_gradient_method_quantum_spelling() -> None:
    document = copy.deepcopy(_doc(VQC252_TIMING))
    document["quantum"].pop("parameter_shift")
    document["quantum"]["gradient_method"] = "parameter_shift"

    with pytest.raises(ConfigError, match="quantum"):
        validate_resolved_config(document, source_config=VQC252_TIMING)


def test_vqc120_rejects_gradient_method_quantum_spelling() -> None:
    document = copy.deepcopy(_doc(VQC120_TIMING))
    document["quantum"].pop("parameter_shift")
    document["quantum"]["gradient_method"] = "parameter_shift"

    with pytest.raises(ConfigError, match="quantum"):
        validate_resolved_config(document, source_config=VQC120_TIMING)


def test_heldout_gradient_rejects_producer_path() -> None:
    document = copy.deepcopy(resolve_extends(HELDOUT_FIXTURE, load_toml(HELDOUT_FIXTURE)))
    document["diagnostic"]["heldout_gradient"]["producer_path"] = (
        "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
    )

    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=HELDOUT_FIXTURE)


def test_model_card_schema_is_protocol_specific() -> None:
    quantum = copy.deepcopy(_doc(VQC252_TIMING))
    quantum["quantum"].pop("shots_per_expectation")
    with pytest.raises(ConfigError, match="shots_per_expectation"):
        validate_resolved_config(quantum, source_config=VQC252_TIMING)

    linear = copy.deepcopy(_doc(BASELINE_TIMING))
    linear["quantum"] = {
        "backend": "vqc252_statevector_shots",
        "shots_per_expectation": 1000,
        "gradient_method": "parameter_shift",
    }
    with pytest.raises(ConfigError, match=r"\[quantum\] is unsupported"):
        validate_resolved_config(linear, source_config=BASELINE_TIMING)


@pytest.mark.parametrize(
    ("fixture", "backend"),
    (
        (VQC252_TIMING, "vqc120_statevector_shots"),
        (VQC120_TIMING, "vqc252_statevector_shots"),
    ),
)
def test_quantum_backend_is_declared_by_protocol_and_has_no_fallback_mode(
    fixture: Path,
    backend: str,
) -> None:
    """Quantum protocol validation rejects undeclared backend choices."""

    document = copy.deepcopy(_doc(fixture))
    document["quantum"]["backend"] = backend
    with pytest.raises(ConfigError, match="quantum.backend must be"):
        validate_resolved_config(document, source_config=fixture)


@pytest.mark.parametrize("active_ratio", (float("nan"), float("inf"), -0.5, 2.0))
def test_cat_active_ratio_rejects_invalid_values(active_ratio: float) -> None:
    document = copy.deepcopy(_doc(CAT_TIMING))
    document["CAT"]["active_ratio"] = active_ratio

    with pytest.raises(ConfigError, match="CAT.active_ratio"):
        validate_resolved_config(document, source_config=CAT_TIMING)


@pytest.mark.parametrize("budget", [{"active_count": 0}, {"active_count": 1, "active_ratio": 0.5}])
def test_cat_config_rejects_zero_and_dual_budget(budget: dict[str, object]) -> None:
    """Reject invalid configured budgets at the parser boundary."""
    document = copy.deepcopy(_doc(CAT_TIMING))
    document["CAT"].pop("active_ratio", None)
    document["CAT"].pop("active_count", None)
    document["CAT"].update(budget)
    with pytest.raises(ConfigError):
        validate_resolved_config(document, source_config=CAT_TIMING)

@pytest.mark.parametrize(
    ("fixture", "path"),
    (
        (CAT_TIMING, ("CAT", "distribution", "mean")),
        (CAT_TIMING, ("CAT", "estimator", "lowrank", "normalization")),
        (CAT_TIMING, ("CAT", "estimator", "lowrank", "update_policy")),
        (CAT_TIMING, ("CAT", "estimator", "lowrank", "projection_policy")),
        (CAT_TIMING, ("CAT", "estimator", "lowrank", "reducer")),
        (CAT_TIMING, ("CAT", "estimator", "psd", "enabled")),
        (MOE_TIMING, ("training", "precision", "loss_scale")),
    ),
)
def test_removed_nested_config_paths_are_rejected(
    fixture: Path,
    path: tuple[str, ...],
) -> None:
    """Each obsolete nested policy remains rejected by the closed parser shape."""
    document = _resolved_doc(fixture)
    current = document
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = {
        "mean": "cumulative",
        "normalization": "population",
        "update_policy": "cumulative_normalized_active_block",
        "projection_policy": "signed_core_qr_eigh_psd",
        "reducer": "signed_qr_eigh",
        "enabled": True,
        "loss_scale": 1024.0,
    }[path[-1]]

    with pytest.raises(ConfigError, match=path[-1]):
        validate_resolved_config(document, source_config=fixture)


def test_cat_rejects_ignored_estimator_subtables() -> None:
    document = _resolved_doc(ZERO_CAT_TIMING)
    document["CAT"]["estimator"]["lowrank"] = {"r_max": 1}

    with pytest.raises(ConfigError, match="accepts no nested"):
        validate_resolved_config(document, source_config=ZERO_CAT_TIMING)


def test_non_gaussian_nested_shapes_fail_closed() -> None:
    student = _resolved_doc(STUDENT_TIMING)
    student["CAT"]["distribution"].pop("student_t_copula")
    with pytest.raises(ConfigError, match="student_t_copula"):
        validate_resolved_config(student, source_config=STUDENT_TIMING)

    vine = _resolved_doc(VINE_TIMING)
    vine["CAT"]["estimator"]["vine_copula"]["history_window"] = 0
    with pytest.raises(ConfigError, match="history_window"):
        validate_resolved_config(vine, source_config=VINE_TIMING)


def test_non_gaussian_allowlists_are_closed_and_protocol_specific() -> None:
    """Only the two declared estimator families and their four protocols are accepted."""

    assert config_module._ESTIMATOR_NAMES >= {"student_t_copula", "vine_copula"}
    student = _resolved_doc(STUDENT_TIMING)
    student["use_case"]["name"] = "vine_d8_synthetic"
    student["use_case"]["protocol_id"] = "vine_d8_synthetic"
    with pytest.raises(ConfigError, match="not allowlisted"):
        validate_resolved_config(student, source_config=STUDENT_TIMING)

    vine = _resolved_doc(VINE_TIMING)
    vine["use_case"]["name"] = "student_mnist49"
    vine["use_case"]["protocol_id"] = "student_mnist49"
    vine["training"]["loss"] = "cross_entropy"
    with pytest.raises(ConfigError, match="not allowlisted"):
        validate_resolved_config(vine, source_config=VINE_TIMING)

    assert config_module._ESTIMATOR_NAMES.isdisjoint({"copula", "distribution", "general_copula"})



def test_heldout_gradient_root_and_scalar_contract_fails_closed() -> None:
    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["quantum"] = {}
    with pytest.raises(ConfigError, match="forbids root"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["diagnostic"]["heldout_gradient"]["snapshot_epoch"] = 3
    with pytest.raises(ConfigError, match="snapshot_epoch"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["diagnostic"]["heldout_gradient"]["exclude_from_paper_resources"] = False
    with pytest.raises(ConfigError, match="exclude_from_paper_resources"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["diagnostic"]["enabled"] = True
    with pytest.raises(ConfigError, match="enabled"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)


def test_heldout_gradient_has_no_ordinary_training_resource_sections() -> None:
    config = validate_resolved_config(
        _resolved_doc(HELDOUT_GRADIENT_TIMING),
        source_config=HELDOUT_GRADIENT_TIMING,
    )

    assert set(config.raw) == {"experiment", "use_case", "diagnostic"}
    assert config.data is None
    assert config.model is None
    assert config.training is None
    assert config.optimizer is None
    assert config.cat is None
    assert config.control is None
    assert config.federated is None
    assert config.quantum is None


def test_heldout_gradient_uses_frozen_typed_nested_config() -> None:
    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)

    config = validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)

    diagnostic = config.diagnostic.heldout_gradient
    assert isinstance(diagnostic, HeldoutGradientDiagnosticConfig)
    with pytest.raises(FrozenInstanceError):
        diagnostic.snapshot_epoch = 2


def test_resolved_config_exposes_frozen_typed_use_case_identity() -> None:
    config = load_and_validate_config(BASELINE_TIMING)

    assert isinstance(config.use_case, UseCaseConfig)
    assert config.use_case.name == "linear_mnist"
    assert config.use_case.protocol_id == "mnist_linear"
    with pytest.raises(FrozenInstanceError):
        config.use_case.name = "other"


def test_resolved_config_exposes_frozen_typed_data_identity() -> None:
    config = load_and_validate_config(BASELINE_TIMING)

    assert isinstance(config.data, DataConfig)
    assert config.data.dataset == "MNIST"
    assert config.data.batch_size == 256
    with pytest.raises(FrozenInstanceError):
        config.data.batch_size = 1


def test_resolved_config_exposes_frozen_typed_model_identity() -> None:
    config = load_and_validate_config(BASELINE_TIMING)

    assert isinstance(config.model, ModelConfig)
    assert config.model.name == "linear_classifier"
    assert config.model.hidden_dims == ()
    with pytest.raises(FrozenInstanceError):
        config.model.name = "other"


def test_resolved_config_exposes_frozen_typed_training_identity() -> None:
    config = load_and_validate_config(BASELINE_TIMING)

    assert isinstance(config.training, TrainingConfig)
    assert config.training.epochs == 10
    assert config.training.precision.policy == "fp32"
    with pytest.raises(FrozenInstanceError):
        config.training.epochs = 1


@pytest.mark.parametrize("kind", [None, "linear_mnist_temporal_fill"])
def test_heldout_gradient_requires_explicit_diagnostic_kind(kind: str | None) -> None:
    """Held-out diagnostics fail closed when their explicit kind is absent or changed."""

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    if kind is None:
        document["diagnostic"].pop("kind")
    else:
        document["diagnostic"]["kind"] = kind

    with pytest.raises(ConfigError):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)


def test_heldout_gradient_rejects_inapplicable_estimator_fields() -> None:
    """Held-out estimator fields must fail closed instead of being ignored."""
    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    heldout = document["diagnostic"]["heldout_gradient"]
    heldout["estimator"] = "zero"
    heldout["rank"] = 16
    with pytest.raises(ConfigError, match="unknown/inapplicable key"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    heldout = document["diagnostic"]["heldout_gradient"]
    heldout["history_length"] = 32
    with pytest.raises(ConfigError, match="unknown/inapplicable key"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)


@pytest.mark.parametrize("field", ["producer_seed", "sampling_seed"])
def test_heldout_gradient_rejects_separate_producer_seed_fields(field: str) -> None:
    """Held-out diagnostics use the experiment seed and reject alternate seed fields."""

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["diagnostic"]["heldout_gradient"][field] = 0

    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)


def test_heldout_gradient_rejects_redundant_inner_enabled_switch() -> None:
    """Held-out diagnostics have one enabled switch at the diagnostic table boundary."""

    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["diagnostic"]["heldout_gradient"]["enabled"] = True

    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)


@pytest.mark.parametrize(
    ("epochs", "expected_error"),
    (
        ([2, 1], "strictly increasing"),
        ([1, 1], "strictly increasing"),
        ([0, 1], "positive"),
        ([1, 11], "cannot exceed"),
    ),
)
def test_heldout_producer_snapshot_epochs_fail_closed(
    epochs: list[int],
    expected_error: str,
) -> None:
    """Producer snapshot epochs must be ordered, positive, and inside training.epochs."""

    document = _resolved_doc(HELDOUT_PRODUCER_TIMING)
    document["training"]["snapshot_epochs"] = epochs
    with pytest.raises(ConfigError, match=expected_error):
        validate_resolved_config(document, source_config=HELDOUT_PRODUCER_TIMING)


def test_heldout_producer_rejects_native_baseline_control() -> None:
    """Held-out producer ownership excludes the native baseline control."""

    document = _resolved_doc(HELDOUT_PRODUCER_TIMING)
    document["control"] = {"kind": "baseline_cpp", "compute_level": "cpp_kernel"}
    with pytest.raises(ConfigError, match="unsupported protocol-control pair"):
        validate_resolved_config(document, source_config=HELDOUT_PRODUCER_TIMING)


def test_heldout_producer_output_contract_has_no_native_or_latest_lookup_route() -> None:
    """Producer outputs use validated deterministic paths without timestamp or latest lookup."""

    source = inspect.getsource(runner.run_experiment)
    assert "_validate_run_output_root" in source
    assert "_run_result_path" in source
    assert "baseline_cpp" not in source
    assert "latest" not in source.lower()
    assert "datetime" not in source


@pytest.mark.parametrize(
    "injected",
    (
        ("run", {"mode": "diagnostic"}),
        ("experiment", {"mode": "diagnostic"}),
    ),
)
def test_heldout_route_rejects_mode_aliases(
    injected: tuple[str, dict[str, str]],
) -> None:
    """Held-out routing has no alternate mode or diagnostic subcommand field."""

    document = _resolved_doc(HELDOUT_PRODUCER_TIMING)
    section, value = injected
    document[section] = value
    with pytest.raises(ConfigError, match="unknown key"):
        validate_resolved_config(document, source_config=HELDOUT_PRODUCER_TIMING)


def test_ordinary_diagnostic_inventory_has_no_grid_variant() -> None:
    """The ordinary diagnostic allowlist contains no grid route."""

    assert config_module._ORDINARY_DIAGNOSTIC_KINDS == {
        "linear_mnist_temporal_fill",
        "linear_mnist_history",
    }



def test_heldout_gradient_rejects_ordinary_linear_mnist_use_case() -> None:
    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["use_case"]["name"] = "linear_mnist"
    document["use_case"]["protocol_id"] = "mnist_linear_v3"

    with pytest.raises(ConfigError, match="unsupported use_case/protocol_id pair"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)


@pytest.mark.parametrize(
    ("name", "protocol_id"),
    (
        ("linear_mnist", "heldout_linear_mnist_v3"),
        ("heldout_linear_mnist", "mnist_linear_v3"),
    ),
)
def test_heldout_gradient_rejects_partial_use_case_identity(
    name: str,
    protocol_id: str,
) -> None:
    document = _resolved_doc(HELDOUT_GRADIENT_TIMING)
    document["use_case"]["name"] = name
    document["use_case"]["protocol_id"] = protocol_id

    with pytest.raises(ConfigError, match="unsupported use_case/protocol_id pair"):
        validate_resolved_config(document, source_config=HELDOUT_GRADIENT_TIMING)




def test_lowrank_memory_preflight_requires_metadata() -> None:
    parsed = load_and_validate_config(CAT_TIMING)
    config = SimpleNamespace(
        cat=parsed.cat,
        training=parsed.training,
        experiment=parsed.experiment,
        use_case=UseCaseConfig(name="unknown", protocol_id="unknown_lowrank_protocol"),
        model=ModelConfig("unknown", None, None, None, None, None),
    )

    with pytest.raises(runner.CATConfigurationError, match="workload memory metadata"):
        runner._preflight_lowrank_memory_fit(config)


def test_lowrank_memory_preflight_rejects_malformed_lowrank_without_a_rank_default() -> None:
    """Memory preflight must not substitute a rank for malformed settings."""
    parsed = load_and_validate_config(CAT_TIMING)
    config = SimpleNamespace(
        cat=SimpleNamespace(
            enabled=True,
            estimator={"name": "lowrank_diagonal", "lowrank": "invalid"},
            active_ratio=1.0,
        ),
        training=parsed.training,
        experiment=parsed.experiment,
        lowrank_memory_metadata={
            "protocol_id": "mnist_linear_v3",
            "model_id": "linear",
            "parameter_count": 16,
            "dtype_bytes": 4,
            "metadata_source": "test",
        },
    )

    with pytest.raises(runner.CATConfigurationError, match="configured lowrank table"):
        runner._preflight_lowrank_memory_fit(config)


@pytest.mark.parametrize(
    ("metadata", "message"),
    (
        (
            {
                "protocol_id": "mnist_linear_v3",
                "model_id": "linear",
                "dtype_bytes": 4,
                "metadata_source": "test",
            },
            "parameter_count",
        ),
        (
            {
                "protocol_id": "mnist_linear_v3",
                "model_id": "linear",
                "parameter_count": 0,
                "dtype_bytes": 4,
                "metadata_source": "test",
            },
            "positive parameter_count",
        ),
        (
            {
                "protocol_id": "mnist_linear_v3",
                "model_id": "linear",
                "parameter_count": -1,
                "dtype_bytes": 4,
                "metadata_source": "test",
            },
            "positive parameter_count",
        ),
        (
            {
                "protocol_id": "mnist_linear_v3",
                "model_id": "linear",
                "parameter_count": 1,
                "dtype_bytes": 0,
                "metadata_source": "test",
            },
            "dtype_bytes",
        ),
    ),
)

def test_lowrank_memory_preflight_rejects_invalid_metadata(
    metadata: dict[str, object],
    message: str,
) -> None:
    parsed = load_and_validate_config(CAT_TIMING)
    config = SimpleNamespace(
        cat=parsed.cat,
        training=parsed.training,
        experiment=parsed.experiment,
        lowrank_memory_metadata=metadata,
    )

    with pytest.raises(runner.CATConfigurationError, match=message):
        runner._preflight_lowrank_memory_fit(config)


def test_lowrank_memory_preflight_passes_configured_history_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker estimates the same history allocation that CAT will construct."""

    parsed = load_and_validate_config(CAT_TIMING)
    captured: dict[str, object] = {}

    def estimate_capacity(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(required_bytes=1)

    from cat.estimators import lowrank_diagonal

    monkeypatch.setattr(lowrank_diagonal, "estimate_lowrank_memory_capacity", estimate_capacity)
    monkeypatch.setattr(runner, "_cuda_device_budget_bytes", lambda _config: 1)

    runner._preflight_lowrank_memory_fit(parsed)

    options = public_cat_options(parsed)[2]
    assert captured["observation_history_capacity"] == options.lowrank.observation_history_capacity


@pytest.mark.parametrize(
    ("full_active", "expected_regime"),
    ((False, "may_be_partial"), (True, "always_all_active")),
)
def test_lowrank_memory_preflight_uses_parser_known_active_count_geometry(
    monkeypatch: pytest.MonkeyPatch,
    full_active: bool,
    expected_regime: str,
) -> None:
    """Preflight uses candidate geometry produced by the real config parser."""

    parsed = load_and_validate_config(CAT_TIMING)
    candidate_count = parsed.cat.parser_known_candidate_count
    assert candidate_count is not None and candidate_count > 3
    document = _resolved_doc(CAT_TIMING)
    document["CAT"].pop("active_ratio")
    document["CAT"]["active_count"] = candidate_count if full_active else 3
    parsed = validate_resolved_config(document, source_config=CAT_TIMING)
    captured: dict[str, object] = {}

    def estimate_capacity(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(required_bytes=1)

    from cat.estimators import lowrank_diagonal

    monkeypatch.setattr(lowrank_diagonal, "estimate_lowrank_memory_capacity", estimate_capacity)
    monkeypatch.setattr(runner, "_cuda_device_budget_bytes", lambda _config: 1)
    runner._preflight_lowrank_memory_fit(parsed)

    assert captured["active_set_regime"] == expected_regime


def test_lowrank_memory_preflight_rejects_active_count_without_parser_geometry() -> None:
    """Preflight rejects an active-count route when candidate geometry is unknown."""

    parsed = load_and_validate_config(CAT_TIMING)
    config = replace(
        parsed,
        cat=replace(
            parsed.cat,
            active_ratio=None,
            active_count=3,
            parser_known_candidate_count=None,
        ),
    )

    with pytest.raises(runner.CATConfigurationError, match="candidate-count metadata"):
        runner._preflight_lowrank_memory_fit(config)


@pytest.mark.parametrize(
    ("source", "expected"),
    ((VQC252_TIMING, 252), (VQC120_TIMING, 120)),
)
def test_parser_knows_quantum_parameter_candidate_count_before_model_build(
    source: Path,
    expected: int,
) -> None:
    """Quantum selector geometry is known from the closed protocol model card."""

    parsed = load_and_validate_config(source)

    assert parsed.cat.parser_known_candidate_count == expected


def test_lowrank_memory_preflight_rejects_insufficient_cuda_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An undersized device budget fails before a workload is constructed."""

    parsed = load_and_validate_config(CAT_TIMING)
    from cat.estimators import lowrank_diagonal

    monkeypatch.setattr(
        lowrank_diagonal,
        "estimate_lowrank_memory_capacity",
        lambda **_kwargs: SimpleNamespace(required_bytes=1),
    )
    monkeypatch.setattr(runner, "_cuda_device_budget_bytes", lambda _config: 0)

    with pytest.raises(runner.CATConfigurationError, match="required_bytes=|device_budget_bytes="):
        runner._preflight_lowrank_memory_fit(parsed)



def test_lowrank_memory_metadata_covers_active_build_workload_protocols() -> None:
    from experiments.workloads import lowrank_memory_metadata_for_config

    protocols = {
        "synthetic_gradient_variance", "synthetic_gradient_quadratic", "synthetic_gradient_toeplitz",
        "synthetic_heavy_tail_copula", "vine_d8_synthetic",
    }
    assert protocols
    for protocol_id in sorted(protocols):
        config = SimpleNamespace(
                use_case=UseCaseConfig(name=protocol_id, protocol_id=protocol_id),
            model=ModelConfig(protocol_id, None, None, None, 64, 64),
        )
        metadata = lowrank_memory_metadata_for_config(config)
        assert metadata.protocol_id == protocol_id
        assert metadata.parameter_count > 0
        assert metadata.dtype_bytes > 0
        assert metadata.metadata_source




def test_vqc252_public_runner_dispatches_to_quantum_module(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.workloads import quantum

    sentinel = object()
    monkeypatch.setattr(quantum, "build_quantum_workload", lambda config: sentinel)
    assert runner._build_workload(load_and_validate_config(VQC252_TIMING)) is sentinel
def test_canonical_serialisation_round_trips_resolved_values() -> None:
    payload = serialize_resolved_toml_utf8(_doc(CAT_TIMING))
    reparsed = tomllib.loads(payload.decode("utf-8"))
    assert validate_resolved_config(reparsed, source_config=CAT_TIMING).experiment.device == "cuda"


@pytest.mark.parametrize("fixture_path", current_VALID_FIXTURES)
def test_current_fixture_tree_valid_cases_parse(fixture_path: Path) -> None:
    config = load_and_validate_config(fixture_path)

    assert isinstance(config, ResolvedConfig)
    assert config.experiment.device == "cuda"


@pytest.mark.parametrize(("fixture_path", "message"), current_INVALID_FIXTURES)
def test_current_fixture_tree_invalid_cases_fail(fixture_path: Path, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_and_validate_config(fixture_path)


def test_current_closed_kind_fixtures_use_owning_validators() -> None:
    assert load_and_validate_config(HELDOUT_FIXTURE).diagnostic is not None
    graph = load_graph_scaling_config(GRAPH_SCALING_FIXTURE)
    assert graph.algorithm == "mask_after_backward"
    assert load_graph_scaling_config(GRAPH_SCALING_FIXTURE).algorithm == graph.algorithm


def test_current_malformed_validation_root_fails_before_execution(
    repository_root: Path,
) -> None:
    bad = repository_root / "temp" / "tests" / f"bad_validation_{uuid4().hex}.toml"
    _write_doc(bad, {"schema_version": "1.1", "validation": {"kind": "unknown"}})
    with pytest.raises(ValueError, match="unknown key|validation.kind|instrumentation|FLOP"):
        load_and_validate_config(bad)


@pytest.mark.parametrize(
    "path_value",
    (
        "C:/datasets/mnist",
        "//server/share/mnist",
        "",
        "../outside",
        "data/../outside",
    ),
)
def test_scientific_data_paths_reject_absolute_and_escaping_values(path_value: str) -> None:
    document = _doc(BASELINE_TIMING)
    document["data"]["root"] = path_value

    with pytest.raises(ConfigError, match="data.root"):
        validate_resolved_config(document, source_config=BASELINE_TIMING)


def test_scientific_data_paths_accept_valid_repo_relative_values() -> None:
    document = _doc(BASELINE_TIMING)
    document["data"]["root"] = "data/mnist"
    document["data"]["prepared_manifest"] = "data/mnist/prepared_manifest.json"

    config = validate_resolved_config(document, source_config=BASELINE_TIMING)

    assert config.data is not None
    assert config.data.root == "data/mnist"
