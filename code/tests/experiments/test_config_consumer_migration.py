"""CFG1 checks for closed parser signatures and typed schedule consumers."""

from __future__ import annotations

import inspect
from typing import get_type_hints
from types import SimpleNamespace
from dataclasses import replace

import pytest

from cat.common import CATConfigurationError
from cat.options import (
    AnalyticGaussianOptions,
    CATOptions,
    ConstantSchedule,
    CosineSchedule,
    DistributionOptions,
    EstimatorOptions,
    HistoryOptions,
    LowRankOptions,
    OptimizerOptions,
    PSDOptions,
    SelectorOptions,
    StudentDistributionOptions,
    StudentEstimatorOptions,
    VineDistributionOptions,
    VineEstimatorOptions,
    FractionWarmupLinearSchedule,
)
from cat.optimisers.schedule import resolve_learning_rate
from experiments.config import (
    ConfigError,
    _validate_optimizer,
    load_and_validate_config,
    validate_resolved_config,
)
from experiments.workloads._reference import cat_options, estimator_options


def test_public_config_consumers_use_typed_options() -> None:
    """Configuration consumers use typed CAT option builders."""

    assert get_type_hints(cat_options)["return"] is CATOptions
    assert "EstimatorOptions" in inspect.getsource(estimator_options)


def _optimizer() -> OptimizerOptions:
    return OptimizerOptions(
        rule="sgd",
        learning_rate=1.0,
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


def test_consumer_migration_uses_typed_schedule() -> None:
    assert resolve_learning_rate(_optimizer(), completed_optimizer_steps=0, planned_optimizer_steps=1) == 1.0


def test_constant_schedule_rejects_inapplicable_fields() -> None:
    """Keep constant schedule TOML records closed to their one field."""

    optimizer = {
        "rule": "sgd",
        "learning_rate": 1.0,
        "weight_decay": 0.0,
        "grad_clip_norm": 0.0,
        "grad_clip_scope": "none",
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "lr_schedule": {"kind": "constant", "min_learning_rate": 0.1},
    }

    with pytest.raises(ConfigError, match="optimizer.lr_schedule"):
        _validate_optimizer(optimizer, training={})


@pytest.mark.parametrize(
    "schedule,field",
    (
        (CosineSchedule, "min_learning_rate"),
        (FractionWarmupLinearSchedule, "final_learning_rate"),
    ),
)
def test_schedule_options_reject_negative_learning_rates(schedule: object, field: str) -> None:
    """Keep public learning-rate schedule values non-negative."""

    with pytest.raises(ValueError, match=field):
        if schedule is CosineSchedule:
            CosineSchedule(kind="cosine", min_learning_rate=-1.0)
        else:
            FractionWarmupLinearSchedule(
                kind="linear_warmup_fraction_linear_decay",
                warmup_fraction=0.5,
                start_learning_rate=0.0,
                final_learning_rate=-1.0,
            )


@pytest.mark.parametrize(
    "kwargs,field",
    (
        ({"name": "zero", "lowrank": LowRankOptions()}, "lowrank"),
        ({"name": "lowrank_diagonal"}, "lowrank"),
    ),
)
def test_estimator_options_reject_inapplicable_or_missing_records(
    kwargs: dict[str, object], field: str
) -> None:
    """Require each estimator tag to own exactly its applicable records."""

    with pytest.raises(ValueError, match=field):
        EstimatorOptions(**kwargs)


def test_history_config_binds_the_fixed_spec_psd_policy() -> None:
    """Online History-SVD uses the fixed PSD policy without a TOML psd table."""

    config = load_and_validate_config(
        "configs/paper-suite/linear_mnist/"
        "cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed0/experiment.toml"
    )
    assert config.cat is not None
    estimator = estimator_options(config)

    assert estimator.name == "history_svd_ridge"
    assert estimator.history == HistoryOptions(history_length=256, rank=16, ridge=1.0e-6)
    assert estimator.psd == PSDOptions(
        on_failure="rescue",
        jitter_initial=1.0e-6,
        jitter_multiplier=10.0,
        jitter_max=1.0e-2,
        d_min=1.0e-8,
        d_max=1.0e6,
        condition_warn=1.0e8,
        condition_fail=1.0e12,
        solve_clamp_fraction_warn=0.05,
        solve_clamp_fraction_fail=0.50,
        cond_var_abs_tol=1.0e-10,
        cond_var_rel_tol=1.0e-6,
        project_small_matrices=True,
    )


@pytest.mark.parametrize(
    "kwargs,field",
    (
        ({"name": None, "student_t_copula": StudentDistributionOptions()}, "student_t_copula"),
        ({"name": "student_t_copula"}, "student_t_copula"),
        ({"name": "vine_copula", "student_t_copula": StudentDistributionOptions()}, "student_t_copula"),
    ),
)
def test_distribution_options_reject_inapplicable_or_missing_records(
    kwargs: dict[str, object], field: str
) -> None:
    """Require each probability-law tag to own exactly one law record."""

    with pytest.raises(ValueError, match=field):
        DistributionOptions(**kwargs)


@pytest.mark.parametrize(
    "kwargs,field",
    (
        ({"seed": True}, "seed"),
        ({"active_ratio": 0.0}, "active_ratio"),
        ({"optimizer": {"rule": "sgd"}}, "optimizer"),
    ),
)
def test_cat_options_reject_invalid_public_values(
    kwargs: dict[str, object], field: str
) -> None:
    """Keep CAT setup records inside their closed public contract."""

    values: dict[str, object] = {
        "seed": 0,
        "closure": "gradient",
        "compute_level": "tensor",
        "planned_steps": 1,
        "active_ratio": 0.5,
        "optimizer": _optimizer(),
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=field):
        CATOptions(**values)


def test_cat_options_owns_typed_execution_controls() -> None:
    """CAT setup records expose the typed capacity and precision controls."""

    fields = set(CATOptions.__dataclass_fields__)
    assert {"max_batch_size", "max_sequence_length", "precision_policy"}.issubset(fields)


@pytest.mark.parametrize(
    "updates,field",
    (
        ({"rule": "unsupported"}, "rule"),
        ({"weight_decay": 1.0, "weight_decay_mode": "none"}, "weight_decay_mode"),
        ({"grad_clip_norm": 1.0, "grad_clip_scope": "none"}, "grad_clip_scope"),
        ({"rule": "momentum", "momentum": None}, "momentum"),
        ({"rule": "adamw", "beta1": None}, "beta1"),
    ),
)
def test_optimizer_options_reject_invalid_public_combinations(
    updates: dict[str, object],
    field: str,
) -> None:
    """Match public optimiser construction to closed parser combinations."""

    values = {
        field_name: getattr(_optimizer(), field_name)
        for field_name in OptimizerOptions.__dataclass_fields__
    }
    values.update(updates)
    with pytest.raises(ValueError, match=field):
        OptimizerOptions(**values)


@pytest.mark.parametrize(
    "kwargs,field",
    (
        ({"name": "unknown", "unit": "coordinate"}, "name"),
        ({"name": "random", "unit": "unknown"}, "unit"),
        ({"name": "random", "unit": "flat_parameter", "schedule": "unknown"}, "schedule"),
    ),
)
def test_selector_options_reject_invalid_public_values(
    kwargs: dict[str, str],
    field: str,
) -> None:
    """Keep public selector labels inside the parser vocabulary."""

    with pytest.raises(ValueError, match=field):
        SelectorOptions(**kwargs)


def test_parser_signatures_are_closed() -> None:
    assert tuple(inspect.signature(load_and_validate_config).parameters) == ("path", "device")
    assert tuple(inspect.signature(validate_resolved_config).parameters) == (
        "document", "source_config"
    )


def test_shared_cat_options_rejects_missing_optimiser_control() -> None:
    """Require every optimiser control in the validated workload input."""

    config = SimpleNamespace(
        cat={"closure": "gradient", "compute_level": "tensor", "warmup_steps": 0},
        optimizer={
            "rule": "sgd",
            "learning_rate": 1.0,
            "weight_decay": 0.0,
            "weight_decay_scope": "none",
            "grad_clip_norm": 0.0,
            "grad_clip_scope": "none",
            "lr_schedule": {"kind": "constant"},
        },
        training={"max_steps": 1},
        experiment=SimpleNamespace(seed=1),
    )

    with pytest.raises(AttributeError, match="update_rule"):
        cat_options(config)


@pytest.mark.parametrize("ratio,count,valid", [
    (1.0, None, True), (0.25, None, True), (None, 1, True),
    (None, 0, False), (None, -1, False), (None, True, False),
    (None, 1.5, False), (None, None, False), (0.5, 1, False),
    (0.5, 0, False), (True, None, False),
])
def test_shared_cat_budget_contract(ratio: object, count: object, valid: bool) -> None:
    """Require one valid budget without coercion in the shared adapter."""
    config = load_and_validate_config("configs/test-suite/mnist_mlp/reference_condition/experiment.toml")
    config = replace(config, cat=replace(config.cat, active_ratio=ratio, active_count=count))
    if valid:
        options = cat_options(config)
        assert options.active_ratio == ratio and options.active_count == count
    else:
        with pytest.raises((ValueError, CATConfigurationError)):
            cat_options(config)


def test_disabled_cat_rejects_option_construction_before_condition_lookup() -> None:
    """CAT-disabled configurations construct neither CAT nor estimator options."""

    config = SimpleNamespace(cat=None)
    with pytest.raises(CATConfigurationError, match="CAT-disabled"):
        cat_options(config)
    with pytest.raises(CATConfigurationError, match="CAT-disabled"):
        estimator_options(config)


def test_estimator_options_rejects_missing_lowrank_tables() -> None:
    """Require parser-owned LowRank records before typed construction."""

    config = SimpleNamespace(
        cat=SimpleNamespace(estimator={"name": "lowrank_diagonal"}),
        optimizer=SimpleNamespace(rule="sgd"),
        training=SimpleNamespace(),
    )

    with pytest.raises(KeyError, match="lowrank"):
        estimator_options(config)


@pytest.mark.parametrize("value", (True, -1, 2**63))
def test_lowrank_options_reject_invalid_expected_warmup_observations(value: int | bool) -> None:
    """Restrict standalone LowRank warmup counts to the published domain."""

    with pytest.raises(ValueError, match="expected_warmup_observations"):
        LowRankOptions(expected_warmup_observations=value)


def test_lowrank_options_reject_negative_rank() -> None:
    """Reject a negative low-rank storage width at public construction."""

    with pytest.raises(ValueError, match="r_max"):
        LowRankOptions(r_max=-1)


def test_lowrank_options_reject_negative_residual_tolerance() -> None:
    """Reject a negative residual tolerance at public construction."""

    with pytest.raises(ValueError, match="residual_abs_tol"):
        LowRankOptions(residual_abs_tol=-1.0)

    with pytest.raises(ValueError, match="residual_rel_tol"):
        LowRankOptions(residual_rel_tol=-1.0)


@pytest.mark.parametrize(
    "field",
    (
        "eig_tol",
        "eig_abs_tol",
        "projection_ridge",
        "reference_atol",
        "reference_rtol",
        "symmetry_atol",
    ),
)
def test_lowrank_options_reject_negative_numerical_controls(field: str) -> None:
    """Match public numerical construction to the parser domain."""

    with pytest.raises(ValueError, match=field):
        LowRankOptions(**{field: -1.0})


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("observation_history_capacity", 0),
        ("active_set_regime", "unknown"),
        ("write_conditional_variance", 1),
        ("write_unconditional_variance", 1),
        ("write_conditional_trace", 1),
        ("write_unconditional_trace", 1),
        ("write_rb_gain", 1),
    ),
)
def test_lowrank_options_reject_invalid_runtime_controls(field: str, value: object) -> None:
    """Keep every LowRank construction control in its declared domain."""

    with pytest.raises(ValueError, match=field):
        LowRankOptions(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("on_failure", "ignore"),
        ("jitter_initial", 0.0),
        ("jitter_multiplier", 1.0),
        ("d_max", 0.0),
        ("condition_warn", 0.0),
        ("condition_fail", 0.0),
        ("solve_clamp_fraction_warn", 1.1),
        ("solve_clamp_fraction_fail", 1.1),
        ("project_small_matrices", 1),
    ),
)
def test_psd_options_reject_invalid_public_controls(field: str, value: object) -> None:
    """Match PSD public construction to the parser contract."""

    with pytest.raises(ValueError, match=field):
        PSDOptions(**{field: value})


def test_psd_options_reject_inconsistent_public_bounds() -> None:
    """Reject public PSD construction with inverted declared limits."""

    with pytest.raises(ValueError, match="d_min"):
        PSDOptions(d_min=2.0, d_max=1.0)
    with pytest.raises(ValueError, match="condition_warn"):
        PSDOptions(condition_warn=2.0, condition_fail=1.0)
    with pytest.raises(ValueError, match="solve_clamp_fraction_warn"):
        PSDOptions(solve_clamp_fraction_warn=0.6, solve_clamp_fraction_fail=0.5)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("history_length", True),
        ("history_length", 1),
        ("rank", True),
        ("rank", 0),
        ("ridge", 0.0),
    ),
)
def test_history_options_reject_invalid_public_controls(field: str, value: object) -> None:
    """Match public History construction to the parser domain."""

    with pytest.raises(ValueError, match=field):
        HistoryOptions(**{field: value})


def test_history_options_reject_rank_outside_history() -> None:
    """Require a History rank strictly below its recorded window."""

    with pytest.raises(ValueError, match="rank"):
        HistoryOptions(history_length=2, rank=2)


def _analytic_gaussian_law() -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Return the smallest legal explicit analytical law."""

    mean = (0.0,) * 64
    covariance = tuple(
        tuple(1.0 if row == column else 0.0 for column in range(64))
        for row in range(64)
    )
    return mean, covariance


@pytest.mark.parametrize(
    "mean,covariance,field",
    (
        ([0.0] * 64, (), "mean"),
        ((0.0,) * 63, (), "mean"),
        ((1.0,) + (0.0,) * 63, (), "mean"),
        ((float("nan"),) + (0.0,) * 63, (), "mean"),
        ((0.0,) * 64, tuple((1.0,) * 64 for _ in range(63)), "covariance"),
    ),
)
def test_analytic_gaussian_options_reject_invalid_public_laws(
    mean: object,
    covariance: object,
    field: str,
) -> None:
    """Reject mutable, malformed, nonfinite, and nonzero public laws."""

    _, legal_covariance = _analytic_gaussian_law()
    with pytest.raises(ValueError, match=field):
        AnalyticGaussianOptions(
            mean=mean,
            covariance=legal_covariance if covariance == () else covariance,
        )


def test_analytic_gaussian_options_reject_asymmetric_covariance() -> None:
    """Require the explicit analytical covariance to be symmetric."""

    mean, covariance = _analytic_gaussian_law()
    asymmetric = list(covariance)
    asymmetric[0] = (1.0, 0.5) + covariance[0][2:]
    with pytest.raises(ValueError, match="covariance"):
        AnalyticGaussianOptions(mean=mean, covariance=tuple(asymmetric))


def test_analytic_gaussian_options_reject_integer_scalars() -> None:
    """Require the public analytical law to contain Python floats."""

    mean, covariance = _analytic_gaussian_law()
    with pytest.raises(ValueError, match="mean"):
        AnalyticGaussianOptions(mean=(0,) + mean[1:], covariance=covariance)
    integer_covariance = list(covariance)
    integer_covariance[0] = (1,) + covariance[0][1:]
    with pytest.raises(ValueError, match="covariance"):
        AnalyticGaussianOptions(mean=mean, covariance=tuple(integer_covariance))


@pytest.mark.parametrize(
    "options_type,kwargs",
    (
        (StudentEstimatorOptions, {"history_window": True}),
        (StudentEstimatorOptions, {"minimum_pair_support": 0}),
        (StudentEstimatorOptions, {"refit_interval_steps": 0}),
        (VineEstimatorOptions, {"history_window": 0}),
        (VineEstimatorOptions, {"minimum_edge_support": True}),
        (VineEstimatorOptions, {"parameter_refit_interval_steps": 0}),
        (VineEstimatorOptions, {"family_refit_interval_steps": -1}),
    ),
)
def test_copula_estimator_options_reject_invalid_public_controls(
    options_type: type[StudentEstimatorOptions] | type[VineEstimatorOptions],
    kwargs: dict[str, int | bool],
) -> None:
    """Match copula estimator construction to the parser domains."""

    with pytest.raises(ValueError):
        options_type(**kwargs)


@pytest.mark.parametrize(
    "options_type,kwargs",
    (
        (StudentDistributionOptions, {"nu": 2.0}),
        (StudentDistributionOptions, {"uniform_clip": 0.5}),
        (StudentDistributionOptions, {"conditional_samples": True}),
        (VineDistributionOptions, {"truncation_depth": -1}),
        (VineDistributionOptions, {"student_pair_df": 2.0}),
        (VineDistributionOptions, {"uniform_clip": 0.5}),
        (VineDistributionOptions, {"conditional_samples": 0}),
    ),
)
def test_copula_distribution_options_reject_invalid_public_controls(
    options_type: type[StudentDistributionOptions] | type[VineDistributionOptions],
    kwargs: dict[str, float | int | bool],
) -> None:
    """Match copula distribution construction to the parser domains."""

    with pytest.raises(ValueError):
        options_type(**kwargs)


def test_public_real_controls_accept_integral_numeric_values() -> None:
    """Preserve valid TOML integer values for real-valued numerical controls."""

    options = VineDistributionOptions(student_pair_df=5)
    assert options.student_pair_df == 5
