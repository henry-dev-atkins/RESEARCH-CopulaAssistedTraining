"""Public, typed CAT construction options."""

from __future__ import annotations

from dataclasses import dataclass
import math


def _finite(value: float | int, field_name: str) -> float:
    """Return one finite public real scalar without accepting Boolean values."""

    if type(value) not in {float, int} or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite real number")
    return float(value)


@dataclass(frozen=True, slots=True)
class ConstantSchedule:
    """Closed constant learning-rate schedule."""

    kind: str = "constant"

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        if self.kind != "constant":
            raise ValueError("ConstantSchedule.kind must be 'constant'")


@dataclass(frozen=True, slots=True)
class CosineSchedule:
    """Closed inclusive-endpoint cosine learning-rate schedule."""

    kind: str
    min_learning_rate: float

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        if self.kind != "cosine":
            raise ValueError("CosineSchedule.kind must be 'cosine'")
        if _finite(self.min_learning_rate, "min_learning_rate") < 0.0:
            raise ValueError("min_learning_rate must be non-negative")


@dataclass(frozen=True, slots=True)
class EpochWarmupCosineSchedule:
    """Two-phase epoch warmup schedule with setup-bound warmup steps."""

    kind: str
    warmup_epochs: int
    warmup_start_factor: float
    min_learning_rate: float
    warmup_optimizer_steps: int | None = None

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        if self.kind != "linear_warmup_epochs_cosine":
            raise ValueError("invalid epoch schedule kind")
        if type(self.warmup_epochs) is not int or self.warmup_epochs <= 0:
            raise ValueError("warmup_epochs must be a positive integer")
        if self.warmup_optimizer_steps is not None and (
            type(self.warmup_optimizer_steps) is not int
            or self.warmup_optimizer_steps < 1
        ):
            raise ValueError("warmup_optimizer_steps must be a positive integer or None")
        start = _finite(self.warmup_start_factor, "warmup_start_factor")
        if _finite(self.min_learning_rate, "min_learning_rate") < 0.0:
            raise ValueError("min_learning_rate must be non-negative")
        if not 0.0 <= start < 1.0:
            raise ValueError("warmup_start_factor must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class FractionWarmupLinearSchedule:
    """Closed fractional warmup and linear decay schedule."""

    kind: str
    warmup_fraction: float
    start_learning_rate: float
    final_learning_rate: float

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        if self.kind != "linear_warmup_fraction_linear_decay":
            raise ValueError("invalid fractional schedule kind")
        fraction = _finite(self.warmup_fraction, "warmup_fraction")
        if not 0.0 < fraction < 1.0:
            raise ValueError("warmup_fraction must be in (0, 1)")
        if _finite(self.start_learning_rate, "start_learning_rate") < 0.0:
            raise ValueError("start_learning_rate must be non-negative")
        if _finite(self.final_learning_rate, "final_learning_rate") < 0.0:
            raise ValueError("final_learning_rate must be non-negative")


Schedule = (
    ConstantSchedule
    | CosineSchedule
    | EpochWarmupCosineSchedule
    | FractionWarmupLinearSchedule
)


@dataclass(frozen=True, slots=True)
class OptimizerOptions:
    """Typed numerical optimiser input shared by update and accounting paths."""

    rule: str
    learning_rate: float
    weight_decay: float
    weight_decay_mode: str
    weight_decay_scope: str
    grad_clip_norm: float
    grad_clip_scope: str
    momentum: float | None
    beta1: float | None
    beta2: float | None
    eps: float | None
    lr_schedule: Schedule

    def __post_init__(self) -> None:
        """Validate public optimiser settings and rule-specific operands."""

        _finite(self.learning_rate, "learning_rate")
        _finite(self.weight_decay, "weight_decay")
        _finite(self.grad_clip_norm, "grad_clip_norm")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0 or self.grad_clip_norm < 0.0:
            raise ValueError("optimiser numerical fields are outside their allowed ranges")
        if self.rule not in {"sgd", "momentum", "adamw", "conditional_adam"}:
            raise ValueError("rule is unsupported")
        if not isinstance(
            self.lr_schedule,
            (ConstantSchedule, CosineSchedule, EpochWarmupCosineSchedule, FractionWarmupLinearSchedule),
        ):
            raise TypeError("lr_schedule must be a supported schedule record")
        if self.weight_decay_mode not in {"none", "coupled", "decoupled"}:
            raise ValueError("weight_decay_mode is unsupported")
        if self.weight_decay_scope not in {
            "none",
            "active_only",
            "exact_plus_estimated_stream",
            "all_trainable",
            "declared_parameter_group",
        }:
            raise ValueError("weight_decay_scope is unsupported")
        if self.grad_clip_scope not in {"none", "exact_only", "exact_plus_estimated_stream"}:
            raise ValueError("grad_clip_scope is unsupported")
        if self.weight_decay == 0.0:
            if self.weight_decay_mode != "none" or self.weight_decay_scope != "none":
                raise ValueError("weight_decay_mode and weight_decay_scope must be none at zero decay")
        elif self.weight_decay_mode == "none" or self.weight_decay_scope == "none":
            raise ValueError("weight_decay_mode and weight_decay_scope must be active at positive decay")
        if self.weight_decay_mode == "coupled" and self.rule not in {"sgd", "momentum"}:
            raise ValueError("weight_decay_mode coupled requires sgd or momentum")
        if self.weight_decay_mode == "decoupled" and self.rule not in {"adamw", "conditional_adam"}:
            raise ValueError("weight_decay_mode decoupled requires an Adam rule")
        if (self.grad_clip_norm == 0.0) != (self.grad_clip_scope == "none"):
            raise ValueError("grad_clip_scope must be none exactly when grad_clip_norm is zero")
        if self.rule == "momentum":
            if self.momentum is None or not 0.0 <= _finite(self.momentum, "momentum") < 1.0:
                raise ValueError("momentum must be in [0, 1)")
        elif self.momentum is not None:
            raise ValueError("momentum is inapplicable to this rule")
        if self.rule in {"adamw", "conditional_adam"}:
            for field_name in ("beta1", "beta2"):
                value = getattr(self, field_name)
                if value is None or not 0.0 <= _finite(value, field_name) < 1.0:
                    raise ValueError(f"{field_name} must be in [0, 1)")
            if self.eps is None or _finite(self.eps, "eps") <= 0.0:
                raise ValueError("eps must be positive")
        elif any(value is not None for value in (self.beta1, self.beta2, self.eps)):
            raise ValueError("Adam operands are inapplicable to this rule")


@dataclass(frozen=True, slots=True)
class CATOptions:
    """Numerical and storage settings for one CAT step."""

    seed: int
    closure: str
    compute_level: str
    planned_steps: int
    active_ratio: float | None = None
    active_count: int | None = None
    max_batch_size: int | None = None
    max_sequence_length: int | None = None
    precision_policy: str | None = None
    warmup_steps: int = 0
    optimizer: OptimizerOptions | None = None

    def __post_init__(self) -> None:
        """Validate public CAT setup controls before resource allocation."""

        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        if self.closure not in {"None", "gradient", "parameter"}:
            raise ValueError("closure is unsupported")
        if self.compute_level not in {"tensor", "dense", "cpp_kernel"}:
            raise ValueError("compute_level is unsupported")
        if self.active_ratio is not None and not 0.0 < _finite(
            self.active_ratio, "active_ratio"
        ) <= 1.0:
            raise ValueError("active_ratio must be in (0, 1]")
        if self.active_count is not None and (
            type(self.active_count) is not int or self.active_count <= 0
        ):
            raise ValueError("active_count must be a positive integer")
        if self.active_ratio is not None and self.active_count is not None:
            raise ValueError("active_ratio and active_count are mutually exclusive")
        if self.active_ratio is None and self.active_count is None:
            raise ValueError("exactly one active budget is required")
        for field_name in ("max_batch_size", "max_sequence_length"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer when supplied")
        if self.precision_policy is not None and self.precision_policy not in {
            "fp32", "tf32", "bf16", "fp16"
        }:
            raise ValueError("precision_policy is unsupported")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a non-negative integer")
        if not isinstance(self.optimizer, OptimizerOptions):
            raise ValueError("optimizer must be OptimizerOptions")
        if type(self.planned_steps) is not int or self.planned_steps < 0:
            raise ValueError("planned_steps must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SelectorOptions:
    """Selector choice and its explicit MoE schedule law."""

    name: str
    unit: str
    schedule: str | None = None

    def __post_init__(self) -> None:
        """Validate public selector labels before setup-specific checks."""

        if self.name not in {"random", "cyclic", "max_var", "min_var", "random_sparse_architectural"}:
            raise ValueError("name is unsupported")
        if self.unit not in {
            "coordinate",
            "flat_parameter",
            "linear_row",
            "conv_out_channel",
            "convnet_natural_component",
            "residual_block",
            "resnet_natural_component",
            "transformer_natural_component",
            "attention_head",
            "ffn_block",
            "expert",
            "adapter_rank16_block",
            "embedding_dimension_tile",
            "embedding_row",
            "embedding_table_shard",
            "quantum_parameter",
            "vine_d8_window",
            "vqc_vine_window",
        }:
            raise ValueError("unit is unsupported")
        if self.name == "random_sparse_architectural":
            if self.unit != "expert":
                if self.schedule is not None:
                    raise ValueError("schedule is supported only for expert architectural selection")
            elif not isinstance(self.schedule, str) or self.schedule not in {"global", "stratified"}:
                raise ValueError("expert architectural selection requires global or stratified schedule")
        elif self.schedule is not None:
            raise ValueError("schedule is supported only for expert architectural selection")


@dataclass(frozen=True, slots=True)
class LowRankOptions:
    """Closed LowRankDiagonal numerical settings."""

    r_max: int = 1
    residual_abs_tol: float = 1.0e-4
    residual_rel_tol: float = 1.0e-4
    eig_tol: float = 1.0e-6
    eig_abs_tol: float = 1.0e-8
    projection_ridge: float = 1.0e-6
    reference_atol: float = 1.0e-5
    reference_rtol: float = 1.0e-4
    symmetry_atol: float = 1.0e-5
    expected_warmup_observations: int | None = None
    observation_history_capacity: int = 1
    active_set_regime: str = "may_be_partial"
    write_conditional_variance: bool = False
    write_unconditional_variance: bool = False
    write_conditional_trace: bool = False
    write_unconditional_trace: bool = False
    write_rb_gain: bool = False

    def __post_init__(self) -> None:
        """Validate standalone LowRank numerical construction inputs."""

        if type(self.r_max) is not int or self.r_max < 0:
            raise ValueError("r_max must be a non-negative integer")
        if not _finite(self.residual_abs_tol, "residual_abs_tol") >= 0.0:
            raise ValueError("residual_abs_tol must be non-negative")
        if not _finite(self.residual_rel_tol, "residual_rel_tol") >= 0.0:
            raise ValueError("residual_rel_tol must be non-negative")
        for field_name in (
            "eig_tol",
            "eig_abs_tol",
            "projection_ridge",
            "reference_atol",
            "reference_rtol",
            "symmetry_atol",
        ):
            if _finite(getattr(self, field_name), field_name) < 0.0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.expected_warmup_observations is not None and (
            type(self.expected_warmup_observations) is not int
            or not 0 <= self.expected_warmup_observations < 2**63
        ):
            raise ValueError(
                "expected_warmup_observations must be None or an integer in [0, 2**63)"
            )
        if (
            type(self.observation_history_capacity) is not int
            or self.observation_history_capacity <= 0
        ):
            raise ValueError("observation_history_capacity must be a positive integer")
        if self.active_set_regime not in {"always_all_active", "may_be_partial"}:
            raise ValueError("active_set_regime is unsupported")
        for field_name in (
            "write_conditional_variance",
            "write_unconditional_variance",
            "write_conditional_trace",
            "write_unconditional_trace",
            "write_rb_gain",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise ValueError(f"{field_name} must be Boolean")


@dataclass(frozen=True, slots=True)
class PSDOptions:
    """Closed positive-semidefinite numerical settings."""

    on_failure: str = "fail"
    jitter_initial: float = 1.0e-6
    jitter_multiplier: float = 10.0
    jitter_max: float = 1.0
    d_min: float = 0.0
    d_max: float = 1.0e12
    condition_warn: float = 1.0e8
    condition_fail: float = 1.0e12
    solve_clamp_fraction_warn: float = 0.1
    solve_clamp_fraction_fail: float = 1.0
    cond_var_abs_tol: float = 1.0e-6
    cond_var_rel_tol: float = 1.0e-5
    project_small_matrices: bool = True

    def __post_init__(self) -> None:
        """Validate public positive-semidefinite numerical controls."""

        if self.on_failure not in {"fail", "rescue"}:
            raise ValueError("on_failure is unsupported")
        for field_name in (
            "jitter_initial",
            "jitter_multiplier",
            "jitter_max",
            "d_min",
            "d_max",
            "condition_warn",
            "condition_fail",
            "solve_clamp_fraction_warn",
            "solve_clamp_fraction_fail",
            "cond_var_abs_tol",
            "cond_var_rel_tol",
        ):
            if _finite(getattr(self, field_name), field_name) < 0.0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.jitter_initial <= 0.0:
            raise ValueError("jitter_initial must be positive")
        if self.jitter_multiplier <= 1.0:
            raise ValueError("jitter_multiplier must exceed 1")
        if self.d_max <= 0.0:
            raise ValueError("d_max must be positive")
        if self.condition_warn <= 0.0:
            raise ValueError("condition_warn must be positive")
        if self.condition_fail <= 0.0:
            raise ValueError("condition_fail must be positive")
        if self.d_min > self.d_max:
            raise ValueError("d_min must not exceed d_max")
        if self.condition_warn > self.condition_fail:
            raise ValueError("condition_warn must not exceed condition_fail")
        if not 0.0 <= self.solve_clamp_fraction_warn <= self.solve_clamp_fraction_fail <= 1.0:
            raise ValueError("solve_clamp_fraction_warn and solve_clamp_fraction_fail are invalid")
        if type(self.project_small_matrices) is not bool:
            raise ValueError("project_small_matrices must be Boolean")


@dataclass(frozen=True, slots=True)
class HistoryOptions:
    """Closed History-SVD/ridge settings."""

    history_length: int = 256
    rank: int = 16
    ridge: float = 1.0e-6

    def __post_init__(self) -> None:
        """Validate public History-SVD/ridge numerical controls."""

        if type(self.history_length) is not int or self.history_length < 2:
            raise ValueError("history_length must be an integer of at least two")
        if type(self.rank) is not int or not 1 <= self.rank < self.history_length:
            raise ValueError("rank must satisfy 1 <= rank < history_length")
        if _finite(self.ridge, "ridge") <= 0.0:
            raise ValueError("ridge must be positive")


@dataclass(frozen=True, slots=True)
class AnalyticGaussianOptions:
    """Explicit analytical Gaussian construction law."""

    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        """Validate the fixed-dimensional explicit analytical law."""

        if type(self.mean) is not tuple or len(self.mean) != 64:
            raise ValueError("mean must be a tuple of 64 floats")
        for value in self.mean:
            if type(value) is not float:
                raise ValueError("mean must contain only finite floats")
            if _finite(value, "mean") != 0.0:
                raise ValueError("mean must contain only zero values")
        if type(self.covariance) is not tuple or len(self.covariance) != 64:
            raise ValueError("covariance must be a tuple of 64 rows")
        for row in self.covariance:
            if type(row) is not tuple or len(row) != 64:
                raise ValueError("covariance rows must contain 64 floats")
            for value in row:
                if type(value) is not float:
                    raise ValueError("covariance must contain only finite floats")
                _finite(value, "covariance")
        for row_index, row in enumerate(self.covariance):
            for column_index in range(row_index):
                if row[column_index] != self.covariance[column_index][row_index]:
                    raise ValueError("covariance must be symmetric")


@dataclass(frozen=True, slots=True)
class StudentEstimatorOptions:
    """Closed Student copula estimator settings."""

    history_window: int = 256
    minimum_pair_support: int = 16
    refit_interval_steps: int = 1

    def __post_init__(self) -> None:
        """Validate public Student copula estimator controls."""

        for field_name in (
            "history_window",
            "minimum_pair_support",
            "refit_interval_steps",
        ):
            if type(getattr(self, field_name)) is not int or getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class VineEstimatorOptions:
    """Closed vine copula estimator settings."""

    history_window: int = 256
    minimum_edge_support: int = 16
    parameter_refit_interval_steps: int = 1
    family_refit_interval_steps: int = 0

    def __post_init__(self) -> None:
        """Validate public vine copula estimator controls."""

        for field_name in (
            "history_window",
            "minimum_edge_support",
            "parameter_refit_interval_steps",
        ):
            if type(getattr(self, field_name)) is not int or getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if (
            type(self.family_refit_interval_steps) is not int
            or self.family_refit_interval_steps < 0
        ):
            raise ValueError("family_refit_interval_steps must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class StudentDistributionOptions:
    """Closed Student copula distribution settings."""

    nu: float = 5.0
    uniform_clip: float = 1.0e-6
    conditional_samples: int = 64

    def __post_init__(self) -> None:
        """Validate public Student copula distribution controls."""

        if _finite(self.nu, "nu") <= 2.0:
            raise ValueError("nu must exceed 2")
        uniform_clip = _finite(self.uniform_clip, "uniform_clip")
        if not 0.0 < uniform_clip < 0.5:
            raise ValueError("uniform_clip must be in (0, 0.5)")
        if type(self.conditional_samples) is not int or self.conditional_samples <= 0:
            raise ValueError("conditional_samples must be a positive integer")


@dataclass(frozen=True, slots=True)
class VineDistributionOptions:
    """Closed vine copula distribution settings."""

    truncation_depth: int = 2
    families: tuple[str, ...] = ()
    student_pair_df: float = 5.0
    uniform_clip: float = 1.0e-6
    conditional_samples: int = 64

    def __post_init__(self) -> None:
        """Validate public vine copula distribution controls."""

        if type(self.truncation_depth) is not int or self.truncation_depth < 0:
            raise ValueError("truncation_depth must be a non-negative integer")
        if type(self.families) is not tuple:
            raise ValueError("families must be a tuple")
        if any(family not in {"independence", "gaussian", "student_t"} for family in self.families):
            raise ValueError("families contains an unsupported value")
        if _finite(self.student_pair_df, "student_pair_df") <= 2.0:
            raise ValueError("student_pair_df must exceed 2")
        uniform_clip = _finite(self.uniform_clip, "uniform_clip")
        if not 0.0 < uniform_clip < 0.5:
            raise ValueError("uniform_clip must be in (0, 0.5)")
        if type(self.conditional_samples) is not int or self.conditional_samples <= 0:
            raise ValueError("conditional_samples must be a positive integer")


@dataclass(frozen=True, slots=True)
class EstimatorOptions:
    """Closed estimator choice and applicable numerical records."""

    name: str
    lowrank: LowRankOptions | None = None
    psd: PSDOptions | None = None
    history: HistoryOptions | None = None
    student_t_copula: StudentEstimatorOptions | None = None
    vine_copula: VineEstimatorOptions | None = None
    analytic_gaussian: AnalyticGaussianOptions | None = None

    def __post_init__(self) -> None:
        """Bind each estimator tag to its applicable numerical records."""

        records = {
            "lowrank": self.lowrank,
            "psd": self.psd,
            "history": self.history,
            "student_t_copula": self.student_t_copula,
            "vine_copula": self.vine_copula,
            "analytic_gaussian": self.analytic_gaussian,
        }
        required = {
            "lowrank_diagonal": {"lowrank", "psd"},
            "history_svd_ridge": {"history", "psd"},
            "student_t_copula": {"student_t_copula"},
            "vine_copula": {"vine_copula"},
            "known_law_conditional": set(),
            "zero": set(),
            "warmup_historical_mean": set(),
            "last_exact": set(),
            "cumulative_mean": set(),
            "ema": set(),
            "max_lookback_mean": set(),
        }
        if self.name not in required:
            raise ValueError("name is unsupported")
        applicable = required[self.name]
        for field_name, value in records.items():
            if field_name in applicable:
                if value is None:
                    raise ValueError(f"{field_name} is required for {self.name}")
            elif value is not None and not (
                self.name == "known_law_conditional" and field_name == "analytic_gaussian"
            ):
                raise ValueError(f"{field_name} is inapplicable to {self.name}")


@dataclass(frozen=True, slots=True)
class DistributionOptions:
    """Closed distribution choice and applicable numerical record."""

    name: str | None = None
    student_t_copula: StudentDistributionOptions | None = None
    vine_copula: VineDistributionOptions | None = None

    def __post_init__(self) -> None:
        """Bind each distribution label to its applicable law record."""

        records = {
            "student_t_copula": self.student_t_copula,
            "vine_copula": self.vine_copula,
        }
        required = {
            None: set(),
            "gaussian_mvn": set(),
            "student_t_copula": {"student_t_copula"},
            "vine_copula": {"vine_copula"},
        }
        if self.name not in required:
            raise ValueError("name is unsupported")
        for field_name, value in records.items():
            if field_name in required[self.name]:
                if value is None:
                    raise ValueError(f"{field_name} is required for {self.name}")
            elif value is not None:
                raise ValueError(f"{field_name} is inapplicable to {self.name}")
