"""Count-bearing estimator interface and shared setup state."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import torch

from cat.common import CATConfigurationError
from cat.options import DistributionOptions, EstimatorOptions


@dataclass(frozen=True, slots=True)
class _EstimatorRuntime:
    """Explicit runtime operands kept outside closed scientific options."""

    device: torch.device
    seed: int = 0
    conditional_variance: bool = False
    conditional_trace: bool = False
    unconditional_variance: bool = False
    unconditional_trace: bool = False
    gain: bool = False
    expected_warmup_observations: int = 0
    warmup_steps_configured: int | None = None
    fatal_selector_status: Any | None = None
    source_root: str | None = None
    extension_build_dir: str | None = None
    distribution: DistributionOptions | None = None
    observation_history_capacity: int = 1
    active_set_regime: str = "may_be_partial"
    write_conditional_variance: bool = False
    write_unconditional_variance: bool = False
    write_conditional_trace: bool = False
    write_unconditional_trace: bool = False
    write_rb_gain: bool = False
    vine_order: tuple[int, ...] = ()
    family_selection_observations: int | None = None

    def __post_init__(self) -> None:
        """Reject unchecked runtime state before an estimator can consume it."""

        if not isinstance(self.device, torch.device) or self.device.type != "cuda":
            raise CATConfigurationError("estimator runtime requires a CUDA device")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("estimator runtime seed must be an integer in [0, 2**64)")
        for name in ("expected_warmup_observations", "observation_history_capacity"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.observation_history_capacity == 0:
            raise ValueError("observation_history_capacity must be positive")
        if self.warmup_steps_configured is not None and (
            type(self.warmup_steps_configured) is not int or self.warmup_steps_configured < 0
        ):
            raise ValueError("warmup_steps_configured must be None or a non-negative integer")
        if self.active_set_regime not in {"always_all_active", "may_be_partial"}:
            raise ValueError("active_set_regime is unsupported")
        for name in (
            "conditional_variance", "conditional_trace", "unconditional_variance", "unconditional_trace", "gain",
            "write_conditional_variance", "write_unconditional_variance", "write_conditional_trace",
            "write_unconditional_trace", "write_rb_gain",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        for requested, written in (
            ("conditional_variance", "write_conditional_variance"),
            ("unconditional_variance", "write_unconditional_variance"),
            ("conditional_trace", "write_conditional_trace"),
            ("unconditional_trace", "write_unconditional_trace"),
            ("gain", "write_rb_gain"),
        ):
            if getattr(self, requested) != getattr(self, written):
                raise ValueError(f"{written} must match {requested}")


@dataclass(frozen=True)
class EstimateResult:
    """Borrowed counted dormant values and optional conditional variance."""

    values: torch.Tensor | None
    semantics: Literal["estimated", "logical_zero"]
    conditional_variance_diag: torch.Tensor | None


def require_cuda_tensor(
    tensor: Any,
    *,
    dtype: torch.dtype,
    ndim: int | None = None,
    min_numel: int | None = None,
    name: str,
) -> None:
    """Validate static CUDA tensor metadata without accepting CPU fallback."""

    if not isinstance(tensor, torch.Tensor):
        raise CATConfigurationError(f"{name} must be a torch.Tensor.")
    if not tensor.is_cuda:
        raise CATConfigurationError(f"{name} must be a CUDA tensor; CPU fallback is unsupported.")
    if tensor.dtype != dtype:
        raise CATConfigurationError(f"{name} must have dtype {dtype}.")
    if not tensor.is_contiguous():
        raise CATConfigurationError(f"{name} must be contiguous.")
    if ndim is not None and tensor.ndim != ndim:
        raise CATConfigurationError(f"{name} must have rank {ndim}.")
    if min_numel is not None and tensor.numel() < min_numel:
        raise CATConfigurationError(f"{name} has insufficient capacity.")


class Estimator(ABC):
    """Read-only dormant query plus post-application exact observation."""

    variance_score_available: bool = False
    conditional_variance_available: bool = False

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Store resolved setup metadata without allocating step-local state."""

        self.dimension = dimension
        self.options = options
        self.runtime = runtime
        self.fatal_status = fatal_status
        self.fatal_estimator_status = fatal_status

    def _result(
        self,
        values: torch.Tensor | None,
        *,
        semantics: Literal["estimated", "logical_zero"] = "estimated",
    ) -> EstimateResult:
        """Build the immutable result from setup-owned aliases."""

        return EstimateResult(
            values=values,
            semantics=semantics,
            conditional_variance_diag=(
                getattr(self, "conditional_out", None)
                if bool(getattr(self, "write_conditional_variance", False))
                else None
            ),
        )

    @abstractmethod
    def estimate(
        self,
        A: Any,
        n_A: Any,
        S: Any,
        n_S: Any,
        g_A: Any,
        *,
        step: int,
    ) -> EstimateResult:
        """Query dormant values without mutating fitted state."""

        raise NotImplementedError

    @abstractmethod
    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Commit exact active values after successful application."""

        raise NotImplementedError

    @abstractmethod
    def report(self) -> Mapping[str, Any]:
        """Return already-produced estimator facts without launching work."""

        raise NotImplementedError

    @abstractmethod
    def snapshot_state(self) -> Mapping[str, Any]:
        """Return an owned computational snapshot at a quiescent boundary."""

        raise NotImplementedError


def build_estimator(
    options: EstimatorOptions,
    *,
    distribution: DistributionOptions,
    dimension: int,
    device: torch.device,
    seed: int,
    conditional_variance: bool = False,
    conditional_trace: bool = False,
    unconditional_variance: bool = False,
    unconditional_trace: bool = False,
    gain: bool = False,
) -> Estimator:
    """Allocate one estimator for an explicitly specified numerical diagnostic."""

    return _build_estimator_for_cat(
        options,
        distribution=distribution,
        dimension=dimension,
        device=device,
        seed=seed,
        conditional_variance=conditional_variance,
        conditional_trace=conditional_trace,
        unconditional_variance=unconditional_variance,
        unconditional_trace=unconditional_trace,
        gain=gain,
    )


def _build_estimator_for_cat(
    options: EstimatorOptions,
    *,
    distribution: DistributionOptions,
    dimension: int,
    device: torch.device,
    seed: int,
    expected_warmup_observations: int | None = None,
    warmup_steps_configured: int | None = None,
    conditional_variance: bool = False,
    conditional_trace: bool = False,
    unconditional_variance: bool = False,
    unconditional_trace: bool = False,
    gain: bool = False,
    active_set_regime: Literal["always_all_active", "may_be_partial"] = "may_be_partial",
) -> Estimator:
    """Allocate the estimator owned by a live CAT step."""

    if not isinstance(options, EstimatorOptions):
        raise TypeError("options must be EstimatorOptions")
    if not isinstance(distribution, DistributionOptions):
        raise TypeError("distribution must be DistributionOptions")
    if not isinstance(device, torch.device) or device.type != "cuda":
        raise CATConfigurationError("estimators require a CUDA device")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("dimension must be positive")
    if warmup_steps_configured is not None and (
        type(warmup_steps_configured) is not int or warmup_steps_configured < 0
    ):
        raise ValueError("warmup_steps_configured must be None or a non-negative integer")
    status = torch.zeros((), dtype=torch.int32, device=device)
    selector_status = torch.zeros((), dtype=torch.int32, device=device)
    runtime = _EstimatorRuntime(
        device=torch.device(device),
        seed=int(seed),
        warmup_steps_configured=warmup_steps_configured,
        conditional_variance=conditional_variance,
        conditional_trace=conditional_trace,
        unconditional_variance=unconditional_variance,
        unconditional_trace=unconditional_trace,
        gain=gain,
        fatal_selector_status=selector_status,
        distribution=distribution,
        observation_history_capacity=(
            options.lowrank.observation_history_capacity
            if options.lowrank is not None
            else 1
        ),
        active_set_regime=active_set_regime,
        write_conditional_variance=conditional_variance,
        write_unconditional_variance=unconditional_variance,
        write_conditional_trace=conditional_trace,
        write_unconditional_trace=unconditional_trace,
        write_rb_gain=gain,
        expected_warmup_observations=(
            int(expected_warmup_observations)
            if expected_warmup_observations is not None
            else (
                options.lowrank.expected_warmup_observations or 0
                if options.lowrank is not None
                else 0
            )
        ),
    )
    if options.name == "zero":
        from .zero import ZeroEstimator
        estimator = ZeroEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "lowrank_diagonal":
        from .lowrank_diagonal import LowRankDiagonalEstimator
        estimator = LowRankDiagonalEstimator(
            int(dimension),
            options=options,
            runtime=runtime,
            fatal_status=status,
        )
    elif options.name == "student_t_copula":
        from .student_t_copula import StudentTCopulaEstimator
        estimator = StudentTCopulaEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "vine_copula":
        from .vine_copula import VineCopulaEstimator
        estimator = VineCopulaEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "history_svd_ridge":
        from .history_svd_ridge import HistorySVDRidgeEstimator
        estimator = HistorySVDRidgeEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "known_law_conditional":
        from .known_law_conditional import KnownLawConditionalEstimator
        estimator = KnownLawConditionalEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "warmup_historical_mean":
        from .warmup_historical_mean import WarmupHistoricalMeanEstimator
        estimator = WarmupHistoricalMeanEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "last_exact":
        from .temporal_fill import LastExactEstimator
        estimator = LastExactEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "cumulative_mean":
        from .temporal_fill import CumulativeMeanEstimator
        estimator = CumulativeMeanEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "ema":
        from .temporal_fill import EMAEstimator
        estimator = EMAEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    elif options.name == "max_lookback_mean":
        from .temporal_fill import MaxLookbackMeanEstimator
        estimator = MaxLookbackMeanEstimator(int(dimension), options=options, runtime=runtime, fatal_status=status)
    else:
        raise CATConfigurationError(f"Unsupported CAT estimator: {options.name}")
    if options.name == "lowrank_diagonal":
        estimator.variance_score_available = True
    return estimator
