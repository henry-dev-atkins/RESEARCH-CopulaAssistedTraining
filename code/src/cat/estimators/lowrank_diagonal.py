"""Online low-rank-plus-diagonal Gaussian estimator."""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import torch

from cat.common import CATConfigurationError
from cat.distributions.gaussian import GaussianDistribution
from cat.kernels import build
from cat.kernels.registration import require_registered_ops

from .base import EstimateResult, Estimator, _EstimatorRuntime, require_cuda_tensor
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions


LOWRANK_STATE_FORMAT_VERSION = "cat_lowrank_diagonal_state_v1"
LOWRANK_QUERY_I64_FIELDS = (
    "conditional_solve_call_count",
    "solve_metrics_applicable",
    "conditional_variance_call_count",
    "conditional_variance_metrics_applicable",
    "unconditional_variance_metrics_applicable",
    "conditional_trace_metrics_applicable",
    "unconditional_trace_metrics_applicable",
    "rb_gain_metrics_applicable",
    "rb_gain_fraction_applicable",
    "psd_condition_warning_count",
    "psd_rescue_count",
    "psd_eigen_floor_rescue_count",
    "solve_clamp_fraction_warning_count",
    "solve_clamp_fraction_fidelity",
    "solve_active_diagonal_clamp_count_total",
    "conditional_query_semantics_code_last",
    "conditional_trace_semantics_code_last",
    "rb_gain_semantics_code_last",
    "solve_conditional_variance_roundoff_clamp_count_total",
    "rb_gain_roundoff_clamp_count_total",
)
LOWRANK_QUERY_BOOLEAN_FIELDS = frozenset(
    name for name in LOWRANK_QUERY_I64_FIELDS
    if name.endswith("_applicable") or name == "solve_clamp_fraction_fidelity"
)
LOWRANK_QUERY_F64_FIELDS = (
    "psd_condition_M_last",
    "psd_condition_M_max",
    "psd_jitter_used_last",
    "psd_jitter_used_max",
    "psd_eigen_floor_last",
    "psd_eigen_floor_max",
    "solve_active_diagonal_clamp_abs_max",
    "solve_active_diagonal_clamp_fraction_max",
    "psd_min_cond_var_last",
    "conditional_variance_trace_last",
    "unconditional_variance_trace_last",
    "rb_gain_proxy_last",
    "rb_gain_fraction_last",
)
LOWRANK_OBSERVE_I64_FIELDS = (
    "warmup_observation_count",
    "sparse_observation_count",
    "projection_count",
    "rank_truncation_step_count",
    "signed_core_input_width_last",
    "positive_core_rank_last",
    "negative_signed_core_eigenvalue_count_last",
    "negative_signed_core_eigenvalue_count_total",
    "negative_roundoff_zero_count_last",
    "negative_roundoff_zero_count_total",
    "discarded_positive_eigenvalue_count_last",
    "discarded_positive_eigenvalue_count_total",
    "threshold_discarded_positive_eigenvalue_count_last",
    "threshold_discarded_positive_eigenvalue_count_total",
    "rank_discarded_positive_eigenvalue_count_last",
    "rank_discarded_positive_eigenvalue_count_total",
    "post_cast_zero_direction_count_last",
    "post_cast_zero_direction_count_total",
    "tie_boundary_drop_direction_count_last",
    "tie_boundary_drop_direction_count_total",
    "diagonal_projection_coordinate_count_last",
    "diagonal_projection_coordinate_count_total",
)
LOWRANK_OBSERVE_F64_FIELDS = (
    "diagonal_projection_mass_last",
    "diagonal_projection_mass_max",
    "raw_target_AA_fro_last",
    "raw_target_AS_fro_last",
    "raw_target_SS_fro_last",
    "projection_AA_residual_fro_last",
    "projection_AA_residual_fro_max",
    "projection_AS_residual_fro_last",
    "projection_AS_residual_fro_max",
    "projection_SS_residual_fro_last",
    "projection_SS_residual_fro_max",
    "projection_marginal_residual_last",
    "projection_marginal_residual_max",
    "raw_target_trace_last",
    "committed_trace_last",
    "diagonal_mass_final",
    "factor_mass_final",
    "diagonal_min",
    "diagonal_max",
)
LOWRANK_QUERY_I64_SLOTS = MappingProxyType(
    {name: index for index, name in enumerate(LOWRANK_QUERY_I64_FIELDS)}
)
LOWRANK_QUERY_F64_SLOTS = MappingProxyType(
    {name: index for index, name in enumerate(LOWRANK_QUERY_F64_FIELDS)}
)
LOWRANK_OBSERVE_I64_SLOTS = MappingProxyType(
    {name: index for index, name in enumerate(LOWRANK_OBSERVE_I64_FIELDS)}
)
LOWRANK_OBSERVE_F64_SLOTS = MappingProxyType(
    {name: index for index, name in enumerate(LOWRANK_OBSERVE_F64_FIELDS)}
)

LOWRANK_QUERY_OPERATION_FACTS = 30
LOWRANK_QUERY_RESCUE_ARITHMETIC_FLOPS_FACT_SLOT = 29
LOWRANK_QUERY_JITTER_DIAGONAL_UPDATE_FACT_SLOT = 13
LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT = 28
LOWRANK_OBSERVE_OPERATION_FACTS = 32
LOWRANK_OBSERVE_FAILURE_STAGE_SLOT = 6
LOWRANK_OBSERVE_FAILURE_ROW_SLOT = 7
LOWRANK_OBSERVE_FAILURE_VALUE_BITS_SLOT = 8
LOWRANK_OBSERVE_FAILURE_RAW_MARGINAL_BITS_SLOT = 30
LOWRANK_OBSERVE_FAILURE_FACTOR_MASS_BITS_SLOT = 31
LOWRANK_OBSERVE_FAILURE_STAGE_NAMES = MappingProxyType(
    {
        0: "none",
        1: "invalid_input_or_phase",
        2: "qr_or_eigensolver",
        3: "invalid_positive_core_spectrum",
        4: "residual_inconsistency",
        5: "invalid_candidate",
        6: "invalid_candidate_value",
        7: "invalid_candidate_metadata",
        8: "invalid_observation_counter",
        9: "invalid_observation_health",
        10: "invalid_candidate_mean",
        11: "invalid_candidate_diagonal",
        12: "invalid_candidate_trace",
        13: "invalid_candidate_factor",
        14: "nonfinite_candidate_diagonal",
        15: "negative_candidate_diagonal",
        16: "candidate_diagonal_above_limit",
    }
)
_MAX_NATIVE_BYTES = (1 << 63) - 1


def _checked_capacity_bytes(value: int, name: str) -> int:
    """Reject byte capacities outside the signed native allocation ABI."""

    if value < 0 or value > _MAX_NATIVE_BYTES:
        raise CATConfigurationError(f"LowRank {name} capacity exceeds signed int64 bytes.")
    return value


def _state_tensor(record: Mapping[str, Any], name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """Validate one state tensor and return a detached contiguous CPU copy."""

    value = record.get(name)
    if not isinstance(value, torch.Tensor):
        raise CATConfigurationError(f"LowRank state field {name!r} must be a tensor.")
    if value.dtype != dtype or tuple(value.shape) != shape:
        raise CATConfigurationError(
            f"LowRank state field {name!r} must have dtype {dtype} and shape {shape}."
        )
    result = value.detach().cpu().contiguous().clone()
    if result.is_floating_point() and not bool(torch.isfinite(result).all().item()):
        raise CATConfigurationError(f"LowRank state field {name!r} must be finite.")
    return result


def _state_settings(settings: Any) -> dict[str, Any]:
    """Return checkpoint-safe estimator settings without live runtime tensors."""

    if not isinstance(settings, Mapping):
        raise CATConfigurationError("LowRank state settings must be a mapping.")
    result: dict[str, Any] = {}
    for key, value in settings.items():
        if isinstance(value, Path):
            result[str(key)] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            result[str(key)] = value
        else:
            raise CATConfigurationError(f"LowRank state setting {key!r} is not checkpoint-safe.")
    return result


def validate_lowrank_state_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a complete LowRank checkpoint record using CPU operations only."""

    if not isinstance(record, Mapping):
        raise CATConfigurationError("LowRank state record must be a mapping.")
    if record.get("format_version") != LOWRANK_STATE_FORMAT_VERSION:
        raise CATConfigurationError("LowRank state record format is unsupported.")
    dimension = record.get("dimension")
    r_max = record.get("r_max")
    factor_width = record.get("factor_width")
    observation_count = record.get("observation_count")
    history_capacity = record.get("history_capacity")
    if type(dimension) is not int or dimension <= 0:
        raise CATConfigurationError("LowRank state dimension must be a positive integer.")
    if type(r_max) is not int or r_max < 0:
        raise CATConfigurationError("LowRank state r_max must be a non-negative integer.")
    if type(factor_width) is not int or not 0 <= factor_width <= r_max:
        raise CATConfigurationError("LowRank state factor_width must be between zero and r_max.")
    if type(observation_count) is not int or observation_count < 0:
        raise CATConfigurationError("LowRank state observation_count must be non-negative.")
    if type(history_capacity) is not int or history_capacity < 1:
        raise CATConfigurationError("LowRank state history_capacity must be a positive integer.")

    validated = dict(record)
    validated["settings"] = _state_settings(record.get("settings"))
    settings = validated["settings"]
    expected_settings = (
        {"lowrank_" + name for name in asdict(LowRankOptions())}
        | {"psd_" + name for name in asdict(PSDOptions())}
        | {"write_conditional_variance", "write_unconditional_variance",
           "write_conditional_trace", "write_unconditional_trace", "write_rb_gain",
           "active_set_regime", "expected_warmup_observations", "warmup_steps_configured"}
    )
    if set(settings) != expected_settings:
        raise CATConfigurationError("LowRank snapshot settings must contain the complete scientific configuration.")
    LowRankOptions(**{name.removeprefix("lowrank_"): value for name, value in settings.items() if name.startswith("lowrank_")})
    PSDOptions(**{name.removeprefix("psd_"): value for name, value in settings.items() if name.startswith("psd_")})
    if settings["lowrank_r_max"] != r_max:
        raise CATConfigurationError("LowRank snapshot rank differs from scientific settings.")
    for name in ("write_conditional_variance", "write_unconditional_variance",
                 "write_conditional_trace", "write_unconditional_trace", "write_rb_gain"):
        if type(settings[name]) is not bool:
            raise CATConfigurationError(f"LowRank snapshot {name} must be boolean.")
    warmup = settings["warmup_steps_configured"]
    if warmup is not None and (type(warmup) is not int or warmup < 0):
        raise CATConfigurationError("LowRank snapshot configured warmup must be None or non-negative.")
    expected = settings["expected_warmup_observations"]
    if type(expected) is not int or not 0 <= expected < 2**63:
        raise CATConfigurationError("LowRank snapshot expected observations must be a non-negative int64.")
    if settings["active_set_regime"] not in ("always_all_active", "may_be_partial"):
        raise CATConfigurationError("LowRank snapshot active regime is invalid.")
    fatal = record.get("fatal_estimator_status")
    if type(fatal) is not int or not 0 <= fatal < 2**31:
        raise CATConfigurationError("LowRank snapshot fatal estimator status must be a non-negative int32.")

    validated["mu"] = _state_tensor(record, "mu", torch.float32, (dimension,))
    validated["D"] = _state_tensor(record, "D", torch.float32, (dimension,))
    validated["U_storage"] = _state_tensor(record, "U_storage", torch.float32, (dimension, r_max))
    if {"observe_i64", "observe_f64", "query_i64", "query_f64"} & record.keys():
        raise CATConfigurationError("LowRank snapshot must not contain positional telemetry.")
    for names, scalar_type in ((LOWRANK_OBSERVE_I64_FIELDS, int), (LOWRANK_QUERY_I64_FIELDS, int),
                               (LOWRANK_OBSERVE_F64_FIELDS, float), (LOWRANK_QUERY_F64_FIELDS, float)):
        for name in names:
            value = record.get(name)
            expected_type = bool if name in LOWRANK_QUERY_BOOLEAN_FIELDS else scalar_type
            if type(value) is not expected_type or (scalar_type is float and not math.isfinite(value)):
                raise CATConfigurationError(f"LowRank snapshot telemetry {name!r} is invalid.")
    stage = record.get("observe_failure_stage_code")
    if type(stage) is not int or stage not in LOWRANK_OBSERVE_FAILURE_STAGE_NAMES:
        raise CATConfigurationError("LowRank snapshot observation failure stage is invalid.")
    if record.get("observe_failure_stage") != LOWRANK_OBSERVE_FAILURE_STAGE_NAMES[stage]:
        raise CATConfigurationError("LowRank snapshot observation failure stage name is invalid.")
    receipt = ("observe_failure_candidate_diagonal", "observe_failure_raw_marginal",
               "observe_failure_factor_mass")
    if stage == 16:
        row = record.get("observe_failure_row")
        if type(row) is not int or not 0 <= row < dimension:
            raise CATConfigurationError("LowRank snapshot observation failure row is invalid.")
        for name in receipt:
            value = record.get(name)
            if not isinstance(value, torch.Tensor) or value.dtype != torch.float64 or value.shape != torch.Size([]):
                raise CATConfigurationError(f"LowRank snapshot failure receipt {name!r} is invalid.")
            validated[name] = value.detach().cpu().clone()
        candidate = validated[receipt[0]].item()
        if not math.isfinite(candidate) or candidate <= settings["psd_d_max"]:
            raise CATConfigurationError("LowRank snapshot candidate diagonal receipt is invalid.")
    else:
        for name in ("observe_failure_row", *receipt):
            if name not in record or record[name] is not None:
                raise CATConfigurationError(f"LowRank snapshot failure receipt {name!r} must be None.")
    validated["history_count"] = _state_tensor(record, "history_count", torch.int64, ())
    validated["history_pending_index"] = _state_tensor(
        record, "history_pending_index", torch.int64, ()
    )
    validated["history_epoch"] = _state_tensor(record, "history_epoch", torch.int64, ())
    validated["history_sequence_base"] = _state_tensor(
        record, "history_sequence_base", torch.int64, ()
    )
    validated["history_sequence"] = _state_tensor(
        record, "history_sequence", torch.int64, (history_capacity,)
    )
    validated["history_negative_rows"] = _state_tensor(
        record, "history_negative_rows", torch.int64, (history_capacity,)
    )
    if int(validated["history_count"].item()) > history_capacity:
        raise CATConfigurationError("LowRank state history_count exceeds history_capacity.")
    pending = int(validated["history_pending_index"].item())
    if pending < -1 or pending >= history_capacity:
        raise CATConfigurationError("LowRank state history_pending_index is outside capacity.")
    if bool((validated["D"] < 0).any().item()):
        raise CATConfigurationError("LowRank state diagonal must be non-negative.")
    if factor_width < r_max and bool((validated["U_storage"][:, factor_width:] != 0).any().item()):
        raise CATConfigurationError("LowRank state inactive factor suffix must be exact zero.")
    if type(record.get("rank_projection_block_fidelity")) is not bool:
        raise CATConfigurationError("LowRank state rank_projection_block_fidelity must be boolean.")
    expected_metadata = {
        "initial_state": "zero_no_prior",
        "lre_state_dtype": "float32",
        "lre_core_dtype": "float64",
        "covariance_normalization": "population",
        "covariance_update_policy": "cumulative_normalized_active_block",
        "covariance_projection_policy": "signed_core_qr_eigh_psd",
    }
    for name, expected in expected_metadata.items():
        if record.get(name) != expected:
            raise CATConfigurationError(f"LowRank state field {name!r} has an invalid value.")
    if record.get("lre_output_dtype") != "float32":
        raise CATConfigurationError("LowRank state lre_output_dtype must be float32.")
    return validated


@dataclass(frozen=True)
class LowRankMemoryEstimate:
    """Auditable CUDA byte estimate for one configured LowRank estimator."""

    state_bytes: int
    optimiser_bytes: int
    output_bytes: int
    telemetry_bytes: int
    history_bytes: int
    observation_workspace_bytes: int
    query_workspace_bytes: int

    @property
    def required_bytes(self) -> int:
        """Return the required bytes result for the supplied inputs."""
        return sum(
            (
                self.state_bytes,
                self.optimiser_bytes,
                self.output_bytes,
                self.telemetry_bytes,
                self.history_bytes,
                self.observation_workspace_bytes,
                self.query_workspace_bytes,
            )
        )

    def as_dict(self) -> dict[str, int]:
        """Return the decomposition used by preflight evidence."""

        return {
            "state_bytes": self.state_bytes,
            "optimiser_bytes": self.optimiser_bytes,
            "output_bytes": self.output_bytes,
            "telemetry_bytes": self.telemetry_bytes,
            "history_bytes": self.history_bytes,
            "observation_workspace_bytes": self.observation_workspace_bytes,
            "query_workspace_bytes": self.query_workspace_bytes,
            "required_bytes": self.required_bytes,
        }


def estimate_lowrank_memory_capacity(
    *,
    dimension: int,
    r_max: int,
    dtype_bytes: int,
    optimiser_state_multiplier: int,
    active_set_regime: str,
    observation_history_capacity: int = 1,
    write_conditional_variance: bool = False,
    write_unconditional_variance: bool = False,
    write_conditional_trace: bool = False,
    write_unconditional_trace: bool = False,
    write_rb_gain: bool = False,
    device: Any = "cuda",
) -> LowRankMemoryEstimate:
    """Estimate every persistent LowRank allocation without constructing it."""

    if dimension <= 0:
        raise CATConfigurationError("LowRank memory estimate requires a positive dimension.")
    if r_max < 0:
        raise CATConfigurationError("LowRank memory estimate requires a non-negative r_max.")
    if 2 * r_max + 1 >= dimension:
        raise CATConfigurationError("LowRank memory estimate requires 2*r_max + 1 < dimension.")
    if dtype_bytes <= 0 or optimiser_state_multiplier < 0:
        raise CATConfigurationError("LowRank memory estimate has invalid dtype or optimiser state size.")
    if active_set_regime not in {"always_all_active", "may_be_partial"}:
        raise CATConfigurationError("LowRank memory estimate has an invalid active-set regime.")
    if type(observation_history_capacity) is not int or observation_history_capacity < 1:
        raise CATConfigurationError("LowRank memory estimate requires a positive observation history capacity.")
    if write_rb_gain and not (write_conditional_trace and write_unconditional_trace):
        raise CATConfigurationError("LowRank RB gain requires both trace reductions.")

    # mu, D, and U_storage are state.  variance_buffer and mean_out are outputs
    # owned by every estimator, with conditional outputs added by request.
    state_bytes = (dimension * (2 + r_max)) * 4
    output_bytes = dimension * 4 * (
        2 + int(write_conditional_variance) + int(write_unconditional_variance)
    )
    optimiser_bytes = dimension * int(optimiser_state_multiplier) * dtype_bytes

    # Fixed estimator-owned counters, diagnostics, status and fidelity tensors.
    fixed_i64_elements = (
        2
        + len(LOWRANK_OBSERVE_I64_FIELDS)
        + LOWRANK_OBSERVE_OPERATION_FACTS
        + 1
        + 4
        + 1
        + 4
        + len(LOWRANK_QUERY_I64_FIELDS)
        + LOWRANK_QUERY_OPERATION_FACTS
        + 1
        + 4
        + 1
        + 8
        + 256 * 4
        + 4
        + 1
    )
    telemetry_bytes = (
        fixed_i64_elements * 8
        + (len(LOWRANK_OBSERVE_F64_FIELDS) + len(LOWRANK_QUERY_F64_FIELDS)) * 8
        + 3 * 4
        + 1
    )
    history_bytes = observation_history_capacity * 2 * 8
    for name, value in (
        ("state", state_bytes),
        ("output", output_bytes),
        ("optimiser", optimiser_bytes),
        ("telemetry", telemetry_bytes),
        ("history", history_bytes),
    ):
        _checked_capacity_bytes(value, name)
    build.ensure_lowrank_extension_loaded()
    observation_plan = build.query_workspace_sizes(
        "lowrank_observe_active_compact_out", d=dimension, r_max=r_max, device=device
    )
    observation_workspace_bytes = (
        int(observation_plan["algorithm_workspace_bytes"])
        + int(observation_plan["solver_workspace_bytes"])
    )
    query_workspace_bytes = 0
    if active_set_regime == "may_be_partial":
        query_plan = build.query_workspace_sizes(
            "lowrank_posterior_compact_values_out",
            d=dimension,
            r_max=r_max,
            device=device,
            write_mean=True,
            write_conditional_variance=write_conditional_variance,
            write_unconditional_variance=write_unconditional_variance,
            write_conditional_trace=write_conditional_trace,
            write_unconditional_trace=write_unconditional_trace,
            write_rb_gain=write_rb_gain,
        )
        query_workspace_bytes = (
            int(query_plan["algorithm_workspace_bytes"])
            + int(query_plan["solver_workspace_bytes"])
        )
    required_bytes = sum((
        state_bytes,
        optimiser_bytes,
        output_bytes,
        telemetry_bytes,
        history_bytes,
        observation_workspace_bytes,
        query_workspace_bytes,
    ))
    _checked_capacity_bytes(required_bytes, "total")
    return LowRankMemoryEstimate(
        state_bytes=state_bytes,
        optimiser_bytes=optimiser_bytes,
        output_bytes=output_bytes,
        telemetry_bytes=telemetry_bytes,
        history_bytes=history_bytes,
        observation_workspace_bytes=observation_workspace_bytes,
        query_workspace_bytes=query_workspace_bytes,
    )


class LowRankDiagonalEstimator(Estimator):
    """Maintain committed population covariance as diagonal plus low rank."""

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Declare estimator state and its single Gaussian distribution."""

        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if not torch.cuda.is_available():
            raise CATConfigurationError("LowRankDiagonalEstimator requires CUDA; CPU fallback is unsupported.")
        self.distribution = GaussianDistribution()
        lowrank = options.lowrank
        psd = options.psd
        if lowrank is None or psd is None:
            raise CATConfigurationError("LowRankDiagonalEstimator requires low-rank and PSD options.")
        device = runtime.device
        if device.type != "cuda":
            raise CATConfigurationError("LowRankDiagonalEstimator device must be CUDA.")
        self.device = device
        self.index_dtype = torch.int64
        self.value_dtype = torch.float32
        self.active_set_regime = runtime.active_set_regime
        if self.active_set_regime not in {"always_all_active", "may_be_partial"}:
            raise CATConfigurationError("LowRankDiagonalEstimator active_set_regime is outside the closed enum.")
        self.uses_posterior_queries = self.active_set_regime == "may_be_partial"
        self.r_max = int(lowrank.r_max)
        if self.r_max < 0:
            raise CATConfigurationError("LowRankDiagonalEstimator requires a non-negative r_max.")
        if type(dimension) is not int or dimension <= 1:
            raise CATConfigurationError("LowRankDiagonalEstimator requires dimension > 1.")
        if 2 * self.r_max + 1 >= dimension:
            raise CATConfigurationError(
                "LowRankDiagonalEstimator requires 2*r_max + 1 < dimension."
            )
        self.observation_history_capacity = int(runtime.observation_history_capacity)
        if self.observation_history_capacity < 1:
            raise CATConfigurationError("LowRank observation history capacity must be positive.")
        self.write_conditional_variance = bool(runtime.write_conditional_variance)
        self.write_unconditional_variance = bool(runtime.write_unconditional_variance)
        self.write_conditional_trace = bool(runtime.write_conditional_trace)
        self.write_unconditional_trace = bool(runtime.write_unconditional_trace)
        self.write_rb_gain = bool(runtime.write_rb_gain)
        if self.write_rb_gain and not (self.write_conditional_trace and self.write_unconditional_trace):
            raise CATConfigurationError("LowRankDiagonal RB gain requires both trace reductions.")
        build.ensure_lowrank_extension_loaded(
            runtime.source_root,
            runtime.extension_build_dir,
        )
        required_ops = {
            "lowrank_observe_workspace_sizes",
            "lowrank_observe_active_compact_out",
            "lowrank_state_token_out",
            "lowrank_observation_history_reset",
            "lowrank_variance_out",
        }
        if self.uses_posterior_queries:
            required_ops.add("lowrank_posterior_compact_values_out")
        require_registered_ops(tuple(sorted(required_ops)))
        observe_plan = build.query_workspace_sizes(
            "lowrank_observe_active_compact_out",
            d=dimension,
            r_max=self.r_max,
            device=device,
        )
        query_plan = (
            build.query_workspace_sizes(
                "lowrank_posterior_compact_values_out",
                d=dimension,
                r_max=self.r_max,
                device=device,
                write_mean=True,
                write_conditional_variance=self.write_conditional_variance,
                write_unconditional_variance=self.write_unconditional_variance,
                write_conditional_trace=self.write_conditional_trace,
                write_unconditional_trace=self.write_unconditional_trace,
                write_rb_gain=self.write_rb_gain,
            )
            if self.uses_posterior_queries
            else {"algorithm_workspace_bytes": 0, "solver_workspace_bytes": 0}
        )
        self.observation_count = 0
        self.factor_width = torch.zeros((), dtype=torch.int32, device=device)
        self.mu = torch.zeros(dimension, dtype=torch.float32, device=device)
        self.D = torch.zeros(dimension, dtype=torch.float32, device=device)
        self.U_storage = torch.zeros((dimension, self.r_max), dtype=torch.float32, device=device)
        self._state_column_indices = torch.arange(
            self.r_max,
            dtype=torch.int64,
            device=device,
        )
        self._state_validation_mask = torch.empty(
            (dimension, self.r_max),
            dtype=torch.bool,
            device=device,
        )
        self._state_width_valid = torch.empty((), dtype=torch.bool, device=device)
        self._state_active_columns = torch.empty(self.r_max, dtype=torch.bool, device=device)
        self.observation_count_device = torch.zeros((), dtype=torch.int64, device=device)
        self.expected_warmup_observations_device = torch.tensor(
            int(runtime.expected_warmup_observations),
            dtype=torch.int64,
            device=device,
        )
        self.observe_i64 = torch.zeros(22, dtype=torch.int64, device=device)
        self.observe_f64 = torch.zeros(19, dtype=torch.float64, device=device)
        self.observe_operation_facts = torch.zeros(LOWRANK_OBSERVE_OPERATION_FACTS, dtype=torch.int64, device=device)
        self.observe_flops = torch.zeros((), dtype=torch.int64, device=device)
        self.observe_measurement_error = torch.zeros(4, dtype=torch.int64, device=device)
        self.observe_first_failed_step = torch.full((), -1, dtype=torch.int64, device=device)
        token_seed = hashlib.sha256(
            f"cat_lowrank_estimator_state_token_v1|{dimension}|{self.r_max}".encode("utf-8")
        ).digest()
        self.state_token = torch.tensor(
            [
                int.from_bytes(token_seed[offset : offset + 8], "little", signed=True)
                for offset in range(0, 32, 8)
            ],
            dtype=torch.int64,
            device=device,
        )
        self.state_token_seed = self.state_token.clone()
        self.previous_state_token = torch.empty_like(self.state_token)
        self.state_token_active_count = torch.zeros((), dtype=torch.int64, device=device)
        self.token_partials = torch.empty((256, 4), dtype=torch.int64, device=device)
        self.history_count = torch.zeros((), dtype=torch.int64, device=device)
        self.history_pending_index = torch.full((), -1, dtype=torch.int64, device=device)
        self.history_epoch = torch.zeros((), dtype=torch.int64, device=device)
        self.history_sequence_base = torch.zeros((), dtype=torch.int64, device=device)
        self.history_sequence = torch.zeros(
            self.observation_history_capacity, dtype=torch.int64, device=device
        )
        self.history_negative_rows = torch.zeros(
            self.observation_history_capacity, dtype=torch.int64, device=device
        )
        self.rank_projection_block_fidelity = torch.ones((), dtype=torch.uint8, device=device)
        self.fatal_selector_status = runtime.fatal_selector_status
        if self.fatal_selector_status is None:
            self.fatal_selector_status = torch.zeros((), dtype=torch.int32, device=device)
        require_cuda_tensor(
            self.fatal_selector_status,
            dtype=torch.int32,
            ndim=0,
            min_numel=1,
            name="fatal_selector_status",
        )
        self.fatal_estimator_status = (
            fatal_status if fatal_status is not None else torch.zeros((), dtype=torch.int32, device=device)
        )
        require_cuda_tensor(
            self.fatal_estimator_status,
            dtype=torch.int32,
            ndim=0,
            min_numel=1,
            name="fatal_estimator_status",
        )
        torch.ops.CAT.lowrank_state_token_out(
            self.state_token,
            self.previous_state_token,
            self.mu,
            self.D,
            self.U_storage,
            self.token_partials,
            self.observation_count_device,
            self.factor_width,
            self.observe_i64,
            self.observe_f64,
            self.state_token_active_count,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            0,
            True,
        )
        self.mean_out = torch.zeros(dimension, dtype=torch.float32, device=device)
        self.conditional_out = (
            torch.zeros(dimension, dtype=torch.float32, device=device)
            if self.write_conditional_variance
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        self.unconditional_out = (
            torch.zeros(dimension, dtype=torch.float32, device=device)
            if self.write_unconditional_variance
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        self.zero_length_query_output = torch.empty(0, dtype=torch.float32, device=device)
        self.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64, device=device)
        self.query_operation_facts = torch.zeros(LOWRANK_QUERY_OPERATION_FACTS, dtype=torch.int64, device=device)
        self.query_flops = torch.zeros((), dtype=torch.int64, device=device)
        self.query_measurement_error = torch.zeros(4, dtype=torch.int64, device=device)
        self.query_first_failed_step = torch.full((), -1, dtype=torch.int64, device=device)
        self.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_fidelity"]] = 1
        self.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64, device=device)
        self.query_workspace = torch.empty(
            query_plan["algorithm_workspace_bytes"],
            dtype=torch.uint8,
            device=device,
        )
        self.query_solver_workspace = torch.empty(
            query_plan["solver_workspace_bytes"],
            dtype=torch.uint8,
            device=device,
        )
        self.observation_workspace = torch.empty(
            observe_plan["algorithm_workspace_bytes"],
            dtype=torch.uint8,
            device=device,
        )
        self.signed_core_workspace = torch.empty(
            observe_plan["solver_workspace_bytes"],
            dtype=torch.uint8,
            device=device,
        )
        self.variance_buffer = torch.zeros(dimension, dtype=torch.float32, device=device)
        self.workspace_queries = {
            "observe": observe_plan,
            "posterior": query_plan,
        }

    def _borrow_observation_workspace_from(self, owner: "LowRankDiagonalEstimator") -> None:
        """Bind barrier-only observation scratch without widening the public factory API."""

        if not isinstance(owner, LowRankDiagonalEstimator):
            raise TypeError("observation workspace owner must be LowRankDiagonalEstimator")
        if owner.dimension != self.dimension:
            raise ValueError("observation workspace owner dimension does not match")
        if owner.r_max != self.r_max:
            raise ValueError("observation workspace owner rank does not match")
        if owner.observation_workspace.device != self.mu.device:
            raise ValueError("observation workspace owner device does not match")
        if (
            owner.observation_workspace.numel()
            != self.workspace_queries["observe"]["algorithm_workspace_bytes"]
            or owner.signed_core_workspace.numel()
            != self.workspace_queries["observe"]["solver_workspace_bytes"]
        ):
            raise ValueError("observation workspace owner capacity does not match")
        self.observation_workspace = owner.observation_workspace
        self.signed_core_workspace = owner.signed_core_workspace

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Write a conditional mean into the setup-owned query buffer."""

        if step < 0:
            raise ValueError("step must be non-negative")
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(S, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="S")
        require_cuda_tensor(n_A, dtype=torch.int64, min_numel=1, name="active_count")
        require_cuda_tensor(n_S, dtype=torch.int64, min_numel=1, name="dormant_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, name="g_A")
        if not self.uses_posterior_queries:
            return self._result(self.mean_out)
        self.distribution.conditional(
            mu=self.mu,
            D=self.D,
            U_storage=self.U_storage,
            factor_width=self.factor_width,
            A=A,
            n_A=n_A,
            S=S,
            n_S=n_S,
            g_A=g_A,
            mean_out=self.mean_out,
            conditional_out=self.conditional_out,
            unconditional_out=self.unconditional_out,
            query_i64=self.query_i64,
            query_f64=self.query_f64,
            fatal_selector_status=self.fatal_selector_status,
            fatal_estimator_status=self.fatal_estimator_status,
            query_operation_facts=self.query_operation_facts,
            query_flops=self.query_flops,
            query_measurement_error=self.query_measurement_error,
            query_first_failed_step=self.query_first_failed_step,
            query_workspace=self.query_workspace,
            query_solver_workspace=self.query_solver_workspace,
            lowrank=self.options.lowrank,
            psd=self.options.psd,
            write_mean=True,
            write_conditional_variance=self.write_conditional_variance,
            write_unconditional_variance=self.write_unconditional_variance,
            write_conditional_trace=self.write_conditional_trace,
            write_unconditional_trace=self.write_unconditional_trace,
            write_rb_gain=self.write_rb_gain,
            step=int(step),
        )
        return self._result(self.mean_out)

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Atomically commit one exact partial population-covariance update."""

        if step < 0:
            raise ValueError("step must be non-negative")
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(n_A, dtype=torch.int64, min_numel=1, name="active_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, name="g_A")
        torch.ops.CAT.lowrank_state_token_out(
            self.state_token,
            self.previous_state_token,
            self.mu,
            self.D,
            self.U_storage,
            self.token_partials,
            self.observation_count_device,
            self.factor_width,
            self.observe_i64,
            self.observe_f64,
            n_A,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            int(step),
            False,
        )
        torch.ops.CAT.lowrank_observe_active_compact_out(
            self.mu,
            self.D,
            self.U_storage,
            self.factor_width,
            self.observation_count_device,
            self.observe_i64,
            self.observe_f64,
            self.history_count,
            self.history_pending_index,
            self.history_epoch,
            self.history_sequence_base,
            self.history_sequence,
            self.history_negative_rows,
            self.rank_projection_block_fidelity,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            A,
            n_A,
            g_A,
            self.expected_warmup_observations_device,
            self.r_max,
            float(self.options.psd.d_max),
            float(self.options.lowrank.eig_tol),
            float(self.options.lowrank.eig_abs_tol),
            float(self.options.lowrank.residual_abs_tol),
            float(self.options.lowrank.residual_rel_tol),
            self.observe_operation_facts,
            self.observe_flops,
            self.observe_measurement_error,
            self.observe_first_failed_step,
            int(step),
            self.observation_workspace,
            self.signed_core_workspace,
        )
        self.state_token.copy_(self.state_token_seed)
        torch.ops.CAT.lowrank_state_token_out(
            self.state_token,
            self.previous_state_token,
            self.mu,
            self.D,
            self.U_storage,
            self.token_partials,
            self.observation_count_device,
            self.factor_width,
            self.observe_i64,
            self.observe_f64,
            n_A,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            int(step),
            True,
        )
        self.observation_count = self.observation_count_device

    @property
    def pre_observation_state_digest_device(self) -> torch.Tensor:
        """Return the device token for the committed state before the last observe."""

        return self.previous_state_token

    def _refresh_state_token(self) -> None:
        """Recompute the device identity from the current committed state."""

        self.state_token.copy_(self.state_token_seed)
        torch.ops.CAT.lowrank_state_token_out(
            self.state_token,
            self.previous_state_token,
            self.mu,
            self.D,
            self.U_storage,
            self.token_partials,
            self.observation_count_device,
            self.factor_width,
            self.observe_i64,
            self.observe_f64,
            self.state_token_active_count,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            0,
            True,
        )

    @property
    def state_digest_device(self) -> torch.Tensor:
        """Return the current device estimator-state transition token."""

        return self.state_token

    def _variance(self) -> Any:
        """Return the committed diagonal of D + U U^T."""

        torch.ops.CAT.lowrank_variance_out(
            self.D,
            self.U_storage,
            self.factor_width,
            self.fatal_estimator_status,
            self.runtime.fatal_selector_status,
            self.variance_buffer,
        )
        return self.variance_buffer

    def _reset_observation_history(self) -> None:
        """Retire transient history while preserving produced scalar telemetry and fitted state."""

        torch.ops.CAT.lowrank_observation_history_reset(
            self.history_count,
            self.history_pending_index,
            self.history_epoch,
            self.history_sequence_base,
            self.history_sequence,
            self.history_negative_rows,
            self.fatal_selector_status,
            self.fatal_estimator_status,
        )

    def _variance_at(self, indices: Any) -> Any:
        """Return committed marginal variance at selected indices."""

        require_cuda_tensor(indices, dtype=torch.int64, ndim=1, name="indices")
        return self._variance().index_select(0, indices)

    def report(self) -> Mapping[str, Any]:
        """Decode produced scalar telemetry at an already synchronised boundary.

        Returned Python values are owned. No fitted tensor or numerical operation
        is needed. Applicability flags govern their own nullable query statistics.
        """
        result: dict[str, Any] = {
            "initial_state": "zero_no_prior",
            "lre_state_dtype": "float32",
            "lre_core_dtype": "float64",
            "lre_output_dtype": "float32",
            "covariance_normalization": "population",
            "covariance_update_policy": "cumulative_normalized_active_block",
            "covariance_projection_policy": "signed_core_qr_eigh_psd",
            "observation_count": int(self.observation_count_device.detach().cpu().item()),
            "factor_width": int(self.factor_width.detach().cpu().item()),
            "rank_projection_block_fidelity": bool(self.rank_projection_block_fidelity.detach().cpu().item()),
            "fatal_estimator_status": int(self.fatal_estimator_status.detach().cpu().item()),
        }
        for fields, tensor in (
            (LOWRANK_OBSERVE_I64_FIELDS, self.observe_i64),
            (LOWRANK_OBSERVE_F64_FIELDS, self.observe_f64),
            (LOWRANK_QUERY_I64_FIELDS, self.query_i64),
            (LOWRANK_QUERY_F64_FIELDS, self.query_f64),
        ):
            result.update(zip(fields, tensor.detach().cpu().tolist(), strict=True))
        result["effective_rank_final"] = result["factor_width"]
        result["factor_width_final"] = result["factor_width"]
        failure_stage_code = int(
            self.observe_operation_facts[LOWRANK_OBSERVE_FAILURE_STAGE_SLOT].detach().cpu().item()
        )
        if failure_stage_code not in LOWRANK_OBSERVE_FAILURE_STAGE_NAMES:
            raise RuntimeError(f"unknown LowRank observation failure stage: {failure_stage_code}")
        result["observe_failure_stage_code"] = failure_stage_code
        result["observe_failure_stage"] = LOWRANK_OBSERVE_FAILURE_STAGE_NAMES[failure_stage_code]
        failure_row = int(
            self.observe_operation_facts[LOWRANK_OBSERVE_FAILURE_ROW_SLOT].detach().cpu().item()
        )
        result["observe_failure_row"] = None if failure_row < 0 else failure_row
        failure_value_bits = int(
            self.observe_operation_facts[LOWRANK_OBSERVE_FAILURE_VALUE_BITS_SLOT].detach().cpu().item()
        )
        result["observe_failure_candidate_diagonal"] = (
            None
            if result["observe_failure_row"] is None
            else struct.unpack("=d", struct.pack("=Q", failure_value_bits & ((1 << 64) - 1)))[0]
        )
        for name, slot in (
            ("observe_failure_raw_marginal", LOWRANK_OBSERVE_FAILURE_RAW_MARGINAL_BITS_SLOT),
            ("observe_failure_factor_mass", LOWRANK_OBSERVE_FAILURE_FACTOR_MASS_BITS_SLOT),
        ):
            bits = int(self.observe_operation_facts[slot].detach().cpu().item())
            result[name] = (
                None
                if result["observe_failure_row"] is None
                else struct.unpack("=d", struct.pack("=Q", bits & ((1 << 64) - 1)))[0]
            )
        for name in LOWRANK_QUERY_I64_FIELDS:
            if name.endswith("_applicable") or name == "solve_clamp_fraction_fidelity":
                result[name] = bool(result[name])
        for name in LOWRANK_QUERY_F64_FIELDS[:8]:
            if not result["solve_metrics_applicable"]:
                result[name] = None
        if result["conditional_variance_call_count"] == 0:
            result["psd_min_cond_var_last"] = None
            result["solve_conditional_variance_roundoff_clamp_count_total"] = None
        for name, flag in (
            ("conditional_variance_trace_last", "conditional_trace_metrics_applicable"),
            ("unconditional_variance_trace_last", "unconditional_trace_metrics_applicable"),
            ("rb_gain_proxy_last", "rb_gain_metrics_applicable"),
            ("rb_gain_fraction_last", "rb_gain_fraction_applicable"),
        ):
            if not result[flag]:
                result[name] = None
        for prefix in ("conditional_query", "conditional_trace", "rb_gain"):
            result[prefix + "_semantics_label"] = _query_semantics_label(result[prefix + "_semantics_code_last"])
        if self.runtime.warmup_steps_configured is None:
            del result["warmup_observation_count"]
            del result["sparse_observation_count"]
        else:
            result["warmup_steps_configured"] = self.runtime.warmup_steps_configured
        return result

    def _copy_step_telemetry(
        self,
        *,
        observe_i64_destination: torch.Tensor,
        query_i64_destination: torch.Tensor,
        query_f64_destination: torch.Tensor,
        factor_width_destination: torch.Tensor,
        step: int,
        allow_completed_step: bool = False,
    ) -> bool:
        """Copy current LowRank telemetry into recorder-owned CUDA buffers.

        The recorder owns all destination storage. This method owns the source
        slot mapping and performs only non-blocking device-to-device copies.
        The recorder enforces whether a completed step is admissible.
        """

        if type(step) is not int or step < 0:
            raise ValueError("LowRank telemetry step must be a non-negative integer")
        if type(allow_completed_step) is not bool:
            raise TypeError("allow_completed_step must be a bool")
        destinations = (
            (observe_i64_destination, torch.int64, (4,), "observe_i64_destination"),
            (query_i64_destination, torch.int64, (7,), "query_i64_destination"),
            (query_f64_destination, torch.float64, (2,), "query_f64_destination"),
            (factor_width_destination, torch.int64, (), "factor_width_destination"),
        )
        estimator_device = torch.device(self.device)
        for destination, dtype, shape, name in destinations:
            if not isinstance(destination, torch.Tensor):
                raise TypeError(f"{name} must be a CUDA tensor")
            if destination.device.type != estimator_device.type or (
                estimator_device.index is not None
                and destination.device.index != estimator_device.index
            ):
                raise ValueError(f"{name} must use estimator device {self.device}")
            if destination.dtype != dtype or tuple(destination.shape) != shape:
                raise ValueError(f"{name} must have dtype {dtype} and shape {shape}")
            if not destination.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
        observe_i64_destination[0].copy_(
            self.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["signed_core_input_width_last"]],
            non_blocking=True,
        )
        observe_i64_destination[1].copy_(
            self.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["projection_count"]],
            non_blocking=True,
        )
        observe_i64_destination[2].copy_(
            self.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["rank_truncation_step_count"]],
            non_blocking=True,
        )
        observe_i64_destination[3].copy_(
            self.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["diagonal_projection_coordinate_count_last"]],
            non_blocking=True,
        )
        query_i64_destination[0].copy_(
            self.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_rescue_count"]],
            non_blocking=True,
        )
        query_i64_destination[1].copy_(
            self.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_eigen_floor_rescue_count"]],
            non_blocking=True,
        )
        query_i64_destination[2].copy_(
            self.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_active_diagonal_clamp_count_total"]],
            non_blocking=True,
        )
        query_i64_destination[3].copy_(
            self.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_conditional_variance_roundoff_clamp_count_total"]],
            non_blocking=True,
        )
        query_i64_destination[4].copy_(
            self.query_operation_facts[LOWRANK_QUERY_JITTER_DIAGONAL_UPDATE_FACT_SLOT],
            non_blocking=True,
        )
        query_i64_destination[5].copy_(
            self.query_operation_facts[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT],
            non_blocking=True,
        )
        query_i64_destination[6].copy_(
            self.query_operation_facts[LOWRANK_QUERY_RESCUE_ARITHMETIC_FLOPS_FACT_SLOT],
            non_blocking=True,
        )
        query_f64_destination[0].copy_(
            self.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_jitter_used_last"]],
            non_blocking=True,
        )
        query_f64_destination[1].copy_(
            self.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_eigen_floor_last"]],
            non_blocking=True,
        )
        factor_width_destination.copy_(self.factor_width, non_blocking=True)
        return True

    def snapshot_state(self) -> dict[str, Any]:
        """Return one complete detached CPU checkpoint record."""

        stage = int(self.observe_operation_facts[LOWRANK_OBSERVE_FAILURE_STAGE_SLOT].detach().cpu().item())
        if stage not in LOWRANK_OBSERVE_FAILURE_STAGE_NAMES:
            raise CATConfigurationError(f"Unknown LowRank observation failure stage: {stage}.")
        facts = {}
        for names, values in ((LOWRANK_OBSERVE_I64_FIELDS, self.observe_i64),
                              (LOWRANK_OBSERVE_F64_FIELDS, self.observe_f64),
                              (LOWRANK_QUERY_I64_FIELDS, self.query_i64),
                              (LOWRANK_QUERY_F64_FIELDS, self.query_f64)):
            facts.update(zip(names, values.detach().cpu().tolist()))
        for name in LOWRANK_QUERY_BOOLEAN_FIELDS:
            if facts[name] not in (0, 1):
                raise CATConfigurationError(f"LowRank snapshot telemetry {name!r} must be 0 or 1.")
            facts[name] = bool(facts[name])
        receipt = {"observe_failure_row": None, "observe_failure_candidate_diagonal": None,
                   "observe_failure_raw_marginal": None, "observe_failure_factor_mass": None}
        if stage == 16:
            receipt["observe_failure_row"] = int(self.observe_operation_facts[LOWRANK_OBSERVE_FAILURE_ROW_SLOT].detach().cpu().item())
            for name, slot in (("observe_failure_candidate_diagonal", LOWRANK_OBSERVE_FAILURE_VALUE_BITS_SLOT),
                               ("observe_failure_raw_marginal", LOWRANK_OBSERVE_FAILURE_RAW_MARGINAL_BITS_SLOT),
                               ("observe_failure_factor_mass", LOWRANK_OBSERVE_FAILURE_FACTOR_MASS_BITS_SLOT)):
                receipt[name] = self.observe_operation_facts[slot].detach().cpu().clone().view(torch.float64)
        return validate_lowrank_state_record(
            {
                "format_version": LOWRANK_STATE_FORMAT_VERSION,
                "dimension": self.dimension,
                "r_max": self.r_max,
                "settings": {
                    **{"lowrank_" + name: value for name, value in asdict(self.options.lowrank).items()},
                    **{"psd_" + name: value for name, value in asdict(self.options.psd).items()},
                    **{name: bool(getattr(self, name)) for name in (
                        "write_conditional_variance", "write_unconditional_variance",
                        "write_conditional_trace", "write_unconditional_trace", "write_rb_gain",
                    )},
                    "active_set_regime": self.runtime.active_set_regime,
                    "expected_warmup_observations": int(self.expected_warmup_observations_device.detach().cpu().item()),
                    "warmup_steps_configured": self.runtime.warmup_steps_configured,
                },
                "fatal_estimator_status": int(self.fatal_estimator_status.detach().cpu().item()),
                "initial_state": "zero_no_prior",
                "lre_state_dtype": "float32",
                "lre_core_dtype": "float64",
                "lre_output_dtype": "float32",
                "covariance_normalization": "population",
                "covariance_update_policy": "cumulative_normalized_active_block",
                "covariance_projection_policy": "signed_core_qr_eigh_psd",
                "observation_count": int(self.observation_count_device.detach().cpu().item()),
                "history_capacity": self.observation_history_capacity,
                "factor_width": int(self.factor_width.detach().cpu().item()),
                "mu": self.mu,
                "D": self.D,
                "U_storage": self.U_storage,
                **facts,
                "observe_failure_stage_code": stage,
                "observe_failure_stage": LOWRANK_OBSERVE_FAILURE_STAGE_NAMES[stage],
                **receipt,
                "history_count": self.history_count,
                "history_pending_index": self.history_pending_index,
                "history_epoch": self.history_epoch,
                "history_sequence_base": self.history_sequence_base,
                "history_sequence": self.history_sequence,
                "history_negative_rows": self.history_negative_rows,
                "rank_projection_block_fidelity": bool(
                    self.rank_projection_block_fidelity.detach().cpu().item()
                ),
            }
        )



def _query_semantics_label(code: Any) -> str:
    """Implement the query semantics label operation for the supplied inputs."""
    value = int(code.detach().cpu().item()) if isinstance(code, torch.Tensor) else int(code)
    if value == 0:
        return "not_applicable"
    if value == 1:
        return "unregularised"
    if value == 2:
        return "regularised_surrogate"
    raise RuntimeError(f"unknown LowRank query semantic code: {value}")
