"""LowRankDiagonal estimator state evidence tests."""

from __future__ import annotations

import pytest
import torch
import os
import struct
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints, Literal
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions

from cat.estimators.lowrank_diagonal import (
    LOWRANK_OBSERVE_F64_FIELDS,
    LOWRANK_OBSERVE_I64_FIELDS,
    LOWRANK_OBSERVE_I64_SLOTS,
    LOWRANK_QUERY_F64_FIELDS,
    LOWRANK_QUERY_I64_FIELDS,
    LOWRANK_QUERY_BOOLEAN_FIELDS,
    LOWRANK_QUERY_F64_SLOTS,
    LOWRANK_QUERY_I64_SLOTS,
    LOWRANK_QUERY_JITTER_DIAGONAL_UPDATE_FACT_SLOT,
    LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT,
    LowRankDiagonalEstimator,
    validate_lowrank_state_record,
)
from cat.estimators.base import EstimateResult, _EstimatorRuntime as EstimatorRuntime
from cat.state import copy_estimator_state, _copy_estimator_state_device, export_estimator_state


def test_estimate_result_is_frozen_and_typed() -> None:
    """EstimateResult exposes one immutable typed result contract."""
    assert EstimateResult.__dataclass_params__.frozen is True
    assert tuple(field.name for field in fields(EstimateResult)) == (
        "values",
        "semantics",
        "conditional_variance_diag",
    )
    hints = get_type_hints(EstimateResult)
    assert hints["values"] == torch.Tensor | None
    assert hints["semantics"] == Literal["estimated", "logical_zero"]
    assert hints["conditional_variance_diag"] == torch.Tensor | None


def test_uncertainty_telemetry_is_not_part_of_estimate_result() -> None:
    """Trace, gain and applicability remain report telemetry rather than query results."""

    result_fields = {field.name for field in fields(EstimateResult)}
    assert result_fields == {"values", "semantics", "conditional_variance_diag"}
    assert {"conditional_variance_trace_last", "rb_gain_proxy_last", "rb_gain_fraction_last"}.isdisjoint(
        result_fields
    )
    report_fields = {
        "conditional_variance_trace_last",
        "unconditional_variance_trace_last",
        "rb_gain_proxy_last",
        "rb_gain_fraction_last",
        "conditional_trace_metrics_applicable",
        "rb_gain_metrics_applicable",
    }
    assert report_fields.issubset(set(LOWRANK_QUERY_F64_FIELDS) | set(LOWRANK_QUERY_I64_FIELDS))


@pytest.mark.cuda
def test_private_capture_step_telemetry_copies_each_estimator_slot_to_recorder_buffers() -> None:
    """The estimator boundary copies every required historical value exactly once."""

    assert torch.cuda.is_available()
    owner = object.__new__(LowRankDiagonalEstimator)
    owner.device = torch.device("cuda")
    owner.observe_i64 = torch.zeros(len(LOWRANK_OBSERVE_I64_FIELDS), dtype=torch.int64, device="cuda")
    owner.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64, device="cuda")
    owner.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64, device="cuda")
    owner.query_operation_facts = torch.zeros(30, dtype=torch.int64, device="cuda")
    owner.factor_width = torch.tensor(7, dtype=torch.int64, device="cuda")
    owner.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["signed_core_input_width_last"]] = 11
    owner.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["projection_count"]] = 13
    owner.observe_i64[LOWRANK_OBSERVE_I64_SLOTS["rank_truncation_step_count"]] = 17
    owner.observe_i64[
        LOWRANK_OBSERVE_I64_SLOTS["diagonal_projection_coordinate_count_last"]
    ] = 19
    owner.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_rescue_count"]] = 23
    owner.query_i64[LOWRANK_QUERY_I64_SLOTS["psd_eigen_floor_rescue_count"]] = 29
    owner.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_active_diagonal_clamp_count_total"]] = 31
    owner.query_i64[
        LOWRANK_QUERY_I64_SLOTS["solve_conditional_variance_roundoff_clamp_count_total"]
    ] = 37
    owner.query_operation_facts[LOWRANK_QUERY_JITTER_DIAGONAL_UPDATE_FACT_SLOT] = 41
    owner.query_operation_facts[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT] = 43
    owner.query_operation_facts[29] = 47
    owner.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_jitter_used_last"]] = 47.0
    owner.query_f64[LOWRANK_QUERY_F64_SLOTS["psd_eigen_floor_last"]] = 53.0

    observe_destination = torch.empty(4, dtype=torch.int64, device="cuda")
    query_i64_destination = torch.empty(7, dtype=torch.int64, device="cuda")
    query_f64_destination = torch.empty(2, dtype=torch.float64, device="cuda")
    factor_width_destination = torch.empty((), dtype=torch.int64, device="cuda")

    assert owner._copy_step_telemetry(
        observe_i64_destination=observe_destination,
        query_i64_destination=query_i64_destination,
        query_f64_destination=query_f64_destination,
        factor_width_destination=factor_width_destination,
        step=4,
    ) is True
    torch.cuda.synchronize()

    assert observe_destination.cpu().tolist() == [11, 13, 17, 19]
    assert query_i64_destination.cpu().tolist() == [23, 29, 31, 37, 41, 43, 47]
    assert query_f64_destination.cpu().tolist() == [47.0, 53.0]
    assert int(factor_width_destination.cpu().item()) == 7


def test_lowrank_state_has_no_forbidden_alternate_accumulators() -> None:
    """The estimator state contains no pair, EMA or fixed-weight alternate algorithm fields."""

    source = Path("src/cat/estimators/lowrank_diagonal.py").read_text(encoding="utf-8")
    forbidden = (
        "pair_count",
        "per_coordinate_count",
        "ema_mass",
        "sparse_mode_phase",
        "fixed_innovation_weight",
    )
    assert all(name not in source for name in forbidden)
    observation = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    candidate = observation[
        observation.index("__global__ void build_observation_candidate_kernel") :
        observation.index("__global__ void form_signed_core_kernel")
    ]
    assert "const bool active = full_update || active_membership[row] != 0" in candidate
    assert "const int active_pos = full_update ? static_cast<int>(row) : (active ? active_position[row] : -1)" in candidate
    assert "g_A[active_pos]" in candidate
    assert "const long long n_plus = n_minus + 1" in candidate
    assert "const double alpha = n_minus == 0 ? 0.0" in candidate
    assert "const double kappa =" in candidate
    assert "innovation) / static_cast<double>(n_plus)" in candidate
    assert "beta" not in candidate
    assert "fixed_innovation_weight" not in candidate
    assert "pair_count" not in candidate
    assert "per_coordinate_count" not in candidate
    alternate_algorithm_terms = (
        "ema_mass",
        "moving_average",
        "factor_row_age",
        "positive_only",
        "support_graph",
        "imputed_observation",
    )
    assert all(term not in source for term in alternate_algorithm_terms)
    assert all(term not in observation for term in alternate_algorithm_terms)


def test_lowrank_observation_uses_cumulative_population_and_signed_qr_eigh() -> None:
    """The native observation path contains the declared recurrence and projection stages."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")

    assert "const double alpha = n_minus == 0 ? 0.0" in source
    assert "const double kappa =" in source
    assert "innovation) / static_cast<double>(n_plus)" in source
    assert "cusolverDnSgeqrf" in source
    assert "cusolverDnDsyevd" in source
    assert "form_signed_core_kernel" in source
    assert "project_core_kernel" in source


def test_projection_telemetry_names_representation_facts_not_support_counts() -> None:
    """Projection telemetry describes numerical representation and excludes empirical support counts."""

    representation_fields = {
        "factor_width",
        "diagonal_projection_mass_max",
        "projection_AA_residual_fro_max",
        "projection_AS_residual_fro_max",
        "projection_SS_residual_fro_max",
        "projection_marginal_residual_max",
    }
    assert representation_fields <= set(LOWRANK_OBSERVE_I64_FIELDS) | set(LOWRANK_OBSERVE_F64_FIELDS) | {
        "factor_width"
    }
    source = Path("src/cat/estimators/lowrank_diagonal.py").read_text(encoding="utf-8")
    for forbidden in ("pair_count", "per_coordinate_count", "empirical_pair_count", "observation_support_count"):
        assert forbidden not in source


def test_projection_keeps_candidate_components_and_factor_width_separate() -> None:
    """Projection stages use separate candidate buffers and commit an effective width."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    for kernel in (
        "__global__ void build_observation_candidate_kernel",
        "__global__ void form_signed_core_kernel",
        "__global__ void project_core_kernel",
        "__global__ void form_projected_candidate_kernel",
    ):
        assert kernel in source
    candidate = source[source.index("__global__ void form_projected_candidate_kernel") :]
    assert "float* candidate_U" in candidate
    assert "float* candidate_D" in candidate
    assert "col < r_max" in candidate
    assert "*factor_width = static_cast<int>(effective_rank);" in source


def test_projected_candidate_factor_is_accumulated_in_fp64_before_one_cast() -> None:
    """The fixed projection path accumulates each candidate row in FP64."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void form_projected_candidate_kernel")
    end = source.index("__global__ void compact_post_cast_candidate_kernel", start)
    body = source[start:end]

    assert "double value = 0.0;" in body
    assert "static_cast<double>(Q[basis * d + row])" in body
    assert "static_cast<float>(value)" in body
    assert "float value = 0.0f;" not in body


def test_zero_width_projection_does_not_repeat_candidate_zeroing(repository_root) -> None:
    """A zero-width candidate records its post-cast count without scanning model rows again."""

    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    kernel_start = source.index("__global__ void copy_compacted_candidate_kernel")
    kernel_end = source.index("__global__ void block_residual_reduction_kernel", kernel_start)
    kernel = source[kernel_start:kernel_end]
    assert "if (retained == 0)" in kernel
    zero_width = kernel.index("if (retained == 0)")
    write_loop = kernel.index("long long write_col", zero_width)
    zero_width_branch = kernel[zero_width:write_loop]
    assert "meta[kMetaPostCastZeroLast]" in zero_width_branch
    assert "return;" in zero_width_branch

    reduction_start = source.index("__global__ void block_residual_reduction_kernel")
    reduction_end = source.index("__global__ void finalise_block_residual_kernel", reduction_start)
    reduction = source[reduction_start:reduction_end]
    assert "const double* meta" in reduction
    assert "candidate_width" in reduction
    assert "if (candidate_width == 0 &&" in reduction

    metadata_start = source.index("__global__ void finalise_candidate_metadata_rows_kernel")
    metadata_end = source.index("__global__ void finalise_candidate_metadata_kernel", metadata_start)
    metadata = source[metadata_start:metadata_end]
    assert "const double* meta" in metadata
    assert "candidate_width" in metadata

    form_start = source.index("__global__ void form_projected_candidate_kernel")
    form_end = source.index("__global__ void compact_post_cast_candidate_kernel", form_start)
    form = source[form_start:form_end]
    assert "if (retained == 0)" in form
    zero_form = form.index("if (retained == 0)")
    factor_loop = form.index("double factor_mass_row", zero_form)
    zero_form_branch = form[zero_form:factor_loop]
    assert "candidate_D[row]" in zero_form_branch
    assert "candidate_U[row * r_max + col]" not in zero_form_branch

    commit_start = source.index("__global__ void commit_projected_candidate_kernel")
    commit_end = source.index("__global__ void validate_observation_history_commit_kernel", commit_start)
    commit = source[commit_start:commit_end]
    assert "const double* meta" in commit
    assert "effective_rank" in commit


def test_psd_monitoring_and_rescue_contract_covers_required_checks() -> None:
    """Device source contains the mandatory stored-state, solve and rescue checks."""

    estimation = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    observation = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    for term in (
        "!isfinite(D[index])",
        "width < 0 || width > r_max",
        "!isfinite(g_A[pos])",
        "const double clamped_d = clamp_double(raw_d, d_min, d_max)",
        "const double d_solve = clamped_d + projection_ridge",
        "kStatusSymmetryFailure",
        "cholesky_factor",
        "spectral_condition",
        "jitter_multiplier",
        "used_eigen_floor = fmax(jitter_initial",
        "query_i64[kQueryPsdRescueCount] += 1",
        "query_i64[kQueryEigenFloorRescueCount] += 1",
        "if (used_eigen_floor > 0.0)",
        "const double tau = cond_var_abs_tol + cond_var_rel_tol * unconditional",
        "conditional < -tau",
    ):
        assert term in estimation
    for term in (
        "!finite_float(current_D)",
        "current_D < 0.0f",
        "static_cast<double>(current_D) > d_max",
        "!finite_float(stored)",
        "stored != 0.0f",
        "static_cast<double>(diag) > d_max",
    ):
        assert term in observation
    for term in (
        "candidate_mu",
        "candidate_D",
        "candidate_U",
        "fatal_estimator_status",
        "*observation_count",
        "set_first_error(fatal_estimator_status",
    ):
        assert term in observation


def test_conditional_trace_floor_is_qualified_only_for_unregularised_solves() -> None:
    """Conditional trace starts as a literal floor and becomes a surrogate after rescue or clamp."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    assert "kSemanticsUnregularised = 1" in source
    assert "kSemanticsRegularisedSurrogate = 2" in source
    assert "query_i64[kQueryConditionalTraceSemanticsCodeLast] = kSemanticsUnregularised" in source
    assert "const double tau = cond_var_abs_tol + cond_var_rel_tol * unconditional" in source
    assert "if (conditional < -tau || !isfinite(conditional))" in source
    assert "mark_regularised_surrogate(query_i64)" in source
    assert "conditional_trace_values[dormant_pos] = conditional" in source
    assert "conditional_trace += conditional_trace_values[pos]" in source


def test_psd_rescue_path_distinguishes_spd_success_jitter_rescue_and_failure() -> None:
    """The conditional solve accepts SPD M, rescues with jitter, or latches failure."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    solve = source[source.index("__global__ void solve_small_system_kernel") :]
    assert "cholesky_factor" in solve
    assert "jitter_multiplier" in solve
    assert "used_eigen_floor = fmax(jitter_initial" in solve
    assert "*fatal_estimator_status" in solve
    assert "query_i64[kQueryPsdRescueCount] += 1" in solve
    assert "query_i64[kQueryEigenFloorRescueCount] += 1" in solve


def test_conditional_rescue_uses_transient_solve_state() -> None:
    """Conditional-system clamping and ridge are local solve inputs, not estimator writes."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    solve_build = source[
        source.index("__global__ void build_small_system_kernel") :
        source.index("__global__ void solve_small_system_kernel")
    ]
    assert "const double raw_d = static_cast<double>(D[active_index])" in solve_build
    assert "const double clamped_d = clamp_double(raw_d, d_min, d_max)" in solve_build
    assert "const double d_solve = clamped_d + projection_ridge" in solve_build
    assert "D[active_index] =" not in solve_build
    assert "projection_ridge" in solve_build


def test_observation_health_slots_are_appended_without_renumbering() -> None:
    """The committed trace keeps slot 14 and health facts occupy 15 through 18."""
    assert LOWRANK_OBSERVE_F64_FIELDS[14:] == (
        "committed_trace_last", "diagonal_mass_final", "factor_mass_final",
        "diagonal_min", "diagonal_max",
    )


def test_projection_report_exposes_every_reducer_fact() -> None:
    """The report exposes the complete reducer telemetry contract by its factual names."""

    owner = object.__new__(LowRankDiagonalEstimator)
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), warmup_steps_configured=0)
    owner.observe_i64 = torch.zeros(len(LOWRANK_OBSERVE_I64_FIELDS), dtype=torch.int64)
    owner.observe_f64 = torch.zeros(len(LOWRANK_OBSERVE_F64_FIELDS), dtype=torch.float64)
    owner.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64)
    owner.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.observation_count_device = torch.tensor(0)
    owner.factor_width = torch.tensor(0)
    owner.rank_projection_block_fidelity = torch.tensor(True)
    owner.fatal_estimator_status = torch.tensor(0)

    report = owner.report()
    required = {
        "signed_core_input_width_last", "positive_core_rank_last",
        "negative_signed_core_eigenvalue_count_last", "negative_roundoff_zero_count_last",
        "discarded_positive_eigenvalue_count_last", "threshold_discarded_positive_eigenvalue_count_last",
        "rank_discarded_positive_eigenvalue_count_last", "post_cast_zero_direction_count_last",
        "tie_boundary_drop_direction_count_last", "effective_rank_final", "raw_target_trace_last",
        "committed_trace_last", "diagonal_projection_coordinate_count_last",
        "diagonal_projection_mass_last", "projection_AA_residual_fro_last",
        "projection_AS_residual_fro_last", "projection_SS_residual_fro_last",
        "projection_marginal_residual_last", "rank_projection_block_fidelity",
    }
    assert required <= report.keys()


def test_projection_report_decodes_candidate_diagonal_failure_receipt() -> None:
    """The report decodes the first candidate-diagonal failure without tensor work."""

    owner = object.__new__(LowRankDiagonalEstimator)
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), warmup_steps_configured=0)
    owner.observe_i64 = torch.zeros(22, dtype=torch.int64)
    owner.observe_f64 = torch.zeros(19, dtype=torch.float64)
    owner.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64)
    owner.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.observe_operation_facts[7] = 714
    owner.observe_operation_facts[8] = int.from_bytes(
        struct.pack("=d", 10815887.0), "little", signed=False
    )
    owner.observe_operation_facts[30] = int.from_bytes(
        struct.pack("=d", 10815903.0), "little", signed=False
    )
    owner.observe_operation_facts[31] = int.from_bytes(
        struct.pack("=d", 16.0), "little", signed=False
    )
    owner.observation_count_device = torch.tensor(808)
    owner.factor_width = torch.tensor(7)
    owner.rank_projection_block_fidelity = torch.tensor(False)
    owner.fatal_estimator_status = torch.tensor(11)

    report = owner.report()

    assert report["observe_failure_row"] == 714
    assert report["observe_failure_candidate_diagonal"] == 10815887.0
    assert report["observe_failure_raw_marginal"] == 10815903.0
    assert report["observe_failure_factor_mass"] == 16.0


def test_zero_observation_report_decodes_owned_facts_without_fit_reductions() -> None:
    """Boundary decoding needs telemetry only and owns every returned scalar."""
    owner = object.__new__(LowRankDiagonalEstimator)
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), warmup_steps_configured=0)
    owner.observe_i64 = torch.zeros(22, dtype=torch.int64)
    owner.observe_f64 = torch.zeros(19, dtype=torch.float64)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.query_i64 = torch.zeros(20, dtype=torch.int64)
    owner.query_i64[13] = 1
    owner.query_f64 = torch.zeros(13, dtype=torch.float64)
    owner.observation_count_device = torch.tensor(0)
    owner.factor_width = torch.tensor(0)
    owner.rank_projection_block_fidelity = torch.tensor(True)
    owner.fatal_estimator_status = torch.tensor(0)
    report = owner.report()
    query_i64_before = owner.query_i64.clone()
    query_f64_before = owner.query_f64.clone()
    second_report = owner.report()
    assert second_report == report
    assert torch.equal(owner.query_i64, query_i64_before)
    assert torch.equal(owner.query_f64, query_f64_before)
    assert report["diagonal_mass_final"] == report["factor_mass_final"] == 0.0
    assert report["diagonal_min"] == report["diagonal_max"] == 0.0
    assert report["warmup_steps_configured"] == 0
    assert report["psd_condition_M_last"] is None
    assert report["psd_min_cond_var_last"] is None
    assert report["conditional_variance_trace_last"] is None
    assert report["rb_gain_fraction_last"] is None
    assert report["solve_clamp_fraction_fidelity"] is True
    assert all(not isinstance(value, torch.Tensor) for value in report.values())
    owner.observe_f64[15] = 99.0
    assert report["diagonal_mass_final"] == 0.0


def test_zero_solve_report_does_not_borrow_condition_number() -> None:
    """A report with no conditional solve leaves condition number inapplicable."""

    owner = object.__new__(LowRankDiagonalEstimator)
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), warmup_steps_configured=0)
    owner.observe_i64 = torch.zeros(22, dtype=torch.int64)
    owner.observe_f64 = torch.zeros(19, dtype=torch.float64)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64)
    owner.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64)
    owner.query_f64[LOWRANK_QUERY_F64_FIELDS.index("psd_condition_M_last")] = 9.0
    owner.observation_count_device = torch.tensor(0)
    owner.factor_width = torch.tensor(0)
    owner.rank_projection_block_fidelity = torch.tensor(True)
    owner.fatal_estimator_status = torch.tensor(0)

    report = owner.report()

    assert report["solve_metrics_applicable"] is False
    assert report["psd_condition_M_last"] is None


def test_report_fidelity_and_maxima_use_committed_telemetry_only() -> None:
    """Final fidelity and maxima remain unchanged without private accumulator state."""

    owner = object.__new__(LowRankDiagonalEstimator)
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), warmup_steps_configured=0)
    owner.observe_i64 = torch.zeros(len(LOWRANK_OBSERVE_I64_FIELDS), dtype=torch.int64)
    owner.observe_f64 = torch.zeros(len(LOWRANK_OBSERVE_F64_FIELDS), dtype=torch.float64)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.query_i64 = torch.zeros(len(LOWRANK_QUERY_I64_FIELDS), dtype=torch.int64)
    owner.query_f64 = torch.zeros(len(LOWRANK_QUERY_F64_FIELDS), dtype=torch.float64)
    owner.observation_count_device = torch.tensor(3)
    owner.factor_width = torch.tensor(1)
    owner.rank_projection_block_fidelity = torch.tensor(False)
    owner.fatal_estimator_status = torch.tensor(0)
    owner.observe_i64[LOWRANK_OBSERVE_I64_FIELDS.index("projection_count")] = 7
    owner.observe_f64[LOWRANK_OBSERVE_F64_FIELDS.index("diagonal_projection_mass_max")] = 4.5
    owner.observe_f64[LOWRANK_OBSERVE_F64_FIELDS.index("projection_marginal_residual_max")] = 0.25

    report = owner.report()

    assert report["rank_projection_block_fidelity"] is False
    assert report["projection_count"] == 7
    assert report["diagonal_projection_mass_max"] == 4.5
    assert report["projection_marginal_residual_max"] == 0.25
    assert not hasattr(owner, "fidelity_accumulator")
    assert not hasattr(owner, "maxima_accumulator")


def test_fresh_query_last_slots_start_zero() -> None:
    """A fresh estimator exposes zero-valued last telemetry before any query."""

    owner = object.__new__(LowRankDiagonalEstimator)
    owner.runtime = SimpleNamespace(device=torch.device("cpu"), warmup_steps_configured=0)
    owner.observe_i64 = torch.zeros(len(LOWRANK_OBSERVE_I64_FIELDS), dtype=torch.int64)
    owner.observe_f64 = torch.zeros(len(LOWRANK_OBSERVE_F64_FIELDS), dtype=torch.float64)
    owner.observe_operation_facts = torch.zeros(32, dtype=torch.int64)
    owner.query_i64 = torch.zeros(20, dtype=torch.int64)
    owner.query_f64 = torch.zeros(13, dtype=torch.float64)
    owner.observation_count_device = torch.zeros((), dtype=torch.int64)
    owner.factor_width = torch.zeros((), dtype=torch.int32)
    owner.rank_projection_block_fidelity = torch.ones((), dtype=torch.uint8)
    owner.fatal_estimator_status = torch.zeros((), dtype=torch.int32)
    owner.query_i64[13] = 1
    report = LowRankDiagonalEstimator.report(owner)
    for name, value in report.items():
        if name.endswith("_last"):
            assert value in (None, 0, 0.0)
    assert torch.count_nonzero(owner.query_f64).item() == 0
    assert torch.count_nonzero(owner.query_i64).item() == 1


def _state_record() -> dict[str, object]:
    """Return one complete valid LowRank state record."""

    return {
        "format_version": "cat_lowrank_diagonal_state_v1",
        "dimension": 4,
        "r_max": 1,
        "settings": {
            **{"lowrank_" + name: value for name, value in asdict(LowRankOptions(r_max=1)).items()},
            **{"psd_" + name: value for name, value in asdict(PSDOptions()).items()},
            "write_conditional_variance": True,
            "write_unconditional_variance": False,
            "write_conditional_trace": False,
            "write_unconditional_trace": False,
            "write_rb_gain": False,
            "active_set_regime": "may_be_partial",
            "expected_warmup_observations": 0,
            "warmup_steps_configured": None,
        },
        "fatal_estimator_status": 0,
        "initial_state": "zero_no_prior",
        "lre_state_dtype": "float32",
        "lre_core_dtype": "float64",
        "lre_output_dtype": "float32",
        "covariance_normalization": "population",
        "covariance_update_policy": "cumulative_normalized_active_block",
        "covariance_projection_policy": "signed_core_qr_eigh_psd",
        "observation_count": 3,
        "history_capacity": 2,
        "factor_width": 1,
        "mu": torch.arange(4, dtype=torch.float32),
        "D": torch.full((4,), 0.5, dtype=torch.float32),
        "U_storage": torch.tensor([[0.25]] * 4, dtype=torch.float32),
        **{name: 0 for name in (*LOWRANK_OBSERVE_I64_FIELDS, *LOWRANK_QUERY_I64_FIELDS)},
        **{name: False for name in LOWRANK_QUERY_BOOLEAN_FIELDS},
        **{name: 0.0 for name in (*LOWRANK_OBSERVE_F64_FIELDS, *LOWRANK_QUERY_F64_FIELDS)},
        "observe_failure_stage_code": 0,
        "observe_failure_stage": "none",
        "observe_failure_row": None,
        "observe_failure_candidate_diagonal": None,
        "observe_failure_raw_marginal": None,
        "observe_failure_factor_mass": None,
        "history_count": torch.zeros((), dtype=torch.int64),
        "history_pending_index": torch.full((), -1, dtype=torch.int64),
        "history_epoch": torch.zeros((), dtype=torch.int64),
        "history_sequence_base": torch.zeros((), dtype=torch.int64),
        "history_sequence": torch.zeros(2, dtype=torch.int64),
        "history_negative_rows": torch.zeros(2, dtype=torch.int64),
        "rank_projection_block_fidelity": True,
    }


def test_lowrank_state_record_schema_and_digest_are_cpu_only() -> None:
    """LowRank state records validate and digest without CUDA state."""
    from experiments.outputs import _state_digest

    record = _state_record()
    validated = validate_lowrank_state_record(record)
    first_digest = _state_digest(validated)
    second_digest = _state_digest(validated)

    assert validated["format_version"] == "cat_lowrank_diagonal_state_v1"
    assert validated["mu"].shape == (4,)
    assert validated["D"].shape == (4,)
    assert validated["U_storage"].shape == (4, 1)
    assert all(type(validated[name]) is (bool if name in LOWRANK_QUERY_BOOLEAN_FIELDS else int)
               for name in (*LOWRANK_OBSERVE_I64_FIELDS, *LOWRANK_QUERY_I64_FIELDS))
    assert all(type(validated[name]) is float for name in (*LOWRANK_OBSERVE_F64_FIELDS, *LOWRANK_QUERY_F64_FIELDS))
    assert len(first_digest) == 64
    assert first_digest == second_digest


@pytest.mark.cuda
def test_live_state_transfer_refreshes_device_identity() -> None:
    """Live CPU and CUDA transfers reproduce the source estimator identity."""

    options = EstimatorOptions(
        name="lowrank_diagonal",
        lowrank=LowRankOptions(r_max=1, projection_ridge=0.002, eig_abs_tol=2e-8),
        psd=PSDOptions(jitter_initial=2e-6, condition_warn=1e7),
    )

    def make_estimator() -> LowRankDiagonalEstimator:
        return LowRankDiagonalEstimator(
            8,
            options=options,
            runtime=EstimatorRuntime(
                device=torch.device("cuda"),
                source_root=".",
                extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
                observation_history_capacity=4,
                active_set_regime="may_be_partial",
                warmup_steps_configured=0,
                expected_warmup_observations=0,
                    conditional_variance=True,
                    unconditional_variance=True,
                    conditional_trace=True,
                    unconditional_trace=True,
                    gain=True,
                write_conditional_variance=True,
                write_unconditional_variance=True,
                write_conditional_trace=True,
                write_unconditional_trace=True,
                write_rb_gain=True,
            ),
        )

    source = make_estimator()
    device_copy = make_estimator()
    cpu_copy = make_estimator()
    active = torch.arange(8, device="cuda", dtype=torch.int64)
    count = torch.tensor(8, device="cuda", dtype=torch.int64)
    source.observe(active, count, torch.linspace(-1, 1, 8, device="cuda"), step=0)
    torch.cuda.synchronize()

    _copy_estimator_state_device(device_copy, source)
    torch.cuda.synchronize()
    torch.testing.assert_close(device_copy.state_digest_device, source.state_digest_device)
    assert device_copy.observation_count is device_copy.observation_count_device

    copy_estimator_state(cpu_copy, export_estimator_state(source))
    torch.cuda.synchronize()
    torch.testing.assert_close(cpu_copy.state_digest_device, source.state_digest_device)
    assert cpu_copy.observation_count is cpu_copy.observation_count_device


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("factor_width", 3, "factor_width"),
        ("query_i64", torch.zeros(30, dtype=torch.int64), "positional"),
        ("query_f64", torch.zeros(16, dtype=torch.float64), "positional"),
        ("mu", torch.tensor([0.0, 1.0, float("nan"), 3.0]), "finite"),
    ),
)
def test_lowrank_state_record_rejects_invalid_state(
    field: str,
    value: object,
    message: str,
) -> None:
    """State validation rejects malformed committed data and old telemetry sizes."""

    record = _state_record()
    record[field] = value

    with pytest.raises(Exception, match=message):
        validate_lowrank_state_record(record)


def test_lowrank_state_rejects_nonzero_inactive_factor_suffix() -> None:
    record = _state_record()
    record["factor_width"] = 0
    record["U_storage"] = torch.ones((4, 1), dtype=torch.float32)

    with pytest.raises(Exception, match="inactive factor suffix"):
        validate_lowrank_state_record(record)


def test_snapshot_rejects_missing_numerical_configuration() -> None:
    """A scientific snapshot cannot silently recover missing numerical settings."""
    record = _state_record()
    del record["settings"]["psd_jitter_max"]
    with pytest.raises(Exception, match="complete scientific configuration"):
        validate_lowrank_state_record(record)


@pytest.mark.cuda
@pytest.mark.parametrize("regime", ["always_all_active", "may_be_partial"])
@pytest.mark.parametrize("warmup", [None, 0, 2])
def test_scientific_snapshot_named_state_is_owned(regime: str, warmup: int | None) -> None:
    """Named snapshots own the real fitted state from both training regimes."""
    options = EstimatorOptions(
        name="lowrank_diagonal", lowrank=LowRankOptions(r_max=1, projection_ridge=0.002, eig_abs_tol=2e-8),
        psd=PSDOptions(jitter_initial=2e-6, condition_warn=1e7),
    )
    owner = LowRankDiagonalEstimator(8, options=options,
            runtime=EstimatorRuntime(device=torch.device("cuda"), source_root=".", extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
                                 observation_history_capacity=4, active_set_regime=regime, warmup_steps_configured=warmup,
                                 expected_warmup_observations=2 if warmup == 2 else 0,
                                 conditional_variance=True, unconditional_variance=True,
                                 conditional_trace=True, unconditional_trace=True, gain=True,
                                 write_conditional_variance=True, write_unconditional_variance=True,
                                 write_conditional_trace=True, write_unconditional_trace=True, write_rb_gain=True))
    A = torch.arange(8, device="cuda", dtype=torch.int64)
    count = torch.tensor(8, device="cuda", dtype=torch.int64)
    for step in range(2):
        owner.observe(A, count, torch.linspace(-1, 1, 8, device="cuda") * (step + 1), step=step)
    torch.cuda.synchronize()
    assert owner.fatal_estimator_status.item() == 0
    record = owner.snapshot_state()
    copied_mu = record["mu"].clone()
    assert record["observation_count"] == 2
    assert record["settings"]["active_set_regime"] == regime
    assert record["settings"]["warmup_steps_configured"] == warmup
    for name in ("mu", "D", "U_storage"):
        torch.testing.assert_close(record[name], getattr(owner, name).cpu())
    for fields, values in ((LOWRANK_OBSERVE_I64_FIELDS, owner.observe_i64),
                           (LOWRANK_OBSERVE_F64_FIELDS, owner.observe_f64),
                           (LOWRANK_QUERY_I64_FIELDS, owner.query_i64),
                           (LOWRANK_QUERY_F64_FIELDS, owner.query_f64)):
        for name, value in zip(fields, values.cpu().tolist(), strict=True):
            assert record[name] == value
            assert type(record[name]) is (bool if name in LOWRANK_QUERY_BOOLEAN_FIELDS else type(value))
    diagonal_mass = record["diagonal_mass_final"]
    owner.mu.fill_(99.0)
    owner.observe_f64.fill_(99.0)
    assert torch.equal(record["mu"], copied_mu)
    assert record["diagonal_mass_final"] == diagonal_mass
