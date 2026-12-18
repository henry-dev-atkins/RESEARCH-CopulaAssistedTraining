"""Native low-rank workspace ABI checks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from cat.estimators.base import _EstimatorRuntime as EstimatorRuntime
from cat.estimators.lowrank_diagonal import LowRankDiagonalEstimator
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions


pytestmark = pytest.mark.cuda


def test_observation_setup_queries_native_solver_sizes() -> None:
    """Setup must size the actual fixed-shape library work buffers."""
    source = Path("src/cat/kernels/cpp/observation.cpp").read_text(encoding="utf-8")
    for name in ("lowrank_observe_workspace_sizes", "cusolverDnSgeqrf_bufferSize",
                 "cusolverDnDsyevd_bufferSize"):
        assert name in source


def test_query_workspace_contract() -> None:
    options = EstimatorOptions(
        name="lowrank_diagonal",
        lowrank=LowRankOptions(r_max=2),
        psd=PSDOptions(),
    )
    runtime = EstimatorRuntime(
        device=torch.device("cuda"),
        source_root=".",
        extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        observation_history_capacity=4,
        active_set_regime="may_be_partial",
    )
    estimator = LowRankDiagonalEstimator(8, options=options, runtime=runtime)
    assert estimator.query_workspace.numel() >= estimator.workspace_queries["posterior"]["algorithm_workspace_bytes"]
    assert estimator.query_solver_workspace.numel() >= estimator.workspace_queries["posterior"]["solver_workspace_bytes"]
    assert estimator.query_workspace.data_ptr() % 256 == 0
    assert estimator.query_solver_workspace.data_ptr() % 256 == 0


@pytest.mark.parametrize("dimension,rank", [(2, 0), (8, 3)])
def test_native_sizing_accepts_even_dimension_boundary(dimension: int, rank: int) -> None:
    """Legal fixed QR dimensions include the even-dimension rank boundary."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded(
        ".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions")
    )
    sizes = torch.ops.CAT.lowrank_observe_workspace_sizes(dimension, rank, torch.cuda.current_device())
    assert all(size > 0 and size % 256 == 0 for size in sizes)


@pytest.mark.parametrize("conditional", [False, True])
def test_trace_only_workspace_matches_native_offsets(conditional: bool) -> None:
    """Trace-only queries allocate exactly the buffers addressed by native code."""
    dimension, rank = 32, 3
    runtime = EstimatorRuntime(
        device=torch.device("cuda"), source_root=".",
        extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        observation_history_capacity=4, active_set_regime="may_be_partial",
        conditional_trace=conditional, unconditional_trace=not conditional,
        write_conditional_trace=conditional, write_unconditional_trace=not conditional,
    )
    estimator = LowRankDiagonalEstimator(dimension, options=EstimatorOptions(
        name="lowrank_diagonal", lowrank=LowRankOptions(r_max=rank), psd=PSDOptions()), runtime=runtime)
    assert estimator.query_workspace.numel() == (1280 if conditional else 512)
    assert estimator.conditional_out.numel() == 0
    assert estimator.unconditional_out.numel() == 0
    estimator.D.fill_(2.0)
    indices = torch.arange(dimension, device="cuda")
    dormant = indices.roll(-16)
    active_count = torch.tensor(16, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(16, dtype=torch.int64, device="cuda")
    estimator.estimate(
        indices,
        active_count,
        dormant,
        dormant_count,
        torch.zeros(dimension, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 0
    from cat.estimators.lowrank_diagonal import LOWRANK_QUERY_F64_SLOTS

    key = "conditional_variance_trace_last" if conditional else "unconditional_variance_trace_last"
    assert estimator.query_f64[LOWRANK_QUERY_F64_SLOTS[key]].item() == pytest.approx(32.0)


def test_conditional_variance_uses_setup_owned_fp64_workspace() -> None:
    """Conditional variance uses one persistent FP64 workspace sized during setup."""

    dimension, rank = 32, 3
    runtime = EstimatorRuntime(
        device=torch.device("cuda"), source_root=".",
        extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        observation_history_capacity=4, active_set_regime="may_be_partial",
        conditional_variance=True,
        write_conditional_variance=True,
    )
    estimator = LowRankDiagonalEstimator(
        dimension,
        options=EstimatorOptions(
            name="lowrank_diagonal", lowrank=LowRankOptions(r_max=rank), psd=PSDOptions()
        ),
        runtime=runtime,
    )
    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    assert "double* conditional_workspace" in source
    assert "d * r_max" in source
    assert "write_conditional_variance || write_conditional_trace || write_rb_gain" in source
    query_pointer = int(estimator.query_workspace.data_ptr())
    solver_pointer = int(estimator.query_solver_workspace.data_ptr())
    conditional_pointer = int(estimator.conditional_out.data_ptr())
    indices = torch.arange(dimension, device="cuda")
    active_count = torch.tensor(16, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(16, dtype=torch.int64, device="cuda")
    for step in (0, 1):
        estimator.estimate(
            indices,
            active_count,
            indices.roll(-16),
            dormant_count,
            torch.zeros(dimension, device="cuda"),
            step=step,
        )
    torch.cuda.synchronize()
    assert int(estimator.query_workspace.data_ptr()) == query_pointer
    assert int(estimator.query_solver_workspace.data_ptr()) == solver_pointer
    assert int(estimator.conditional_out.data_ptr()) == conditional_pointer
    assert estimator.fatal_estimator_status.item() == 0


def test_rb_gain_kernel_preserves_fatal_and_nonnegative_gain_contract() -> None:
    """The native Rao--Blackwell reduction rejects large negative raw gains and clamps roundoff."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    kernel = source[source.index("__global__ void finalise_rb_gain_kernel") :]
    assert "const double raw_gain = unconditional_trace - conditional_trace;" in kernel
    assert "const double tau = cond_var_abs_tol + cond_var_rel_tol * fmax(unconditional_trace, 1.0);" in kernel
    assert "if (raw_gain < -tau || !isfinite(raw_gain))" in kernel
    assert "*fatal_estimator_status = 39;" in kernel
    assert "const double gain = raw_gain < 0.0 ? 0.0 : raw_gain;" in kernel


def test_mean_only_query_omits_conditional_workspace_region() -> None:
    """Mean-only queries keep conditional variance outputs and workspace optional."""

    common = {
        "device": torch.device("cuda"),
        "source_root": ".",
        "extension_build_dir": os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        "observation_history_capacity": 4,
        "active_set_regime": "may_be_partial",
    }
    options = EstimatorOptions(
        name="lowrank_diagonal", lowrank=LowRankOptions(r_max=3), psd=PSDOptions()
    )
    mean_only = LowRankDiagonalEstimator(dimension=32, options=options, runtime=EstimatorRuntime(**common))
    conditional = LowRankDiagonalEstimator(
        dimension=32,
        options=options,
        runtime=EstimatorRuntime(**common, conditional_variance=True, write_conditional_variance=True),
    )
    assert mean_only.conditional_out.numel() == 0
    assert conditional.conditional_out.numel() == 32
    assert mean_only.workspace_queries["posterior"]["algorithm_workspace_bytes"] < conditional.workspace_queries["posterior"]["algorithm_workspace_bytes"]


def test_fresh_lowrank_estimator_owns_zero_state_and_clean_telemetry() -> None:
    """A fresh CUDA estimator owns the committed zero state and initial counters."""

    runtime = EstimatorRuntime(
        device=torch.device("cuda"), source_root=".",
        extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        observation_history_capacity=4, active_set_regime="may_be_partial",
    )
    estimator = LowRankDiagonalEstimator(
        8,
        options=EstimatorOptions(
            name="lowrank_diagonal", lowrank=LowRankOptions(r_max=2), psd=PSDOptions()
        ),
        runtime=runtime,
    )
    assert estimator.observation_count_device.item() == 0
    assert estimator.factor_width.item() == 0
    assert torch.count_nonzero(estimator.mu).item() == 0
    assert torch.count_nonzero(estimator.D).item() == 0
    assert torch.count_nonzero(estimator.U_storage).item() == 0
    assert bool(estimator.rank_projection_block_fidelity.item()) is True
    assert torch.count_nonzero(estimator.observe_i64).item() == 0
    assert torch.count_nonzero(estimator.observe_f64).item() == 0
    assert torch.count_nonzero(estimator.query_i64).item() == 1
    assert torch.count_nonzero(estimator.query_f64).item() == 0


def test_lowrank_estimator_has_no_dense_covariance_state_buffer() -> None:
    """LowRankDiagonal stores diagonal and factor state without a d-by-d covariance tensor."""

    dimension = 32
    estimator = LowRankDiagonalEstimator(
        dimension,
        options=EstimatorOptions(
            name="lowrank_diagonal", lowrank=LowRankOptions(r_max=3), psd=PSDOptions()
        ),
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
            source_root=".",
            extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
            observation_history_capacity=4,
            active_set_regime="may_be_partial",
        ),
    )

    direct_tensors = [value for value in vars(estimator).values() if isinstance(value, torch.Tensor)]
    assert all(tuple(value.shape) != (dimension, dimension) for value in direct_tensors)
    assert tuple(estimator.D.shape) == (dimension,)
    assert tuple(estimator.U_storage.shape) == (dimension, 3)


def test_observation_candidate_reuses_one_innovation_for_mean_and_covariance() -> None:
    """The observation candidate forms one FP32 innovation and reuses it everywhere."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void build_observation_candidate_kernel")
    kernel = source[start : source.index("__global__ void form_signed_core_kernel", start)]
    assert kernel.count("const float innovation =") == 1
    assert "candidate_mu[row]" in kernel
    assert "W[2 * r_max * d + row] = innovation" in kernel
    assert "raw_W[row * k + 2 * r_max] = innovation" in kernel
    assert "raw_marginal += kappa * static_cast<double>(innovation)" in kernel
    assert "g_A[active_pos]" in kernel
    assert "g_A[active_pos] - candidate_mu" not in kernel


def test_observation_candidate_updates_mean_only_on_active_coordinates() -> None:
    """The stored mean recurrence rounds active updates once and preserves dormant means."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void build_observation_candidate_kernel")
    kernel = source[start : source.index("__global__ void form_signed_core_kernel", start)]
    assert "candidate_mu[row] =" in kernel
    assert "active ? static_cast<float>" in kernel
    assert "static_cast<double>(current_mu) +" in kernel
    assert ": current_mu;" in kernel


def test_observation_candidate_uses_fixed_mixed_precision_contract() -> None:
    """The native candidate kernel keeps state and innovation FP32 with FP64 coefficients."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void build_observation_candidate_kernel")
    kernel = source[start : source.index("__global__ void form_signed_core_kernel", start)]
    assert "const double alpha" in kernel
    assert "const double kappa" in kernel
    assert "const float innovation" in kernel
    assert "const double raw_D" in kernel
    assert "double raw_marginal" in kernel
    assert "candidate_D[row] = static_cast<float>(raw_D)" in kernel
    assert "float* candidate_mu" in kernel
    assert "float* candidate_U" in kernel


def test_conditional_query_forms_innovation_in_fp64_before_rounding() -> None:
    """The active query difference follows the declared FP64-then-FP32 path."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void build_small_system_kernel")
    kernel = source[start : source.index("__global__ void validate_and_symmetrise_query_matrix_kernel", start)]
    assert "static_cast<float>(" in kernel
    assert "static_cast<double>(g_A[active_pos]) - static_cast<double>(mu[active_index])" in kernel
    assert "static_cast<double>(mu[active_index]))" in kernel


def test_query_build_facts_are_recorded_once_by_the_block_leader() -> None:
    """Per-query work facts must not be added once by every reduction thread."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void build_small_system_kernel")
    end = source.index("__global__ void validate_and_symmetrise_query_matrix_kernel", start)
    kernel = source[start:end]
    marker = "if (row == 0 && col == 0) {\n      add_query_fact(operation_facts, kFactActiveInnovationTerms"
    assert marker not in kernel
    assert "if (threadIdx.x == 0 && row == 0 && col == 0)" in kernel


def test_lowrank_conditioning_receives_only_committed_estimator_state() -> None:
    """The solve boundary must receive committed fit tensors, never observation workspace state."""

    source = Path("src/cat/estimators/lowrank_diagonal.py").read_text(encoding="utf-8")
    start = source.index("    def estimate(")
    end = source.index("    def observe(", start)
    estimate = source[start:end]
    call = estimate[estimate.index("self.distribution.conditional(") :]
    assert "mu=self.mu" in call
    assert "D=self.D" in call
    assert "U_storage=self.U_storage" in call
    assert "observation_workspace" not in call
    assert "signed_core_workspace" not in call


def test_regularised_queries_label_all_uncertainty_semantics() -> None:
    """Every accepted numerical rescue labels conditional trace and gain as surrogate semantics."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    marker = source[source.index("__device__ void mark_regularised_surrogate") :]
    marker = marker[: marker.index("__device__ bool cholesky_factor")]
    assert "kQueryConditionalQuerySemanticsCodeLast" in marker
    assert "kQueryConditionalTraceSemanticsCodeLast" in marker
    assert "kQueryRbGainSemanticsCodeLast" in marker
    assert marker.count("kSemanticsRegularisedSurrogate") == 3
    assert source.count("mark_regularised_surrogate(query_i64)") >= 5


def test_observation_eigen_threshold_and_tie_rules_use_declared_tolerances() -> None:
    """The native reducer applies absolute and relative tolerances to qualification and ties."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    assert "value > eig_abs_tol && value > eig_tol * lambda_max" in source
    assert "fabs(boundary - next) <= eig_abs_tol + eig_tol * fmax(fabs(boundary), fabs(next))" in source
    assert "fabs(lhs - rhs) <= eig_abs_tol + eig_tol * fmax(fabs(lhs), fabs(rhs))" in source
    assert "kTieBoundaryDropDirectionCountLast" in source
    assert "meta[kMetaTieDropLast] = static_cast<double>(tie_drop)" in source


def test_observation_orthogonality_check_matches_fp32_qr_precision() -> None:
    """The FP32 QR basis is checked against FP32 roundoff, not FP64 epsilon."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    assert "constexpr double kFp32Eps = 1.1920928955078125e-7;" in source
    assert "const double orthogonality_tol = 256.0 * kFp32Eps" in source
    assert "CAT_DIAG_PROJECT" not in source


def test_projection_validation_uses_fixed_parallel_products_before_candidate() -> None:
    """Small QR/eigenpair checks remain fixed-order reductions outside the serial projector."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    project_start = source.index("__global__ void project_core_kernel")
    project_end = source.index("__global__ void validate_core_products_kernel", project_start)
    project = source[project_start:project_end]
    assert "double diagonalisation_error_sq" not in project
    assert "__global__ void validate_core_products_kernel" in source
    assert "__global__ void finalise_core_validation_kernel" in source
    assert "products[pair] = value" in source
    assert "diagonalisation_error_sq += value" in source
    validate = source.index("__global__ void validate_core_products_kernel")
    finalise = source.index("__global__ void finalise_core_validation_kernel")
    launch = source.index("validate_core_products_kernel<<<")
    assert validate < finalise < launch
    assert "ws.gram, ws.B, ws.R" in source


def test_signed_core_projection_handles_indefinite_sparse_targets_before_commit() -> None:
    """Sparse signed targets use signed eigenvalues and reject only invalid full updates."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void project_core_kernel")
    kernel = source[start : source.index("__global__ void form_projected_candidate_kernel", start)]
    assert "const bool full_update = *active_count == d" in kernel
    assert "return full_update ? alpha : 1.0" in source
    assert "return full_update ? 0.0 : -(1.0 - alpha)" in source
    assert "negative_signed += 1" in kernel
    assert "negative_roundoff += 1" in kernel
    assert "if (value < -full_negative_tol)" in kernel
    assert "*fatal_estimator_status = 8" in kernel
    assert "if (full_update)" in kernel
    assert "} else {\n        negative_signed += 1;" in kernel
    assert "const double scale = sqrt(value)" in kernel
    assert "coefficients[row * r_max + out_col]" in kernel
    assert "positive-only" not in kernel
    assert "full_update ? 0.0 : -(1.0 - alpha)" in source
    assert "negative_signed += 1" in kernel
    assert "svd" not in kernel.lower()


def test_signed_core_projection_omits_nonpositive_and_rank_excess_directions() -> None:
    """PSD projection drops non-positive directions and records positive rank excess."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void project_core_kernel")
    kernel = source[start : source.index("__global__ void form_projected_candidate_kernel", start)]

    assert "} else if (value < 0.0) {" in kernel
    assert "qualifying_positive += 1" in kernel
    assert "long long retained = qualifying_positive < r_max ? qualifying_positive : r_max;" in kernel
    assert "long long rank_discard = qualifying_positive - retained;" in kernel
    assert "if (qualifying_positive > r_max && r_max > 0)" in kernel


def test_projected_candidate_clamps_the_residual_diagonal_nonnegative() -> None:
    """Candidate diagonal projection uses the declared nonnegative remainder."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void form_projected_candidate_kernel")
    kernel = source[start : source.index("__global__ void compact_post_cast_candidate_kernel", start)]

    assert "const double raw_marginal_value = raw_marginal[row];" in kernel
    assert "const double remainder = raw_marginal_value - factor_mass_row;" in kernel
    assert "const double final_D = fmax(remainder, 0.0);" in kernel
    assert "candidate_D[row] = static_cast<float>(final_D);" in kernel


def test_projected_candidate_reconstructs_raw_marginal_from_diagonal_and_lowrank_mass() -> None:
    """The projected candidate records the diagonal plus low-rank marginal identity."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void form_projected_candidate_kernel")
    kernel = source[start : source.index("__global__ void compact_post_cast_candidate_kernel", start)]

    assert "factor_mass_row += static_cast<double>(candidate_U[row * r_max + col]) *" in kernel
    assert "const double committed = final_D + factor_mass_row;" in kernel


def test_negative_residual_diagonal_is_projection_telemetry_not_solve_rescue() -> None:
    """Negative diagonal remainders are projected and counted without invoking solve rescue."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    projection = source[
        source.index("__global__ void form_projected_candidate_kernel") : source.index(
            "__global__ void compact_post_cast_candidate_kernel"
        )
    ]
    metadata = source[source.index("__global__ void finalise_candidate_metadata_kernel") :]

    assert "const double final_D = fmax(remainder, 0.0);" in projection
    assert "jitter" not in projection.lower()
    assert "cholesky" not in projection.lower()
    assert "if (remainder < 0.0)" in metadata
    assert "long long diagonal_projection_count = 0;" in metadata
    assert "diagonal_projection_count += 1;" in metadata
    assert "meta[kMetaDiagonalProjectionCount] = static_cast<double>(diagonal_projection_count);" in metadata
    assert "diagonal_projection_mass += -remainder;" in metadata
    assert "meta[kMetaDiagonalProjectionMass] = diagonal_projection_mass;" in metadata
    assert "if (!isfinite(meta[index]) || meta[index] < 0.0)" in metadata


def test_observation_residuals_and_fidelity_use_fp64_raw_and_candidate_facts() -> None:
    """Residual, allowance and fidelity decisions must remain in the FP64 native ledger."""

    source = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    residual = source[source.index("__global__ void finalise_block_residual_kernel") :]
    metadata = source[source.index("__global__ void finalise_candidate_metadata_kernel") :]
    assert "const double raw_aa_sq" in residual
    assert "const double residual_aa_allowance" in residual
    assert "const double residual_as_allowance" in residual
    assert "const double residual_ss_allowance" in residual
    assert "residual_abs_tol * residual_abs_tol +" in residual
    assert "32.0 * kFp64Eps * (raw_aa_sq + candidate_aa_sq + 1.0)" in residual
    assert "32.0 * kFp64Eps * (raw_as_sq + candidate_as_sq + 1.0)" in residual
    assert "32.0 * kFp64Eps * (raw_ss_sq + candidate_ss_sq + 1.0)" in residual
    assert "const double raw_value = raw_marginal[row]" in metadata
    assert "meta[21] =" in metadata
    assert "const double raw_as_sq = cross_block_raw_fro_sq(" in residual
    assert "const double candidate_as_sq_unclamped = raw_as_sq + as_residual_sq" in residual
    assert "cross_block_candidate_fro_sq(candidate_gram_active, candidate_gram_inactive, r_max)" in residual
    assert "raw_as_sq < -raw_as_allowance" in residual
    assert "candidate_aa_sq < -candidate_aa_allowance" in residual
    assert "candidate_as_sq < -candidate_as_allowance" in residual
    assert "candidate_ss_sq < -candidate_ss_allowance" in residual
    assert "set_first_error(fatal_estimator_status, 10)" in residual
    assert "meta[kMetaAAResidualFro] <= residual_abs_tol + residual_rel_tol * meta[kMetaRawAAFro]" in metadata
    assert "meta[kMetaASResidualFro] <= residual_abs_tol + residual_rel_tol * meta[kMetaRawASFro]" in metadata
    assert "meta[kMetaSSResidualFro] <= residual_abs_tol + residual_rel_tol * meta[kMetaRawSSFro]" in metadata
    assert "marginal_residual <= residual_abs_tol + residual_rel_tol * raw_marginal_max" in metadata
    assert "residual_rel_tol * fmax(meta[kMetaRaw" not in metadata
    assert "residual_rel_tol * fmax(raw_marginal_max" not in metadata
    finalise = source[source.index("__global__ void finalise_observation_kernel") :]
    assert "*fidelity = static_cast<unsigned char>((*fidelity != 0) && meta[21] != 0.0);" in finalise


def test_lowrank_observation_uses_setup_owned_work_without_host_rank_reads() -> None:
    """Observation submits fixed buffers and leaves factorisation and rank decisions on CUDA."""

    estimator_source = Path("src/cat/estimators/lowrank_diagonal.py").read_text(encoding="utf-8")
    observe = estimator_source[
        estimator_source.index("    def observe(") : estimator_source.index("    def report(")
    ]
    assert "torch.ops.CAT.lowrank_observe_active_compact_out" in observe
    assert "torch.empty" not in observe
    assert "torch.zeros" not in observe
    assert ".cpu()" not in observe
    assert ".item()" not in observe

    native = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    assert "cusolverDnSgeqrf(" in native
    assert "cusolverDnDsyevd(" in native


def test_lowrank_factor_width_does_not_resize_fixed_native_workspaces() -> None:
    """Runtime factor width remains device metadata and cannot alter setup dimensions or launches."""

    build_source = Path("src/cat/kernels/build.py").read_text(encoding="utf-8")
    query = build_source[build_source.index("def query_workspace_sizes") : build_source.index("def _validate_lowrank_dimensions")]
    assert "factor_width" not in query

    native = Path("src/cat/kernels/cuda/observation.cu").read_text(encoding="utf-8")
    assert "const long long k = 2 * r_max + 1;" in native
    assert "factor_width.item" not in native
    assert "factor_width.cpu" not in native


def test_lowrank_posterior_ledger_aggregates_fixed_row_counts_once() -> None:
    """Per-dormant output work is counted without one atomic update per model value."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void posterior_output_kernel")
    kernel = source[start : source.index("__global__ void finalise_rb_gain_kernel", start)]
    assert "*dormant_count" in kernel
    assert "kFactConditionalRows, *dormant_count" in kernel
    assert "kFactConditionalRows, 1" not in kernel
    assert "kFactUnconditionalRows, 1" not in kernel


def test_lowrank_posterior_fuses_conditional_workspace_readback() -> None:
    """The posterior query must avoid writing and rereading a full dormant workspace."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    start = source.index("__global__ void posterior_output_kernel")
    kernel = source[start : source.index("__global__ void finalise_rb_gain_kernel", start)]
    assert "const double* inverse" in kernel
    assert "double transformed = 0.0;" in kernel
    assert "transformed += inverse[col * r_max + inner]" in kernel
    assert "conditional += static_cast<double>(u) * transformed;" in kernel
    assert "if (fuse_conditional_workspace)" in kernel
    assert "conditional_workspace[dormant_pos * r_max + col]" in kernel

    launch_start = source.index("posterior_output_kernel<<<")
    launch = source[launch_start : source.index("finalise_rb_gain_kernel<<<", launch_start)]
    assert "solution,\n       matrix," in launch
    assert "conditional_workspace, fuse_conditional_workspace," in launch
