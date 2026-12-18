// Lowrank native dispatcher validation and CUDA launch glue.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <iterator>
#include <limits>
#include <vector>
#include "native_validation.h"

namespace cat::lowrank {

void launch_lowrank_observe_active_compact_out(
    at::Tensor mu, at::Tensor D, at::Tensor U_storage, at::Tensor factor_width,
    at::Tensor observation_count, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows,
    at::Tensor rank_projection_block_fidelity, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor A, at::Tensor active_count,
    at::Tensor g_A, at::Tensor expected_warmup_observations, int64_t r_max, double d_max,
    double eig_tol, double eig_abs_tol, double residual_abs_tol, double residual_rel_tol,
    at::Tensor operation_facts, at::Tensor flops_out, at::Tensor measurement_error,
    at::Tensor first_failed_step, int64_t global_step, at::Tensor algorithm_workspace,
    at::Tensor solver_workspace, cudaStream_t stream);

void launch_lowrank_observation_history_reset(
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, cudaStream_t stream);

void launch_lowrank_posterior_compact_values_out(
    at::Tensor D, at::Tensor U_storage, at::Tensor mu, at::Tensor factor_width,
    at::Tensor A, at::Tensor active_count, at::Tensor S, at::Tensor dormant_count,
    at::Tensor g_A, double projection_ridge, double d_min, double d_max,
    double symmetry_atol, double reference_rtol, int64_t solve_failure_policy,
    double jitter_initial, double jitter_multiplier, double jitter_max,
    double condition_warn, double condition_fail, double solve_clamp_fraction_warn,
    double solve_clamp_fraction_fail, double cond_var_abs_tol, double cond_var_rel_tol,
    bool project_small_matrices, bool write_mean, bool write_conditional_variance,
    bool write_unconditional_variance, bool write_conditional_trace,
    bool write_unconditional_trace, bool write_rb_gain, at::Tensor mean_out,
    at::Tensor conditional_out, at::Tensor unconditional_out, at::Tensor query_i64,
    at::Tensor query_f64, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor algorithm_workspace,
    at::Tensor solver_workspace, cudaStream_t stream);

namespace {

void require_exact_vector(const at::Tensor& tensor, int64_t size, const char* name) {
  TORCH_CHECK(tensor.dim() == 1 && tensor.numel() == size, name,
              " must have exact shape (", size, ")");
}

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

void require_finite(double value, const char* name) {
  TORCH_CHECK(std::isfinite(value), name, " must be finite");
}

void require_workspace_alignment(const at::Tensor& tensor, const char* name) {
  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  TORCH_CHECK(address % 256 == 0, name, " must be 256-byte aligned");
}

int64_t aligned_workspace_bytes(int64_t size) {
  constexpr int64_t kWorkspaceAlignment = 256;
  const int64_t positive_size = std::max<int64_t>(1, size);
  return ((positive_size + kWorkspaceAlignment - 1) / kWorkspaceAlignment) * kWorkspaceAlignment;
}

}  // namespace

std::vector<int64_t> lowrank_observe_workspace_sizes(int64_t d, int64_t r_max,
                                                    int64_t device_index) {
  TORCH_CHECK(r_max >= 0 && d > 1 && r_max <= (d - 2) / 2,
              "lowrank requires 2*r_max+1<d");
  TORCH_CHECK(d <= std::numeric_limits<int>::max(), "lowrank dimension exceeds cuSOLVER limits");
  const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device_index));
  const int k = static_cast<int>(2 * r_max + 1);
  const auto handle = at::cuda::getCurrentCUDASolverDnHandle();
  int qr = 0, q = 0, eig = 0;
  TORCH_CHECK(cusolverDnSgeqrf_bufferSize(handle, d, k, nullptr, d, &qr) == CUSOLVER_STATUS_SUCCESS,
              "cuSOLVER QR workspace query failed");
  TORCH_CHECK(cusolverDnSorgqr_bufferSize(handle, d, k, k, nullptr, d, nullptr, &q) ==
                  CUSOLVER_STATUS_SUCCESS, "cuSOLVER Q workspace query failed");
  TORCH_CHECK(cusolverDnDsyevd_bufferSize(handle, CUSOLVER_EIG_MODE_VECTOR,
                  CUBLAS_FILL_MODE_LOWER, k, nullptr, k, nullptr, &eig) == CUSOLVER_STATUS_SUCCESS,
              "cuSOLVER eigensolver workspace query failed");
  const int64_t algorithm = aligned_workspace_bytes(
      d * (8 * r_max + 6) * 4 + d + r_max + (r_max > 0 ? 256 : 0));
  const int64_t metadata_blocks = (d + 256 - 1) / 256;
  const int64_t solver = aligned_workspace_bytes(
      (6LL * k * k + 2 * r_max * r_max + 3 * k * r_max + k + 32 + 2 * d +
       14 * metadata_blocks + 8) * 8);
  const int64_t library_bytes = std::max<int64_t>(std::max(qr, q) * 4LL, eig * 8LL);
  return {algorithm + aligned_workspace_bytes(k * 4LL + 3 * sizeof(int)),
          solver + aligned_workspace_bytes(library_bytes)};
}

void lowrank_observe_active_compact_out(
    at::Tensor mu, at::Tensor D, at::Tensor U_storage, at::Tensor factor_width,
    at::Tensor observation_count, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows,
    at::Tensor rank_projection_block_fidelity, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor A, at::Tensor active_count,
    at::Tensor g_A, at::Tensor expected_warmup_observations, int64_t r_max, double d_max,
    double eig_tol, double eig_abs_tol, double residual_abs_tol, double residual_rel_tol,
    at::Tensor operation_facts, at::Tensor flops_out, at::Tensor measurement_error,
    at::Tensor first_failed_step, int64_t global_step, at::Tensor algorithm_workspace,
    at::Tensor solver_workspace) {
  require_cuda_contiguous(mu, at::kFloat, 1, "mu");
  require_cuda_contiguous(D, at::kFloat, 1, "D");
  require_cuda_contiguous(U_storage, at::kFloat, 2, "U_storage");
  const int64_t d = mu.numel();
  TORCH_CHECK(d > 1, "lowrank dimension must be greater than one");
  TORCH_CHECK(D.numel() == d && U_storage.size(0) == d, "lowrank state dimension mismatch");
  TORCH_CHECK(U_storage.size(1) == r_max, "r_max must match U_storage width");
  TORCH_CHECK(2 * r_max + 1 < d, "lowrank requires 2*r_max+1<d");
  require_cuda_contiguous(factor_width, at::kInt, -1, "factor_width");
  require_cuda_contiguous(observation_count, at::kLong, -1, "observation_count");
  require_cuda_contiguous(observe_i64, at::kLong, 1, "observe_i64");
  require_cuda_contiguous(observe_f64, at::kDouble, 1, "observe_f64");
  require_cuda_contiguous(history_count, at::kLong, -1, "history_count");
  require_cuda_contiguous(history_pending_index, at::kLong, -1, "history_pending_index");
  require_cuda_contiguous(history_epoch, at::kLong, -1, "history_epoch");
  require_cuda_contiguous(history_sequence_base, at::kLong, -1, "history_sequence_base");
  require_cuda_contiguous(history_sequence, at::kLong, 1, "history_sequence");
  require_cuda_contiguous(history_negative_rows, at::kLong, 1, "history_negative_rows");
  require_cuda_contiguous(rank_projection_block_fidelity, at::kByte, -1, "rank_projection_block_fidelity");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(expected_warmup_observations, at::kLong, -1, "expected_warmup_observations");
  require_cuda_contiguous(operation_facts, at::kLong, 1, "operation_facts");
  require_cuda_contiguous(flops_out, at::kLong, -1, "flops_out");
  require_cuda_contiguous(measurement_error, at::kLong, 1, "measurement_error");
  require_cuda_contiguous(first_failed_step, at::kLong, -1, "first_failed_step");
  require_cuda_contiguous(A, at::kLong, 1, "A");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(g_A, at::kFloat, 1, "g_A");
  require_cuda_contiguous(algorithm_workspace, at::kByte, 1, "algorithm_workspace");
  require_cuda_contiguous(solver_workspace, at::kByte, 1, "solver_workspace");
  TORCH_CHECK(r_max >= 0, "r_max must be nonnegative");
  require_scalar(factor_width, "factor_width");
  require_scalar(observation_count, "observation_count");
  require_exact_vector(observe_i64, 22, "observe_i64");
  require_exact_vector(observe_f64, 19, "observe_f64");
  require_scalar(history_count, "history_count");
  require_scalar(history_pending_index, "history_pending_index");
  require_scalar(history_epoch, "history_epoch");
  require_scalar(history_sequence_base, "history_sequence_base");
  TORCH_CHECK(history_sequence.numel() >= 1, "history_sequence must have capacity H >= 1");
  TORCH_CHECK(history_negative_rows.numel() == history_sequence.numel(),
              "history vectors must have equal capacity");
  require_scalar(rank_projection_block_fidelity, "rank_projection_block_fidelity");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_exact_vector(A, d, "A");
  require_scalar(active_count, "active_count");
  require_exact_vector(g_A, d, "g_A");
  TORCH_CHECK(algorithm_workspace.numel() > 0 && solver_workspace.numel() > 0);
  require_scalar(expected_warmup_observations, "expected_warmup_observations");
  require_scalar(flops_out, "flops_out");
  require_exact_vector(measurement_error, 4, "measurement_error");
  require_scalar(first_failed_step, "first_failed_step");
  TORCH_CHECK(operation_facts.numel() == 32, "operation_facts must have 32 entries");
  require_finite(d_max, "d_max");
  require_finite(eig_tol, "eig_tol");
  require_finite(eig_abs_tol, "eig_abs_tol");
  require_finite(residual_abs_tol, "residual_abs_tol");
  require_finite(residual_rel_tol, "residual_rel_tol");
  TORCH_CHECK(d_max > 0.0, "d_max must be positive");
  TORCH_CHECK(eig_tol >= 0.0 && eig_abs_tol >= 0.0, "eigenvalue tolerances must be nonnegative");
  TORCH_CHECK(residual_abs_tol >= 0.0 && residual_rel_tol >= 0.0,
              "residual tolerances must be nonnegative");
  const int64_t k = 2 * r_max + 1;
  const int64_t metadata_blocks = (d + 256 - 1) / 256;
  const int64_t algorithm_bytes = std::max<int64_t>(
      1, d * (8 * r_max + 6) * 4 + d + r_max + (r_max > 0 ? 256 : 0));
  const int64_t solver_scalars =
      6 * k * k + 2 * r_max * r_max + 3 * k * r_max + k + 32 + 2 * d +
      14 * metadata_blocks + 8;
  const int64_t solver_bytes = std::max<int64_t>(1, solver_scalars * 8);
  TORCH_CHECK(algorithm_workspace.numel() >= aligned_workspace_bytes(algorithm_bytes) +
                  aligned_workspace_bytes(k * 4 + 3 * sizeof(int)),
              "algorithm_workspace has insufficient capacity");
  TORCH_CHECK(solver_workspace.numel() >= aligned_workspace_bytes(solver_bytes) + 256,
              "solver_workspace has insufficient capacity");
  require_workspace_alignment(algorithm_workspace, "algorithm_workspace");
  require_workspace_alignment(solver_workspace, "solver_workspace");
  const at::Tensor tensors[] = {mu, D, U_storage, factor_width, observation_count,
                                observe_i64, observe_f64, history_count, history_pending_index,
                                history_epoch, history_sequence_base, history_sequence,
                                history_negative_rows, rank_projection_block_fidelity,
                                fatal_selector_status, fatal_estimator_status, A, active_count,
                                g_A, expected_warmup_observations, operation_facts, flops_out,
                                measurement_error, first_failed_step, algorithm_workspace,
                                solver_workspace};
  const char* names[] = {"mu", "D", "U_storage", "factor_width", "observation_count",
                         "observe_i64", "observe_f64", "history_count", "history_pending_index",
                         "history_epoch", "history_sequence_base", "history_sequence",
                         "history_negative_rows", "rank_projection_block_fidelity",
                         "fatal_selector_status", "fatal_estimator_status", "A", "active_count",
                         "g_A", "expected_warmup_observations", "operation_facts", "flops_out",
                                "measurement_error", "first_failed_step", "algorithm_workspace", "solver_workspace"};
  for (size_t i = 0; i < std::size(tensors); ++i) {
    require_same_device(mu, tensors[i], names[i]);
    for (size_t j = i + 1; j < std::size(tensors); ++j) {
      require_no_overlap(tensors[i], tensors[j], names[i], names[j]);
    }
  }
  const c10::cuda::CUDAGuard guard(mu.device());
  launch_lowrank_observe_active_compact_out(
      mu, D, U_storage, factor_width, observation_count, observe_i64, observe_f64,
      history_count, history_pending_index, history_epoch, history_sequence_base,
      history_sequence, history_negative_rows,
      rank_projection_block_fidelity, fatal_selector_status, fatal_estimator_status, A,
      active_count, g_A, expected_warmup_observations, r_max, d_max, eig_tol, eig_abs_tol,
      residual_abs_tol, residual_rel_tol, operation_facts, flops_out, measurement_error,
      first_failed_step, global_step, algorithm_workspace, solver_workspace,
      at::cuda::getCurrentCUDAStream());
}

void lowrank_observation_history_reset(
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status) {
  require_cuda_contiguous(history_count, at::kLong, -1, "history_count");
  require_cuda_contiguous(history_pending_index, at::kLong, -1, "history_pending_index");
  require_cuda_contiguous(history_epoch, at::kLong, -1, "history_epoch");
  require_cuda_contiguous(history_sequence_base, at::kLong, -1, "history_sequence_base");
  require_cuda_contiguous(history_sequence, at::kLong, 1, "history_sequence");
  require_cuda_contiguous(history_negative_rows, at::kLong, 1, "history_negative_rows");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_scalar(history_count, "history_count");
  require_scalar(history_pending_index, "history_pending_index");
  require_scalar(history_epoch, "history_epoch");
  require_scalar(history_sequence_base, "history_sequence_base");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(history_sequence.numel() >= 1, "history_sequence must have capacity H >= 1");
  TORCH_CHECK(history_negative_rows.numel() == history_sequence.numel(),
              "history vectors must have equal capacity");
  const at::Tensor tensors[] = {history_count, history_pending_index, history_epoch,
                                history_sequence_base, history_sequence, history_negative_rows,
                                fatal_selector_status, fatal_estimator_status};
  const char* names[] = {"history_count", "history_pending_index", "history_epoch",
                         "history_sequence_base", "history_sequence", "history_negative_rows",
                         "fatal_selector_status", "fatal_estimator_status"};
  for (size_t i = 0; i < std::size(tensors); ++i) {
    require_same_device(history_count, tensors[i], names[i]);
    for (size_t j = i + 1; j < std::size(tensors); ++j) {
      require_no_overlap(tensors[i], tensors[j], names[i], names[j]);
    }
  }
  const c10::cuda::CUDAGuard guard(history_count.device());
  launch_lowrank_observation_history_reset(
      history_count, history_pending_index, history_epoch, history_sequence_base,
      history_sequence, history_negative_rows, fatal_selector_status, fatal_estimator_status,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::lowrank
