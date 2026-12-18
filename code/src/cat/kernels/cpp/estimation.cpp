// Lowrank native dispatcher validation and CUDA launch glue.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <initializer_list>
#include <utility>
#include <torch/extension.h>

#include <cstdint>
#include <iterator>
#include <limits>
#include "native_validation.h"

namespace cat::native_validation {
void require_mutable_disjoint(
    std::initializer_list<std::pair<const at::Tensor*, const char*>> mutable_operands,
    std::initializer_list<std::pair<const at::Tensor*, const char*>> read_operands);
}

namespace cat::lowrank {

void launch_lowrank_query_checked_add_probe(
    at::Tensor flops_out, at::Tensor measurement_error, int64_t field,
    int64_t remaining, int64_t addend, cudaStream_t stream);

void launch_lowrank_state_token_out(
    at::Tensor state_token, at::Tensor previous_token, at::Tensor mu, at::Tensor D,
    at::Tensor U_storage, at::Tensor token_partials, at::Tensor observation_count,
    at::Tensor factor_width, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor active_count, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, int64_t global_step, bool commit,
    cudaStream_t stream);

void launch_lowrank_observe_active_compact_out(
    at::Tensor mu, at::Tensor D, at::Tensor U_storage, at::Tensor factor_width,
    at::Tensor observation_count, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows,
    at::Tensor rank_projection_block_fidelity, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor A, at::Tensor active_count,
    at::Tensor g_A, int64_t expected_warmup_observations, int64_t r_max, double d_max,
    double eig_tol, double eig_abs_tol, double residual_abs_tol, double residual_rel_tol,
    at::Tensor algorithm_workspace, at::Tensor solver_workspace, cudaStream_t stream);

void launch_compact_indexed_values_copy_out(
    at::Tensor source, at::Tensor indices, at::Tensor count, at::Tensor domain_size,
    at::Tensor values_out, at::Tensor device_status, at::Tensor first_failed_step,
    int64_t global_step,
    cudaStream_t stream);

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
    at::Tensor fatal_estimator_status, at::Tensor operation_facts, at::Tensor flops_out,
    at::Tensor measurement_error, at::Tensor first_failed_step, int64_t global_step,
    at::Tensor algorithm_workspace, at::Tensor solver_workspace, cudaStream_t stream);

namespace {

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

void require_exact_vector(const at::Tensor& tensor, int64_t size, const char* name) {
  TORCH_CHECK(tensor.dim() == 1 && tensor.numel() == size, name,
              " must have exact shape (", size, ")");
}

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

void lowrank_query_checked_add_probe(
    at::Tensor flops_out, at::Tensor measurement_error, int64_t field,
    int64_t remaining, int64_t addend) {
  require_cuda_contiguous(flops_out, at::kLong, 0, "flops_out");
  require_cuda_contiguous(measurement_error, at::kLong, 1, "measurement_error");
  require_scalar(flops_out, "flops_out");
  require_exact_vector(measurement_error, 4, "measurement_error");
  TORCH_CHECK(field >= 0 && remaining >= 0 && addend >= 0,
              "probe operands must be nonnegative");
  require_same_device(flops_out, measurement_error, "measurement_error");
  require_no_overlap(flops_out, measurement_error, "flops_out", "measurement_error");
  const c10::cuda::CUDAGuard guard(flops_out.device());
  launch_lowrank_query_checked_add_probe(
      flops_out, measurement_error, field, remaining, addend,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void lowrank_state_token_out(
    at::Tensor state_token, at::Tensor previous_token, at::Tensor mu, at::Tensor D,
    at::Tensor U_storage, at::Tensor token_partials, at::Tensor observation_count,
    at::Tensor factor_width, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor active_count, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, int64_t global_step, bool commit) {
  require_cuda_contiguous(state_token, at::kLong, 1, "state_token");
  require_cuda_contiguous(previous_token, at::kLong, 1, "previous_token");
  require_cuda_contiguous(mu, at::kFloat, 1, "mu");
  require_cuda_contiguous(D, at::kFloat, 1, "D");
  require_cuda_contiguous(U_storage, at::kFloat, 2, "U_storage");
  require_cuda_contiguous(token_partials, at::kLong, 2, "token_partials");
  require_cuda_contiguous(observation_count, at::kLong, 0, "observation_count");
  require_cuda_contiguous(factor_width, at::kInt, 0, "factor_width");
  require_cuda_contiguous(observe_i64, at::kLong, 1, "observe_i64");
  require_cuda_contiguous(observe_f64, at::kDouble, 1, "observe_f64");
  require_cuda_contiguous(active_count, at::kLong, 0, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, 0, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, 0, "fatal_estimator_status");
  require_exact_vector(state_token, 4, "state_token");
  require_exact_vector(previous_token, 4, "previous_token");
  TORCH_CHECK(token_partials.size(0) == 256 && token_partials.size(1) == 4,
              "token_partials must have shape [256, 4]");
  require_scalar(observation_count, "observation_count");
  require_scalar(factor_width, "factor_width");
  require_exact_vector(observe_i64, 22, "observe_i64");
  require_exact_vector(observe_f64, 19, "observe_f64");
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(global_step >= 0, "global_step must be nonnegative");
  const at::Tensor tensors[] = {
      state_token, previous_token, mu, D, U_storage, token_partials, observation_count, factor_width, observe_i64,
      observe_f64, active_count, fatal_selector_status, fatal_estimator_status};
  const char* names[] = {
      "state_token", "previous_token", "mu", "D", "U_storage", "token_partials", "observation_count", "factor_width", "observe_i64",
      "observe_f64", "active_count", "fatal_selector_status", "fatal_estimator_status"};
  for (size_t i = 0; i < std::size(tensors); ++i) {
    require_same_device(state_token, tensors[i], names[i]);
    for (size_t j = i + 1; j < std::size(tensors); ++j) {
      require_no_overlap(tensors[i], tensors[j], names[i], names[j]);
    }
  }
  const c10::cuda::CUDAGuard guard(state_token.device());
  launch_lowrank_state_token_out(
      state_token, previous_token, mu, D, U_storage, token_partials, observation_count, factor_width, observe_i64,
      observe_f64, active_count, fatal_selector_status, fatal_estimator_status,
      global_step, commit, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compact_indexed_values_copy_out(
    at::Tensor source, at::Tensor indices, at::Tensor count, at::Tensor domain_size,
    at::Tensor values_out, at::Tensor device_status, at::Tensor first_failed_step,
    int64_t global_step) {
  require_cuda_contiguous(source, at::kFloat, 1, "source");
  require_cuda_contiguous(indices, at::kLong, 1, "indices");
  require_cuda_contiguous(count, at::kLong, 0, "count");
  require_cuda_contiguous(domain_size, at::kLong, 0, "domain_size");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  require_cuda_contiguous(device_status, at::kInt, 0, "device_status");
  require_cuda_contiguous(first_failed_step, at::kLong, 0, "first_failed_step");
  require_scalar(count, "count");
  require_scalar(domain_size, "domain_size");
  require_scalar(device_status, "device_status");
  require_scalar(first_failed_step, "first_failed_step");
  TORCH_CHECK(global_step >= 0, "global_step must be nonnegative");
  TORCH_CHECK(source.numel() == values_out.numel(),
              "source and values_out must have equal capacity");
  TORCH_CHECK(indices.numel() >= source.numel(),
              "indices must have source capacity");
  require_same_device(source, indices, "indices");
  require_same_device(source, count, "count");
  require_same_device(source, domain_size, "domain_size");
  require_same_device(source, values_out, "values_out");
  require_same_device(source, device_status, "device_status");
  require_same_device(source, first_failed_step, "first_failed_step");
  require_no_overlap(source, indices, "source", "indices");
  require_no_overlap(source, count, "source", "count");
  require_no_overlap(source, values_out, "source", "values_out");
  require_no_overlap(indices, count, "indices", "count");
  require_no_overlap(indices, values_out, "indices", "values_out");
  require_no_overlap(count, values_out, "count", "values_out");
  require_no_overlap(source, domain_size, "source", "domain_size");
  require_no_overlap(indices, domain_size, "indices", "domain_size");
  require_no_overlap(domain_size, values_out, "domain_size", "values_out");
  require_no_overlap(source, device_status, "source", "device_status");
  require_no_overlap(indices, device_status, "indices", "device_status");
  require_no_overlap(count, device_status, "count", "device_status");
  require_no_overlap(domain_size, device_status, "domain_size", "device_status");
  require_no_overlap(values_out, device_status, "values_out", "device_status");
  require_no_overlap(device_status, first_failed_step, "device_status", "first_failed_step");
  require_no_overlap(source, first_failed_step, "source", "first_failed_step");
  require_no_overlap(indices, first_failed_step, "indices", "first_failed_step");
  require_no_overlap(count, first_failed_step, "count", "first_failed_step");
  require_no_overlap(domain_size, first_failed_step, "domain_size", "first_failed_step");
  require_no_overlap(values_out, first_failed_step, "values_out", "first_failed_step");
  const c10::cuda::CUDAGuard guard(source.device());
  launch_compact_indexed_values_copy_out(
      source, indices, count, domain_size, values_out, device_status, first_failed_step,
      global_step, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void lowrank_posterior_compact_values_out(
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
    at::Tensor fatal_estimator_status, at::Tensor operation_facts, at::Tensor flops_out,
    at::Tensor measurement_error, at::Tensor first_failed_step, int64_t global_step,
    at::Tensor algorithm_workspace, at::Tensor solver_workspace) {
  require_cuda_contiguous(D, at::kFloat, 1, "D");
  require_cuda_contiguous(U_storage, at::kFloat, 2, "U_storage");
  require_cuda_contiguous(mu, at::kFloat, 1, "mu");
  const int64_t d = mu.numel();
  const int64_t r_max = U_storage.size(1);
  TORCH_CHECK(d > 1, "lowrank dimension must be greater than one");
  TORCH_CHECK(D.numel() == d && U_storage.size(0) == d, "lowrank state dimension mismatch");
  TORCH_CHECK(r_max >= 0, "r_max must be nonnegative");
  TORCH_CHECK(2 * r_max + 1 < d, "lowrank requires 2*r_max+1<d");
  require_cuda_contiguous(factor_width, at::kInt, -1, "factor_width");
  require_cuda_contiguous(A, at::kLong, 1, "A");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(S, at::kLong, 1, "S");
  require_cuda_contiguous(dormant_count, at::kLong, -1, "dormant_count");
  require_cuda_contiguous(g_A, at::kFloat, 1, "g_A");
  require_cuda_contiguous(mean_out, at::kFloat, 1, "mean_out");
  require_cuda_contiguous(conditional_out, at::kFloat, 1, "conditional_out");
  require_cuda_contiguous(unconditional_out, at::kFloat, 1, "unconditional_out");
  require_cuda_contiguous(query_i64, at::kLong, 1, "query_i64");
  require_cuda_contiguous(query_f64, at::kDouble, 1, "query_f64");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(operation_facts, at::kLong, 1, "operation_facts");
  require_cuda_contiguous(flops_out, at::kLong, -1, "flops_out");
  require_cuda_contiguous(measurement_error, at::kLong, 1, "measurement_error");
  require_cuda_contiguous(first_failed_step, at::kLong, -1, "first_failed_step");
  require_cuda_contiguous(algorithm_workspace, at::kByte, 1, "algorithm_workspace");
  require_cuda_contiguous(solver_workspace, at::kByte, 1, "solver_workspace");
  require_scalar(factor_width, "factor_width");
  require_exact_vector(A, d, "A");
  require_scalar(active_count, "active_count");
  require_exact_vector(S, d, "S");
  require_scalar(dormant_count, "dormant_count");
  if (write_mean) {
    require_exact_vector(g_A, d, "g_A");
  } else {
    TORCH_CHECK(g_A.dim() == 1 && g_A.numel() == 0,
                "g_A must be the setup-owned empty buffer when write_mean is false");
  }
  TORCH_CHECK(write_mean ? mean_out.numel() == d : mean_out.numel() == 0,
              "mean_out shape does not match write_mean");
  TORCH_CHECK(write_conditional_variance ? conditional_out.numel() == d : conditional_out.numel() == 0,
              "conditional_out shape does not match write_conditional_variance");
  TORCH_CHECK(write_unconditional_variance ? unconditional_out.numel() == d : unconditional_out.numel() == 0,
              "unconditional_out shape does not match write_unconditional_variance");
  require_exact_vector(query_i64, 20, "query_i64");
  require_exact_vector(query_f64, 13, "query_f64");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_scalar(flops_out, "flops_out");
  require_exact_vector(measurement_error, 4, "measurement_error");
  require_scalar(first_failed_step, "first_failed_step");
  TORCH_CHECK(global_step >= 0, "global_step must be nonnegative");
  TORCH_CHECK(operation_facts.numel() == 30, "operation_facts must have 30 entries");
  TORCH_CHECK(solve_failure_policy == 0 || solve_failure_policy == 1,
              "unsupported solve_failure_policy");
  TORCH_CHECK(!write_rb_gain || (write_conditional_trace && write_unconditional_trace),
              "RB gain requires both trace reductions");
  require_finite(projection_ridge, "projection_ridge");
  require_finite(d_min, "d_min");
  require_finite(d_max, "d_max");
  require_finite(symmetry_atol, "symmetry_atol");
  require_finite(reference_rtol, "reference_rtol");
  require_finite(jitter_initial, "jitter_initial");
  require_finite(jitter_multiplier, "jitter_multiplier");
  require_finite(jitter_max, "jitter_max");
  require_finite(condition_warn, "condition_warn");
  require_finite(condition_fail, "condition_fail");
  require_finite(solve_clamp_fraction_warn, "solve_clamp_fraction_warn");
  require_finite(solve_clamp_fraction_fail, "solve_clamp_fraction_fail");
  require_finite(cond_var_abs_tol, "cond_var_abs_tol");
  require_finite(cond_var_rel_tol, "cond_var_rel_tol");
  TORCH_CHECK(projection_ridge >= 0.0, "projection_ridge must be nonnegative");
  TORCH_CHECK(d_min >= 0.0 && d_max >= d_min, "d_min/d_max bounds are invalid");
  TORCH_CHECK(jitter_initial >= 0.0 && jitter_multiplier >= 1.0 && jitter_max >= 0.0,
              "jitter settings are invalid");
  TORCH_CHECK(condition_warn > 0.0 && condition_fail > 0.0,
              "condition thresholds must be positive");
  TORCH_CHECK(0.0 <= solve_clamp_fraction_warn &&
                  solve_clamp_fraction_warn <= solve_clamp_fraction_fail &&
                  solve_clamp_fraction_fail <= 1.0,
              "solve clamp fraction thresholds are invalid");
  TORCH_CHECK(cond_var_abs_tol >= 0.0 && cond_var_rel_tol >= 0.0,
              "conditional variance tolerances must be nonnegative");
  const int64_t solver_bytes = aligned_workspace_bytes((4 * r_max * r_max + 3 * r_max) * 8);
  const bool needs_conditional_workspace =
      write_conditional_variance || write_conditional_trace || write_rb_gain;
  const bool needs_trace_workspace =
      write_conditional_trace || write_unconditional_trace || write_rb_gain;
  const int64_t algorithm_raw =
      (needs_conditional_workspace ? d * r_max * 8 : 0) +
      (needs_trace_workspace ? 2 * d * 8 : 0);
  const int64_t algorithm_bytes = aligned_workspace_bytes(algorithm_raw);
  TORCH_CHECK(solver_workspace.numel() >= solver_bytes, "solver_workspace has insufficient capacity");
  if (r_max > 0 && (write_mean || write_conditional_variance || write_conditional_trace || write_rb_gain)) {
    TORCH_CHECK(solver_workspace.numel() >= solver_bytes + 256 + sizeof(double),
                "solver_workspace lacks posterior condition workspace capacity");
  }
  TORCH_CHECK(algorithm_workspace.numel() >= algorithm_bytes,
              "algorithm_workspace has insufficient capacity");
  require_workspace_alignment(algorithm_workspace, "algorithm_workspace");
  require_workspace_alignment(solver_workspace, "solver_workspace");
  const at::Tensor tensors[] = {D, U_storage, mu, factor_width, A, active_count, S,
                                dormant_count, g_A, mean_out, conditional_out, unconditional_out,
                                query_i64, query_f64, fatal_selector_status, fatal_estimator_status,
                                operation_facts, flops_out, measurement_error, first_failed_step,
                                algorithm_workspace, solver_workspace};
  const char* names[] = {"D", "U_storage", "mu", "factor_width", "A", "active_count", "S",
                         "dormant_count", "g_A", "mean_out", "conditional_out",
                         "unconditional_out", "query_i64", "query_f64", "fatal_selector_status",
                         "fatal_estimator_status", "operation_facts", "flops_out", "measurement_error",
                         "first_failed_step", "algorithm_workspace", "solver_workspace"};
  for (size_t i = 0; i < std::size(tensors); ++i) {
    require_same_device(mu, tensors[i], names[i]);
    for (size_t j = i + 1; j < std::size(tensors); ++j) {
      require_no_overlap(tensors[i], tensors[j], names[i], names[j]);
    }
  }
  const c10::cuda::CUDAGuard guard(mu.device());
  launch_lowrank_posterior_compact_values_out(
      D, U_storage, mu, factor_width, A, active_count, S, dormant_count, g_A,
      projection_ridge, d_min, d_max, symmetry_atol, reference_rtol, solve_failure_policy,
      jitter_initial, jitter_multiplier, jitter_max, condition_warn, condition_fail,
      solve_clamp_fraction_warn, solve_clamp_fraction_fail, cond_var_abs_tol,
      cond_var_rel_tol, project_small_matrices, write_mean, write_conditional_variance,
      write_unconditional_variance, write_conditional_trace, write_unconditional_trace,
      write_rb_gain, mean_out, conditional_out, unconditional_out, query_i64, query_f64,
      fatal_selector_status, fatal_estimator_status, operation_facts, flops_out, measurement_error,
      first_failed_step, global_step, algorithm_workspace, solver_workspace,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::lowrank

namespace cat::temporal {

void launch_temporal_query(at::Tensor values, at::Tensor extra, at::Tensor active_count,
    at::Tensor indices, at::Tensor dormant_count, at::Tensor output, at::Tensor selector,
    at::Tensor status, at::Tensor failed, int64_t step, int mode, cudaStream_t stream);

void launch_last_exact_observe_compact_out(
    at::Tensor last_value, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream);
void launch_cumulative_mean_observe_compact_out(
    at::Tensor mean, at::Tensor count, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream);
void launch_ema_observe_compact_out(
    at::Tensor ema, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, double decay, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream);
void launch_loss_sampler_sequential_ema_update_out(
    at::Tensor ema, at::Tensor sorted_ids, at::Tensor sorted_values,
    at::Tensor update_count, double decay, cudaStream_t stream);
void launch_cifar_augmentation_plan_out(
    at::Tensor source_ids, uint32_t root_low, uint32_t root_high,
    uint32_t epoch_low, uint32_t epoch_high, at::Tensor top, at::Tensor left,
    at::Tensor flip, cudaStream_t stream);
void launch_max_lookback_mean_observe_compact_out(
    at::Tensor history, at::Tensor running_sum, at::Tensor write_position,
    at::Tensor valid_count, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t lookback, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream);
void launch_warmup_mean_observe_compact_out(
    at::Tensor mean, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t next_count, cudaStream_t stream);
void launch_history_svd_observe_compact_out(
    at::Tensor row, at::Tensor mask, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, cudaStream_t stream);
void launch_history_svd_active_projection_out(
    at::Tensor B, at::Tensor mean, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor active_factor, at::Tensor active_residual,
    cudaStream_t stream);
void launch_history_svd_conditional_variance_out(
    at::Tensor B, at::Tensor scaled_active_system_inverse, at::Tensor S,
    at::Tensor n_S, at::Tensor conditional_out,
    cudaStream_t stream);
void launch_known_law_conditional_prepare_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    at::Tensor system_matrix, at::Tensor mean_rhs, at::Tensor covariance_rhs,
    cudaStream_t stream);
void launch_known_law_conditional_finalize_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor S,
    at::Tensor n_S, at::Tensor mean_solution, at::Tensor covariance_solution,
    at::Tensor estimate_out, at::Tensor conditional_out, bool write_conditional,
    cudaStream_t stream);

namespace {

void require_cuda_contiguous(const at::Tensor& tensor, at::ScalarType dtype, int64_t dim,
                             const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has incorrect dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  if (dim >= 0) {
    TORCH_CHECK(tensor.dim() == dim, name, " has incorrect rank");
  }
}

void require_same_device(const at::Tensor& reference, const at::Tensor& tensor,
                         const char* name) {
  TORCH_CHECK(reference.device() == tensor.device(), name, " is on a different device");
}

void require_temporal_inputs(const at::Tensor& values, const at::Tensor& A,
                             const at::Tensor& n_A, const at::Tensor& g_A,
                             const char* values_name) {
  require_cuda_contiguous(values, at::kFloat, 1, values_name);
  require_cuda_contiguous(A, at::kLong, 1, "A");
  require_cuda_contiguous(n_A, at::kLong, 0, "active_count");
  require_cuda_contiguous(g_A, at::kFloat, 1, "g_A");
  TORCH_CHECK(A.numel() >= values.numel(), "A must have value capacity");
  TORCH_CHECK(g_A.numel() >= values.numel(), "g_A must have value capacity");
  require_same_device(values, A, "A");
  require_same_device(values, n_A, "active_count");
  require_same_device(values, g_A, "g_A");
}

void require_temporal_status(const at::Tensor& values, const at::Tensor& selector_status,
                             const at::Tensor& estimator_status, const at::Tensor& first_failed_step) {
  require_cuda_contiguous(selector_status, at::kInt, 0, "fatal_selector_status");
  require_cuda_contiguous(estimator_status, at::kInt, 0, "fatal_estimator_status");
  require_cuda_contiguous(first_failed_step, at::kLong, 0, "first_failed_step");
  require_same_device(values, selector_status, "fatal_selector_status");
  require_same_device(values, estimator_status, "fatal_estimator_status");
  require_same_device(values, first_failed_step, "first_failed_step");
}

}  // namespace

void temporal_query(at::Tensor values, at::Tensor extra, at::Tensor active_count,
    at::Tensor indices, at::Tensor dormant_count, at::Tensor output, at::Tensor selector,
    at::Tensor status, at::Tensor failed, int64_t step, int mode) {
  require_cuda_contiguous(values, at::kFloat, 1, "values");
  require_cuda_contiguous(active_count, at::kLong, 0, "active_count");
  require_cuda_contiguous(indices, at::kLong, 1, "indices");
  require_cuda_contiguous(dormant_count, at::kLong, 0, "dormant_count");
  require_cuda_contiguous(output, at::kFloat, 1, "values_out");
  require_temporal_status(values, selector, status, failed);
  TORCH_CHECK(step >= 0, "global_step must be nonnegative");
  TORCH_CHECK(values.numel() > 0 && indices.numel() >= values.numel() && output.numel() == values.numel(),
              "temporal query capacity mismatch");
  require_same_device(values, active_count, "active_count");
  require_same_device(values, indices, "indices");
  require_same_device(values, dormant_count, "dormant_count");
  require_same_device(values, output, "values_out");
  if (mode != 1) {
    const char* extra_name = mode == 3 ? "valid_count" : "observed";
    require_cuda_contiguous(extra, mode == 3 ? at::kLong : at::kBool, 1, extra_name);
    TORCH_CHECK(extra.numel() == values.numel(), "temporal state capacity mismatch");
    require_same_device(values, extra, "state");
    cat::native_validation::require_mutable_disjoint(
      {{&output, "values_out"}, {&status, "fatal_estimator_status"}, {&failed, "first_failed_step"}},
      {{&values, "values"}, {&extra, extra_name}, {&active_count, "active_count"}, {&indices, "indices"},
       {&dormant_count, "dormant_count"}, {&selector, "fatal_selector_status"}});
  } else {
    cat::native_validation::require_mutable_disjoint(
      {{&output, "values_out"}, {&status, "fatal_estimator_status"}, {&failed, "first_failed_step"}},
      {{&values, "values"}, {&active_count, "active_count"}, {&indices, "indices"},
       {&dormant_count, "dormant_count"}, {&selector, "fatal_selector_status"}});
  }
  const c10::cuda::CUDAGuard guard(values.device());
  launch_temporal_query(values, extra, active_count, indices, dormant_count, output, selector,
                        status, failed, step, mode, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void last_exact_query_compact_out(at::Tensor v, at::Tensor e, at::Tensor a, at::Tensor i, at::Tensor n,
    at::Tensor o, at::Tensor s, at::Tensor f, at::Tensor p, int64_t t) { temporal_query(v,e,a,i,n,o,s,f,p,t,0); }
void cumulative_mean_query_compact_out(at::Tensor v, at::Tensor a, at::Tensor i, at::Tensor n,
    at::Tensor o, at::Tensor s, at::Tensor f, at::Tensor p, int64_t t) { temporal_query(v,at::Tensor(),a,i,n,o,s,f,p,t,1); }
void ema_query_compact_out(at::Tensor v, at::Tensor e, at::Tensor a, at::Tensor i, at::Tensor n,
    at::Tensor o, at::Tensor s, at::Tensor f, at::Tensor p, int64_t t) { temporal_query(v,e,a,i,n,o,s,f,p,t,2); }
void max_lookback_mean_query_compact_out(at::Tensor v, at::Tensor e, at::Tensor a, at::Tensor i, at::Tensor n,
    at::Tensor o, at::Tensor s, at::Tensor f, at::Tensor p, int64_t t) { temporal_query(v,e,a,i,n,o,s,f,p,t,3); }

void require_history_temporal_inputs(const at::Tensor& values, const at::Tensor& A,
                                     const at::Tensor& n_A, const at::Tensor& g_A,
                                     const char* values_name) {
  require_cuda_contiguous(values, at::kFloat, 1, values_name);
  require_cuda_contiguous(A, at::kLong, 1, "A");
  require_cuda_contiguous(n_A, at::kLong, 0, "active_count");
  require_cuda_contiguous(g_A, at::kFloat, 1, "g_A");
  TORCH_CHECK(A.numel() >= values.numel(), "A must have value capacity");
  TORCH_CHECK(g_A.numel() > 0, "g_A must have compact active-value capacity");
  require_same_device(values, A, "A");
  require_same_device(values, n_A, "active_count");
  require_same_device(values, g_A, "g_A");
}

void last_exact_observe_compact_out(
    at::Tensor last_value, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step) {
  require_temporal_inputs(last_value, A, n_A, g_A, "last_value");
  require_temporal_status(last_value, selector_status, estimator_status, first_failed_step);
  require_cuda_contiguous(observed, at::kBool, 1, "observed");
  TORCH_CHECK(observed.numel() == last_value.numel(), "observed capacity mismatch");
  require_same_device(last_value, observed, "observed");
  cat::native_validation::require_mutable_disjoint(
      {{&last_value, "last_value"}, {&observed, "observed"}, {&estimator_status, "fatal_estimator_status"}, {&first_failed_step, "first_failed_step"}},
      {{&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}, {&selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(last_value.device());
  launch_last_exact_observe_compact_out(last_value, observed, A, n_A, g_A, selector_status, estimator_status, first_failed_step, global_step,
                                        at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cumulative_mean_observe_compact_out(
    at::Tensor mean, at::Tensor count, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step) {
  require_temporal_inputs(mean, A, n_A, g_A, "mean");
  require_temporal_status(mean, selector_status, estimator_status, first_failed_step);
  require_cuda_contiguous(count, at::kLong, 1, "count");
  TORCH_CHECK(count.numel() == mean.numel(), "count capacity mismatch");
  require_same_device(mean, count, "count");
  cat::native_validation::require_mutable_disjoint(
      {{&mean, "mean"}, {&count, "count"}, {&estimator_status, "fatal_estimator_status"}, {&first_failed_step, "first_failed_step"}},
      {{&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}, {&selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(mean.device());
  launch_cumulative_mean_observe_compact_out(mean, count, A, n_A, g_A, selector_status, estimator_status, first_failed_step, global_step,
                                             at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ema_observe_compact_out(
    at::Tensor ema, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, double decay, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step) {
  require_temporal_inputs(ema, A, n_A, g_A, "ema");
  require_temporal_status(ema, selector_status, estimator_status, first_failed_step);
  require_cuda_contiguous(observed, at::kBool, 1, "observed");
  TORCH_CHECK(observed.numel() == ema.numel(), "observed capacity mismatch");
  TORCH_CHECK(std::isfinite(decay) && decay >= 0.0 && decay < 1.0,
              "decay must be finite in [0,1)");
  require_same_device(ema, observed, "observed");
  cat::native_validation::require_mutable_disjoint(
      {{&ema, "ema"}, {&observed, "observed"}, {&estimator_status, "fatal_estimator_status"}, {&first_failed_step, "first_failed_step"}},
      {{&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}, {&selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(ema.device());
  launch_ema_observe_compact_out(ema, observed, A, n_A, g_A, decay, selector_status, estimator_status, first_failed_step, global_step,
                                 at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void loss_sampler_sequential_ema_update_out(
    at::Tensor ema, at::Tensor sorted_ids, at::Tensor sorted_values,
    at::Tensor update_count, double decay) {
  require_cuda_contiguous(ema, at::kFloat, 1, "ema");
  require_cuda_contiguous(sorted_ids, at::kLong, 1, "sorted_ids");
  require_cuda_contiguous(sorted_values, at::kFloat, 1, "sorted_values");
  require_cuda_contiguous(update_count, at::kLong, 0, "update_count");
  TORCH_CHECK(sorted_ids.numel() == sorted_values.numel(),
              "sorted loss-sampler inputs must have equal capacity");
  TORCH_CHECK(std::isfinite(decay) && decay >= 0.0 && decay < 1.0,
              "decay must be finite in [0,1)");
  require_same_device(ema, sorted_ids, "sorted_ids");
  require_same_device(ema, sorted_values, "sorted_values");
  require_same_device(ema, update_count, "update_count");
  cat::native_validation::require_mutable_disjoint(
      {{&ema, "ema"}},
      {{&sorted_ids, "sorted_ids"}, {&sorted_values, "sorted_values"},
       {&update_count, "update_count"}});
  const c10::cuda::CUDAGuard guard(ema.device());
  launch_loss_sampler_sequential_ema_update_out(
      ema, sorted_ids, sorted_values, update_count, decay,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cifar_augmentation_plan_out(
    at::Tensor source_ids, int64_t root_low, int64_t root_high,
    int64_t epoch_low, int64_t epoch_high, at::Tensor top, at::Tensor left, at::Tensor flip) {
  require_cuda_contiguous(source_ids, at::kLong, 1, "source_ids");
  require_cuda_contiguous(top, at::kByte, 1, "top");
  require_cuda_contiguous(left, at::kByte, 1, "left");
  require_cuda_contiguous(flip, at::kBool, 1, "flip");
  TORCH_CHECK(source_ids.numel() > 0 && top.numel() == source_ids.numel() &&
                  left.numel() == source_ids.numel() && flip.numel() == source_ids.numel(),
              "augmentation operands must have equal nonzero lengths");
  constexpr int64_t max_limb = 0xffffffffLL;
  TORCH_CHECK(root_low >= 0 && root_low <= max_limb && root_high >= 0 && root_high <= max_limb &&
                  epoch_low >= 0 && epoch_low <= max_limb && epoch_high >= 0 && epoch_high <= max_limb,
              "seed and epoch limbs must be unsigned 32-bit values");
  require_same_device(source_ids, top, "top");
  require_same_device(source_ids, left, "left");
  require_same_device(source_ids, flip, "flip");
  cat::native_validation::require_mutable_disjoint(
      {{&top, "top"}, {&left, "left"}, {&flip, "flip"}}, {{&source_ids, "source_ids"}});
  const c10::cuda::CUDAGuard guard(source_ids.device());
  launch_cifar_augmentation_plan_out(
      source_ids, static_cast<uint32_t>(root_low), static_cast<uint32_t>(root_high),
      static_cast<uint32_t>(epoch_low), static_cast<uint32_t>(epoch_high), top, left, flip,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void max_lookback_mean_observe_compact_out(
    at::Tensor history, at::Tensor running_sum, at::Tensor write_position,
    at::Tensor valid_count, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t lookback, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step) {
  TORCH_CHECK(lookback > 0, "lookback must be positive");
  require_temporal_inputs(running_sum, A, n_A, g_A, "running_sum");
  require_temporal_status(running_sum, selector_status, estimator_status, first_failed_step);
  require_cuda_contiguous(history, at::kFloat, 2, "history");
  require_cuda_contiguous(write_position, at::kLong, 1, "write_position");
  require_cuda_contiguous(valid_count, at::kLong, 1, "valid_count");
  TORCH_CHECK(history.size(0) == running_sum.numel() && history.size(1) == lookback,
              "history shape does not match lookback");
  TORCH_CHECK(write_position.numel() == running_sum.numel() &&
                  valid_count.numel() == running_sum.numel(),
              "lookback state capacity mismatch");
  require_same_device(running_sum, history, "history");
  require_same_device(running_sum, write_position, "write_position");
  require_same_device(running_sum, valid_count, "valid_count");
  cat::native_validation::require_mutable_disjoint(
      {{&history, "history"}, {&running_sum, "running_sum"}, {&write_position, "write_position"},
       {&valid_count, "valid_count"}, {&estimator_status, "fatal_estimator_status"}, {&first_failed_step, "first_failed_step"}},
      {{&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}, {&selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(running_sum.device());
  launch_max_lookback_mean_observe_compact_out(
      history, running_sum, write_position, valid_count, A, n_A, g_A,
      lookback, selector_status, estimator_status, first_failed_step, global_step, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void warmup_mean_observe_compact_out(
    at::Tensor mean, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t next_count) {
  TORCH_CHECK(next_count > 0, "next_count must be positive");
  require_temporal_inputs(mean, A, n_A, g_A, "mean");
  cat::native_validation::require_mutable_disjoint(
      {{&mean, "mean"}},
      {{&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}});
  const c10::cuda::CUDAGuard guard(mean.device());
  launch_warmup_mean_observe_compact_out(
      mean, A, n_A, g_A, next_count, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void history_svd_observe_compact_out(
    at::Tensor row, at::Tensor mask, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A) {
  require_history_temporal_inputs(row, A, n_A, g_A, "row");
  require_cuda_contiguous(mask, at::kBool, 1, "mask");
  TORCH_CHECK(mask.numel() == row.numel(), "mask capacity mismatch");
  require_same_device(row, mask, "mask");
  cat::native_validation::require_mutable_disjoint(
      {{&row, "row"}, {&mask, "mask"}},
      {{&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}});
  const c10::cuda::CUDAGuard guard(row.device());
  launch_history_svd_observe_compact_out(row, mask, A, n_A, g_A,
                                         at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void history_svd_active_projection_out(
    at::Tensor B, at::Tensor mean, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor active_factor, at::Tensor active_residual) {
  require_cuda_contiguous(B, at::kFloat, 2, "B");
  require_history_temporal_inputs(mean, A, n_A, g_A, "mean");
  require_cuda_contiguous(active_factor, at::kFloat, 2, "active_factor");
  require_cuda_contiguous(active_residual, at::kFloat, 1, "active_residual");
  TORCH_CHECK(B.size(0) == mean.numel(), "B row count must match mean");
  TORCH_CHECK(active_factor.size(0) == mean.numel() &&
                  active_factor.size(1) == B.size(1),
              "active_factor shape mismatch");
  TORCH_CHECK(active_residual.numel() == mean.numel(), "active_residual capacity mismatch");
  require_same_device(mean, B, "B");
  require_same_device(mean, active_factor, "active_factor");
  require_same_device(mean, active_residual, "active_residual");
  cat::native_validation::require_mutable_disjoint(
      {{&active_factor, "active_factor"}, {&active_residual, "active_residual"}},
      {{&B, "B"}, {&mean, "mean"}, {&A, "A"}, {&n_A, "active_count"}, {&g_A, "g_A"}});
  const c10::cuda::CUDAGuard guard(mean.device());
  launch_history_svd_active_projection_out(
      B, mean, A, n_A, g_A, active_factor, active_residual,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void history_svd_conditional_variance_out(
    at::Tensor B, at::Tensor scaled_active_system_inverse, at::Tensor S,
    at::Tensor n_S, at::Tensor conditional_out) {
  require_cuda_contiguous(B, at::kFloat, 2, "B");
  require_cuda_contiguous(scaled_active_system_inverse, at::kFloat, 2, "scaled_active_system_inverse");
  require_cuda_contiguous(S, at::kLong, 1, "S");
  require_cuda_contiguous(n_S, at::kLong, 0, "dormant_count");
  require_cuda_contiguous(conditional_out, at::kFloat, 1, "conditional_out");
  TORCH_CHECK(scaled_active_system_inverse.size(0) == B.size(1) &&
                  scaled_active_system_inverse.size(1) == B.size(1),
              "active system inverse shape mismatch");
  TORCH_CHECK(S.numel() == conditional_out.numel(),
              "dormant index and conditional output capacities must match");
  require_same_device(B, scaled_active_system_inverse, "scaled_active_system_inverse");
  require_same_device(B, S, "S");
  require_same_device(B, n_S, "dormant_count");
  require_same_device(B, conditional_out, "conditional_out");
  cat::native_validation::require_mutable_disjoint(
      {{&conditional_out, "conditional_out"}},
      {{&B, "B"}, {&scaled_active_system_inverse, "scaled_active_system_inverse"},
       {&S, "S"}, {&n_S, "dormant_count"}});
  const c10::cuda::CUDAGuard guard(B.device());
  launch_history_svd_conditional_variance_out(
      B, scaled_active_system_inverse, S, n_S, conditional_out,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void known_law_conditional_prepare_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    at::Tensor system_matrix, at::Tensor mean_rhs, at::Tensor covariance_rhs) {
  require_cuda_contiguous(covariance, at::kFloat, 2, "covariance");
  require_temporal_inputs(mean_rhs, A, n_A, g_A, "mean_rhs");
  require_cuda_contiguous(system_matrix, at::kFloat, 2, "system_matrix");
  require_cuda_contiguous(covariance_rhs, at::kFloat, 2, "covariance_rhs");
  TORCH_CHECK(covariance.size(0) == covariance.size(1), "covariance must be square");
  TORCH_CHECK(mean_rhs.numel() == covariance.size(0), "mean_rhs capacity mismatch");
  TORCH_CHECK(system_matrix.sizes() == covariance.sizes(), "system_matrix shape mismatch");
  TORCH_CHECK(covariance_rhs.sizes() == covariance.sizes(), "covariance_rhs shape mismatch");
  require_same_device(covariance, A, "A");
  require_same_device(covariance, n_A, "active_count");
  require_same_device(covariance, g_A, "g_A");
  require_same_device(covariance, system_matrix, "system_matrix");
  require_same_device(covariance, mean_rhs, "mean_rhs");
  require_same_device(covariance, covariance_rhs, "covariance_rhs");
  cat::native_validation::require_mutable_disjoint(
      {{&system_matrix, "system_matrix"}, {&mean_rhs, "mean_rhs"},
       {&covariance_rhs, "covariance_rhs"}},
      {{&covariance, "covariance"}, {&A, "A"}, {&n_A, "active_count"},
       {&g_A, "g_A"}});
  const c10::cuda::CUDAGuard guard(covariance.device());
  launch_known_law_conditional_prepare_out(
      covariance, A, n_A, g_A, system_matrix, mean_rhs, covariance_rhs,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void known_law_conditional_finalize_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor S,
    at::Tensor n_S, at::Tensor mean_solution, at::Tensor covariance_solution,
    at::Tensor estimate_out, at::Tensor conditional_out, bool write_conditional) {
  require_cuda_contiguous(covariance, at::kFloat, 2, "covariance");
  require_cuda_contiguous(A, at::kLong, 1, "A");
  require_cuda_contiguous(n_A, at::kLong, 0, "active_count");
  require_cuda_contiguous(S, at::kLong, 1, "S");
  require_cuda_contiguous(n_S, at::kLong, 0, "dormant_count");
  require_cuda_contiguous(mean_solution, at::kFloat, 1, "mean_solution");
  require_cuda_contiguous(covariance_solution, at::kFloat, 2, "covariance_solution");
  require_cuda_contiguous(estimate_out, at::kFloat, 1, "estimate_out");
  require_cuda_contiguous(conditional_out, at::kFloat, 1, "conditional_out");
  TORCH_CHECK(covariance.size(0) == covariance.size(1), "covariance must be square");
  TORCH_CHECK(A.numel() >= covariance.size(0) && S.numel() >= covariance.size(0),
              "index capacity mismatch");
  TORCH_CHECK(mean_solution.numel() == covariance.size(0), "mean_solution capacity mismatch");
  TORCH_CHECK(covariance_solution.sizes() == covariance.sizes(),
              "covariance_solution shape mismatch");
  TORCH_CHECK(estimate_out.numel() >= covariance.size(0), "estimate output capacity mismatch");
  TORCH_CHECK(!write_conditional || conditional_out.numel() >= covariance.size(0),
              "conditional output capacity mismatch");
  TORCH_CHECK(write_conditional || conditional_out.numel() == 0,
              "conditional output must be empty when disabled");
  require_same_device(covariance, A, "A");
  require_same_device(covariance, n_A, "active_count");
  require_same_device(covariance, S, "S");
  require_same_device(covariance, n_S, "dormant_count");
  require_same_device(covariance, mean_solution, "mean_solution");
  require_same_device(covariance, covariance_solution, "covariance_solution");
  require_same_device(covariance, estimate_out, "estimate_out");
  require_same_device(covariance, conditional_out, "conditional_out");
  cat::native_validation::require_mutable_disjoint(
      {{&estimate_out, "estimate_out"}, {&conditional_out, "conditional_out"}},
      {{&covariance, "covariance"}, {&A, "A"}, {&n_A, "active_count"},
       {&S, "S"}, {&n_S, "dormant_count"}, {&mean_solution, "mean_solution"},
       {&covariance_solution, "covariance_solution"}});
  const c10::cuda::CUDAGuard guard(covariance.device());
  launch_known_law_conditional_finalize_out(
      covariance, A, n_A, S, n_S, mean_solution, covariance_solution,
      estimate_out, conditional_out, write_conditional,
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cat::temporal

namespace cat::variance {

namespace {

void require_scalar(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.dim() == 0 && tensor.numel() == 1, name,
              " must be a one-element zero-dimensional tensor");
}

std::uintptr_t tensor_end(const at::Tensor& tensor, const char* name) {
  const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  TORCH_CHECK(static_cast<uint64_t>(tensor.numel()) <=
                  std::numeric_limits<std::uintptr_t>::max() / tensor.element_size(),
              name, " byte range overflows");
  const auto bytes = static_cast<std::uintptr_t>(tensor.numel()) * tensor.element_size();
  TORCH_CHECK(bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
              name, " byte range overflows");
  return begin + bytes;
}

void require_no_overlap(const at::Tensor& lhs, const at::Tensor& rhs, const char* lhs_name,
                        const char* rhs_name) {
  if (lhs.numel() == 0 || rhs.numel() == 0) {
    return;
  }
  const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data_ptr());
  const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data_ptr());
  const auto lhs_end = tensor_end(lhs, lhs_name);
  const auto rhs_end = tensor_end(rhs, rhs_name);
  TORCH_CHECK(lhs_end <= rhs_begin || rhs_end <= lhs_begin,
              lhs_name, " overlaps ", rhs_name);
}

}  // namespace

void launch_lowrank_variance_out(
    at::Tensor diagonal, at::Tensor factor, at::Tensor factor_width,
    at::Tensor fatal_estimator_status, at::Tensor fatal_selector_status, at::Tensor variance_out,
    cudaStream_t stream);

void lowrank_variance_out(
    at::Tensor diagonal, at::Tensor factor, at::Tensor factor_width,
    at::Tensor fatal_estimator_status, at::Tensor fatal_selector_status, at::Tensor variance_out) {
  TORCH_CHECK(diagonal.is_cuda() && factor.is_cuda() && factor_width.is_cuda() &&
                  fatal_estimator_status.is_cuda() && variance_out.is_cuda(),
              "lowrank variance tensors must be CUDA");
  TORCH_CHECK(diagonal.scalar_type() == at::kFloat && diagonal.dim() == 1 &&
                  diagonal.is_contiguous(),
              "diagonal must be contiguous FP32 1-D");
  TORCH_CHECK(factor.scalar_type() == at::kFloat && factor.dim() == 2 &&
                  factor.is_contiguous(),
              "factor must be contiguous FP32 2-D");
  TORCH_CHECK(factor_width.scalar_type() == at::kInt && factor_width.is_contiguous(),
              "factor_width must be a contiguous int32 scalar");
  TORCH_CHECK(fatal_estimator_status.scalar_type() == at::kInt &&
                  fatal_estimator_status.is_contiguous(),
              "fatal_estimator_status must be a contiguous int32 scalar");
  TORCH_CHECK(fatal_selector_status.is_cuda() && fatal_selector_status.scalar_type() == at::kInt &&
                  fatal_selector_status.is_contiguous(), "fatal_selector_status must be contiguous CUDA int32");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  TORCH_CHECK(diagonal.device() == fatal_selector_status.device(), "fatal_selector_status must share the CUDA device");
  require_scalar(factor_width, "factor_width");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(variance_out.scalar_type() == at::kFloat && variance_out.dim() == 1 &&
                  variance_out.is_contiguous(),
              "variance_out must be contiguous FP32 1-D");
  TORCH_CHECK(factor.size(0) == diagonal.numel() && variance_out.numel() >= diagonal.numel(),
              "lowrank variance dimensions do not match");
  TORCH_CHECK(diagonal.device() == factor.device() && diagonal.device() == factor_width.device() &&
                  diagonal.device() == fatal_estimator_status.device() &&
                  diagonal.device() == variance_out.device(),
              "lowrank variance tensors must share one CUDA device");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_estimator_status, "fatal_estimator_status"}, {&variance_out, "variance_out"}},
      {{&diagonal, "diagonal"}, {&factor, "factor"}, {&factor_width, "factor_width"},
       {&fatal_selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(diagonal.device());
  launch_lowrank_variance_out(
      diagonal, factor, factor_width, fatal_estimator_status, fatal_selector_status, variance_out,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::variance
