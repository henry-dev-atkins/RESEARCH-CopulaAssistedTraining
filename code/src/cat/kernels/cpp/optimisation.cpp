// Descriptor-counted sparse optimiser dispatcher validation and CUDA launch glue.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <initializer_list>
#include <utility>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include "native_validation.h"

namespace cat::native_validation {
void require_mutable_disjoint(
    std::initializer_list<std::pair<const at::Tensor*, const char*>> mutable_operands,
    std::initializer_list<std::pair<const at::Tensor*, const char*>> read_operands);
}

namespace cat::optimiser {

void launch_commit_cat_step_out(at::Tensor runtime_status, at::Tensor estimator_status,
                               at::Tensor completed, at::Tensor first_failed,
                               int64_t step, cudaStream_t stream);

void commit_cat_step_out(at::Tensor runtime_status, at::Tensor estimator_status,
                        at::Tensor completed, at::Tensor first_failed, int64_t step) {
  TORCH_CHECK(step >= 0, "step must be nonnegative");
  const at::Tensor operands[] = {runtime_status, estimator_status, completed, first_failed};
  for (int index = 0; index < 4; ++index) {
    const auto& value = operands[index];
    TORCH_CHECK(value.is_cuda() && value.device() == runtime_status.device() &&
                    value.dim() == 0 && value.numel() == 1 && value.is_contiguous() &&
                    value.scalar_type() == (index < 2 ? at::kInt : at::kLong),
                "completion operands must be distinct CUDA scalars with exact dtype");
  }
  cat::native_validation::require_mutable_disjoint(
      {{&completed, "completed"}, {&first_failed, "first_failed"}},
      {{&runtime_status, "runtime_status"}, {&estimator_status, "estimator_status"}});
  TORCH_CHECK(runtime_status.data_ptr() != estimator_status.data_ptr(), "fatal latches must be distinct");
  const c10::cuda::CUDAGuard guard(runtime_status.device());
  launch_commit_cat_step_out(runtime_status, estimator_status, completed, first_failed,
                            step, at::cuda::getCurrentCUDAStream());
}

void launch_sparse_segment_descriptor_out(
    at::Tensor indices, at::Tensor count, at::Tensor parameter_starts,
    at::Tensor parameter_stops, at::Tensor fatal_selector_status,
    at::Tensor segment_descriptor, cudaStream_t stream);

void launch_compact_indexed_sgd_update_trusted(
    at::Tensor param, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero, cudaStream_t stream);

void launch_adam_prepare_step(
    at::Tensor step, at::Tensor group_membership, int64_t group_count, double beta1, double beta2,
    at::Tensor denominators, int64_t expected_step, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, cudaStream_t stream);

void launch_compact_indexed_momentum_update_trusted(
    at::Tensor param, at::Tensor momentum_buf, at::Tensor global_indices,
    at::Tensor update, int64_t param_start, int64_t param_end, double lr,
    double momentum, double weight_decay, at::Tensor clip_scale,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor segment_descriptor, int64_t segment_id, bool logical_zero,
    cudaStream_t stream);

void launch_compact_indexed_adamw_update_trusted(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero, cudaStream_t stream);

void launch_compact_indexed_adamw_update_with_second_moment_trusted(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    at::Tensor conditional_variance, int64_t param_start, int64_t param_end,
    double lr, double weight_decay, double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero, cudaStream_t stream);

void launch_logical_stream_clip_begin_out(
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor physical_norm_flops, cudaStream_t stream);

void launch_logical_segment_clip_sumsq_out(
    at::Tensor parameter, at::Tensor global_indices, at::Tensor values,
    int64_t param_start, int64_t param_end, double coupled_weight_decay,
    bool logical_zero, at::Tensor segment_descriptor, int64_t segment_id,
    int64_t partial_slot, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor clip_partial_sums,
    at::Tensor workspace, at::Tensor physical_norm_flops, cudaStream_t stream);

void launch_logical_stream_clip_finalize_out(
    double grad_clip_norm, int64_t grad_clip_scope,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor workspace, at::Tensor physical_norm_flops, cudaStream_t stream);

namespace {

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

void require_finite(double value, const char* name) {
  TORCH_CHECK(std::isfinite(value), name, " must be finite");
}

void require_clip_workspace(const at::Tensor& workspace, int64_t capacity) {
  int64_t padded = 1;
  while (padded < capacity) {
    TORCH_CHECK(padded <= std::numeric_limits<int64_t>::max() / 2,
                "clip workspace capacity overflows");
    padded *= 2;
  }
  TORCH_CHECK(padded <= workspace.numel() / static_cast<int64_t>(sizeof(double)),
              "workspace has insufficient capacity for clipping");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(workspace.data_ptr()) % alignof(double) == 0,
              "workspace must be aligned for double values");
}

void validate_common(
    const at::Tensor& param, const at::Tensor& global_indices,
    const at::Tensor& update, int64_t param_start, int64_t param_end,
    double lr, double weight_decay, const at::Tensor& clip_scale,
    const at::Tensor& fatal_selector_status,
    const at::Tensor& fatal_estimator_status,
    const at::Tensor& segment_descriptor, int64_t segment_id,
    bool logical_zero) {
  require_cuda_contiguous(param, at::kFloat, -1, "param");
  require_cuda_contiguous(global_indices, at::kLong, 1, "global_indices");
  require_cuda_contiguous(update, at::kFloat, 1, "update");
  require_cuda_contiguous(clip_scale, at::kDouble, -1, "clip_scale");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(segment_descriptor, at::kLong, 2, "segment_descriptor");
  TORCH_CHECK(param_start >= 0 && param_end > param_start, "invalid parameter span");
  TORCH_CHECK(param.numel() == param_end - param_start, "param span must match numel");
  TORCH_CHECK(lr >= 0.0, "lr must be nonnegative");
  TORCH_CHECK(weight_decay >= 0.0, "weight_decay must be nonnegative");
  require_finite(lr, "lr");
  require_finite(weight_decay, "weight_decay");
  require_scalar(clip_scale, "clip_scale");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(segment_descriptor.size(1) == 2, "segment_descriptor must have shape [P,2]");
  TORCH_CHECK(segment_id >= 0 && segment_id < segment_descriptor.size(0), "invalid segment_id");
  TORCH_CHECK(logical_zero ? update.numel() == 0 : update.numel() == global_indices.numel(),
              "update capacity is inconsistent with logical_zero");
  require_same_device(param, global_indices, "global_indices");
  require_same_device(param, update, "update");
  require_same_device(param, clip_scale, "clip_scale");
  require_same_device(param, fatal_selector_status, "fatal_selector_status");
  require_same_device(param, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(param, segment_descriptor, "segment_descriptor");
  require_no_overlap(param, global_indices, "param", "global_indices");
  require_no_overlap(param, update, "param", "update");
  require_no_overlap(param, clip_scale, "param", "clip_scale");
  require_no_overlap(param, fatal_selector_status, "param", "fatal_selector_status");
  require_no_overlap(param, fatal_estimator_status, "param", "fatal_estimator_status");
  require_no_overlap(param, segment_descriptor, "param", "segment_descriptor");
}

void validate_adam(
    const at::Tensor& param, const at::Tensor& exp_avg,
    const at::Tensor& exp_avg_sq, const at::Tensor& step,
    double beta1, double beta2, double eps) {
  require_cuda_contiguous(exp_avg, at::kFloat, -1, "exp_avg");
  require_cuda_contiguous(exp_avg_sq, at::kFloat, -1, "exp_avg_sq");
  require_cuda_contiguous(step, at::kDouble, -1, "step");
  TORCH_CHECK(exp_avg.numel() == param.numel(), "exp_avg must match param numel");
  TORCH_CHECK(exp_avg_sq.numel() == param.numel(), "exp_avg_sq must match param numel");
  require_scalar(step, "step");
  TORCH_CHECK(beta1 >= 0.0 && beta1 < 1.0, "beta1 must satisfy 0 <= beta1 < 1");
  TORCH_CHECK(beta2 >= 0.0 && beta2 < 1.0, "beta2 must satisfy 0 <= beta2 < 1");
  TORCH_CHECK(eps > 0.0, "eps must be positive");
  require_finite(beta1, "beta1");
  require_finite(beta2, "beta2");
  require_finite(eps, "eps");
  require_same_device(param, exp_avg, "exp_avg");
  require_same_device(param, exp_avg_sq, "exp_avg_sq");
  require_same_device(param, step, "step");
  require_no_overlap(param, exp_avg, "param", "exp_avg");
  require_no_overlap(param, exp_avg_sq, "param", "exp_avg_sq");
  require_no_overlap(param, step, "param", "step");
  require_no_overlap(exp_avg, exp_avg_sq, "exp_avg", "exp_avg_sq");
  require_no_overlap(exp_avg, step, "exp_avg", "step");
  require_no_overlap(exp_avg_sq, step, "exp_avg_sq", "step");
}

}  // namespace

void sparse_segment_descriptor_out(
    at::Tensor indices, at::Tensor count, at::Tensor parameter_starts,
    at::Tensor parameter_stops, at::Tensor fatal_selector_status,
    at::Tensor segment_descriptor) {
  require_cuda_contiguous(indices, at::kLong, 1, "indices");
  require_cuda_contiguous(count, at::kLong, -1, "count");
  require_cuda_contiguous(parameter_starts, at::kLong, 1, "parameter_starts");
  require_cuda_contiguous(parameter_stops, at::kLong, 1, "parameter_stops");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(segment_descriptor, at::kLong, 2, "segment_descriptor");
  require_scalar(count, "count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  TORCH_CHECK(segment_descriptor.size(1) == 2, "segment_descriptor must have shape [P,2]");
  TORCH_CHECK(parameter_starts.numel() == parameter_stops.numel(),
              "parameter span tensors must have matching length");
  TORCH_CHECK(parameter_starts.numel() == segment_descriptor.size(0),
              "parameter span tensors must match segment descriptor rows");
  require_same_device(indices, count, "count");
  require_same_device(indices, parameter_starts, "parameter_starts");
  require_same_device(indices, parameter_stops, "parameter_stops");
  require_same_device(indices, fatal_selector_status, "fatal_selector_status");
  require_same_device(indices, segment_descriptor, "segment_descriptor");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&segment_descriptor, "segment_descriptor"}},
      {{&indices, "indices"}, {&count, "count"}, {&parameter_starts, "parameter_starts"},
       {&parameter_stops, "parameter_stops"}});
  const c10::cuda::CUDAGuard guard(indices.device());
  launch_sparse_segment_descriptor_out(
      indices, count, parameter_starts, parameter_stops, fatal_selector_status,
      segment_descriptor, at::cuda::getCurrentCUDAStream());
}

void logical_stream_clip_begin_out(
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor physical_norm_flops) {
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(clip_partial_sums, at::kDouble, 1, "clip_partial_sums");
  require_cuda_contiguous(clip_scale_active, at::kDouble, -1, "clip_scale_active");
  require_cuda_contiguous(clip_scale_dormant, at::kDouble, -1, "clip_scale_dormant");
  require_cuda_contiguous(physical_norm_flops, at::kLong, -1, "physical_norm_flops");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(clip_partial_sums.numel() >= 1, "clip_partial_sums must not be empty");
  require_scalar(clip_scale_active, "clip_scale_active");
  require_scalar(clip_scale_dormant, "clip_scale_dormant");
  require_scalar(physical_norm_flops, "physical_norm_flops");
  require_same_device(fatal_selector_status, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(fatal_selector_status, clip_partial_sums, "clip_partial_sums");
  require_same_device(fatal_selector_status, clip_scale_active, "clip_scale_active");
  require_same_device(fatal_selector_status, clip_scale_dormant, "clip_scale_dormant");
  require_same_device(fatal_selector_status, physical_norm_flops, "physical_norm_flops");
  cat::native_validation::require_mutable_disjoint(
      {{&clip_partial_sums, "clip_partial_sums"}, {&clip_scale_active, "clip_scale_active"},
       {&clip_scale_dormant, "clip_scale_dormant"}, {&physical_norm_flops, "physical_norm_flops"}},
      {{&fatal_selector_status, "fatal_selector_status"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(fatal_selector_status.device());
  launch_logical_stream_clip_begin_out(
      fatal_selector_status, fatal_estimator_status, clip_partial_sums,
      clip_scale_active, clip_scale_dormant, physical_norm_flops, at::cuda::getCurrentCUDAStream());
}

void logical_segment_clip_sumsq_out(
    at::Tensor parameter, at::Tensor global_indices, at::Tensor values,
    int64_t param_start, int64_t param_end, double coupled_weight_decay,
    bool logical_zero, at::Tensor segment_descriptor, int64_t segment_id,
    int64_t partial_slot, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor clip_partial_sums,
    at::Tensor workspace, at::Tensor physical_norm_flops) {
  require_cuda_contiguous(parameter, at::kFloat, -1, "parameter");
  require_cuda_contiguous(global_indices, at::kLong, 1, "global_indices");
  require_cuda_contiguous(values, at::kFloat, 1, "values");
  require_cuda_contiguous(segment_descriptor, at::kLong, 2, "segment_descriptor");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(clip_partial_sums, at::kDouble, 1, "clip_partial_sums");
  require_cuda_contiguous(workspace, at::kByte, 1, "workspace");
  require_cuda_contiguous(physical_norm_flops, at::kLong, -1, "physical_norm_flops");
  TORCH_CHECK(param_start >= 0 && param_end > param_start, "invalid parameter span");
  TORCH_CHECK(parameter.numel() == param_end - param_start, "parameter span must match numel");
  TORCH_CHECK(coupled_weight_decay >= 0.0, "coupled_weight_decay must be nonnegative");
  require_finite(coupled_weight_decay, "coupled_weight_decay");
  TORCH_CHECK(segment_descriptor.size(1) == 2, "segment_descriptor must have shape [P,2]");
  TORCH_CHECK(segment_id >= 0 && segment_id < segment_descriptor.size(0), "invalid segment_id");
  TORCH_CHECK(partial_slot >= 0 && partial_slot < clip_partial_sums.numel(), "invalid partial_slot");
  require_scalar(physical_norm_flops, "physical_norm_flops");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(logical_zero ? values.numel() == 0 : values.numel() >= global_indices.numel(),
              "values capacity is inconsistent with logical_zero");
  require_same_device(parameter, global_indices, "global_indices");
  require_same_device(parameter, values, "values");
  require_same_device(parameter, segment_descriptor, "segment_descriptor");
  require_same_device(parameter, fatal_selector_status, "fatal_selector_status");
  require_same_device(parameter, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(parameter, clip_partial_sums, "clip_partial_sums");
  require_same_device(parameter, workspace, "workspace");
  require_same_device(parameter, physical_norm_flops, "physical_norm_flops");
  require_clip_workspace(workspace, parameter.numel());
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_estimator_status, "fatal_estimator_status"}, {&clip_partial_sums, "clip_partial_sums"},
       {&workspace, "workspace"}, {&physical_norm_flops, "physical_norm_flops"}},
      {{&parameter, "parameter"}, {&global_indices, "global_indices"}, {&values, "values"},
       {&segment_descriptor, "segment_descriptor"}, {&fatal_selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(parameter.device());
  launch_logical_segment_clip_sumsq_out(
      parameter, global_indices, values, param_start, param_end,
      coupled_weight_decay, logical_zero, segment_descriptor, segment_id,
      partial_slot, fatal_selector_status, fatal_estimator_status,
      clip_partial_sums, workspace, physical_norm_flops, at::cuda::getCurrentCUDAStream());
}

void logical_stream_clip_finalize_out(
    double grad_clip_norm, int64_t grad_clip_scope,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor workspace, at::Tensor physical_norm_flops) {
  TORCH_CHECK(grad_clip_norm > 0.0, "grad_clip_norm must be positive");
  require_finite(grad_clip_norm, "grad_clip_norm");
  TORCH_CHECK(grad_clip_scope == 1 || grad_clip_scope == 2, "unsupported grad_clip_scope");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(clip_partial_sums, at::kDouble, 1, "clip_partial_sums");
  require_cuda_contiguous(clip_scale_active, at::kDouble, -1, "clip_scale_active");
  require_cuda_contiguous(clip_scale_dormant, at::kDouble, -1, "clip_scale_dormant");
  require_cuda_contiguous(workspace, at::kByte, 1, "workspace");
  require_cuda_contiguous(physical_norm_flops, at::kLong, -1, "physical_norm_flops");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(clip_partial_sums.numel() >= 1, "clip_partial_sums must not be empty");
  require_scalar(clip_scale_active, "clip_scale_active");
  require_scalar(clip_scale_dormant, "clip_scale_dormant");
  require_scalar(physical_norm_flops, "physical_norm_flops");
  require_same_device(fatal_selector_status, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(fatal_selector_status, clip_partial_sums, "clip_partial_sums");
  require_same_device(fatal_selector_status, clip_scale_active, "clip_scale_active");
  require_same_device(fatal_selector_status, clip_scale_dormant, "clip_scale_dormant");
  require_same_device(fatal_selector_status, workspace, "workspace");
  require_clip_workspace(workspace, clip_partial_sums.numel());
  require_same_device(fatal_selector_status, physical_norm_flops, "physical_norm_flops");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_estimator_status, "fatal_estimator_status"}, {&clip_scale_active, "clip_scale_active"},
       {&clip_scale_dormant, "clip_scale_dormant"}, {&workspace, "workspace"},
       {&physical_norm_flops, "physical_norm_flops"}},
      {{&fatal_selector_status, "fatal_selector_status"}, {&clip_partial_sums, "clip_partial_sums"}});
  const c10::cuda::CUDAGuard guard(fatal_selector_status.device());
  launch_logical_stream_clip_finalize_out(
      grad_clip_norm, grad_clip_scope, fatal_selector_status,
      fatal_estimator_status, clip_partial_sums, clip_scale_active,
      clip_scale_dormant, workspace, physical_norm_flops, at::cuda::getCurrentCUDAStream());
}

void adam_prepare_step_(
    at::Tensor step, at::Tensor group_membership, int64_t group_count, double beta1, double beta2,
    at::Tensor denominators, int64_t expected_step, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status) {
  require_cuda_contiguous(step, at::kDouble, 1, "step");
  require_cuda_contiguous(group_membership, at::kLong, 1, "group_membership");
  require_cuda_contiguous(denominators, at::kDouble, 2, "denominators");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  TORCH_CHECK(step.numel() > 0, "step must contain managed parameters");
  TORCH_CHECK(group_membership.numel() == step.numel(), "group membership must match step vector");
  TORCH_CHECK(group_count >= 1 && group_count <= step.numel(),
              "group_count must be in [1, managed_parameter_count]");
  TORCH_CHECK(denominators.size(0) == step.numel() && denominators.size(1) == 2,
              "denominators must have shape [managed_parameters, 2]");
  TORCH_CHECK(expected_step >= 0 && expected_step <= 9007199254740991LL,
              "expected_step must be in [0, 2**53 - 1]");
  TORCH_CHECK(beta1 >= 0.0 && beta1 < 1.0 && beta2 >= 0.0 && beta2 < 1.0,
              "Adam betas are invalid");
  require_finite(beta1, "beta1");
  require_finite(beta2, "beta2");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(step, group_membership, "group_membership");
  require_same_device(step, denominators, "denominators");
  require_same_device(step, fatal_selector_status, "fatal_selector_status");
  require_same_device(step, fatal_estimator_status, "fatal_estimator_status");
  cat::native_validation::require_mutable_disjoint(
      {{&step, "step"}, {&denominators, "denominators"},
       {&fatal_estimator_status, "fatal_estimator_status"}},
      {{&group_membership, "group_membership"}, {&fatal_selector_status, "fatal_selector_status"}});
  const c10::cuda::CUDAGuard guard(step.device());
  launch_adam_prepare_step(
      step, group_membership, group_count, beta1, beta2, denominators, expected_step,
      fatal_selector_status, fatal_estimator_status, at::cuda::getCurrentCUDAStream());
}

at::Tensor compact_indexed_sgd_update_trusted_(
    at::Tensor param, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero) {
  validate_common(
      param, global_indices, update, param_start, param_end, lr, weight_decay,
      clip_scale, fatal_selector_status, fatal_estimator_status, segment_descriptor,
      segment_id, logical_zero);
  cat::native_validation::require_mutable_disjoint(
      {{&param, "param"}, {&fatal_estimator_status, "fatal_estimator_status"}},
      {{&global_indices, "global_indices"}, {&update, "update"}, {&clip_scale, "clip_scale"},
       {&fatal_selector_status, "fatal_selector_status"}, {&segment_descriptor, "segment_descriptor"}});
  const c10::cuda::CUDAGuard guard(param.device());
  launch_compact_indexed_sgd_update_trusted(
      param, global_indices, update, param_start, param_end, lr, weight_decay,
      clip_scale, fatal_selector_status, fatal_estimator_status, segment_descriptor,
      segment_id, logical_zero, at::cuda::getCurrentCUDAStream());
  return param;
}

at::Tensor compact_indexed_momentum_update_trusted_(
    at::Tensor param, at::Tensor momentum_buf, at::Tensor global_indices,
    at::Tensor update, int64_t param_start, int64_t param_end, double lr,
    double momentum, double weight_decay, at::Tensor clip_scale,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor segment_descriptor, int64_t segment_id, bool logical_zero) {
  validate_common(
      param, global_indices, update, param_start, param_end, lr, weight_decay,
      clip_scale, fatal_selector_status, fatal_estimator_status, segment_descriptor,
      segment_id, logical_zero);
  require_cuda_contiguous(momentum_buf, at::kFloat, -1, "momentum_buf");
  TORCH_CHECK(momentum_buf.numel() == param.numel(), "momentum_buf must match param numel");
  TORCH_CHECK(momentum >= 0.0 && momentum < 1.0, "momentum must satisfy 0 <= momentum < 1");
  require_finite(momentum, "momentum");
  require_same_device(param, momentum_buf, "momentum_buf");
  cat::native_validation::require_mutable_disjoint(
      {{&param, "param"}, {&momentum_buf, "momentum_buf"},
       {&fatal_estimator_status, "fatal_estimator_status"}},
      {{&global_indices, "global_indices"}, {&update, "update"}, {&clip_scale, "clip_scale"},
       {&fatal_selector_status, "fatal_selector_status"}, {&segment_descriptor, "segment_descriptor"}});
  const c10::cuda::CUDAGuard guard(param.device());
  launch_compact_indexed_momentum_update_trusted(
      param, momentum_buf, global_indices, update, param_start, param_end, lr,
      momentum, weight_decay, clip_scale, fatal_selector_status,
      fatal_estimator_status, segment_descriptor, segment_id, logical_zero,
      at::cuda::getCurrentCUDAStream());
  return param;
}

at::Tensor compact_indexed_adamw_update_trusted_(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero) {
  validate_common(
      param, global_indices, update, param_start, param_end, lr, weight_decay,
      clip_scale, fatal_selector_status, fatal_estimator_status, segment_descriptor,
     segment_id, logical_zero);
  validate_adam(param, exp_avg, exp_avg_sq, step, beta1, beta2, eps);
  require_cuda_contiguous(denominators, at::kDouble, 1, "denominators");
  TORCH_CHECK(denominators.numel() == 2, "denominators must contain two prepared values");
  require_same_device(param, denominators, "denominators");
  cat::native_validation::require_mutable_disjoint(
      {{&param, "param"}, {&exp_avg, "exp_avg"}, {&exp_avg_sq, "exp_avg_sq"},
       {&fatal_estimator_status, "fatal_estimator_status"}},
      {{&step, "step"}, {&denominators, "denominators"}, {&global_indices, "global_indices"},
       {&update, "update"}, {&clip_scale, "clip_scale"},
       {&fatal_selector_status, "fatal_selector_status"}, {&segment_descriptor, "segment_descriptor"}});
  const c10::cuda::CUDAGuard guard(param.device());
  launch_compact_indexed_adamw_update_trusted(
      param, exp_avg, exp_avg_sq, step, denominators, global_indices, update, param_start,
      param_end, lr, weight_decay, beta1, beta2, eps, clip_scale,
      fatal_selector_status, fatal_estimator_status, segment_descriptor,
      segment_id, logical_zero, at::cuda::getCurrentCUDAStream());
  return param;
}

at::Tensor compact_indexed_adamw_update_with_second_moment_trusted_(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    at::Tensor conditional_variance, int64_t param_start, int64_t param_end,
    double lr, double weight_decay, double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero) {
  TORCH_CHECK(!logical_zero, "conditional-variance Adam rejects logical_zero");
  validate_common(
      param, global_indices, update, param_start, param_end, lr, weight_decay,
      clip_scale, fatal_selector_status, fatal_estimator_status, segment_descriptor,
      segment_id, logical_zero);
  validate_adam(param, exp_avg, exp_avg_sq, step, beta1, beta2, eps);
  require_cuda_contiguous(denominators, at::kDouble, 1, "denominators");
  TORCH_CHECK(denominators.numel() == 2, "denominators must contain two prepared values");
  require_same_device(param, denominators, "denominators");
  require_cuda_contiguous(conditional_variance, at::kFloat, 1, "conditional_variance");
  TORCH_CHECK(conditional_variance.numel() == global_indices.numel(),
              "conditional_variance capacity is insufficient");
  require_same_device(param, conditional_variance, "conditional_variance");
  cat::native_validation::require_mutable_disjoint(
      {{&param, "param"}, {&exp_avg, "exp_avg"}, {&exp_avg_sq, "exp_avg_sq"},
       {&fatal_estimator_status, "fatal_estimator_status"}},
      {{&step, "step"}, {&denominators, "denominators"}, {&global_indices, "global_indices"},
       {&update, "update"}, {&conditional_variance, "conditional_variance"},
       {&clip_scale, "clip_scale"}, {&fatal_selector_status, "fatal_selector_status"},
       {&segment_descriptor, "segment_descriptor"}});
  const c10::cuda::CUDAGuard guard(param.device());
  launch_compact_indexed_adamw_update_with_second_moment_trusted(
      param, exp_avg, exp_avg_sq, step, denominators, global_indices, update,
      conditional_variance, param_start, param_end, lr, weight_decay, beta1,
      beta2, eps, clip_scale, fatal_selector_status,
      fatal_estimator_status, segment_descriptor, segment_id, logical_zero,
      at::cuda::getCurrentCUDAStream());
  return param;
}

}  // namespace cat::optimiser
