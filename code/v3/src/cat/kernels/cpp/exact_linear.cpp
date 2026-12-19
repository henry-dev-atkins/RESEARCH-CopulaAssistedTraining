// Exact acquisition native dispatcher validation and CUDA launch glue.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/convolution.h>
#include <ATen/ops/cudnn_batch_norm.h>
#include <ATen/ops/cudnn_batch_norm_backward.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <torch/extension.h>
#include <cstdint>
#include <limits>
#include <tuple>
#include <initializer_list>
#include <vector>
#include <utility>
#include "native_validation.h"

namespace cat::exact_publish {

void launch_guarded_pair(
    at::Tensor weight, at::Tensor bias, int64_t weight_start, int64_t bias_start,
    at::Tensor selector_status, at::Tensor estimator_status, at::Tensor values_out,
    cudaStream_t stream);

}  // namespace cat::exact_publish

namespace cat::linear {

void launch_linear_selected_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace,
    at::Tensor active_indices, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_linear_full_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_linear_selected_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_linear_all_active_bias_and_validate(
    at::Tensor input, at::Tensor grad_output, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor bias_gradient, cudaStream_t stream);

void launch_linear_selected_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight_full, at::Tensor selected_channel_ordinals,
    at::Tensor selected_channel_count, int64_t input_features, int64_t output_features,
    at::Tensor fatal_selector_status, at::Tensor output_compact, cudaStream_t stream);

void launch_validate_exact_values_out(
    at::Tensor exact_values, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, cudaStream_t stream);

void launch_prepare_exact_output_out(
    at::Tensor exact_values, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, cudaStream_t stream);

namespace {

void require_linear_graph_operand(const at::Tensor& tensor, int64_t rank, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(
      tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kHalf,
      name, " must be FP32 or FP16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.dim() == rank, name, " has incorrect rank");
}

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

}  // namespace

void linear_all_active_backward_values(
    at::Tensor input, at::Tensor grad_output, int64_t coordinate_count,
    int64_t weight_start, int64_t bias_start, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_cuda_contiguous(input, at::kFloat, 2, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 2, "grad_output");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "linear batch size mismatch");
  TORCH_CHECK(input.size(1) > 0 && grad_output.size(1) > 0,
              "linear feature counts must be positive");
  const int64_t weight_count = grad_output.size(1) * input.size(1);
  const int64_t bias_count = has_bias ? grad_output.size(1) : 0;
  cat::native_validation::require_parameter_spans(
      coordinate_count, has_bias
          ? std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight_count}, {bias_start, bias_count}}
          : std::initializer_list<std::pair<int64_t, int64_t>>{{weight_start, weight_count}});
  TORCH_CHECK(values_out.numel() >= coordinate_count,
              "values_out capacity is insufficient for the linear coordinate domain");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  const auto input_features = input.size(1);
  const auto output_features = grad_output.size(1);
  const auto batch_size = input.size(0);
  at::Tensor weight_gradient = at::empty({output_features, input_features}, input.options());
  at::Tensor bias_gradient = at::empty({has_bias ? output_features : 0}, input.options());
  launch_linear_all_active_bias_and_validate(
      input, grad_output, fatal_selector_status, fatal_estimator_status, bias_gradient,
      at::cuda::getCurrentCUDAStream());
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const auto status = cublasSgemm(
      at::cuda::getCurrentCUDABlasHandle(), CUBLAS_OP_N, CUBLAS_OP_T,
      static_cast<int>(input_features), static_cast<int>(output_features),
      static_cast<int>(batch_size), &alpha, input.data_ptr<float>(),
      static_cast<int>(input_features), grad_output.data_ptr<float>(),
      static_cast<int>(output_features), &beta, weight_gradient.data_ptr<float>(),
      static_cast<int>(input_features));
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "all-active Linear cuBLAS GEMM failed: ", status);
  cat::exact_publish::launch_guarded_pair(
      weight_gradient, bias_gradient, weight_start, bias_start,
      fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void linear_selected_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace,
    at::Tensor active_indices, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_cuda_contiguous(input_flat, at::kFloat, 2, "input_flat");
  require_cuda_contiguous(logits, at::kFloat, 2, "logits");
  require_cuda_contiguous(target, at::kLong, 1, "target");
  require_cuda_contiguous(residual_workspace, at::kFloat, 2, "residual_workspace");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(input_flat.size(1) > 0, "input_flat must have a positive feature count");
  TORCH_CHECK(logits.size(1) > 1 && logits.size(1) <= 32,
              "logits class count must be in [2, 32]");
  TORCH_CHECK(logits.size(0) == input_flat.size(0), "input_flat/logits batch mismatch");
  TORCH_CHECK(target.numel() == input_flat.size(0), "target batch mismatch");
  TORCH_CHECK(residual_workspace.size(0) == input_flat.size(0) &&
                  residual_workspace.size(1) == logits.size(1),
              "residual_workspace must have shape [B, class_count]");
  TORCH_CHECK(input_flat.size(0) > 0, "batch size must be positive");
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(input_flat.size(1) < std::numeric_limits<int64_t>::max(),
              "linear row domain overflows");
  cat::native_validation::checked_product({logits.size(1), input_flat.size(1) + 1});
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  require_same_device(input_flat, logits, "logits");
  require_same_device(input_flat, target, "target");
  require_same_device(input_flat, residual_workspace, "residual_workspace");
  require_same_device(input_flat, active_indices, "active_indices");
  require_same_device(input_flat, active_count, "active_count");
  require_same_device(input_flat, fatal_selector_status, "fatal_selector_status");
  require_same_device(input_flat, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input_flat, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&residual_workspace, "residual_workspace"}, {&fatal_selector_status, "fatal_selector_status"},
       {&values_out, "values_out"}},
      {{&input_flat, "input_flat"}, {&logits, "logits"}, {&target, "target"},
       {&active_indices, "active_indices"}, {&active_count, "active_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input_flat.device());
  launch_linear_selected_row_backward_values(
      input_flat, logits, target, residual_workspace, active_indices, active_count,
      fatal_selector_status, fatal_estimator_status,
      values_out, at::cuda::getCurrentCUDAStream());
}

void linear_full_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_cuda_contiguous(input_flat, at::kFloat, 2, "input_flat");
  require_cuda_contiguous(logits, at::kFloat, 2, "logits");
  require_cuda_contiguous(target, at::kLong, 1, "target");
  require_cuda_contiguous(residual_workspace, at::kFloat, 2, "residual_workspace");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(input_flat.size(1) > 0, "input_flat must have a positive feature count");
  TORCH_CHECK(logits.size(1) > 1 && logits.size(1) <= 32,
              "logits class count must be in [2, 32]");
  TORCH_CHECK(logits.size(0) == input_flat.size(0), "input_flat/logits batch mismatch");
  TORCH_CHECK(target.numel() == input_flat.size(0), "target batch mismatch");
  TORCH_CHECK(input_flat.size(0) > 0, "batch size must be positive");
  TORCH_CHECK(
      residual_workspace.size(0) == input_flat.size(0) &&
          residual_workspace.size(1) == logits.size(1),
      "residual_workspace must have shape [B, class_count]");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  const int64_t coordinate_count =
      logits.size(1) * input_flat.size(1) + logits.size(1);
  TORCH_CHECK(values_out.numel() >= coordinate_count,
              "values_out capacity is insufficient for the linear row domain");
  require_same_device(input_flat, logits, "logits");
  require_same_device(input_flat, target, "target");
  require_same_device(input_flat, residual_workspace, "residual_workspace");
  require_same_device(input_flat, fatal_selector_status, "fatal_selector_status");
  require_same_device(input_flat, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input_flat, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&residual_workspace, "residual_workspace"}, {&fatal_selector_status, "fatal_selector_status"},
       {&values_out, "values_out"}},
      {{&input_flat, "input_flat"}, {&logits, "logits"}, {&target, "target"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input_flat.device());
  launch_linear_full_row_backward_values(
      input_flat, logits, target, residual_workspace, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void linear_selected_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_linear_graph_operand(input, 2, "input");
  require_linear_graph_operand(grad_output, 2, "grad_output");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(input.size(0) > 0, "batch size must be positive");
  TORCH_CHECK(input.size(1) == in_features, "input feature count mismatch");
  TORCH_CHECK(grad_output.size(1) == out_features, "grad_output feature count mismatch");
  TORCH_CHECK(weight_start >= 0, "weight_start must be nonnegative");
  TORCH_CHECK(in_features > 0 && out_features > 0, "linear dimensions must be positive");
  TORCH_CHECK(!has_bias || bias_start >= 0, "bias_start must be nonnegative when has_bias");
  const int64_t weight_size = cat::native_validation::checked_product({out_features, in_features});
  if (has_bias) {
  cat::native_validation::require_parameter_spans(coordinate_count,
      {{weight_start, weight_size}, {bias_start, out_features}});
  } else {
    cat::native_validation::require_parameter_spans(coordinate_count,
        {{weight_start, weight_size}});
  }
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, active_indices, "active_indices");
  require_same_device(input, active_count, "active_count");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"},
       {&fatal_estimator_status, "fatal_estimator_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&active_indices, "active_indices"},
       {&active_count, "active_count"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_linear_selected_backward_values(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void linear_selected_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight_full, at::Tensor selected_channel_ordinals,
    at::Tensor selected_channel_count, int64_t input_features, int64_t output_features,
    at::Tensor fatal_selector_status, at::Tensor output_compact) {
  require_cuda_contiguous(grad_output, at::kFloat, 2, "grad_output");
  require_cuda_contiguous(weight_full, at::kFloat, 2, "weight_full");
  require_cuda_contiguous(selected_channel_ordinals, at::kLong, 1, "selected_channel_ordinals");
  require_cuda_contiguous(selected_channel_count, at::kLong, -1, "selected_channel_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(output_compact, at::kFloat, 2, "output_compact");
  TORCH_CHECK(input_features > 0 && output_features > 0, "linear dimensions must be positive");
  TORCH_CHECK(weight_full.sizes().equals({output_features, input_features}), "weight shape mismatch");
  TORCH_CHECK(grad_output.size(1) == output_features, "grad output feature mismatch");
  TORCH_CHECK(output_compact.size(0) == grad_output.size(0) && output_compact.size(1) >= input_features,
              "compact output capacity mismatch");
  TORCH_CHECK(selected_channel_ordinals.numel() == 32, "selected channel capacity must be 32");
  require_scalar(selected_channel_count, "selected_channel_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_same_device(grad_output, weight_full, "weight_full");
  require_same_device(grad_output, selected_channel_ordinals, "selected_channel_ordinals");
  require_same_device(grad_output, selected_channel_count, "selected_channel_count");
  require_same_device(grad_output, fatal_selector_status, "fatal_selector_status");
  require_same_device(grad_output, output_compact, "output_compact");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&output_compact, "output_compact"}},
      {{&grad_output, "grad_output"}, {&weight_full, "weight_full"},
       {&selected_channel_ordinals, "selected_channel_ordinals"},
       {&selected_channel_count, "selected_channel_count"}});
  const c10::cuda::CUDAGuard guard(grad_output.device());
  launch_linear_selected_input_adjoint_out(
      grad_output, weight_full, selected_channel_ordinals, selected_channel_count,
      input_features, output_features, fatal_selector_status, output_compact,
      at::cuda::getCurrentCUDAStream());
}

void prepare_exact_output_out(
    at::Tensor exact_values, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status) {
  require_cuda_contiguous(exact_values, at::kFloat, 1, "exact_values");
  require_cuda_contiguous(fatal_selector_status, at::kInt, 0, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, 0, "fatal_estimator_status");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(exact_values, fatal_selector_status, "fatal_selector_status");
  require_same_device(exact_values, fatal_estimator_status, "fatal_estimator_status");
  cat::native_validation::require_mutable_disjoint(
      {{&exact_values, "exact_values"}},
      {{&fatal_selector_status, "fatal_selector_status"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(exact_values.device());
  launch_prepare_exact_output_out(
      exact_values, fatal_selector_status, fatal_estimator_status, at::cuda::getCurrentCUDAStream());
}

void validate_exact_values_out(
    at::Tensor exact_values, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status) {
  require_cuda_contiguous(exact_values, at::kFloat, 1, "exact_values");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, 0, "fatal_estimator_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(exact_values, fatal_estimator_status, "fatal_estimator_status");
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_same_device(exact_values, active_count, "active_count");
  require_same_device(exact_values, fatal_selector_status, "fatal_selector_status");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}},
      {{&exact_values, "exact_values"}, {&active_count, "active_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(exact_values.device());
  launch_validate_exact_values_out(
      exact_values, active_count, fatal_selector_status, fatal_estimator_status, at::cuda::getCurrentCUDAStream());
}

void launch_host_estimator_count_gate_out(
    at::Tensor active, at::Tensor dormant, int64_t dimension, at::Tensor selector_status,
    at::Tensor estimator_status, at::Tensor gated_active, at::Tensor gated_dormant, cudaStream_t stream);

void host_estimator_count_gate_out(
    at::Tensor active, at::Tensor dormant, int64_t dimension, at::Tensor selector_status,
    at::Tensor estimator_status, at::Tensor gated_active, at::Tensor gated_dormant) {
  TORCH_CHECK(dimension > 0, "dimension must be positive");
  for (const auto& value : {active, dormant, gated_active, gated_dormant}) {
    require_cuda_contiguous(value, at::kLong, -1, "count");
    require_scalar(value, "count");
    require_same_device(active, value, "count");
  }
  for (const auto& value : {selector_status, estimator_status}) {
    require_cuda_contiguous(value, at::kInt, -1, "status");
    require_scalar(value, "status");
    require_same_device(active, value, "status");
  }
  cat::native_validation::require_mutable_disjoint(
      {{&selector_status, "selector_status"}, {&gated_active, "gated_active"},
       {&gated_dormant, "gated_dormant"}},
      {{&active, "active"}, {&dormant, "dormant"}, {&estimator_status, "estimator_status"}});
  const c10::cuda::CUDAGuard guard(active.device());
  launch_host_estimator_count_gate_out(active, dormant, dimension, selector_status,
      estimator_status, gated_active, gated_dormant, at::cuda::getCurrentCUDAStream());
}

void launch_warmup_range_update_out(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, cudaStream_t);
void launch_warmup_range_check_out(at::Tensor, at::Tensor, at::Tensor, at::Tensor, cudaStream_t);

void warmup_range_update_out(at::Tensor values, at::Tensor minimum, at::Tensor maximum,
                             at::Tensor selector_status, at::Tensor estimator_status) {
  require_cuda_contiguous(values, at::kFloat, 1, "values");
  require_cuda_contiguous(minimum, at::kDouble, 1, "minimum");
  require_cuda_contiguous(maximum, at::kDouble, 1, "maximum");
  require_cuda_contiguous(selector_status, at::kInt, -1, "selector_status");
  require_cuda_contiguous(estimator_status, at::kInt, -1, "estimator_status");
  require_scalar(selector_status, "selector_status");
  require_scalar(estimator_status, "estimator_status");
  require_same_device(values, minimum, "minimum");
  require_same_device(values, maximum, "maximum");
  require_same_device(values, selector_status, "selector_status");
  require_same_device(values, estimator_status, "estimator_status");
  require_no_overlap(selector_status, estimator_status, "selector_status", "estimator_status");
  TORCH_CHECK(values.numel() > 0 && minimum.numel() == values.numel() &&
              maximum.numel() == values.numel(), "warmup range shape mismatch");
  cat::native_validation::require_mutable_disjoint(
      {{&minimum, "minimum"}, {&maximum, "maximum"}},
      {{&values, "values"}, {&selector_status, "selector_status"}, {&estimator_status, "estimator_status"}});
  const c10::cuda::CUDAGuard guard(values.device());
  launch_warmup_range_update_out(values, minimum, maximum, selector_status, estimator_status, at::cuda::getCurrentCUDAStream());
}

void warmup_range_check_out(at::Tensor minimum, at::Tensor maximum, at::Tensor selector_status, at::Tensor estimator_status) {
  require_cuda_contiguous(minimum, at::kDouble, 1, "minimum");
  require_cuda_contiguous(maximum, at::kDouble, 1, "maximum");
  require_cuda_contiguous(selector_status, at::kInt, -1, "selector_status");
  require_cuda_contiguous(estimator_status, at::kInt, -1, "estimator_status");
  require_scalar(selector_status, "selector_status");
  require_scalar(estimator_status, "estimator_status");
  require_same_device(minimum, maximum, "maximum");
  require_same_device(minimum, selector_status, "selector_status");
  require_same_device(minimum, estimator_status, "estimator_status");
  TORCH_CHECK(minimum.numel() > 0 && minimum.numel() == maximum.numel(), "warmup range shape mismatch");
  cat::native_validation::require_mutable_disjoint(
      {{&selector_status, "selector_status"}}, {{&minimum, "minimum"}, {&maximum, "maximum"},
                                                {&estimator_status, "estimator_status"}});
  const c10::cuda::CUDAGuard guard(minimum.device());
  launch_warmup_range_check_out(minimum, maximum, selector_status, estimator_status, at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::linear

