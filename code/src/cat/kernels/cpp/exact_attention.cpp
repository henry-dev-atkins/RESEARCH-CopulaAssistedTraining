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

namespace cat::attention {

void launch_attention_head_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_ffn_block_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

namespace {

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;

void require_graph_operand(const at::Tensor& tensor, int64_t rank, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(
      tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kHalf,
      name, " must be FP32 or FP16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.dim() == rank, name, " has incorrect rank");
}

void validate_selected_graph_inputs(
    const at::Tensor& input, const at::Tensor& grad_output,
    const at::Tensor& active_indices, const at::Tensor& active_count,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start, int64_t out_features,
    int64_t in_features, bool has_bias, const at::Tensor& fatal_selector_status,
    const at::Tensor& fatal_estimator_status, const at::Tensor& values_out) {
  require_graph_operand(input, 2, "input");
  require_graph_operand(grad_output, 2, "grad_output");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(input.size(0) > 0, "batch size must be positive");
  TORCH_CHECK(input.size(1) == in_features, "input feature count mismatch");
  TORCH_CHECK(grad_output.size(1) == out_features, "grad_output feature count mismatch");
  TORCH_CHECK(weight_start >= 0, "weight_start must be nonnegative");
  TORCH_CHECK(in_features > 0 && out_features > 0, "linear dimensions must be positive");
  TORCH_CHECK(!has_bias || bias_start >= 0, "bias_start must be nonnegative when has_bias");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(), "values_out capacity is insufficient for active selection");
  const int64_t weight_size = cat::native_validation::checked_product({out_features, in_features});
  if (has_bias) {
    cat::native_validation::require_parameter_spans(coordinate_count,
        {{weight_start, weight_size}, {bias_start, out_features}});
  } else {
    cat::native_validation::require_parameter_spans(coordinate_count, {{weight_start, weight_size}});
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
  cat::native_validation::require_no_overlap(values_out, input, "values_out", "input");
  cat::native_validation::require_no_overlap(values_out, grad_output,
                                             "values_out", "grad_output");
  cat::native_validation::require_no_overlap(values_out, active_indices,
                                             "values_out", "active_indices");
  cat::native_validation::require_no_overlap(values_out, active_count,
                                             "values_out", "active_count");
  cat::native_validation::require_no_overlap(values_out, fatal_selector_status,
                                             "values_out", "fatal_selector_status");
  cat::native_validation::require_no_overlap(values_out, fatal_estimator_status,
                                             "values_out", "fatal_estimator_status");
}

}  // namespace

void attention_head_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  validate_selected_graph_inputs(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out);
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&active_indices, "active_indices"},
       {&active_count, "active_count"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_attention_head_backward_values_out(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void ffn_block_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  validate_selected_graph_inputs(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out);
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&active_indices, "active_indices"},
       {&active_count, "active_count"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_ffn_block_backward_values_out(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::attention

