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

namespace cat::convolution {

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

void launch_conv2d_all_active_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_conv2d_all_active_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace,
    cudaStream_t stream);
void launch_conv2d_selected_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace, cudaStream_t stream);

int64_t launch_conv2d_all_active_cudnn_filter_workspace_bytes(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream);

int64_t launch_conv2d_all_active_cudnn_filter_algorithm(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream);

void conv2d_all_active_selected_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(weight, at::kFloat, 4, "weight");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(weight.size(0) == grad_output.size(1), "weight/grad_output channel mismatch");
  TORCH_CHECK(weight.size(1) * groups == input.size(1), "weight/input channel mismatch");
  cat::native_validation::require_parameter_spans(
      coordinate_count, has_bias
          ? std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight.numel()}, {bias_start, weight.size(0)}}
          : std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight.numel()}});
  TORCH_CHECK(values_out.numel() >= coordinate_count,
              "values_out capacity is insufficient for the convolution coordinate domain");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, weight, "weight");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&weight, "weight"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_conv2d_all_active_backward_values(
      input, grad_output, weight, coordinate_count, weight_start, bias_start,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
      has_bias, fatal_selector_status, fatal_estimator_status, values_out, at::cuda::getCurrentCUDAStream());
}

void conv2d_all_active_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(weight, at::kFloat, 4, "weight");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  require_cuda_contiguous(workspace, at::kByte, 1, "workspace");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(weight.size(0) == grad_output.size(1), "weight/grad_output channel mismatch");
  TORCH_CHECK(weight.size(1) * groups == input.size(1), "weight/input channel mismatch");
  cat::native_validation::require_parameter_spans(
      coordinate_count, has_bias
          ? std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight.numel()}, {bias_start, weight.size(0)}}
          : std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight.numel()}});
  TORCH_CHECK(values_out.numel() >= coordinate_count,
              "values_out capacity is insufficient for the convolution coordinate domain");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, weight, "weight");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  require_same_device(input, workspace, "workspace");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&weight, "weight"},
       {&fatal_estimator_status, "fatal_estimator_status"}, {&workspace, "workspace"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_conv2d_all_active_cudnn_filter_gradient_values(
      input, grad_output, weight, coordinate_count, weight_start, bias_start,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
      has_bias, algorithm, fatal_selector_status, fatal_estimator_status, values_out, workspace,
      at::cuda::getCurrentCUDAStream());
}

void conv2d_selected_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(weight, at::kFloat, 4, "weight");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  require_cuda_contiguous(workspace, at::kByte, 1, "workspace");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(weight.size(0) == grad_output.size(1), "weight/grad_output channel mismatch");
  TORCH_CHECK(weight.size(1) * groups == input.size(1), "weight/input channel mismatch");
  cat::native_validation::require_parameter_spans(
      coordinate_count, has_bias
          ? std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight.numel()}, {bias_start, weight.size(0)}}
          : std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, weight.numel()}});
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, weight, "weight");
  require_same_device(input, active_indices, "active_indices");
  require_same_device(input, active_count, "active_count");
  require_same_device(input, values_out, "values_out");
  require_same_device(input, workspace, "workspace");
  const c10::cuda::CUDAGuard guard(input.device());
  launch_conv2d_selected_cudnn_filter_gradient_values(
      input, grad_output, weight, active_indices, active_count, coordinate_count, weight_start,
      bias_start, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
      has_bias, algorithm, fatal_selector_status, fatal_estimator_status, values_out, workspace,
      at::cuda::getCurrentCUDAStream());
}

int64_t conv2d_all_active_cudnn_filter_workspace_bytes(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, int64_t device_index) {
  TORCH_CHECK(batch > 0 && input_channels > 0 && input_h > 0 && input_w > 0 &&
                  output_channels > 0 && kernel_h > 0 && kernel_w > 0 &&
                  stride_h > 0 && stride_w > 0 && dilation_h > 0 && dilation_w > 0 &&
                  groups > 0,
              "cuDNN workspace dimensions must be positive");
  TORCH_CHECK(input_channels % groups == 0 && output_channels % groups == 0,
              "cuDNN workspace dimensions must divide channels by groups");
  const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device_index));
  return launch_conv2d_all_active_cudnn_filter_workspace_bytes(
      batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
      at::cuda::getCurrentCUDAStream());
}

int64_t conv2d_all_active_cudnn_filter_algorithm(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, int64_t device_index) {
  TORCH_CHECK(batch > 0 && input_channels > 0 && input_h > 0 && input_w > 0 &&
                  output_channels > 0 && kernel_h > 0 && kernel_w > 0 &&
                  stride_h > 0 && stride_w > 0 && dilation_h > 0 && dilation_w > 0 &&
                  groups > 0,
              "cuDNN algorithm dimensions must be positive");
  TORCH_CHECK(input_channels % groups == 0 && output_channels % groups == 0,
              "cuDNN algorithm dimensions must divide channels by groups");
  const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device_index));
  return launch_conv2d_all_active_cudnn_filter_algorithm(
      batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
      at::cuda::getCurrentCUDAStream());
}

void launch_conv2d_selected_output_channel_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_channels, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
    int64_t stride_w, int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_conv2d_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight, int64_t output_n, int64_t output_c,
    int64_t output_h, int64_t output_w, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output,
    cudaStream_t stream);
void launch_conv2d_selected_input_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor weight_selected,
    at::Tensor selected_channels, int64_t input_n, int64_t input_c,
    int64_t input_h, int64_t input_w, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, int64_t out_channels, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output,
    cudaStream_t stream);

void launch_conv_out_channel_ordinals_from_parameter_map_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor conv2_weight_starts,
    at::Tensor conv2_weight_stops, at::Tensor conv2_bias_starts, at::Tensor conv2_bias_stops,
    at::Tensor classifier_segment_starts, at::Tensor classifier_segment_stops,
    at::Tensor forced_span_starts, at::Tensor forced_span_stops, at::Tensor total_coordinate_bound,
    at::Tensor selected_channel_ordinals, at::Tensor selected_channel_count,
    at::Tensor fatal_selector_status, cudaStream_t stream);

namespace {

int64_t conv2d_output_dim(
    int64_t input_size, int64_t kernel_size, int64_t stride, int64_t padding,
    int64_t dilation) {
  const int64_t numerator =
      input_size + 2 * padding - dilation * (kernel_size - 1) - 1;
  TORCH_CHECK(numerator >= 0, "conv2d output spatial dimensions must be positive");
  return numerator / stride + 1;
}

}  // namespace

void conv2d_selected_output_channel_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_channels, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
    int64_t stride_w, int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(input.size(0) > 0, "batch size must be positive");
  TORCH_CHECK(out_channels > 0 && input.size(1) > 0, "channel counts must be positive");
  TORCH_CHECK(grad_output.size(1) == out_channels, "grad_output channel count mismatch");
  TORCH_CHECK(kernel_h > 0 && kernel_w > 0, "kernel dimensions must be positive");
  TORCH_CHECK(stride_h > 0 && stride_w > 0, "stride dimensions must be positive");
  TORCH_CHECK(dilation_h > 0 && dilation_w > 0, "dilation dimensions must be positive");
  TORCH_CHECK(padding_h >= 0 && padding_w >= 0, "padding dimensions must be nonnegative");
  TORCH_CHECK(input.size(2) > 0 && input.size(3) > 0, "input spatial dimensions must be positive");
  TORCH_CHECK(groups > 0, "groups must be positive");
  TORCH_CHECK(input.size(1) % groups == 0, "input channels must be divisible by groups");
  TORCH_CHECK(out_channels % groups == 0, "out_channels must be divisible by groups");
  const int64_t expected_output_h =
      conv2d_output_dim(input.size(2), kernel_h, stride_h, padding_h, dilation_h);
  const int64_t expected_output_w =
      conv2d_output_dim(input.size(3), kernel_w, stride_w, padding_w, dilation_w);
  TORCH_CHECK(
      grad_output.size(2) == expected_output_h && grad_output.size(3) == expected_output_w,
      "grad_output spatial shape mismatch for conv2d descriptor");
  TORCH_CHECK(weight_start >= 0, "weight_start must be nonnegative");
  TORCH_CHECK(!has_bias || bias_start >= 0, "bias_start must be nonnegative when has_bias");
  const int64_t weight_size = cat::native_validation::checked_product({out_channels, input.size(1) / groups, kernel_h, kernel_w});
  if (has_bias) {
  cat::native_validation::require_parameter_spans(coordinate_count,
      {{weight_start, weight_size}, {bias_start, out_channels}});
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
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&active_indices, "active_indices"},
       {&active_count, "active_count"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_conv2d_selected_output_channel_backward_values(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_channels, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
      dilation_h, dilation_w, groups, has_bias, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void conv2d_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight, int64_t output_n,
    int64_t output_c, int64_t output_h, int64_t output_w, int64_t stride_h,
    int64_t stride_w, int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor output) {
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(weight, at::kFloat, 4, "weight");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(output, at::kFloat, 4, "output");
  TORCH_CHECK(output_n > 0 && output_c > 0, "output batch and channel counts must be positive");
  TORCH_CHECK(output_h > 0 && output_w > 0, "output spatial dimensions must be positive");
  TORCH_CHECK(stride_h > 0 && stride_w > 0, "stride dimensions must be positive");
  TORCH_CHECK(dilation_h > 0 && dilation_w > 0, "dilation dimensions must be positive");
  TORCH_CHECK(padding_h >= 0 && padding_w >= 0, "padding dimensions must be nonnegative");
  TORCH_CHECK(groups > 0, "groups must be positive");
  TORCH_CHECK(output_c % groups == 0, "output channels must be divisible by groups");
  TORCH_CHECK(grad_output.size(1) % groups == 0, "grad_output channels must be divisible by groups");
  TORCH_CHECK(
      output.size(0) == output_n && output.size(1) == output_c &&
          output.size(2) == output_h && output.size(3) == output_w,
      "input_adjoint_out shape mismatch");
  TORCH_CHECK(weight.size(0) == grad_output.size(1), "weight output channel mismatch");
  TORCH_CHECK(weight.size(1) * groups == output_c, "weight grouped input channel mismatch");
  const int64_t expected_output_h =
      conv2d_output_dim(output_h, weight.size(2), stride_h, padding_h, dilation_h);
  const int64_t expected_output_w =
      conv2d_output_dim(output_w, weight.size(3), stride_w, padding_w, dilation_w);
  TORCH_CHECK(
      grad_output.size(0) == output_n && grad_output.size(2) == expected_output_h &&
          grad_output.size(3) == expected_output_w,
      "grad_output spatial shape mismatch for conv2d descriptor");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output, weight, "weight");
  require_same_device(grad_output, fatal_selector_status, "fatal_selector_status");
  require_same_device(grad_output, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output, output, "output");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&output, "output"}},
      {{&grad_output, "grad_output"}, {&weight, "weight"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(grad_output.device());
  launch_conv2d_input_adjoint_out(
      grad_output, weight, output_n, output_c, output_h, output_w, stride_h,
      stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
      fatal_selector_status, fatal_estimator_status, output, at::cuda::getCurrentCUDAStream());
}
void conv2d_selected_input_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor weight_selected,
    at::Tensor selected_channels, int64_t input_n, int64_t input_c,
    int64_t input_h, int64_t input_w, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, int64_t out_channels, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output) {
  require_cuda_contiguous(grad_output_selected, at::kFloat, 4, "grad_output_selected");
  require_cuda_contiguous(weight_selected, at::kFloat, 4, "weight_selected");
  require_cuda_contiguous(selected_channels, at::kLong, 1, "selected_channels");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(output, at::kFloat, 4, "output");
  TORCH_CHECK(groups == 1, "selected Conv2d input adjoint requires groups=1");
  TORCH_CHECK(out_channels > 0, "selected Conv2d output channel count must be positive");
  TORCH_CHECK(stride_h > 0 && stride_w > 0, "stride dimensions must be positive");
  TORCH_CHECK(dilation_h > 0 && dilation_w > 0, "dilation dimensions must be positive");
  TORCH_CHECK(padding_h >= 0 && padding_w >= 0, "padding dimensions must be nonnegative");
  TORCH_CHECK(input_n > 0 && input_c > 0 && input_h > 0 && input_w > 0,
              "selected Conv2d input shape must be positive");
  TORCH_CHECK(weight_selected.size(0) == selected_channels.numel(),
              "selected weight/channel count mismatch");
  TORCH_CHECK(weight_selected.size(1) > 0 && weight_selected.size(2) > 0 && weight_selected.size(3) > 0,
              "selected weight shape must be positive");
  TORCH_CHECK(grad_output_selected.size(0) == input_n &&
                  grad_output_selected.size(1) == selected_channels.numel(),
              "selected grad output shape mismatch");
  TORCH_CHECK(output.sizes().equals({input_n, input_c, input_h, input_w}),
              "selected input adjoint output shape mismatch");
  TORCH_CHECK(weight_selected.size(1) == input_c,
              "selected weight input channel count mismatch");
  const int64_t expected_h = conv2d_output_dim(input_h, weight_selected.size(2), stride_h, padding_h, dilation_h);
  const int64_t expected_w = conv2d_output_dim(input_w, weight_selected.size(3), stride_w, padding_w, dilation_w);
  TORCH_CHECK(grad_output_selected.size(2) == expected_h && grad_output_selected.size(3) == expected_w,
              "selected grad output spatial shape mismatch");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output_selected, weight_selected, "weight_selected");
  require_same_device(grad_output_selected, selected_channels, "selected_channels");
  require_same_device(grad_output_selected, fatal_selector_status, "fatal_selector_status");
  require_same_device(grad_output_selected, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output_selected, output, "output");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&output, "output"}},
      {{&grad_output_selected, "grad_output_selected"}, {&weight_selected, "weight_selected"},
       {&selected_channels, "selected_channels"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(grad_output_selected.device());
  launch_conv2d_selected_input_adjoint_out(
      grad_output_selected, weight_selected, selected_channels, input_n, input_c,
      input_h, input_w, stride_h, stride_w, padding_h, padding_w, dilation_h,
      dilation_w, groups, out_channels, fatal_selector_status, fatal_estimator_status, output, at::cuda::getCurrentCUDAStream());
}

void conv_out_channel_ordinals_from_parameter_map_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor conv2_weight_starts,
    at::Tensor conv2_weight_stops, at::Tensor conv2_bias_starts, at::Tensor conv2_bias_stops,
    at::Tensor classifier_segment_starts, at::Tensor classifier_segment_stops,
    at::Tensor forced_span_starts, at::Tensor forced_span_stops, at::Tensor total_coordinate_bound,
    at::Tensor selected_channel_ordinals, at::Tensor selected_channel_count,
    at::Tensor fatal_selector_status) {
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(conv2_weight_starts, at::kLong, 1, "conv2_weight_starts");
  require_cuda_contiguous(conv2_weight_stops, at::kLong, 1, "conv2_weight_stops");
  require_cuda_contiguous(conv2_bias_starts, at::kLong, 1, "conv2_bias_starts");
  require_cuda_contiguous(conv2_bias_stops, at::kLong, 1, "conv2_bias_stops");
  require_cuda_contiguous(classifier_segment_starts, at::kLong, 2, "classifier_segment_starts");
  require_cuda_contiguous(classifier_segment_stops, at::kLong, 2, "classifier_segment_stops");
  require_cuda_contiguous(forced_span_starts, at::kLong, 1, "forced_span_starts");
  require_cuda_contiguous(forced_span_stops, at::kLong, 1, "forced_span_stops");
  require_cuda_contiguous(total_coordinate_bound, at::kLong, -1, "total_coordinate_bound");
  require_cuda_contiguous(selected_channel_ordinals, at::kLong, 1, "selected_channel_ordinals");
  require_cuda_contiguous(selected_channel_count, at::kLong, -1, "selected_channel_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_scalar(active_count, "active_count");
  require_scalar(total_coordinate_bound, "total_coordinate_bound");
  require_scalar(selected_channel_count, "selected_channel_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  TORCH_CHECK(conv2_weight_starts.numel() == 32 && conv2_weight_stops.numel() == 32 &&
                  conv2_bias_starts.numel() == 32 && conv2_bias_stops.numel() == 32 &&
                  classifier_segment_starts.sizes() == at::IntArrayRef({32, 64}) &&
                  classifier_segment_stops.sizes() == at::IntArrayRef({32, 64}) &&
                  selected_channel_ordinals.numel() == 32,
              "ordinal producer metadata shape failed");
  TORCH_CHECK(forced_span_starts.numel() == forced_span_stops.numel(),
              "forced span metadata mismatch");
  const at::Tensor tensors[] = {active_count, conv2_weight_starts, conv2_weight_stops,
      conv2_bias_starts, conv2_bias_stops, classifier_segment_starts, classifier_segment_stops,
      forced_span_starts, forced_span_stops, total_coordinate_bound, selected_channel_ordinals,
      selected_channel_count, fatal_selector_status};
  const char* names[] = {"active_count", "conv2_weight_starts", "conv2_weight_stops",
      "conv2_bias_starts", "conv2_bias_stops", "classifier_segment_starts",
      "classifier_segment_stops", "forced_span_starts", "forced_span_stops",
      "total_coordinate_bound", "selected_channel_ordinals", "selected_channel_count",
      "fatal_selector_status"};
  for (size_t i = 0; i < std::size(tensors); ++i) require_same_device(active_indices, tensors[i], names[i]);
  cat::native_validation::require_mutable_disjoint(
      {{&selected_channel_ordinals, "selected_channel_ordinals"},
       {&selected_channel_count, "selected_channel_count"},
       {&fatal_selector_status, "fatal_selector_status"}},
      {{&active_indices, "active_indices"}, {&active_count, "active_count"},
       {&conv2_weight_starts, "conv2_weight_starts"}, {&conv2_weight_stops, "conv2_weight_stops"},
       {&conv2_bias_starts, "conv2_bias_starts"}, {&conv2_bias_stops, "conv2_bias_stops"},
       {&classifier_segment_starts, "classifier_segment_starts"},
       {&classifier_segment_stops, "classifier_segment_stops"},
       {&forced_span_starts, "forced_span_starts"}, {&forced_span_stops, "forced_span_stops"},
       {&total_coordinate_bound, "total_coordinate_bound"}});
  const c10::cuda::CUDAGuard guard(active_indices.device());
  launch_conv_out_channel_ordinals_from_parameter_map_out(
      active_indices, active_count, conv2_weight_starts, conv2_weight_stops,
      conv2_bias_starts, conv2_bias_stops, classifier_segment_starts, classifier_segment_stops,
      forced_span_starts, forced_span_stops, total_coordinate_bound,
      selected_channel_ordinals, selected_channel_count, fatal_selector_status,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::convolution

