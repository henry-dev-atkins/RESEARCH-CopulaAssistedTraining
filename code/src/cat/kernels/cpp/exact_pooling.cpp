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

namespace cat::pooling {

void launch_maxpool2d_adjoint_out(
    at::Tensor grad_output, at::Tensor indices, int64_t output_n,
    int64_t output_c, int64_t output_h, int64_t output_w, int64_t kernel_h,
    int64_t kernel_w, int64_t stride_h, int64_t stride_w, int64_t padding_h,
    int64_t padding_w, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output,
    cudaStream_t stream);

void launch_maxpool2d_selected_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor indices_selected,
    at::Tensor selected_channels, int64_t input_n, int64_t input_c,
    int64_t input_h, int64_t input_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output, cudaStream_t stream);

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

int64_t maxpool2d_output_dim(
    int64_t input_size, int64_t kernel_size, int64_t stride, int64_t padding) {
  const int64_t numerator = input_size + 2 * padding - kernel_size;
  TORCH_CHECK(numerator >= 0, "maxpool2d output spatial dimensions must be positive");
  return numerator / stride + 1;
}

void maxpool2d_adjoint_out(
    at::Tensor grad_output, at::Tensor indices, int64_t output_n,
    int64_t output_c, int64_t output_h, int64_t output_w, int64_t kernel_h,
    int64_t kernel_w, int64_t stride_h, int64_t stride_w, int64_t padding_h,
    int64_t padding_w, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output) {
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(indices, at::kLong, 4, "indices");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(output, at::kFloat, 4, "output");
  TORCH_CHECK(output_n > 0 && output_c > 0, "output batch and channel counts must be positive");
  TORCH_CHECK(output_h > 0 && output_w > 0, "output spatial dimensions must be positive");
  TORCH_CHECK(kernel_h > 0 && kernel_w > 0, "kernel dimensions must be positive");
  TORCH_CHECK(stride_h > 0 && stride_w > 0, "stride dimensions must be positive");
  TORCH_CHECK(padding_h >= 0 && padding_w >= 0, "padding dimensions must be nonnegative");
  TORCH_CHECK(grad_output.sizes().equals(indices.sizes()), "grad_output/indices shape mismatch");
  TORCH_CHECK(
      output.size(0) == output_n && output.size(1) == output_c &&
          output.size(2) == output_h && output.size(3) == output_w,
      "maxpool2d adjoint output shape mismatch");
  TORCH_CHECK(
      grad_output.size(0) == output_n && grad_output.size(1) == output_c,
      "grad_output batch/channel mismatch");
  const int64_t expected_grad_h =
      maxpool2d_output_dim(output_h, kernel_h, stride_h, padding_h);
  const int64_t expected_grad_w =
      maxpool2d_output_dim(output_w, kernel_w, stride_w, padding_w);
  TORCH_CHECK(
      grad_output.size(2) == expected_grad_h && grad_output.size(3) == expected_grad_w,
      "grad_output spatial shape mismatch for maxpool2d descriptor");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output, indices, "indices");
  require_same_device(grad_output, fatal_selector_status, "fatal_selector_status");
  require_same_device(grad_output, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output, output, "output");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&output, "output"}},
      {{&grad_output, "grad_output"}, {&indices, "indices"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(grad_output.device());
  launch_maxpool2d_adjoint_out(
      grad_output, indices, output_n, output_c, output_h, output_w, kernel_h,
      kernel_w, stride_h, stride_w, padding_h, padding_w, fatal_selector_status,
      fatal_estimator_status, output, at::cuda::getCurrentCUDAStream());
}

void maxpool2d_selected_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor indices_selected,
    at::Tensor selected_channels, int64_t input_n, int64_t input_c,
    int64_t input_h, int64_t input_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output) {
  require_cuda_contiguous(grad_output_selected, at::kFloat, 4, "grad_output_selected");
  require_cuda_contiguous(indices_selected, at::kLong, 4, "indices_selected");
  require_cuda_contiguous(selected_channels, at::kLong, 1, "selected_channels");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(output, at::kFloat, 4, "output");
  TORCH_CHECK(input_n > 0 && input_c > 0 && input_h > 0 && input_w > 0,
              "selected MaxPool2d input shape must be positive");
  TORCH_CHECK(kernel_h > 0 && kernel_w > 0, "kernel dimensions must be positive");
  TORCH_CHECK(stride_h > 0 && stride_w > 0, "stride dimensions must be positive");
  TORCH_CHECK(padding_h >= 0 && padding_w >= 0, "padding dimensions must be nonnegative");
  TORCH_CHECK(
                  grad_output_selected.size(1) == selected_channels.numel(),
              "selected channel count mismatch");
  TORCH_CHECK(grad_output_selected.sizes().equals(indices_selected.sizes()),
              "selected grad output/index shape mismatch");
  TORCH_CHECK(output.sizes().equals({input_n, input_c, input_h, input_w}),
              "selected MaxPool2d output shape mismatch");
  const int64_t expected_h = maxpool2d_output_dim(input_h, kernel_h, stride_h, padding_h);
  const int64_t expected_w = maxpool2d_output_dim(input_w, kernel_w, stride_w, padding_w);
  TORCH_CHECK(grad_output_selected.size(0) == input_n &&
                  grad_output_selected.size(2) == expected_h &&
                  grad_output_selected.size(3) == expected_w,
              "selected MaxPool2d gradient spatial shape mismatch");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output_selected, indices_selected, "indices_selected");
  require_same_device(grad_output_selected, selected_channels, "selected_channels");
  require_same_device(grad_output_selected, fatal_selector_status, "fatal_selector_status");
  require_same_device(grad_output_selected, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(grad_output_selected, output, "output");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&output, "output"}},
      {{&grad_output_selected, "grad_output_selected"}, {&indices_selected, "indices_selected"},
       {&selected_channels, "selected_channels"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(grad_output_selected.device());
  launch_maxpool2d_selected_adjoint_out(
      grad_output_selected, indices_selected, selected_channels, input_n, input_c,
      input_h, input_w, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
      fatal_selector_status, fatal_estimator_status, output, at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::pooling

