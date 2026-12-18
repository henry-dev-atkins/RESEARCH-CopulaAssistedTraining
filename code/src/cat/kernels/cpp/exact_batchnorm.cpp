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

namespace cat::batchnorm {

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;

at::Tensor batchnorm2d_all_active_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    at::Tensor save_mean, at::Tensor save_invstd, at::Tensor reserve,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t channels, double epsilon, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status,
    at::Tensor values_out) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(weight, at::kFloat, 1, "weight");
  require_cuda_contiguous(save_mean, at::kFloat, 1, "save_mean");
  require_cuda_contiguous(save_invstd, at::kFloat, 1, "save_invstd");
  require_cuda_contiguous(reserve, at::kByte, 1, "reserve");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(input.sizes() == grad_output.sizes(), "input/grad_output shape mismatch");
  TORCH_CHECK(input.size(1) == channels && weight.numel() == channels,
              "BatchNorm channel count mismatch");
  TORCH_CHECK(save_mean.numel() == channels && save_invstd.numel() == channels,
              "BatchNorm saved-statistic size mismatch");
  cat::native_validation::require_parameter_spans(
      coordinate_count, {{weight_start, channels}, {bias_start, channels}});
  TORCH_CHECK(values_out.numel() >= coordinate_count,
              "values_out capacity is insufficient for the BatchNorm coordinate domain");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, weight, "weight");
  require_same_device(input, save_mean, "save_mean");
  require_same_device(input, save_invstd, "save_invstd");
  require_same_device(input, reserve, "reserve");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&weight, "weight"},
       {&save_mean, "save_mean"}, {&save_invstd, "save_invstd"}, {&reserve, "reserve"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  at::Tensor input_gradient = at::empty_like(input);
  at::Tensor weight_gradient = at::empty({channels}, input.options());
  at::Tensor bias_gradient = at::empty({channels}, input.options());
  at::cudnn_batch_norm_backward_out(
      input_gradient, weight_gradient, bias_gradient,
      input, grad_output, weight, std::nullopt, std::nullopt,
      save_mean, save_invstd, epsilon, reserve);
  cat::exact_publish::launch_guarded_pair(
      weight_gradient, bias_gradient, weight_start, bias_start,
      fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
  return input_gradient;
}

void launch_batchnorm2d_input_adjoint_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor mean,
    at::Tensor invstd, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor output, cudaStream_t stream);

void batchnorm2d_input_adjoint_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor mean,
    at::Tensor invstd, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor output) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(weight, at::kFloat, 1, "weight");
  require_cuda_contiguous(mean, at::kFloat, 1, "mean");
  require_cuda_contiguous(invstd, at::kFloat, 1, "invstd");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(output, at::kFloat, 4, "output");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(input.numel() > 0 && input.sizes() == grad_output.sizes() &&
              input.sizes() == output.sizes(), "BatchNorm adjoint shape mismatch");
  TORCH_CHECK(weight.numel() == input.size(1) && mean.numel() == input.size(1) &&
              invstd.numel() == input.size(1), "BatchNorm adjoint channel mismatch");
  for (const auto* tensor : {&grad_output, &weight, &mean, &invstd, &fatal_selector_status,
                             &fatal_estimator_status, &output}) {
    require_same_device(input, *tensor, "BatchNorm adjoint operand");
  }
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&output, "output"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&weight, "weight"},
       {&mean, "mean"}, {&invstd, "invstd"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_batchnorm2d_input_adjoint_out(input, grad_output, weight, mean, invstd,
      fatal_selector_status, fatal_estimator_status, output, at::cuda::getCurrentCUDAStream());
}

void launch_batchnorm2d_selected_affine_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor mean, at::Tensor invstd,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t weight_start,
    int64_t bias_start, int64_t channels, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void batchnorm2d_selected_affine_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor mean, at::Tensor invstd,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t weight_start,
    int64_t bias_start, int64_t channels, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_cuda_contiguous(input, at::kFloat, 4, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 4, "grad_output");
  require_cuda_contiguous(mean, at::kFloat, 1, "mean");
  require_cuda_contiguous(invstd, at::kFloat, 1, "invstd");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  TORCH_CHECK(
      input.sizes().equals(grad_output.sizes()),
      "input/grad_output shape mismatch");
  TORCH_CHECK(input.size(0) > 0, "batch size must be positive");
  TORCH_CHECK(channels > 0, "channels must be positive");
  TORCH_CHECK(input.size(1) == channels && mean.numel() == channels && invstd.numel() == channels,
              "channel count mismatch");
  TORCH_CHECK(weight_start >= 0, "weight_start must be nonnegative");
  TORCH_CHECK(bias_start >= 0, "bias_start must be nonnegative");
  const int64_t weight_size = channels;
  cat::native_validation::require_parameter_spans(coordinate_count,
      {{weight_start, weight_size}, {bias_start, channels}});
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, mean, "mean");
  require_same_device(input, invstd, "invstd");
  require_same_device(input, active_indices, "active_indices");
  require_same_device(input, active_count, "active_count");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&mean, "mean"}, {&invstd, "invstd"},
       {&active_indices, "active_indices"}, {&active_count, "active_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_batchnorm2d_selected_affine_backward_values(
      input, grad_output, mean, invstd, active_indices, active_count, coordinate_count, weight_start,
      bias_start, channels, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::batchnorm

