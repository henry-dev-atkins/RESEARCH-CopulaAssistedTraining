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

// Residual identity-block dispatcher validation and CUDA launch glue.

namespace cat::residual {

void launch_residual_forward(
    at::Tensor input, at::Tensor active_mask, int64_t site_ordinal,
    at::Tensor element_count, at::Tensor conv1_weight, at::Tensor bn1_weight,
    at::Tensor bn1_bias, at::Tensor bn1_running_mean, at::Tensor bn1_running_var,
    at::Tensor conv2_weight, at::Tensor bn2_weight, at::Tensor bn2_bias,
    at::Tensor bn2_running_mean, at::Tensor bn2_running_var, double bn_eps,
    double bn_momentum, at::Tensor output, at::Tensor conv1_state,
    at::Tensor bn1_state, at::Tensor relu1_state, at::Tensor conv2_state,
    at::Tensor bn2_state, at::Tensor add_state, at::Tensor bn1_batch_stats,
    at::Tensor bn2_batch_stats, at::Tensor fatal_status, cudaStream_t stream);

void launch_residual_backward(
    at::Tensor grad_output, at::Tensor input, at::Tensor active_mask,
    int64_t site_ordinal, at::Tensor element_count, at::Tensor conv1_weight,
    at::Tensor conv2_weight, at::Tensor bn1_weight, at::Tensor bn2_weight,
    at::Tensor conv1_state, at::Tensor bn1_state, at::Tensor relu1_state,
    at::Tensor conv2_state, at::Tensor bn2_state, at::Tensor add_state,
    at::Tensor bn1_batch_stats, at::Tensor bn2_batch_stats,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t conv1_weight_start,
    int64_t conv2_weight_start, int64_t bn1_weight_start, int64_t bn1_bias_start,
    int64_t bn2_weight_start, int64_t bn2_bias_start, at::Tensor backward_workspace,
    at::Tensor reduction_workspace, at::Tensor input_grad,
    at::Tensor values_out, at::Tensor fatal_status, at::Tensor fatal_estimator_status, cudaStream_t stream);

namespace {

void require_residual_tensor(const at::Tensor& tensor, at::ScalarType dtype,
                             int64_t rank, const char* name) {
  TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous(), name,
              " must be a contiguous CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has incorrect dtype");
  TORCH_CHECK(tensor.dim() == rank, name, " has incorrect rank");
}

void require_residual_device(const at::Tensor& reference, const at::Tensor& tensor,
                             const char* name) {
  TORCH_CHECK(reference.device() == tensor.device(), name,
              " must share the input CUDA device");
}

}  // namespace

void residual_block_forward_out(
    at::Tensor input, at::Tensor active_mask, int64_t site_ordinal,
    at::Tensor element_count, at::Tensor conv1_weight, at::Tensor bn1_weight,
    at::Tensor bn1_bias, at::Tensor bn1_running_mean, at::Tensor bn1_running_var,
    at::Tensor conv2_weight, at::Tensor bn2_weight, at::Tensor bn2_bias,
    at::Tensor bn2_running_mean, at::Tensor bn2_running_var, double bn_eps,
    double bn_momentum, at::Tensor output, at::Tensor conv1_state,
    at::Tensor bn1_state, at::Tensor relu1_state, at::Tensor conv2_state,
    at::Tensor bn2_state, at::Tensor add_state, at::Tensor bn1_batch_stats,
    at::Tensor bn2_batch_stats, at::Tensor fatal_status) {
  require_residual_tensor(input, at::kFloat, 4, "input");
  require_residual_tensor(active_mask, at::kFloat, 1, "active_mask");
  require_residual_tensor(element_count, at::kLong, 0, "element_count");
  require_residual_tensor(fatal_status, at::kInt, 0, "fatal_status");
  require_residual_tensor(conv1_weight, at::kFloat, 4, "conv1_weight");
  require_residual_tensor(conv2_weight, at::kFloat, 4, "conv2_weight");
  for (const auto* tensor : {&output, &conv1_state, &bn1_state, &relu1_state,
                             &conv2_state, &bn2_state, &add_state}) {
    require_residual_tensor(*tensor, at::kFloat, 4, "residual activation");
  }
  require_residual_tensor(bn1_batch_stats, at::kFloat, 1, "bn1_batch_stats");
  require_residual_tensor(bn2_batch_stats, at::kFloat, 1, "bn2_batch_stats");
  TORCH_CHECK(active_mask.numel() == 5 && site_ordinal >= 0 && site_ordinal < 5,
              "residual site mask must contain five sites");
  TORCH_CHECK(element_count.numel() == 1 && fatal_status.numel() == 1,
              "residual scalar buffers must contain one value");
  TORCH_CHECK(conv1_weight.size(2) == 3 && conv1_weight.size(3) == 3 &&
                  conv2_weight.size(2) == 3 && conv2_weight.size(3) == 3 &&
                  conv1_weight.size(0) == conv2_weight.size(1) &&
                  conv2_weight.size(0) == input.size(1),
              "residual identity block requires stride-one 3x3 equal-channel convolutions");
  for (const auto* tensor : {&bn1_weight, &bn1_bias, &bn1_running_mean, &bn1_running_var,
                             &bn2_weight, &bn2_bias, &bn2_running_mean, &bn2_running_var}) {
    require_residual_tensor(*tensor, at::kFloat, 1, "residual BatchNorm tensor");
  }
  TORCH_CHECK(bn1_weight.numel() == conv1_weight.size(0) &&
                  bn1_bias.numel() == bn1_weight.numel() &&
                  bn1_running_mean.numel() == bn1_weight.numel() &&
                  bn1_running_var.numel() == bn1_weight.numel() &&
                  bn2_weight.numel() == conv2_weight.size(0) &&
                  bn2_bias.numel() == bn2_weight.numel() &&
                  bn2_running_mean.numel() == bn2_weight.numel() &&
                  bn2_running_var.numel() == bn2_weight.numel(),
              "residual BatchNorm geometry mismatch");
  TORCH_CHECK(conv1_weight.dim() == 4 && conv2_weight.dim() == 4,
              "residual convolution weights must be rank four");
  TORCH_CHECK(input.size(1) == conv1_weight.size(1) &&
                  input.size(1) == conv1_weight.size(0) &&
                  conv1_weight.size(0) == conv2_weight.size(1) &&
                  conv2_weight.size(0) == bn2_weight.numel(),
              "residual convolution geometry mismatch");
  TORCH_CHECK(output.sizes() == input.sizes() && conv1_state.sizes() == input.sizes(),
              "residual input-state geometry mismatch");
  TORCH_CHECK(conv2_state.sizes() == input.sizes() && bn1_state.sizes() == input.sizes() &&
                  relu1_state.sizes() == input.sizes() && bn2_state.sizes() == input.sizes() &&
                  add_state.sizes() == input.sizes(),
              "residual state geometry mismatch");
  TORCH_CHECK(active_mask.scalar_type() == at::kFloat &&
                  bn_eps > 0.0 && bn_momentum >= 0.0 && bn_momentum <= 1.0,
              "invalid residual mask or BatchNorm settings");
  TORCH_CHECK(bn1_batch_stats.numel() >= 2 * bn1_weight.numel() &&
                  bn2_batch_stats.numel() >= 2 * bn2_weight.numel(),
              "residual batch-stat buffer is too small");
  const at::Tensor* tensors[] = {
      &conv1_weight, &bn1_weight, &bn1_bias, &bn1_running_mean, &bn1_running_var,
      &conv2_weight, &bn2_weight, &bn2_bias, &bn2_running_mean, &bn2_running_var,
      &output, &conv1_state, &bn1_state, &relu1_state, &conv2_state, &bn2_state,
      &add_state, &bn1_batch_stats, &bn2_batch_stats, &fatal_status};
  for (const auto* tensor : tensors) require_residual_device(input, *tensor, "residual tensor");
  cat::native_validation::require_mutable_disjoint(
      {{&bn1_running_mean, "bn1_running_mean"}, {&bn1_running_var, "bn1_running_var"},
       {&bn2_running_mean, "bn2_running_mean"}, {&bn2_running_var, "bn2_running_var"},
       {&output, "output"}, {&conv1_state, "conv1_state"}, {&bn1_state, "bn1_state"},
       {&relu1_state, "relu1_state"}, {&conv2_state, "conv2_state"}, {&bn2_state, "bn2_state"},
       {&add_state, "add_state"}, {&bn1_batch_stats, "bn1_batch_stats"},
       {&bn2_batch_stats, "bn2_batch_stats"}, {&fatal_status, "fatal_status"}},
      {{&input, "input"}, {&active_mask, "active_mask"}, {&element_count, "element_count"},
       {&conv1_weight, "conv1_weight"}, {&bn1_weight, "bn1_weight"}, {&bn1_bias, "bn1_bias"},
       {&conv2_weight, "conv2_weight"}, {&bn2_weight, "bn2_weight"}, {&bn2_bias, "bn2_bias"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_residual_forward(input, active_mask, site_ordinal, element_count,
                          conv1_weight, bn1_weight, bn1_bias, bn1_running_mean,
                          bn1_running_var, conv2_weight, bn2_weight, bn2_bias,
                          bn2_running_mean, bn2_running_var, bn_eps, bn_momentum,
                          output, conv1_state, bn1_state, relu1_state, conv2_state,
                          bn2_state, add_state, bn1_batch_stats, bn2_batch_stats,
                          fatal_status, at::cuda::getCurrentCUDAStream());
}

// Execute one selected identity block inside the CAT-owned native dispatcher.
// The caller omits dormant blocks before dispatch, so this is not a dense fallback.
void residual_block_forward_active_out(
    at::Tensor input, at::Tensor active_mask, int64_t site_ordinal,
    at::Tensor element_count, at::Tensor conv1_weight, at::Tensor bn1_weight,
    at::Tensor bn1_bias, at::Tensor bn1_running_mean, at::Tensor bn1_running_var,
    at::Tensor conv2_weight, at::Tensor bn2_weight, at::Tensor bn2_bias,
    at::Tensor bn2_running_mean, at::Tensor bn2_running_var, double bn_eps,
    double bn_momentum, at::Tensor output, at::Tensor conv1_state,
    at::Tensor bn1_state, at::Tensor relu1_state, at::Tensor conv2_state,
    at::Tensor bn2_state, at::Tensor add_state, at::Tensor bn1_batch_stats,
    at::Tensor bn2_batch_stats, at::Tensor fatal_status) {
  require_residual_tensor(input, at::kFloat, 4, "input");
  require_residual_tensor(active_mask, at::kFloat, 1, "active_mask");
  require_residual_tensor(element_count, at::kLong, 0, "element_count");
  require_residual_tensor(fatal_status, at::kInt, 0, "fatal_status");
  TORCH_CHECK(active_mask.numel() == 5 && site_ordinal >= 0 && site_ordinal < 5,
              "residual site mask must contain five sites");
  TORCH_CHECK(element_count.numel() == 1 && fatal_status.numel() == 1,
              "residual scalar buffers must contain one value");
  TORCH_CHECK(bn_eps > 0.0 && bn_momentum >= 0.0 && bn_momentum <= 1.0,
              "invalid residual BatchNorm settings");
  for (const auto* tensor : {&conv1_weight, &conv2_weight}) {
    require_residual_tensor(*tensor, at::kFloat, 4, "residual convolution weight");
  }
  for (const auto* tensor : {&bn1_weight, &bn1_bias, &bn1_running_mean, &bn1_running_var,
                             &bn2_weight, &bn2_bias, &bn2_running_mean, &bn2_running_var}) {
    require_residual_tensor(*tensor, at::kFloat, 1, "residual BatchNorm tensor");
  }
  for (const auto* tensor : {&output, &conv1_state, &bn1_state, &relu1_state,
                             &conv2_state, &bn2_state, &add_state}) {
    require_residual_tensor(*tensor, at::kFloat, 4, "residual activation");
  }
  require_residual_tensor(bn1_batch_stats, at::kFloat, 1, "bn1_batch_stats");
  require_residual_tensor(bn2_batch_stats, at::kFloat, 1, "bn2_batch_stats");
  TORCH_CHECK(input.size(1) == conv1_weight.size(1) &&
                  conv1_weight.size(0) == conv1_weight.size(1) &&
                  conv1_weight.size(2) == 3 && conv1_weight.size(3) == 3 &&
                  conv2_weight.size(2) == 3 && conv2_weight.size(3) == 3 &&
                  conv2_weight.sizes() == conv1_weight.sizes() &&
                  output.sizes() == input.sizes(),
              "residual active forward geometry mismatch");
  TORCH_CHECK(bn1_weight.numel() == conv1_weight.size(0) &&
                  bn1_bias.numel() == bn1_weight.numel() &&
                  bn1_running_mean.numel() == bn1_weight.numel() &&
                  bn1_running_var.numel() == bn1_weight.numel() &&
                  bn2_weight.numel() == conv2_weight.size(0) &&
                  bn2_bias.numel() == bn2_weight.numel() &&
                  bn2_running_mean.numel() == bn2_weight.numel() &&
                  bn2_running_var.numel() == bn2_weight.numel() &&
                  bn1_batch_stats.numel() >= 2 * bn1_weight.numel() &&
                  bn2_batch_stats.numel() >= 2 * bn2_weight.numel(),
              "residual active BatchNorm geometry mismatch");
  for (const auto* tensor : {&conv1_state, &bn1_state, &relu1_state, &conv2_state,
                             &bn2_state, &add_state}) {
    TORCH_CHECK(tensor->sizes() == input.sizes(), "residual active state geometry mismatch");
  }
  for (const auto* tensor : {&conv1_weight, &bn1_weight, &bn1_bias, &bn1_running_mean,
                             &bn1_running_var, &conv2_weight, &bn2_weight, &bn2_bias,
                             &bn2_running_mean, &bn2_running_var, &output, &conv1_state,
                             &bn1_state, &relu1_state, &conv2_state, &bn2_state, &add_state,
                             &bn1_batch_stats, &bn2_batch_stats, &fatal_status}) {
    require_residual_device(input, *tensor, "residual tensor");
  }
  cat::native_validation::require_mutable_disjoint(
      {{&bn1_running_mean, "bn1_running_mean"}, {&bn1_running_var, "bn1_running_var"},
       {&bn2_running_mean, "bn2_running_mean"}, {&bn2_running_var, "bn2_running_var"},
       {&output, "output"}, {&conv1_state, "conv1_state"}, {&bn1_state, "bn1_state"},
       {&relu1_state, "relu1_state"}, {&conv2_state, "conv2_state"}, {&bn2_state, "bn2_state"},
       {&add_state, "add_state"}, {&bn1_batch_stats, "bn1_batch_stats"},
       {&bn2_batch_stats, "bn2_batch_stats"}, {&fatal_status, "fatal_status"}},
      {{&input, "input"}, {&active_mask, "active_mask"}, {&element_count, "element_count"},
       {&conv1_weight, "conv1_weight"}, {&bn1_weight, "bn1_weight"}, {&bn1_bias, "bn1_bias"},
       {&conv2_weight, "conv2_weight"}, {&bn2_weight, "bn2_weight"}, {&bn2_bias, "bn2_bias"}});
  const c10::cuda::CUDAGuard guard(input.device());
  const auto conv_options = std::vector<int64_t>{1, 1};
  const auto padding = std::vector<int64_t>{1, 1};
  const auto dilation = std::vector<int64_t>{1, 1};
  conv1_state.copy_(at::convolution(input, conv1_weight, std::nullopt,
                                    conv_options, padding, dilation, false,
                                    {0, 0}, 1));
  auto bn1 = at::cudnn_batch_norm(
      conv1_state, bn1_weight, std::optional<at::Tensor>(bn1_bias),
      std::optional<at::Tensor>(bn1_running_mean), std::optional<at::Tensor>(bn1_running_var),
      true, bn_momentum, bn_eps);
  bn1_state.copy_(std::get<0>(bn1));
  bn1_batch_stats.narrow(0, 0, bn1_weight.numel()).copy_(std::get<1>(bn1));
  bn1_batch_stats.narrow(0, bn1_weight.numel(), bn1_weight.numel()).copy_(std::get<2>(bn1));
  relu1_state.copy_(at::relu(bn1_state));
  conv2_state.copy_(at::convolution(relu1_state, conv2_weight, std::nullopt,
                                    conv_options, padding, dilation, false,
                                    {0, 0}, 1));
  auto bn2 = at::cudnn_batch_norm(
      conv2_state, bn2_weight, std::optional<at::Tensor>(bn2_bias),
      std::optional<at::Tensor>(bn2_running_mean), std::optional<at::Tensor>(bn2_running_var),
      true, bn_momentum, bn_eps);
  bn2_state.copy_(std::get<0>(bn2));
  bn2_batch_stats.narrow(0, 0, bn2_weight.numel()).copy_(std::get<1>(bn2));
  bn2_batch_stats.narrow(0, bn2_weight.numel(), bn2_weight.numel()).copy_(std::get<2>(bn2));
  add_state.copy_(bn2_state + input);
  output.copy_(at::relu(add_state));
}

void residual_block_backward_values_out(
    at::Tensor grad_output, at::Tensor input, at::Tensor active_mask,
    int64_t site_ordinal, at::Tensor element_count, at::Tensor conv1_weight,
    at::Tensor conv2_weight, at::Tensor bn1_weight, at::Tensor bn2_weight,
    at::Tensor conv1_state, at::Tensor bn1_state, at::Tensor relu1_state,
    at::Tensor conv2_state, at::Tensor bn2_state, at::Tensor add_state,
    at::Tensor bn1_batch_stats, at::Tensor bn2_batch_stats,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t conv1_weight_start,
    int64_t conv2_weight_start, int64_t bn1_weight_start, int64_t bn1_bias_start,
    int64_t bn2_weight_start, int64_t bn2_bias_start, at::Tensor backward_workspace,
    at::Tensor reduction_workspace, at::Tensor input_grad,
    at::Tensor values_out, at::Tensor fatal_status, at::Tensor fatal_estimator_status) {
  require_residual_tensor(grad_output, at::kFloat, 4, "grad_output");
  require_residual_tensor(input, at::kFloat, 4, "input");
  require_residual_tensor(active_mask, at::kFloat, 1, "active_mask");
  require_residual_tensor(element_count, at::kLong, 0, "element_count");
  require_residual_tensor(active_indices, at::kLong, 1, "active_indices");
  require_residual_tensor(active_count, at::kLong, 0, "active_count");
  require_residual_tensor(values_out, at::kFloat, 1, "values_out");
  require_residual_tensor(input_grad, at::kFloat, 4, "input_grad");
  require_residual_tensor(backward_workspace, at::kFloat, 1, "backward_workspace");
  require_residual_tensor(reduction_workspace, at::kDouble, 1, "reduction_workspace");
  require_residual_tensor(fatal_status, at::kInt, 0, "fatal_status");
  require_residual_tensor(fatal_estimator_status, at::kInt, 0, "fatal_estimator_status");
  TORCH_CHECK(active_count.numel() == 1, "active_count must be scalar");
  TORCH_CHECK(input.numel() > 0 && backward_workspace.numel() % 2 == 0 &&
                  backward_workspace.numel() / 2 >= input.numel(),
              "backward_workspace requires two full activation capacity slices");
  TORCH_CHECK(reduction_workspace.numel() == 4 * input.size(1),
              "reduction_workspace must contain four values per channel");
  require_residual_tensor(conv1_weight, at::kFloat, 4, "conv1_weight");
  require_residual_tensor(conv2_weight, at::kFloat, 4, "conv2_weight");
  require_residual_tensor(bn1_weight, at::kFloat, 1, "bn1_weight");
  require_residual_tensor(bn2_weight, at::kFloat, 1, "bn2_weight");
  require_residual_tensor(bn1_batch_stats, at::kFloat, 1, "bn1_batch_stats");
  require_residual_tensor(bn2_batch_stats, at::kFloat, 1, "bn2_batch_stats");
  for (const auto* tensor : {&conv1_state, &bn1_state, &relu1_state,
                             &conv2_state, &bn2_state, &add_state}) {
    require_residual_tensor(*tensor, at::kFloat, 4, "residual activation");
    TORCH_CHECK(tensor->sizes() == input.sizes(), "residual state geometry mismatch");
  }
  TORCH_CHECK(bn1_weight.numel() == conv1_weight.size(0) &&
                  bn2_weight.numel() == conv2_weight.size(0) &&
                  bn1_batch_stats.numel() >= 2 * bn1_weight.numel() &&
                  bn2_batch_stats.numel() >= 2 * bn2_weight.numel(),
              "residual BatchNorm geometry mismatch");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  for (const auto* tensor : {&grad_output, &active_mask, &element_count, &conv1_weight,
                             &conv2_weight, &bn1_weight, &bn2_weight, &conv1_state,
                             &bn1_state, &relu1_state, &conv2_state, &bn2_state,
                             &add_state, &bn1_batch_stats, &bn2_batch_stats,
                             &active_indices, &active_count, &input_grad, &values_out,
                             &fatal_status, &fatal_estimator_status, &backward_workspace, &reduction_workspace}) {
    require_residual_device(input, *tensor, "residual tensor");
  }
  TORCH_CHECK(active_mask.numel() == 5 && site_ordinal >= 0 && site_ordinal < 5,
              "residual site mask must contain five sites");
  TORCH_CHECK(conv1_weight.dim() == 4 && conv2_weight.dim() == 4 &&
                  input.sizes() == grad_output.sizes() &&
                  input_grad.sizes() == input.sizes(),
              "residual backward geometry mismatch");
  TORCH_CHECK(element_count.numel() == 1 && fatal_status.numel() == 1 &&
                  active_count.numel() == 1 && conv1_weight.size(2) == 3 &&
                  conv1_weight.size(1) == input.size(1) &&
                  conv1_weight.size(0) == input.size(1) &&
                  conv1_weight.size(3) == 3 && conv2_weight.size(2) == 3 &&
                  conv2_weight.size(3) == 3 && conv1_weight.size(0) == conv2_weight.size(1) &&
                  conv2_weight.size(0) == input.size(1),
              "residual backward requires the fixed identity-block geometry");
  TORCH_CHECK(conv1_weight_start >= 0 && conv2_weight_start >= 0 &&
                  bn1_weight_start >= 0 && bn1_bias_start >= 0 &&
                  bn2_weight_start >= 0 && bn2_bias_start >= 0,
              "residual coordinate starts must be nonnegative");
  cat::native_validation::require_parameter_spans(coordinate_count,
      {{conv1_weight_start, conv1_weight.numel()}, {conv2_weight_start, conv2_weight.numel()},
       {bn1_weight_start, bn1_weight.numel()}, {bn1_bias_start, bn1_weight.numel()},
       {bn2_weight_start, bn2_weight.numel()}, {bn2_bias_start, bn2_weight.numel()}});
  cat::native_validation::require_mutable_disjoint(
      {{&input_grad, "input_grad"}, {&values_out, "values_out"}, {&fatal_status, "fatal_selector_status"},
       {&backward_workspace, "backward_workspace"}, {&reduction_workspace, "reduction_workspace"}},
      {{&grad_output, "grad_output"}, {&input, "input"}, {&active_mask, "active_mask"},
       {&element_count, "element_count"}, {&conv1_weight, "conv1_weight"},
       {&conv2_weight, "conv2_weight"}, {&bn1_weight, "bn1_weight"}, {&bn2_weight, "bn2_weight"},
       {&conv1_state, "conv1_state"}, {&bn1_state, "bn1_state"}, {&relu1_state, "relu1_state"},
       {&conv2_state, "conv2_state"}, {&bn2_state, "bn2_state"}, {&add_state, "add_state"},
       {&bn1_batch_stats, "bn1_batch_stats"}, {&bn2_batch_stats, "bn2_batch_stats"},
       {&active_indices, "active_indices"}, {&active_count, "active_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_residual_backward(
      grad_output, input, active_mask, site_ordinal, element_count, conv1_weight,
      conv2_weight, bn1_weight, bn2_weight, conv1_state, bn1_state, relu1_state,
      conv2_state, bn2_state, add_state, bn1_batch_stats, bn2_batch_stats,
      active_indices, active_count, coordinate_count, conv1_weight_start, conv2_weight_start,
      bn1_weight_start, bn1_bias_start, bn2_weight_start, bn2_bias_start,
      backward_workspace, reduction_workspace, input_grad, values_out, fatal_status, fatal_estimator_status,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::residual
