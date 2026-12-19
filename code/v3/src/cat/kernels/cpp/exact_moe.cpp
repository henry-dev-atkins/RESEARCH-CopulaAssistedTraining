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

namespace cat::moe {

void launch_moe_guarded_scratch_zero_out(at::Tensor source, at::Tensor weights, at::Tensor router,
                                         at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
                                         cudaStream_t stream);

void launch_moe_merge_route_status_out(at::Tensor route_status, at::Tensor update_guard,
                                       cudaStream_t stream);

void launch_moe_route_activity_out(at::Tensor pre_indices, at::Tensor post_indices,
                                   at::Tensor activity_out, at::Tensor fatal_selector_status,
                                   cudaStream_t stream);

void launch_moe_route_pack_out(
    at::Tensor top_indices, at::Tensor positions_out, at::Tensor ranks_out,
    at::Tensor counts_out, at::Tensor fatal_selector_status, cudaStream_t stream);

void launch_moe_expert_dispatch_out(
    at::Tensor input, at::Tensor positions, at::Tensor ranks,
    at::Tensor route_count, at::Tensor route_weights,
    at::Tensor linear1_weight, at::Tensor linear1_bias,
    at::Tensor linear2_weight, at::Tensor linear2_bias,
    double dropout_probability, int64_t seed, at::Tensor fatal_status,
    at::Tensor input_out, at::Tensor pre_gelu_out, at::Tensor mask_out, at::Tensor dropped_out,
    at::Tensor values_out, at::Tensor mixed_out, cudaStream_t stream);

void launch_moe_expert_backward_out(
    at::Tensor input, at::Tensor pre_gelu, at::Tensor mask, at::Tensor dropped,
    at::Tensor values, at::Tensor residual_adjoint,
    at::Tensor positions, at::Tensor ranks, at::Tensor route_count,
    at::Tensor route_weights, at::Tensor linear1_weight, at::Tensor linear2_weight,
    double dropout_probability, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor source_adjoint_out, at::Tensor route_weight_adjoint_out,
    at::Tensor pre_adjoint_out, at::Tensor output_adjoint_out,
    cudaStream_t stream);

void launch_moe_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, at::Tensor route_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream);

void launch_moe_all_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor route_count,
    int64_t weight_start, int64_t bias_start, int64_t out_features, int64_t in_features,
    bool has_bias, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, cudaStream_t stream);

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

}  // namespace

void moe_guarded_scratch_zero_out(at::Tensor source, at::Tensor weights, at::Tensor router,
                                  at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status) {
  require_cuda_contiguous(source, at::kFloat, 2, "source");
  require_cuda_contiguous(weights, at::kFloat, 2, "weights");
  require_cuda_contiguous(router, at::kFloat, 2, "router");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(source, weights, "weights");
  require_same_device(source, router, "router");
  require_same_device(source, fatal_selector_status, "fatal_selector_status");
  require_same_device(source, fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(source.size(0) == weights.size(0) && source.size(0) == router.size(0),
              "scratch token counts must match");
  cat::native_validation::require_mutable_disjoint(
      {{&source, "source"}, {&weights, "weights"}, {&router, "router"}},
      {{&fatal_selector_status, "fatal_selector_status"}, {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(source.device());
  launch_moe_guarded_scratch_zero_out(source, weights, router, fatal_selector_status,
                                      fatal_estimator_status, at::cuda::getCurrentCUDAStream());
}

void moe_merge_route_status_out(at::Tensor route_status, at::Tensor update_guard) {
  require_cuda_contiguous(route_status, at::kInt, -1, "route_status");
  require_cuda_contiguous(update_guard, at::kInt, -1, "update_guard");
  require_scalar(route_status, "route_status");
  require_scalar(update_guard, "update_guard");
  require_same_device(route_status, update_guard, "update_guard");
  cat::native_validation::require_mutable_disjoint(
      {{&update_guard, "update_guard"}}, {{&route_status, "route_status"}});
  const c10::cuda::CUDAGuard guard(route_status.device());
  launch_moe_merge_route_status_out(route_status, update_guard, at::cuda::getCurrentCUDAStream());
}

void moe_route_activity_out(at::Tensor pre_indices, at::Tensor post_indices,
                            at::Tensor activity_out, at::Tensor fatal_selector_status) {
  TORCH_CHECK(pre_indices.is_cuda() && pre_indices.scalar_type() == at::kLong && pre_indices.dim() == 2,
              "pre_indices must be a rank-two CUDA int64 tensor");
  TORCH_CHECK(post_indices.is_cuda() && post_indices.scalar_type() == at::kLong && post_indices.dim() == 2,
              "post_indices must be a rank-two CUDA int64 tensor");
  require_cuda_contiguous(activity_out, at::kLong, 1, "activity_out");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  TORCH_CHECK(pre_indices.size(1) == 2 && pre_indices.size(0) == post_indices.size(0),
              "MoE pre-route choices must have shape [tokens, 2]");
  TORCH_CHECK(post_indices.size(1) == 2 || post_indices.size(1) == 4,
              "MoE executed route width must be two or four");
  TORCH_CHECK(activity_out.numel() == 6, "MoE route activity must contain six counts");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_same_device(pre_indices, post_indices, "post_indices");
  require_same_device(pre_indices, activity_out, "activity_out");
  require_same_device(pre_indices, fatal_selector_status, "fatal_selector_status");
  cat::native_validation::require_mutable_disjoint(
      {{&activity_out, "activity_out"}, {&fatal_selector_status, "fatal_selector_status"}},
      {{&pre_indices, "pre_indices"}, {&post_indices, "post_indices"}});
  const c10::cuda::CUDAGuard guard(pre_indices.device());
  launch_moe_route_activity_out(pre_indices, post_indices, activity_out, fatal_selector_status,
                                at::cuda::getCurrentCUDAStream());
}

void moe_route_pack_out(
    at::Tensor top_indices, at::Tensor positions_out, at::Tensor ranks_out,
    at::Tensor counts_out, at::Tensor fatal_selector_status) {
  require_cuda_contiguous(top_indices, at::kLong, 2, "top_indices");
  require_cuda_contiguous(positions_out, at::kLong, 2, "positions_out");
  require_cuda_contiguous(ranks_out, at::kLong, 2, "ranks_out");
  require_cuda_contiguous(counts_out, at::kLong, 1, "counts_out");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  TORCH_CHECK(top_indices.size(1) == 2 || top_indices.size(1) == 4,
              "MoE route width must be two or four");
  TORCH_CHECK(positions_out.size(0) == 4 && ranks_out.sizes() == positions_out.sizes(),
              "MoE route output buffers must have shape [4, capacity]");
  TORCH_CHECK(counts_out.numel() == 4, "MoE route counts must have four entries");
  TORCH_CHECK(positions_out.size(1) >= top_indices.size(0),
              "MoE route output capacity is insufficient");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_same_device(top_indices, positions_out, "positions_out");
  require_same_device(top_indices, ranks_out, "ranks_out");
  require_same_device(top_indices, counts_out, "counts_out");
  require_same_device(top_indices, fatal_selector_status, "fatal_selector_status");
  cat::native_validation::require_mutable_disjoint(
      {{&positions_out, "positions_out"}, {&ranks_out, "ranks_out"},
       {&counts_out, "counts_out"}, {&fatal_selector_status, "fatal_selector_status"}},
      {{&top_indices, "top_indices"}});
  const c10::cuda::CUDAGuard guard(top_indices.device());
  launch_moe_route_pack_out(
      top_indices, positions_out, ranks_out, counts_out, fatal_selector_status,
      at::cuda::getCurrentCUDAStream());
}

void moe_expert_dispatch_out(
    at::Tensor input, at::Tensor positions, at::Tensor ranks,
    at::Tensor route_count, at::Tensor route_weights,
    at::Tensor linear1_weight, at::Tensor linear1_bias,
    at::Tensor linear2_weight, at::Tensor linear2_bias,
    double dropout_probability, int64_t seed, at::Tensor fatal_status,
    at::Tensor input_out, at::Tensor pre_gelu_out, at::Tensor mask_out, at::Tensor dropped_out,
    at::Tensor values_out, at::Tensor mixed_out) {
  require_graph_operand(input, 2, "input");
  require_cuda_contiguous(positions, at::kLong, 1, "positions");
  require_cuda_contiguous(ranks, at::kLong, 1, "ranks");
  require_cuda_contiguous(route_count, at::kLong, -1, "route_count");
  require_graph_operand(route_weights, 2, "route_weights");
  require_graph_operand(linear1_weight, 2, "linear1_weight");
  require_graph_operand(linear1_bias, 1, "linear1_bias");
  require_graph_operand(linear2_weight, 2, "linear2_weight");
  require_graph_operand(linear2_bias, 1, "linear2_bias");
  require_cuda_contiguous(fatal_status, at::kInt, -1, "fatal_status");
  require_graph_operand(input_out, 2, "input_out");
  require_graph_operand(pre_gelu_out, 2, "pre_gelu_out");
  require_cuda_contiguous(mask_out, at::kByte, 2, "mask_out");
  require_graph_operand(dropped_out, 2, "dropped_out");
  require_graph_operand(values_out, 2, "values_out");
  require_graph_operand(mixed_out, 2, "mixed_out");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "MoE expert dispatch currently requires FP32 tensors");
  TORCH_CHECK(input.scalar_type() == route_weights.scalar_type(), "input/route_weights dtype mismatch");
  TORCH_CHECK(input.scalar_type() == linear1_weight.scalar_type(), "input/linear1_weight dtype mismatch");
  TORCH_CHECK(linear1_weight.scalar_type() == linear1_bias.scalar_type(), "linear1 weight/bias dtype mismatch");
  TORCH_CHECK(linear1_weight.scalar_type() == linear2_weight.scalar_type(), "expert weight dtype mismatch");
  TORCH_CHECK(linear2_weight.scalar_type() == linear2_bias.scalar_type(), "linear2 weight/bias dtype mismatch");
  TORCH_CHECK(input.scalar_type() == pre_gelu_out.scalar_type(), "input/pre_gelu_out dtype mismatch");
  TORCH_CHECK(input.scalar_type() == input_out.scalar_type(), "input/input_out dtype mismatch");
  TORCH_CHECK(input.scalar_type() == dropped_out.scalar_type(), "input/dropped_out dtype mismatch");
  TORCH_CHECK(input.scalar_type() == values_out.scalar_type(), "input/values_out dtype mismatch");
  TORCH_CHECK(input.scalar_type() == mixed_out.scalar_type(), "input/mixed_out dtype mismatch");
  TORCH_CHECK(positions.numel() == ranks.numel(), "route metadata length mismatch");
  TORCH_CHECK(route_weights.size(0) == input.size(0), "route weight token count mismatch");
  TORCH_CHECK(linear1_weight.size(1) == input.size(1), "linear1 input width mismatch");
  TORCH_CHECK(linear1_bias.size(0) == linear1_weight.size(0), "linear1 bias width mismatch");
  TORCH_CHECK(linear2_weight.size(0) == input.size(1), "linear2 output width mismatch");
  TORCH_CHECK(linear2_weight.size(1) == linear1_weight.size(0), "linear2 input width mismatch");
  TORCH_CHECK(linear2_bias.size(0) == input.size(1), "linear2 bias width mismatch");
  TORCH_CHECK(pre_gelu_out.sizes() == at::IntArrayRef({positions.numel(), linear1_weight.size(0)}),
              "pre_gelu_out shape mismatch");
  TORCH_CHECK(input_out.sizes() == at::IntArrayRef({positions.numel(), input.size(1)}),
              "input_out shape mismatch");
  TORCH_CHECK(mask_out.sizes() == pre_gelu_out.sizes(), "mask_out shape mismatch");
  TORCH_CHECK(dropped_out.sizes() == pre_gelu_out.sizes(), "dropped_out shape mismatch");
  TORCH_CHECK(values_out.sizes() == at::IntArrayRef({positions.numel(), input.size(1)}),
              "values_out shape mismatch");
  TORCH_CHECK(mixed_out.sizes() == input.sizes(), "mixed_out shape mismatch");
  TORCH_CHECK(dropout_probability >= 0.0 && dropout_probability < 1.0,
              "dropout_probability must be in [0, 1)");
  require_scalar(route_count, "route_count");
  require_scalar(fatal_status, "fatal_status");
  require_same_device(input, positions, "positions");
  require_same_device(input, ranks, "ranks");
  require_same_device(input, route_count, "route_count");
  require_same_device(input, route_weights, "route_weights");
  require_same_device(input, linear1_weight, "linear1_weight");
  require_same_device(input, linear1_bias, "linear1_bias");
  require_same_device(input, linear2_weight, "linear2_weight");
  require_same_device(input, linear2_bias, "linear2_bias");
  require_same_device(input, fatal_status, "fatal_status");
  require_same_device(input, input_out, "input_out");
  require_same_device(input, pre_gelu_out, "pre_gelu_out");
  require_same_device(input, mask_out, "mask_out");
  require_same_device(input, dropped_out, "dropped_out");
  require_same_device(input, values_out, "values_out");
  require_same_device(input, mixed_out, "mixed_out");
  const c10::cuda::CUDAGuard guard(input.device());
  launch_moe_expert_dispatch_out(
      input, positions, ranks, route_count, route_weights,
      linear1_weight, linear1_bias, linear2_weight, linear2_bias,
      dropout_probability, seed, fatal_status, input_out, pre_gelu_out, mask_out,
      dropped_out, values_out, mixed_out, at::cuda::getCurrentCUDAStream());
}

void moe_expert_backward_out(
    at::Tensor input, at::Tensor pre_gelu, at::Tensor mask, at::Tensor dropped,
    at::Tensor values, at::Tensor residual_adjoint,
    at::Tensor positions, at::Tensor ranks, at::Tensor route_count,
    at::Tensor route_weights, at::Tensor linear1_weight, at::Tensor linear2_weight,
    double dropout_probability, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor source_adjoint_out, at::Tensor route_weight_adjoint_out,
    at::Tensor pre_adjoint_out, at::Tensor output_adjoint_out) {
  require_graph_operand(input, 2, "input");
  require_graph_operand(pre_gelu, 2, "pre_gelu");
  require_cuda_contiguous(mask, at::kByte, 2, "mask");
  require_graph_operand(dropped, 2, "dropped");
  require_graph_operand(values, 2, "values");
  require_graph_operand(residual_adjoint, 2, "residual_adjoint");
  require_cuda_contiguous(positions, at::kLong, 1, "positions");
  require_cuda_contiguous(ranks, at::kLong, 1, "ranks");
  require_cuda_contiguous(route_count, at::kLong, -1, "route_count");
  require_graph_operand(route_weights, 2, "route_weights");
  require_graph_operand(linear1_weight, 2, "linear1_weight");
  require_graph_operand(linear2_weight, 2, "linear2_weight");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_graph_operand(source_adjoint_out, 2, "source_adjoint_out");
  require_graph_operand(route_weight_adjoint_out, 2, "route_weight_adjoint_out");
  require_graph_operand(pre_adjoint_out, 2, "pre_adjoint_out");
  require_graph_operand(output_adjoint_out, 2, "output_adjoint_out");
  TORCH_CHECK(input.scalar_type() == at::kFloat, "MoE expert backward requires FP32 tensors");
  TORCH_CHECK(input.scalar_type() == pre_gelu.scalar_type() && input.scalar_type() == dropped.scalar_type() &&
              input.scalar_type() == values.scalar_type() && input.scalar_type() == residual_adjoint.scalar_type() &&
              input.scalar_type() == route_weights.scalar_type() && input.scalar_type() == linear1_weight.scalar_type() &&
              input.scalar_type() == linear2_weight.scalar_type() && input.scalar_type() == source_adjoint_out.scalar_type() &&
              input.scalar_type() == route_weight_adjoint_out.scalar_type() &&
              input.scalar_type() == pre_adjoint_out.scalar_type() &&
              input.scalar_type() == output_adjoint_out.scalar_type(),
              "MoE expert backward dtype mismatch");
  TORCH_CHECK(residual_adjoint.size(0) == route_weights.size(0) && input.size(1) == residual_adjoint.size(1),
              "MoE expert backward token shape mismatch");
  TORCH_CHECK(positions.numel() == ranks.numel(), "MoE expert backward route metadata mismatch");
  TORCH_CHECK(pre_gelu.size(0) == positions.numel() && dropped.sizes() == pre_gelu.sizes() &&
              mask.sizes() == pre_gelu.sizes(), "MoE expert backward activation shape mismatch");
  TORCH_CHECK(values.size(0) == positions.numel() && values.size(1) == input.size(1),
              "MoE expert backward value shape mismatch");
  TORCH_CHECK(linear1_weight.size(1) == input.size(1) && linear1_weight.size(0) == pre_gelu.size(1),
              "MoE expert backward linear1 shape mismatch");
  TORCH_CHECK(linear2_weight.size(0) == input.size(1) && linear2_weight.size(1) == pre_gelu.size(1),
              "MoE expert backward linear2 shape mismatch");
  TORCH_CHECK(source_adjoint_out.sizes() == residual_adjoint.sizes() &&
              route_weight_adjoint_out.size(0) == route_weights.size(0) &&
              route_weight_adjoint_out.size(1) >= route_weights.size(1),
              "MoE expert backward output shape mismatch");
  TORCH_CHECK(pre_adjoint_out.sizes() == pre_gelu.sizes() &&
              output_adjoint_out.sizes() == input.sizes(),
              "MoE expert backward scratch shape mismatch");
  TORCH_CHECK(dropout_probability >= 0.0 && dropout_probability < 1.0,
              "dropout_probability must be in [0, 1)");
  require_scalar(route_count, "route_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  const at::Tensor* operands[] = {&pre_gelu, &mask, &dropped, &values, &residual_adjoint,
                                  &positions, &ranks, &route_count, &route_weights, &linear1_weight,
                                  &linear2_weight, &fatal_selector_status, &fatal_estimator_status,
                                  &source_adjoint_out, &route_weight_adjoint_out, &pre_adjoint_out,
                                  &output_adjoint_out};
  for (const at::Tensor* operand : operands) require_same_device(input, *operand, "MoE backward operand");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&source_adjoint_out, "source_adjoint_out"},
       {&route_weight_adjoint_out, "route_weight_adjoint_out"}, {&pre_adjoint_out, "pre_adjoint_out"},
       {&output_adjoint_out, "output_adjoint_out"}},
      {{&input, "input"}, {&pre_gelu, "pre_gelu"}, {&mask, "mask"}, {&dropped, "dropped"},
       {&values, "values"}, {&residual_adjoint, "residual_adjoint"}, {&positions, "positions"},
       {&ranks, "ranks"}, {&route_count, "route_count"}, {&route_weights, "route_weights"},
       {&linear1_weight, "linear1_weight"}, {&linear2_weight, "linear2_weight"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_moe_expert_backward_out(
      input, pre_gelu, mask, dropped, values, residual_adjoint, positions, ranks,
      route_count, route_weights, linear1_weight, linear2_weight, dropout_probability,
      fatal_selector_status, fatal_estimator_status, source_adjoint_out, route_weight_adjoint_out,
      pre_adjoint_out, output_adjoint_out, at::cuda::getCurrentCUDAStream());
}

void moe_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, at::Tensor route_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  require_graph_operand(input, 2, "input");
  require_graph_operand(grad_output, 2, "grad_output");
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(route_count, at::kLong, -1, "route_count");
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
  TORCH_CHECK(values_out.numel() >= active_indices.numel(), "values_out capacity is smaller than active_indices");
  const int64_t weight_size = cat::native_validation::checked_product({out_features, in_features});
  if (has_bias) {
    cat::native_validation::require_parameter_spans(coordinate_count,
        {{weight_start, weight_size}, {bias_start, out_features}});
  } else {
    cat::native_validation::require_parameter_spans(coordinate_count, {{weight_start, weight_size}});
  }
  require_scalar(active_count, "active_count");
  require_scalar(route_count, "route_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, active_indices, "active_indices");
  require_same_device(input, active_count, "active_count");
  require_same_device(input, route_count, "route_count");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&active_indices, "active_indices"},
       {&active_count, "active_count"}, {&route_count, "route_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_moe_active_expert_backward_values_from_state_out(
      input, grad_output, active_indices, active_count, route_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void moe_all_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor route_count,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out) {
  require_cuda_contiguous(input, at::kFloat, 2, "input");
  require_cuda_contiguous(grad_output, at::kFloat, 2, "grad_output");
  require_cuda_contiguous(route_count, at::kLong, -1, "route_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(values_out, at::kFloat, 1, "values_out");
  TORCH_CHECK(input.size(0) == grad_output.size(0), "input/grad_output batch mismatch");
  TORCH_CHECK(input.size(1) == in_features && grad_output.size(1) == out_features,
              "MoE expert feature dimensions mismatch");
  TORCH_CHECK(route_count.dim() == 0 && route_count.numel() == 1,
              "route_count must be a one-element zero-dimensional tensor");
  TORCH_CHECK(values_out.numel() >= coordinate_count, "values_out capacity is insufficient");
  cat::native_validation::require_parameter_spans(
      coordinate_count, has_bias
          ? std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, out_features * in_features}, {bias_start, out_features}}
          : std::initializer_list<std::pair<int64_t, int64_t>>{
                {weight_start, out_features * in_features}});
  require_same_device(input, grad_output, "grad_output");
  require_same_device(input, route_count, "route_count");
  require_same_device(input, fatal_selector_status, "fatal_selector_status");
  require_same_device(input, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(input, values_out, "values_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&input, "input"}, {&grad_output, "grad_output"}, {&route_count, "route_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_moe_all_active_expert_backward_values_from_state_out(
      input, grad_output, route_count, weight_start, bias_start, out_features, in_features,
      has_bias, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::moe

