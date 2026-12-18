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

namespace cat::embedding {

using cat::native_validation::require_scalar;

void launch_embedding_selected_backward_values_out(
    at::Tensor row_ids, at::Tensor selected_grad_output, at::Tensor selected_tiles,
    at::Tensor active_indices,
    at::Tensor active_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_status, at::Tensor values_out,
    cudaStream_t stream);

void launch_tied_embedding_backward_values_out(
    at::Tensor logits_adjoint, at::Tensor final_norm, at::Tensor hidden_adjoint,
    at::Tensor token_ids, at::Tensor active_indices, at::Tensor active_count,
    int64_t coordinate_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out,
    cudaStream_t stream);

void embedding_selected_backward_values_out(
    at::Tensor row_ids, at::Tensor selected_grad_output, at::Tensor selected_tiles,
    at::Tensor active_indices,
    at::Tensor active_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_status, at::Tensor values_out) {
  TORCH_CHECK(row_ids.is_cuda() && selected_grad_output.is_cuda() && selected_tiles.is_cuda() && active_indices.is_cuda() &&
                  active_count.is_cuda() && fatal_status.is_cuda() && values_out.is_cuda(),
              "embedding tensors must be CUDA");
  TORCH_CHECK(row_ids.scalar_type() == at::kLong && row_ids.dim() == 1 &&
                  row_ids.is_contiguous(),
              "row_ids must be contiguous int64 1-D");
  TORCH_CHECK(selected_grad_output.scalar_type() == at::kFloat && selected_grad_output.dim() == 2 &&
                  selected_grad_output.is_contiguous(),
              "selected_grad_output must be contiguous FP32 2-D");
  TORCH_CHECK(selected_tiles.scalar_type() == at::kLong && selected_tiles.dim() == 1 &&
                  selected_tiles.is_contiguous(),
              "selected_tiles must be contiguous int64 1-D");
  TORCH_CHECK(active_indices.scalar_type() == at::kLong && active_indices.dim() == 1 &&
                  active_indices.is_contiguous(),
              "active_indices must be contiguous int64 1-D");
  TORCH_CHECK(active_count.scalar_type() == at::kLong && active_count.is_contiguous(),
              "active_count must be a contiguous int64 scalar");
  TORCH_CHECK(fatal_status.scalar_type() == at::kInt && fatal_status.is_contiguous(),
              "fatal_status must be a contiguous int32 scalar");
  require_scalar(active_count, "active_count");
  require_scalar(fatal_status, "fatal_status");
  TORCH_CHECK(values_out.scalar_type() == at::kFloat && values_out.dim() == 1 &&
                  values_out.is_contiguous(),
              "values_out must be contiguous FP32 1-D");
  TORCH_CHECK(weight_start >= 0 && row_count > 0 && embedding_dim > 0,
              "embedding geometry must be positive");
  TORCH_CHECK(selected_grad_output.size(0) == row_ids.numel() &&
                  selected_grad_output.size(1) == selected_tiles.numel() && selected_tiles.numel() > 0 &&
                  selected_tiles.numel() <= embedding_dim,
              "embedding gradient geometry mismatch");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  TORCH_CHECK(row_ids.device() == selected_grad_output.device() &&
                  row_ids.device() == selected_tiles.device() &&
                  row_ids.device() == active_indices.device() &&
                  row_ids.device() == active_count.device() &&
                  row_ids.device() == fatal_status.device() &&
                  row_ids.device() == values_out.device(),
              "embedding tensors must share one CUDA device");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_status, "fatal_status"}, {&values_out, "values_out"}},
      {{&row_ids, "row_ids"}, {&selected_grad_output, "selected_grad_output"},
       {&selected_tiles, "selected_tiles"}, {&active_indices, "active_indices"},
       {&active_count, "active_count"}});
  const c10::cuda::CUDAGuard guard(row_ids.device());
  launch_embedding_selected_backward_values_out(
      row_ids, selected_grad_output, selected_tiles, active_indices, active_count, weight_start, row_count,
      embedding_dim, fatal_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

void tied_embedding_backward_values_out(
    at::Tensor logits_adjoint, at::Tensor final_norm, at::Tensor hidden_adjoint,
    at::Tensor token_ids, at::Tensor active_indices, at::Tensor active_count,
    int64_t coordinate_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out) {
  TORCH_CHECK(logits_adjoint.is_cuda() && final_norm.is_cuda() && hidden_adjoint.is_cuda() &&
                  token_ids.is_cuda() && active_indices.is_cuda() && active_count.is_cuda() &&
                  fatal_selector_status.is_cuda() && fatal_estimator_status.is_cuda() && values_out.is_cuda(),
              "tied embedding tensors must be CUDA");
  TORCH_CHECK(logits_adjoint.scalar_type() == at::kFloat && logits_adjoint.dim() == 2 &&
                  logits_adjoint.is_contiguous(),
              "logits_adjoint must be contiguous FP32 2-D");
  TORCH_CHECK(final_norm.scalar_type() == at::kFloat && final_norm.dim() == 2 &&
                  final_norm.is_contiguous(),
              "final_norm must be contiguous FP32 2-D");
  TORCH_CHECK(hidden_adjoint.scalar_type() == at::kFloat && hidden_adjoint.dim() == 2 &&
                  hidden_adjoint.is_contiguous(),
              "hidden_adjoint must be contiguous FP32 2-D");
  TORCH_CHECK(token_ids.scalar_type() == at::kLong && token_ids.dim() == 1 &&
                  token_ids.is_contiguous(),
              "token_ids must be contiguous int64 1-D");
  TORCH_CHECK(active_indices.scalar_type() == at::kLong && active_indices.dim() == 1 &&
                  active_indices.is_contiguous(),
              "active_indices must be contiguous int64 1-D");
  TORCH_CHECK(active_count.scalar_type() == at::kLong && active_count.is_contiguous(),
              "active_count must be a contiguous int64 scalar");
  TORCH_CHECK(fatal_selector_status.scalar_type() == at::kInt && fatal_selector_status.is_contiguous(),
              "fatal_selector_status must be a contiguous int32 scalar");
  TORCH_CHECK(fatal_estimator_status.scalar_type() == at::kInt && fatal_estimator_status.is_contiguous(),
              "fatal_estimator_status must be a contiguous int32 scalar");
  TORCH_CHECK(values_out.scalar_type() == at::kFloat && values_out.dim() == 1 &&
                  values_out.is_contiguous(),
              "values_out must be contiguous FP32 1-D");
  require_scalar(active_count, "active_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  TORCH_CHECK(coordinate_count > 0 && weight_start >= 0 && row_count > 0 && embedding_dim > 0,
              "tied embedding coordinate geometry must be positive");
  TORCH_CHECK(logits_adjoint.size(0) == token_ids.numel() &&
                  logits_adjoint.size(1) == row_count &&
                  final_norm.size(0) == token_ids.numel() &&
                  final_norm.size(1) == embedding_dim &&
                  hidden_adjoint.sizes() == final_norm.sizes(),
              "tied embedding gradient geometry mismatch");
  TORCH_CHECK(row_count <= coordinate_count / embedding_dim &&
                  weight_start <= coordinate_count - row_count * embedding_dim,
              "tied embedding span exceeds coordinate geometry");
  TORCH_CHECK(values_out.numel() >= active_indices.numel(),
              "values_out capacity is smaller than active_indices");
  TORCH_CHECK(logits_adjoint.device() == final_norm.device() &&
                  logits_adjoint.device() == hidden_adjoint.device() &&
                  logits_adjoint.device() == token_ids.device() &&
                  logits_adjoint.device() == active_indices.device() &&
                  logits_adjoint.device() == active_count.device() &&
                  logits_adjoint.device() == fatal_selector_status.device() &&
                  logits_adjoint.device() == fatal_estimator_status.device() &&
                  logits_adjoint.device() == values_out.device(),
              "tied embedding tensors must share one CUDA device");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_selector_status, "fatal_selector_status"}, {&values_out, "values_out"}},
      {{&logits_adjoint, "logits_adjoint"}, {&final_norm, "final_norm"},
       {&hidden_adjoint, "hidden_adjoint"}, {&token_ids, "token_ids"},
       {&active_indices, "active_indices"}, {&active_count, "active_count"},
       {&fatal_estimator_status, "fatal_estimator_status"}});
  const c10::cuda::CUDAGuard guard(logits_adjoint.device());
  launch_tied_embedding_backward_values_out(
      logits_adjoint, final_norm, hidden_adjoint, token_ids, active_indices, active_count,
      coordinate_count, weight_start, row_count, embedding_dim, fatal_selector_status, fatal_estimator_status, values_out,
      at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::embedding

