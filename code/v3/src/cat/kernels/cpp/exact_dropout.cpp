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

namespace cat::dropout {
void launch_seeded_dropout_out(at::Tensor input, double probability, int64_t seed,
                                    at::Tensor element_count, at::Tensor fatal_status,
                                    at::Tensor mask_out, at::Tensor output_out,
                                    cudaStream_t stream);
void launch_seeded_dropout_backward_out(at::Tensor grad_output, at::Tensor mask,
                                             double probability, at::Tensor element_count,
                                             at::Tensor fatal_status, at::Tensor grad_input_out,
                                             cudaStream_t stream);

namespace {

void require_dropout_cuda_contiguous(const at::Tensor& tensor, at::ScalarType dtype,
                                     const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has incorrect dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void require_dropout_same_device(const at::Tensor& reference, const at::Tensor& tensor,
                                 const char* name) {
  TORCH_CHECK(reference.device() == tensor.device(), name, " is on a different device");
}

void require_dropout_scalar(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.dim() == 0 && tensor.numel() == 1, name,
              " must be a one-element zero-dimensional tensor");
}

}  // namespace

void seeded_dropout_out(at::Tensor input, double probability, int64_t seed,
                             at::Tensor element_count, at::Tensor fatal_status,
                             at::Tensor mask_out, at::Tensor output_out) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA");
  require_dropout_cuda_contiguous(element_count, at::kLong, "element_count");
  require_dropout_cuda_contiguous(fatal_status, at::kInt, "fatal_status");
  require_dropout_cuda_contiguous(mask_out, at::kByte, "mask_out");
  TORCH_CHECK(output_out.is_cuda() && output_out.is_contiguous(), "output_out must be contiguous CUDA");
  TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kHalf, "input must be FP16 or FP32");
  TORCH_CHECK(output_out.scalar_type() == input.scalar_type(), "output_out must match input dtype");
  require_dropout_scalar(element_count, "element_count");
  require_dropout_scalar(fatal_status, "fatal_status");
  TORCH_CHECK(mask_out.numel() >= input.numel(), "mask_out capacity is smaller than input");
  TORCH_CHECK(output_out.numel() >= input.numel(), "output_out capacity is smaller than input");
  require_dropout_same_device(input, element_count, "element_count");
  require_dropout_same_device(input, fatal_status, "fatal_status");
  require_dropout_same_device(input, mask_out, "mask_out");
  require_dropout_same_device(input, output_out, "output_out");
  TORCH_CHECK(probability >= 0.0 && probability < 1.0, "dropout probability must be in [0,1)");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_status, "fatal_status"}, {&mask_out, "mask_out"}, {&output_out, "output_out"}},
      {{&input, "input"}, {&element_count, "element_count"}});
  const c10::cuda::CUDAGuard guard(input.device());
  launch_seeded_dropout_out(input, probability, seed, element_count, fatal_status, mask_out, output_out,
                                 at::cuda::getCurrentCUDAStream());
}

void seeded_dropout_backward_out(at::Tensor grad_output, at::Tensor mask,
                                      double probability, at::Tensor element_count,
                                      at::Tensor fatal_status, at::Tensor grad_input_out) {
  TORCH_CHECK(grad_output.is_cuda() && grad_output.is_contiguous(), "grad_output must be contiguous CUDA");
  require_dropout_cuda_contiguous(mask, at::kByte, "mask");
  require_dropout_cuda_contiguous(element_count, at::kLong, "element_count");
  require_dropout_cuda_contiguous(fatal_status, at::kInt, "fatal_status");
  TORCH_CHECK(grad_input_out.is_cuda() && grad_input_out.is_contiguous(), "grad_input_out must be contiguous CUDA");
  TORCH_CHECK(grad_output.scalar_type() == at::kFloat || grad_output.scalar_type() == at::kHalf, "grad_output must be FP16 or FP32");
  TORCH_CHECK(grad_input_out.scalar_type() == grad_output.scalar_type(), "grad_input_out must match grad_output dtype");
  require_dropout_scalar(element_count, "element_count");
  require_dropout_scalar(fatal_status, "fatal_status");
  TORCH_CHECK(mask.numel() >= grad_output.numel(), "mask capacity is smaller than grad_output");
  TORCH_CHECK(grad_input_out.numel() >= grad_output.numel(), "grad_input_out capacity is smaller than grad_output");
  require_dropout_same_device(grad_output, mask, "mask");
  require_dropout_same_device(grad_output, element_count, "element_count");
  require_dropout_same_device(grad_output, fatal_status, "fatal_status");
  require_dropout_same_device(grad_output, grad_input_out, "grad_input_out");
  TORCH_CHECK(probability >= 0.0 && probability < 1.0, "dropout probability must be in [0,1)");
  cat::native_validation::require_mutable_disjoint(
      {{&fatal_status, "fatal_status"}, {&grad_input_out, "grad_input_out"}},
      {{&grad_output, "grad_output"}, {&mask, "mask"}, {&element_count, "element_count"}});
  const c10::cuda::CUDAGuard guard(grad_output.device());
  launch_seeded_dropout_backward_out(grad_output, mask, probability, element_count, fatal_status, grad_input_out,
                                          at::cuda::getCurrentCUDAStream());
}
}  // namespace cat::dropout

