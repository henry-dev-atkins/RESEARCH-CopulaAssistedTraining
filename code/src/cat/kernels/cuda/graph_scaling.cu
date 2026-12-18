// Ordered validation and commit for the graph diagnostic.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace graph_diagnostic {

__device__ void fail(int* status, int* failed_step, int code, int step) {
  if (atomicCAS(status, 0, code) == 0) *failed_step = step;
}

__global__ void validate_loss(const float* loss, int* status, int* failed_step, int step) {
  if (atomicAdd(status, 0) == 0 && !isfinite(*loss)) fail(status, failed_step, 1, step);
}

__global__ void validate_gradient(const float* parameter, const float* gradient, float* candidate,
    int64_t size, bool selected, float learning_rate, int* status, int* failed_step, int step) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= size || atomicAdd(status, 0) != 0) return;
  const float value = gradient[index];
  if (!isfinite(value)) {
    fail(status, failed_step, 2, step);
    return;
  }
  if (selected) {
    const float product = __fmul_rn(learning_rate, value);
    const float next = __fsub_rn(parameter[index], product);
    if (!isfinite(next)) fail(status, failed_step, 3, step);
    else candidate[index] = next;
  }
}

__global__ void commit(float* parameter, const float* candidate, int64_t size, int* status) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < size && atomicAdd(status, 0) == 0) parameter[index] = candidate[index];
}

__global__ void complete(int* status, int* completed_step, int step) {
  if (atomicAdd(status, 0) == 0) *completed_step = step;
}

void launch_guarded_update(const at::Tensor& loss, const std::vector<at::Tensor>& parameters,
    const std::vector<at::Tensor>& gradients, const std::vector<int64_t>& selected,
    const at::Tensor& candidates, const at::Tensor& status, const at::Tensor& failed_step,
    const at::Tensor& completed_step, int64_t step, double learning_rate, cudaStream_t stream) {
  auto* latch = status.data_ptr<int>();
  auto* failed = failed_step.data_ptr<int>();
  validate_loss<<<1, 1, 0, stream>>>(loss.data_ptr<float>(), latch, failed, static_cast<int>(step));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int64_t offset = 0;
  for (size_t i = 0; i < parameters.size(); ++i) {
    const int64_t size = parameters[i].numel();
    const int blocks = static_cast<int>((size + 255) / 256);
    validate_gradient<<<blocks, 256, 0, stream>>>(parameters[i].data_ptr<float>(),
        gradients[i].data_ptr<float>(), candidates.data_ptr<float>() + offset, size,
        selected[i] != 0, static_cast<float>(learning_rate), latch, failed, static_cast<int>(step));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    offset += size;
  }
  offset = 0;
  for (size_t i = 0; i < parameters.size(); ++i) {
    const int64_t size = parameters[i].numel();
    if (selected[i]) {
      const int blocks = static_cast<int>((size + 255) / 256);
      commit<<<blocks, 256, 0, stream>>>(parameters[i].data_ptr<float>(),
          candidates.data_ptr<float>() + offset, size, latch);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    offset += size;
  }
  complete<<<1, 1, 0, stream>>>(latch, completed_step.data_ptr<int>(), static_cast<int>(step));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace graph_diagnostic
