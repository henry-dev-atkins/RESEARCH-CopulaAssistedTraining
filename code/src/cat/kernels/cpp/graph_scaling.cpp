// Graph diagnostic numerical guard dispatcher.
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <vector>

namespace graph_diagnostic {

void launch_guarded_update(const at::Tensor& loss, const std::vector<at::Tensor>& parameters,
    const std::vector<at::Tensor>& gradients, const std::vector<int64_t>& selected,
    const at::Tensor& candidates, const at::Tensor& status, const at::Tensor& failed_step,
    const at::Tensor& completed_step, int64_t step, double learning_rate, cudaStream_t stream);

void require_tensor(const at::Tensor& tensor, const at::Device& device,
                    at::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.defined() && tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.device() == device, name, " must be on the guard device");
  TORCH_CHECK(tensor.scalar_type() == dtype && tensor.is_contiguous(),
              name, " must have the required dtype and contiguous layout");
  at::assert_no_internal_overlap(tensor);
}

void guarded_update(const at::Tensor& loss, std::vector<at::Tensor> parameters,
    std::vector<at::Tensor> gradients, std::vector<int64_t> selected,
    const at::Tensor& candidates, const at::Tensor& status, const at::Tensor& failed_step,
    const at::Tensor& completed_step, int64_t step, double learning_rate) {
  TORCH_CHECK(loss.defined() && loss.is_cuda(), "loss must be a CUDA tensor");
  const auto device = loss.device();
  require_tensor(loss, device, at::kFloat, "loss");
  require_tensor(candidates, device, at::kFloat, "candidates");
  require_tensor(status, device, at::kInt, "status");
  require_tensor(failed_step, device, at::kInt, "failed_step");
  require_tensor(completed_step, device, at::kInt, "completed_step");
  TORCH_CHECK(loss.dim() == 0 && status.dim() == 0 && failed_step.dim() == 0 &&
              completed_step.dim() == 0 && candidates.dim() == 1,
              "guard scalars or candidate rank are invalid");
  TORCH_CHECK(parameters.size() == gradients.size() && parameters.size() == selected.size() &&
              !parameters.empty(), "guard operand lists must have equal nonzero lengths");
  TORCH_CHECK(step >= 0 && step <= std::numeric_limits<int>::max(), "guard step is out of range");
  TORCH_CHECK(std::isfinite(learning_rate) && learning_rate > 0.0 &&
              std::isfinite(static_cast<float>(learning_rate)), "invalid guard learning rate");
  int64_t total = 0;
  std::vector<at::Tensor> writable = {candidates, status, failed_step, completed_step};
  std::vector<at::Tensor> read_only = {loss};
  for (size_t i = 0; i < parameters.size(); ++i) {
    require_tensor(parameters[i], device, at::kFloat, "parameter");
    require_tensor(gradients[i], device, at::kFloat, "gradient");
    TORCH_CHECK(parameters[i].sizes() == gradients[i].sizes(), "gradient shape differs from parameter");
    TORCH_CHECK(selected[i] == 0 || selected[i] == 1, "invalid update selection");
    TORCH_CHECK(parameters[i].numel() > 0 && parameters[i].numel() <=
                static_cast<int64_t>(std::numeric_limits<int>::max()) * 256,
                "parameter extent is unsupported");
    TORCH_CHECK(total <= std::numeric_limits<int64_t>::max() - parameters[i].numel(),
                "candidate extent overflows");
    total += parameters[i].numel();
    writable.push_back(parameters[i]);
    read_only.push_back(gradients[i]);
  }
  TORCH_CHECK(candidates.numel() >= total, "candidate storage has insufficient capacity");
  for (size_t i = 0; i < writable.size(); ++i) {
    for (size_t j = i + 1; j < writable.size(); ++j) {
      at::assert_no_overlap(writable[i], writable[j]);
    }
    for (const auto& read : read_only) at::assert_no_overlap(writable[i], read);
  }
  const c10::cuda::CUDAGuard guard(device);
  launch_guarded_update(loss, parameters, gradients, selected, candidates, status, failed_step,
                        completed_step, step, learning_rate, at::cuda::getCurrentCUDAStream());
}

}  // namespace graph_diagnostic

TORCH_LIBRARY(graph_diagnostic, module) {
  module.def("guarded_update(Tensor loss, Tensor(a!)[] parameters, Tensor[] gradients, int[] selected, "
             "Tensor(b!) candidates, Tensor(c!) status, Tensor(d!) failed_step, "
             "Tensor(e!) completed_step, int step, float learning_rate) -> ()");
}

TORCH_LIBRARY_IMPL(graph_diagnostic, CUDA, module) {
  module.impl("guarded_update", &graph_diagnostic::guarded_update);
}
