#pragma once

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <torch/extension.h>
#include <utility>

namespace cat::native_validation {

inline int64_t checked_product(std::initializer_list<int64_t> dimensions) {
  int64_t result = 1;
  for (const int64_t size : dimensions) {
    TORCH_CHECK(size > 0 && result <= std::numeric_limits<int64_t>::max() / size,
                "parameter dimensions must be positive and must not overflow");
    result *= size;
  }
  return result;
}

inline void require_parameter_spans(
    int64_t coordinate_count,
    std::initializer_list<std::pair<int64_t, int64_t>> spans) {
  TORCH_CHECK(coordinate_count > 0, "coordinate_count must be positive");
  for (auto lhs = spans.begin(); lhs != spans.end(); ++lhs) {
    TORCH_CHECK(lhs->first >= 0 && lhs->second > 0 &&
                    lhs->first <= coordinate_count &&
                    lhs->second <= coordinate_count - lhs->first,
                "parameter span is outside coordinate_count or overflows");
    for (auto rhs = lhs + 1; rhs != spans.end(); ++rhs) {
      TORCH_CHECK(rhs->first >= 0 && rhs->second > 0 &&
                      rhs->first <= coordinate_count &&
                      rhs->second <= coordinate_count - rhs->first,
                  "parameter span is outside coordinate_count or overflows");
      TORCH_CHECK(lhs->first + lhs->second <= rhs->first ||
                      rhs->first + rhs->second <= lhs->first,
                  "owned parameter spans overlap");
    }
  }
}

inline void require_cuda_contiguous(const at::Tensor& tensor, at::ScalarType dtype,
                                    int64_t rank, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has incorrect dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  if (rank >= 0) {
    TORCH_CHECK(tensor.dim() == rank, name, " has incorrect rank");
  }
}

inline void require_same_device(const at::Tensor& reference, const at::Tensor& tensor,
                                const char* name) {
  TORCH_CHECK(reference.device() == tensor.device(), name, " is on a different device");
}

inline void require_scalar(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.dim() == 0 && tensor.numel() == 1, name,
              " must be a one-element zero-dimensional tensor");
}

inline std::uintptr_t tensor_end(const at::Tensor& tensor, const char* name) {
  const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  TORCH_CHECK(static_cast<uint64_t>(tensor.numel()) <=
                  std::numeric_limits<std::uintptr_t>::max() / tensor.element_size(),
              name, " byte range overflows");
  const auto bytes = static_cast<std::uintptr_t>(tensor.numel()) * tensor.element_size();
  TORCH_CHECK(bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
              name, " byte range overflows");
  return begin + bytes;
}

inline void require_no_overlap(const at::Tensor& lhs, const at::Tensor& rhs,
                               const char* lhs_name, const char* rhs_name) {
  if (lhs.numel() == 0 || rhs.numel() == 0) {
    return;
  }
  const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data_ptr());
  const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data_ptr());
  const auto lhs_end = tensor_end(lhs, lhs_name);
  const auto rhs_end = tensor_end(rhs, rhs_name);
  TORCH_CHECK(lhs_end <= rhs_begin || rhs_end <= lhs_begin,
              lhs_name, " overlaps ", rhs_name);
}

inline void require_mutable_disjoint(
    std::initializer_list<std::pair<const at::Tensor*, const char*>> mutable_operands,
    std::initializer_list<std::pair<const at::Tensor*, const char*>> read_operands) {
  for (auto lhs = mutable_operands.begin(); lhs != mutable_operands.end(); ++lhs) {
    TORCH_CHECK(lhs->first->is_cuda() && lhs->first->is_contiguous(),
                lhs->second, " must be a contiguous CUDA tensor");
    for (const auto& rhs : read_operands) {
      TORCH_CHECK(rhs.first->is_contiguous() && rhs.first->device() == lhs->first->device(),
                  rhs.second, " must be contiguous on the same CUDA device as ", lhs->second);
      require_no_overlap(*lhs->first, *rhs.first, lhs->second, rhs.second);
    }
    for (auto rhs = lhs + 1; rhs != mutable_operands.end(); ++rhs) {
      TORCH_CHECK(rhs->first->is_contiguous() && rhs->first->device() == lhs->first->device(),
                  rhs->second, " must be contiguous on the same CUDA device as ", lhs->second);
      require_no_overlap(*lhs->first, *rhs->first, lhs->second, rhs->second);
    }
  }
}

}  // namespace cat::native_validation
