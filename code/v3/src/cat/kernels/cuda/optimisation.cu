// Optimisation CUDA kernels.
// Deterministic logical-stream clipping CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>

namespace cat::optimiser {

__global__ void commit_cat_step_kernel(const int* runtime_status, const int* estimator_status,
                                      long long* completed, long long* first_failed,
                                      long long step) {
  if (*runtime_status != 0 || *estimator_status != 0) {
    if (*first_failed < 0) *first_failed = step;
  } else if (*first_failed < 0) {
    *completed = step;
  }
}

void launch_commit_cat_step_out(at::Tensor runtime_status, at::Tensor estimator_status,
                               at::Tensor completed, at::Tensor first_failed,
                               int64_t step, cudaStream_t stream) {
  commit_cat_step_kernel<<<1, 1, 0, stream>>>(runtime_status.data_ptr<int>(),
      estimator_status.data_ptr<int>(), completed.data_ptr<long long>(),
      first_failed.data_ptr<long long>(), step);
}

namespace {

__device__ void write_clip_status(int* status) {
  atomicCAS(status, 0, 9);
}

__device__ bool add_clip_flops_checked(
    long long* counter, long long increment, int* status) {
  constexpr long long kInt64Max = 9223372036854775807LL;
  long long current = *counter;
  while (true) {
    if (increment < 0 || current > kInt64Max - increment) {
      write_clip_status(status);
      return false;
    }
    const long long observed = static_cast<long long>(atomicCAS(
        reinterpret_cast<unsigned long long*>(counter),
        static_cast<unsigned long long>(current),
        static_cast<unsigned long long>(current + increment)));
    if (observed == current) {
      return true;
    }
    current = observed;
  }
}

__device__ long long clip_next_power_of_two(long long value) {
  long long result = 1;
  while (result < value) {
    result <<= 1;
  }
  return result;
}

__device__ double clip_segment_leaf(
    const float* parameter, const long long* global_indices, long long global_indices_numel,
    const float* values, long long values_numel, long long param_start, long long param_end,
    double coupled_weight_decay, bool logical_zero, long long offset, long long count,
    long long leaf, int* status) {
  if (leaf >= count) {
    return 0.0;
  }
  const long long global = global_indices[offset + leaf];
  if (global < param_start || global >= param_end || (!logical_zero && offset + leaf >= values_numel)) {
    write_clip_status(status);
    return 0.0;
  }
  const double update_value = logical_zero ? 0.0 : static_cast<double>(values[offset + leaf]);
  const double param_value = static_cast<double>(parameter[global - param_start]);
  if (!isfinite(update_value) || !isfinite(param_value)) {
    write_clip_status(status);
    return 0.0;
  }
  const double value = update_value + coupled_weight_decay * param_value;
  const double square = value * value;
  if (!isfinite(value) || !isfinite(square)) {
    write_clip_status(status);
    return 0.0;
  }
  return square;
}

__device__ double clip_segment_tree(
    const float* parameter, const long long* global_indices, long long global_indices_numel,
    const float* values, long long values_numel, long long param_start, long long param_end,
    double coupled_weight_decay, bool logical_zero, long long offset, long long count,
    long long begin, long long width, int* status) {
  if (width == 1) {
    return clip_segment_leaf(
        parameter, global_indices, global_indices_numel, values, values_numel,
        param_start, param_end, coupled_weight_decay, logical_zero, offset, count, begin, status);
  }
  const long long half = width / 2;
  const double left = clip_segment_tree(
      parameter, global_indices, global_indices_numel, values, values_numel,
      param_start, param_end, coupled_weight_decay, logical_zero, offset, count,
      begin, half, status);
  const double right = clip_segment_tree(
      parameter, global_indices, global_indices_numel, values, values_numel,
      param_start, param_end, coupled_weight_decay, logical_zero, offset, count,
      begin + half, half, status);
  const double sum = left + right;
  if (!isfinite(sum)) {
    write_clip_status(status);
  }
  return sum;
}

__device__ double clip_outer_tree(
    const double* partial_sums, long long partial_count, long long begin,
    long long width, int* status) {
  if (width == 1) {
    return begin < partial_count ? partial_sums[begin] : 0.0;
  }
  const long long half = width / 2;
  const double left = clip_outer_tree(partial_sums, partial_count, begin, half, status);
  const double right = clip_outer_tree(partial_sums, partial_count, begin + half, half, status);
  const double sum = left + right;
  if (!isfinite(sum)) {
    write_clip_status(status);
  }
  return sum;
}

__global__ void clip_begin_kernel(
    const int* fatal_selector_status, const int* fatal_estimator_status,
    double* partial_sums, long long partial_count, double* scale_active,
    double* scale_dormant, long long* physical_norm_flops) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  for (long long pos = threadIdx.x; pos < partial_count; pos += blockDim.x) {
    partial_sums[pos] = 0.0;
  }
  if (threadIdx.x == 0) {
    scale_active[0] = 1.0;
    scale_dormant[0] = 1.0;
    physical_norm_flops[0] = 0;
  }
}

__global__ void segment_sumsq_kernel(
    const float* parameter, const long long* global_indices, long long global_indices_numel,
    const float* values, long long values_numel, long long param_start, long long param_end,
    double coupled_weight_decay, bool logical_zero, const long long* segment_descriptor,
    long long segment_descriptor_rows, long long segment_id, long long partial_slot,
    const int* fatal_selector_status, int* fatal_estimator_status, double* partial_sums,
    long long partial_count, double* workspace, long long* physical_norm_flops) {
  __shared__ long long shared_offset;
  __shared__ long long shared_count;
  __shared__ int shared_valid;
  if (threadIdx.x == 0) {
    shared_offset = 0;
    shared_count = 0;
    shared_valid = 1;
    if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
      shared_valid = 0;
    } else if (segment_id < 0 || segment_id >= segment_descriptor_rows || partial_slot < 0 ||
               partial_slot >= partial_count) {
      write_clip_status(fatal_estimator_status);
      shared_valid = 0;
    } else {
      shared_offset = segment_descriptor[2 * segment_id];
      shared_count = segment_descriptor[2 * segment_id + 1];
      if (shared_offset < 0 || shared_count < 0 || shared_offset > global_indices_numel ||
          shared_count > global_indices_numel - shared_offset ||
          shared_count > param_end - param_start ||
          (!logical_zero && (shared_offset > values_numel ||
                             shared_count > values_numel - shared_offset))) {
        write_clip_status(fatal_estimator_status);
        shared_valid = 0;
      }
    }
  }
  __syncthreads();
  if (shared_valid == 0) {
    return;
  }
  if (shared_count == 0 || (logical_zero && coupled_weight_decay == 0.0)) {
    if (threadIdx.x == 0) {
      partial_sums[partial_slot] = 0.0;
    }
    return;
  }
  const long long offset = shared_offset;
  const long long count = shared_count;
  const long long padded_count = clip_next_power_of_two(count);
  for (long long leaf = threadIdx.x; leaf < padded_count; leaf += blockDim.x) {
    workspace[leaf] = clip_segment_leaf(
        parameter, global_indices, global_indices_numel, values, values_numel,
        param_start, param_end, coupled_weight_decay, logical_zero, offset, count,
        leaf, fatal_estimator_status);
  }
  __syncthreads();
  if (*fatal_estimator_status != 0) {
    return;
  }
  for (long long width = padded_count; width > 1; width /= 2) {
    const long long parent_count = width / 2;
    for (long long parent = threadIdx.x; parent < parent_count; parent += blockDim.x) {
      const double sum = workspace[2 * parent] + workspace[2 * parent + 1];
      if (!isfinite(sum)) {
        write_clip_status(fatal_estimator_status);
      } else {
        workspace[parent] = sum;
      }
    }
    __syncthreads();
    if (*fatal_estimator_status != 0) {
      return;
    }
  }
  if (threadIdx.x == 0) {
    partial_sums[partial_slot] = workspace[0];
    add_clip_flops_checked(physical_norm_flops, count + padded_count - 1, fatal_estimator_status);
  }
}

__global__ void clip_finalize_kernel(
    double grad_clip_norm, long long grad_clip_scope, const int* fatal_selector_status,
    int* fatal_estimator_status, const double* partial_sums, long long partial_count,
    double* scale_active, double* scale_dormant, double* workspace,
    long long* physical_norm_flops) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  if (threadIdx.x != 0) {
    return;
  }
  if (*physical_norm_flops == 0) {
    scale_active[0] = 1.0;
    scale_dormant[0] = 1.0;
    return;
  }
  const long long padded_count = clip_next_power_of_two(partial_count);
  for (long long leaf = 0; leaf < padded_count; ++leaf) {
    workspace[leaf] = leaf < partial_count ? partial_sums[leaf] : 0.0;
  }
  for (long long width = padded_count; width > 1; width /= 2) {
    const long long parent_count = width / 2;
    for (long long parent = 0; parent < parent_count; ++parent) {
      const double sum = workspace[2 * parent] + workspace[2 * parent + 1];
      if (!isfinite(sum)) {
        write_clip_status(fatal_estimator_status);
        return;
      }
      workspace[parent] = sum;
    }
  }
  if (*fatal_estimator_status != 0) {
    return;
  }
  const double sum = workspace[0];
  const double norm = sqrt(sum);
  double scale = grad_clip_norm / (norm + 1.0e-12);
  if (scale > 1.0) {
    scale = 1.0;
  }
  if (!isfinite(norm) || !isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    write_clip_status(fatal_estimator_status);
    return;
  }
  scale_active[0] = scale;
  scale_dormant[0] = grad_clip_scope == 1 ? 1.0 : scale;
  add_clip_flops_checked(physical_norm_flops, padded_count - 1 + 1, fatal_estimator_status);
}

}  // namespace

void launch_logical_stream_clip_begin_out(
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor physical_norm_flops, cudaStream_t stream) {
  clip_begin_kernel<<<1, 256, 0, stream>>>(
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      clip_partial_sums.data_ptr<double>(),
      static_cast<long long>(clip_partial_sums.numel()),
      clip_scale_active.data_ptr<double>(),
      clip_scale_dormant.data_ptr<double>(), physical_norm_flops.data_ptr<long long>());
}

void launch_logical_segment_clip_sumsq_out(
    at::Tensor parameter, at::Tensor global_indices, at::Tensor values,
    int64_t param_start, int64_t param_end, double coupled_weight_decay,
    bool logical_zero, at::Tensor segment_descriptor, int64_t segment_id,
    int64_t partial_slot, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor clip_partial_sums,
    at::Tensor workspace, at::Tensor physical_norm_flops, cudaStream_t stream) {
  segment_sumsq_kernel<<<1, 256, 0, stream>>>(
      parameter.data_ptr<float>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      static_cast<long long>(global_indices.numel()),
      values.numel() == 0 ? nullptr : values.data_ptr<float>(),
      static_cast<long long>(values.numel()),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      coupled_weight_decay,
      logical_zero,
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_descriptor.size(0)),
      static_cast<long long>(segment_id),
      static_cast<long long>(partial_slot),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      clip_partial_sums.data_ptr<double>(),
      static_cast<long long>(clip_partial_sums.numel()),
      reinterpret_cast<double*>(workspace.data_ptr<unsigned char>()),
      physical_norm_flops.data_ptr<long long>());
}

void launch_logical_stream_clip_finalize_out(
    double grad_clip_norm, int64_t grad_clip_scope,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor workspace, at::Tensor physical_norm_flops, cudaStream_t stream) {
  clip_finalize_kernel<<<1, 1, 0, stream>>>(
      grad_clip_norm,
      static_cast<long long>(grad_clip_scope),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      clip_partial_sums.data_ptr<double>(),
      static_cast<long long>(clip_partial_sums.numel()),
      clip_scale_active.data_ptr<double>(),
      clip_scale_dormant.data_ptr<double>(),
      reinterpret_cast<double*>(workspace.data_ptr<unsigned char>()),
      physical_norm_flops.data_ptr<long long>());
}

}  // namespace cat::optimiser

// Descriptor-counted SGD CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>

namespace cat::optimiser {

namespace {

constexpr int sgd_kBlocks = 256;
constexpr int sgd_kThreads = 256;

__device__ void sgd_set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__global__ void validate_sgd_segment_kernel(
    const long long* global_indices, long long param_start, long long param_end,
    const double* clip_scale, const int* fatal_selector_status,
    int* fatal_estimator_status, const long long* segment_descriptor,
    long long segment_id, long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    sgd_set_first_error(fatal_estimator_status, 301);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    sgd_set_first_error(fatal_estimator_status, 302);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      sgd_set_first_error(fatal_estimator_status, 303);
      return;
    }
  }
}

__global__ void sgd_kernel(
    float* param, const long long* global_indices, const float* update,
    long long param_start, long long param_end, float lr, float weight_decay,
    const double* clip_scale, const int* fatal_selector_status,
    int* fatal_estimator_status, const long long* segment_descriptor,
    long long segment_id, bool logical_zero, long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    sgd_set_first_error(fatal_estimator_status, 301);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    sgd_set_first_error(fatal_estimator_status, 302);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      sgd_set_first_error(fatal_estimator_status, 303);
      return;
    }
    const long long local = global - param_start;
    const float z = logical_zero ? 0.0f : update[offset + pos];
    const float coupled = z + static_cast<float>(weight_decay) * param[local];
    param[local] += static_cast<float>(-lr * scale) * coupled;
  }
}

}  // namespace

void launch_compact_indexed_sgd_update_trusted(
    at::Tensor param, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero, cudaStream_t stream) {
  validate_sgd_segment_kernel<<<sgd_kBlocks, sgd_kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      static_cast<long long>(global_indices.numel()));
  sgd_kernel<<<sgd_kBlocks, sgd_kThreads, 0, stream>>>(
      param.data_ptr<float>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      update.numel() == 0 ? nullptr : update.data_ptr<float>(),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      static_cast<float>(lr),
      static_cast<float>(weight_decay),
      clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      logical_zero,
      static_cast<long long>(global_indices.numel()));
}

}  // namespace cat::optimiser

// Descriptor-counted momentum CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>

namespace cat::optimiser {

namespace {

constexpr int momentum_kBlocks = 256;
constexpr int momentum_kThreads = 256;

__device__ void momentum_set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__global__ void validate_momentum_segment_kernel(
    const long long* global_indices, long long param_start, long long param_end,
    const double* clip_scale, const int* fatal_selector_status,
    int* fatal_estimator_status, const long long* segment_descriptor,
    long long segment_id, long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    momentum_set_first_error(fatal_estimator_status, 311);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    momentum_set_first_error(fatal_estimator_status, 312);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      momentum_set_first_error(fatal_estimator_status, 313);
      return;
    }
  }
}

__global__ void momentum_kernel(
    float* param, float* momentum_buf, const long long* global_indices,
    const float* update, long long param_start, long long param_end, float lr,
    float momentum, float weight_decay, const double* clip_scale,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* segment_descriptor, long long segment_id, bool logical_zero,
    long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    momentum_set_first_error(fatal_estimator_status, 311);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    momentum_set_first_error(fatal_estimator_status, 312);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      momentum_set_first_error(fatal_estimator_status, 313);
      return;
    }
    const long long local = global - param_start;
    const double z = logical_zero ? 0.0 : static_cast<double>(update[offset + pos]);
    const double coupled = z + static_cast<double>(weight_decay) * static_cast<double>(param[local]);
    const double next_momentum =
        static_cast<double>(momentum) * static_cast<double>(momentum_buf[local]) +
        scale * coupled;
    momentum_buf[local] = static_cast<float>(next_momentum);
    param[local] -= static_cast<float>(static_cast<double>(lr) * next_momentum);
  }
}

}  // namespace

void launch_compact_indexed_momentum_update_trusted(
    at::Tensor param, at::Tensor momentum_buf, at::Tensor global_indices,
    at::Tensor update, int64_t param_start, int64_t param_end, double lr,
    double momentum, double weight_decay, at::Tensor clip_scale,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor segment_descriptor, int64_t segment_id, bool logical_zero,
    cudaStream_t stream) {
  validate_momentum_segment_kernel<<<momentum_kBlocks, momentum_kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      static_cast<long long>(global_indices.numel()));
  momentum_kernel<<<momentum_kBlocks, momentum_kThreads, 0, stream>>>(
      param.data_ptr<float>(),
      momentum_buf.data_ptr<float>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      update.numel() == 0 ? nullptr : update.data_ptr<float>(),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      static_cast<float>(lr),
      static_cast<float>(momentum),
      static_cast<float>(weight_decay),
      clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      logical_zero,
      static_cast<long long>(global_indices.numel()));
}

}  // namespace cat::optimiser

// Descriptor-counted Adam-family CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>

namespace cat::optimiser {

namespace {

constexpr int adam_kBlocks = 256;
constexpr int adam_kThreads = 256;

__device__ void adam_set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__global__ void adam_prepare_validate_kernel(
    const double* step, const long long* group_membership, long long group_count,
    long long parameter_count, long long expected_step,
    const int* fatal_selector_status, int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long stride = blockDim.x * gridDim.x;
  for (long long index = blockIdx.x * blockDim.x + threadIdx.x;
       index < parameter_count; index += stride) {
    if (group_membership[index] < 0 || group_membership[index] >= group_count ||
        !isfinite(step[index]) || step[index] != static_cast<double>(expected_step)) {
      adam_set_first_error(fatal_estimator_status, 320);
    }
  }
}

__global__ void adam_prepare_step_kernel(
    double* step, long long parameter_count, long long expected_step,
    const int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  const double next_step = static_cast<double>(expected_step + 1);
  for (long long index = blockIdx.x * blockDim.x + threadIdx.x;
       index < parameter_count; index += stride) {
    step[index] = next_step;
  }
}

// Each group owns one pair and copies it to its persistent parameter rows.
__global__ void adam_prepare_group_kernel(
    const long long* group_membership, double beta1, double beta2,
    double* denominators, long long parameter_count, long long expected_step,
    const int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  __shared__ double pair[2];
  if (threadIdx.x == 0) {
    const double next_step = static_cast<double>(expected_step + 1);
    pair[0] = 1.0 - pow(beta1, next_step);
    pair[1] = 1.0 - pow(beta2, next_step);
  }
  __syncthreads();
  for (long long index = threadIdx.x; index < parameter_count; index += blockDim.x) {
    if (group_membership[index] == static_cast<long long>(blockIdx.x)) {
      denominators[2 * index] = pair[0];
      denominators[2 * index + 1] = pair[1];
    }
  }
}

__device__ void adam_coordinate_update(
    float* param, float* exp_avg, float* exp_avg_sq, double step,
    const double* denominators,
    long long local, double z_raw, double second_input_raw, float lr,
    float weight_decay, float beta1, float beta2, float eps, double scale) {
  const double z = scale * z_raw;
  const double next_first = static_cast<double>(beta1) * static_cast<double>(exp_avg[local]) +
                            (1.0 - static_cast<double>(beta1)) * z;
  const double second_input = scale * scale * second_input_raw;
  const double next_second =
      static_cast<double>(beta2) * static_cast<double>(exp_avg_sq[local]) +
      (1.0 - static_cast<double>(beta2)) * second_input;
  exp_avg[local] = static_cast<float>(next_first);
  exp_avg_sq[local] = static_cast<float>(next_second);
  const double first_hat = next_first / denominators[0];
  const double second_hat = next_second / denominators[1];
  const double rule_step = first_hat / (sqrt(second_hat) + static_cast<double>(eps));
  const double decayed = static_cast<double>(param[local]) *
                         (1.0 - static_cast<double>(lr) * static_cast<double>(weight_decay));
  param[local] = static_cast<float>(decayed - static_cast<double>(lr) * rule_step);
}

__global__ void validate_adamw_segment_kernel(
    const double* step, const long long* global_indices, long long param_start,
    long long param_end, const double* clip_scale,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* segment_descriptor, long long segment_id,
    long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  if (*step <= 0.0) {
    adam_set_first_error(fatal_estimator_status, 321);
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    adam_set_first_error(fatal_estimator_status, 322);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    adam_set_first_error(fatal_estimator_status, 323);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      adam_set_first_error(fatal_estimator_status, 324);
      return;
    }
  }
}

__global__ void adamw_kernel(
    float* param, float* exp_avg, float* exp_avg_sq, double* step,
    const double* denominators,
    const long long* global_indices, const float* update, long long param_start,
    long long param_end, float lr, float weight_decay, float beta1, float beta2,
    float eps, const double* clip_scale,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* segment_descriptor, long long segment_id, bool logical_zero,
    long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  if (*step <= 0.0) {
    adam_set_first_error(fatal_estimator_status, 321);
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    adam_set_first_error(fatal_estimator_status, 322);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    adam_set_first_error(fatal_estimator_status, 323);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      adam_set_first_error(fatal_estimator_status, 324);
      return;
    }
    const long long local = global - param_start;
    const double z_raw = logical_zero ? 0.0 : static_cast<double>(update[offset + pos]);
    adam_coordinate_update(
        param, exp_avg, exp_avg_sq, *step, denominators, local, z_raw, z_raw * z_raw, lr,
        weight_decay, beta1, beta2, eps, scale);
  }
}

__global__ void validate_conditional_adam_segment_kernel(
    const double* step, const long long* global_indices,
    const float* conditional_variance, long long param_start,
    long long param_end, const double* clip_scale,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* segment_descriptor, long long segment_id,
    long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  if (*step <= 0.0) {
    adam_set_first_error(fatal_estimator_status, 331);
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    adam_set_first_error(fatal_estimator_status, 332);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    adam_set_first_error(fatal_estimator_status, 333);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      adam_set_first_error(fatal_estimator_status, 334);
      return;
    }
    const double variance = static_cast<double>(conditional_variance[offset + pos]);
    if (!isfinite(variance) || variance < 0.0) {
      adam_set_first_error(fatal_estimator_status, 335);
      return;
    }
  }
}

__global__ void conditional_adam_kernel(
    float* param, float* exp_avg, float* exp_avg_sq, double* step,
    const double* denominators,
    const long long* global_indices, const float* update,
    const float* conditional_variance, long long param_start, long long param_end,
    float lr, float weight_decay, float beta1, float beta2, float eps,
    const double* clip_scale, const int* fatal_selector_status,
    int* fatal_estimator_status, const long long* segment_descriptor,
    long long segment_id, long long index_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  if (*step <= 0.0) {
    adam_set_first_error(fatal_estimator_status, 331);
    return;
  }
  const long long offset = segment_descriptor[2 * segment_id];
  const long long count = segment_descriptor[2 * segment_id + 1];
  if (offset < 0 || count < 0 || offset > index_capacity || count > index_capacity - offset) {
    adam_set_first_error(fatal_estimator_status, 332);
    return;
  }
  const double scale = clip_scale[0];
  if (!isfinite(scale) || scale <= 0.0 || scale > 1.0) {
    adam_set_first_error(fatal_estimator_status, 333);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = global_indices[offset + pos];
    if (global < param_start || global >= param_end) {
      adam_set_first_error(fatal_estimator_status, 334);
      return;
    }
    const long long local = global - param_start;
    const double z_raw = static_cast<double>(update[offset + pos]);
    const double variance = static_cast<double>(conditional_variance[offset + pos]);
    if (!isfinite(variance) || variance < 0.0) {
      adam_set_first_error(fatal_estimator_status, 335);
      return;
    }
    adam_coordinate_update(
        param, exp_avg, exp_avg_sq, *step, denominators, local, z_raw, z_raw * z_raw + variance,
        lr, weight_decay, beta1, beta2, eps, scale);
  }
}

}  // namespace

void launch_adam_prepare_step(
    at::Tensor step, at::Tensor group_membership, int64_t group_count, double beta1, double beta2,
    at::Tensor denominators, int64_t expected_step, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, cudaStream_t stream) {
  adam_prepare_validate_kernel<<<adam_kBlocks, adam_kThreads, 0, stream>>>(
      step.data_ptr<double>(),
      reinterpret_cast<const long long*>(group_membership.data_ptr<int64_t>()),
      static_cast<long long>(group_count), static_cast<long long>(step.numel()),
      static_cast<long long>(expected_step), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>());
  adam_prepare_step_kernel<<<adam_kBlocks, adam_kThreads, 0, stream>>>(
      step.data_ptr<double>(), static_cast<long long>(step.numel()),
      static_cast<long long>(expected_step), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>());
  adam_prepare_group_kernel<<<group_count, adam_kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(group_membership.data_ptr<int64_t>()),
      beta1, beta2, denominators.data_ptr<double>(),
      static_cast<long long>(step.numel()), static_cast<long long>(expected_step),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
}

void launch_compact_indexed_adamw_update_trusted(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero, cudaStream_t stream) {
  validate_adamw_segment_kernel<<<adam_kBlocks, adam_kThreads, 0, stream>>>(
      step.data_ptr<double>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
       clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      static_cast<long long>(global_indices.numel()));
  adamw_kernel<<<adam_kBlocks, adam_kThreads, 0, stream>>>(
      param.data_ptr<float>(),
      exp_avg.data_ptr<float>(),
      exp_avg_sq.data_ptr<float>(),
      step.data_ptr<double>(),
      denominators.data_ptr<double>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      update.numel() == 0 ? nullptr : update.data_ptr<float>(),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      static_cast<float>(lr),
      static_cast<float>(weight_decay),
      static_cast<float>(beta1),
      static_cast<float>(beta2),
      static_cast<float>(eps),
       clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      logical_zero,
      static_cast<long long>(global_indices.numel()));
}

void launch_compact_indexed_adamw_update_with_second_moment_trusted(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    at::Tensor conditional_variance, int64_t param_start, int64_t param_end,
     double lr, double weight_decay, double beta1, double beta2, double eps,
     at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero, cudaStream_t stream) {
  (void)logical_zero;
  validate_conditional_adam_segment_kernel<<<adam_kBlocks, adam_kThreads, 0, stream>>>(
      step.data_ptr<double>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      conditional_variance.data_ptr<float>(),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
       clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      static_cast<long long>(global_indices.numel()));
  conditional_adam_kernel<<<adam_kBlocks, adam_kThreads, 0, stream>>>(
      param.data_ptr<float>(),
      exp_avg.data_ptr<float>(),
      exp_avg_sq.data_ptr<float>(),
      step.data_ptr<double>(),
      denominators.data_ptr<double>(),
      reinterpret_cast<const long long*>(global_indices.data_ptr<int64_t>()),
      update.data_ptr<float>(),
      conditional_variance.data_ptr<float>(),
      static_cast<long long>(param_start),
      static_cast<long long>(param_end),
      static_cast<float>(lr),
      static_cast<float>(weight_decay),
      static_cast<float>(beta1),
      static_cast<float>(beta2),
      static_cast<float>(eps),
       clip_scale.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(segment_descriptor.data_ptr<int64_t>()),
      static_cast<long long>(segment_id),
      static_cast<long long>(global_indices.numel()));
}

}  // namespace cat::optimiser
