// Exact acquisition CUDA kernels.

// Linear-MNIST selected-row CUDA implementation.
#include <ATen/ATen.h>
#include <ATen/ops/convolution_backward.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <cudnn_graph.h>
#include <algorithm>
#include <cstdint>
#include <float.h>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

__global__ void publish_cudnn_filter_kernel(
    const float* source, float* values_out, const int* fatal_selector_status,
    const int* fatal_estimator_status, long long count, long long weight_start) {
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal < count && *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
    values_out[weight_start + ordinal] = source[ordinal];
  }
}

__global__ void publish_cudnn_selected_filter_kernel(
    const float* weight, const float* grad_output, const long long* active_indices,
    const long long* active_count, float* values_out, long long weight_start,
    long long weight_count, long long bias_start, long long out_channels,
    long long batch_size, long long output_h, long long output_w,
    int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long count = *active_count;
  if (position >= count) return;
  const long long flat = active_indices[position];
  if (flat >= weight_start && flat < weight_start + weight_count) {
    values_out[position] = weight[flat - weight_start];
    return;
  }
  if (flat < bias_start || flat >= bias_start + out_channels) return;
  const long long channel = flat - bias_start;
  double value = 0.0;
  double compensation = 0.0;
  for (long long sample = 0; sample < batch_size; ++sample) {
    for (long long oh = 0; oh < output_h; ++oh) {
      for (long long ow = 0; ow < output_w; ++ow) {
        const float gradient = grad_output[((sample * out_channels + channel) * output_h + oh) * output_w + ow];
        if (!isfinite(gradient)) {
          atomicCAS(fatal_selector_status, 0, 121);
          return;
        }
        const double corrected = static_cast<double>(gradient) - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    }
  }
  values_out[position] = static_cast<float>(value);
}

namespace cat::selected {

__device__ long long lower_bound(const long long* indices, long long count, long long value) {
  long long lo = 0;
  long long hi = count;
  while (lo < hi) {
    const long long mid = lo + (hi - lo) / 2;
    if (indices[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__global__ void validate_prefix_kernel(
    const float* input, const float* grad_output, const long long* indices,
    const long long* count, long long capacity, long long coordinate_count,
    long long input_size, long long output_size, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0) return;
  const long long used = *count;
  if (used < 0 || used > capacity) {
    atomicCAS(status, 0, 101);
    return;
  }
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < used && (indices[i] < 0 || indices[i] >= coordinate_count ||
                  (i > 0 && indices[i] <= indices[i - 1]))) {
    atomicCAS(status, 0, 105);
  }
  if (i < input_size && !isfinite(input[i])) atomicCAS(status, 0, 104);
  if (i < output_size && !isfinite(grad_output[i])) atomicCAS(status, 0, 103);
}

void validate_prefix(at::Tensor input, at::Tensor grad_output, at::Tensor indices,
    at::Tensor count, int64_t coordinate_count, at::Tensor status, at::Tensor estimator_status, cudaStream_t stream) {
  const int64_t total = std::max(int64_t{1},
      std::max(indices.numel(), std::max(input.numel(), grad_output.numel())));
  validate_prefix_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(),
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(count.data_ptr<int64_t>()),
      indices.numel(), coordinate_count, input.numel(), grad_output.numel(),
      status.data_ptr<int>(), estimator_status.data_ptr<int>());
}

}  // namespace cat::selected

namespace cat::exact_publish {

__global__ void guarded_pair_kernel(
    const float* weight, const float* bias, long long weight_count, long long bias_count,
    long long weight_start, long long bias_start, const int* selector_status,
    const int* estimator_status, float* values_out) {
  if (*selector_status != 0 || *estimator_status != 0) return;
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < weight_count) values_out[weight_start + index] = weight[index];
  else if (index - weight_count < bias_count)
    values_out[bias_start + index - weight_count] = bias[index - weight_count];
}


void launch_guarded_pair(
    at::Tensor weight, at::Tensor bias, int64_t weight_start, int64_t bias_start,
    at::Tensor selector_status, at::Tensor estimator_status, at::Tensor values_out,
    cudaStream_t stream) {
  const auto count = weight.numel() + bias.numel();
  guarded_pair_kernel<<<static_cast<unsigned int>((count + 255) / 256), 256, 0, stream>>>(
      weight.data_ptr<float>(), bias.data_ptr<float>(), weight.numel(), bias.numel(),
      weight_start, bias_start, selector_status.data_ptr<int>(),
      estimator_status.data_ptr<int>(), values_out.data_ptr<float>());
}


}  // namespace cat::exact_publish

namespace cat::linear {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSelectedLinearBlocks = 65535;

__device__ void set_first_error(int* status, int code) { atomicCAS(status, 0, code); }

__global__ void validate_selected_row_inputs_kernel(
    const float* input_flat, const float* logits, const long long* target,
    const long long* active_count, int* fatal_selector_status, const int* fatal_estimator_status, long long batch_size,
    long long in_features, long long out_features, long long coordinate_count,
    long long active_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > coordinate_count || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long logits_total = batch_size * out_features;
  const long long input_total = batch_size * in_features;
  const long long total = batch_size + logits_total + input_total;
  if (ordinal >= total) {
    return;
  }
  if (ordinal < batch_size) {
    const long long label = target[ordinal];
    if (label < 0 || label >= out_features) {
      set_first_error(fatal_selector_status, 102);
    }
    return;
  }
  const long long shifted = ordinal - batch_size;
  if (shifted < logits_total) {
    if (!isfinite(logits[shifted])) {
      set_first_error(fatal_selector_status, 103);
    }
    return;
  }
  if (!isfinite(input_flat[shifted - logits_total])) {
    set_first_error(fatal_selector_status, 104);
  }
}

__global__ void validate_full_row_inputs_kernel(
    const float* input_flat, const float* logits, const long long* target,
    int* fatal_selector_status, const int* fatal_estimator_status, long long batch_size, long long in_features,
    long long out_features) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long logits_total = batch_size * out_features;
  const long long input_total = batch_size * in_features;
  const long long total = batch_size + logits_total + input_total;
  if (ordinal >= total) {
    return;
  }
  if (ordinal < batch_size) {
    const long long label = target[ordinal];
    if (label < 0 || label >= out_features) {
      set_first_error(fatal_selector_status, 102);
    }
    return;
  }
  const long long shifted = ordinal - batch_size;
  if (shifted < logits_total) {
    if (!isfinite(logits[shifted])) {
      set_first_error(fatal_selector_status, 103);
    }
    return;
  }
  if (!isfinite(input_flat[shifted - logits_total])) {
    set_first_error(fatal_selector_status, 104);
  }
}

__global__ void validate_selected_indices_kernel(
    const long long* active_indices, const long long* active_count,
    int* fatal_selector_status, const int* fatal_estimator_status, long long values_capacity, long long active_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= count) {
    return;
  }
  const long long flat = active_indices[pos];
  if (flat < 0 || flat >= values_capacity) {
    set_first_error(fatal_selector_status, 105);
    return;
  }
  if (pos > 0 && flat <= active_indices[pos - 1]) {
    set_first_error(fatal_selector_status, 105);
  }
}

__global__ void full_row_residual_kernel(
    const float* logits, const long long* target, int* fatal_selector_status, const int* fatal_estimator_status,
    float* residual_workspace, long long batch_size, long long out_features) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long sample = blockIdx.x;
  if (sample >= batch_size || threadIdx.x >= out_features) {
    return;
  }
  float max_logit = -FLT_MAX;
  for (int cls = 0; cls < out_features; ++cls) {
    const float value = logits[sample * out_features + cls];
    max_logit = value > max_logit ? value : max_logit;
  }
  double denom = 0.0;
  for (int cls = 0; cls < out_features; ++cls) {
    denom += exp(static_cast<double>(logits[sample * out_features + cls] - max_logit));
  }
  if (!isfinite(denom) || denom <= 0.0) {
    set_first_error(fatal_selector_status, 106);
    return;
  }
  const int cls = static_cast<int>(threadIdx.x);
  const double prob =
      exp(static_cast<double>(logits[sample * out_features + cls] - max_logit)) / denom;
  const double delta = prob - (target[sample] == cls ? 1.0 : 0.0);
  residual_workspace[sample * out_features + cls] =
      static_cast<float>(delta / static_cast<double>(batch_size));
}

__global__ void full_row_values_kernel(
    const float* input_flat, const float* residual_workspace, int* fatal_selector_status, const int* fatal_estimator_status,
    float* values_out, long long batch_size, long long in_features,
    long long out_features, long long coordinate_count) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long flat = blockIdx.x;
  if (flat >= coordinate_count) {
    return;
  }
  const long long bias_start = out_features * in_features;
  const bool is_bias = flat >= bias_start;
  const int cls = static_cast<int>(is_bias ? flat - bias_start : flat / in_features);
  const int feature = static_cast<int>(is_bias ? 0 : flat % in_features);
  __shared__ float partial[kThreads];
  double grad = 0.0;
  for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
    const double residual =
        static_cast<double>(residual_workspace[sample * out_features + cls]);
    grad += is_bias
                ? residual
                : residual * static_cast<double>(input_flat[sample * in_features + feature]);
  }
  partial[threadIdx.x] = grad;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
    values_out[flat] = static_cast<float>(partial[0]);
  }
}

__global__ void selected_row_kernel(
    const float* input_flat, const float* residual_workspace,
    const long long* active_indices, const long long* active_count,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out, long long batch_size,
    long long in_features, long long out_features, long long coordinate_count) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > coordinate_count) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long pos = blockIdx.x;
  if (pos >= count) {
    return;
  }
  const long long flat = active_indices[pos];
  const long long bias_start = out_features * in_features;
  const bool is_bias = flat >= bias_start;
  const int cls = static_cast<int>(is_bias ? flat - bias_start : flat / in_features);
  const int feature = static_cast<int>(is_bias ? 0 : flat % in_features);
  __shared__ double partial[kThreads];
  double grad = 0.0;
  for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
    const double delta = static_cast<double>(
        residual_workspace[sample * out_features + cls]);
    grad += is_bias
                ? delta
                : delta * static_cast<double>(input_flat[sample * in_features + feature]);
  }
  partial[threadIdx.x] = grad;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
    values_out[pos] = static_cast<float>(partial[0]);
  }
}

}  // namespace

void launch_linear_selected_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace,
    at::Tensor active_indices, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  const long long batch_size = static_cast<long long>(input_flat.size(0));
  const long long in_features = static_cast<long long>(input_flat.size(1));
  const long long out_features = static_cast<long long>(logits.size(1));
  const long long coordinate_count = out_features * in_features + out_features;
  const long long active_capacity = static_cast<long long>(active_indices.numel());
  const long long validation_items =
      batch_size + batch_size * out_features + batch_size * in_features;
  validate_selected_row_inputs_kernel<<<
      static_cast<unsigned int>((validation_items + kThreads - 1) / kThreads), kThreads, 0,
      stream>>>(
      input_flat.data_ptr<float>(), logits.data_ptr<float>(),
      reinterpret_cast<const long long*>(target.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), batch_size, in_features, out_features,
      coordinate_count, active_capacity);
  validate_selected_indices_kernel<<<
      static_cast<unsigned int>(std::max(1LL, (active_capacity + kThreads - 1) / kThreads)), kThreads, 0,
      stream>>>(
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), coordinate_count, active_capacity);
  full_row_residual_kernel<<<static_cast<unsigned int>(batch_size), 32, 0, stream>>>(
      logits.data_ptr<float>(), reinterpret_cast<const long long*>(target.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), residual_workspace.data_ptr<float>(), batch_size,
      out_features);
  selected_row_kernel<<<static_cast<unsigned int>(std::max(1LL, active_capacity)), kThreads, 0, stream>>>(
      input_flat.data_ptr<float>(), residual_workspace.data_ptr<float>(),
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>(),
      batch_size, in_features, out_features, coordinate_count);
}

void launch_linear_full_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  const long long batch_size = static_cast<long long>(input_flat.size(0));
  const long long in_features = static_cast<long long>(input_flat.size(1));
  const long long out_features = static_cast<long long>(logits.size(1));
  const long long coordinate_count = out_features * in_features + out_features;
  const long long validation_items =
      batch_size + batch_size * out_features + batch_size * in_features;
  validate_full_row_inputs_kernel<<<
      static_cast<unsigned int>((validation_items + kThreads - 1) / kThreads), kThreads, 0,
      stream>>>(
      input_flat.data_ptr<float>(), logits.data_ptr<float>(),
      reinterpret_cast<const long long*>(target.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), batch_size, in_features, out_features);
  full_row_residual_kernel<<<static_cast<unsigned int>(batch_size), 32, 0, stream>>>(
      logits.data_ptr<float>(), reinterpret_cast<const long long*>(target.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), residual_workspace.data_ptr<float>(), batch_size,
      out_features);
  full_row_values_kernel<<<static_cast<unsigned int>(coordinate_count), kThreads, 0, stream>>>(
      input_flat.data_ptr<float>(), residual_workspace.data_ptr<float>(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>(), batch_size,
      in_features, out_features, coordinate_count);
}

namespace {

template <typename input_t, typename grad_t, bool mixed>
__device__ float load_linear_operand(const input_t* values, long long index);

template <>
__device__ float load_linear_operand<float, float, false>(const float* values, long long index) {
  return values[index];
}

template <>
__device__ float load_linear_operand<__half, __half, true>(const __half* values, long long index) {
  return __half2float(values[index]);
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void validate_linear_inputs_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_count,
    int* fatal_selector_status, const int* fatal_estimator_status, long long batch_size, long long in_features,
    long long out_features, long long active_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long input_total = batch_size * in_features;
  const long long grad_total = batch_size * out_features;
  if (ordinal < input_total) {
    if (!isfinite(load_linear_operand<input_t, grad_t, mixed>(input, ordinal))) {
      set_first_error(fatal_selector_status, 104);
    }
    return;
  }
  const long long shifted = ordinal - input_total;
  if (shifted < grad_total && !isfinite(load_linear_operand<grad_t, grad_t, mixed>(grad_output, shifted))) {
    set_first_error(fatal_selector_status, 103);
  }
}

__device__ long long linear_lower_bound(
    const long long* indices, long long count, long long coordinate) {
  long long first = 0;
  while (first < count) {
    const long long middle = first + (count - first) / 2;
    if (indices[middle] < coordinate) first = middle + 1;
    else count = middle;
  }
  return first;
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void selected_linear_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_indices,
    const long long* active_count, long long weight_start, long long bias_start,
    long long out_features, long long in_features, bool has_bias,
    int* fatal_selector_status, const int* fatal_estimator_status,
    float* values_out, long long batch_size, long long active_capacity, bool bias_span) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long start = bias_span ? bias_start : weight_start;
  const long long stop = start + (bias_span ? out_features : out_features * in_features);
  const long long first = linear_lower_bound(active_indices, count, start);
  const long long last = linear_lower_bound(active_indices, count, stop);
  const long long count_stride = static_cast<long long>(gridDim.x);
  for (long long pos = first + blockIdx.x; pos < last; pos += count_stride) {
    if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
    const long long flat = active_indices[pos];
    if (flat < start || flat >= stop || (pos > 0 && flat <= active_indices[pos - 1])) {
      if (threadIdx.x == 0) set_first_error(fatal_selector_status, 105);
      return;
    }
    __shared__ double partial[kThreads];
    const bool selected_weight = !bias_span;
    const bool selected_bias = bias_span && has_bias;
    double value = 0.0;
    double compensation = 0.0;
    if (selected_weight) {
      const long long local = flat - weight_start;
      const long long out = local / in_features;
      const long long feature = local - out * in_features;
      for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
        const double term = static_cast<double>(load_linear_operand<grad_t, grad_t, mixed>(
            grad_output, sample * out_features + out)) *
            static_cast<double>(load_linear_operand<input_t, grad_t, mixed>(
                input, sample * in_features + feature));
        const double corrected = term - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    } else if (selected_bias) {
      const long long out = flat - bias_start;
      for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
        const double term = static_cast<double>(load_linear_operand<grad_t, grad_t, mixed>(
            grad_output, sample * out_features + out));
        const double corrected = term - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    }
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        partial[threadIdx.x] += partial[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0 && *fatal_selector_status == 0 && *fatal_estimator_status == 0 && (selected_weight || selected_bias)) {
      values_out[pos] = static_cast<float>(partial[0] * (mixed ? (1.0 / 1024.0) : 1.0));
    }
    __syncthreads();
  }
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void selected_linear_tiled_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_indices,
    const long long* active_count, long long weight_start, long long bias_start,
    long long out_features, long long in_features, bool has_bias,
    int* fatal_selector_status, const int* fatal_estimator_status,
    float* values_out, long long batch_size, long long active_capacity, bool bias_span) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long start = bias_span ? bias_start : weight_start;
  const long long stop = start + (bias_span ? out_features : out_features * in_features);
  const long long first = linear_lower_bound(active_indices, count, start);
  const long long last = linear_lower_bound(active_indices, count, stop);
  constexpr int kItems = 2;
  constexpr int kThreadsPerItem = kThreads / kItems;
  const long long stride = static_cast<long long>(gridDim.x) * kItems;
  __shared__ double partial[kItems][kThreadsPerItem];
  for (long long tile = first + static_cast<long long>(blockIdx.x) * kItems;
       tile < last; tile += stride) {
    const int item_lane = threadIdx.x / kThreadsPerItem;
    const int lane = threadIdx.x % kThreadsPerItem;
    const long long pos = tile + item_lane;
    const bool valid = pos < last;
    const long long flat = valid ? active_indices[pos] : 0;
    if (valid && (flat < start || flat >= stop || (pos > 0 && flat <= active_indices[pos - 1]))) {
      if (threadIdx.x == 0) set_first_error(fatal_selector_status, 105);
      return;
    }
    const bool selected_weight = valid && !bias_span;
    const bool selected_bias = valid && bias_span && has_bias;
    double value = 0.0;
    double compensation = 0.0;
    if (selected_weight) {
      const long long local = flat - weight_start;
      const long long out = local / in_features;
      const long long feature = local - out * in_features;
      for (long long sample = lane; sample < batch_size; sample += kThreadsPerItem) {
        const double term = static_cast<double>(load_linear_operand<grad_t, grad_t, mixed>(
            grad_output, sample * out_features + out)) *
            static_cast<double>(load_linear_operand<input_t, grad_t, mixed>(
                input, sample * in_features + feature));
        const double corrected = term - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    } else if (selected_bias) {
      const long long out = flat - bias_start;
      for (long long sample = lane; sample < batch_size; sample += kThreadsPerItem) {
        const double term = static_cast<double>(load_linear_operand<grad_t, grad_t, mixed>(
            grad_output, sample * out_features + out));
        const double corrected = term - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    }
    partial[item_lane][lane] = value;
    __syncthreads();
    for (int reduction = kThreadsPerItem >> 1; reduction > 0; reduction >>= 1) {
      if (lane < reduction) partial[item_lane][lane] += partial[item_lane][lane + reduction];
      __syncthreads();
    }
    if (lane == 0 && valid && *fatal_selector_status == 0 && *fatal_estimator_status == 0 &&
        (selected_weight || selected_bias)) {
      values_out[pos] = static_cast<float>(partial[item_lane][0] * (mixed ? (1.0 / 1024.0) : 1.0));
    }
    __syncthreads();
  }
}

__global__ void validate_all_active_linear_kernel(
    const float* input, const float* grad_output, long long input_count,
    long long grad_count, int* selector_status, const int* estimator_status) {
  if (*selector_status != 0 || *estimator_status != 0) return;
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < input_count && !isfinite(input[index])) set_first_error(selector_status, 103);
  if (index < grad_count && !isfinite(grad_output[index])) set_first_error(selector_status, 103);
}

__global__ void all_active_linear_bias_kernel(
    const float* grad_output, float* bias_out, long long batch_size,
    long long out_features, const int* selector_status, const int* estimator_status) {
  if (*selector_status != 0 || *estimator_status != 0) return;
  __shared__ double partial[kThreads];
  for (long long out = blockIdx.x; out < out_features; out += gridDim.x) {
    double value = 0.0;
    for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x)
      value += static_cast<double>(grad_output[sample * out_features + out]);
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int reduction = blockDim.x >> 1; reduction > 0; reduction >>= 1) {
      if (threadIdx.x < reduction) partial[threadIdx.x] += partial[threadIdx.x + reduction];
      __syncthreads();
    }
    if (threadIdx.x == 0 && *selector_status == 0 && *estimator_status == 0)
      bias_out[out] = static_cast<float>(partial[0]);
    __syncthreads();
  }
}

}  // namespace

void launch_linear_selected_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  const long long batch_size = static_cast<long long>(input.size(0));
  const long long active_capacity = static_cast<long long>(active_indices.numel());
  const long long input_items =
      batch_size * (static_cast<long long>(in_features) + static_cast<long long>(out_features));
  if (input.scalar_type() == at::kHalf && grad_output.scalar_type() == at::kHalf) {
    validate_linear_inputs_kernel<__half, __half, true><<<
        static_cast<unsigned int>((input_items + kThreads - 1) / kThreads), kThreads, 0,
        stream>>>(
        reinterpret_cast<const __half*>(input.data_ptr()),
        reinterpret_cast<const __half*>(grad_output.data_ptr()),
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), batch_size, static_cast<long long>(in_features),
        static_cast<long long>(out_features), active_capacity);
    for (int span = 0; span < (has_bias ? 2 : 1); ++span) {
    selected_linear_tiled_kernel<__half, __half, true><<<
        static_cast<unsigned int>(std::max(
            1LL, std::min((active_capacity + 1) / 2, static_cast<long long>(kMaxSelectedLinearBlocks)))),
        kThreads, 0, stream>>>(
        reinterpret_cast<const __half*>(input.data_ptr()),
        reinterpret_cast<const __half*>(grad_output.data_ptr()),
        reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
        static_cast<long long>(weight_start), static_cast<long long>(bias_start),
        static_cast<long long>(out_features), static_cast<long long>(in_features),
        has_bias, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        values_out.data_ptr<float>(), batch_size, active_capacity, span == 1);
    }
    return;
  }
  validate_linear_inputs_kernel<float, float, false><<<
      static_cast<unsigned int>((input_items + kThreads - 1) / kThreads), kThreads, 0,
      stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), batch_size, static_cast<long long>(in_features),
      static_cast<long long>(out_features), active_capacity);
  for (int span = 0; span < (has_bias ? 2 : 1); ++span) {
  selected_linear_tiled_kernel<float, float, false><<<static_cast<unsigned int>(std::max(
      1LL, std::min((active_capacity + 1) / 2, static_cast<long long>(kMaxSelectedLinearBlocks)))),
      kThreads, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(),
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      static_cast<long long>(weight_start), static_cast<long long>(bias_start),
      static_cast<long long>(out_features), static_cast<long long>(in_features),
      has_bias, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      values_out.data_ptr<float>(), batch_size, active_capacity, span == 1);
  }
}

void launch_linear_all_active_bias_and_validate(
    at::Tensor input, at::Tensor grad_output, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor bias_gradient, cudaStream_t stream) {
  const auto extent = std::max(input.numel(), grad_output.numel());
  validate_all_active_linear_kernel<<<static_cast<unsigned int>((extent + kThreads - 1) / kThreads),
      kThreads, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(), input.numel(),
      grad_output.numel(), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>());
  if (bias_gradient.numel() > 0) {
    all_active_linear_bias_kernel<<<static_cast<unsigned int>(bias_gradient.numel()),
        kThreads, 0, stream>>>(
        grad_output.data_ptr<float>(), bias_gradient.data_ptr<float>(), input.size(0),
        grad_output.size(1), fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>());
  }
}

__global__ void linear_selected_input_adjoint_kernel(
    const float* grad_output, const float* weight, const long long* ordinals,
    const long long* count, int* fatal_status, float* output, long long batch_size,
    long long input_features, long long output_features, long long output_capacity) {
  if (*fatal_status != 0) return;
  const long long k = *count;
  if (k < 0 || k > 32 || 49 * k > output_capacity) {
    set_first_error(fatal_status, 101);
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = batch_size * 49 * k;
  if (ordinal >= total) return;
  const long long compact = ordinal % (49 * k);
  const long long sample = ordinal / (49 * k);
  const long long channel_position = compact / 49;
  const long long local_column = compact % 49;
  const long long channel = ordinals[channel_position];
  if (channel < 0 || channel >= 32) {
    set_first_error(fatal_status, 102);
    return;
  }
  const long long full_column = channel * 49 + local_column;
  if (full_column >= input_features) {
    set_first_error(fatal_status, 103);
    return;
  }
  double value = 0.0;
  double compensation = 0.0;
  for (long long row = 0; row < output_features; ++row) {
    value += grad_output[sample * output_features + row] *
             weight[row * input_features + full_column];
  }
  output[ordinal] = static_cast<float>(value);
}

void launch_linear_selected_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight_full, at::Tensor selected_channel_ordinals,
    at::Tensor selected_channel_count, int64_t input_features, int64_t output_features,
    at::Tensor fatal_selector_status, at::Tensor output_compact, cudaStream_t stream) {
  constexpr int threads = 256;
  const long long total = static_cast<long long>(grad_output.size(0)) * 49 * 32;
  linear_selected_input_adjoint_kernel<<<static_cast<int>((total + threads - 1) / threads), threads, 0, stream>>>(
      grad_output.data_ptr<float>(), weight_full.data_ptr<float>(),
      reinterpret_cast<const long long*>(selected_channel_ordinals.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(selected_channel_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), output_compact.data_ptr<float>(),
      static_cast<long long>(grad_output.size(0)), input_features, output_features,
      static_cast<long long>(output_compact.size(1)));
}

__global__ void prepare_exact_output_kernel(
    float* exact_values, long long capacity, const int* fatal_selector_status,
    const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  for (long long index = blockIdx.x * blockDim.x + threadIdx.x;
       index < capacity; index += blockDim.x * gridDim.x) {
    exact_values[index] = NAN;
  }
}

void launch_prepare_exact_output_out(
    at::Tensor exact_values, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, cudaStream_t stream) {
  prepare_exact_output_kernel<<<256, 256, 0, stream>>>(
      exact_values.data_ptr<float>(), static_cast<long long>(exact_values.numel()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
}

__global__ void validate_exact_values_kernel(
    const float* exact_values, long long capacity, const long long* active_count,
    int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *active_count;
  if (count < 0 || count > capacity) {
    set_first_error(fatal_selector_status, 8);
    return;
  }
  for (long long index = blockIdx.x * blockDim.x + threadIdx.x;
       index < count; index += blockDim.x * gridDim.x) {
    if (!isfinite(exact_values[index])) set_first_error(fatal_selector_status, 8);
  }
}

void launch_validate_exact_values_out(
    at::Tensor exact_values, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, cudaStream_t stream) {
  validate_exact_values_kernel<<<256, 256, 0, stream>>>(
      exact_values.data_ptr<float>(), static_cast<long long>(exact_values.numel()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
}

__global__ void host_estimator_count_gate_kernel(
    const long long* active, const long long* dormant, long long dimension,
    int* selector_status, const int* estimator_status, long long* gated_active,
    long long* gated_dormant) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  *gated_active = 0;
  *gated_dormant = 0;
  if (*selector_status != 0 || *estimator_status != 0) return;
  if (*active <= 0 || *active > dimension || *dormant < 0 ||
      *dormant != dimension - *active) {
    set_first_error(selector_status, 8);
    return;
  }
  *gated_active = *active;
  *gated_dormant = *dormant;
}

void launch_host_estimator_count_gate_out(
    at::Tensor active, at::Tensor dormant, int64_t dimension, at::Tensor selector_status,
    at::Tensor estimator_status, at::Tensor gated_active, at::Tensor gated_dormant, cudaStream_t stream) {
  host_estimator_count_gate_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(active.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant.data_ptr<int64_t>()), dimension,
      selector_status.data_ptr<int>(), estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(gated_active.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(gated_dormant.data_ptr<int64_t>()));
}

__global__ void warmup_range_update_kernel(const float* values, double* minimum, double* maximum,
                                           long long dimension, const int* selector_status,
                                           const int* estimator_status) {
  if (*selector_status != 0 || *estimator_status != 0) return;
  const long long index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= dimension) return;
  const double value = static_cast<double>(values[index]);
  if (!isfinite(value)) {
    minimum[index] = NAN;
    maximum[index] = NAN;
  } else if (isfinite(minimum[index]) || isinf(minimum[index])) {
    minimum[index] = fmin(minimum[index], value);
    maximum[index] = fmax(maximum[index], value);
  }
}

__global__ void warmup_range_check_kernel(const double* minimum, const double* maximum,
                                          long long dimension, int* selector_status,
                                          const int* estimator_status) {
  if (*selector_status != 0 || *estimator_status != 0) return;
  const long long index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < dimension && (!isfinite(minimum[index]) || !isfinite(maximum[index]) ||
                            !(maximum[index] > minimum[index]))) {
    set_first_error(selector_status, 8);
  }
}

void launch_warmup_range_update_out(at::Tensor values, at::Tensor minimum, at::Tensor maximum,
                                    at::Tensor selector_status, at::Tensor estimator_status, cudaStream_t stream) {
  const int threads = 256;
  warmup_range_update_kernel<<<(values.numel() + threads - 1) / threads, threads, 0, stream>>>(
      values.data_ptr<float>(), minimum.data_ptr<double>(), maximum.data_ptr<double>(),
      values.numel(), selector_status.data_ptr<int>(), estimator_status.data_ptr<int>());
}

void launch_warmup_range_check_out(at::Tensor minimum, at::Tensor maximum,
                                   at::Tensor selector_status, at::Tensor estimator_status, cudaStream_t stream) {
  const int threads = 256;
  warmup_range_check_kernel<<<(minimum.numel() + threads - 1) / threads, threads, 0, stream>>>(
      minimum.data_ptr<double>(), maximum.data_ptr<double>(), minimum.numel(), selector_status.data_ptr<int>(),
      estimator_status.data_ptr<int>());
}

}  // namespace cat::linear

// Conv2d selected output-channel CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <math.h>

namespace cat::convolution {

namespace {

constexpr int kMaxSelectedConv2dBlocks = 65535;
constexpr int kSelectedConvTileItems = 2;
constexpr int kSelectedConvThreads = 256;
constexpr int kSelectedConvThreadsPerItem = kSelectedConvThreads / kSelectedConvTileItems;

__global__ void selected_conv2d_kernel(
    const float* input, const float* grad_output, const long long* active_indices,
    const long long* active_count, long long weight_start,
    long long bias_start,
    long long out_channels, long long kernel_h, long long kernel_w, long long stride_h,
    long long stride_w, long long padding_h, long long padding_w, long long dilation_h,
    long long dilation_w, long long groups, bool has_bias, int* fatal_selector_status, const int* fatal_estimator_status,
    float* values_out, long long batch_size, long long in_channels, long long input_h,
    long long input_w, long long output_h, long long output_w, long long values_capacity,
    long long active_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long in_channels_per_group = in_channels / groups;
  const long long out_channels_per_group = out_channels / groups;
  const long long weight_channel_size = in_channels_per_group * kernel_h * kernel_w;
  const long long weight_stop = weight_start + out_channels * weight_channel_size;
  const long long bias_stop = bias_start + out_channels;
  const long long count = *active_count;
  const long long weight_begin = cat::selected::lower_bound(active_indices, count, weight_start);
  const long long weight_end = cat::selected::lower_bound(active_indices, count, weight_stop);
  const long long bias_begin = has_bias ? cat::selected::lower_bound(active_indices, count, bias_start) : 0;
  const long long bias_end = has_bias ? cat::selected::lower_bound(active_indices, count, bias_stop) : 0;
  const long long weight_count = weight_end - weight_begin;
  const long long selected_count = weight_count + bias_end - bias_begin;
  const int item_lane = threadIdx.x / kSelectedConvThreadsPerItem;
  const int lane = threadIdx.x % kSelectedConvThreadsPerItem;
  const long long output_plane = output_h * output_w;
  const long long sample_values = batch_size * output_plane;
  __shared__ double partial[kSelectedConvTileItems][kSelectedConvThreadsPerItem];
  for (long long tile_base = static_cast<long long>(blockIdx.x) * kSelectedConvTileItems;
       tile_base < selected_count;
       tile_base += static_cast<long long>(gridDim.x) * kSelectedConvTileItems) {
    const long long item = tile_base + item_lane;
    const bool valid = item < selected_count;
    const long long pos = valid
        ? (item < weight_count ? weight_begin + item : bias_begin + item - weight_count)
        : 0;
    const long long flat = valid ? active_indices[pos] : 0;
    double value = 0.0;
    double compensation = 0.0;
    if (valid && flat >= weight_start && flat < weight_stop) {
      const long long local = flat - weight_start;
      const long long out_channel = local / weight_channel_size;
      const long long weight_remainder = local - out_channel * weight_channel_size;
      const long long group_input_channel = weight_remainder / (kernel_h * kernel_w);
      const long long kernel_remainder =
          weight_remainder - group_input_channel * kernel_h * kernel_w;
      const long long kh = kernel_remainder / kernel_w;
      const long long kw = kernel_remainder - kh * kernel_w;
      const long long group = out_channel / out_channels_per_group;
      const long long in_channel = group * in_channels_per_group + group_input_channel;
      for (long long ordinal = lane; ordinal < sample_values; ordinal += kSelectedConvThreadsPerItem) {
        const long long sample = ordinal / output_plane;
        const long long output_position = ordinal - sample * output_plane;
        const long long oh = output_position / output_w;
        const long long ow = output_position - oh * output_w;
        const long long ih = oh * stride_h - padding_h + kh * dilation_h;
        if (ih < 0 || ih >= input_h) continue;
        const long long iw = ow * stride_w - padding_w + kw * dilation_w;
        if (iw < 0 || iw >= input_w) continue;
        const long long out_offset =
            ((sample * out_channels + out_channel) * output_h + oh) * output_w + ow;
        const long long input_offset =
            ((sample * in_channels + in_channel) * input_h + ih) * input_w + iw;
        const double term = static_cast<double>(fmaf(grad_output[out_offset], input[input_offset], 0.0f));
        const double corrected = term - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    } else if (valid && has_bias && flat >= bias_start && flat < bias_stop) {
      const long long out_channel = flat - bias_start;
      for (long long ordinal = lane; ordinal < sample_values; ordinal += kSelectedConvThreadsPerItem) {
        const long long sample = ordinal / output_plane;
        const long long output_position = ordinal - sample * output_plane;
        const long long oh = output_position / output_w;
        const long long ow = output_position - oh * output_w;
        const long long out_offset =
            ((sample * out_channels + out_channel) * output_h + oh) * output_w + ow;
        const double corrected = static_cast<double>(grad_output[out_offset]) - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    }
    partial[item_lane][lane] = value;
    __syncthreads();
    for (int reduction = kSelectedConvThreadsPerItem >> 1; reduction > 0; reduction >>= 1) {
      if (lane < reduction) {
        partial[item_lane][lane] += partial[item_lane][lane + reduction];
      }
      __syncthreads();
    }
    if (lane == 0 && valid && *fatal_selector_status == 0 && *fatal_estimator_status == 0 &&
        ((flat >= weight_start && flat < weight_stop) ||
         (has_bias && flat >= bias_start && flat < bias_stop))) {
      values_out[pos] = static_cast<float>(partial[item_lane][0]);
    }
    __syncthreads();
  }
}

__global__ void all_active_conv2d_kernel(
    const float* input, const float* grad_output, long long coordinate_count,
    long long work_start, long long work_stop,
    long long weight_start, long long bias_start, long long out_channels,
    long long kernel_h, long long kernel_w, long long stride_h, long long stride_w,
    long long padding_h, long long padding_w, long long dilation_h, long long dilation_w,
    long long groups, bool has_bias, int* fatal_selector_status, const int* fatal_estimator_status, float* values_out,
    long long batch_size, long long in_channels, long long input_h, long long input_w,
    long long output_h, long long output_w) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long in_channels_per_group = in_channels / groups;
  const long long out_channels_per_group = out_channels / groups;
  const long long weight_channel_size = in_channels_per_group * kernel_h * kernel_w;
  const long long weight_stop = weight_start + out_channels * weight_channel_size;
  const long long bias_stop = bias_start + out_channels;
  constexpr int kThreads = 256;
  const long long flat = work_start + static_cast<long long>(blockIdx.x);
  if (flat >= work_stop) return;
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long output_plane = output_h * output_w;
  const long long sample_values = batch_size * output_plane;
  __shared__ double partial[kThreads];
  double value = 0.0;
  double compensation = 0.0;
  if (flat >= weight_start && flat < weight_stop) {
    const long long local = flat - weight_start;
    const long long out_channel = local / weight_channel_size;
    const long long weight_remainder = local - out_channel * weight_channel_size;
    const long long group_input_channel = weight_remainder / (kernel_h * kernel_w);
    const long long kernel_remainder =
        weight_remainder - group_input_channel * kernel_h * kernel_w;
    const long long kh = kernel_remainder / kernel_w;
    const long long kw = kernel_remainder - kh * kernel_w;
    const long long group = out_channel / out_channels_per_group;
    const long long in_channel = group * in_channels_per_group + group_input_channel;
    for (long long ordinal = threadIdx.x; ordinal < sample_values; ordinal += blockDim.x) {
      const long long sample = ordinal / output_plane;
      const long long output_position = ordinal - sample * output_plane;
      const long long oh = output_position / output_w;
      const long long ow = output_position - oh * output_w;
      const long long ih = oh * stride_h - padding_h + kh * dilation_h;
      if (ih < 0 || ih >= input_h) continue;
      const long long iw = ow * stride_w - padding_w + kw * dilation_w;
      if (iw < 0 || iw >= input_w) continue;
      const long long out_offset =
          ((sample * out_channels + out_channel) * output_h + oh) * output_w + ow;
      const long long input_offset =
          ((sample * in_channels + in_channel) * input_h + ih) * input_w + iw;
      const float grad = grad_output[out_offset];
      const float input_value = input[input_offset];
      if (!isfinite(grad) || !isfinite(input_value)) {
        if (*fatal_estimator_status == 0) atomicCAS(fatal_selector_status, 0, 121);
        continue;
      }
      const double term = static_cast<double>(fmaf(grad, input_value, 0.0f));
      const double corrected = term - compensation;
      const double updated = value + corrected;
      compensation = (updated - value) - corrected;
      value = updated;
    }
  } else if (has_bias && flat >= bias_start && flat < bias_stop) {
    const long long out_channel = flat - bias_start;
    for (long long ordinal = threadIdx.x; ordinal < sample_values; ordinal += blockDim.x) {
      const long long sample = ordinal / output_plane;
      const long long output_position = ordinal - sample * output_plane;
      const long long oh = output_position / output_w;
      const long long ow = output_position - oh * output_w;
      const long long out_offset =
          ((sample * out_channels + out_channel) * output_h + oh) * output_w + ow;
      const float grad = grad_output[out_offset];
      if (!isfinite(grad)) {
        if (*fatal_estimator_status == 0) atomicCAS(fatal_selector_status, 0, 121);
        continue;
      }
      const double corrected = static_cast<double>(grad) - compensation;
      const double updated = value + corrected;
      compensation = (updated - value) - corrected;
      value = updated;
    }
  }
  partial[threadIdx.x] = value;
  __syncthreads();
  for (int reduction = blockDim.x >> 1; reduction > 0; reduction >>= 1) {
    if (threadIdx.x < reduction) {
      partial[threadIdx.x] += partial[threadIdx.x + reduction];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && *fatal_selector_status == 0 && *fatal_estimator_status == 0 &&
      ((flat >= weight_start && flat < weight_stop) ||
       (has_bias && flat >= bias_start && flat < bias_stop))) {
      values_out[flat] = static_cast<float>(partial[0]);
  }
}

__global__ void all_active_bias_kernel(
    const float* grad_output, float* values_out, long long batch_size,
    long long out_channels, long long output_h, long long output_w,
    int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long channel = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= out_channels) return;
  double value = 0.0;
  double compensation = 0.0;
  for (long long sample = 0; sample < batch_size; ++sample) {
    for (long long oh = 0; oh < output_h; ++oh) {
      for (long long ow = 0; ow < output_w; ++ow) {
        const long long offset =
            ((sample * out_channels + channel) * output_h + oh) * output_w + ow;
        const float gradient = grad_output[offset];
        if (!isfinite(gradient)) {
          atomicCAS(fatal_selector_status, 0, 121);
          return;
        }
        const double term = static_cast<double>(gradient);
        const double corrected = term - compensation;
        const double updated = value + corrected;
        compensation = (updated - value) - corrected;
        value = updated;
      }
    }
  }
  values_out[channel] = static_cast<float>(value);
}

namespace cudnn_filter {

using Handle = void*;
using Status = int;

using CreateHandle = Status (*)(Handle*);
using DestroyHandle = Status (*)(Handle);
using SetStream = Status (*)(Handle, cudaStream_t);
using BackendCreate = decltype(&cudnnBackendCreateDescriptor);
using BackendDestroy = decltype(&cudnnBackendDestroyDescriptor);
using BackendSetAttribute = decltype(&cudnnBackendSetAttribute);
using BackendFinalize = decltype(&cudnnBackendFinalize);
using BackendGetAttribute = decltype(&cudnnBackendGetAttribute);
using BackendExecute = decltype(&cudnnBackendExecute);
struct Functions {
  CreateHandle create_handle;
  DestroyHandle destroy_handle;
  SetStream set_stream;
  BackendCreate backend_create;
  BackendDestroy backend_destroy;
  BackendSetAttribute backend_set_attribute;
  BackendFinalize backend_finalize;
  BackendGetAttribute backend_get_attribute;
  BackendExecute backend_execute;
};

struct WorkspaceQuery {
  size_t bytes;
  int64_t plan_token;
};

constexpr size_t kWorkspaceAlignment = 256;

size_t aligned_workspace_offset(size_t bytes) {
  return (bytes + kWorkspaceAlignment - 1) & ~(kWorkspaceAlignment - 1);
}

struct ResourceKey {
  int device;
  std::uintptr_t stream;
  int64_t batch;
  int64_t input_channels;
  int64_t input_h;
  int64_t input_w;
  int64_t output_channels;
  int64_t kernel_h;
  int64_t kernel_w;
  int64_t stride_h;
  int64_t stride_w;
  int64_t padding_h;
  int64_t padding_w;
  int64_t dilation_h;
  int64_t dilation_w;
  int64_t groups;

  bool operator==(const ResourceKey& other) const {
    return device == other.device && stream == other.stream &&
           batch == other.batch && input_channels == other.input_channels &&
           input_h == other.input_h && input_w == other.input_w &&
           output_channels == other.output_channels && kernel_h == other.kernel_h &&
           kernel_w == other.kernel_w && stride_h == other.stride_h &&
           stride_w == other.stride_w && padding_h == other.padding_h &&
           padding_w == other.padding_w && dilation_h == other.dilation_h &&
           dilation_w == other.dilation_w && groups == other.groups;
  }
};

struct ResourceKeyHash {
  size_t operator()(const ResourceKey& key) const {
    size_t result = std::hash<int>{}(key.device);
    const auto combine = [&result](size_t value) {
      result ^= value + static_cast<size_t>(0x9e3779b9) + (result << 6) + (result >> 2);
    };
    combine(std::hash<std::uintptr_t>{}(key.stream));
    combine(std::hash<int64_t>{}(key.batch));
    combine(std::hash<int64_t>{}(key.input_channels));
    combine(std::hash<int64_t>{}(key.input_h));
    combine(std::hash<int64_t>{}(key.input_w));
    combine(std::hash<int64_t>{}(key.output_channels));
    combine(std::hash<int64_t>{}(key.kernel_h));
    combine(std::hash<int64_t>{}(key.kernel_w));
    combine(std::hash<int64_t>{}(key.stride_h));
    combine(std::hash<int64_t>{}(key.stride_w));
    combine(std::hash<int64_t>{}(key.padding_h));
    combine(std::hash<int64_t>{}(key.padding_w));
    combine(std::hash<int64_t>{}(key.dilation_h));
    combine(std::hash<int64_t>{}(key.dilation_w));
    combine(std::hash<int64_t>{}(key.groups));
    return result;
  }
};

#ifdef _WIN32
using Module = HMODULE;
Module load_module(const char* name) {
  Module module = GetModuleHandleA(name);
  if (module == nullptr) module = LoadLibraryA(name);
  TORCH_CHECK(module != nullptr, "CAT all-active cuDNN acquisition could not load ", name);
  return module;
}
template <typename Function>
Function load_symbol(Module module, const char* name) {
  auto value = GetProcAddress(module, name);
  TORCH_CHECK(value != nullptr, "CAT all-active cuDNN acquisition is missing ", name);
  return reinterpret_cast<Function>(value);
}
#else
using Module = void*;
Module load_module(const char* name) {
  Module module = dlopen(name, RTLD_NOW | RTLD_LOCAL);
  TORCH_CHECK(module != nullptr, "CAT all-active cuDNN acquisition could not load ", name);
  return module;
}
template <typename Function>
Function load_symbol(Module module, const char* name) {
  auto value = dlsym(module, name);
  TORCH_CHECK(value != nullptr, "CAT all-active cuDNN acquisition is missing ", name);
  return reinterpret_cast<Function>(value);
}
#endif

Functions& functions() {
  static Functions value = [] {
#ifdef _WIN32
    Module base = load_module("cudnn64_9.dll");
    Module graph = load_module("cudnn_graph64_9.dll");
#else
    Module base = load_module("libcudnn.so.9");
    Module graph = load_module("libcudnn_graph.so.9");
#endif
    return Functions{
        load_symbol<CreateHandle>(base, "cudnnCreate"),
        load_symbol<DestroyHandle>(base, "cudnnDestroy"),
        load_symbol<SetStream>(base, "cudnnSetStream"),
        load_symbol<BackendCreate>(graph, "cudnnBackendCreateDescriptor"),
        load_symbol<BackendDestroy>(graph, "cudnnBackendDestroyDescriptor"),
        load_symbol<BackendSetAttribute>(graph, "cudnnBackendSetAttribute"),
        load_symbol<BackendFinalize>(graph, "cudnnBackendFinalize"),
        load_symbol<BackendGetAttribute>(graph, "cudnnBackendGetAttribute"),
        load_symbol<BackendExecute>(graph, "cudnnBackendExecute"),
    };
  }();
  return value;
}

void check(Status status, const char* operation);

struct CachedResource {
  Handle handle = nullptr;
  std::vector<cudnnBackendDescriptor_t> descriptors;
  cudnnBackendDescriptor_t x = nullptr;
  cudnnBackendDescriptor_t dy = nullptr;
  cudnnBackendDescriptor_t dw = nullptr;
  cudnnBackendDescriptor_t convolution = nullptr;
  cudnnBackendDescriptor_t operation = nullptr;
  cudnnBackendDescriptor_t operation_graph = nullptr;
  cudnnBackendDescriptor_t engine_config = nullptr;
  cudnnBackendDescriptor_t execution_plan = nullptr;
  int64_t plan_token = -1;
  size_t workspace_bytes = 0;
};

void destroy_resource(CachedResource& resource) {
  auto& api = functions();
  for (auto descriptor = resource.descriptors.rbegin(); descriptor != resource.descriptors.rend(); ++descriptor) {
    if (*descriptor != nullptr) api.backend_destroy(*descriptor);
  }
  if (resource.handle != nullptr) api.destroy_handle(resource.handle);
  resource = {};
}

struct ThreadLocalResources {
  std::unordered_map<ResourceKey, CachedResource, ResourceKeyHash> resources;

  ~ThreadLocalResources() {
    for (auto& entry : resources) {
      destroy_resource(entry.second);
    }
  }
};

thread_local ThreadLocalResources thread_local_resources;

ResourceKey resource_key(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream) {
  int device = -1;
  TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess,
              "CAT all-active cuDNN could not query the current CUDA device");
  return ResourceKey{
      device,
      reinterpret_cast<std::uintptr_t>(stream),
      batch,
      input_channels,
      input_h,
      input_w,
      output_channels,
      kernel_h,
      kernel_w,
      stride_h,
      stride_w,
      padding_h,
      padding_w,
      dilation_h,
      dilation_w,
      groups,
  };
}

void check(Status status, const char* operation) {
  TORCH_CHECK(status == 0, "CAT all-active cuDNN operation failed at ", operation,
              " with status ", status);
}

template <typename Value>
void set_backend_attribute(
    cudnnBackendDescriptor_t descriptor,
    cudnnBackendAttributeName_t name,
    cudnnBackendAttributeType_t type,
    int64_t count,
    const Value* value,
    const char* operation) {
  check(functions().backend_set_attribute(descriptor, name, type, count, value), operation);
}

cudnnBackendDescriptor_t create_backend_descriptor(
    cudnnBackendDescriptorType_t type,
    CachedResource& resource,
    const char* operation) {
  cudnnBackendDescriptor_t descriptor = nullptr;
  check(functions().backend_create(type, &descriptor), operation);
  resource.descriptors.push_back(descriptor);
  return descriptor;
}

void finalise_backend_descriptor(cudnnBackendDescriptor_t descriptor, const char* operation) {
  check(functions().backend_finalize(descriptor), operation);
}

bool has_forbidden_numerical_note(cudnnBackendDescriptor_t engine_config, CachedResource& resource) {
  cudnnBackendDescriptor_t engine = create_backend_descriptor(
      CUDNN_BACKEND_ENGINE_DESCRIPTOR, resource, "create backend engine descriptor");
  int64_t engine_count = 0;
  check(functions().backend_get_attribute(
            engine_config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            1, &engine_count, &engine),
        "query backend engine descriptor");
  TORCH_CHECK(engine_count == 1, "CAT all-active cuDNN returned an incomplete engine configuration");
  cudnnBackendNumericalNote_t notes[CUDNN_NUMERICAL_NOTE_TYPE_COUNT]{};
  int64_t note_count = 0;
  check(functions().backend_get_attribute(
            engine, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE, CUDNN_TYPE_NUMERICAL_NOTE,
            CUDNN_NUMERICAL_NOTE_TYPE_COUNT, &note_count, notes),
        "query backend engine numerical notes");
  for (int64_t index = 0; index < note_count; ++index) {
    switch (notes[index]) {
      case CUDNN_NUMERICAL_NOTE_TENSOR_CORE:
      case CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS:
      case CUDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION:
      case CUDNN_NUMERICAL_NOTE_FFT:
      case CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC:
      case CUDNN_NUMERICAL_NOTE_WINOGRAD:
      case CUDNN_NUMERICAL_NOTE_WINOGRAD_TILE_4x4:
      case CUDNN_NUMERICAL_NOTE_WINOGRAD_TILE_6x6:
      case CUDNN_NUMERICAL_NOTE_WINOGRAD_TILE_13x13:
        return true;
      default:
        break;
    }
  }
  return false;
}

CachedResource& acquire_resource(const ResourceKey& key, cudaStream_t stream) {
  auto& api = functions();
  auto [entry, inserted] = thread_local_resources.resources.try_emplace(key);
  CachedResource& resource = entry->second;
  if (!inserted) {
    check(api.set_stream(resource.handle, stream), "cudnnSetStream");
    return resource;
  }
  try {
    check(api.create_handle(&resource.handle), "cudnnCreate");
    check(api.set_stream(resource.handle, stream), "cudnnSetStream");
    const int output_h = static_cast<int>(
        (key.input_h + 2 * key.padding_h - key.dilation_h * (key.kernel_h - 1) - 1) /
            key.stride_h +
        1);
    const int output_w = static_cast<int>(
        (key.input_w + 2 * key.padding_w - key.dilation_w * (key.kernel_w - 1) - 1) /
            key.stride_w +
        1);
    const int64_t x_dimensions[] = {key.batch, key.input_channels, key.input_h, key.input_w};
    const int64_t x_strides[] = {
        key.input_channels * key.input_h * key.input_w,
        key.input_h * key.input_w,
        key.input_w,
        1,
    };
    const int64_t dy_dimensions[] = {key.batch, key.output_channels, output_h, output_w};
    const int64_t dy_strides[] = {key.output_channels * output_h * output_w,
                                  output_h * output_w, output_w, 1};
    const int64_t dw_dimensions[] = {key.output_channels, key.input_channels / key.groups,
                                    key.kernel_h, key.kernel_w};
    const int64_t dw_strides[] = {key.input_channels / key.groups * key.kernel_h * key.kernel_w,
                                  key.kernel_h * key.kernel_w, key.kernel_w, 1};
    const cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
    const int64_t byte_alignment = 16;
    const int64_t x_uid = 1;
    const int64_t dy_uid = 2;
    const int64_t dw_uid = 3;
    resource.x = create_backend_descriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, resource, "create X tensor");
    set_backend_attribute(resource.x, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1,
                          &data_type, "set X data type");
    set_backend_attribute(resource.x, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4,
                          x_dimensions, "set X dimensions");
    set_backend_attribute(resource.x, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4,
                          x_strides, "set X strides");
    set_backend_attribute(resource.x, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1,
                          &x_uid, "set X UID");
    set_backend_attribute(resource.x, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1,
                          &byte_alignment, "set X alignment");
    finalise_backend_descriptor(resource.x, "finalise X tensor");
    resource.dy = create_backend_descriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, resource, "create dY tensor");
    set_backend_attribute(resource.dy, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1,
                          &data_type, "set dY data type");
    set_backend_attribute(resource.dy, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4,
                          dy_dimensions, "set dY dimensions");
    set_backend_attribute(resource.dy, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4,
                          dy_strides, "set dY strides");
    set_backend_attribute(resource.dy, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1,
                          &dy_uid, "set dY UID");
    set_backend_attribute(resource.dy, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1,
                          &byte_alignment, "set dY alignment");
    finalise_backend_descriptor(resource.dy, "finalise dY tensor");
    resource.dw = create_backend_descriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, resource, "create dW tensor");
    set_backend_attribute(resource.dw, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1,
                          &data_type, "set dW data type");
    set_backend_attribute(resource.dw, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4,
                          dw_dimensions, "set dW dimensions");
    set_backend_attribute(resource.dw, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4,
                          dw_strides, "set dW strides");
    set_backend_attribute(resource.dw, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1,
                          &dw_uid, "set dW UID");
    set_backend_attribute(resource.dw, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1,
                          &byte_alignment, "set dW alignment");
    finalise_backend_descriptor(resource.dw, "finalise dW tensor");
    resource.convolution = create_backend_descriptor(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR,
                                                     resource, "create convolution descriptor");
    const int64_t spatial_dims = 2;
    const int64_t padding[] = {key.padding_h, key.padding_w};
    const int64_t stride[] = {key.stride_h, key.stride_w};
    const int64_t dilation[] = {key.dilation_h, key.dilation_w};
    const cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_COMP_TYPE,
                          CUDNN_TYPE_DATA_TYPE, 1, &data_type, "set convolution compute type");
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_CONV_MODE,
                          CUDNN_TYPE_CONVOLUTION_MODE, 1, &mode, "set convolution mode");
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,
                          CUDNN_TYPE_INT64, 1, &spatial_dims, "set convolution dimensions");
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,
                          CUDNN_TYPE_INT64, 2, padding, "set convolution padding");
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,
                          CUDNN_TYPE_INT64, 2, padding, "set convolution post-padding");
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,
                          CUDNN_TYPE_INT64, 2, stride, "set convolution stride");
    set_backend_attribute(resource.convolution, CUDNN_ATTR_CONVOLUTION_DILATIONS,
                          CUDNN_TYPE_INT64, 2, dilation, "set convolution dilation");
    finalise_backend_descriptor(resource.convolution, "finalise convolution descriptor");
    resource.operation = create_backend_descriptor(
        CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR, resource,
        "create backward-filter operation");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    set_backend_attribute(resource.operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resource.x, "set backward-filter X");
    set_backend_attribute(resource.operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resource.dy, "set backward-filter dY");
    set_backend_attribute(resource.operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resource.dw, "set backward-filter dW");
    set_backend_attribute(resource.operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resource.convolution,
                          "set backward-filter convolution");
    set_backend_attribute(resource.operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA,
                          CUDNN_TYPE_FLOAT, 1, &alpha, "set backward-filter alpha");
    set_backend_attribute(resource.operation, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA,
                          CUDNN_TYPE_FLOAT, 1, &beta, "set backward-filter beta");
    finalise_backend_descriptor(resource.operation, "finalise backward-filter operation");
    resource.operation_graph = create_backend_descriptor(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR,
                                                         resource, "create operation graph");
    cudnnHandle_t backend_handle = reinterpret_cast<cudnnHandle_t>(resource.handle);
    cudnnBackendDescriptor_t operations[] = {resource.operation};
    set_backend_attribute(resource.operation_graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                          CUDNN_TYPE_HANDLE, 1, &backend_handle, "set operation graph handle");
    set_backend_attribute(resource.operation_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, operations, "set operation graph operations");
    finalise_backend_descriptor(resource.operation_graph, "finalise operation graph");
    cudnnBackendDescriptor_t heuristics = create_backend_descriptor(
        CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, resource, "create engine heuristics");
    const cudnnBackendHeurMode_t heuristic_mode = CUDNN_HEUR_MODE_INSTANT;
    set_backend_attribute(heuristics, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1,
                          &heuristic_mode, "set engine heuristic mode");
    set_backend_attribute(heuristics, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resource.operation_graph,
                          "set engine heuristic graph");
    finalise_backend_descriptor(heuristics, "finalise engine heuristics");
    int64_t result_count = 0;
    check(api.backend_get_attribute(heuristics, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &result_count, nullptr),
          "query engine heuristic count");
    TORCH_CHECK(result_count > 0, "CAT all-active cuDNN returned no backend engine configurations");
    std::vector<cudnnBackendDescriptor_t> results;
    results.reserve(result_count);
    for (int64_t index = 0; index < result_count; ++index) {
      results.push_back(create_backend_descriptor(
          CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, resource, "create engine configuration"));
    }
    check(api.backend_get_attribute(heuristics, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                    CUDNN_TYPE_BACKEND_DESCRIPTOR, result_count, &result_count,
                                    results.data()),
          "query engine heuristic results");
    for (cudnnBackendDescriptor_t candidate : results) {
      if (!has_forbidden_numerical_note(candidate, resource)) {
        resource.engine_config = candidate;
        break;
      }
    }
    TORCH_CHECK(resource.engine_config != nullptr,
                "CAT all-active cuDNN returned no strict FP32 backend engine configuration");
    resource.execution_plan = create_backend_descriptor(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR,
                                                        resource, "create execution plan");
    set_backend_attribute(resource.execution_plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                          CUDNN_TYPE_HANDLE, 1, &backend_handle, "set execution plan handle");
    set_backend_attribute(resource.execution_plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &resource.engine_config,
                          "set execution plan configuration");
    finalise_backend_descriptor(resource.execution_plan, "finalise execution plan");
    int64_t workspace_bytes = 0;
    int64_t workspace_count = 1;
    check(api.backend_get_attribute(resource.execution_plan,
                                    CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                    CUDNN_TYPE_INT64, 1, &workspace_count, &workspace_bytes),
          "query execution plan workspace");
    resource.workspace_bytes = static_cast<size_t>(workspace_bytes);
    static int64_t next_plan_token = 1;
    resource.plan_token = next_plan_token++;
  } catch (...) {
    destroy_resource(resource);
    thread_local_resources.resources.erase(key);
    throw;
  }
  return resource;
}

WorkspaceQuery query(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream) {
  const ResourceKey key = resource_key(
      batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups, stream);
  const CachedResource& resource = acquire_resource(key, stream);
  return WorkspaceQuery{resource.workspace_bytes, resource.plan_token};
}

size_t workspace_bytes(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream) {
  return query(batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
               stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
               stream).bytes;
}

int64_t algorithm(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream) {
  return query(batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
               stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups,
               stream).plan_token;
}

void run(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t weight_start, int64_t bias_start, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, bool has_bias, int64_t algorithm, at::Tensor values_out, at::Tensor workspace,
    at::Tensor active_indices, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    cudaStream_t stream) {
  auto& api = functions();
  const ResourceKey key = resource_key(
      input.size(0), input.size(1), input.size(2), input.size(3), weight.size(0),
      weight.size(2), weight.size(3), stride_h, stride_w, padding_h, padding_w,
      dilation_h, dilation_w, groups, stream);
  auto resource_entry = thread_local_resources.resources.find(key);
  TORCH_CHECK(resource_entry != thread_local_resources.resources.end(),
              "CAT all-active cuDNN filter-gradient plan token is not prepared for this stream and geometry");
  CachedResource& resource = resource_entry->second;
  TORCH_CHECK(algorithm == resource.plan_token,
              "CAT all-active cuDNN filter-gradient plan token does not match setup resource");
  TORCH_CHECK(input.is_contiguous() && grad_output.is_contiguous() && weight.is_contiguous(),
              "CAT all-active cuDNN filter-gradient requires contiguous tensors");
  TORCH_CHECK(workspace.numel() >= resource.workspace_bytes,
              "CAT all-active cuDNN workspace is undersized. Required ",
              resource.workspace_bytes, " bytes, received ", workspace.numel(), " bytes");
  const size_t scratch_offset = aligned_workspace_offset(resource.workspace_bytes);
  const size_t scratch_bytes = weight.numel() * sizeof(float);
  TORCH_CHECK(workspace.numel() >= scratch_offset + scratch_bytes,
              "CAT all-active cuDNN workspace is missing guarded publication storage");
  cudnnBackendDescriptor_t variant_pack = nullptr;
  check(api.backend_create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &variant_pack),
        "create backend variant pack");
  const int64_t unique_ids[] = {1, 2, 3};
  void* data_pointers[] = {
      input.data_ptr<float>(),
      grad_output.data_ptr<float>(),
      reinterpret_cast<float*>(static_cast<char*>(workspace.data_ptr()) + scratch_offset),
  };
  void* workspace_pointer = workspace.data_ptr();
  check(api.backend_set_attribute(variant_pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                 CUDNN_TYPE_INT64, 3, unique_ids),
        "set backend variant pack UIDs");
  check(api.backend_set_attribute(variant_pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                 CUDNN_TYPE_VOID_PTR, 3, data_pointers),
        "set backend variant pack pointers");
  check(api.backend_set_attribute(variant_pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                                 CUDNN_TYPE_VOID_PTR, 1, &workspace_pointer),
        "set backend variant pack workspace");
  check(api.backend_finalize(variant_pack), "finalise backend variant pack");
  check(api.backend_execute(reinterpret_cast<cudnnHandle_t>(resource.handle),
                            resource.execution_plan, variant_pack),
        "execute cuDNN backend filter-gradient plan");
  check(api.backend_destroy(variant_pack), "destroy backend variant pack");
  const auto* weight_scratch = reinterpret_cast<const float*>(static_cast<const char*>(workspace.data_ptr()) + scratch_offset);
  const bool selected = active_indices.defined();
  if (!selected) {
    publish_cudnn_filter_kernel<<<
        static_cast<unsigned int>((weight.numel() + 255) / 256), 256, 0, stream>>>(
        weight_scratch, values_out.data_ptr<float>(), fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(), static_cast<long long>(weight.numel()), weight_start);
  }
  if (has_bias && !selected) {
    const int64_t output_h = (input.size(2) + 2 * padding_h - dilation_h * (weight.size(2) - 1) - 1) / stride_h + 1;
    const int64_t output_w = (input.size(3) + 2 * padding_w - dilation_w * (weight.size(3) - 1) - 1) / stride_w + 1;
    all_active_bias_kernel<<<std::max<int64_t>(1, (grad_output.size(1) + 255) / 256), 256, 0, stream>>>(
        grad_output.data_ptr<float>(), values_out.data_ptr<float>() + bias_start,
        grad_output.size(0), grad_output.size(1), output_h, output_w,
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  }
  if (selected) {
    TORCH_CHECK(active_count.numel() == 1, "CAT selected cuDNN active_count must be scalar");
    publish_cudnn_selected_filter_kernel<<<
        static_cast<unsigned int>(std::max<int64_t>(1, (active_indices.numel() + 255) / 256)), 256, 0, stream>>>(
        weight_scratch, grad_output.data_ptr<float>(),
        reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()), values_out.data_ptr<float>(),
        weight_start, static_cast<long long>(weight.numel()), bias_start,
        grad_output.size(1), grad_output.size(0),
        grad_output.size(2), grad_output.size(3), fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>());
  }
}

}  // namespace cudnn_filter

}  // namespace

void launch_conv2d_selected_output_channel_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_channels, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
    int64_t stride_w, int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  cat::selected::validate_prefix(input, grad_output, active_indices, active_count,
      coordinate_count, fatal_selector_status, fatal_estimator_status, stream);
  selected_conv2d_kernel<<<static_cast<unsigned int>(std::max(
      int64_t{1}, std::min(
          (active_indices.numel() + kSelectedConvTileItems - 1) / kSelectedConvTileItems,
          static_cast<int64_t>(kMaxSelectedConv2dBlocks)))),
      kSelectedConvThreads, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(),
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      static_cast<long long>(weight_start), static_cast<long long>(bias_start),
      static_cast<long long>(out_channels), static_cast<long long>(kernel_h),
      static_cast<long long>(kernel_w), static_cast<long long>(stride_h),
      static_cast<long long>(stride_w), static_cast<long long>(padding_h),
      static_cast<long long>(padding_w), static_cast<long long>(dilation_h),
      static_cast<long long>(dilation_w), static_cast<long long>(groups), has_bias,
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>(),
      static_cast<long long>(input.size(0)), static_cast<long long>(input.size(1)),
      static_cast<long long>(input.size(2)), static_cast<long long>(input.size(3)),
      static_cast<long long>(grad_output.size(2)), static_cast<long long>(grad_output.size(3)),
      static_cast<long long>(values_out.numel()), static_cast<long long>(active_indices.numel()));
}


void launch_conv2d_all_active_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  const long long weight_stop = weight_start + weight.numel();
  const long long bias_stop = bias_start + (has_bias ? weight.size(0) : 0);
  const long long work_start = has_bias ? std::min(weight_start, bias_start) : weight_start;
  const long long work_stop = std::max(weight_stop, bias_stop);
  const long long work_count = work_stop - work_start;
  const long long blocks = std::max(1LL, std::min(work_count, 2147483647LL));
  all_active_conv2d_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(),
      static_cast<long long>(coordinate_count), work_start, work_stop,
      static_cast<long long>(weight_start),
      static_cast<long long>(bias_start), static_cast<long long>(weight.size(0)),
      static_cast<long long>(weight.size(2)), static_cast<long long>(weight.size(3)),
      static_cast<long long>(stride_h), static_cast<long long>(stride_w),
      static_cast<long long>(padding_h), static_cast<long long>(padding_w),
      static_cast<long long>(dilation_h), static_cast<long long>(dilation_w),
      static_cast<long long>(groups), has_bias, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      values_out.data_ptr<float>(), static_cast<long long>(input.size(0)),
      static_cast<long long>(input.size(1)), static_cast<long long>(input.size(2)),
      static_cast<long long>(input.size(3)), static_cast<long long>(grad_output.size(2)),
      static_cast<long long>(grad_output.size(3)));
}

void launch_conv2d_all_active_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace,
    cudaStream_t stream) {
  (void)coordinate_count;
  cudnn_filter::run(
      input, grad_output, weight, weight_start, bias_start, stride_h, stride_w,
      padding_h, padding_w, dilation_h, dilation_w, groups, has_bias,
      static_cast<int>(algorithm), values_out,
      workspace, at::Tensor(), at::Tensor(), fatal_selector_status, fatal_estimator_status, stream);
}

void launch_conv2d_selected_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace, cudaStream_t stream) {
  (void)coordinate_count;
  cat::selected::validate_prefix(input, grad_output, active_indices, active_count,
      coordinate_count, fatal_selector_status, fatal_estimator_status, stream);
  cudnn_filter::run(
      input, grad_output, weight, weight_start, bias_start, stride_h, stride_w,
      padding_h, padding_w, dilation_h, dilation_w, groups, has_bias,
      static_cast<int>(algorithm), values_out, workspace, active_indices, active_count,
      fatal_selector_status, fatal_estimator_status, stream);
}

int64_t launch_conv2d_all_active_cudnn_filter_workspace_bytes(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream) {
  return static_cast<int64_t>(cudnn_filter::workspace_bytes(
      batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups, stream));
}

int64_t launch_conv2d_all_active_cudnn_filter_algorithm(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, cudaStream_t stream) {
  return static_cast<int64_t>(cudnn_filter::algorithm(
      batch, input_channels, input_h, input_w, output_channels, kernel_h, kernel_w,
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups, stream));
}

namespace {

__device__ void set_conv2d_error(int* status, int code) { atomicCAS(status, 0, code); }

__global__ void conv2d_input_adjoint_kernel(
    const float* grad_output, const float* weight, int* fatal_selector_status, const int* fatal_estimator_status,
    float* output, long long output_n, long long output_c, long long output_h,
    long long output_w, long long grad_channels, long long grad_h, long long grad_w,
    long long kernel_h, long long kernel_w, long long stride_h, long long stride_w,
    long long padding_h, long long padding_w, long long dilation_h, long long dilation_w,
    long long groups) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long total = output_n * output_c * output_h * output_w;
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal >= total) {
    return;
  }
  const long long output_w_index = ordinal % output_w;
  const long long output_h_index = (ordinal / output_w) % output_h;
  const long long input_channel = (ordinal / (output_h * output_w)) % output_c;
  const long long sample = ordinal / (output_c * output_h * output_w);
  const long long in_channels_per_group = output_c / groups;
  const long long out_channels_per_group = grad_channels / groups;
  const long long group = input_channel / in_channels_per_group;
  const long long local_input_channel = input_channel - group * in_channels_per_group;
  double value = 0.0;
  for (long long kh = 0; kh < kernel_h; ++kh) {
    for (long long kw = 0; kw < kernel_w; ++kw) {
      const long long numerator_h = output_h_index + padding_h - kh * dilation_h;
      if (numerator_h % stride_h != 0) {
        continue;
      }
      const long long grad_h_index = numerator_h / stride_h;
      if (grad_h_index < 0 || grad_h_index >= grad_h) {
        continue;
      }
      const long long numerator_w = output_w_index + padding_w - kw * dilation_w;
      if (numerator_w % stride_w != 0) {
        continue;
      }
      const long long grad_w_index = numerator_w / stride_w;
      if (grad_w_index < 0 || grad_w_index >= grad_w) {
        continue;
      }
      for (long long out_offset = 0; out_offset < out_channels_per_group; ++out_offset) {
        const long long out_channel = group * out_channels_per_group + out_offset;
        const long long grad_offset =
            ((sample * grad_channels + out_channel) * grad_h + grad_h_index) * grad_w +
            grad_w_index;
        const long long weight_offset =
            ((out_channel * in_channels_per_group + local_input_channel) * kernel_h + kh) *
            kernel_w + kw;
        const float grad = grad_output[grad_offset];
        const float weight_value = weight[weight_offset];
        if (!isfinite(grad) || !isfinite(weight_value)) {
          if (*fatal_estimator_status == 0) set_conv2d_error(fatal_selector_status, 121);
          return;
        }
        value += grad * weight_value;
      }
    }
  }
  if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) output[ordinal] = static_cast<float>(value);
}

}  // namespace

void launch_conv2d_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight, int64_t output_n, int64_t output_c,
    int64_t output_h, int64_t output_w, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output,
    cudaStream_t stream) {
  constexpr int threads = 256;
  const long long total =
      static_cast<long long>(output_n) * static_cast<long long>(output_c) *
      static_cast<long long>(output_h) * static_cast<long long>(output_w);
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  conv2d_input_adjoint_kernel<<<blocks, threads, 0, stream>>>(
      grad_output.data_ptr<float>(), weight.data_ptr<float>(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), output.data_ptr<float>(),
      static_cast<long long>(output_n), static_cast<long long>(output_c),
      static_cast<long long>(output_h), static_cast<long long>(output_w),
      static_cast<long long>(grad_output.size(1)), static_cast<long long>(grad_output.size(2)),
      static_cast<long long>(grad_output.size(3)), static_cast<long long>(weight.size(2)),
      static_cast<long long>(weight.size(3)), static_cast<long long>(stride_h),
      static_cast<long long>(stride_w), static_cast<long long>(padding_h),
      static_cast<long long>(padding_w), static_cast<long long>(dilation_h),
      static_cast<long long>(dilation_w), static_cast<long long>(groups));
}

namespace {

__global__ void conv2d_selected_input_adjoint_validate_kernel(
    const long long* selected_channels, long long selected_count,
    long long out_channels, int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0 || blockIdx.x != 0 || threadIdx.x != 0) return;
  long long previous = -1;
  for (long long index = 0; index < selected_count; ++index) {
    const long long channel = selected_channels[index];
    if (channel < 0 || channel >= out_channels || channel <= previous) {
      set_conv2d_error(fatal_selector_status, 122);
      return;
    }
    previous = channel;
  }
}

__global__ void conv2d_selected_input_adjoint_kernel(
    const float* grad_output, const float* weight, const long long* selected_channels,
    int* fatal_selector_status, const int* fatal_estimator_status, float* output, long long output_n, long long output_c,
    long long output_h, long long output_w, long long selected_count, long long grad_h,
    long long grad_w, long long kernel_h, long long kernel_w, long long stride_h,
    long long stride_w, long long padding_h, long long padding_w, long long dilation_h,
    long long dilation_w, long long out_channels) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = output_n * output_c * output_h * output_w;
  if (ordinal >= total) return;
  const long long ow = ordinal % output_w;
  const long long oh = (ordinal / output_w) % output_h;
  const long long input_channel = (ordinal / (output_h * output_w)) % output_c;
  const long long sample = ordinal / (output_c * output_h * output_w);
  double value = 0.0;
  for (long long selected = 0; selected < selected_count; ++selected) {
    for (long long kh = 0; kh < kernel_h; ++kh) {
      const long long nh = oh + padding_h - kh * dilation_h;
      if (nh % stride_h != 0) continue;
      const long long gh = nh / stride_h;
      if (gh < 0 || gh >= grad_h) continue;
      for (long long kw = 0; kw < kernel_w; ++kw) {
        const long long nw = ow + padding_w - kw * dilation_w;
        if (nw % stride_w != 0) continue;
        const long long gw = nw / stride_w;
        if (gw < 0 || gw >= grad_w) continue;
        const float grad = grad_output[((sample * selected_count + selected) * grad_h + gh) * grad_w + gw];
        const float weight_value = weight[((selected * output_c + input_channel) * kernel_h + kh) * kernel_w + kw];
        if (!isfinite(grad) || !isfinite(weight_value)) {
          if (*fatal_estimator_status == 0) set_conv2d_error(fatal_selector_status, 121);
          return;
        }
        value += static_cast<double>(grad) * static_cast<double>(weight_value);
      }
    }
  }
  if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) output[ordinal] = static_cast<float>(value);
}

}  // namespace

void launch_conv2d_selected_input_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor weight_selected,
    at::Tensor selected_channels, int64_t input_n, int64_t input_c,
    int64_t input_h, int64_t input_w, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, int64_t out_channels, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output,
    cudaStream_t stream) {
  constexpr int threads = 256;
  const long long total = static_cast<long long>(output.numel());
  conv2d_selected_input_adjoint_validate_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(selected_channels.data_ptr<int64_t>()),
      static_cast<long long>(selected_channels.numel()), out_channels,
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  conv2d_selected_input_adjoint_kernel<<<static_cast<int>((total + threads - 1) / threads), threads, 0, stream>>>(
      grad_output_selected.data_ptr<float>(), weight_selected.data_ptr<float>(),
      reinterpret_cast<const long long*>(selected_channels.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), output.data_ptr<float>(), input_n, input_c,
      input_h, input_w, static_cast<long long>(selected_channels.numel()),
      static_cast<long long>(grad_output_selected.size(2)), static_cast<long long>(grad_output_selected.size(3)),
      static_cast<long long>(weight_selected.size(2)), static_cast<long long>(weight_selected.size(3)),
      stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, out_channels);
}

}  // namespace cat::convolution

namespace cat::convolution {

namespace {

__global__ void conv_out_channel_ordinals_kernel(
    const long long* active_indices, const long long* active_count,
    const long long* weight_starts, const long long* weight_stops,
    const long long* bias_starts, const long long* bias_stops,
    const long long* classifier_starts, const long long* classifier_stops,
    const long long* forced_starts, const long long* forced_stops, long long forced_count,
    const long long* total_bound, long long* output_ordinals, unsigned long long* output_count,
    int* fatal_status, long long active_capacity) {
  __shared__ int invalid;
  if (threadIdx.x == 0) invalid = 0;
  __syncthreads();
  if (*fatal_status != 0) return;
  const long long count = *active_count;
  if (threadIdx.x == 0 && (count < 0 || count > active_capacity || *total_bound <= 0)) invalid = 1;
  __syncthreads();
  if (invalid) {
    if (threadIdx.x == 0) atomicCAS(fatal_status, 0, 101);
    return;
  }
  if (threadIdx.x == 0) {
    long long previous = -1;
    for (long long pos = 0; pos < count; ++pos) {
      const long long index = active_indices[pos];
      if (index < 0 || index >= *total_bound || index <= previous) {
        invalid = 1;
        break;
      }
      previous = index;
      int owners = 0;
      for (int channel = 0; channel < 32; ++channel) {
        if ((index >= weight_starts[channel] && index < weight_stops[channel]) ||
            (index >= bias_starts[channel] && index < bias_stops[channel])) owners++;
        for (int row = 0; row < 64; ++row) {
          if (index >= classifier_starts[channel * 64 + row] && index < classifier_stops[channel * 64 + row]) owners++;
        }
      }
      for (long long span = 0; span < forced_count; ++span) {
        if (index >= forced_starts[span] && index < forced_stops[span]) owners++;
      }
      if (owners != 1) {
        invalid = 1;
        break;
      }
    }
  }
  __syncthreads();
  if (invalid) {
    if (threadIdx.x == 0) atomicCAS(fatal_status, 0, 102);
    return;
  }
  if (threadIdx.x == 0) *output_count = 0ULL;
  __syncthreads();
  const int channel = threadIdx.x;
  if (channel < 32) {
    bool selected = false;
    bool conv_owned = false;
    for (long long pos = 0; pos < count; ++pos) {
      const long long index = active_indices[pos];
      if ((index >= weight_starts[channel] && index < weight_stops[channel]) ||
          (index >= bias_starts[channel] && index < bias_stops[channel])) {
        selected = true;
        conv_owned = true;
      }
    }
    for (int row = 0; row < 64; ++row) {
      bool row_owned = false;
      for (long long pos = 0; pos < count; ++pos) {
        const long long index = active_indices[pos];
        if (index >= classifier_starts[channel * 64 + row] && index < classifier_stops[channel * 64 + row]) row_owned = true;
      }
      if (row_owned) selected = true;
      if (selected && !row_owned) invalid = 1;
    }
    if (selected && !conv_owned) invalid = 1;
    __syncthreads();
    if (invalid) {
      if (threadIdx.x == 0) atomicCAS(fatal_status, 0, 103);
      return;
    }
    if (selected) output_ordinals[atomicAdd(output_count, 1ULL)] = channel;
  }
}

}  // namespace

void launch_conv_out_channel_ordinals_from_parameter_map_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor conv2_weight_starts,
    at::Tensor conv2_weight_stops, at::Tensor conv2_bias_starts, at::Tensor conv2_bias_stops,
    at::Tensor classifier_segment_starts, at::Tensor classifier_segment_stops,
    at::Tensor forced_span_starts, at::Tensor forced_span_stops, at::Tensor total_coordinate_bound,
    at::Tensor selected_channel_ordinals, at::Tensor selected_channel_count,
    at::Tensor fatal_selector_status, cudaStream_t stream) {
  conv_out_channel_ordinals_kernel<<<1, 32, 0, stream>>>(
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(conv2_weight_starts.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(conv2_weight_stops.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(conv2_bias_starts.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(conv2_bias_stops.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(classifier_segment_starts.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(classifier_segment_stops.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(forced_span_starts.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(forced_span_stops.data_ptr<int64_t>()),
      static_cast<long long>(forced_span_starts.numel()),
      reinterpret_cast<const long long*>(total_coordinate_bound.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(selected_channel_ordinals.data_ptr<int64_t>()),
      reinterpret_cast<unsigned long long*>(selected_channel_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), static_cast<long long>(active_indices.numel()));
}

}  // namespace cat::convolution

// MaxPool2d adjoint CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <math.h>

namespace cat::pooling {

namespace {

__device__ void set_pooling_error(int* status, int code) { atomicCAS(status, 0, code); }

__global__ void maxpool2d_selected_adjoint_validate_kernel(
    const long long* selected_channels, const long long* indices,
    long long selected_count, long long pooled_total, long long input_c,
    long long input_h, long long input_w, int* fatal_selector_status, const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0 || blockIdx.x != 0 || threadIdx.x != 0) return;
  long long previous = -1;
  for (long long selected = 0; selected < selected_count; ++selected) {
    const long long channel = selected_channels[selected];
    if (channel < 0 || channel >= input_c || channel <= previous) {
      set_pooling_error(fatal_selector_status, 132);
      return;
    }
    previous = channel;
  }
  const long long plane = input_h * input_w;
  for (long long ordinal = 0; ordinal < pooled_total; ++ordinal) {
    const long long index = indices[ordinal];
    if (index < 0 || index >= plane) {
      set_pooling_error(fatal_selector_status, 131);
      return;
    }
  }
}

__global__ void maxpool2d_adjoint_zero_kernel(
    int* fatal_selector_status, const int* fatal_estimator_status, float* output, long long total) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal < total && *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
    output[ordinal] = 0.0f;
  }
}

__global__ void maxpool2d_adjoint_plane_kernel(
    const float* grad_output, const long long* indices, int* fatal_selector_status, const int* fatal_estimator_status,
    float* output, long long pooled_total, long long pooled_h, long long pooled_w,
    long long output_h, long long output_w) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal >= pooled_total) {
    return;
  }
  const float grad = grad_output[ordinal];
  const long long pooled_plane = pooled_h * pooled_w;
  const long long output_plane = output_h * output_w;
  const long long sample_channel = ordinal / pooled_plane;
  const long long index = indices[ordinal];
  if (!isfinite(grad) || index < 0 || index >= output_plane) {
    if (*fatal_estimator_status == 0) set_pooling_error(fatal_selector_status, 131);
    return;
  }
  if (*fatal_selector_status == 0 && *fatal_estimator_status == 0)
    atomicAdd(output + sample_channel * output_plane + index, grad);
}

}  // namespace

void launch_maxpool2d_adjoint_out(
    at::Tensor grad_output, at::Tensor indices, int64_t output_n,
    int64_t output_c, int64_t output_h, int64_t output_w, int64_t kernel_h,
    int64_t kernel_w, int64_t stride_h, int64_t stride_w, int64_t padding_h,
    int64_t padding_w, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output,
    cudaStream_t stream) {
  constexpr int threads = 256;
  const long long output_total =
      static_cast<long long>(output_n) * static_cast<long long>(output_c) *
      static_cast<long long>(output_h) * static_cast<long long>(output_w);
  const long long pooled_total = static_cast<long long>(grad_output.numel());
  maxpool2d_adjoint_zero_kernel<<<
      static_cast<int>((output_total + threads - 1) / threads), threads, 0, stream>>>(
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), output.data_ptr<float>(), output_total);
  maxpool2d_adjoint_plane_kernel<<<
      static_cast<int>((pooled_total + threads - 1) / threads), threads, 0, stream>>>(
      grad_output.data_ptr<float>(), reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), output.data_ptr<float>(), pooled_total,
      static_cast<long long>(grad_output.size(2)), static_cast<long long>(grad_output.size(3)),
      static_cast<long long>(output_h), static_cast<long long>(output_w));
}

namespace {

__global__ void maxpool2d_selected_adjoint_plane_kernel(
    const float* grad_output, const long long* indices, const long long* selected_channels,
    int* fatal_selector_status, const int* fatal_estimator_status, float* output, long long pooled_total, long long selected_count,
    long long pooled_h, long long pooled_w, long long output_c, long long output_h, long long output_w) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  if (ordinal >= pooled_total) return;
  const long long pooled_plane = pooled_h * pooled_w;
  const long long selected = (ordinal / pooled_plane) % selected_count;
  const long long sample = ordinal / (selected_count * pooled_plane);
  const long long channel = selected_channels[selected];
  const long long index = indices[ordinal];
  const float grad = grad_output[ordinal];
  if (channel < 0 || channel >= output_c || index < 0 || index >= output_h * output_w || !isfinite(grad)) {
    if (*fatal_estimator_status == 0) set_pooling_error(fatal_selector_status, 131);
    return;
  }
  if (*fatal_selector_status == 0 && *fatal_estimator_status == 0)
    atomicAdd(output + (sample * output_c + channel) * output_h * output_w + index, grad);
}

}  // namespace

void launch_maxpool2d_selected_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor indices_selected,
    at::Tensor selected_channels, int64_t input_n, int64_t input_c,
    int64_t input_h, int64_t input_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output, cudaStream_t stream) {
  constexpr int threads = 256;
  const long long output_total = static_cast<long long>(output.numel());
  const long long pooled_total = static_cast<long long>(grad_output_selected.numel());
  maxpool2d_selected_adjoint_validate_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(selected_channels.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(indices_selected.data_ptr<int64_t>()),
      static_cast<long long>(selected_channels.numel()), pooled_total, input_c, input_h,
      input_w, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  maxpool2d_adjoint_zero_kernel<<<static_cast<int>((output_total + threads - 1) / threads), threads, 0, stream>>>(
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), output.data_ptr<float>(), output_total);
  if (pooled_total > 0) {
    maxpool2d_selected_adjoint_plane_kernel<<<static_cast<int>((pooled_total + threads - 1) / threads), threads, 0, stream>>>(
        grad_output_selected.data_ptr<float>(), reinterpret_cast<const long long*>(indices_selected.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(selected_channels.data_ptr<int64_t>()), fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        output.data_ptr<float>(), pooled_total, static_cast<long long>(selected_channels.numel()),
        static_cast<long long>(grad_output_selected.size(2)), static_cast<long long>(grad_output_selected.size(3)),
        input_c, input_h, input_w);
  }
}

}  // namespace cat::pooling

// BatchNorm2d selected-affine CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <math.h>

namespace cat::batchnorm {

namespace {


__global__ void batchnorm2d_input_adjoint_kernel(
    const float* input, const float* grad_output, const float* weight, const float* mean,
    const float* invstd, int* fatal_selector_status, const int* fatal_estimator_status,
    float* output, long long batch, long long channels, long long plane) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long channel = blockIdx.x;
  const long long count = batch * plane;
  __shared__ double sum_grad[256];
  __shared__ double sum_normalized[256];
  double sum = 0.0;
  double sum_product = 0.0;
  for (long long i = threadIdx.x; i < count; i += blockDim.x) {
    const long long offset = ((i / plane) * channels + channel) * plane + i % plane;
    const float xhat = (input[offset] - mean[channel]) * invstd[channel];
    sum += grad_output[offset];
    sum_product += static_cast<double>(grad_output[offset]) * xhat;
  }
  sum_grad[threadIdx.x] = sum;
  sum_normalized[threadIdx.x] = sum_product;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sum_grad[threadIdx.x] += sum_grad[threadIdx.x + stride];
      sum_normalized[threadIdx.x] += sum_normalized[threadIdx.x + stride];
    }
    __syncthreads();
  }
  for (long long i = threadIdx.x; i < count; i += blockDim.x) {
    const long long offset = ((i / plane) * channels + channel) * plane + i % plane;
    const float xhat = (input[offset] - mean[channel]) * invstd[channel];
    if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) {
      output[offset] = weight[channel] * invstd[channel] *
          (grad_output[offset] - (sum_grad[0] + xhat * sum_normalized[0]) / count);
    }
  }
}

__global__ void selected_batchnorm2d_kernel(
    const float* input, const float* grad_output, const float* mean, const float* invstd,
    const long long* active_indices, const long long* active_count,
    long long weight_start, long long bias_start, long long channels,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out, long long batch_size,
    long long height, long long width, long long values_capacity,
    long long active_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long weight_stop = weight_start + channels;
  const long long bias_stop = bias_start + channels;
  const long long count = *active_count;
  const long long weight_begin = cat::selected::lower_bound(active_indices, count, weight_start);
  const long long weight_end = cat::selected::lower_bound(active_indices, count, weight_stop);
  const long long bias_begin = cat::selected::lower_bound(active_indices, count, bias_start);
  const long long bias_end = cat::selected::lower_bound(active_indices, count, bias_stop);
  const long long weight_count = weight_end - weight_begin;
  const long long selected_count = weight_count + bias_end - bias_begin;
  for (long long item = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < selected_count; item += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long pos = item < weight_count ? weight_begin + item : bias_begin + item - weight_count;
    const long long flat = active_indices[pos];
    if (flat >= weight_start && flat < weight_stop) {
      const long long channel = flat - weight_start;
      double value = 0.0;
      for (long long sample = 0; sample < batch_size; ++sample) {
        for (long long h = 0; h < height; ++h) {
          for (long long w = 0; w < width; ++w) {
            const long long offset = ((sample * channels + channel) * height + h) * width + w;
            value += static_cast<double>(grad_output[offset]) *
                static_cast<double>((input[offset] - mean[channel]) * invstd[channel]);
          }
        }
      }
      if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) values_out[pos] = static_cast<float>(value);
    } else if (flat >= bias_start && flat < bias_stop) {
      const long long channel = flat - bias_start;
      double value = 0.0;
      for (long long sample = 0; sample < batch_size; ++sample) {
        for (long long h = 0; h < height; ++h) {
          for (long long w = 0; w < width; ++w) {
            const long long offset = ((sample * channels + channel) * height + h) * width + w;
            value += grad_output[offset];
          }
        }
      }
      if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) values_out[pos] = static_cast<float>(value);
    }
  }
}

__global__ void selected_batchnorm2d_tiled_kernel(
    const float* input, const float* grad_output, const float* mean, const float* invstd,
    const long long* active_indices, const long long* active_count,
    long long weight_start, long long bias_start, long long channels,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out,
    long long batch_size, long long height, long long width) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long weight_stop = weight_start + channels;
  const long long bias_stop = bias_start + channels;
  const long long count = *active_count;
  const long long weight_begin = cat::selected::lower_bound(active_indices, count, weight_start);
  const long long weight_end = cat::selected::lower_bound(active_indices, count, weight_stop);
  const long long bias_begin = cat::selected::lower_bound(active_indices, count, bias_start);
  const long long bias_end = cat::selected::lower_bound(active_indices, count, bias_stop);
  const long long weight_count = weight_end - weight_begin;
  const long long selected_count = weight_count + bias_end - bias_begin;
  constexpr int kThreadsPerItem = 128;
  const long long stride = static_cast<long long>(gridDim.x) * 2;
  const long long plane = height * width;
  const long long sample_values = batch_size * plane;
  __shared__ double partial[2][kThreadsPerItem];
  for (long long tile = static_cast<long long>(blockIdx.x) * 2;
       tile < selected_count; tile += stride) {
    const int item_lane = threadIdx.x / kThreadsPerItem;
    const int lane = threadIdx.x % kThreadsPerItem;
    const long long item = tile + item_lane;
    const bool valid = item < selected_count;
    const long long pos = valid
        ? (item < weight_count ? weight_begin + item : bias_begin + item - weight_count)
        : 0;
    const long long flat = valid ? active_indices[pos] : 0;
    double value = 0.0;
    if (valid && flat >= weight_start && flat < weight_stop) {
      const long long channel = flat - weight_start;
      for (long long ordinal = lane; ordinal < sample_values; ordinal += kThreadsPerItem) {
        const long long offset = ((ordinal / plane) * channels + channel) * plane + ordinal % plane;
        value += static_cast<double>(grad_output[offset]) *
            static_cast<double>((input[offset] - mean[channel]) * invstd[channel]);
      }
    } else if (valid && flat >= bias_start && flat < bias_stop) {
      const long long channel = flat - bias_start;
      for (long long ordinal = lane; ordinal < sample_values; ordinal += kThreadsPerItem) {
        const long long offset = ((ordinal / plane) * channels + channel) * plane + ordinal % plane;
        value += static_cast<double>(grad_output[offset]);
      }
    }
    partial[item_lane][lane] = value;
    __syncthreads();
    for (int reduction = kThreadsPerItem >> 1; reduction > 0; reduction >>= 1) {
      if (lane < reduction) partial[item_lane][lane] += partial[item_lane][lane + reduction];
      __syncthreads();
    }
    if (lane == 0 && valid && *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
      values_out[pos] = static_cast<float>(partial[item_lane][0]);
    }
    __syncthreads();
  }
}

}  // namespace

void launch_batchnorm2d_input_adjoint_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor mean,
    at::Tensor invstd, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor output, cudaStream_t stream) {
  batchnorm2d_input_adjoint_kernel<<<input.size(1), 256, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(), weight.data_ptr<float>(),
      mean.data_ptr<float>(), invstd.data_ptr<float>(), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), output.data_ptr<float>(), input.size(0),
      input.size(1), input.size(2) * input.size(3));
}

void launch_batchnorm2d_selected_affine_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor mean, at::Tensor invstd,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t weight_start,
    int64_t bias_start, int64_t channels, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  cat::selected::validate_prefix(input, grad_output, active_indices, active_count,
      coordinate_count, fatal_selector_status, fatal_estimator_status, stream);
  selected_batchnorm2d_tiled_kernel<<<std::max(int64_t{1}, (active_indices.numel() + 1) / 2), 256, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(), mean.data_ptr<float>(), invstd.data_ptr<float>(),
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      static_cast<long long>(weight_start), static_cast<long long>(bias_start),
      static_cast<long long>(channels), fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      values_out.data_ptr<float>(), static_cast<long long>(input.size(0)),
      static_cast<long long>(input.size(2)), static_cast<long long>(input.size(3)));
}

}  // namespace cat::batchnorm

// Transformer attention and FFN selected-gradient CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace cat::attention {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSelectedGraphBlocks = 65535;
constexpr float kHalfUnscale = 1.0f / 1024.0f;

__device__ void set_first_error(int* status, int code) { atomicCAS(status, 0, code); }

template <typename scalar_t>
__device__ float load_operand(const scalar_t* values, long long index);

template <>
__device__ float load_operand<float>(const float* values, long long index) {
  return values[index];
}

template <>
__device__ float load_operand<__half>(const __half* values, long long index) {
  return __half2float(values[index]);
}

template <typename scalar_t>
__device__ float load_policy_operand(const scalar_t* values, long long index, bool mixed);

template <>
__device__ float load_policy_operand<float>(const float* values, long long index, bool mixed) {
  return mixed ? __half2float(__float2half(values[index])) : values[index];
}

template <>
__device__ float load_policy_operand<__half>(const __half* values, long long index, bool mixed) {
  (void)mixed;
  return __half2float(values[index]);
}

__global__ void validate_selected_indices_kernel(
    const long long* active_indices, const long long* active_count,
    int* fatal_selector_status, const int* fatal_estimator_status,
    long long coordinate_count, long long active_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= count) {
    return;
  }
  const long long flat = active_indices[pos];
  if (flat < 0 || flat >= coordinate_count) {
    set_first_error(fatal_selector_status, 105);
    return;
  }
  if (pos > 0 && flat <= active_indices[pos - 1]) {
    set_first_error(fatal_selector_status, 105);
  }
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void selected_graph_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_indices,
    const long long* active_count, long long weight_start, long long bias_start,
    long long out_features, long long in_features, bool has_bias,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out, long long batch_size,
    long long active_capacity, float output_scale) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long count_stride = static_cast<long long>(gridDim.x);
  for (long long pos = blockIdx.x; pos < count; pos += count_stride) {
    const long long flat = active_indices[pos];
    const long long weight_stop = weight_start + out_features * in_features;
    const long long bias_stop = bias_start + out_features;
    const bool selected_weight = flat >= weight_start && flat < weight_stop;
    const bool selected_bias = has_bias && flat >= bias_start && flat < bias_stop;
    __shared__ double partial[kThreads];
    double value = 0.0;
    if (selected_weight) {
      const long long local = flat - weight_start;
      const long long out = local / in_features;
      const long long feature = local - out * in_features;
      for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
        value += static_cast<double>(load_policy_operand(grad_output, sample * out_features + out, mixed)) *
                 static_cast<double>(load_policy_operand(input, sample * in_features + feature, mixed));
      }
    } else if (selected_bias) {
      const long long out = flat - bias_start;
      for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
        value += static_cast<double>(load_policy_operand(grad_output, sample * out_features + out, mixed));
      }
    }
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        partial[threadIdx.x] += partial[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0 && *fatal_selector_status == 0 && *fatal_estimator_status == 0 && (selected_weight || selected_bias)) {
      values_out[pos] = partial[0] * output_scale;
    }
  }
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void selected_graph_tiled_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_indices,
    const long long* active_count, long long weight_start, long long bias_start,
    long long out_features, long long in_features, bool has_bias,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out,
    long long batch_size, long long active_capacity, float output_scale) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  constexpr int kThreadsPerItem = 128;
  const long long stride = static_cast<long long>(gridDim.x) * 2;
  __shared__ double partial[2][kThreadsPerItem];
  for (long long tile = static_cast<long long>(blockIdx.x) * 2;
       tile < count; tile += stride) {
    const int item_lane = threadIdx.x / kThreadsPerItem;
    const int lane = threadIdx.x % kThreadsPerItem;
    const long long pos = tile + item_lane;
    const bool valid = pos < count;
    const long long flat = valid ? active_indices[pos] : 0;
    const long long weight_stop = weight_start + out_features * in_features;
    const long long bias_stop = bias_start + out_features;
    const bool selected_weight = valid && flat >= weight_start && flat < weight_stop;
    const bool selected_bias = valid && has_bias && flat >= bias_start && flat < bias_stop;
    double value = 0.0;
    if (selected_weight) {
      const long long local = flat - weight_start;
      const long long out = local / in_features;
      const long long feature = local - out * in_features;
      for (long long sample = lane; sample < batch_size; sample += kThreadsPerItem) {
        value += static_cast<double>(load_policy_operand(
                     grad_output, sample * out_features + out, mixed)) *
                 static_cast<double>(load_policy_operand(
                     input, sample * in_features + feature, mixed));
      }
    } else if (selected_bias) {
      const long long out = flat - bias_start;
      for (long long sample = lane; sample < batch_size; sample += kThreadsPerItem) {
        value += static_cast<double>(load_policy_operand(grad_output, sample * out_features + out, mixed));
      }
    }
    partial[item_lane][lane] = value;
    __syncthreads();
    for (int reduction = kThreadsPerItem >> 1; reduction > 0; reduction >>= 1) {
      if (lane < reduction) partial[item_lane][lane] += partial[item_lane][lane + reduction];
      __syncthreads();
    }
    if (lane == 0 && (selected_weight || selected_bias) &&
        *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
      values_out[pos] = static_cast<float>(partial[item_lane][0]) * output_scale;
    }
    __syncthreads();
  }
}

template <typename input_t, typename grad_t, bool mixed>
void launch_selected_graph_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream,
    float output_scale) {
  const long long batch_size = static_cast<long long>(input.size(0));
  const long long active_capacity = static_cast<long long>(active_indices.numel());
  validate_selected_indices_kernel<<<
      static_cast<unsigned int>(std::max(1LL, (active_capacity + kThreads - 1) / kThreads)), kThreads, 0,
      stream>>>(
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), coordinate_count, active_capacity);
  const long long graph_blocks = std::max(
      1LL, std::min((active_capacity + 1) / 2, static_cast<long long>(kMaxSelectedGraphBlocks)));
  selected_graph_tiled_kernel<input_t, grad_t, mixed><<<static_cast<unsigned int>(graph_blocks), kThreads, 0, stream>>>(
      reinterpret_cast<const input_t*>(input.data_ptr()),
      reinterpret_cast<const grad_t*>(grad_output.data_ptr()),
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      static_cast<long long>(weight_start), static_cast<long long>(bias_start),
      static_cast<long long>(out_features), static_cast<long long>(in_features),
      has_bias, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>(),
      batch_size, active_capacity, output_scale);
}

void launch_selected_graph_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  if (input.scalar_type() == at::kHalf && grad_output.scalar_type() == at::kHalf) {
    launch_selected_graph_values<__half, __half, true>(
        input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
        out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
        kHalfUnscale);
    return;
  }
  if (input.scalar_type() == at::kHalf) {
    launch_selected_graph_values<__half, float, true>(
        input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
        out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
        kHalfUnscale);
    return;
  }
  if (grad_output.scalar_type() == at::kHalf) {
    launch_selected_graph_values<float, __half, true>(
        input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
        out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
        kHalfUnscale);
    return;
  }
  launch_selected_graph_values<float, float, false>(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
      1.0f);
}

}  // namespace

void launch_attention_head_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  launch_selected_graph_values(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream);
}

void launch_ffn_block_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  launch_selected_graph_values(
      input, grad_output, active_indices, active_count, coordinate_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream);
}

}  // namespace cat::attention

// MoE selected expert-gradient CUDA implementation.
#include <ATen/ATen.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace cat::moe {

namespace {

constexpr int kThreads = 256;
constexpr float kHalfUnscale = 1.0f / 1024.0f;

__device__ void set_first_error(int* status, int code) { atomicCAS(status, 0, code); }

__global__ void moe_guarded_scratch_zero_kernel(
    float* source, long long source_size, float* weights, long long weights_size,
    float* router, long long router_size, const int* fatal_selector_status,
    const int* fatal_estimator_status) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  for (long long pos = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < source_size + weights_size + router_size;
       pos += static_cast<long long>(blockDim.x) * gridDim.x) {
    if (pos < source_size) source[pos] = 0.0f;
    else if (pos < source_size + weights_size) weights[pos - source_size] = 0.0f;
    else router[pos - source_size - weights_size] = 0.0f;
  }
}

__global__ void moe_merge_route_status_kernel(const int* route_status, int* update_guard) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && *route_status != 0) {
    set_first_error(update_guard, *route_status);
  }
}

__global__ void moe_route_activity_kernel(
    const long long* pre, const long long* post, long long tokens, long long post_width,
    long long pre_stride0, long long pre_stride1, long long post_stride0, long long post_stride1,
    long long* output, int* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *status != 0) return;
  long long counts[4] = {0, 0, 0, 0};
  long long changed = 0;
  for (long long token = 0; token < tokens; ++token) {
    bool differs = post_width != 2;
    for (long long rank = 0; rank < 2; ++rank) {
      const long long expert = pre[token * pre_stride0 + rank * pre_stride1];
      if (expert < 0 || expert >= 4) { set_first_error(status, 105); return; }
      ++counts[expert];
      if (post_width == 2 && expert != post[token * post_stride0 + rank * post_stride1]) differs = true;
    }
    for (long long rank = 0; rank < post_width; ++rank) {
      const long long expert = post[token * post_stride0 + rank * post_stride1];
      if (expert < 0 || expert >= 4) { set_first_error(status, 105); return; }
    }
    changed += differs ? 1 : 0;
  }
  for (int expert = 0; expert < 4; ++expert) output[expert] = counts[expert];
  output[4] = changed;
  output[5] = tokens;
}

__global__ void moe_route_pack_kernel(
    const long long* top_indices, long long token_count, long long route_width,
    long long route_capacity, long long* positions_out, long long* ranks_out,
    long long* counts_out, int* fatal_selector_status) {
  const long long expert = static_cast<long long>(blockIdx.x);
  if (expert >= 4 || threadIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0) {
    counts_out[expert] = 0;
    return;
  }
  long long count = 0;
  for (long long token = 0; token < token_count; ++token) {
    for (long long rank = 0; rank < route_width; ++rank) {
      const long long value = top_indices[token * route_width + rank];
      if (value < 0 || value >= 4) {
        set_first_error(fatal_selector_status, 105);
        return;
      }
      if (value == expert) {
        if (count >= route_capacity) {
          set_first_error(fatal_selector_status, 101);
          return;
        }
        positions_out[expert * route_capacity + count] = token;
        ranks_out[expert * route_capacity + count] = rank;
        ++count;
      }
    }
  }
  counts_out[expert] = count;
}

__device__ __forceinline__ uint64_t moe_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

template <typename scalar_t>
__global__ void moe_expert_dispatch_kernel(
    const scalar_t* input, const long long* positions, const long long* ranks,
    const long long* route_count, const scalar_t* route_weights,
    const scalar_t* linear1_weight, const scalar_t* linear1_bias,
    const scalar_t* linear2_weight, const scalar_t* linear2_bias,
    long long token_count, long long route_capacity, long long route_width,
    long long input_width, long long hidden_width, double dropout_probability,
    uint64_t seed, int* fatal_status, scalar_t* input_out, scalar_t* pre_gelu, unsigned char* mask,
    scalar_t* dropped, scalar_t* values, scalar_t* mixed) {
  if (*fatal_status != 0) return;
  const long long slot = static_cast<long long>(blockIdx.x);
  const long long count = *route_count;
  if (count < 0 || count > route_capacity) {
    if (threadIdx.x == 0) set_first_error(fatal_status, 201);
    return;
  }
  if (slot >= count) return;
  const long long position = positions[slot];
  const long long rank = ranks[slot];
  __shared__ int valid;
  if (threadIdx.x == 0) {
    valid = (position >= 0 && position < token_count && rank >= 0 && rank < route_width) ? 1 : 0;
    if (!valid) set_first_error(fatal_status, 202);
  }
  __syncthreads();
  if (!valid || *fatal_status != 0) return;
  const long long thread = static_cast<long long>(threadIdx.x);
  if (thread < input_width) {
    input_out[slot * input_width + thread] = input[position * input_width + thread];
  }
  if (thread < hidden_width) {
    float accumulator = static_cast<float>(linear1_bias[thread]);
    for (long long input_index = 0; input_index < input_width; ++input_index) {
      accumulator += static_cast<float>(input[position * input_width + input_index]) *
                     static_cast<float>(linear1_weight[thread * input_width + input_index]);
    }
    const float pre = accumulator;
    pre_gelu[slot * hidden_width + thread] = static_cast<scalar_t>(pre);
    const float gelu = 0.5f * pre * (1.0f + erff(pre * 0.7071067811865475f));
    const uint64_t bits = moe_splitmix64(
        seed ^ (static_cast<uint64_t>(slot * hidden_width + thread) * 0xD2B74407B1CE6E93ull));
    const float uniform = static_cast<float>((bits >> 40) & 0xFFFFFFull) * (1.0f / 16777216.0f);
    const float keep = 1.0f - static_cast<float>(dropout_probability);
    const unsigned char active = uniform < keep ? 1 : 0;
    mask[slot * hidden_width + thread] = active;
    dropped[slot * hidden_width + thread] =
        static_cast<scalar_t>(active ? gelu / keep : 0.0f);
  }
  __syncthreads();
  if (thread < input_width) {
    float accumulator = static_cast<float>(linear2_bias[thread]);
    for (long long hidden_index = 0; hidden_index < hidden_width; ++hidden_index) {
      accumulator += static_cast<float>(dropped[slot * hidden_width + hidden_index]) *
                     static_cast<float>(linear2_weight[thread * hidden_width + hidden_index]);
    }
    values[slot * input_width + thread] = static_cast<scalar_t>(accumulator);
    const float route_weight = static_cast<float>(route_weights[position * route_width + rank]);
    atomicAdd(
        reinterpret_cast<float*>(&mixed[position * input_width + thread]),
        route_weight * accumulator);
  }
}

__device__ __forceinline__ float moe_gelu_derivative(float value) {
  constexpr float inverse_sqrt_two = 0.7071067811865475f;
  constexpr float inverse_sqrt_two_pi = 0.3989422804014327f;
  return 0.5f * (1.0f + erff(value * inverse_sqrt_two)) +
         value * inverse_sqrt_two_pi * expf(-0.5f * value * value);
}

__global__ void moe_expert_backward_kernel(
    const float* input, const float* pre_gelu, const unsigned char* mask,
    const float* dropped, const float* values, const float* residual_adjoint,
    const long long* positions, const long long* ranks, const long long* route_count,
    const float* route_weights, const float* linear1_weight, const float* linear2_weight,
    long long token_count, long long route_capacity, long long route_width,
    long long route_weight_output_width, long long input_width, long long hidden_width,
    double dropout_probability,
    int* fatal_selector_status, const int* fatal_estimator_status, float* source_adjoint,
    float* route_weight_adjoint, float* pre_adjoint_out, float* output_adjoint_out) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long slot = static_cast<long long>(blockIdx.x);
  const long long count = *route_count;
  if (count < 0 || count > route_capacity) {
    if (threadIdx.x == 0) set_first_error(fatal_selector_status, 211);
    return;
  }
  if (slot >= count) return;
  const long long position = positions[slot];
  const long long rank = ranks[slot];
  __shared__ int valid;
  if (threadIdx.x == 0) {
    valid = (position >= 0 && position < token_count && rank >= 0 && rank < route_width) ? 1 : 0;
    if (!valid) set_first_error(fatal_selector_status, 212);
    float route_gradient = 0.0f;
    if (valid) {
      for (long long output = 0; output < input_width; ++output) {
        route_gradient += residual_adjoint[position * input_width + output] * values[slot * input_width + output];
      }
      route_weight_adjoint[position * route_weight_output_width + rank] = route_gradient;
    }
  }
  __syncthreads();
  if (!valid || *fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long thread = static_cast<long long>(threadIdx.x);
  const float route_weight = route_weights[position * route_width + rank];
  const float keep = 1.0f - static_cast<float>(dropout_probability);
  if (thread < hidden_width) {
    const long long hidden = thread;
    float output_adjoint = 0.0f;
    for (long long output = 0; output < input_width; ++output) {
      output_adjoint += linear2_weight[output * hidden_width + hidden] *
                        residual_adjoint[position * input_width + output] * route_weight;
    }
    const float dropped_adjoint = mask[slot * hidden_width + hidden] != 0 ? output_adjoint / keep : 0.0f;
    const float pre_adjoint = dropped_adjoint * moe_gelu_derivative(pre_gelu[slot * hidden_width + hidden]);
    pre_adjoint_out[slot * hidden_width + hidden] = pre_adjoint;
    for (long long input_index = 0; input_index < input_width; ++input_index) {
      atomicAdd(&source_adjoint[position * input_width + input_index],
                pre_adjoint * linear1_weight[hidden * input_width + input_index]);
    }
  }
  if (thread < input_width) {
    const long long output = thread;
    const float output_adjoint = residual_adjoint[position * input_width + output] * route_weight;
    output_adjoint_out[slot * input_width + output] = output_adjoint;
  }
}

template <typename scalar_t>
__device__ float load_operand(const scalar_t* values, long long index);

template <>
__device__ float load_operand<float>(const float* values, long long index) {
  return values[index];
}

template <>
__device__ float load_operand<__half>(const __half* values, long long index) {
  return __half2float(values[index]);
}

template <typename scalar_t>
__device__ float load_policy_operand(const scalar_t* values, long long index, bool mixed);

template <>
__device__ float load_policy_operand<float>(const float* values, long long index, bool mixed) {
  return mixed ? __half2float(__float2half(values[index])) : values[index];
}

template <>
__device__ float load_policy_operand<__half>(const __half* values, long long index, bool mixed) {
  (void)mixed;
  return __half2float(values[index]);
}

__global__ void validate_selected_indices_kernel(
    const long long* active_indices, const long long* active_count,
    int* fatal_selector_status, long long values_capacity, long long active_capacity) {
  if (*fatal_selector_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= count) {
    return;
  }
  const long long flat = active_indices[pos];
  if (flat < 0 || flat >= values_capacity) {
    set_first_error(fatal_selector_status, 105);
    return;
  }
  if (pos > 0 && flat <= active_indices[pos - 1]) {
    set_first_error(fatal_selector_status, 105);
  }
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void selected_expert_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_indices,
    const long long* active_count, const long long* route_count, long long weight_start, long long bias_start,
    long long out_features, long long in_features, bool has_bias,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out, long long route_capacity,
    long long active_capacity, float output_scale, bool bias_span) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long batch_size = *route_count;
  if (batch_size < 0 || batch_size > route_capacity) {
    if (threadIdx.x == 0) set_first_error(fatal_selector_status, 211);
    return;
  }
  const long long start = bias_span ? bias_start : weight_start;
  const long long stop = start + (bias_span ? out_features : out_features * in_features);
  long long lo = 0, hi = count;
  while (lo < hi) {
    const long long mid = lo + (hi - lo) / 2;
    if (active_indices[mid] < start) lo = mid + 1; else hi = mid;
  }
  const long long first = lo;
  hi = count;
  while (lo < hi) {
    const long long mid = lo + (hi - lo) / 2;
    if (active_indices[mid] < stop) lo = mid + 1; else hi = mid;
  }
  for (long long pos = first + blockIdx.x; pos < lo; pos += gridDim.x) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long flat = active_indices[pos];
  const long long weight_stop = weight_start + out_features * in_features;
  const long long bias_stop = bias_start + out_features;
  const bool selected_weight = flat >= weight_start && flat < weight_stop;
  const bool selected_bias = has_bias && flat >= bias_start && flat < bias_stop;
  __shared__ double partial[kThreads];
  float value = 0.0f;
  if (selected_weight) {
    const long long local = flat - weight_start;
    const long long out = local / in_features;
    const long long feature = local - out * in_features;
    for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
      value += load_policy_operand(grad_output, sample * out_features + out, mixed) *
               load_policy_operand(input, sample * in_features + feature, mixed);
    }
  } else if (selected_bias) {
    const long long out = flat - bias_start;
    for (long long sample = threadIdx.x; sample < batch_size; sample += blockDim.x) {
      value += load_policy_operand(grad_output, sample * out_features + out, mixed);
    }
  }
  partial[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && *fatal_selector_status == 0 && *fatal_estimator_status == 0 && (selected_weight || selected_bias)) {
    values_out[pos] = partial[0] * output_scale;
  }
  __syncthreads();
  }
}

template <typename input_t, typename grad_t, bool mixed>
__global__ void selected_expert_tiled_kernel(
    const input_t* input, const grad_t* grad_output, const long long* active_indices,
    const long long* active_count, const long long* route_count, long long weight_start, long long bias_start,
    long long out_features, long long in_features, bool has_bias,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out, long long route_capacity,
    long long active_capacity, float output_scale, bool bias_span) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_selector_status, 101);
    return;
  }
  const long long batch_size = *route_count;
  if (batch_size < 0 || batch_size > route_capacity) {
    if (threadIdx.x == 0) set_first_error(fatal_selector_status, 211);
    return;
  }
  const long long start = bias_span ? bias_start : weight_start;
  const long long stop = start + (bias_span ? out_features : out_features * in_features);
  long long lo = 0, hi = count;
  while (lo < hi) {
    const long long mid = lo + (hi - lo) / 2;
    if (active_indices[mid] < start) lo = mid + 1; else hi = mid;
  }
  const long long first = lo;
  hi = count;
  while (lo < hi) {
    const long long mid = lo + (hi - lo) / 2;
    if (active_indices[mid] < stop) lo = mid + 1; else hi = mid;
  }
  const long long last = lo;
  constexpr int kThreadsPerItem = 128;
  const long long stride = static_cast<long long>(gridDim.x) * 2;
  __shared__ double partial[2][kThreadsPerItem];
  for (long long tile = first + static_cast<long long>(blockIdx.x) * 2;
       tile < last; tile += stride) {
    const int item_lane = threadIdx.x / kThreadsPerItem;
    const int lane = threadIdx.x % kThreadsPerItem;
    const long long pos = tile + item_lane;
    const bool valid = pos < last;
    const long long flat = valid ? active_indices[pos] : 0;
    double value = 0.0;
    if (valid) {
      if (bias_span) {
        const long long out = flat - bias_start;
        for (long long sample = lane; sample < batch_size; sample += kThreadsPerItem) {
          value += static_cast<double>(load_policy_operand(grad_output, sample * out_features + out, mixed));
        }
      } else {
        const long long local = flat - weight_start;
        const long long out = local / in_features;
        const long long feature = local - out * in_features;
        for (long long sample = lane; sample < batch_size; sample += kThreadsPerItem) {
          value += static_cast<double>(load_policy_operand(
                       grad_output, sample * out_features + out, mixed)) *
                   static_cast<double>(load_policy_operand(
                       input, sample * in_features + feature, mixed));
        }
      }
    }
    partial[item_lane][lane] = value;
    __syncthreads();
    for (int reduction = kThreadsPerItem >> 1; reduction > 0; reduction >>= 1) {
      if (lane < reduction) partial[item_lane][lane] += partial[item_lane][lane + reduction];
      __syncthreads();
    }
    if (lane == 0 && valid && *fatal_selector_status == 0 && *fatal_estimator_status == 0) {
      values_out[pos] = static_cast<float>(partial[item_lane][0]) * output_scale;
    }
    __syncthreads();
  }
}

template <typename input_t, typename grad_t, bool mixed>
void launch_selected_expert_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, at::Tensor route_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream,
    float output_scale) {
  const long long batch_size = static_cast<long long>(input.size(0));
  const long long active_capacity = static_cast<long long>(active_indices.numel());
  for (int span = 0; span < (has_bias ? 2 : 1); ++span) {
  selected_expert_tiled_kernel<input_t, grad_t, mixed><<<static_cast<unsigned int>(std::max(1LL, std::min((active_capacity + 1) / 2, 4096LL))), kThreads, 0, stream>>>(
      reinterpret_cast<const input_t*>(input.data_ptr()),
      reinterpret_cast<const grad_t*>(grad_output.data_ptr()),
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(route_count.data_ptr<int64_t>()),
      static_cast<long long>(weight_start), static_cast<long long>(bias_start),
      static_cast<long long>(out_features), static_cast<long long>(in_features),
      has_bias, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>(),
      batch_size, active_capacity, output_scale, span == 1);
  }
}

}  // namespace

void launch_moe_guarded_scratch_zero_out(at::Tensor source, at::Tensor weights, at::Tensor router,
                                         at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
                                         cudaStream_t stream) {
  const long long size = source.numel() + weights.numel() + router.numel();
  const int blocks = static_cast<int>(std::max(1LL, std::min(65535LL, (size + kThreads - 1) / kThreads)));
  moe_guarded_scratch_zero_kernel<<<blocks, kThreads, 0, stream>>>(
      source.data_ptr<float>(), source.numel(), weights.data_ptr<float>(), weights.numel(),
      router.data_ptr<float>(), router.numel(), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>());
}

void launch_moe_merge_route_status_out(at::Tensor route_status, at::Tensor update_guard,
                                       cudaStream_t stream) {
  moe_merge_route_status_kernel<<<1, 1, 0, stream>>>(route_status.data_ptr<int>(), update_guard.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_moe_route_activity_out(at::Tensor pre_indices, at::Tensor post_indices,
                                   at::Tensor activity_out, at::Tensor fatal_selector_status,
                                   cudaStream_t stream) {
  moe_route_activity_kernel<<<1, 1, 0, stream>>>(
      pre_indices.data_ptr<long long>(), post_indices.data_ptr<long long>(), pre_indices.size(0),
      post_indices.size(1), pre_indices.stride(0), pre_indices.stride(1), post_indices.stride(0),
      post_indices.stride(1), activity_out.data_ptr<long long>(), fatal_selector_status.data_ptr<int>());
}

void launch_moe_route_pack_out(
    at::Tensor top_indices, at::Tensor positions_out, at::Tensor ranks_out,
    at::Tensor counts_out, at::Tensor fatal_selector_status, cudaStream_t stream) {
  moe_route_pack_kernel<<<4, 1, 0, stream>>>(
      top_indices.data_ptr<long long>(), static_cast<long long>(top_indices.size(0)),
      static_cast<long long>(top_indices.size(1)), static_cast<long long>(positions_out.size(1)),
      positions_out.data_ptr<long long>(), ranks_out.data_ptr<long long>(),
      counts_out.data_ptr<long long>(), fatal_selector_status.data_ptr<int>());
}

void launch_moe_expert_dispatch_out(
    at::Tensor input, at::Tensor positions, at::Tensor ranks,
    at::Tensor route_count, at::Tensor route_weights,
    at::Tensor linear1_weight, at::Tensor linear1_bias,
    at::Tensor linear2_weight, at::Tensor linear2_bias,
    double dropout_probability, int64_t seed, at::Tensor fatal_status,
    at::Tensor input_out, at::Tensor pre_gelu_out, at::Tensor mask_out, at::Tensor dropped_out,
    at::Tensor values_out, at::Tensor mixed_out, cudaStream_t stream) {
  const long long route_capacity = static_cast<long long>(positions.numel());
  const long long threads = std::max(linear1_weight.size(0), input.size(1));
  TORCH_CHECK(threads <= 1024, "MoE expert width exceeds CUDA block capacity");
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.scalar_type(), "cat_moe_expert_dispatch", [&] {
    moe_expert_dispatch_kernel<scalar_t><<<static_cast<unsigned int>(route_capacity),
                                            static_cast<unsigned int>(threads), 0, stream>>>(
        input.data_ptr<scalar_t>(), positions.data_ptr<long long>(), ranks.data_ptr<long long>(),
        route_count.data_ptr<long long>(), route_weights.data_ptr<scalar_t>(),
        linear1_weight.data_ptr<scalar_t>(), linear1_bias.data_ptr<scalar_t>(),
        linear2_weight.data_ptr<scalar_t>(), linear2_bias.data_ptr<scalar_t>(),
        input.size(0), route_capacity, route_weights.size(1), input.size(1),
        linear1_weight.size(0), dropout_probability, static_cast<uint64_t>(seed),
        fatal_status.data_ptr<int>(), input_out.data_ptr<scalar_t>(), pre_gelu_out.data_ptr<scalar_t>(),
        mask_out.data_ptr<unsigned char>(), dropped_out.data_ptr<scalar_t>(),
        values_out.data_ptr<scalar_t>(), mixed_out.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_moe_expert_backward_out(
    at::Tensor input, at::Tensor pre_gelu, at::Tensor mask, at::Tensor dropped,
    at::Tensor values, at::Tensor residual_adjoint,
    at::Tensor positions, at::Tensor ranks, at::Tensor route_count,
    at::Tensor route_weights, at::Tensor linear1_weight, at::Tensor linear2_weight,
    double dropout_probability, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor source_adjoint_out, at::Tensor route_weight_adjoint_out,
    at::Tensor pre_adjoint_out, at::Tensor output_adjoint_out,
    cudaStream_t stream) {
  const long long route_capacity = static_cast<long long>(positions.numel());
  const long long threads = std::max(linear1_weight.size(0), input.size(1));
  TORCH_CHECK(threads <= 1024, "MoE expert width exceeds CUDA block capacity");
  moe_expert_backward_kernel<<<static_cast<unsigned int>(route_capacity),
                               static_cast<unsigned int>(threads), 0, stream>>>(
      input.data_ptr<float>(), pre_gelu.data_ptr<float>(), mask.data_ptr<unsigned char>(),
      dropped.data_ptr<float>(), values.data_ptr<float>(), residual_adjoint.data_ptr<float>(),
      positions.data_ptr<long long>(), ranks.data_ptr<long long>(), route_count.data_ptr<long long>(),
      route_weights.data_ptr<float>(), linear1_weight.data_ptr<float>(), linear2_weight.data_ptr<float>(),
      route_weights.size(0), route_capacity, route_weights.size(1), route_weight_adjoint_out.size(1),
      input.size(1), linear1_weight.size(0),
      dropout_probability, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      source_adjoint_out.data_ptr<float>(), route_weight_adjoint_out.data_ptr<float>(),
      pre_adjoint_out.data_ptr<float>(), output_adjoint_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_moe_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, at::Tensor route_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out, cudaStream_t stream) {
  (void)coordinate_count;
  if (input.scalar_type() == at::kHalf && grad_output.scalar_type() == at::kHalf) {
    launch_selected_expert_values<__half, __half, true>(
        input, grad_output, active_indices, active_count, route_count, weight_start, bias_start,
        out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
      kHalfUnscale);
    return;
  }
  if (input.scalar_type() == at::kHalf) {
    launch_selected_expert_values<__half, float, true>(
        input, grad_output, active_indices, active_count, route_count, weight_start, bias_start,
        out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
        kHalfUnscale);
    return;
  }
  if (grad_output.scalar_type() == at::kHalf) {
    launch_selected_expert_values<float, __half, true>(
        input, grad_output, active_indices, active_count, route_count, weight_start, bias_start,
        out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
        kHalfUnscale);
    return;
  }
  launch_selected_expert_values<float, float, false>(
      input, grad_output, active_indices, active_count, route_count, weight_start, bias_start,
      out_features, in_features, has_bias, fatal_selector_status, fatal_estimator_status, values_out, stream,
      1.0f);
}

namespace {

constexpr int kMoEWeightTile = 16;

__global__ void moe_all_active_weight_gradient_kernel(
    const float* input, const float* grad_output, const long long* route_count,
    long long weight_start, long long out_features, long long in_features,
    int* fatal_selector_status, const int* fatal_estimator_status, float* values_out,
    long long route_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *route_count;
  if (count < 0 || count > route_capacity) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
      set_first_error(fatal_selector_status, 211);
    }
    return;
  }
  const long long feature = static_cast<long long>(blockIdx.x) * kMoEWeightTile + threadIdx.x;
  const long long output = static_cast<long long>(blockIdx.y) * kMoEWeightTile + threadIdx.y;
  if (feature >= in_features || output >= out_features) return;
  float value = 0.0f;
  for (long long row = 0; row < count; ++row) {
    value += input[row * in_features + feature] * grad_output[row * out_features + output];
  }
  if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) {
    values_out[weight_start + output * in_features + feature] = value;
  }
}

__global__ void moe_all_active_bias_gradient_kernel(
    const float* grad_output, const long long* route_count, long long bias_start,
    long long out_features, int* fatal_selector_status, const int* fatal_estimator_status,
    float* values_out, long long route_capacity) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *route_count;
  if (count < 0 || count > route_capacity) {
    if (threadIdx.x == 0) set_first_error(fatal_selector_status, 211);
    return;
  }
  const long long output = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output >= out_features) return;
  float value = 0.0f;
  for (long long row = 0; row < count; ++row) value += grad_output[row * out_features + output];
  if (*fatal_selector_status == 0 && *fatal_estimator_status == 0) {
    values_out[bias_start + output] = value;
  }
}

}  // namespace

void launch_moe_all_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor route_count,
    int64_t weight_start, int64_t bias_start, int64_t out_features, int64_t in_features,
    bool has_bias, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, cudaStream_t stream) {
  const dim3 threads(kMoEWeightTile, kMoEWeightTile);
  const dim3 blocks(
      static_cast<unsigned int>((in_features + kMoEWeightTile - 1) / kMoEWeightTile),
      static_cast<unsigned int>((out_features + kMoEWeightTile - 1) / kMoEWeightTile));
  moe_all_active_weight_gradient_kernel<<<blocks, threads, 0, stream>>>(
      input.data_ptr<float>(), grad_output.data_ptr<float>(), route_count.data_ptr<long long>(),
      weight_start, out_features, in_features, fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>(), input.size(0));
  if (has_bias) {
    moe_all_active_bias_gradient_kernel<<<static_cast<unsigned int>((out_features + kThreads - 1) / kThreads),
                                          kThreads, 0, stream>>>(
        grad_output.data_ptr<float>(), route_count.data_ptr<long long>(), bias_start, out_features,
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        values_out.data_ptr<float>(), input.size(0));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace cat::moe

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace cat::dropout {
namespace {
__device__ __forceinline__ void set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

template <typename scalar_t>
__global__ void dropout_forward_kernel(const scalar_t* input, int64_t capacity,
                                       const long long* element_count, int* fatal_status,
                                       float keep, uint64_t seed, uint8_t* mask,
                                       scalar_t* output) {
  if (*fatal_status != 0) return;
  const long long count = *element_count;
  if (count < 0 || count > capacity) {
    set_first_error(fatal_status, 1);
    return;
  }
  if (count == 0) return;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float input_value = static_cast<float>(input[index]);
  if (!isfinite(input_value)) {
    set_first_error(fatal_status, 2);
    return;
  }
  const uint64_t bits = splitmix64(seed ^ (static_cast<uint64_t>(index) * 0xD2B74407B1CE6E93ull));
  const float u = static_cast<float>((bits >> 40) & 0xFFFFFFull) * (1.0f / 16777216.0f);
  const uint8_t active = u < keep ? 1 : 0;
  mask[index] = active;
  output[index] = active ? static_cast<scalar_t>(input_value / keep) : static_cast<scalar_t>(0.0f);
}

template <typename scalar_t>
__global__ void dropout_backward_kernel(const scalar_t* grad, const uint8_t* mask,
                                        int64_t capacity, const long long* element_count,
                                        int* fatal_status, float keep, scalar_t* output) {
  if (*fatal_status != 0) return;
  const long long count = *element_count;
  if (count < 0 || count > capacity) {
    set_first_error(fatal_status, 3);
    return;
  }
  if (count == 0) return;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float grad_value = static_cast<float>(grad[index]);
  if (!isfinite(grad_value)) {
    set_first_error(fatal_status, 4);
    return;
  }
  output[index] = mask[index] != 0 ? static_cast<scalar_t>(grad_value / keep) : static_cast<scalar_t>(0.0f);
}
}

void launch_seeded_dropout_out(at::Tensor input, double probability, int64_t seed,
                                    at::Tensor element_count, at::Tensor fatal_status,
                                    at::Tensor mask_out, at::Tensor output_out,
                                    cudaStream_t stream) {
  const int64_t n = input.numel();
  if (n == 0) return;
  constexpr int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  const float keep = 1.0f - static_cast<float>(probability);
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.scalar_type(), "cat_step_seeded_dropout", [&] {
    dropout_forward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        input.data_ptr<scalar_t>(), n, element_count.data_ptr<long long>(),
        fatal_status.data_ptr<int>(), keep, static_cast<uint64_t>(seed),
        mask_out.data_ptr<uint8_t>(), output_out.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_seeded_dropout_backward_out(at::Tensor grad_output, at::Tensor mask,
                                             double probability, at::Tensor element_count,
                                             at::Tensor fatal_status, at::Tensor grad_input_out,
                                             cudaStream_t stream) {
  const int64_t n = grad_output.numel();
  if (n == 0) return;
  constexpr int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  const float keep = 1.0f - static_cast<float>(probability);
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(grad_output.scalar_type(), "cat_step_seeded_dropout_backward", [&] {
    dropout_backward_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        grad_output.data_ptr<scalar_t>(), mask.data_ptr<uint8_t>(), n,
        element_count.data_ptr<long long>(), fatal_status.data_ptr<int>(),
        keep, grad_input_out.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

// Allocation-free selected embedding-coordinate gradient kernel.
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <cmath>

namespace cat::embedding {
namespace {
constexpr int kThreads = 256;

__device__ void set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__global__ void embedding_selected_backward_validate_kernel(
    const long long* selected_tiles, long long selected_tile_count,
    long long embedding_dim, const long long* active_count,
    long long active_capacity, int* fatal_status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *fatal_status != 0) return;
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    set_first_error(fatal_status, 741);
    return;
  }
  long long previous = -1;
  for (long long tile = 0; tile < selected_tile_count; ++tile) {
    const long long selected = selected_tiles[tile];
    if (selected < 0 || selected >= embedding_dim || selected <= previous) {
      set_first_error(fatal_status, 745);
      return;
    }
    previous = selected;
  }
}

__global__ void embedding_selected_backward_kernel(
    const long long* row_ids, const float* selected_grad_output, const long long* selected_tiles,
    long long batch_size, long long selected_tile_count,
    const long long* active_indices, long long active_capacity,
    const long long* active_count, long long weight_start, long long row_count,
    long long embedding_dim, int* fatal_status, float* values_out) {
  if (*fatal_status != 0) {
    return;
  }
  if (*fatal_status != 0) return;
  const long long count = *active_count;
  const long long ordinal =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ordinal >= count) {
    return;
  }
  const long long local = active_indices[ordinal] - weight_start;
  const long long coordinate_count = row_count * embedding_dim;
  if (local < 0 || local >= coordinate_count) {
    return;
  }
  const long long row = local / embedding_dim;
  const long long column = local - row * embedding_dim;
  long long selected_column = -1;
  for (long long tile = 0; tile < selected_tile_count; ++tile) {
    if (selected_tiles[tile] == column) {
      selected_column = tile;
      break;
    }
  }
  if (selected_column < 0) return;
  double sum = 0.0;
  for (long long example = 0; example < batch_size; ++example) {
    const long long example_row = row_ids[example];
    if (example_row < 0 || example_row >= row_count) {
      set_first_error(fatal_status, 743);
      return;
    }
    const float gradient = selected_grad_output[example * selected_tile_count + selected_column];
    if (!isfinite(gradient)) {
      set_first_error(fatal_status, 744);
      return;
    }
    if (example_row == row) {
      sum += static_cast<double>(gradient);
    }
  }
  values_out[ordinal] = static_cast<float>(sum);
}
}  // namespace

void launch_embedding_selected_backward_values_out(
    at::Tensor row_ids, at::Tensor selected_grad_output, at::Tensor selected_tiles,
    at::Tensor active_indices,
    at::Tensor active_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_status, at::Tensor values_out,
    cudaStream_t stream) {
  const int blocks = static_cast<int>((active_indices.numel() + kThreads - 1) / kThreads);
  embedding_selected_backward_validate_kernel<<<1, 1, 0, stream>>>(
      selected_tiles.data_ptr<long long>(), selected_tiles.numel(), embedding_dim,
      active_count.data_ptr<long long>(), active_indices.numel(), fatal_status.data_ptr<int>());
  embedding_selected_backward_kernel<<<blocks, kThreads, 0, stream>>>(
      row_ids.data_ptr<long long>(), selected_grad_output.data_ptr<float>(),
      selected_tiles.data_ptr<long long>(), row_ids.numel(), selected_tiles.numel(),
      active_indices.data_ptr<long long>(), active_indices.numel(),
      active_count.data_ptr<long long>(), weight_start, row_count, embedding_dim,
      fatal_status.data_ptr<int>(), values_out.data_ptr<float>());
}

__global__ void tied_embedding_validate_token_kernel(
    const long long* token_ids, long long token_count, long long row_count,
    int* fatal_status, const int* fatal_estimator_status) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ordinal >= token_count || *fatal_status != 0 || *fatal_estimator_status != 0) return;
  const long long token = token_ids[ordinal];
  if (token < 0 || token >= row_count) {
    set_first_error(fatal_status, 753);
  }
}

__global__ void tied_embedding_validate_active_kernel(
    const long long* active_indices, const long long* active_count,
    long long active_capacity, long long coordinate_count, int* fatal_status, const int* fatal_estimator_status) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (*fatal_status != 0 || *fatal_estimator_status != 0) return;
  const long long count = *active_count;
  if (count < 0 || count > active_capacity) {
    if (ordinal == 0) set_first_error(fatal_status, 751);
    return;
  }
  if (ordinal >= count || *fatal_status != 0) return;
  const long long index = active_indices[ordinal];
  if (index < 0 || index >= coordinate_count ||
      (ordinal > 0 && index <= active_indices[ordinal - 1])) {
    set_first_error(fatal_status, 752);
  }
}

__global__ void tied_embedding_backward_kernel(
    const float* logits_adjoint, const float* final_norm, const float* hidden_adjoint,
    const long long* token_ids, const long long* active_indices, const long long* active_count,
    long long token_count, long long row_count, long long embedding_dim,
    long long weight_start, long long row_count_span, int* fatal_status, const int* fatal_estimator_status,
    float* values_out) {
  if (*fatal_status != 0 || *fatal_estimator_status != 0) return;
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long count = *active_count;
  if (ordinal >= count) return;
  const long long global_index = active_indices[ordinal];
  const long long local = global_index - weight_start;
  const long long span = row_count_span * embedding_dim;
  if (local < 0 || local >= span) return;
  const long long row = local / embedding_dim;
  const long long column = local - row * embedding_dim;
  float output_head = 0.0f;
  float lookup = 0.0f;
  for (long long position = 0; position < token_count; ++position) {
    output_head += logits_adjoint[position * row_count + row] *
                   final_norm[position * embedding_dim + column];
    if (token_ids[position] == row) {
      lookup += hidden_adjoint[position * embedding_dim + column];
    }
  }
  if (*fatal_status == 0 && *fatal_estimator_status == 0) values_out[ordinal] = output_head + lookup;
}

void launch_tied_embedding_backward_values_out(
    at::Tensor logits_adjoint, at::Tensor final_norm, at::Tensor hidden_adjoint,
    at::Tensor token_ids, at::Tensor active_indices, at::Tensor active_count,
    int64_t coordinate_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_status, at::Tensor fatal_estimator_status, at::Tensor values_out,
    cudaStream_t stream) {
  constexpr int threads = 256;
  const int token_blocks = static_cast<int>((token_ids.numel() + threads - 1) / threads);
  const int active_blocks = static_cast<int>((active_indices.numel() + threads - 1) / threads);
  if (token_blocks != 0) {
    tied_embedding_validate_token_kernel<<<token_blocks, threads, 0, stream>>>(
        token_ids.data_ptr<long long>(), token_ids.numel(), row_count, fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  }
  if (active_blocks != 0) {
    tied_embedding_validate_active_kernel<<<active_blocks, threads, 0, stream>>>(
        active_indices.data_ptr<long long>(), active_count.data_ptr<long long>(), active_indices.numel(),
        coordinate_count, fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  }
  if (active_blocks != 0) {
    tied_embedding_backward_kernel<<<active_blocks, threads, 0, stream>>>(
        logits_adjoint.data_ptr<float>(), final_norm.data_ptr<float>(), hidden_adjoint.data_ptr<float>(),
        token_ids.data_ptr<long long>(), active_indices.data_ptr<long long>(),
        active_count.data_ptr<long long>(), token_ids.numel(), row_count, embedding_dim, weight_start, row_count,
        fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), values_out.data_ptr<float>());
  }
}

}  // namespace cat::embedding

#include <ATen/ATen.h>
#include <cuda_runtime.h>

namespace cat::optimiser {

namespace {

constexpr int kBlocks = 256;
constexpr int kThreads = 256;

__device__ void set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__device__ long long lower_bound_prefix(
    const long long* values, long long count, long long target) {
  long long lo = 0;
  long long hi = count;
  while (lo < hi) {
    const long long mid = lo + ((hi - lo) >> 1);
    if (values[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__global__ void validate_sorted_prefix_kernel(
    const long long* indices, const long long* count_device,
    const long long* parameter_starts, const long long* parameter_stops,
    int* fatal_selector_status, long long index_capacity, long long parameter_count) {
  if (*fatal_selector_status != 0) {
    return;
  }
  const long long count = count_device[0];
  if (count < 0 || count > index_capacity) {
    set_first_error(fatal_selector_status, 10);
    return;
  }
  if (parameter_count <= 0) {
    if (count != 0) {
      set_first_error(fatal_selector_status, 11);
    }
    return;
  }
  const long long first_start = parameter_starts[0];
  const long long last_stop = parameter_stops[parameter_count - 1];
  const long long stride = blockDim.x * gridDim.x;
  for (long long pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += stride) {
    const long long global = indices[pos];
    if (global < first_start || global >= last_stop) {
      set_first_error(fatal_selector_status, 12);
      return;
    }
    if (pos > 0 && global < indices[pos - 1]) {
      set_first_error(fatal_selector_status, 13);
      return;
    }
  }
}

__global__ void sparse_segment_descriptor_kernel(
    const long long* indices, const long long* count_device,
    const long long* parameter_starts, const long long* parameter_stops,
    int* fatal_selector_status, long long* segment_descriptor,
    long long index_capacity, long long parameter_count) {
  if (*fatal_selector_status != 0) {
    return;
  }
  const long long count = count_device[0];
  if (count < 0 || count > index_capacity) {
    set_first_error(fatal_selector_status, 10);
    return;
  }
  const long long stride = blockDim.x * gridDim.x;
  for (long long row = blockIdx.x * blockDim.x + threadIdx.x; row < parameter_count; row += stride) {
    const long long start = parameter_starts[row];
    const long long stop = parameter_stops[row];
    if (stop < start || (row > 0 && start != parameter_stops[row - 1])) {
      set_first_error(fatal_selector_status, 14);
      return;
    }
    const long long offset = lower_bound_prefix(indices, count, start);
    const long long stop_offset = lower_bound_prefix(indices, count, stop);
    segment_descriptor[2 * row] = offset;
    segment_descriptor[2 * row + 1] = stop_offset - offset;
  }
}

}  // namespace

void launch_sparse_segment_descriptor_out(
    at::Tensor indices, at::Tensor count, at::Tensor parameter_starts,
    at::Tensor parameter_stops, at::Tensor fatal_selector_status,
    at::Tensor segment_descriptor, cudaStream_t stream) {
  const long long index_capacity = static_cast<long long>(indices.numel());
  const long long parameter_count = static_cast<long long>(parameter_starts.numel());
  validate_sorted_prefix_kernel<<<kBlocks, kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(parameter_starts.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(parameter_stops.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(),
      index_capacity,
      parameter_count);
  sparse_segment_descriptor_kernel<<<kBlocks, kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(parameter_starts.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(parameter_stops.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(),
      reinterpret_cast<long long*>(segment_descriptor.data_ptr<int64_t>()),
      index_capacity,
      parameter_count);
}

}  // namespace cat::optimiser

namespace cat::residual {

namespace {

__device__ inline void residual_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__device__ inline long long ridx(long long n, long long c, long long y, long long x,
                                 long long C, long long H, long long W) {
  return ((n * C + c) * H + y) * W + x;
}

__global__ void residual_validate_kernel(const float* active_mask, long long site,
    const long long* element_count, long long rows, int* status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *status != 0) return;
  if (site < 0 || site >= 5 || element_count[0] < rows || element_count[0] <= 0) {
    residual_error(status, 301);
    return;
  }
  for (long long index = 0; index < 5; ++index) {
    const float value = active_mask[index];
    if (!isfinite(value) || (value != 0.0f && value != 1.0f)) {
      residual_error(status, 302);
      return;
    }
  }
}

__global__ void residual_backward_validate_kernel(
    const float* active_mask, long long site, const long long* element_count,
    const long long* active_indices, const long long* active_count,
    long long index_capacity, long long coordinate_count,
    long long conv1_start, long long conv1_stop, long long conv2_start, long long conv2_stop,
    long long bn1w_start, long long bn1w_stop, long long bn1b_start, long long bn1b_stop,
    long long bn2w_start, long long bn2w_stop, long long bn2b_start, long long bn2b_stop,
    int* status, const int* estimator_status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *status != 0 || *estimator_status != 0) return;
  if (site < 0 || site >= 5 || element_count[0] <= 0 || active_count[0] < 0 ||
      active_count[0] > index_capacity) {
    residual_error(status, 306);
    return;
  }
  for (long long index = 0; index < 5; ++index) {
    const float value = active_mask[index];
    if (!isfinite(value) || (value != 0.0f && value != 1.0f)) {
      residual_error(status, 307);
      return;
    }
  }
  const long long count = active_count[0];
  for (long long position = 0; position < count; ++position) {
    const long long coordinate = active_indices[position];
    if (coordinate < 0 || coordinate >= coordinate_count ||
        (position > 0 && coordinate <= active_indices[position - 1])) {
      residual_error(status, 308);
      return;
    }
  }
}

__global__ void residual_identity_kernel(const float* input, float* output,
    long long total, const long long* capacity, int* status) {
  if (*status != 0) return;
  (void)capacity;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) output[i] = input[i];
}

__global__ void residual_conv_kernel(const float* input, const float* weight, float* output,
    long long N, long long Cin, long long C, long long H, long long W,
    const float* active_mask, long long site, const long long* capacity, int* status) {
  if (*status != 0) return;
  if (active_mask[site] == 0.0f) return;
  (void)capacity;
  const long long total = N * C * H * W;
  if (N > capacity[0]) { residual_error(status, 303); return; }
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    const long long x = i % W, y = (i / W) % H, c = (i / (H * W)) % C;
    const long long n = i / (C * H * W);
    float value = 0.0f;
    for (long long ic = 0; ic < Cin; ++ic)
      for (long long ky = -1; ky <= 1; ++ky)
        for (long long kx = -1; kx <= 1; ++kx) {
          const long long iy = y + ky, ix = x + kx;
          if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            value += input[ridx(n, ic, iy, ix, Cin, H, W)] *
                     weight[((c * Cin + ic) * 3 + ky + 1) * 3 + kx + 1];
        }
    output[i] = value;
  }
}

__global__ void residual_bn_kernel(const float* input, const float* weight,
    const float* bias, float* affine_state, float* relu_output, float* stats,
    float* running_mean, float* running_var, long long N, long long C,
    long long H, long long W, float eps, float momentum,
    const float* active_mask, long long site, bool apply_relu, int* status) {
  if (*status != 0) return;
  if (active_mask[site] == 0.0f) return;
  const long long c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const long long count = N * H * W;
  if (count <= 1) { residual_error(status, 304); return; }
  double mean = 0.0, m2 = 0.0;
  long long seen = 0;
  for (long long n = 0; n < N; ++n) for (long long y = 0; y < H; ++y)
    for (long long x = 0; x < W; ++x) {
      const float v = input[ridx(n, c, y, x, C, H, W)];
      if (!isfinite(v)) { residual_error(status, 305); return; }
      ++seen;
      const double delta = static_cast<double>(v) - mean;
      mean += delta / static_cast<double>(seen);
      const double delta2 = static_cast<double>(v) - mean;
      m2 += delta * delta2;
    }
  const float mean_value = static_cast<float>(mean);
  const float variance = fmaxf(static_cast<float>(m2 / static_cast<double>(count)), 0.0f);
  const float invstd = rsqrtf(variance + eps);
  stats[c] = mean_value; stats[C + c] = invstd;
  running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mean_value;
  const float unbiased = variance * static_cast<float>(count) / static_cast<float>(count - 1);
  running_var[c] = (1.0f - momentum) * running_var[c] + momentum * unbiased;
  for (long long n = 0; n < N; ++n) for (long long y = 0; y < H; ++y)
    for (long long x = 0; x < W; ++x) {
      const long long i = ridx(n, c, y, x, C, H, W);
      const float normal = (input[i] - mean) * invstd;
      const float affine = normal * weight[c] + bias[c];
      affine_state[i] = affine;
      if (apply_relu) relu_output[i] = fmaxf(affine, 0.0f);
    }
}

__global__ void residual_relu_add_kernel(const float* branch, const float* input,
    float* add_state, float* output, long long total, const long long* capacity,
    const float* active_mask, long long site, int* status) {
  if (*status != 0) return;
  if (active_mask[site] == 0.0f) return;
  for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    const float add = branch[i] + input[i]; add_state[i] = add;
    output[i] = fmaxf(add, 0.0f);
  }
}

// Each channel reduction runs once before its adjoint is overwritten.
__global__ void residual_gate_kernel(const float* upstream, const float* add,
    float* adjoint, long long total, const float* mask, long long site, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0 || mask[site] == 0.0f) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) adjoint[i] = upstream[i] * (add[i] > 0.0f ? 1.0f : 0.0f);
}

__global__ void residual_bn_reduce_kernel(const float* adjoint, const float* state,
    const float* stats, double* reduction, long long N, long long C,
    long long H, long long W, const float* mask, long long site, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0 || mask[site] == 0.0f) return;
  const long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;
  double sum = 0.0, product = 0.0;
  for (long long n = 0; n < N; ++n)
    for (long long y = 0; y < H; ++y)
      for (long long x = 0; x < W; ++x) {
        const long long i = ridx(n, c, y, x, C, H, W);
        const double gy = adjoint[i];
        const double xhat = (state[i] - stats[c]) * stats[C + c];
        sum += gy;
        product += gy * xhat;
      }
  reduction[c] = sum;
  reduction[C + c] = product;
}

__global__ void residual_bn_adjoint_kernel(float* adjoint, const float* state,
    const float* stats, const float* gamma, const double* reduction,
    long long N, long long C, long long H, long long W,
    const float* mask, long long site, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0 || mask[site] == 0.0f) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * C * H * W) return;
  const long long c = (i / (H * W)) % C;
  const double M = static_cast<double>(N * H * W);
  const double xhat = (state[i] - stats[c]) * stats[C + c];
  adjoint[i] = static_cast<float>(static_cast<double>(gamma[c]) * stats[C + c] / M *
      (M * static_cast<double>(adjoint[i]) - reduction[c] - xhat * reduction[C + c]));
}

// Preserve the original double Conv2 input accumulation before the FP32 ReLU gate.
__global__ void residual_conv2_adjoint_kernel(const float* adjoint, const float* weight,
    const float* relu, float* output, long long N, long long C, long long H,
    long long W, const float* mask, long long site, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0 || mask[site] == 0.0f) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * C * H * W) return;
  const long long x = i % W, y = (i / W) % H, c = (i / (H * W)) % C;
  const long long n = i / (C * H * W);
  double value = 0.0;
  for (long long oc = 0; oc < C; ++oc)
    for (long long ky = -1; ky <= 1; ++ky)
      for (long long kx = -1; kx <= 1; ++kx) {
        const long long oy = y - ky, ox = x - kx;
        if (oy < 0 || oy >= H || ox < 0 || ox >= W) continue;
        value += static_cast<double>(adjoint[ridx(n, oc, oy, ox, C, H, W)]) *
            weight[((oc * C + c) * 3 + ky + 1) * 3 + kx + 1];
      }
  output[i] = static_cast<float>(value) * (relu[i] > 0.0f ? 1.0f : 0.0f);
}

__global__ void residual_param_kernel(const float* input, const float* relu1,
    const float* d_conv1, const float* d_conv2, const double* reduction,
    const long long* indices, const long long* count,
    long long conv1_start, long long conv2_start, long long bn1w_start,
    long long bn1b_start, long long bn2w_start, long long bn2b_start,
    float* values, long long N, long long C, long long H, long long W,
    const float* mask, long long site, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0 || mask[site] == 0.0f) return;
  if (static_cast<long long>(blockIdx.x) >= *count) return;
  const long long starts[] = {conv1_start, conv2_start, bn1w_start, bn1b_start, bn2w_start, bn2b_start};
  const long long lengths[] = {C * C * 9, C * C * 9, C, C, C, C};
  long long remaining = static_cast<long long>(blockIdx.x);
  long long p = -1;
  for (int span = 0; span < 6; ++span) {
    const long long first = cat::selected::lower_bound(indices, *count, starts[span]);
    const long long last = cat::selected::lower_bound(indices, *count, starts[span] + lengths[span]);
    if (remaining < last - first) {
      p = first + remaining;
      break;
    }
    remaining -= last - first;
  }
  if (p < 0) return;
  const long long g = indices[p];
  __shared__ float partials[256];
  partials[threadIdx.x] = 0.0f;
  bool supported = false;
  if (g >= bn2b_start && g < bn2b_start + C) {
    if (threadIdx.x == 0) partials[0] = reduction[g - bn2b_start];
    supported = true;
  } else if (g >= bn2w_start && g < bn2w_start + C) {
    if (threadIdx.x == 0) partials[0] = reduction[C + g - bn2w_start];
    supported = true;
  } else if (g >= bn1b_start && g < bn1b_start + C) {
    if (threadIdx.x == 0) partials[0] = reduction[2 * C + g - bn1b_start];
    supported = true;
  } else if (g >= bn1w_start && g < bn1w_start + C) {
    if (threadIdx.x == 0) partials[0] = reduction[3 * C + g - bn1w_start];
    supported = true;
  } else {
    const bool second = g >= conv2_start && g < conv2_start + C * C * 9;
    const bool first = g >= conv1_start && g < conv1_start + C * C * 9;
    if (first || second) {
      const long long q = g - (second ? conv2_start : conv1_start);
      const long long oc = q / (C * 9), rem = q % (C * 9), ic = rem / 9;
      const long long ky = (rem / 3) % 3 - 1, kx = rem % 3 - 1;
      const float* activation = second ? relu1 : input;
      const float* adjoint = second ? d_conv2 : d_conv1;
      float value = 0.0f;
      const long long sample_count = N * H * W;
      for (long long sample = threadIdx.x; sample < sample_count; sample += 256) {
        const long long n = sample / (H * W);
        const long long y = (sample / W) % H;
        const long long x = sample % W;
        const long long iy = y + ky, ix = x + kx;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
          value += activation[ridx(n, ic, iy, ix, C, H, W)] *
              adjoint[ridx(n, oc, y, x, C, H, W)];
      }
      partials[threadIdx.x] = value;
      supported = true;
    }
  }
  __syncthreads();
  for (int width = 128; width > 0; width >>= 1) {
    if (threadIdx.x < width) partials[threadIdx.x] += partials[threadIdx.x + width];
    __syncthreads();
  }
  if (threadIdx.x == 0 && supported) values[p] = partials[0];
}

__global__ void residual_input_kernel(const float* upstream, const float* add,
    const float* weight, const float* adjoint, const float* mask, long long site,
    float* output, long long N, long long C, long long H, long long W, int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N * C * H * W) return;
  if (mask[site] == 0.0f) {
    output[i] = upstream[i];
    return;
  }
  const long long x = i % W, y = (i / W) % H, c = (i / (H * W)) % C;
  const long long n = i / (C * H * W);
  double value = 0.0;
  for (long long oc = 0; oc < C; ++oc)
    for (long long ky = -1; ky <= 1; ++ky)
      for (long long kx = -1; kx <= 1; ++kx) {
        const long long oy = y - ky, ox = x - kx;
        if (oy < 0 || oy >= H || ox < 0 || ox >= W) continue;
        value += adjoint[ridx(n, oc, oy, ox, C, H, W)] *
            weight[((oc * C + c) * 3 + ky + 1) * 3 + kx + 1];
      }
  output[i] = value + upstream[i] * (add[i] > 0.0f ? 1.0f : 0.0f);
}

__global__ void residual_relu_gate_inplace_kernel(float* adjoint, const float* relu,
    long long total, const float* active_mask, long long site, int* status,
    const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) adjoint[i] *= active_mask[site] != 0.0f && relu[i] > 0.0f ? 1.0f : 0.0f;
}

__global__ void residual_skip_add_kernel(float* input_grad, const float* upstream,
    const float* add, const float* active_mask, long long site, long long total,
    int* status, const int* estimator_status) {
  if (*status != 0 || *estimator_status != 0) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    if (active_mask[site] == 0.0f) input_grad[i] = upstream[i];
    else input_grad[i] += upstream[i] * (add[i] > 0.0f ? 1.0f : 0.0f);
  }
}

}  // namespace

void launch_residual_forward(
    at::Tensor input, at::Tensor active_mask, int64_t site_ordinal, at::Tensor element_count,
    at::Tensor conv1_weight, at::Tensor bn1_weight, at::Tensor bn1_bias,
    at::Tensor bn1_running_mean, at::Tensor bn1_running_var, at::Tensor conv2_weight,
    at::Tensor bn2_weight, at::Tensor bn2_bias, at::Tensor bn2_running_mean,
    at::Tensor bn2_running_var, double bn_eps, double bn_momentum, at::Tensor output,
    at::Tensor conv1_state, at::Tensor bn1_state, at::Tensor relu1_state,
    at::Tensor conv2_state, at::Tensor bn2_state, at::Tensor add_state,
    at::Tensor bn1_batch_stats, at::Tensor bn2_batch_stats, at::Tensor fatal_status,
    cudaStream_t stream) {
  const long long N=input.size(0), Cin=input.size(1), H=input.size(2), W=input.size(3), C=conv1_weight.size(0);
  const int blocks=static_cast<int>((input.numel()+255)/256);
  residual_validate_kernel<<<1,1,0,stream>>>(active_mask.data_ptr<float>(), site_ordinal,
      element_count.data_ptr<long long>(), N, fatal_status.data_ptr<int>());
  residual_identity_kernel<<<blocks,256,0,stream>>>(input.data_ptr<float>(),output.data_ptr<float>(),input.numel(),element_count.data_ptr<long long>(),fatal_status.data_ptr<int>());
  residual_conv_kernel<<<blocks,256,0,stream>>>(input.data_ptr<float>(),conv1_weight.data_ptr<float>(),conv1_state.data_ptr<float>(),N,Cin,C,H,W,active_mask.data_ptr<float>(),site_ordinal,element_count.data_ptr<long long>(),fatal_status.data_ptr<int>());
  residual_bn_kernel<<<(C+255)/256,256,0,stream>>>(conv1_state.data_ptr<float>(),bn1_weight.data_ptr<float>(),bn1_bias.data_ptr<float>(),bn1_state.data_ptr<float>(),relu1_state.data_ptr<float>(),bn1_batch_stats.data_ptr<float>(),bn1_running_mean.data_ptr<float>(),bn1_running_var.data_ptr<float>(),N,C,H,W,bn_eps,bn_momentum,active_mask.data_ptr<float>(),site_ordinal,true,fatal_status.data_ptr<int>());
  residual_conv_kernel<<<blocks,256,0,stream>>>(relu1_state.data_ptr<float>(),conv2_weight.data_ptr<float>(),conv2_state.data_ptr<float>(),N,C,C,H,W,active_mask.data_ptr<float>(),site_ordinal,element_count.data_ptr<long long>(),fatal_status.data_ptr<int>());
  residual_bn_kernel<<<(C+255)/256,256,0,stream>>>(conv2_state.data_ptr<float>(),bn2_weight.data_ptr<float>(),bn2_bias.data_ptr<float>(),bn2_state.data_ptr<float>(),bn2_state.data_ptr<float>(),bn2_batch_stats.data_ptr<float>(),bn2_running_mean.data_ptr<float>(),bn2_running_var.data_ptr<float>(),N,C,H,W,bn_eps,bn_momentum,active_mask.data_ptr<float>(),site_ordinal,false,fatal_status.data_ptr<int>());
  residual_relu_add_kernel<<<blocks,256,0,stream>>>(bn2_state.data_ptr<float>(),input.data_ptr<float>(),add_state.data_ptr<float>(),output.data_ptr<float>(),input.numel(),element_count.data_ptr<long long>(),active_mask.data_ptr<float>(),site_ordinal,fatal_status.data_ptr<int>());
}

void launch_residual_backward(
    at::Tensor grad_output, at::Tensor input, at::Tensor active_mask, int64_t site_ordinal,
    at::Tensor element_count, at::Tensor conv1_weight, at::Tensor conv2_weight,
    at::Tensor bn1_weight, at::Tensor bn2_weight, at::Tensor conv1_state, at::Tensor bn1_state,
    at::Tensor relu1_state, at::Tensor conv2_state, at::Tensor bn2_state, at::Tensor add_state,
    at::Tensor bn1_batch_stats, at::Tensor bn2_batch_stats, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t conv1_start, int64_t conv2_start, int64_t bn1w_start,
    int64_t bn1b_start, int64_t bn2w_start, int64_t bn2b_start, at::Tensor backward_workspace,
    at::Tensor reduction_workspace, at::Tensor input_grad,
    at::Tensor values_out, at::Tensor fatal_status, at::Tensor fatal_estimator_status, cudaStream_t stream) {
  const long long N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
  const int blocks = static_cast<int>((input.numel() + 255) / 256);
  float* d_conv2 = backward_workspace.data_ptr<float>();
  float* d_conv1 = d_conv2 + backward_workspace.numel() / 2;
  double* reduction = reduction_workspace.data_ptr<double>();
  const float* mask = active_mask.data_ptr<float>();
  int* status = fatal_status.data_ptr<int>();
  const int* estimator_status = fatal_estimator_status.data_ptr<int>();
  residual_backward_validate_kernel<<<1, 1, 0, stream>>>(
      mask, site_ordinal, element_count.data_ptr<long long>(),
      active_indices.data_ptr<long long>(), active_count.data_ptr<long long>(),
      active_indices.numel(), coordinate_count,
      conv1_start, conv1_start + conv1_weight.numel(),
      conv2_start, conv2_start + conv2_weight.numel(),
      bn1w_start, bn1w_start + C, bn1b_start, bn1b_start + C,
      bn2w_start, bn2w_start + C, bn2b_start, bn2b_start + C, status, estimator_status);
  int host_status = 0;
  int host_estimator_status = 0;
  cudaMemcpyAsync(&host_status, status, sizeof(host_status), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(&host_estimator_status, estimator_status, sizeof(host_estimator_status), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  if (host_status != 0 || host_estimator_status != 0) return;
  residual_gate_kernel<<<blocks, 256, 0, stream>>>(
      grad_output.data_ptr<float>(), add_state.data_ptr<float>(), d_conv2,
      input.numel(), mask, site_ordinal, status, estimator_status);
  residual_bn_reduce_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
      d_conv2, conv2_state.data_ptr<float>(), bn2_batch_stats.data_ptr<float>(),
      reduction, N, C, H, W, mask, site_ordinal, status, estimator_status);
  residual_bn_adjoint_kernel<<<blocks, 256, 0, stream>>>(
      d_conv2, conv2_state.data_ptr<float>(), bn2_batch_stats.data_ptr<float>(),
      bn2_weight.data_ptr<float>(), reduction, N, C, H, W, mask, site_ordinal, status, estimator_status);
  auto grad_conv2_output = at::from_blob(
      d_conv2, {N, C, H, W}, at::TensorOptions().dtype(at::kFloat).device(input.device()));
  auto conv2_backward = at::convolution_backward(
      grad_conv2_output, relu1_state, conv2_weight, std::nullopt,
      {1, 1}, {1, 1}, {1, 1}, false, {0, 0}, 1, {true, false, false});
  auto d_conv1_tensor = at::from_blob(
      d_conv1, {N, C, H, W}, at::TensorOptions().dtype(at::kFloat).device(input.device()));
  d_conv1_tensor.copy_(std::get<0>(conv2_backward));
  residual_relu_gate_inplace_kernel<<<blocks, 256, 0, stream>>>(
      d_conv1, relu1_state.data_ptr<float>(), input.numel(), mask, site_ordinal, status, estimator_status);
  residual_bn_reduce_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
      d_conv1, conv1_state.data_ptr<float>(), bn1_batch_stats.data_ptr<float>(),
      reduction + 2 * C, N, C, H, W, mask, site_ordinal, status, estimator_status);
  residual_bn_adjoint_kernel<<<blocks, 256, 0, stream>>>(
      d_conv1, conv1_state.data_ptr<float>(), bn1_batch_stats.data_ptr<float>(),
      bn1_weight.data_ptr<float>(), reduction + 2 * C, N, C, H, W, mask, site_ordinal, status, estimator_status);
  auto conv1_backward = at::convolution_backward(
      d_conv1_tensor, input, conv1_weight, std::nullopt,
      {1, 1}, {1, 1}, {1, 1}, false, {0, 0}, 1, {true, false, false});
  input_grad.copy_(std::get<0>(conv1_backward));
  residual_skip_add_kernel<<<blocks, 256, 0, stream>>>(
      input_grad.data_ptr<float>(), grad_output.data_ptr<float>(), add_state.data_ptr<float>(),
      mask, site_ordinal, input.numel(), status, estimator_status);
  const int pblocks = static_cast<int>(active_indices.numel());
  if (pblocks != 0) residual_param_kernel<<<pblocks, 256, 0, stream>>>(
      input.data_ptr<float>(), relu1_state.data_ptr<float>(), d_conv1, d_conv2, reduction,
      active_indices.data_ptr<long long>(), active_count.data_ptr<long long>(),
      conv1_start, conv2_start, bn1w_start, bn1b_start, bn2w_start, bn2b_start,
      values_out.data_ptr<float>(), N, C, H, W, mask, site_ordinal, status, estimator_status);
}

}  // namespace cat::residual
