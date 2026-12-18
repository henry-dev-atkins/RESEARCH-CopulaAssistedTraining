// Allocation-free selector ranking/publication and selected-energy kernels.
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace cat::selection {
namespace {

__device__ void set_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__device__ int load_selector_status(int* status) {
  cuda::atomic_ref<int, cuda::thread_scope_device> atomic_status(*status);
  return atomic_status.load(cuda::memory_order_relaxed);
}

__device__ void atomic_add_i64(long long* address, long long value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(address),
            static_cast<unsigned long long>(value));
}

__device__ unsigned long long splitmix64(unsigned long long value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

__device__ void digest_fold(
    unsigned long long* digest_state, unsigned long long tag,
    unsigned long long value) {
  const unsigned long long mixed = splitmix64(tag ^ value);
  digest_state[0] = splitmix64(digest_state[0] ^ mixed);
  digest_state[1] = splitmix64(digest_state[1] + mixed + tag);
  digest_state[2] = splitmix64(digest_state[2] ^ (mixed << 1U));
  digest_state[3] = splitmix64(digest_state[3] + (mixed >> 1U) + value);
}

__device__ void digest_fold_mask(
    unsigned long long* digest_state, const float* values, long long count) {
  digest_fold(digest_state, 0x554E49544D41534BULL,
              static_cast<unsigned long long>(count));
  for (long long index = 0; index < count; ++index) {
    digest_fold(digest_state, 0x554E49544D41534BULL +
                                  static_cast<unsigned long long>(index + 1),
                values[index] != 0.0F ? 1ULL : 0ULL);
  }
}

__device__ unsigned long long selector_key(
    long long selector_seed, unsigned long long child_code,
    long long unit_id) {
  unsigned long long state = static_cast<unsigned long long>(selector_seed);
  state = splitmix64(state ^ child_code);
  return splitmix64(state ^ static_cast<unsigned long long>(unit_id));
}

__device__ bool rank_precedes(
    long long left, long long right, long long mode, const double* scores,
    const unsigned long long* keys) {
  if (mode == 1 || mode == 2 || mode == 5) {
    return keys[left] < keys[right] ||
           (keys[left] == keys[right] && left < right);
  }
  if (mode == 3) {
    return scores[left] > scores[right] ||
           (scores[left] == scores[right] && left < right);
  }
  return scores[left] < scores[right] ||
         (scores[left] == scores[right] && left < right);
}

__device__ long long lower_bound_prefix(
    const long long* values, long long count, long long target) {
  long long left = 0;
  long long right = count;
  while (left < right) {
    const long long middle = left + ((right - left) / 2);
    if (values[middle] < target) {
      left = middle + 1;
    } else {
      right = middle;
    }
  }
  return left;
}

__device__ void write_segment_descriptors(
    const long long* indices, long long count,
    const long long* parameter_starts, const long long* parameter_stops,
    long long parameter_count, long long* descriptor) {
  for (long long row = 0; row < parameter_count; ++row) {
    const long long start = parameter_starts[row];
    const long long stop = parameter_stops[row];
    const long long begin = lower_bound_prefix(indices, count, start);
    const long long end = lower_bound_prefix(indices, count, stop);
    descriptor[2 * row] = begin;
    descriptor[2 * row + 1] = end - begin;
  }
}

__device__ void copy_segment_descriptors(
    const long long* source, long long parameter_count, long long* target) {
  for (long long index = 0; index < parameter_count * 2; ++index) {
    target[index] = source[index];
  }
}

__device__ bool select_unit(
    long long unit, const long long* unit_offsets, const long long* unit_indices,
    const long long* unit_costs, float* selected_unit_mask,
    double* selected_variance_mass, const float* variance, bool variance_scored,
    long long* selected_cost, long long* operation_counts) {
  if (selected_unit_mask[unit] != 0.0F) {
    return true;
  }
  selected_unit_mask[unit] = 1.0F;
  *selected_cost += unit_costs[unit];
  operation_counts[2] += 1;
  if (!variance_scored) {
    operation_counts[3] += unit_costs[unit];
  }
  return true;
}

__global__ void initialise_selector_counts_kernel(
    long long* active_count_out, long long* dormant_count_out,
    long long* operation_counts,
    const int* fatal_status, const int* fatal_estimator_status) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (*fatal_status != 0 || *fatal_estimator_status != 0) return;
  *active_count_out = 0;
  *dormant_count_out = 0;
  for (long long index = 0; index < 8; ++index) {
    operation_counts[index] = 0;
  }
}

__global__ void initialise_selector_unit_state_kernel(
    long long unit_count, long long selector_mode, long long selector_seed,
    double* unit_scores, unsigned long long* unit_keys, long long* unit_order,
    float* selected_unit_mask, int* fatal_status, const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long unit = blockIdx.x * blockDim.x + threadIdx.x;
  if (unit >= unit_count) {
    return;
  }
  if (selector_mode != 3 && selector_mode != 4) {
    unit_scores[unit] = 0.0;
  }
  unit_keys[unit] = selector_key(selector_seed, 0ULL, unit);
  unit_order[unit] = unit;
  selected_unit_mask[unit] = 0.0F;
}

__global__ void initialise_cyclic_selector_keys_kernel(
    long long unit_count, long long selector_seed, long long cyclic_step,
    unsigned long long* unit_keys, int* fatal_status,
    const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) return;
  const long long unit = blockIdx.x * blockDim.x + threadIdx.x;
  if (unit >= unit_count) return;
  const long long start = static_cast<long long>(
      static_cast<unsigned long long>(selector_seed) %
      static_cast<unsigned long long>(unit_count));
  unit_keys[unit] = static_cast<unsigned long long>(
      (unit - start - (cyclic_step % unit_count) + unit_count + unit_count) % unit_count);
}

__global__ void merge_selector_order_kernel(
    const long long* source_order, long long* destination_order,
    const double* unit_scores, const unsigned long long* unit_keys,
    long long unit_count, long long width, long long selector_mode,
    long long* operation_counts, int* fatal_status,
    const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) return;
  const long long output = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output >= unit_count) return;
  const long long segment = (output / (2 * width)) * (2 * width);
  const long long middle = min(segment + width, unit_count);
  const long long end = min(segment + 2 * width, unit_count);
  const long long diagonal = output - segment;
  const long long left_count = middle - segment;
  const long long right_count = end - middle;
  long long low = max(0LL, diagonal - right_count);
  long long high = min(diagonal, left_count);
  while (low <= high) {
    const long long left = low + (high - low) / 2;
    const long long right = diagonal - left;
    if (left > 0 && right < right_count &&
        rank_precedes(source_order[middle + right], source_order[segment + left - 1],
                      selector_mode, unit_scores, unit_keys)) {
      high = left - 1;
    } else if (right > 0 && left < left_count &&
               rank_precedes(source_order[segment + left], source_order[middle + right - 1],
                             selector_mode, unit_scores, unit_keys)) {
      low = left + 1;
    } else {
      low = left;
      break;
    }
  }
  const long long left = low;
  const long long right = diagonal - left;
  const bool take_left = left < left_count &&
      (right >= right_count ||
       rank_precedes(source_order[segment + left], source_order[middle + right],
                     selector_mode, unit_scores, unit_keys));
  destination_order[output] = take_left
      ? source_order[segment + left]
      : source_order[middle + right];
  atomic_add_i64(operation_counts + 1, 1LL);
}

__global__ void publish_selector_order_kernel(
    const long long* ranked_order, long long* unit_order, long long unit_count,
    int* fatal_status, const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) return;
  const long long unit = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (unit < unit_count) unit_order[unit] = ranked_order[unit];
}

__global__ void reduce_variance_mass_blocks_kernel(
    const long long* candidates, long long candidate_count,
    const long long* candidate_unit_ids, const float* selected_unit_mask,
    const float* variance, long long managed_count,
    double* requested_partials, double* selected_partials,
    long long* operation_counts, int* fatal_status,
    const int* fatal_estimator_status) {
  __shared__ double requested[256];
  __shared__ double selected[256];
  __shared__ long long counts[256];
  const long long local = threadIdx.x;
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + local;
  double requested_value = 0.0;
  double selected_value = 0.0;
  long long selected_count = 0;
  if (ordinal < candidate_count && *fatal_estimator_status == 0 &&
      load_selector_status(fatal_status) == 0) {
    const long long coordinate = candidates[ordinal];
    if (coordinate < 0 || coordinate >= managed_count) {
      set_first_error(fatal_status, 707);
    } else {
      const double value = static_cast<double>(variance[coordinate]);
      if (!isfinite(value) || value < 0.0) {
        set_first_error(fatal_status, 708);
      } else {
        requested_value = value;
        const long long unit = candidate_unit_ids[ordinal];
        if (selected_unit_mask[unit] != 0.0F) {
          selected_value = value;
          selected_count = 1;
        }
      }
    }
  }
  requested[local] = requested_value;
  selected[local] = selected_value;
  counts[local] = selected_count;
  __syncthreads();
  for (long long stride = 128; stride > 0; stride >>= 1) {
    if (local < stride) {
      requested[local] += requested[local + stride];
      selected[local] += selected[local + stride];
      counts[local] += counts[local + stride];
    }
    __syncthreads();
  }
  if (local == 0) {
    if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) {
      return;
    }
    requested_partials[blockIdx.x] = requested[0];
    selected_partials[blockIdx.x] = selected[0];
    atomic_add_i64(operation_counts + 3, counts[0]);
  }
}

__global__ void finalise_variance_mass_kernel(
    const double* requested_partials, const double* selected_partials,
    long long block_count,
    long long candidate_count, double* requested_mass,
    double* selected_mass, long long* operation_counts,
    int* fatal_status, const int* fatal_estimator_status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *fatal_estimator_status != 0 ||
      load_selector_status(fatal_status) != 0) return;
  double requested = 0.0;
  double selected = 0.0;
  for (long long block = 0; block < block_count; ++block) {
    requested += requested_partials[block];
    selected += selected_partials[block];
  }
  *requested_mass = requested;
  *selected_mass = selected;
  operation_counts[5] = candidate_count;
}

__global__ void score_variance_units_kernel(
    const long long* unit_offsets, const long long* unit_indices, long long unit_index_count,
    const long long* unit_costs, long long unit_count, const float* variance,
    long long managed_count, double* unit_scores, unsigned long long* unit_keys,
    long long* unit_order, float* selected_unit_mask, long long selector_seed,
    int* fatal_status, const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long unit = blockIdx.x * blockDim.x + threadIdx.x;
  if (unit >= unit_count) {
    return;
  }
  unit_keys[unit] = selector_key(selector_seed, 0ULL, unit);
  unit_order[unit] = unit;
  selected_unit_mask[unit] = 0.0F;
  const long long begin = unit_offsets[unit];
  const long long end = unit_offsets[unit + 1];
  if (begin < 0 || end < begin || end > unit_index_count ||
      unit_costs[unit] != end - begin || unit_costs[unit] <= 0) {
    set_first_error(fatal_status, 704);
    return;
  }
  double aggregate_value = 0.0;
  for (long long position = begin; position < end; ++position) {
    const long long coordinate = unit_indices[position];
    if (coordinate < 0 || coordinate >= managed_count) {
      set_first_error(fatal_status, 705);
      return;
    }
    const double value = static_cast<double>(variance[coordinate]);
    if (!isfinite(value) || value < 0.0) {
      set_first_error(fatal_status, 706);
      return;
    }
    aggregate_value += value;
  }
  unit_scores[unit] = aggregate_value / static_cast<double>(unit_costs[unit]);
}

__global__ void validate_unit_indices_kernel(
    const long long* unit_indices, long long unit_index_count,
    long long managed_count, long long unit_count, double* unit_scores,
    unsigned long long* unit_keys,
    long long* unit_order, float* selected_unit_mask, long long selector_seed,
    int* fatal_status, const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position < unit_index_count) {
    const long long unit = position;
    if (unit < unit_count) {
      unit_scores[unit] = 0.0;
      unit_keys[unit] = selector_key(selector_seed, 0ULL, unit);
      unit_order[unit] = unit;
      selected_unit_mask[unit] = 0.0F;
    }
  }
  if (position >= unit_index_count) {
    return;
  }
  const long long coordinate = unit_indices[position];
  if (coordinate < 0 || coordinate >= managed_count) {
    set_first_error(fatal_status, 705);
  }
}

__global__ void selector_kernel(
    const long long* trainable, long long trainable_count,
    const long long* forced, long long forced_count,
    const long long* candidates, long long candidate_count,
    const long long* candidate_unit_ids, const long long* unit_offsets,
    const long long* unit_indices,
    long long unit_index_count, const long long* unit_costs,
    const long long* unit_strata, long long unit_count,
    const long long* parameter_starts, const long long* parameter_stops,
    long long parameter_count,
    const float* variance, long long managed_count, long long selector_mode,
    long long stratum_count, long long minimum_per_stratum,
    long long candidate_budget, long long selector_seed, long long cyclic_step,
    int* fatal_status, const int* fatal_estimator_status,
    long long* active_out, long long* dormant_out, long long* active_count_out,
    long long* dormant_count_out, double* unit_scores,
    unsigned long long* unit_keys, long long* unit_order,
    float* selected_unit_mask, const long long* ranked_order,
    long long* operation_counts,
    double* requested_variance_mass, double* selected_variance_mass,
    long long* whole_unit_overshoot, long long* active_parameter_descriptors,
    long long* dormant_parameter_descriptors, long long* active_owner_descriptors,
    long long* dormant_owner_descriptors,
    long long* active_forced_gradient_descriptors,
    long long* dormant_forced_gradient_descriptors,
    long long* active_exact_pack_descriptors,
    long long* dormant_exact_pack_descriptors,
    unsigned long long* active_schedule_digest_state) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (*fatal_status != 0 || *fatal_estimator_status != 0) return;
  *requested_variance_mass = 0.0;
  *selected_variance_mass = 0.0;
  *whole_unit_overshoot = 0;
  for (long long row = 0; row < parameter_count; ++row) {
    if (parameter_stops[row] < parameter_starts[row] ||
        (row > 0 && parameter_starts[row] != parameter_stops[row - 1])) {
      set_first_error(fatal_status, 719);
      return;
    }
  }
  const bool variance_scored = selector_mode == 3 || selector_mode == 4;
  if (unit_offsets[0] != 0 || unit_offsets[unit_count] != unit_index_count) {
    set_first_error(fatal_status, 701);
    return;
  }
  for (long long index = 0; index < forced_count; ++index) {
    const long long coordinate = forced[index];
    if (coordinate < 0 || coordinate >= managed_count) {
      set_first_error(fatal_status, 702);
      return;
    }
  }
  if (selector_mode == 0) {
    for (long long unit = 0; unit < unit_count; ++unit) {
      selected_unit_mask[unit] = 1.0F;
      operation_counts[2] += 1;
    }
    for (long long index = 0; index < candidate_count; ++index) {
      const long long coordinate = candidates[index];
      const long long unit = candidate_unit_ids[index];
      if (coordinate < 0 || coordinate >= managed_count || unit < 0 ||
          unit >= unit_count) {
        set_first_error(fatal_status, 703);
        return;
      }
      operation_counts[3] += 1;
    }
  } else {
    for (long long unit = 0; unit < unit_count; ++unit) {
      const long long begin = unit_offsets[unit];
      const long long end = unit_offsets[unit + 1];
      if (begin < 0 || end < begin || end > unit_index_count ||
          unit_costs[unit] != end - begin || unit_costs[unit] <= 0) {
        set_first_error(fatal_status, 704);
        return;
      }
      const long long stratum = unit_strata[unit];
      if ((stratum_count == 0 && stratum != -1) ||
          (stratum_count > 0 && (stratum < 0 || stratum >= stratum_count))) {
        set_first_error(fatal_status, 713);
        return;
      }
      if (variance_scored) {
        operation_counts[0] += 1;
        continue;
      }
      // Random and cyclic CAT modes rank units by seeded keys. Their variance
      // scores are unused, so validation is performed in parallel beforehand.
      // §2.30 ranks aggregate variance by coordinate density, not raw size.
      operation_counts[0] += 1;
    }
    long long selected_cost = 0;
    if (stratum_count > 0) {
      if (selector_mode != 2 || minimum_per_stratum <= 0) {
        set_first_error(fatal_status, 714);
        return;
      }
      // §2.30: exactly the declared minimum is drawn from each stable
      // stratum before the remaining global coordinate budget is spent.
      for (long long stratum = 0; stratum < stratum_count; ++stratum) {
        for (long long pick = 0; pick < minimum_per_stratum; ++pick) {
          long long best = -1;
          unsigned long long best_key = 0ULL;
          const unsigned long long stratum_code =
              0x51554F5441000000ULL + static_cast<unsigned long long>(stratum);
          for (long long unit = 0; unit < unit_count; ++unit) {
            if (unit_strata[unit] != stratum || selected_unit_mask[unit] != 0.0F) {
              continue;
            }
            const unsigned long long key =
                selector_key(selector_seed, stratum_code, unit);
            if (best < 0 || key < best_key || (key == best_key && unit < best)) {
              best = unit;
              best_key = key;
            }
          }
          if (best < 0 || !select_unit(
                              best, unit_offsets, unit_indices, unit_costs,
                              selected_unit_mask, selected_variance_mass,
                              variance, variance_scored, &selected_cost,
                              operation_counts)) {
            if (*fatal_status == 0) {
              set_first_error(fatal_status, 715);
            }
            return;
          }
        }
      }
      // Remaining candidates use the separate global child stream code 2.
      for (long long unit = 0; unit < unit_count; ++unit) {
        unit_keys[unit] = selector_key(selector_seed, 2ULL, unit);
      }
    } else if (selector_mode == 5) {
      const long long start = static_cast<long long>(
          static_cast<unsigned long long>(selector_seed) %
          static_cast<unsigned long long>(unit_count));
      for (long long unit = 0; unit < unit_count; ++unit) {
        unit_keys[unit] = static_cast<unsigned long long>(
            (unit - start - (cyclic_step % unit_count) + unit_count + unit_count) % unit_count);
      }
    }

    for (long long ordinal = 0;
         ordinal < unit_count && selected_cost < candidate_budget; ++ordinal) {
      const long long unit = ranked_order[ordinal];
      if (!select_unit(unit, unit_offsets, unit_indices, unit_costs,
                       selected_unit_mask, selected_variance_mass, variance,
                       variance_scored, &selected_cost, operation_counts)) {
        return;
      }
    }
    if (selected_cost < candidate_budget) {
      set_first_error(fatal_status, 710);
      return;
    }
    *whole_unit_overshoot = selected_cost - candidate_budget;
  }
  if (selector_mode == 0) {
    long long active_count = 0;
    long long candidate_cursor = 0;
    long long forced_cursor = 0;
    for (long long trainable_cursor = 0; trainable_cursor < trainable_count;
         ++trainable_cursor) {
      const long long coordinate = trainable[trainable_cursor];
      if (coordinate < 0 || coordinate >= managed_count) {
        set_first_error(fatal_status, 711);
        return;
      }
      if (forced_cursor < forced_count && forced[forced_cursor] < coordinate) {
        set_first_error(fatal_status, 718);
        return;
      }
      if (forced_cursor < forced_count && forced[forced_cursor] == coordinate) {
        forced_cursor += 1;
        active_out[active_count++] = coordinate;
        continue;
      }
      if (candidate_cursor >= candidate_count ||
          candidates[candidate_cursor] != coordinate) {
        set_first_error(fatal_status, 716);
        return;
      }
      const long long unit = candidate_unit_ids[candidate_cursor];
      if (unit < 0 || unit >= unit_count) {
        set_first_error(fatal_status, 717);
        return;
      }
      active_out[active_count++] = coordinate;
      candidate_cursor += 1;
    }
    if (forced_cursor != forced_count || candidate_cursor != candidate_count) {
      set_first_error(fatal_status, 718);
      return;
    }
    if (active_count != trainable_count) {
      set_first_error(fatal_status, 712);
      return;
    }
    *active_count_out = active_count;
    *dormant_count_out = 0;
    digest_fold(active_schedule_digest_state, 0x5354455000000000ULL,
                static_cast<unsigned long long>(selector_seed));
    digest_fold(active_schedule_digest_state, 0x4359434C49430000ULL,
                static_cast<unsigned long long>(cyclic_step));
    digest_fold(active_schedule_digest_state, 0x4143544956450000ULL,
                static_cast<unsigned long long>(active_count));
    digest_fold(active_schedule_digest_state, 0x444F524D414E5400ULL, 0ULL);
    digest_fold_mask(active_schedule_digest_state, selected_unit_mask, unit_count);
    digest_fold(active_schedule_digest_state, 0x4F56455253484F54ULL, 0ULL);
    if (trainable_count > 0) dormant_out[0] = -1;
    write_segment_descriptors(
        active_out, active_count, parameter_starts, parameter_stops,
        parameter_count, active_parameter_descriptors);
    write_segment_descriptors(
        dormant_out, 0, parameter_starts, parameter_stops,
        parameter_count, dormant_parameter_descriptors);
    copy_segment_descriptors(
        active_parameter_descriptors, parameter_count, active_owner_descriptors);
    copy_segment_descriptors(
        dormant_parameter_descriptors, parameter_count, dormant_owner_descriptors);
    copy_segment_descriptors(
        active_parameter_descriptors, parameter_count,
        active_forced_gradient_descriptors);
    copy_segment_descriptors(
        dormant_parameter_descriptors, parameter_count,
        dormant_forced_gradient_descriptors);
    copy_segment_descriptors(
        active_parameter_descriptors, parameter_count,
        active_exact_pack_descriptors);
    copy_segment_descriptors(
        dormant_parameter_descriptors, parameter_count,
        dormant_exact_pack_descriptors);
    return;
  }
  // Sparse coordinate publication is performed by the parallel kernels below.
  // The unit-level CAT decision above remains serial and deterministic.
  return;
}

__global__ void validate_sparse_inputs_kernel(
    const long long* trainable, long long trainable_count,
    const long long* forced, long long forced_count,
    const long long* candidates, long long candidate_count,
    const long long* candidate_unit_ids, long long unit_count,
    const long long* parameter_stops, long long parameter_count,
    long long managed_count, int* fatal_status, const int* fatal_estimator_status) {
  if (load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0) return;
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ordinal < trainable_count) {
    const long long coordinate = trainable[ordinal];
    const bool valid = coordinate >= 0 && coordinate < managed_count &&
        (ordinal == 0 || coordinate > trainable[ordinal - 1]) &&
        parameter_count > 0 && coordinate < parameter_stops[parameter_count - 1];
    if (!valid) set_first_error(fatal_status, 711);
  }
  if (ordinal < candidate_count) {
    const long long coordinate = candidates[ordinal];
    const long long position = lower_bound_prefix(trainable, trainable_count, coordinate);
    const long long forced_position = lower_bound_prefix(forced, forced_count, coordinate);
    const bool valid = coordinate >= 0 && coordinate < managed_count &&
        (ordinal == 0 || coordinate > candidates[ordinal - 1]) &&
        position < trainable_count && trainable[position] == coordinate &&
        candidate_unit_ids[ordinal] >= 0 && candidate_unit_ids[ordinal] < unit_count &&
        (forced_position >= forced_count || forced[forced_position] != coordinate);
    if (!valid) set_first_error(fatal_status, 716);
  }
  if (ordinal < forced_count) {
    const long long coordinate = forced[ordinal];
    const long long position = lower_bound_prefix(trainable, trainable_count, coordinate);
    const long long candidate_position = lower_bound_prefix(candidates, candidate_count, coordinate);
    const bool valid = coordinate >= 0 && coordinate < managed_count &&
        (ordinal == 0 || coordinate > forced[ordinal - 1]) &&
        position < trainable_count && trainable[position] == coordinate &&
        (candidate_position >= candidate_count || candidates[candidate_position] != coordinate);
    if (!valid) set_first_error(fatal_status, 718);
  }
}

__global__ void mark_sparse_candidates_kernel(
    const long long* candidates, const long long* candidate_unit_ids,
    long long candidate_count, const float* selected_unit_mask,
    long long* prefix_workspace, const int* fatal_status,
    const int* fatal_estimator_status) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ordinal >= candidate_count || *fatal_status != 0 || *fatal_estimator_status != 0) return;
  const long long unit = candidate_unit_ids[ordinal];
  prefix_workspace[ordinal] = selected_unit_mask[unit] != 0.0F ? 1 : 0;
}

__global__ void block_exclusive_scan_kernel(
    long long* prefix_workspace, long long* block_sums, long long count,
    const int* fatal_status, const int* fatal_estimator_status) {
  if (threadIdx.x != 0 || *fatal_status != 0 || *fatal_estimator_status != 0) return;
  const long long start = static_cast<long long>(blockIdx.x) * 256;
  const long long stop = min(start + 256, count);
  long long running = 0;
  for (long long ordinal = start; ordinal < stop; ++ordinal) {
    const long long flag = prefix_workspace[ordinal];
    prefix_workspace[ordinal] = running;
    running += flag;
  }
  block_sums[blockIdx.x] = running;
}

__global__ void scan_block_offsets_kernel(
    long long* block_sums, long long* block_offsets, long long block_count,
    const int* fatal_status, const int* fatal_estimator_status) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *fatal_status != 0 ||
      *fatal_estimator_status != 0) return;
  long long offset = 0;
  for (long long block = 0; block < block_count; ++block) {
    const long long sum = block_sums[block];
    block_offsets[block] = offset;
    offset += sum;
  }
}

__global__ void add_scan_offsets_kernel(
    long long* prefix_workspace, const long long* block_offsets, long long count,
    const int* fatal_status, const int* fatal_estimator_status) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ordinal >= count || *fatal_status != 0 || *fatal_estimator_status != 0) return;
  prefix_workspace[ordinal] += block_offsets[blockIdx.x];
}

__global__ void write_sparse_active_kernel(
    const long long* forced, long long forced_count,
    const long long* candidates, const long long* candidate_unit_ids,
    long long candidate_count, const float* selected_unit_mask,
    const long long* selected_prefix, long long* active_out,
    const int* fatal_status, const int* fatal_estimator_status) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (*fatal_status != 0 || *fatal_estimator_status != 0) return;
  if (ordinal < candidate_count) {
    const long long unit = candidate_unit_ids[ordinal];
    if (selected_unit_mask[unit] != 0.0F) {
      const long long forced_before = lower_bound_prefix(forced, forced_count, candidates[ordinal]);
      const long long position = forced_before + selected_prefix[ordinal];
      active_out[position] = candidates[ordinal];
    }
  }
  if (ordinal < forced_count) {
    const long long coordinate = forced[ordinal];
    const long long candidate_before = lower_bound_prefix(candidates, candidate_count, coordinate);
    const long long selected_before = candidate_before < candidate_count
        ? selected_prefix[candidate_before]
        : (candidate_count == 0 ? 0 : selected_prefix[candidate_count - 1] +
            (selected_unit_mask[candidate_unit_ids[candidate_count - 1]] != 0.0F ? 1 : 0));
    active_out[ordinal + selected_before] = coordinate;
  }
}

__global__ void finalize_sparse_selection_kernel(
    const long long* forced, long long forced_count,
    const long long* candidates, const long long* candidate_unit_ids,
    long long candidate_count, const float* selected_unit_mask,
    const long long* selected_prefix, long long trainable_count,
    long long candidate_budget, long long unit_count, long long selector_seed,
    long long cyclic_step, const long long* block_sums,
    const long long* block_offsets, long long block_count,
    const long long* whole_unit_overshoot,
    int* fatal_status, const int* fatal_estimator_status,
    long long* active_count, long long* dormant_count,
    long long* operation_counts, unsigned long long* digest_state) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *fatal_status != 0 ||
      *fatal_estimator_status != 0) return;
  const long long selected_candidates = block_count == 0 ? 0 :
      block_offsets[block_count - 1] + block_sums[block_count - 1];
  const long long active = forced_count + selected_candidates;
  if (active < forced_count + candidate_budget) {
    set_first_error(fatal_status, 712);
    return;
  }
  if (active > trainable_count) {
    set_first_error(fatal_status, 731);
    return;
  }
  *active_count = active;
  *dormant_count = trainable_count - active;
  operation_counts[4] = *dormant_count;
  digest_fold(digest_state, 0x5354455000000000ULL,
              static_cast<unsigned long long>(selector_seed));
  digest_fold(digest_state, 0x4359434C49430000ULL,
              static_cast<unsigned long long>(cyclic_step));
  digest_fold(digest_state, 0x4143544956450000ULL,
              static_cast<unsigned long long>(active));
  digest_fold(digest_state, 0x444F524D414E5400ULL,
              static_cast<unsigned long long>(*dormant_count));
  digest_fold_mask(digest_state, selected_unit_mask, unit_count);
  digest_fold(digest_state, 0x4F56455253484F54ULL,
              static_cast<unsigned long long>(*whole_unit_overshoot));
}

__global__ void selected_mean_energy_kernel(
    const long long* active_indices, long long active_capacity,
    const long long* active_count, const float* exact_values,
    const long long* candidate_indices, long long candidate_capacity, const float* dormant_means,
    long long dormant_capacity, const long long* dormant_count,
    int* fatal_selector_status, int* fatal_estimator_status,
    double* fraction_out, bool* applicable_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *fatal_selector_status != 0 ||
      *fatal_estimator_status != 0) {
    return;
  }
  const long long selected_size = *active_count;
  const long long dormant_size = *dormant_count;
  if (selected_size < 0 || selected_size > active_capacity) {
    set_first_error(fatal_selector_status, 721);
    return;
  }
  if (dormant_size < 0 || dormant_size > dormant_capacity) {
    set_first_error(fatal_estimator_status, 722);
    return;
  }
  double denominator = 0.0;
  double numerator = 0.0;
  for (long long coordinate = 0; coordinate < selected_size; ++coordinate) {
    const long long index = active_indices[coordinate];
    long long lower = 0;
    long long upper = candidate_capacity;
    while (lower < upper) {
      const long long middle = lower + (upper - lower) / 2;
      if (candidate_indices[middle] < index) lower = middle + 1;
      else upper = middle;
    }
    const bool candidate = lower < candidate_capacity && candidate_indices[lower] == index;
    if (!candidate) continue;
    const double value = static_cast<double>(exact_values[coordinate]);
    if (!isfinite(value)) {
      *fraction_out = 0.0;
      *applicable_out = false;
      set_first_error(fatal_selector_status, 723);
      return;
    }
    const double energy = value * value;
    numerator += energy;
    denominator += energy;
  }
  for (long long coordinate = 0; coordinate < dormant_size; ++coordinate) {
    const double value = static_cast<double>(dormant_means[coordinate]);
    if (!isfinite(value)) {
      *fraction_out = 0.0;
      *applicable_out = false;
      set_first_error(fatal_estimator_status, 724);
      return;
    }
    denominator += value * value;
  }
  if (dormant_size == 0) {
    *fraction_out = 1.0;
    *applicable_out = true;
  } else if (!isfinite(denominator) || denominator <= 0.0 || !isfinite(numerator)) {
    *fraction_out = 0.0;
    *applicable_out = false;
  } else {
    *fraction_out = numerator / denominator;
    *applicable_out = true;
  }
}

__global__ void validate_counted_partition_bounds_kernel(
    const long long* input_count, long long input_capacity, long long total,
    long long parameters, const int* runtime_status, const int* estimator_status,
    long long* validation_scratch) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *runtime_status != 0 || *estimator_status != 0) return;
  const long long count = *input_count;
  *validation_scratch = count < 0 || count > input_capacity || count > total || parameters == 0;
}

__global__ void validate_counted_partition_kernel(
    const long long* input_indices, long long input_capacity, const long long* input_count,
    const long long* trainable, long long total, const long long* forced, long long forced_size,
    const long long* starts, const long long* stops, long long parameters,
    int* runtime_status, const int* estimator_status,
    long long* validation_scratch) {
  if (*runtime_status != 0 || *estimator_status != 0) return;
  if (atomicAdd(reinterpret_cast<unsigned long long*>(validation_scratch), 0ULL) != 0ULL) return;
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long count = *input_count;
  if (ordinal == 0) {
    bool valid = stops[parameters - 1] == total;
    for (long long p = 0; valid && p < parameters; ++p) {
      valid = (p == 0 ? starts[p] == 0 : starts[p] == stops[p - 1]) &&
              starts[p] >= 0 && stops[p] >= starts[p];
    }
    if (!valid) {
      atomicOr(reinterpret_cast<unsigned long long*>(validation_scratch), 1ULL);
    }
  }
  if (ordinal < total) {
    const long long coordinate = trainable[ordinal];
    const bool valid = coordinate == ordinal;
    if (!valid) {
      atomicOr(reinterpret_cast<unsigned long long*>(validation_scratch), 1ULL);
    }
  }
  if (ordinal < count) {
    const long long coordinate = input_indices[ordinal];
    const long long position = lower_bound_prefix(trainable, total, coordinate);
    const bool valid = coordinate >= 0 &&
        (ordinal == 0 || coordinate > input_indices[ordinal - 1]) &&
        position < total && trainable[position] == coordinate;
    if (!valid) {
      atomicOr(reinterpret_cast<unsigned long long*>(validation_scratch), 1ULL);
    }
  }
  if (ordinal < forced_size) {
    const long long coordinate = forced[ordinal];
    const long long position = lower_bound_prefix(input_indices, count, coordinate);
    const bool valid = coordinate >= 0 &&
        (ordinal == 0 || coordinate > forced[ordinal - 1]) &&
        position < count && input_indices[position] == coordinate;
    if (!valid) {
      atomicOr(reinterpret_cast<unsigned long long*>(validation_scratch), 1ULL);
    }
  }
}

__global__ void finalize_counted_partition_validation_kernel(
    const long long* validation_scratch, int* runtime_status, const int* estimator_status,
    long long* active_count, long long* dormant_count) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *runtime_status != 0 || *estimator_status != 0) return;
  if (*validation_scratch != 0) {
    *active_count = 0;
    *dormant_count = 0;
    set_first_error(runtime_status, 730);
  }
}

__global__ void partition_counted_outputs_kernel(
    const long long* input_indices, const long long* input_count,
    const long long* trainable, long long total,
    int* runtime_status, const int* estimator_status,
    long long* active_out, long long* dormant_out,
    long long* active_count, long long* dormant_count) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long count = *input_count;
  if (*runtime_status != 0 || *estimator_status != 0) {
    return;
  }
  if (ordinal == 0) {
    if (active_count != input_count) *active_count = count;
    *dormant_count = total - count;
  }
  if (ordinal >= total) return;
  const long long dormant_total = total - count;
  if (ordinal >= dormant_total) dormant_out[ordinal] = -1;
  if (ordinal >= count) active_out[ordinal] = -1;
  else if (active_out != input_indices) active_out[ordinal] = input_indices[ordinal];
  if (count == total) return;
  const long long coordinate = trainable[ordinal];
  const long long selected_before = lower_bound_prefix(input_indices, count, coordinate);
  if (selected_before < count && input_indices[selected_before] == coordinate) {
    return;
  }
  const long long dormant_position = ordinal - selected_before;
  if (dormant_position < dormant_total) dormant_out[dormant_position] = coordinate;
}

__global__ void clear_counted_partition_suffix_kernel(
    long long* dormant_out, const long long* dormant_count, long long total,
    const int* runtime_status, const int* estimator_status) {
  if (*runtime_status != 0 || *estimator_status != 0) return;
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ordinal >= *dormant_count && ordinal < total) dormant_out[ordinal] = -1;
}

__global__ void finalize_counted_partition_kernel(
    const long long* starts, const long long* stops, long long parameters,
    const int* runtime_status, const int* estimator_status,
    const long long* active_count, const long long* dormant_count,
    const long long* active_out, const long long* dormant_out,
    long long* active_parameter_descriptors, long long* dormant_parameter_descriptors,
    long long* active_owner_descriptors, long long* dormant_owner_descriptors,
    long long* active_forced_gradient_descriptors, long long* dormant_forced_gradient_descriptors,
    long long* active_exact_pack_descriptors, long long* dormant_exact_pack_descriptors) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *runtime_status != 0 || *estimator_status != 0) return;
  write_segment_descriptors(active_out, *active_count, starts, stops, parameters,
                            active_parameter_descriptors);
  write_segment_descriptors(dormant_out, *dormant_count, starts, stops, parameters,
                            dormant_parameter_descriptors);
  copy_segment_descriptors(active_parameter_descriptors, parameters, active_owner_descriptors);
  copy_segment_descriptors(dormant_parameter_descriptors, parameters, dormant_owner_descriptors);
  copy_segment_descriptors(active_parameter_descriptors, parameters,
                           active_forced_gradient_descriptors);
  copy_segment_descriptors(dormant_parameter_descriptors, parameters,
                           dormant_forced_gradient_descriptors);
  copy_segment_descriptors(active_parameter_descriptors, parameters,
                           active_exact_pack_descriptors);
  copy_segment_descriptors(dormant_parameter_descriptors, parameters,
                           dormant_exact_pack_descriptors);
}

__global__ void probe_cuda_kernel(unsigned char* token) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    token[0] = static_cast<unsigned char>(1);
  }
}

__device__ __constant__ uint32_t sha256_round_constants[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};

__device__ uint32_t sha256_rotate(uint32_t value, int shift) {
  return (value >> shift) | (value << (32 - shift));
}

__global__ void active_set_digest_kernel(const int64_t* indices, int64_t capacity,
                                         const int64_t* count, int* runtime_status,
                                         const int* estimator_status, uint8_t* digest) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *runtime_status != 0 || *estimator_status != 0) return;
  const int64_t size = *count;
  if (size < 0 || size > capacity || static_cast<uint64_t>(size) > UINT64_MAX / 64U) {
    set_first_error(runtime_status, 731);
    return;
  }
  for (int64_t i = 0; i < size; ++i) {
    if (indices[i] < 0) {
      set_first_error(runtime_status, 731);
      return;
    }
  }
  uint32_t state[8] = {0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                       0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U};
  const uint64_t bytes = static_cast<uint64_t>(size) * 8U;
  const uint64_t blocks = (bytes + 72U) / 64U;
  for (uint64_t block = 0; block < blocks; ++block) {
    uint32_t words[64] = {};
    for (int j = 0; j < 64; ++j) {
      const uint64_t pos = block * 64U + static_cast<uint64_t>(j);
      uint8_t byte = 0;
      if (pos < bytes) {
        byte = static_cast<uint8_t>(static_cast<uint64_t>(indices[pos / 8U]) >> (8U * (pos % 8U)));
      } else if (pos == bytes) {
        byte = 0x80U;
      } else if (pos >= blocks * 64U - 8U) {
        byte = static_cast<uint8_t>((bytes * 8U) >> (8U * (blocks * 64U - 1U - pos)));
      }
      words[j / 4] |= static_cast<uint32_t>(byte) << (24 - 8 * (j % 4));
    }
    for (int j = 16; j < 64; ++j) {
      const uint32_t x = words[j - 15], y = words[j - 2];
      words[j] = words[j - 16] + (sha256_rotate(x, 7) ^ sha256_rotate(x, 18) ^ (x >> 3)) +
                 words[j - 7] + (sha256_rotate(y, 17) ^ sha256_rotate(y, 19) ^ (y >> 10));
    }
    uint32_t a=state[0], b=state[1], c=state[2], d=state[3], e=state[4], f=state[5], g=state[6], h=state[7];
    for (int j = 0; j < 64; ++j) {
      const uint32_t t1 = h + (sha256_rotate(e,6) ^ sha256_rotate(e,11) ^ sha256_rotate(e,25)) +
                          ((e & f) ^ (~e & g)) + sha256_round_constants[j] + words[j];
      const uint32_t t2 = (sha256_rotate(a,2) ^ sha256_rotate(a,13) ^ sha256_rotate(a,22)) +
                          ((a & b) ^ (a & c) ^ (b & c));
      h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
    state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
  }
  for (int i = 0; i < 32; ++i)
    digest[i] = static_cast<uint8_t>(state[i / 4] >> (24 - 8 * (i % 4)));
}

__global__ void publish_full_active_kernel(
    const long long* trainable, long long trainable_count,
    const long long* full_descriptors, long long descriptor_elements,
    const int* runtime_status, const int* estimator_status,
    long long* active, long long* active_count, long long* dormant_count,
    long long* active_parameter, long long* dormant_parameter,
    long long* active_owner, long long* dormant_owner,
    long long* active_gradient, long long* dormant_gradient,
    long long* active_pack, long long* dormant_pack,
    float* mask, long long mask_count, long long* operation_counts, double* requested_mass,
    double* selected_mass, long long* overshoot, long long unit_count,
    long long candidate_count) {
  if (*runtime_status != 0 || *estimator_status != 0) return;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < trainable_count && active != trainable) active[i] = trainable[i];
  if (i < descriptor_elements) {
    const long long value = full_descriptors[i];
    active_parameter[i] = value;
    active_owner[i] = value;
    active_gradient[i] = value;
    active_pack[i] = value;
    dormant_parameter[i] = 0;
    dormant_owner[i] = 0;
    dormant_gradient[i] = 0;
    dormant_pack[i] = 0;
  }
  if (mask != nullptr && i < mask_count) mask[i] = 1.0F;
  if (operation_counts != nullptr && i < 8)
    operation_counts[i] = i == 2 ? unit_count : (i == 3 ? candidate_count : 0);
  if (i == 0) {
    *active_count = trainable_count;
    *dormant_count = 0;
    if (requested_mass != nullptr) *requested_mass = 0.0;
    if (selected_mass != nullptr) *selected_mass = 0.0;
    if (overshoot != nullptr) *overshoot = 0;
  }
}

}  // namespace

void launch_publish_full_active_out(
    at::Tensor trainable, at::Tensor full_descriptors,
    at::Tensor runtime_status, at::Tensor estimator_status,
    at::Tensor active, at::Tensor active_count, at::Tensor dormant_count,
    at::Tensor active_parameter, at::Tensor dormant_parameter,
    at::Tensor active_owner, at::Tensor dormant_owner,
    at::Tensor active_gradient, at::Tensor dormant_gradient,
    at::Tensor active_pack, at::Tensor dormant_pack,
    c10::optional<at::Tensor> mask, c10::optional<at::Tensor> operation_counts,
    c10::optional<at::Tensor> requested_mass, c10::optional<at::Tensor> selected_mass,
    c10::optional<at::Tensor> overshoot, int64_t unit_count, int64_t candidate_count,
    cudaStream_t stream) {
  const int64_t mask_count = mask ? mask->numel() : 0;
  const int64_t work = std::max({int64_t(1), trainable.numel(), full_descriptors.numel(), unit_count, mask_count, int64_t(8)});
  const int blocks = static_cast<int>(1 + (work - 1) / 256);
  publish_full_active_kernel<<<blocks, 256, 0, stream>>>(
      trainable.data_ptr<long long>(), trainable.numel(), full_descriptors.data_ptr<long long>(),
      full_descriptors.numel(), runtime_status.data_ptr<int>(), estimator_status.data_ptr<int>(),
      active.data_ptr<long long>(), active_count.data_ptr<long long>(), dormant_count.data_ptr<long long>(),
      active_parameter.data_ptr<long long>(), dormant_parameter.data_ptr<long long>(),
      active_owner.data_ptr<long long>(), dormant_owner.data_ptr<long long>(),
      active_gradient.data_ptr<long long>(), dormant_gradient.data_ptr<long long>(),
      active_pack.data_ptr<long long>(), dormant_pack.data_ptr<long long>(),
      mask ? mask->data_ptr<float>() : nullptr, mask_count, operation_counts ? operation_counts->data_ptr<long long>() : nullptr,
      requested_mass ? requested_mass->data_ptr<double>() : nullptr, selected_mass ? selected_mass->data_ptr<double>() : nullptr,
      overshoot ? overshoot->data_ptr<long long>() : nullptr, unit_count, candidate_count);
}

void launch_active_set_digest_out(at::Tensor indices, at::Tensor count,
                                  at::Tensor runtime_status, at::Tensor estimator_status,
                                  at::Tensor digest, cudaStream_t stream) {
  active_set_digest_kernel<<<1, 1, 0, stream>>>(
      indices.data_ptr<int64_t>(), indices.numel(), count.data_ptr<int64_t>(),
      runtime_status.data_ptr<int>(), estimator_status.data_ptr<int>(), digest.data_ptr<uint8_t>());
}

void launch_probe_cuda(at::Tensor device_token, cudaStream_t stream) {
  probe_cuda_kernel<<<1, 1, 0, stream>>>(
      device_token.data_ptr<unsigned char>());
}

void launch_selector_select_out(
    at::Tensor trainable, at::Tensor forced, at::Tensor candidates,
    at::Tensor candidate_unit_ids, at::Tensor unit_offsets,
    at::Tensor unit_indices, at::Tensor unit_costs,
    at::Tensor unit_strata, at::Tensor parameter_starts,
    at::Tensor parameter_stops, at::Tensor variance, int64_t selector_mode,
    int64_t stratum_count, int64_t minimum_per_stratum,
    int64_t candidate_budget, int64_t selector_seed, int64_t cyclic_step,
    at::Tensor fatal_status, at::Tensor fatal_estimator_status,
    at::Tensor active_out, at::Tensor dormant_out, at::Tensor active_count,
    at::Tensor dormant_count, at::Tensor unit_scores, at::Tensor unit_keys,
    at::Tensor unit_order, at::Tensor selected_unit_mask,
    at::Tensor operation_counts, at::Tensor requested_variance_mass,
    at::Tensor selected_variance_mass, at::Tensor whole_unit_overshoot,
    at::Tensor active_parameter_descriptors,
    at::Tensor dormant_parameter_descriptors, at::Tensor active_owner_descriptors,
    at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors,
    at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors,
    at::Tensor dormant_exact_pack_descriptors,
    at::Tensor active_schedule_digest_state,
    at::Tensor scan_block_sums,
    at::Tensor scan_block_offsets,
    cudaStream_t stream) {
  initialise_selector_counts_kernel<<<1, 1, 0, stream>>>(
      active_count.data_ptr<long long>(), dormant_count.data_ptr<long long>(),
      operation_counts.data_ptr<long long>(),
      fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  const int unit_threads = 256;
  if (selector_mode == 3 || selector_mode == 4) {
    const int threads = 256;
    const int blocks = static_cast<int>((unit_costs.numel() + threads - 1) / threads);
    score_variance_units_kernel<<<blocks, threads, 0, stream>>>(
        unit_offsets.data_ptr<long long>(), unit_indices.data_ptr<long long>(), unit_indices.numel(),
        unit_costs.data_ptr<long long>(), unit_costs.numel(), variance.data_ptr<float>(),
        variance.numel(), unit_scores.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(unit_keys.data_ptr<long long>()),
        unit_order.data_ptr<long long>(), selected_unit_mask.data_ptr<float>(), selector_seed,
        fatal_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>());
  } else if (selector_mode != 0) {
    const int threads = 256;
    const int validation_work = static_cast<int>(std::max(unit_indices.numel(), unit_costs.numel()));
    const int blocks = static_cast<int>((validation_work + threads - 1) / threads);
    validate_unit_indices_kernel<<<blocks, threads, 0, stream>>>(
        unit_indices.data_ptr<long long>(), unit_indices.numel(), variance.numel(), unit_costs.numel(),
        unit_scores.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(unit_keys.data_ptr<long long>()),
        unit_order.data_ptr<long long>(), selected_unit_mask.data_ptr<float>(), selector_seed,
        fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  } else {
    const int unit_threads = 256;
    const int unit_blocks = static_cast<int>((unit_costs.numel() + unit_threads - 1) / unit_threads);
    initialise_selector_unit_state_kernel<<<unit_blocks, unit_threads, 0, stream>>>(
        unit_costs.numel(), selector_mode, selector_seed,
        unit_scores.data_ptr<double>(),
        reinterpret_cast<unsigned long long*>(unit_keys.data_ptr<long long>()),
        unit_order.data_ptr<long long>(), selected_unit_mask.data_ptr<float>(),
        fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  }
  if (selector_mode == 5) {
    const int cyclic_threads = 256;
    const int cyclic_blocks = static_cast<int>((unit_costs.numel() + cyclic_threads - 1) / cyclic_threads);
    initialise_cyclic_selector_keys_kernel<<<cyclic_blocks, cyclic_threads, 0, stream>>>(
        unit_costs.numel(), selector_seed, cyclic_step,
        reinterpret_cast<unsigned long long*>(unit_keys.data_ptr<long long>()),
        fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  }
  long long* ranked_order = unit_order.data_ptr<long long>();
  long long* alternate_order = dormant_out.data_ptr<long long>();
  if (selector_mode != 0) {
    const int merge_threads = 256;
    const int merge_blocks = static_cast<int>((unit_costs.numel() + merge_threads - 1) / merge_threads);
    for (long long width = 1; width < unit_costs.numel();) {
      merge_selector_order_kernel<<<merge_blocks, merge_threads, 0, stream>>>(
          ranked_order, alternate_order, unit_scores.data_ptr<double>(),
          reinterpret_cast<const unsigned long long*>(unit_keys.data_ptr<long long>()),
          unit_costs.numel(), width, selector_mode,
          operation_counts.data_ptr<long long>(), fatal_status.data_ptr<int>(),
          fatal_estimator_status.data_ptr<int>());
      std::swap(ranked_order, alternate_order);
      width = width > unit_costs.numel() / 2 ? unit_costs.numel() : width * 2;
    }
    if (ranked_order != unit_order.data_ptr<long long>()) {
      publish_selector_order_kernel<<<merge_blocks, merge_threads, 0, stream>>>(
          ranked_order, unit_order.data_ptr<long long>(), unit_costs.numel(),
          fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
    }
  }
  selector_kernel<<<1, 1, 0, stream>>>(
      trainable.data_ptr<long long>(), trainable.numel(),
      forced.data_ptr<long long>(), forced.numel(),
      candidates.data_ptr<long long>(), candidates.numel(),
      candidate_unit_ids.data_ptr<long long>(), unit_offsets.data_ptr<long long>(),
      unit_indices.data_ptr<long long>(), unit_indices.numel(), unit_costs.data_ptr<long long>(),
      unit_strata.data_ptr<long long>(), unit_costs.numel(),
      parameter_starts.data_ptr<long long>(), parameter_stops.data_ptr<long long>(),
      parameter_starts.numel(),
      variance.data_ptr<float>(), variance.numel(), selector_mode,
      stratum_count, minimum_per_stratum, candidate_budget, selector_seed,
      cyclic_step, fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      active_out.data_ptr<long long>(), dormant_out.data_ptr<long long>(),
      active_count.data_ptr<long long>(), dormant_count.data_ptr<long long>(),
      unit_scores.data_ptr<double>(),
      reinterpret_cast<unsigned long long*>(unit_keys.data_ptr<long long>()),
      unit_order.data_ptr<long long>(), selected_unit_mask.data_ptr<float>(),
      ranked_order,
      operation_counts.data_ptr<long long>(),
      requested_variance_mass.data_ptr<double>(),
      selected_variance_mass.data_ptr<double>(),
      whole_unit_overshoot.data_ptr<long long>(),
      active_parameter_descriptors.data_ptr<long long>(),
      dormant_parameter_descriptors.data_ptr<long long>(),
      active_owner_descriptors.data_ptr<long long>(),
      dormant_owner_descriptors.data_ptr<long long>(),
      active_forced_gradient_descriptors.data_ptr<long long>(),
      dormant_forced_gradient_descriptors.data_ptr<long long>(),
      active_exact_pack_descriptors.data_ptr<long long>(),
      dormant_exact_pack_descriptors.data_ptr<long long>(),
      reinterpret_cast<unsigned long long*>(
          active_schedule_digest_state.data_ptr<long long>()));

  if (selector_mode == 0) return;

  const int threads = 256;
  const int candidate_blocks = static_cast<int>((candidates.numel() + threads - 1) / threads);
  if (selector_mode == 3 || selector_mode == 4) {
    reduce_variance_mass_blocks_kernel<<<candidate_blocks, threads, 0, stream>>>(
        candidates.data_ptr<long long>(), candidates.numel(),
        candidate_unit_ids.data_ptr<long long>(), selected_unit_mask.data_ptr<float>(),
        variance.data_ptr<float>(), variance.numel(),
        reinterpret_cast<double*>(scan_block_sums.data_ptr<long long>()),
        reinterpret_cast<double*>(scan_block_offsets.data_ptr<long long>()),
        operation_counts.data_ptr<long long>(), fatal_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>());
    finalise_variance_mass_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const double*>(scan_block_sums.data_ptr<long long>()),
        reinterpret_cast<const double*>(scan_block_offsets.data_ptr<long long>()),
        candidate_blocks, candidates.numel(),
        requested_variance_mass.data_ptr<double>(), selected_variance_mass.data_ptr<double>(),
        operation_counts.data_ptr<long long>(), fatal_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>());
  }
  const int validation_work = static_cast<int>(std::max(
      std::max(trainable.numel(), candidates.numel()), forced.numel()));
  const int blocks = (validation_work + threads - 1) / threads;
  validate_sparse_inputs_kernel<<<blocks, threads, 0, stream>>>(
      trainable.data_ptr<long long>(), trainable.numel(),
      forced.data_ptr<long long>(), forced.numel(),
      candidates.data_ptr<long long>(), candidates.numel(),
      candidate_unit_ids.data_ptr<long long>(), unit_costs.numel(),
      parameter_stops.data_ptr<long long>(), parameter_stops.numel(), variance.numel(),
      fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  const int publication_work = static_cast<int>(std::max(candidates.numel(), forced.numel()));
  const int publication_blocks = (publication_work + threads - 1) / threads;
  mark_sparse_candidates_kernel<<<candidate_blocks, threads, 0, stream>>>(
      candidates.data_ptr<long long>(), candidate_unit_ids.data_ptr<long long>(),
      candidates.numel(), selected_unit_mask.data_ptr<float>(),
      dormant_out.data_ptr<long long>(), fatal_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>());
  block_exclusive_scan_kernel<<<candidate_blocks, threads, 0, stream>>>(
      dormant_out.data_ptr<long long>(), scan_block_sums.data_ptr<long long>(),
      candidates.numel(), fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  scan_block_offsets_kernel<<<1, 1, 0, stream>>>(
      scan_block_sums.data_ptr<long long>(), scan_block_offsets.data_ptr<long long>(),
      candidate_blocks, fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  add_scan_offsets_kernel<<<candidate_blocks, threads, 0, stream>>>(
      dormant_out.data_ptr<long long>(), scan_block_offsets.data_ptr<long long>(),
      candidates.numel(), fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  write_sparse_active_kernel<<<publication_blocks, threads, 0, stream>>>(
      forced.data_ptr<long long>(), forced.numel(),
      candidates.data_ptr<long long>(), candidate_unit_ids.data_ptr<long long>(),
      candidates.numel(), selected_unit_mask.data_ptr<float>(),
      dormant_out.data_ptr<long long>(), active_out.data_ptr<long long>(),
      fatal_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  finalize_sparse_selection_kernel<<<1, 1, 0, stream>>>(
      forced.data_ptr<long long>(), forced.numel(),
      candidates.data_ptr<long long>(), candidate_unit_ids.data_ptr<long long>(),
      candidates.numel(), selected_unit_mask.data_ptr<float>(),
      dormant_out.data_ptr<long long>(), trainable.numel(), candidate_budget,
      unit_costs.numel(), selector_seed, cyclic_step,
      scan_block_sums.data_ptr<long long>(), scan_block_offsets.data_ptr<long long>(),
      candidate_blocks,
      whole_unit_overshoot.data_ptr<long long>(), fatal_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), active_count.data_ptr<long long>(),
      dormant_count.data_ptr<long long>(), operation_counts.data_ptr<long long>(),
      reinterpret_cast<unsigned long long*>(
          active_schedule_digest_state.data_ptr<long long>()));
  partition_counted_outputs_kernel<<<blocks, threads, 0, stream>>>(
      active_out.data_ptr<long long>(), active_count.data_ptr<long long>(),
      trainable.data_ptr<long long>(), trainable.numel(), fatal_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), active_out.data_ptr<long long>(),
      dormant_out.data_ptr<long long>(), active_count.data_ptr<long long>(),
      dormant_count.data_ptr<long long>());
  finalize_counted_partition_kernel<<<1, 1, 0, stream>>>(
      parameter_starts.data_ptr<long long>(), parameter_stops.data_ptr<long long>(),
      parameter_starts.numel(), fatal_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), active_count.data_ptr<long long>(),
      dormant_count.data_ptr<long long>(), active_out.data_ptr<long long>(),
      dormant_out.data_ptr<long long>(), active_parameter_descriptors.data_ptr<long long>(),
      dormant_parameter_descriptors.data_ptr<long long>(),
      active_owner_descriptors.data_ptr<long long>(),
      dormant_owner_descriptors.data_ptr<long long>(),
      active_forced_gradient_descriptors.data_ptr<long long>(),
      dormant_forced_gradient_descriptors.data_ptr<long long>(),
      active_exact_pack_descriptors.data_ptr<long long>(),
      dormant_exact_pack_descriptors.data_ptr<long long>());
}

void launch_publish_counted_partition_out(
    at::Tensor input_indices,
    at::Tensor input_count,
    at::Tensor trainable,
    at::Tensor forced,
    at::Tensor parameter_starts,
    at::Tensor parameter_stops,
    at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status,
    at::Tensor validation_scratch,
    at::Tensor active_out,
    at::Tensor dormant_out,
    at::Tensor active_count,
    at::Tensor dormant_count,
    at::Tensor active_parameter_descriptors,
    at::Tensor dormant_parameter_descriptors,
    at::Tensor active_owner_descriptors,
    at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors,
    at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors,
    at::Tensor dormant_exact_pack_descriptors, bool validate, cudaStream_t stream) {
  const long long validation_work = std::max(
      std::max(trainable.numel(), input_indices.numel()),
      std::max(forced.numel(), parameter_starts.numel()));
  const int threads = 256;
  const int blocks = static_cast<int>(std::max(1LL, (validation_work + threads - 1) / threads));
  if (validate) {
    validate_counted_partition_bounds_kernel<<<1, 1, 0, stream>>>(
      input_count.data_ptr<long long>(), input_indices.numel(), trainable.numel(),
      parameter_starts.numel(), fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(), validation_scratch.data_ptr<long long>());
    validate_counted_partition_kernel<<<blocks, threads, 0, stream>>>(
      input_indices.data_ptr<long long>(), input_indices.numel(), input_count.data_ptr<long long>(),
      trainable.data_ptr<long long>(), trainable.numel(), forced.data_ptr<long long>(), forced.numel(),
      parameter_starts.data_ptr<long long>(), parameter_stops.data_ptr<long long>(), parameter_starts.numel(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        validation_scratch.data_ptr<long long>());
    finalize_counted_partition_validation_kernel<<<1, 1, 0, stream>>>(
      validation_scratch.data_ptr<long long>(), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), active_count.data_ptr<long long>(),
        dormant_count.data_ptr<long long>());
  }
  partition_counted_outputs_kernel<<<blocks, threads, 0, stream>>>(
      input_indices.data_ptr<long long>(), input_count.data_ptr<long long>(),
      trainable.data_ptr<long long>(), trainable.numel(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      active_out.data_ptr<long long>(), dormant_out.data_ptr<long long>(),
      active_count.data_ptr<long long>(), dormant_count.data_ptr<long long>());
  finalize_counted_partition_kernel<<<1, 1, 0, stream>>>(
      parameter_starts.data_ptr<long long>(), parameter_stops.data_ptr<long long>(), parameter_starts.numel(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      active_count.data_ptr<long long>(), dormant_count.data_ptr<long long>(),
      active_out.data_ptr<long long>(), dormant_out.data_ptr<long long>(),
      active_parameter_descriptors.data_ptr<long long>(), dormant_parameter_descriptors.data_ptr<long long>(),
      active_owner_descriptors.data_ptr<long long>(), dormant_owner_descriptors.data_ptr<long long>(),
      active_forced_gradient_descriptors.data_ptr<long long>(), dormant_forced_gradient_descriptors.data_ptr<long long>(),
      active_exact_pack_descriptors.data_ptr<long long>(), dormant_exact_pack_descriptors.data_ptr<long long>());
}

void launch_selected_mean_energy_fraction_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor exact_values,
    at::Tensor candidate_indices,
    at::Tensor dormant_means, at::Tensor dormant_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor fraction_out, at::Tensor applicable_out,
    cudaStream_t stream) {
  selected_mean_energy_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(active_indices.data_ptr<int64_t>()), active_indices.numel(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()), exact_values.data_ptr<float>(),
      reinterpret_cast<const long long*>(candidate_indices.data_ptr<int64_t>()), candidate_indices.numel(), dormant_means.data_ptr<float>(),
      dormant_means.numel(), dormant_count.data_ptr<long long>(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      fraction_out.data_ptr<double>(),
      applicable_out.data_ptr<bool>());
}

__global__ void vision_closure_membership_kernel(
    const int64_t* indices, int64_t capacity, const int64_t* count,
    const int64_t* owners, int64_t total, const float* mask, int64_t units,
    const int64_t* channels, int64_t channel_count, const int64_t* sizes,
    int64_t forced, int64_t* result) {
  __shared__ int invalid;
  __shared__ int64_t expected;
  __shared__ int64_t selected;
  if (threadIdx.x == 0) {
    invalid = (*count < 0 || *count > capacity);
    expected = forced;
    selected = 0;
    for (int64_t i = 0; i < units; ++i) {
      if (mask[i] != 0.0f && mask[i] != 1.0f) invalid = 1;
      if (mask[i] == 1.0f) {
        if (selected >= channel_count || channels[selected] != i) invalid = 1;
        ++selected;
        expected += sizes[i];
      }
    }
    if (selected != channel_count || selected == 0 || *count != expected) invalid = 1;
  }
  __syncthreads();
  if (*count >= 0 && *count <= capacity) {
    for (int64_t i = threadIdx.x; i < *count; i += blockDim.x) {
      const int64_t coordinate = indices[i];
      if (coordinate < 0 || coordinate >= total || (i > 0 && indices[i - 1] >= coordinate)) {
        atomicExch(&invalid, 1);
      } else {
        const int64_t owner = owners[coordinate];
        if (owner < -1 || owner >= units || (owner >= 0 && mask[owner] != 1.0f))
          atomicExch(&invalid, 1);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) { result[0] = invalid == 0; result[1] = selected; }
}

void launch_vision_closure_membership_out(
    at::Tensor indices, at::Tensor count, at::Tensor owners, at::Tensor mask,
    at::Tensor channels, at::Tensor sizes, int64_t forced, at::Tensor result,
    cudaStream_t stream) {
  vision_closure_membership_kernel<<<1, 256, 0, stream>>>(
      indices.data_ptr<int64_t>(), indices.numel(), count.data_ptr<int64_t>(),
      owners.data_ptr<int64_t>(), owners.numel(), mask.data_ptr<float>(), mask.numel(),
      channels.data_ptr<int64_t>(), channels.numel(), sizes.data_ptr<int64_t>(), forced,
      result.data_ptr<int64_t>());
}

}  // namespace cat::selection
