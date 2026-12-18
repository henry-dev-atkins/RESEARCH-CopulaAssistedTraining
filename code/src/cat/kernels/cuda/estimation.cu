// Lowrank posterior query CUDA implementation.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <math_constants.h>
#include <climits>

namespace cat::lowrank {

namespace {

constexpr int kThreads = 256;

__global__ void compact_indexed_values_validate_kernel(
    const long long* indices, const long long* count, const long long* domain_size,
    int* device_status,
    long long* first_failed_step, long long global_step, long long source_capacity) {
  if (*device_status != 0) {
    return;
  }
  if (*domain_size < 0 || *domain_size > source_capacity || *count < 0 ||
      *count > *domain_size || *count > source_capacity) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && atomicCAS(device_status, 0, 4) == 0) {
      atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
                static_cast<unsigned long long>(global_step));
    }
    return;
  }
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position < *count) {
    const long long index = indices[position];
    if (index < 0 || index >= *domain_size) {
      if (atomicCAS(device_status, 0, 4) == 0) {
        atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
                  static_cast<unsigned long long>(global_step));
      }
    }
  }
}

__global__ void compact_indexed_values_copy_kernel(
    const float* source, const long long* indices, const long long* count,
    float* values_out, const int* device_status) {
  if (*device_status != 0) {
    return;
  }
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position < *count) {
    values_out[position] = source[indices[position]];
  }
}
constexpr long long kQueryConditionalSolveCallCount = 0;
constexpr long long kQuerySolveMetricsApplicable = 1;
constexpr long long kQueryConditionalVarianceCallCount = 2;
constexpr long long kQueryConditionalVarianceApplicable = 3;
constexpr long long kQueryUnconditionalVarianceApplicable = 4;
constexpr long long kQueryConditionalTraceApplicable = 5;
constexpr long long kQueryUnconditionalTraceApplicable = 6;
constexpr long long kQueryRbGainApplicable = 7;
constexpr long long kQueryRbGainFractionApplicable = 8;
constexpr long long kQueryConditionWarningCount = 9;
constexpr long long kQueryPsdRescueCount = 10;
constexpr long long kQueryEigenFloorRescueCount = 11;
constexpr long long kQuerySolveClampFractionWarningCount = 12;
constexpr long long kQuerySolveClampFractionFidelity = 13;
constexpr long long kQueryActiveDiagonalClampCountTotal = 14;
constexpr long long kQueryConditionalQuerySemanticsCodeLast = 15;
constexpr long long kQueryConditionalTraceSemanticsCodeLast = 16;
constexpr long long kQueryRbGainSemanticsCodeLast = 17;
constexpr long long kQueryConditionalVarianceRoundoffClampCountTotal = 18;
constexpr long long kQueryRbGainRoundoffClampCountTotal = 19;
constexpr long long kQueryConditionLast = 0;
constexpr long long kQueryConditionMax = 1;
constexpr long long kQueryJitterLast = 2;
constexpr long long kQueryJitterMax = 3;
constexpr long long kQueryEigenFloorLast = 4;
constexpr long long kQueryEigenFloorMax = 5;
constexpr long long kQueryActiveDiagonalClampAbsMax = 6;
constexpr long long kQueryActiveDiagonalClampFractionMax = 7;
constexpr long long kQueryMinimumConditionalVarianceLast = 8;
constexpr long long kQueryConditionalTraceLast = 9;
constexpr long long kQueryUnconditionalTraceLast = 10;
constexpr long long kQueryRbGainLast = 11;
constexpr long long kQueryRbGainFractionLast = 12;
constexpr long long kSemanticsNotApplicable = 0;
constexpr long long kSemanticsUnregularised = 1;
constexpr long long kSemanticsRegularisedSurrogate = 2;
constexpr long long kStatusSymmetryFailure = 34;
constexpr long long kStatusNoFactorisation = 35;
constexpr long long kStatusIllConditioned = 36;
constexpr long long kStatusNonfiniteSolution = 37;
constexpr long long kFactActiveSystemBuilds = 9;
constexpr long long kFactSystemSymmetrisations = 10;
constexpr long long kFactCholeskyAttempts = 11;
constexpr long long kFactConditionEvaluations = 12;
constexpr long long kFactJitterDiagonalUpdates = 13;
constexpr long long kFactFloorEigensolves = 14;
constexpr long long kFactFloorReconstructions = 15;
constexpr long long kFactMeanRhsColumns = 16;
constexpr long long kFactConditionalRhsColumns = 17;
constexpr long long kFactMeanGemvCalls = 18;
constexpr long long kFactUnconditionalRows = 19;
constexpr long long kFactConditionalRows = 20;
constexpr long long kFactConditionalTraceTerms = 21;
constexpr long long kFactUnconditionalTraceTerms = 22;
constexpr long long kFactGainEvaluations = 23;
constexpr long long kFactActiveInnovationTerms = 24;
constexpr long long kFactFiniteChecks = 25;
constexpr long long kFactAcceptedFactorCount = 26;
constexpr long long kFactFailedStageOrdinal = 27;
constexpr long long kFactJitterRetryCount = 28;
constexpr long long kFactRescueArithmeticFlops = 29;

__device__ double clamp_double(double value, double lower, double upper) {
  return fmin(fmax(value, lower), upper);
}

__device__ void set_first_error(int* status, int code) { atomicCAS(status, 0, code); }

__device__ void atomic_add_i64(long long* address, long long value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value));
}

__device__ void add_query_fact(long long* operation_facts, long long slot, long long value,
                               long long* measurement_error) {
  if (value <= 0 || measurement_error[0] != 0) {
    return;
  }
  unsigned long long* target =
      reinterpret_cast<unsigned long long*>(&operation_facts[slot]);
  unsigned long long current = *target;
  while (true) {
    if (current > static_cast<unsigned long long>(LLONG_MAX - value)) {
      if (atomicCAS(reinterpret_cast<unsigned long long*>(&measurement_error[0]), 0ULL, 3ULL) == 0ULL) {
        measurement_error[1] = slot;
        measurement_error[2] = LLONG_MAX - static_cast<long long>(current);
        measurement_error[3] = value;
      }
      return;
    }
    const unsigned long long next = current + static_cast<unsigned long long>(value);
    const unsigned long long observed = atomicCAS(target, current, next);
    if (observed == current) {
      return;
    }
    if (measurement_error[0] != 0) {
      return;
    }
    current = observed;
  }
}

__global__ void reset_query_receipt_kernel(
    long long* operation_facts, long long* flops_out, long long* measurement_error) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  for (int index = 0; index < 30; ++index) {
    operation_facts[index] = 0;
  }
  *flops_out = 0;
  for (int index = 0; index < 4; ++index) {
    measurement_error[index] = 0;
  }
}

__global__ void record_query_failure_receipt_kernel(
    const int* fatal_selector_status, const int* fatal_estimator_status,
    const long long* active_count, const long long* dormant_count,
    const int* factor_width, long long d, long long r_max,
    bool mean_requested, bool conditional_variance_requested,
    bool conditional_trace_requested, bool unconditional_variance_requested,
    bool unconditional_trace_requested,
    long long* operation_facts, long long* flops_out, long long* measurement_error,
    long long* first_failed_step, long long global_step) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const bool failed = *fatal_selector_status != 0 || *fatal_estimator_status != 0;
  const bool succeeded = !failed && *dormant_count != 0;
  operation_facts[0] = *active_count;
  operation_facts[1] = *dormant_count;
  operation_facts[2] = r_max;
  operation_facts[3] = succeeded ? 1 : 0;
  operation_facts[4] = mean_requested ? 1 : 0;
  operation_facts[5] = conditional_variance_requested ? 1 : 0;
  operation_facts[6] = conditional_trace_requested ? 1 : 0;
  operation_facts[7] = unconditional_variance_requested ? 1 : 0;
  operation_facts[8] = unconditional_trace_requested ? 1 : 0;
  if (failed) {
    operation_facts[kFactFailedStageOrdinal] = 17;
    atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
              static_cast<unsigned long long>(global_step));
  }
}

__device__ bool checked_query_add(long long* total, long long addend,
                                  long long* measurement_error, long long field) {
  if (measurement_error[0] != 0) {
    return false;
  }
  if (addend < 0 || *total > LLONG_MAX - addend) {
    measurement_error[0] = 3;
    measurement_error[1] = field;
    measurement_error[2] = LLONG_MAX - *total;
    measurement_error[3] = addend;
    *total = 0;
    return false;
  }
  *total += addend;
  return true;
}

__device__ bool checked_query_product(long long left, long long right,
                                      long long* product,
                                      long long* measurement_error,
                                      long long field) {
  if (measurement_error[0] != 0) {
    return false;
  }
  if (left < 0 || right < 0 || (right != 0 && left > LLONG_MAX / right)) {
    measurement_error[0] = 3;
    measurement_error[1] = field;
    measurement_error[2] = right == 0 ? LLONG_MAX : LLONG_MAX / right;
    measurement_error[3] = left;
    *product = 0;
    return false;
  }
  *product = left * right;
  return true;
}

__device__ bool checked_query_add_product(
    long long* total, long long left, long long right,
    long long* measurement_error, long long field) {
  long long product = 0;
  return checked_query_product(left, right, &product, measurement_error, field) &&
      checked_query_add(total, product, measurement_error, field);
}

__device__ bool checked_query_add_product3(
    long long* total, long long first, long long second, long long third,
    long long* measurement_error, long long field) {
  long long product = 0;
  return checked_query_product(first, second, &product, measurement_error, field) &&
      checked_query_add_product(total, product, third, measurement_error, field);
}

__device__ bool checked_query_add_product4(
    long long* total, long long first, long long second, long long third, long long fourth,
    long long* measurement_error, long long field) {
  long long product = 0;
  return checked_query_product(first, second, &product, measurement_error, field) &&
      checked_query_add_product3(total, product, third, fourth, measurement_error, field);
}

__global__ void record_query_flops_kernel(
    const long long* operation_facts,
    long long* flops_out, long long* measurement_error, bool projection_ridge) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (operation_facts[3] == 0 || operation_facts[1] == 0) {
    return;
  }
  const long long a = operation_facts[kFactActiveInnovationTerms];
  const long long s = operation_facts[1];
  const long long r = operation_facts[2];
  const long long system_builds = operation_facts[kFactActiveSystemBuilds];
  const long long symmetrisations = operation_facts[kFactSystemSymmetrisations];
  const long long cholesky_attempts = operation_facts[kFactCholeskyAttempts];
  const long long conditional_rhs_columns = operation_facts[kFactConditionalRhsColumns];
  long long total = 0;
  long long product = 0;
  if (!checked_query_add_product(&total, a, system_builds, measurement_error, 0) ||
      !checked_query_add_product(&total, projection_ridge ? a : 0, system_builds, measurement_error, 0) ||
      !checked_query_add_product3(&total, a, r, system_builds, measurement_error, 0) ||
      !checked_query_product(a, r, &product, measurement_error, 0) ||
      !checked_query_product(product, r, &product, measurement_error, 0) ||
      !checked_query_add_product3(&total, product, 2, system_builds, measurement_error, 0) ||
      !checked_query_add_product(&total, r, system_builds, measurement_error, 0) ||
      !checked_query_add_product4(&total, 2, r, r, symmetrisations, measurement_error, 0) ||
      !checked_query_add_product3(&total, a, 2, operation_facts[kFactMeanGemvCalls], measurement_error, 0) ||
      !checked_query_add_product4(&total, a, r, 2, operation_facts[kFactMeanGemvCalls],
                                  measurement_error, 0)) {
    *flops_out = 0;
    return;
  }
  long long cholesky = 0;
  if (cholesky_attempts != 0) {
    long long first = r;
    long long second = r;
    long long third = 0;
    if (!checked_query_add(&second, 1, measurement_error, 0) ||
        !checked_query_product(r, 2, &third, measurement_error, 0) ||
        !checked_query_add(&third, 1, measurement_error, 0)) {
      *flops_out = 0;
      return;
    }
    if (first % 2 == 0) {
      first /= 2;
    } else {
      second /= 2;
    }
    if (first % 3 == 0) {
      first /= 3;
    } else if (second % 3 == 0) {
      second /= 3;
    } else {
      third /= 3;
    }
    if (!checked_query_product(first, second, &product, measurement_error, 0) ||
        !checked_query_product(product, third, &cholesky, measurement_error, 0)) {
      *flops_out = 0;
      return;
    }
  }
  if (!checked_query_add_product(&total, cholesky, cholesky_attempts, measurement_error, 0) ||
      !checked_query_add_product4(&total, r, r, 2, operation_facts[kFactMeanRhsColumns],
                                  measurement_error, 0) ||
      !checked_query_add_product4(&total, s, r, 2, operation_facts[kFactMeanGemvCalls], measurement_error, 0) ||
      !checked_query_add_product(&total, s, operation_facts[kFactMeanGemvCalls], measurement_error, 0) ||
      !checked_query_add(&total, operation_facts[kFactJitterDiagonalUpdates], measurement_error, 0) ||
      !checked_query_add(&total, operation_facts[kFactRescueArithmeticFlops], measurement_error, 0)) {
    *flops_out = 0;
    return;
  }
  if (operation_facts[kFactFloorReconstructions] != 0) {
    long long square = 0;
    if (!checked_query_product(r, r, &square, measurement_error, 0) ||
        !checked_query_add_product4(&total, square, r, 3,
                                    operation_facts[kFactFloorReconstructions], measurement_error, 0)) {
      *flops_out = 0;
      return;
    }
  }
  if (conditional_rhs_columns != 0) {
    if (!checked_query_add_product4(&total, s, r, r, 2, measurement_error, 0) ||
        !checked_query_add_product3(&total, s, r, 2, measurement_error, 0) ||
        !checked_query_add(&total, s, measurement_error, 0)) {
      *flops_out = 0;
      return;
    }
  }
  if (operation_facts[kFactConditionalTraceTerms] != 0 &&
      !checked_query_add(&total, s - 1, measurement_error, 0)) {
    *flops_out = 0;
    return;
  }
  if (operation_facts[kFactUnconditionalRows] != 0) {
    if (!checked_query_add_product3(&total, operation_facts[kFactUnconditionalRows], r, 2,
                                    measurement_error, 0)) {
      *flops_out = 0;
      return;
    }
  }
  if (operation_facts[kFactUnconditionalTraceTerms] != 0 &&
      !checked_query_add(&total, s > 0 ? s - 1 : 0, measurement_error, 0)) {
    *flops_out = 0;
    return;
  }
  if (operation_facts[kFactGainEvaluations] != 0 &&
      !checked_query_add(&total, 1, measurement_error, 0)) {
    *flops_out = 0;
    return;
  }
  *flops_out = total;
}

__global__ void lowrank_query_checked_add_probe_kernel(
    long long* flops_out, long long* measurement_error, long long field,
    long long remaining, long long addend) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  *flops_out = LLONG_MAX - remaining;
  if (addend < 0 || *flops_out > LLONG_MAX - addend) {
    measurement_error[0] = 3;
    measurement_error[1] = field;
    measurement_error[2] = remaining;
    measurement_error[3] = addend;
    *flops_out = 0;
    return;
  }
  *flops_out += addend;
}

__device__ unsigned long long state_token_mix(unsigned long long value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

__device__ void state_token_fold(
    unsigned long long* state, unsigned long long value, unsigned long long tag) {
  state[0] = state_token_mix(state[0] ^ value ^ tag);
  state[1] = state_token_mix(state[1] + value + tag);
  state[2] = state_token_mix(state[2] ^ (value << 1U) ^ (tag >> 1U));
  state[3] = state_token_mix(state[3] + (value >> 1U) + (tag << 1U));
}

__global__ void lowrank_state_token_kernel(
    long long* state_token, long long* previous_token,
    const float* mu, const float* D, const float* U_storage,
    long long dimension, long long rank_capacity,
    long long* token_partials,
    const long long* observation_count, const int* factor_width,
    const long long* observe_i64, const double* observe_f64,
    const long long* active_count, const int* fatal_selector_status,
    const int* fatal_estimator_status, long long global_step, bool commit) {
  if (blockIdx.x != 0 || blockDim.x != 256) {
    return;
  }
  if (!commit) {
    if (threadIdx.x == 0) {
      for (int index = 0; index < 4; ++index) {
        previous_token[index] = state_token[index];
      }
    }
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  unsigned long long state[4];
  for (int index = 0; index < 4; ++index) {
    state[index] = static_cast<unsigned long long>(state_token[index]);
  }
  for (long long index = threadIdx.x; index < dimension; index += blockDim.x) {
    state_token_fold(
        state, static_cast<unsigned long long>(__float_as_uint(mu[index])),
        0x4D555F0000000000ULL + static_cast<unsigned long long>(index));
    state_token_fold(
        state, static_cast<unsigned long long>(__float_as_uint(D[index])),
        0x445F000000000000ULL + static_cast<unsigned long long>(index));
  }
  for (long long index = threadIdx.x; index < dimension * rank_capacity; index += blockDim.x) {
    state_token_fold(
        state, static_cast<unsigned long long>(__float_as_uint(U_storage[index])),
        0x555F000000000000ULL + static_cast<unsigned long long>(index));
  }
  for (int index = 0; index < 4; ++index) {
    token_partials[static_cast<long long>(threadIdx.x) * 4 + index] =
        static_cast<long long>(state[index]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int index = 0; index < 4; ++index) {
      state[index] = static_cast<unsigned long long>(state_token[index]);
    }
    for (int thread = 0; thread < 256; ++thread) {
      for (int index = 0; index < 4; ++index) {
        state_token_fold(
            state,
            static_cast<unsigned long long>(token_partials[thread * 4 + index]),
            0x5041525400000000ULL + static_cast<unsigned long long>(thread * 4 + index));
      }
    }
    state_token_fold(state, static_cast<unsigned long long>(*observation_count), 0x4F4253434F554E54ULL);
    state_token_fold(state, static_cast<unsigned long long>(static_cast<long long>(*factor_width)), 0x464143544F525FULL);
    for (int index = 0; index < 4; ++index) {
      state_token[index] = static_cast<long long>(state[index]);
    }
  }
}

__device__ void mark_regularised_surrogate(long long* query_i64) {
  if (query_i64[kQuerySolveMetricsApplicable] != 0) {
    query_i64[kQueryConditionalQuerySemanticsCodeLast] = kSemanticsRegularisedSurrogate;
  }
  if (query_i64[kQueryConditionalTraceApplicable] != 0) {
    query_i64[kQueryConditionalTraceSemanticsCodeLast] = kSemanticsRegularisedSurrogate;
  }
  if (query_i64[kQueryRbGainApplicable] != 0) {
    query_i64[kQueryRbGainSemanticsCodeLast] = kSemanticsRegularisedSurrogate;
  }
}

__device__ bool cholesky_factor(double* candidate, double* factor, long long n) {
  for (long long row = 0; row < n; ++row) {
    for (long long col = 0; col < n; ++col) {
      factor[row * n + col] = candidate[row * n + col];
    }
  }
  for (long long col = 0; col < n; ++col) {
    double sum = factor[col * n + col];
    for (long long k = 0; k < col; ++k) {
      const double value = factor[col * n + k];
      sum -= value * value;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
      return false;
    }
    const double pivot = sqrt(sum);
    factor[col * n + col] = pivot;
    for (long long row = col + 1; row < n; ++row) {
      double entry = factor[row * n + col];
      for (long long k = 0; k < col; ++k) {
        entry -= factor[row * n + k] * factor[col * n + k];
      }
      factor[row * n + col] = entry / pivot;
    }
    for (long long row = 0; row < col; ++row) {
      factor[row * n + col] = 0.0;
    }
  }
  return true;
}

__device__ bool jacobi_eigh(double* matrix, double* vectors, double* eigenvalues, long long n,
                            long long* operation_facts, long long* measurement_error) {
  for (long long row = 0; row < n; ++row) {
    for (long long col = 0; col < n; ++col) {
      vectors[row * n + col] = row == col ? 1.0 : 0.0;
    }
  }
  const long long max_sweeps = 64 * n * n;
  bool converged = false;
  for (long long sweep = 0; sweep < max_sweeps; ++sweep) {
    long long p = 0;
    long long q = 1;
    double offdiag_max = 0.0;
    for (long long row = 0; row < n; ++row) {
      for (long long col = row + 1; col < n; ++col) {
        const double value = fabs(matrix[row * n + col]);
        if (value > offdiag_max) {
          offdiag_max = value;
          p = row;
          q = col;
        }
      }
    }
    if (offdiag_max <= 1.0e-14) {
      converged = true;
      break;
    }
    long long rotation_flops = 0;
    if (checked_query_product(12, n, &rotation_flops, measurement_error, kFactRescueArithmeticFlops) &&
        checked_query_add(&rotation_flops, 4, measurement_error, kFactRescueArithmeticFlops)) {
      add_query_fact(operation_facts, kFactRescueArithmeticFlops, rotation_flops, measurement_error);
    }
    const double app = matrix[p * n + p];
    const double aqq = matrix[q * n + q];
    const double apq = matrix[p * n + q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = copysign(1.0 / (fabs(tau) + sqrt(1.0 + tau * tau)), tau);
    const double c = rsqrt(1.0 + t * t);
    const double s = t * c;
    matrix[p * n + p] = app - t * apq;
    matrix[q * n + q] = aqq + t * apq;
    matrix[p * n + q] = 0.0;
    matrix[q * n + p] = 0.0;
    for (long long k = 0; k < n; ++k) {
      if (k != p && k != q) {
        const double akp = matrix[k * n + p];
        const double akq = matrix[k * n + q];
        matrix[k * n + p] = c * akp - s * akq;
        matrix[p * n + k] = matrix[k * n + p];
        matrix[k * n + q] = s * akp + c * akq;
        matrix[q * n + k] = matrix[k * n + q];
      }
      const double vkp = vectors[k * n + p];
      const double vkq = vectors[k * n + q];
      vectors[k * n + p] = c * vkp - s * vkq;
      vectors[k * n + q] = s * vkp + c * vkq;
    }
  }
  for (long long i = 0; i < n; ++i) {
    eigenvalues[i] = matrix[i * n + i];
  }
  return converged;
}

__device__ double spectral_condition(double* candidate, double* work, double* vectors,
                                     double* eigenvalues, long long n,
                                     long long* operation_facts, long long* measurement_error) {
  for (long long row = 0; row < n; ++row) {
    for (long long col = 0; col < n; ++col) {
      work[row * n + col] = candidate[row * n + col];
    }
  }
  if (!jacobi_eigh(work, vectors, eigenvalues, n, operation_facts, measurement_error)) {
    return CUDART_INF;
  }
  double min_eig = CUDART_INF;
  double max_eig = 0.0;
  for (long long i = 0; i < n; ++i) {
    const double value = eigenvalues[i];
    if (!(value > 0.0) || !isfinite(value)) {
      return CUDART_INF;
    }
    min_eig = fmin(min_eig, value);
    max_eig = fmax(max_eig, value);
  }
  if (min_eig > 0.0) {
    add_query_fact(operation_facts, kFactRescueArithmeticFlops, 1, measurement_error);
    return max_eig / min_eig;
  }
  return CUDART_INF;
}

__global__ void validate_query_header_kernel(
    const long long* active_count, const long long* dormant_count,
    const int* factor_width, const int* fatal_selector_status, int* fatal_estimator_status,
     long long* operation_facts, long long d, long long r_max, double projection_ridge,
     double d_min, double d_max) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long n_A = *active_count;
  const long long n_S = *dormant_count;
  if (n_A < 0 || n_S < 0 || n_A + n_S != d) {
    *fatal_estimator_status = 32;
    operation_facts[kFactFailedStageOrdinal] = 17;
    return;
  }
  const int width = *factor_width;
  if (width < 0 || width > r_max) {
    *fatal_estimator_status = 32;
    operation_facts[kFactFailedStageOrdinal] = 17;
    return;
  }
  if (!isfinite(projection_ridge) || !isfinite(d_min) || !isfinite(d_max) || d_min < 0.0 ||
      d_max < d_min || projection_ridge < 0.0) {
    *fatal_estimator_status = 32;
    operation_facts[kFactFailedStageOrdinal] = 17;
    return;
  }
}

__global__ void validate_query_entries_kernel(
    const float* D, const float* mu, const long long* A, const long long* active_count,
    const long long* S, const long long* dormant_count, const float* g_A, bool write_mean,
     const int* fatal_selector_status, int* fatal_estimator_status,
     long long* operation_facts, long long d, long long g_A_numel) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long n_A = *active_count;
  const long long n_S = *dormant_count;
  const bool no_dormant = n_S == 0;
  if (no_dormant) {
    return;
  }
  if (write_mean && n_A > g_A_numel) {
    set_first_error(fatal_estimator_status, 32);
    operation_facts[kFactFailedStageOrdinal] = 17;
    return;
  }
  const long long pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos < n_A) {
    const long long index = A[pos];
    if (index < 0 || index >= d || (pos > 0 && index <= A[pos - 1]) ||
        !isfinite(D[index]) || !isfinite(mu[index])) {
      set_first_error(fatal_estimator_status, 32);
      operation_facts[kFactFailedStageOrdinal] = 17;
      return;
    }
    if (write_mean && g_A == nullptr) {
      set_first_error(fatal_estimator_status, 32);
      operation_facts[kFactFailedStageOrdinal] = 17;
      return;
    }
    if (write_mean && !isfinite(g_A[pos])) {
      set_first_error(fatal_estimator_status, 32);
      operation_facts[kFactFailedStageOrdinal] = 17;
      return;
    }
  }
  if (pos < n_S) {
    const long long index = S[pos];
    if (index < 0 || index >= d || (pos > 0 && index <= S[pos - 1]) ||
        !isfinite(D[index]) || !isfinite(mu[index])) {
      set_first_error(fatal_estimator_status, 32);
    }
  }
}

__global__ void validate_query_factor_suffix_kernel(
    const float* U, const int* factor_width, const int* fatal_selector_status,
     int* fatal_estimator_status, long long* operation_facts,
     long long* measurement_error, long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const int width = *factor_width;
  if (width < 0 || width > r_max || width == r_max) {
    if (width == r_max && threadIdx.x == 0 && blockIdx.x == 0) {
      add_query_fact(operation_facts, kFactAcceptedFactorCount, width, measurement_error);
    }
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = d * r_max;
  if (ordinal >= total) {
    return;
  }
  const long long row = ordinal / r_max;
  const long long col = ordinal - row * r_max;
  if (col >= width && U[row * r_max + col] != 0.0f) {
    set_first_error(fatal_estimator_status, 5);
    operation_facts[kFactFailedStageOrdinal] = 17;
  }
  if (ordinal == 0 && *fatal_estimator_status == 0) {
    add_query_fact(operation_facts, kFactAcceptedFactorCount, width, measurement_error);
  }
}

__global__ void initialise_query_kernel(
    const long long* dormant_count,
    bool write_mean, bool write_conditional_variance, bool write_unconditional_variance,
    bool write_conditional_trace, bool write_unconditional_trace, bool write_rb_gain,
    long long* query_i64, double* query_f64, const int* fatal_selector_status,
    int* fatal_estimator_status, long long r_max) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  const long long prior_solve_clamp_fraction_fidelity =
      query_i64[kQuerySolveClampFractionFidelity];
  for (int index = 0; index < 20; ++index) {
    query_i64[index] = 0;
  }
  for (int index = 0; index < 13; ++index) {
    query_f64[index] = 0.0;
  }
  query_i64[kQuerySolveClampFractionFidelity] =
      prior_solve_clamp_fraction_fidelity == 0 ? 0 : 1;
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const bool no_dormant = *dormant_count == 0;
  if (no_dormant) {
    return;
  }
  if (r_max > 0 && (write_mean || write_conditional_variance || write_conditional_trace || write_rb_gain)) {
    query_i64[kQueryConditionalSolveCallCount] += 1;
    query_i64[kQuerySolveMetricsApplicable] = 1;
    query_i64[kQueryConditionalQuerySemanticsCodeLast] = kSemanticsUnregularised;
  }
  if (write_conditional_variance) {
    query_i64[kQueryConditionalVarianceCallCount] += 1;
    query_i64[kQueryConditionalVarianceApplicable] = 1;
  }
  if (write_unconditional_variance) {
    query_i64[kQueryUnconditionalVarianceApplicable] = 1;
  }
  if (write_conditional_trace || write_rb_gain) {
    query_i64[kQueryConditionalTraceApplicable] = 1;
    query_i64[kQueryConditionalTraceSemanticsCodeLast] = kSemanticsUnregularised;
    query_f64[kQueryConditionalTraceLast] = 0.0;
  }
  if (write_unconditional_trace || write_rb_gain) {
    query_i64[kQueryUnconditionalTraceApplicable] = 1;
    query_f64[kQueryUnconditionalTraceLast] = 0.0;
  }
  if (write_rb_gain) {
    query_i64[kQueryRbGainApplicable] = 1;
    query_i64[kQueryRbGainSemanticsCodeLast] = kSemanticsUnregularised;
    query_f64[kQueryRbGainLast] = 0.0;
    query_f64[kQueryRbGainFractionLast] = 0.0;
  }
}

__global__ void build_small_system_kernel(
    const float* D, const float* U, const float* mu, const long long* A,
    const long long* active_count, const long long* dormant_count, const float* g_A,
     bool write_mean, double projection_ridge, double d_min, double d_max,
     double solve_clamp_fraction_warn, double solve_clamp_fraction_fail, double* matrix,
     double* rhs, long long* query_i64, double* query_f64, long long* operation_facts,
     long long* measurement_error, const int* fatal_selector_status,
     int* fatal_estimator_status, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const bool no_dormant = *dormant_count == 0;
  if (no_dormant) {
    return;
  }
  const long long n_A = *active_count;
  const long long block = blockIdx.x;
  const long long row = block / (r_max + 1);
  const long long col = block % (r_max + 1);
  if (row >= r_max) {
    return;
  }
  __shared__ double partial[kThreads];
  __shared__ long long clamp_count_partial[kThreads];
  __shared__ double clamp_abs_partial[kThreads];
  double value = 0.0;
  long long clamp_count = 0;
  double clamp_abs_max = 0.0;
  for (long long active_pos = threadIdx.x; active_pos < n_A; active_pos += blockDim.x) {
    const long long active_index = A[active_pos];
    const double raw_d = static_cast<double>(D[active_index]);
    const double clamped_d = clamp_double(raw_d, d_min, d_max);
    if (clamped_d != raw_d) {
      clamp_count += 1;
      clamp_abs_max = fmax(clamp_abs_max, fabs(clamped_d - raw_d));
    }
    const double d_solve = clamped_d + projection_ridge;
    if (!(d_solve > 0.0) || !isfinite(d_solve)) {
      set_first_error(fatal_estimator_status, 32);
      operation_facts[kFactFailedStageOrdinal] = 17;
      continue;
    }
    const double inv_d = 1.0 / d_solve;
    const double u_row = static_cast<double>(U[active_index * r_max + row]);
    if (col < r_max) {
      const double u_col = static_cast<double>(U[active_index * r_max + col]);
      value += u_row * (u_col * inv_d);
    } else if (write_mean) {
      const float h = static_cast<float>(
          static_cast<double>(g_A[active_pos]) - static_cast<double>(mu[active_index]));
      value += u_row * (static_cast<double>(h) * inv_d);
    }
  }
  partial[threadIdx.x] = value;
  clamp_count_partial[threadIdx.x] = clamp_count;
  clamp_abs_partial[threadIdx.x] = clamp_abs_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
      clamp_count_partial[threadIdx.x] += clamp_count_partial[threadIdx.x + stride];
      clamp_abs_partial[threadIdx.x] = fmax(clamp_abs_partial[threadIdx.x],
                                            clamp_abs_partial[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (row == 0 && col == 0 && clamp_count_partial[0] > 0) {
      const double fraction = static_cast<double>(clamp_count_partial[0]) / static_cast<double>(n_A);
      query_i64[kQueryActiveDiagonalClampCountTotal] += clamp_count_partial[0];
      query_i64[kQuerySolveClampFractionWarningCount] +=
          (fraction > solve_clamp_fraction_warn && fraction <= solve_clamp_fraction_fail) ? 1LL : 0LL;
      query_f64[kQueryActiveDiagonalClampAbsMax] =
          fmax(query_f64[kQueryActiveDiagonalClampAbsMax], clamp_abs_partial[0]);
      query_f64[kQueryActiveDiagonalClampFractionMax] =
          fmax(query_f64[kQueryActiveDiagonalClampFractionMax], fraction);
      if (fraction > solve_clamp_fraction_fail) {
        query_i64[kQuerySolveClampFractionFidelity] = 0;
      }
      mark_regularised_surrogate(query_i64);
    }
    if (row == 0 && col == 0 && projection_ridge > 0.0) {
      mark_regularised_surrogate(query_i64);
    }
    if (col < r_max) {
      matrix[row * r_max + col] = partial[0] + (row == col ? 1.0 : 0.0);
    } else {
      rhs[row] = write_mean ? partial[0] : 0.0;
    }
    if (threadIdx.x == 0 && row == 0 && col == 0) {
      add_query_fact(operation_facts, kFactActiveInnovationTerms, n_A, measurement_error);
      add_query_fact(operation_facts, kFactActiveSystemBuilds, 1, measurement_error);
    }
  }
}

__global__ void validate_and_symmetrise_query_matrix_kernel(
    double* matrix, const int* fatal_selector_status,
    int* fatal_estimator_status, const long long* dormant_count,
    double symmetry_atol,
    double reference_rtol, long long* operation_facts,
    long long* measurement_error, long long r_max) {
  if (threadIdx.x != 0 || blockIdx.x != 0 ||
      *fatal_selector_status != 0 || *fatal_estimator_status != 0 ||
      *dormant_count == 0) {
    return;
  }
  double matrix_norm = 0.0;
  double residual_norm = 0.0;
  int matrix_exponent = 0;
  int residual_exponent = 0;
  for (long long row = 0; row < r_max; ++row) {
    for (long long col = 0; col < r_max; ++col) {
      const double lhs = matrix[row * r_max + col];
      const double rhs_sym = matrix[col * r_max + row];
      if (!isfinite(lhs) || !isfinite(rhs_sym) ||
          (symmetry_atol == 0.0 && reference_rtol == 0.0 && lhs != rhs_sym)) {
        *fatal_estimator_status = kStatusSymmetryFailure;
        return;
      }
      int value_exponent = 0;
      const double value = frexp(fabs(lhs), &value_exponent);
      if (value != 0.0) {
        if (matrix_norm == 0.0) {
          matrix_norm = value;
          matrix_exponent = value_exponent;
        } else {
          const int exponent = max(matrix_exponent, value_exponent);
          const double combined = hypot(scalbn(matrix_norm, matrix_exponent - exponent),
                                        scalbn(value, value_exponent - exponent));
          int adjustment = 0;
          matrix_norm = frexp(combined, &adjustment);
          matrix_exponent = exponent + adjustment;
        }
      }
      if (lhs != rhs_sym) {
        int left_exponent = 0;
        int right_exponent = 0;
        frexp(lhs, &left_exponent);
        frexp(rhs_sym, &right_exponent);
        const int exponent = max(left_exponent, right_exponent);
        const double difference = fabs(scalbn(lhs, -exponent) - scalbn(rhs_sym, -exponent));
        int adjustment = 0;
        const double value = frexp(difference, &adjustment);
        const int value_exponent = exponent + adjustment;
        if (residual_norm == 0.0) {
          residual_norm = value;
          residual_exponent = value_exponent;
        } else {
          const int scale = max(residual_exponent, value_exponent);
          const double combined = hypot(scalbn(residual_norm, residual_exponent - scale),
                                        scalbn(value, value_exponent - scale));
          residual_norm = frexp(combined, &adjustment);
          residual_exponent = scale + adjustment;
        }
      }
    }
  }
  if (residual_norm != 0.0) {
    int absolute_exponent = 0;
    int relative_exponent = 0;
    const double absolute = frexp(symmetry_atol, &absolute_exponent);
    double relative = frexp(reference_rtol, &relative_exponent) * matrix_norm;
    if (relative != 0.0) {
      int adjustment = 0;
      relative = frexp(relative, &adjustment);
      relative_exponent += matrix_exponent + adjustment;
    }
    const int scale = max(residual_exponent,
                          max(absolute != 0.0 ? absolute_exponent : residual_exponent,
                              relative != 0.0 ? relative_exponent : residual_exponent));
    if (scalbn(residual_norm, residual_exponent - scale) >
        scalbn(absolute, absolute_exponent - scale) +
            scalbn(relative, relative_exponent - scale)) {
      *fatal_estimator_status = kStatusSymmetryFailure;
      return;
    }
  }
  for (long long row = 0; row < r_max; ++row) {
    for (long long col = row + 1; col < r_max; ++col) {
      const double lhs = matrix[row * r_max + col];
      const double rhs_sym = matrix[col * r_max + row];
      const double average = (signbit(lhs) != signbit(rhs_sym) ||
                              (fabs(lhs) <= 0x1.fffffffffffffp+1022 &&
                               fabs(rhs_sym) <= 0x1.fffffffffffffp+1022))
                                 ? (lhs + rhs_sym) * 0.5
                                 : lhs * 0.5 + rhs_sym * 0.5;
      matrix[row * r_max + col] = average;
      matrix[col * r_max + row] = average;
    }
  }
  add_query_fact(operation_facts, kFactSystemSymmetrisations, 1, measurement_error);
}

__global__ void copy_condition_matrix_kernel(
    const double* matrix, double* eigen_work, long long r_max) {
  const long long ordinal = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = r_max * r_max;
  if (ordinal < total) {
    eigen_work[ordinal] = matrix[ordinal];
  }
}

__global__ void solve_small_system_kernel(
    double* matrix, double* rhs, double* solution, double* inverse,
    double* eigen_work, double* eigen_vectors, double* eigenvalues,
    const int* initial_condition_info,
    const long long* dormant_count, const int* fatal_selector_status,
    int* fatal_estimator_status, double symmetry_atol, double reference_rtol,
    int solve_failure_policy, double jitter_initial,
    double jitter_multiplier, double jitter_max, double condition_warn, double condition_fail,
     bool project_small_matrices, long long* query_i64, double* query_f64,
      long long* operation_facts, long long* measurement_error,
      long long r_max, bool write_mean, bool needs_inverse) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const bool no_dormant = *dormant_count == 0;
  if (no_dormant) {
    return;
  }
  if (r_max == 0) {
    return;
  }
  bool solved = false;
  bool any_factorised = false;
  double used_jitter = 0.0;
  double candidate_jitter = 0.0;
  double used_eigen_floor = 0.0;
  double condition_estimate = CUDART_INF;
  for (int attempt = 0; ; ++attempt) {
    if (attempt == 0) {
      candidate_jitter = 0.0;
    } else if (attempt == 1) {
      candidate_jitter = jitter_initial;
    } else {
      candidate_jitter *= jitter_multiplier;
    }
    if (attempt > 0 && candidate_jitter > jitter_max) {
      break;
    }
    if (attempt > 0 && candidate_jitter > 0.0) {
      add_query_fact(operation_facts, kFactJitterDiagonalUpdates, r_max, measurement_error);
      add_query_fact(operation_facts, kFactJitterRetryCount, 1, measurement_error);
    }
    for (long long row = 0; row < r_max; ++row) {
      for (long long col = 0; col < r_max; ++col) {
        inverse[row * r_max + col] = matrix[row * r_max + col] + (row == col ? candidate_jitter : 0.0);
      }
    }
    double candidate_condition = CUDART_INF;
    if (attempt == 0) {
      if (*initial_condition_info == 0) {
        double min_eigenvalue = CUDART_INF;
        double max_eigenvalue = 0.0;
        for (long long index = 0; index < r_max; ++index) {
          const double eigenvalue = eigenvalues[index];
          if (!(eigenvalue > 0.0) || !isfinite(eigenvalue)) {
            min_eigenvalue = CUDART_INF;
            max_eigenvalue = 0.0;
            break;
          }
          min_eigenvalue = fmin(min_eigenvalue, eigenvalue);
          max_eigenvalue = fmax(max_eigenvalue, eigenvalue);
        }
        candidate_condition = min_eigenvalue > 0.0
            ? max_eigenvalue / min_eigenvalue
            : CUDART_INF;
      }
    } else {
      candidate_condition = spectral_condition(
          inverse, eigen_work, eigen_vectors, eigenvalues, r_max, operation_facts, measurement_error);
    }
    const bool factorised = cholesky_factor(inverse, eigen_work, r_max);
    add_query_fact(operation_facts, kFactCholeskyAttempts, 1, measurement_error);
    any_factorised = any_factorised || factorised;
    condition_estimate = factorised ? candidate_condition : CUDART_INF;
    if (factorised) {
      add_query_fact(operation_facts, kFactConditionEvaluations, 1, measurement_error);
    }
    if (factorised && isfinite(condition_estimate) && condition_estimate <= condition_fail) {
      cholesky_factor(inverse, inverse, r_max);
      used_jitter = candidate_jitter;
      solved = true;
      break;
    }
    if (solve_failure_policy == 0) {
      break;
    }
  }
  if (!solved && solve_failure_policy != 0 && project_small_matrices) {
    for (long long row = 0; row < r_max; ++row) {
      for (long long col = 0; col < r_max; ++col) {
        eigen_work[row * r_max + col] = matrix[row * r_max + col];
      }
    }
    if (!jacobi_eigh(eigen_work, eigen_vectors, eigenvalues, r_max, operation_facts, measurement_error)) {
      *fatal_estimator_status = any_factorised ? kStatusIllConditioned : kStatusNoFactorisation;
      return;
    }
    add_query_fact(operation_facts, kFactFloorEigensolves, 1, measurement_error);
    double lambda_max = 0.0;
    for (long long i = 0; i < r_max; ++i) {
      lambda_max = fmax(lambda_max, eigenvalues[i]);
    }
    used_eigen_floor = fmax(jitter_initial, 2.2204460492503131e-16 * fmax(lambda_max, 1.0));
    add_query_fact(operation_facts, kFactRescueArithmeticFlops, 1, measurement_error);
    for (long long row = 0; row < r_max; ++row) {
      for (long long col = 0; col < r_max; ++col) {
        double value = 0.0;
        for (long long k = 0; k < r_max; ++k) {
          value += eigen_vectors[row * r_max + k] *
                   fmax(eigenvalues[k], used_eigen_floor) *
                   eigen_vectors[col * r_max + k];
        }
        inverse[row * r_max + col] = value;
      }
    }
    add_query_fact(operation_facts, kFactFloorReconstructions, 1, measurement_error);
    const bool factorised = cholesky_factor(inverse, eigen_work, r_max);
    add_query_fact(operation_facts, kFactCholeskyAttempts, 1, measurement_error);
    any_factorised = any_factorised || factorised;
    condition_estimate = factorised
        ? spectral_condition(inverse, eigen_work, eigen_vectors, eigenvalues, r_max, operation_facts, measurement_error)
        : CUDART_INF;
    if (factorised) {
      add_query_fact(operation_facts, kFactConditionEvaluations, 1, measurement_error);
    }
    if (factorised && isfinite(condition_estimate) && condition_estimate <= condition_fail) {
      cholesky_factor(inverse, inverse, r_max);
      solved = true;
    }
  }
  if (!solved) {
    *fatal_estimator_status = any_factorised ? kStatusIllConditioned : kStatusNoFactorisation;
    return;
  }

  query_f64[kQueryConditionLast] = condition_estimate;
  query_f64[kQueryConditionMax] = fmax(query_f64[kQueryConditionMax], condition_estimate);
  query_f64[kQueryJitterLast] = used_jitter;
  query_f64[kQueryJitterMax] = fmax(query_f64[kQueryJitterMax], used_jitter);
  query_f64[kQueryEigenFloorLast] = used_eigen_floor;
  query_f64[kQueryEigenFloorMax] = fmax(query_f64[kQueryEigenFloorMax], used_eigen_floor);
  if (condition_estimate > condition_warn) {
    query_i64[kQueryConditionWarningCount] += 1;
  }
  if (used_jitter > 0.0 || used_eigen_floor > 0.0) {
    query_i64[kQueryPsdRescueCount] += 1;
    mark_regularised_surrogate(query_i64);
  }
  if (used_eigen_floor > 0.0) {
    query_i64[kQueryEigenFloorRescueCount] += 1;
  }

  if (write_mean) {
    for (long long row = 0; row < r_max; ++row) {
      double y = rhs[row];
      for (long long k = 0; k < row; ++k) {
        y -= inverse[row * r_max + k] * solution[k];
      }
      solution[row] = y / inverse[row * r_max + row];
    }
    for (long long row = r_max - 1; row >= 0; --row) {
      double x = solution[row];
      for (long long k = row + 1; k < r_max; ++k) {
        x -= inverse[k * r_max + row] * solution[k];
      }
      solution[row] = x / inverse[row * r_max + row];
    }
    add_query_fact(operation_facts, kFactMeanRhsColumns, write_mean ? 1 : 0, measurement_error);
  } else {
    for (long long row = 0; row < r_max; ++row) {
      solution[row] = 0.0;
    }
  }

  if (needs_inverse) {
    for (long long col = 0; col < r_max; ++col) {
      for (long long row = 0; row < r_max; ++row) {
        rhs[row] = row == col ? 1.0 : 0.0;
        for (long long k = 0; k < row; ++k) {
          rhs[row] -= inverse[row * r_max + k] * rhs[k];
        }
        rhs[row] /= inverse[row * r_max + row];
      }
      for (long long row = r_max - 1; row >= 0; --row) {
        double x = rhs[row];
        for (long long k = row + 1; k < r_max; ++k) {
          x -= inverse[k * r_max + row] * rhs[k];
        }
        rhs[row] = x / inverse[row * r_max + row];
        matrix[row * r_max + col] = rhs[row];
      }
    }
  }
  for (long long row = 0; row < r_max; ++row) {
    if (!isfinite(solution[row])) {
      *fatal_estimator_status = kStatusNonfiniteSolution;
      return;
    }
  }
  if (needs_inverse) {
    for (long long row = 0; row < r_max; ++row) {
      for (long long col = 0; col < r_max; ++col) {
        if (!isfinite(matrix[row * r_max + col])) {
          *fatal_estimator_status = kStatusNonfiniteSolution;
          return;
        }
      }
    }
  }
}

__global__ void conditional_workspace_kernel(
    const float* U, const long long* S, const long long* dormant_count, const double* inverse,
    double* conditional_workspace, const int* fatal_selector_status, const int* fatal_estimator_status,
    long long* operation_facts, long long* measurement_error,
    long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0 || r_max == 0) {
    return;
  }
  const long long ordinal = blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = d * r_max;
  if (ordinal >= total) {
    return;
  }
  const long long dormant_pos = ordinal / r_max;
  const long long col = ordinal % r_max;
  if (dormant_pos >= *dormant_count) {
    return;
  }
  if (ordinal == 0) {
    add_query_fact(operation_facts, kFactConditionalRhsColumns, r_max, measurement_error);
  }
  const long long index = S[dormant_pos];
  double value = 0.0;
  for (long long inner = 0; inner < r_max; ++inner) {
    value += inverse[col * r_max + inner] * static_cast<double>(U[index * r_max + inner]);
  }
  conditional_workspace[dormant_pos * r_max + col] = value;
}

__global__ void posterior_output_kernel(
    const float* D, const float* U, const float* mu, const long long* S,
    const long long* dormant_count, const double* solution, const double* inverse,
    const double* conditional_workspace, bool fuse_conditional_workspace,
    bool write_mean, bool write_conditional_variance, bool write_unconditional_variance,
    bool write_conditional_trace, bool write_unconditional_trace, bool write_rb_gain,
    double cond_var_abs_tol, double cond_var_rel_tol, float* mean_out, float* conditional_out,
    float* unconditional_out, long long* query_i64, double* query_f64,
    double* conditional_trace_values, double* unconditional_trace_values,
    const int* fatal_selector_status, int* fatal_estimator_status,
    long long* operation_facts, long long* measurement_error,
    long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long dormant_pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (dormant_pos >= d || dormant_pos >= *dormant_count) {
    return;
  }
  const long long index = S[dormant_pos];
  if (dormant_pos == 0) {
    add_query_fact(operation_facts, kFactMeanGemvCalls,
                   write_mean && r_max > 0 ? 1 : 0, measurement_error);
    add_query_fact(operation_facts, kFactFiniteChecks, 1, measurement_error);
    if (write_unconditional_variance || write_unconditional_trace || write_rb_gain) {
      add_query_fact(operation_facts, kFactUnconditionalRows, *dormant_count, measurement_error);
    }
    if (write_conditional_variance || write_conditional_trace || write_rb_gain) {
      add_query_fact(operation_facts, kFactConditionalRows, *dormant_count, measurement_error);
      if (fuse_conditional_workspace) {
        add_query_fact(operation_facts, kFactConditionalRhsColumns, r_max, measurement_error);
      }
    }
    if (write_conditional_trace) {
      long long trace_terms = 0;
      if (checked_query_product(*dormant_count, r_max == 0 ? 1 : r_max,
                                &trace_terms, measurement_error, kFactConditionalTraceTerms)) {
        add_query_fact(operation_facts, kFactConditionalTraceTerms, trace_terms, measurement_error);
      }
    }
    if (write_unconditional_trace) {
      add_query_fact(operation_facts, kFactUnconditionalTraceTerms,
                     *dormant_count, measurement_error);
    }
  }
  double unconditional = static_cast<double>(D[index]);
  float correction = 0.0f;
  double conditional = static_cast<double>(D[index]);
  for (long long col = 0; col < r_max; ++col) {
    const float u = U[index * r_max + col];
    unconditional += static_cast<double>(u) * static_cast<double>(u);
    if (write_mean) {
      correction += u * static_cast<float>(solution[col]);
    }
    if (write_conditional_variance || write_conditional_trace || write_rb_gain) {
      double transformed = 0.0;
      if (fuse_conditional_workspace) {
        for (long long inner = 0; inner < r_max; ++inner) {
          transformed += inverse[col * r_max + inner] *
                        static_cast<double>(U[index * r_max + inner]);
        }
      } else {
        transformed = conditional_workspace[dormant_pos * r_max + col];
      }
      conditional += static_cast<double>(u) * transformed;
    }
  }
  if (write_mean) {
    const double mean = static_cast<double>(mu[index]) + static_cast<double>(correction);
    if (!isfinite(mean)) {
      set_first_error(fatal_estimator_status, kStatusNonfiniteSolution);
      return;
    }
    mean_out[dormant_pos] = static_cast<float>(mean);
  }
  if (write_unconditional_variance) {
    unconditional_out[dormant_pos] = static_cast<float>(unconditional);
  }
  if (write_conditional_variance || write_conditional_trace || write_rb_gain) {
    const double tau = cond_var_abs_tol + cond_var_rel_tol * unconditional;
    if (conditional < -tau || !isfinite(conditional)) {
      set_first_error(fatal_estimator_status, 38);
      return;
    }
    if (conditional < 0.0) {
      conditional = 0.0;
      atomic_add_i64(&query_i64[kQueryConditionalVarianceRoundoffClampCountTotal], 1LL);
      mark_regularised_surrogate(query_i64);
    }
    if (write_conditional_variance) {
      conditional_out[dormant_pos] = static_cast<float>(conditional);
    }
    if (write_conditional_trace || write_rb_gain) {
      conditional_trace_values[dormant_pos] = conditional;
    }
  }
  if (write_unconditional_trace || write_rb_gain) {
    unconditional_trace_values[dormant_pos] = unconditional;
  }
}

__global__ void finalise_rb_gain_kernel(
    const long long* dormant_count, bool write_conditional_variance,
    bool write_rb_gain, double cond_var_abs_tol,
    double cond_var_rel_tol, long long* query_i64, double* query_f64,
    const float* conditional_out,
     const double* conditional_trace_values, const double* unconditional_trace_values,
     bool reduce_conditional_trace, bool reduce_unconditional_trace,
     const int* fatal_selector_status, int* fatal_estimator_status,
     long long* operation_facts, long long* measurement_error) {
  if (threadIdx.x != 0 || blockIdx.x != 0 ||
      (!write_conditional_variance && !write_rb_gain &&
       !reduce_conditional_trace && !reduce_unconditional_trace)) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const bool no_dormant = *dormant_count == 0;
  if (no_dormant) {
    return;
  }
  double conditional_trace = 0.0;
  double unconditional_trace = 0.0;
  double minimum_conditional_variance = CUDART_INF;
  for (long long pos = 0; pos < *dormant_count; ++pos) {
    if (write_conditional_variance) {
      minimum_conditional_variance =
          fmin(minimum_conditional_variance, static_cast<double>(conditional_out[pos]));
    }
    if (reduce_conditional_trace || write_rb_gain) {
      conditional_trace += conditional_trace_values[pos];
    }
    if (reduce_unconditional_trace || write_rb_gain) {
      unconditional_trace += unconditional_trace_values[pos];
    }
  }
  if (write_conditional_variance) {
    query_f64[kQueryMinimumConditionalVarianceLast] = minimum_conditional_variance;
  }
  if (reduce_conditional_trace || write_rb_gain) {
    query_f64[kQueryConditionalTraceLast] = conditional_trace;
  }
  if (reduce_unconditional_trace || write_rb_gain) {
    query_f64[kQueryUnconditionalTraceLast] = unconditional_trace;
  }
  if (!write_rb_gain) {
    return;
  }
  const double raw_gain = unconditional_trace - conditional_trace;
  const double tau = cond_var_abs_tol + cond_var_rel_tol * fmax(unconditional_trace, 1.0);
  if (raw_gain < -tau || !isfinite(raw_gain)) {
    *fatal_estimator_status = 39;
    return;
  }
  const double gain = raw_gain < 0.0 ? 0.0 : raw_gain;
  add_query_fact(operation_facts, kFactGainEvaluations, *dormant_count, measurement_error);
  if (raw_gain < 0.0) {
    query_i64[kQueryRbGainRoundoffClampCountTotal] += 1;
    mark_regularised_surrogate(query_i64);
  }
  query_f64[kQueryRbGainLast] = gain;
  if (isfinite(unconditional_trace) && unconditional_trace > 0.0) {
    query_i64[kQueryRbGainFractionApplicable] = 1;
    query_f64[kQueryRbGainFractionLast] = gain / unconditional_trace;
  } else {
    query_i64[kQueryRbGainFractionApplicable] = 0;
  }
}

}  // namespace

void launch_lowrank_query_checked_add_probe(
    at::Tensor flops_out, at::Tensor measurement_error, int64_t field,
    int64_t remaining, int64_t addend, cudaStream_t stream) {
  lowrank_query_checked_add_probe_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<long long*>(flops_out.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()),
      static_cast<long long>(field), static_cast<long long>(remaining),
      static_cast<long long>(addend));
}

void launch_lowrank_state_token_out(
    at::Tensor state_token, at::Tensor previous_token, at::Tensor mu, at::Tensor D,
    at::Tensor U_storage, at::Tensor token_partials, at::Tensor observation_count,
    at::Tensor factor_width, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor active_count, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, int64_t global_step, bool commit,
    cudaStream_t stream) {
  lowrank_state_token_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<long long*>(state_token.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(previous_token.data_ptr<int64_t>()),
      mu.data_ptr<float>(), D.data_ptr<float>(), U_storage.data_ptr<float>(),
      static_cast<long long>(mu.numel()),
      static_cast<long long>(U_storage.size(1)),
      reinterpret_cast<long long*>(token_partials.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
      factor_width.data_ptr<int>(),
      reinterpret_cast<const long long*>(observe_i64.data_ptr<int64_t>()),
      observe_f64.data_ptr<double>(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      static_cast<long long>(global_step), commit);
}

void launch_lowrank_posterior_compact_values_out(
    at::Tensor D, at::Tensor U_storage, at::Tensor mu, at::Tensor factor_width,
    at::Tensor A, at::Tensor active_count, at::Tensor S, at::Tensor dormant_count,
    at::Tensor g_A, double projection_ridge, double d_min, double d_max,
    double symmetry_atol, double reference_rtol, int64_t solve_failure_policy,
    double jitter_initial, double jitter_multiplier, double jitter_max,
    double condition_warn, double condition_fail, double solve_clamp_fraction_warn,
    double solve_clamp_fraction_fail, double cond_var_abs_tol, double cond_var_rel_tol,
    bool project_small_matrices, bool write_mean, bool write_conditional_variance,
    bool write_unconditional_variance, bool write_conditional_trace,
    bool write_unconditional_trace, bool write_rb_gain, at::Tensor mean_out,
    at::Tensor conditional_out, at::Tensor unconditional_out, at::Tensor query_i64,
    at::Tensor query_f64, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor operation_facts, at::Tensor flops_out,
    at::Tensor measurement_error, at::Tensor first_failed_step, int64_t global_step,
    at::Tensor algorithm_workspace, at::Tensor solver_workspace, cudaStream_t stream) {
  const long long d = static_cast<long long>(mu.numel());
  const long long r_max = static_cast<long long>(U_storage.size(1));
  const bool needs_conditional_query =
      write_mean || write_conditional_variance || write_conditional_trace || write_rb_gain;
  double* solver = reinterpret_cast<double*>(solver_workspace.data_ptr<unsigned char>());
  double* matrix = solver;
  double* rhs = matrix + r_max * r_max;
  double* solution = rhs + r_max;
  double* inverse = solution + r_max;
  double* eigen_work = inverse + r_max * r_max;
  double* eigen_vectors = eigen_work + r_max * r_max;
  double* eigenvalues = eigen_vectors + r_max * r_max;
  const int64_t solver_core_bytes =
      ((4 * r_max * r_max + 3 * r_max) * static_cast<int64_t>(sizeof(double)) + 255) & ~255LL;
  int* initial_condition_info = reinterpret_cast<int*>(
      solver_workspace.data_ptr<unsigned char>() + solver_core_bytes);
  double* condition_library = reinterpret_cast<double*>(
      solver_workspace.data_ptr<unsigned char>() + solver_core_bytes + 256);
  double* conditional_workspace =
      reinterpret_cast<double*>(algorithm_workspace.data_ptr<unsigned char>());
  const bool needs_conditional_workspace =
      write_conditional_variance || write_conditional_trace || write_rb_gain;
  const bool fuse_conditional_workspace =
      write_conditional_variance && !write_conditional_trace && !write_rb_gain;
  const bool needs_trace_workspace =
      write_conditional_trace || write_unconditional_trace || write_rb_gain;
  double* conditional_trace_values =
      needs_trace_workspace
          ? conditional_workspace + (needs_conditional_workspace ? d * r_max : 0)
          : nullptr;
  double* unconditional_trace_values =
      needs_trace_workspace ? conditional_trace_values + d : nullptr;
  float* g_A_ptr = g_A.numel() ? g_A.data_ptr<float>() : nullptr;
  float* mean_ptr = mean_out.numel() ? mean_out.data_ptr<float>() : nullptr;
  float* conditional_ptr = conditional_out.numel() ? conditional_out.data_ptr<float>() : nullptr;
  float* unconditional_ptr = unconditional_out.numel() ? unconditional_out.data_ptr<float>() : nullptr;

  reset_query_receipt_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(flops_out.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()));
  validate_query_header_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
      factor_width.data_ptr<int>(), fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
      d, r_max, projection_ridge, d_min, d_max);
  validate_query_entries_kernel<<<static_cast<unsigned int>((d + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      D.data_ptr<float>(), mu.data_ptr<float>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(S.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()), g_A_ptr,
      write_mean, fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
      d, static_cast<long long>(g_A.numel()));
  if (r_max > 0) {
    validate_query_factor_suffix_kernel<<<
        static_cast<unsigned int>((d * r_max + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        U_storage.data_ptr<float>(), factor_width.data_ptr<int>(),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
        reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()), d, r_max);
  }
  initialise_query_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
      write_mean, write_conditional_variance, write_unconditional_variance,
      write_conditional_trace, write_unconditional_trace, write_rb_gain,
      reinterpret_cast<long long*>(query_i64.data_ptr<int64_t>()), query_f64.data_ptr<double>(),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), r_max);
  if (r_max > 0 && needs_conditional_query) {
    const dim3 system_blocks(static_cast<unsigned int>(r_max * (r_max + 1)));
    build_small_system_kernel<<<system_blocks, kThreads, 0, stream>>>(
        D.data_ptr<float>(), U_storage.data_ptr<float>(), mu.data_ptr<float>(),
        reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
        g_A_ptr, write_mean, projection_ridge, d_min, d_max, solve_clamp_fraction_warn,
        solve_clamp_fraction_fail, matrix, rhs,
        reinterpret_cast<long long*>(query_i64.data_ptr<int64_t>()), query_f64.data_ptr<double>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
        reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), r_max);
  }
  if (r_max > 0 && needs_conditional_query) {
    validate_and_symmetrise_query_matrix_kernel<<<1, 1, 0, stream>>>(
        matrix, fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(),
        reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
        symmetry_atol, reference_rtol,
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
        reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()), r_max);
  }
  if (r_max > 0 && needs_conditional_query) {
    const dim3 condition_blocks(static_cast<unsigned int>(
        (r_max * r_max + kThreads - 1) / kThreads));
    copy_condition_matrix_kernel<<<condition_blocks, kThreads, 0, stream>>>(
        matrix, eigen_work, r_max);
    const auto handle = at::cuda::getCurrentCUDASolverDnHandle();
    TORCH_CHECK(cusolverDnSetStream(handle, stream) == CUSOLVER_STATUS_SUCCESS,
                "cuSOLVER posterior stream binding failed");
    int condition_library_items = 0;
    TORCH_CHECK(cusolverDnDsyevd_bufferSize(
                    handle, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER,
                    static_cast<int>(r_max), eigen_work, static_cast<int>(r_max),
                    eigenvalues, &condition_library_items) == CUSOLVER_STATUS_SUCCESS,
                "cuSOLVER posterior condition workspace query failed");
    const int64_t available_condition_items = static_cast<int64_t>(
        solver_workspace.numel() - solver_core_bytes - 256) / static_cast<int64_t>(sizeof(double));
    TORCH_CHECK(condition_library_items > 0 &&
                    condition_library_items <= available_condition_items,
                "cuSOLVER posterior condition workspace is insufficient");
    TORCH_CHECK(cusolverDnDsyevd(
                    handle, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER,
                    static_cast<int>(r_max), eigen_work, static_cast<int>(r_max),
                    eigenvalues, condition_library, condition_library_items,
                    initial_condition_info) == CUSOLVER_STATUS_SUCCESS,
                "cuSOLVER posterior condition launch failed");
    solve_small_system_kernel<<<1, 1, 0, stream>>>(
        matrix, rhs, solution, inverse, eigen_work, eigen_vectors, eigenvalues,
        initial_condition_info,
        reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(), symmetry_atol, reference_rtol,
        static_cast<int>(solve_failure_policy), jitter_initial, jitter_multiplier, jitter_max,
         condition_warn, condition_fail, project_small_matrices,
         reinterpret_cast<long long*>(query_i64.data_ptr<int64_t>()),
          query_f64.data_ptr<double>(),
          reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
          reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()), r_max, write_mean,
          write_conditional_variance || write_conditional_trace || write_rb_gain);
  }
  if (r_max > 0 && needs_conditional_workspace && !fuse_conditional_workspace) {
    const dim3 x_blocks(static_cast<unsigned int>((d * r_max + kThreads - 1) / kThreads));
    conditional_workspace_kernel<<<x_blocks, kThreads, 0, stream>>>(
        U_storage.data_ptr<float>(), reinterpret_cast<const long long*>(S.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()), matrix,
        conditional_workspace, fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
        reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()), d, r_max);
  }
  const dim3 output_blocks(static_cast<unsigned int>((d + kThreads - 1) / kThreads));
  posterior_output_kernel<<<output_blocks, kThreads, 0, stream>>>(
      D.data_ptr<float>(), U_storage.data_ptr<float>(), mu.data_ptr<float>(),
      reinterpret_cast<const long long*>(S.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()), solution,
       matrix, conditional_workspace, fuse_conditional_workspace,
       write_mean, write_conditional_variance, write_unconditional_variance,
      write_conditional_trace, write_unconditional_trace, write_rb_gain, cond_var_abs_tol,
      cond_var_rel_tol, mean_ptr, conditional_ptr, unconditional_ptr,
       reinterpret_cast<long long*>(query_i64.data_ptr<int64_t>()), query_f64.data_ptr<double>(),
       conditional_trace_values, unconditional_trace_values,
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
       reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
       reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()), d, r_max);
  finalise_rb_gain_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
      write_conditional_variance, write_rb_gain, cond_var_abs_tol, cond_var_rel_tol,
      reinterpret_cast<long long*>(query_i64.data_ptr<int64_t>()), query_f64.data_ptr<double>(),
      conditional_ptr,
      conditional_trace_values, unconditional_trace_values,
      write_conditional_trace, write_unconditional_trace,
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()));
  record_query_failure_receipt_kernel<<<1, 1, 0, stream>>>(
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()),
      factor_width.data_ptr<int>(), d, r_max,
      write_mean, write_conditional_variance, write_conditional_trace,
      write_unconditional_variance, write_unconditional_trace,
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(flops_out.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
  record_query_flops_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(operation_facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(flops_out.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()), projection_ridge > 0.0);
}

void launch_compact_indexed_values_copy_out(
    at::Tensor source, at::Tensor indices, at::Tensor count, at::Tensor domain_size,
    at::Tensor values_out, at::Tensor device_status, at::Tensor first_failed_step,
    int64_t global_step,
    cudaStream_t stream) {
  const int blocks = static_cast<int>((source.numel() + kThreads - 1) / kThreads);
  compact_indexed_values_validate_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(domain_size.data_ptr<int64_t>()),
      device_status.data_ptr<int>(),
      reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step,
      static_cast<long long>(source.numel()));
  compact_indexed_values_copy_kernel<<<blocks, kThreads, 0, stream>>>(
      source.data_ptr<float>(),
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(count.data_ptr<int64_t>()),
      values_out.data_ptr<float>(), device_status.data_ptr<int>());
}

}  // namespace cat::lowrank

namespace cat::temporal {

namespace {

constexpr int kTemporalThreads = 256;

__global__ void temporal_query_validate(const long long* active, const long long* indices,
    const long long* dormant, long long dimension, const int* selector, int* status,
    long long* failed, long long step) {
  if (*selector != 0 || *status != 0) return;
  if (*active < 0 || *active > dimension || *dormant < 0 || *dormant > dimension) {
    if (atomicCAS(status, 0, 4) == 0)
      atomicCAS(reinterpret_cast<unsigned long long*>(failed), ~0ULL, static_cast<unsigned long long>(step));
    return;
  }
  const long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < *dormant && (indices[p] < 0 || indices[p] >= dimension)) {
    if (atomicCAS(status, 0, 4) == 0)
      atomicCAS(reinterpret_cast<unsigned long long*>(failed), ~0ULL, static_cast<unsigned long long>(step));
  }
}

__global__ void temporal_query_gather(const float* values, const bool* observed,
    const long long* valid_count, const long long* indices, const long long* dormant,
    float* output, const int* selector, const int* status, int mode) {
  if (*selector != 0 || *status != 0) return;
  const long long p = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= *dormant) return;
  const long long index = indices[p];
  if (mode == 0 || mode == 2) output[p] = observed[index] ? values[index] : 0.0f;
  else if (mode == 3) output[p] = valid_count[index] > 0 ? values[index] / static_cast<float>(valid_count[index]) : 0.0f;
  else output[p] = values[index];
}

__device__ bool temporal_observation_allowed(const long long* n_A, long long dimension,
    const int* selector_status, int* estimator_status, long long* first_failed_step,
    long long global_step) {
  if (*selector_status != 0 || *estimator_status != 0) return false;
  if (*n_A < 0 || *n_A > dimension) {
    if (atomicCAS(estimator_status, 0, 4) == 0) {
      atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
                static_cast<unsigned long long>(global_step));
    }
    return false;
  }
  return true;
}

__global__ void temporal_observation_validate_kernel(
    const long long* A, const long long* n_A, long long dimension,
    const int* selector_status, int* estimator_status,
    long long* first_failed_step, long long global_step) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || *selector_status != 0 || *estimator_status != 0) return;
  const long long count = *n_A;
  if (count < 0 || count > dimension) {
    if (atomicCAS(estimator_status, 0, 4) == 0)
      atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
                static_cast<unsigned long long>(global_step));
    return;
  }
  for (long long position = 0; position < count; ++position) {
    const long long coordinate = A[position];
    if (coordinate < 0 || coordinate >= dimension) {
      if (atomicCAS(estimator_status, 0, 4) == 0)
        atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
                  static_cast<unsigned long long>(global_step));
      return;
    }
    for (long long previous = 0; previous < position; ++previous) {
      if (A[previous] == coordinate) {
        if (atomicCAS(estimator_status, 0, 4) == 0)
          atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
                    static_cast<unsigned long long>(global_step));
        return;
      }
    }
  }
}

void launch_temporal_observation_validate(
    at::Tensor A, at::Tensor n_A, int64_t dimension, at::Tensor selector_status,
    at::Tensor estimator_status, at::Tensor first_failed_step, int64_t global_step,
    cudaStream_t stream) {
  temporal_observation_validate_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()), dimension,
      selector_status.data_ptr<int>(), estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
}

__global__ void last_exact_observe_kernel(
    float* last_value, bool* observed, const long long* A,
    const long long* n_A, const float* g_A, long long dimension, const int* selector_status,
    int* estimator_status, long long* first_failed_step, long long global_step) {
  if (!temporal_observation_allowed(n_A, dimension, selector_status, estimator_status, first_failed_step, global_step)) return;
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  last_value[coordinate] = g_A[position];
  observed[coordinate] = true;
}

__global__ void cumulative_mean_observe_kernel(
    float* mean, long long* count, const long long* A,
    const long long* n_A, const float* g_A, long long dimension, const int* selector_status,
    int* estimator_status, long long* first_failed_step, long long global_step) {
  if (!temporal_observation_allowed(n_A, dimension, selector_status, estimator_status, first_failed_step, global_step)) return;
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  const long long next_count = count[coordinate] + 1;
  mean[coordinate] += (g_A[position] - mean[coordinate]) /
                      static_cast<float>(next_count);
  count[coordinate] = next_count;
}

__global__ void ema_observe_kernel(
    float* ema, bool* observed, const long long* A,
    const long long* n_A, const float* g_A, double decay, long long dimension, const int* selector_status,
    int* estimator_status, long long* first_failed_step, long long global_step) {
  if (!temporal_observation_allowed(n_A, dimension, selector_status, estimator_status, first_failed_step, global_step)) return;
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  const float value = g_A[position];
  if (observed[coordinate]) {
    ema[coordinate] = static_cast<float>(decay) * ema[coordinate] +
                      static_cast<float>(1.0 - decay) * value;
  } else {
    ema[coordinate] = value;
    observed[coordinate] = true;
  }
}

__global__ void loss_sampler_sequential_ema_update_kernel(
    float* ema, const long long* sorted_ids, const float* sorted_values,
    const long long* update_count, double decay) {
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long count = *update_count;
  if (position >= count || (position > 0 && sorted_ids[position - 1] == sorted_ids[position])) {
    return;
  }
  const long long coordinate = sorted_ids[position];
  float value = ema[coordinate];
  for (long long current = position; current < count && sorted_ids[current] == coordinate; ++current) {
    value = static_cast<float>(decay) * value +
            static_cast<float>(1.0 - decay) * sorted_values[current];
  }
  ema[coordinate] = value;
}

__device__ __constant__ uint32_t cifar_sha256_constants[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

__device__ uint32_t cifar_rotr(uint32_t value, int bits) {
  return (value >> bits) | (value << (32 - bits));
}

__device__ uint64_t cifar_seed(uint64_t root, uint64_t epoch, uint64_t source_id, uint64_t transform) {
  unsigned char payload[128] = {};
  const char prefix[9] = {'C', 'A', 'T', '_', 'S', 'E', 'E', 'D', 0};
  const char domain[18] = {'c', 'i', 'f', 'a', 'r', '_', 'a', 'u', 'g', 'm', 'e', 'n', 't', 'a', 't', 'i', 'o', 'n'};
  for (int i = 0; i < 9; ++i) payload[i] = prefix[i];
  for (int i = 0; i < 8; ++i) payload[9 + i] = static_cast<unsigned char>(root >> (8 * i));
  payload[17] = 18;
  for (int i = 0; i < 18; ++i) payload[21 + i] = domain[i];
  for (int i = 0; i < 8; ++i) {
    payload[39 + i] = static_cast<unsigned char>(epoch >> (8 * i));
    payload[47 + i] = static_cast<unsigned char>(source_id >> (8 * i));
    payload[55 + i] = static_cast<unsigned char>(transform >> (8 * i));
  }
  payload[63] = 0x80;
  payload[126] = 1;
  payload[127] = 0xf8;
  uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  for (int block = 0; block < 2; ++block) {
    uint32_t words[64];
    for (int i = 0; i < 16; ++i) {
      const int p = block * 64 + i * 4;
      words[i] = (static_cast<uint32_t>(payload[p]) << 24) |
                 (static_cast<uint32_t>(payload[p + 1]) << 16) |
                 (static_cast<uint32_t>(payload[p + 2]) << 8) | payload[p + 3];
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t a = words[i - 15], b = words[i - 2];
      words[i] = words[i - 16] + (cifar_rotr(a, 7) ^ cifar_rotr(a, 18) ^ (a >> 3)) +
                 words[i - 7] + (cifar_rotr(b, 17) ^ cifar_rotr(b, 19) ^ (b >> 10));
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = h + (cifar_rotr(e, 6) ^ cifar_rotr(e, 11) ^ cifar_rotr(e, 25)) +
                          ((e & f) ^ (~e & g)) + cifar_sha256_constants[i] + words[i];
      const uint32_t t2 = (cifar_rotr(a, 2) ^ cifar_rotr(a, 13) ^ cifar_rotr(a, 22)) +
                          ((a & b) ^ (a & c) ^ (b & c));
      h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
  }
  uint64_t seed = 0;
  for (int i = 0; i < 8; ++i) {
    seed |= static_cast<uint64_t>((state[i / 4] >> (24 - 8 * (i % 4))) & 0xff) << (8 * i);
  }
  return seed & 0x7fffffffffffffffULL;
}

__device__ void cifar_philox(uint64_t seed, uint64_t block, uint32_t out[4]) {
  uint32_t a = static_cast<uint32_t>(block), b = static_cast<uint32_t>(block >> 32), c = 0, d = 0;
  uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const uint64_t p0 = 0xd2511f53ULL * a, p1 = 0xcd9e8d57ULL * c;
    const uint32_t next_a = static_cast<uint32_t>(p1 >> 32) ^ b ^ k0;
    const uint32_t next_c = static_cast<uint32_t>(p0 >> 32) ^ d ^ k1;
    a = next_a; b = static_cast<uint32_t>(p1); c = next_c; d = static_cast<uint32_t>(p0);
    k0 += 0x9e3779b9; k1 += 0xbb67ae85;
  }
  out[0] = a; out[1] = b; out[2] = c; out[3] = d;
}

__global__ void cifar_augmentation_plan_kernel(
    const int64_t* source_ids, int64_t count, uint64_t root, uint64_t epoch,
    uint8_t* top, uint8_t* left, bool* flip) {
  const int64_t position = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= count) return;
  const int64_t source_id = source_ids[position];
  CUDA_KERNEL_ASSERT(source_id >= 0 && source_id < 50000);
  const uint64_t crop_seed = cifar_seed(root, epoch, static_cast<uint64_t>(source_id), 0);
  uint8_t offsets[2];
  int accepted = 0;
  for (uint64_t block = 0; accepted < 2; ++block) {
    uint32_t words[4];
    cifar_philox(crop_seed, block, words);
    for (int i = 0; i < 4 && accepted < 2; ++i) {
      if (words[i] < 4294967292U) offsets[accepted++] = static_cast<uint8_t>(words[i] % 9);
    }
  }
  uint32_t flip_words[4];
  cifar_philox(cifar_seed(root, epoch, static_cast<uint64_t>(source_id), 1), 0, flip_words);
  top[position] = offsets[0];
  left[position] = offsets[1];
  flip[position] = flip_words[0] < 2147483648U;
}

__global__ void max_lookback_mean_observe_kernel(
    float* history, float* running_sum, long long* write_position,
    long long* valid_count, const long long* A, const long long* n_A,
    const float* g_A, long long lookback, long long dimension, const int* selector_status,
    int* estimator_status, long long* first_failed_step, long long global_step) {
  if (!temporal_observation_allowed(n_A, dimension, selector_status, estimator_status, first_failed_step, global_step)) return;
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  const long long slot = write_position[coordinate] % lookback;
  if (valid_count[coordinate] >= lookback) {
    running_sum[coordinate] -= history[coordinate * lookback + slot];
  } else {
    valid_count[coordinate] += 1;
  }
  const float value = g_A[position];
  history[coordinate * lookback + slot] = value;
  running_sum[coordinate] += value;
  write_position[coordinate] = (slot + 1) % lookback;
}

__global__ void warmup_mean_observe_kernel(
    float* mean, const long long* A, const long long* n_A,
    const float* g_A, long long next_count) {
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  mean[coordinate] += (g_A[position] - mean[coordinate]) /
                      static_cast<float>(next_count);
}

__global__ void history_svd_clear_row_kernel(float* row, bool* mask, long long dimension) {
  const long long coordinate =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (coordinate >= dimension) {
    return;
  }
  row[coordinate] = 0.0f;
  mask[coordinate] = false;
}

__global__ void history_svd_observe_kernel(
    float* row, bool* mask, const long long* A, const long long* n_A,
    const float* g_A) {
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  row[coordinate] = g_A[position];
  mask[coordinate] = true;
}

__global__ void history_svd_active_projection_kernel(
    const float* B, const float* mean, const long long* A, const long long* n_A,
    const float* g_A, long long dimension, long long rank, float* active_factor,
    float* active_residual) {
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_A) {
    return;
  }
  const long long coordinate = A[position];
  active_residual[position] = g_A[position] - mean[coordinate];
  for (long long column = 0; column < rank; ++column) {
    active_factor[position * rank + column] = B[coordinate * rank + column];
  }
}

__global__ void history_svd_conditional_variance_kernel(
    const float* B, const float* scaled_active_system_inverse, const long long* S,
    const long long* n_S, long long rank, float* conditional_out) {
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_S) {
    return;
  }
  const long long coordinate = S[position];
  float value = 0.0f;
  for (long long row = 0; row < rank; ++row) {
    float projected = 0.0f;
    for (long long column = 0; column < rank; ++column) {
      projected += scaled_active_system_inverse[row * rank + column] *
                   B[coordinate * rank + column];
    }
    value += B[coordinate * rank + row] * projected;
  }
  conditional_out[position] = value;
}

__global__ void known_law_prepare_kernel(
    const float* covariance, const long long* A, const long long* n_A,
    const float* g_A, long long dimension, float* system_matrix,
    float* mean_rhs, float* covariance_rhs) {
  const long long linear = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = dimension * dimension;
  if (linear >= total) {
    return;
  }
  const long long row = linear / dimension;
  const long long col = linear - row * dimension;
  const long long active = *n_A;
  if (row < active && col < active) {
    system_matrix[linear] = covariance[A[row] * dimension + A[col]];
  } else {
    system_matrix[linear] = row == col ? 1.0f : 0.0f;
  }
  covariance_rhs[linear] = row < active ? covariance[A[row] * dimension + col] : 0.0f;
  if (col == 0) {
    mean_rhs[row] = row < active ? g_A[row] : 0.0f;
  }
}

__global__ void known_law_finalize_kernel(
    const float* covariance, const long long* A, const long long* n_A,
    const long long* S, const long long* n_S, const float* mean_solution,
    const float* covariance_solution, long long dimension, float* estimate_out,
    float* conditional_out, bool write_conditional) {
  const long long position = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (position >= *n_S) {
    return;
  }
  const long long coordinate = S[position];
  const long long active = *n_A;
  float mean = 0.0f;
  float variance = covariance[coordinate * dimension + coordinate];
  for (long long active_position = 0; active_position < active; ++active_position) {
    const float cross = covariance[coordinate * dimension + A[active_position]];
    mean += cross * mean_solution[active_position];
    variance -= cross * covariance_solution[active_position * dimension + coordinate];
  }
  estimate_out[position] = mean;
  if (write_conditional) {
    conditional_out[position] = variance;
  }
}

}  // namespace

void launch_temporal_query(at::Tensor values, at::Tensor extra, at::Tensor active_count,
    at::Tensor indices, at::Tensor dormant_count, at::Tensor output, at::Tensor selector,
    at::Tensor status, at::Tensor failed, int64_t step, int mode, cudaStream_t stream) {
  const int blocks = static_cast<int>((values.numel() + kTemporalThreads - 1) / kTemporalThreads);
  temporal_query_validate<<<blocks, kTemporalThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()), values.numel(),
      selector.data_ptr<int>(), status.data_ptr<int>(), reinterpret_cast<long long*>(failed.data_ptr<int64_t>()), step);
  temporal_query_gather<<<blocks, kTemporalThreads, 0, stream>>>(values.data_ptr<float>(),
      (mode == 0 || mode == 2) ? extra.data_ptr<bool>() : nullptr,
      mode == 3 ? reinterpret_cast<const long long*>(extra.data_ptr<int64_t>()) : nullptr,
      reinterpret_cast<const long long*>(indices.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(dormant_count.data_ptr<int64_t>()), output.data_ptr<float>(),
      selector.data_ptr<int>(), status.data_ptr<int>(), mode);
}

void launch_last_exact_observe_compact_out(
    at::Tensor last_value, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream) {
  launch_temporal_observation_validate(A, n_A, last_value.numel(), selector_status,
                                       estimator_status, first_failed_step, global_step, stream);
  const int blocks = static_cast<int>((last_value.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  last_exact_observe_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      last_value.data_ptr<float>(), observed.data_ptr<bool>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), last_value.numel(), selector_status.data_ptr<int>(),
      estimator_status.data_ptr<int>(), reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
}

void launch_cumulative_mean_observe_compact_out(
    at::Tensor mean, at::Tensor count, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream) {
  launch_temporal_observation_validate(A, n_A, mean.numel(), selector_status,
                                       estimator_status, first_failed_step, global_step, stream);
  const int blocks = static_cast<int>((mean.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  cumulative_mean_observe_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      mean.data_ptr<float>(), reinterpret_cast<long long*>(count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), mean.numel(), selector_status.data_ptr<int>(),
      estimator_status.data_ptr<int>(), reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
}

void launch_ema_observe_compact_out(
    at::Tensor ema, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, double decay, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream) {
  launch_temporal_observation_validate(A, n_A, ema.numel(), selector_status,
                                       estimator_status, first_failed_step, global_step, stream);
  const int blocks = static_cast<int>((ema.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  ema_observe_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      ema.data_ptr<float>(), observed.data_ptr<bool>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), decay, ema.numel(), selector_status.data_ptr<int>(),
      estimator_status.data_ptr<int>(), reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
}

void launch_loss_sampler_sequential_ema_update_out(
    at::Tensor ema, at::Tensor sorted_ids, at::Tensor sorted_values,
    at::Tensor update_count, double decay, cudaStream_t stream) {
  const int blocks = static_cast<int>((sorted_ids.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  loss_sampler_sequential_ema_update_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      ema.data_ptr<float>(),
      reinterpret_cast<const long long*>(sorted_ids.data_ptr<int64_t>()),
      sorted_values.data_ptr<float>(),
      reinterpret_cast<const long long*>(update_count.data_ptr<int64_t>()), decay);
}

void launch_cifar_augmentation_plan_out(
    at::Tensor source_ids, uint32_t root_low, uint32_t root_high,
    uint32_t epoch_low, uint32_t epoch_high, at::Tensor top, at::Tensor left,
    at::Tensor flip, cudaStream_t stream) {
  const int blocks = static_cast<int>((source_ids.numel() + kTemporalThreads - 1) / kTemporalThreads);
  const uint64_t root = (static_cast<uint64_t>(root_high) << 32) | root_low;
  const uint64_t epoch = (static_cast<uint64_t>(epoch_high) << 32) | epoch_low;
  cifar_augmentation_plan_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      source_ids.data_ptr<int64_t>(), source_ids.numel(), root, epoch,
      top.data_ptr<uint8_t>(), left.data_ptr<uint8_t>(), flip.data_ptr<bool>());
}

void launch_max_lookback_mean_observe_compact_out(
    at::Tensor history, at::Tensor running_sum, at::Tensor write_position,
    at::Tensor valid_count, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t lookback, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step, cudaStream_t stream) {
  launch_temporal_observation_validate(A, n_A, running_sum.numel(), selector_status,
                                       estimator_status, first_failed_step, global_step, stream);
  const int blocks = static_cast<int>((running_sum.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  max_lookback_mean_observe_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      history.data_ptr<float>(), running_sum.data_ptr<float>(),
      reinterpret_cast<long long*>(write_position.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(valid_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), lookback, running_sum.numel(), selector_status.data_ptr<int>(),
      estimator_status.data_ptr<int>(), reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
}

void launch_warmup_mean_observe_compact_out(
    at::Tensor mean, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t next_count, cudaStream_t stream) {
  const int blocks = static_cast<int>((mean.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  warmup_mean_observe_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      mean.data_ptr<float>(), reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), next_count);
}

void launch_history_svd_observe_compact_out(
    at::Tensor row, at::Tensor mask, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, cudaStream_t stream) {
  const int clear_blocks = static_cast<int>((row.numel() + kTemporalThreads - 1) /
                                            kTemporalThreads);
  history_svd_clear_row_kernel<<<clear_blocks, kTemporalThreads, 0, stream>>>(
      row.data_ptr<float>(), mask.data_ptr<bool>(), row.numel());
  const int active_blocks = static_cast<int>((row.numel() + kTemporalThreads - 1) /
                                             kTemporalThreads);
  history_svd_observe_kernel<<<active_blocks, kTemporalThreads, 0, stream>>>(
      row.data_ptr<float>(), mask.data_ptr<bool>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>());
}

void launch_history_svd_active_projection_out(
    at::Tensor B, at::Tensor mean, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    at::Tensor active_factor, at::Tensor active_residual, cudaStream_t stream) {
  const int blocks = static_cast<int>((mean.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  history_svd_active_projection_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      B.data_ptr<float>(), mean.data_ptr<float>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), mean.numel(), B.size(1),
      active_factor.data_ptr<float>(), active_residual.data_ptr<float>());
}

void launch_history_svd_conditional_variance_out(
    at::Tensor B, at::Tensor scaled_active_system_inverse, at::Tensor S,
    at::Tensor n_S, at::Tensor conditional_out, cudaStream_t stream) {
  const int blocks = static_cast<int>((conditional_out.numel() + kTemporalThreads - 1) /
                                      kTemporalThreads);
  history_svd_conditional_variance_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      B.data_ptr<float>(), scaled_active_system_inverse.data_ptr<float>(),
      reinterpret_cast<const long long*>(S.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_S.data_ptr<int64_t>()),
      B.size(1), conditional_out.data_ptr<float>());
}

void launch_known_law_conditional_prepare_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    at::Tensor system_matrix, at::Tensor mean_rhs, at::Tensor covariance_rhs,
    cudaStream_t stream) {
  const long long total = covariance.numel();
  const int blocks = static_cast<int>((total + kTemporalThreads - 1) / kTemporalThreads);
  known_law_prepare_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      covariance.data_ptr<float>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      g_A.data_ptr<float>(), covariance.size(0), system_matrix.data_ptr<float>(),
      mean_rhs.data_ptr<float>(), covariance_rhs.data_ptr<float>());
}

void launch_known_law_conditional_finalize_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor S,
    at::Tensor n_S, at::Tensor mean_solution, at::Tensor covariance_solution,
    at::Tensor estimate_out, at::Tensor conditional_out, bool write_conditional,
    cudaStream_t stream) {
  const int blocks = static_cast<int>((covariance.size(0) + kTemporalThreads - 1) /
                                      kTemporalThreads);
  known_law_finalize_kernel<<<blocks, kTemporalThreads, 0, stream>>>(
      covariance.data_ptr<float>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(S.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(n_S.data_ptr<int64_t>()),
      mean_solution.data_ptr<float>(), covariance_solution.data_ptr<float>(),
      covariance.size(0), estimate_out.data_ptr<float>(),
      conditional_out.numel() ? conditional_out.data_ptr<float>() : nullptr,
      write_conditional);
}

}  // namespace cat::temporal

namespace cat::variance {
namespace {
constexpr int kVarianceThreads = 256;

__device__ void set_variance_first_error(int* status, int code) {
  atomicCAS(status, 0, code);
}

__global__ void lowrank_variance_kernel(
    const float* diagonal, const float* factor, const int* factor_width,
    long long dimension, long long factor_capacity, int* fatal_status, const int* fatal_selector_status,
    float* variance_out) {
  if (*fatal_status != 0 || *fatal_selector_status != 0) {
    return;
  }
  const int width = *factor_width;
  if (width < 0 || width > factor_capacity) {
    set_variance_first_error(fatal_status, 731);
    return;
  }
  const long long coordinate =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (coordinate >= dimension) {
    return;
  }
  double value = static_cast<double>(diagonal[coordinate]);
  if (!isfinite(value) || value < 0.0) {
    set_variance_first_error(fatal_status, 732);
    return;
  }
  const long long base = coordinate * factor_capacity;
  for (int column = 0; column < width; ++column) {
    const double component = static_cast<double>(factor[base + column]);
    if (!isfinite(component)) {
      set_variance_first_error(fatal_status, 733);
      return;
    }
    value += component * component;
  }
  variance_out[coordinate] = static_cast<float>(value);
}
}  // namespace

void launch_lowrank_variance_out(
    at::Tensor diagonal, at::Tensor factor, at::Tensor factor_width,
    at::Tensor fatal_estimator_status, at::Tensor fatal_selector_status, at::Tensor variance_out,
    cudaStream_t stream) {
  const int blocks = static_cast<int>((diagonal.numel() + kVarianceThreads - 1) / kVarianceThreads);
  lowrank_variance_kernel<<<blocks, kVarianceThreads, 0, stream>>>(
      diagonal.data_ptr<float>(), factor.data_ptr<float>(),
      factor_width.data_ptr<int>(), diagonal.numel(), factor.size(1),
      fatal_estimator_status.data_ptr<int>(), fatal_selector_status.data_ptr<int>(), variance_out.data_ptr<float>());
}

}  // namespace cat::variance
