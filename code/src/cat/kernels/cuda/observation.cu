// Lowrank observe CUDA implementation.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>

namespace cat::lowrank {

namespace {

constexpr int kThreads = 256;
constexpr int kResidualThreads = 1024;
constexpr double kFp32Eps = 1.1920928955078125e-7;
constexpr double kFp64Eps = 2.2204460492503131e-16;
constexpr int kObserveFailureStageSlot = 6;
constexpr int kObserveFailureRowSlot = 7;
constexpr int kObserveFailureValueBitsSlot = 8;
constexpr int kObserveFailureRawMarginalBitsSlot = 30;
constexpr int kObserveFailureFactorMassBitsSlot = 31;
constexpr int kObserveFailureStageQrOrEigensolver = 2;
constexpr int kObserveFailureStagePositiveCore = 3;
constexpr int kObserveFailureStageResidual = 4;
constexpr int kObserveFailureStageInvalidCandidate = 5;
constexpr int kObserveFailureStageInvalidCandidateValue = 6;
constexpr int kObserveFailureStageInvalidCandidateMetadata = 7;
constexpr int kObserveFailureStageInvalidObservationCounter = 8;
constexpr int kObserveFailureStageInvalidObservationHealth = 9;
constexpr int kObserveFailureStageInvalidCandidateMean = 10;
constexpr int kObserveFailureStageInvalidCandidateDiagonal = 11;
constexpr int kObserveFailureStageInvalidCandidateTrace = 12;
constexpr int kObserveFailureStageInvalidCandidateFactor = 13;
constexpr int kObserveFailureStageNonfiniteCandidateDiagonal = 14;
constexpr int kObserveFailureStageNegativeCandidateDiagonal = 15;
constexpr int kObserveFailureStageCandidateDiagonalAboveLimit = 16;

enum ObserveI64 {
  kWarmupObservationCount = 0,
  kSparseObservationCount = 1,
  kProjectionCount = 2,
  kRankTruncationStepCount = 3,
  kSignedCoreInputWidthLast = 4,
  kPositiveCoreRankLast = 5,
  kNegativeSignedCoreEigenvalueCountLast = 6,
  kNegativeSignedCoreEigenvalueCountTotal = 7,
  kNegativeRoundoffZeroCountLast = 8,
  kNegativeRoundoffZeroCountTotal = 9,
  kDiscardedPositiveEigenvalueCountLast = 10,
  kDiscardedPositiveEigenvalueCountTotal = 11,
  kThresholdDiscardedPositiveEigenvalueCountLast = 12,
  kThresholdDiscardedPositiveEigenvalueCountTotal = 13,
  kRankDiscardedPositiveEigenvalueCountLast = 14,
  kRankDiscardedPositiveEigenvalueCountTotal = 15,
  kPostCastZeroDirectionCountLast = 16,
  kPostCastZeroDirectionCountTotal = 17,
  kTieBoundaryDropDirectionCountLast = 18,
  kTieBoundaryDropDirectionCountTotal = 19,
  kDiagonalProjectionCoordinateCountLast = 20,
  kDiagonalProjectionCoordinateCountTotal = 21,
};

enum ObserveF64 {
  kDiagonalProjectionMassLast = 0,
  kDiagonalProjectionMassMax = 1,
  kRawTargetAAFroLast = 2,
  kRawTargetASFroLast = 3,
  kRawTargetSSFroLast = 4,
  kProjectionAAResidualFroLast = 5,
  kProjectionAAResidualFroMax = 6,
  kProjectionASResidualFroLast = 7,
  kProjectionASResidualFroMax = 8,
  kProjectionSSResidualFroLast = 9,
  kProjectionSSResidualFroMax = 10,
  kProjectionMarginalResidualLast = 11,
  kProjectionMarginalResidualMax = 12,
  kRawTargetTraceLast = 13,
  kCommittedTraceLast = 14,
  kDiagonalMassFinal = 15,
  kFactorMassFinal = 16,
  kDiagonalMin = 17,
  kDiagonalMax = 18,
};

enum ObserveMeta {
  kMetaEffectiveRank = 0,
  kMetaPositiveRank = 1,
  kMetaNegativeSignedLast = 2,
  kMetaNegativeRoundoffLast = 3,
  kMetaThresholdDiscardLast = 4,
  kMetaRankDiscardLast = 5,
  kMetaPostCastZeroLast = 6,
  kMetaTieDropLast = 7,
  kMetaRetainedBeforePostCast = 8,
  kMetaRawTrace = 9,
  kMetaCommittedTrace = 10,
  kMetaDiagonalProjectionCount = 11,
  kMetaDiagonalProjectionMass = 12,
  kMetaMarginalResidual = 13,
  kMetaRawMarginalMax = 14,
  kMetaRawAAFro = 15,
  kMetaRawASFro = 16,
  kMetaRawSSFro = 17,
  kMetaAAResidualFro = 18,
  kMetaASResidualFro = 19,
  kMetaSSResidualFro = 20,
  kMetaDiagonalMass = 22,
  kMetaFactorMass = 23,
  kMetaDiagonalMin = 24,
  kMetaDiagonalMax = 25,
};

enum BlockScalars {
  kScalarRawDiagSqActive = 0,
  kScalarRawDiagRawLowrankActive = 1,
  kScalarDiagDiffSqActive = 2,
  kScalarDiagDiffLowrankDiffActive = 3,
  kScalarRawDiagSqInactive = 4,
  kScalarRawDiagRawLowrankInactive = 5,
  kScalarDiagDiffSqInactive = 6,
  kScalarDiagDiffLowrankDiffInactive = 7,
};

struct ObserveWorkspace {
  float* candidate_mu;
  float* candidate_D;
  float* candidate_U;
  float* W;
  float* raw_W;
  float* candidate_U_transposed;
  float* raw_W_transposed;
  double* raw_D;
  double* raw_marginal;
  double* gram;
  double* R;
  double* B;
  double* eigenvectors;
  double* eigenvalues;
  double* coefficients;
  double* meta;
  double* row_partials;
  double* raw_gram_active;
  double* raw_gram_inactive;
  double* candidate_gram_active;
  double* candidate_gram_inactive;
  double* cross_gram_active;
  double* cross_gram_inactive;
  double* block_scalars;
  int* active_position;
  unsigned char* active_membership;
  unsigned char* post_cast_nonzero;
  float* tau;
  int* info;
  unsigned char* library;
  int64_t library_bytes;
};

__device__ bool finite_float(float value) { return isfinite(value); }

__device__ bool active_contains(const long long* A, long long n_A, long long index) {
  long long lo = 0;
  long long hi = n_A;
  while (lo < hi) {
    const long long mid = lo + ((hi - lo) >> 1);
    const long long value = A[mid];
    if (value == index) {
      return true;
    }
    if (value < index) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return false;
}

__device__ void set_first_error(int* status, int code) { atomicCAS(status, 0, code); }

__device__ void set_observe_failure(
    int* status, long long* operation_facts, int stage) {
  if (atomicCAS(status, 0, 7) == 0) {
    atomicCAS(
        reinterpret_cast<unsigned long long*>(&operation_facts[kObserveFailureStageSlot]),
        0ULL, static_cast<unsigned long long>(stage));
  }
}

__device__ void record_observe_failure_stage(long long* operation_facts, int stage) {
  atomicCAS(
      reinterpret_cast<unsigned long long*>(&operation_facts[kObserveFailureStageSlot]),
      0ULL, static_cast<unsigned long long>(stage));
}

__device__ void record_candidate_diagonal_failure(
    int* status, long long* operation_facts, long long row, float diagonal,
    double raw_marginal, double factor_mass) {
  if (atomicCAS(status, 0, 11) == 0) {
    operation_facts[kObserveFailureStageSlot] = kObserveFailureStageCandidateDiagonalAboveLimit;
    operation_facts[kObserveFailureRowSlot] = row;
    operation_facts[kObserveFailureValueBitsSlot] =
        __double_as_longlong(static_cast<double>(diagonal));
    operation_facts[kObserveFailureRawMarginalBitsSlot] = __double_as_longlong(raw_marginal);
    operation_facts[kObserveFailureFactorMassBitsSlot] = __double_as_longlong(factor_mass);
  }
}

__device__ double core_diag(
    int column, int old_width, bool full_update, double alpha, double kappa, long long r_max) {
  if (column < r_max) {
    return full_update ? alpha : 1.0;
  }
  if (column < 2 * r_max) {
    return full_update ? 0.0 : -(1.0 - alpha);
  }
  return kappa;
}

__device__ double raw_lowrank_diagonal_value(
    const float* row, int old_width, bool full_update, double alpha, double kappa,
    long long r_max) {
  const long long k = 2 * r_max + 1;
  double value = 0.0;
  for (long long col = 0; col < k; ++col) {
    const double entry = static_cast<double>(row[col]);
    value += core_diag(col, old_width, full_update, alpha, kappa, r_max) * entry * entry;
  }
  return value;
}

__device__ double raw_lowrank_fro_sq(
    const double* gram, int old_width, bool full_update, double alpha, double kappa,
    long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long row = 0; row < k; ++row) {
    const double row_sign = core_diag(row, old_width, full_update, alpha, kappa, r_max);
    for (long long col = 0; col < k; ++col) {
      const double col_sign = core_diag(col, old_width, full_update, alpha, kappa, r_max);
      const double value = gram[row * k + col];
      total += row_sign * col_sign * value * value;
    }
  }
  return total;
}

__device__ double candidate_lowrank_fro_sq(const double* gram, long long r_max) {
  double total = 0.0;
  for (long long row = 0; row < r_max; ++row) {
    for (long long col = 0; col < r_max; ++col) {
      const double value = gram[row * r_max + col];
      total += value * value;
    }
  }
  return total;
}

__device__ double candidate_lowrank_fro_abs_sum(const double* gram, long long r_max) {
  double total = 0.0;
  for (long long row = 0; row < r_max; ++row) {
    for (long long col = 0; col < r_max; ++col) {
      const double value = gram[row * r_max + col];
      total += fabs(value * value);
    }
  }
  return total;
}

__device__ double raw_lowrank_fro_abs_sum(
    const double* gram, int old_width, bool full_update, double alpha, double kappa,
    long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long row = 0; row < k; ++row) {
    const double row_sign = core_diag(row, old_width, full_update, alpha, kappa, r_max);
    for (long long col = 0; col < k; ++col) {
      const double col_sign = core_diag(col, old_width, full_update, alpha, kappa, r_max);
      total += fabs(row_sign * col_sign * gram[row * k + col] * gram[row * k + col]);
    }
  }
  return total;
}

__device__ double raw_candidate_cross_fro_abs_sum(
    const double* cross_gram, int old_width, bool full_update, double alpha, double kappa,
    long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long row = 0; row < k; ++row) {
    const double sign = core_diag(row, old_width, full_update, alpha, kappa, r_max);
    for (long long col = 0; col < r_max; ++col) {
      const double value = cross_gram[row * r_max + col];
      total += fabs(sign * value * value);
    }
  }
  return total;
}

__device__ double cross_block_raw_fro_abs_sum(
    const double* gram_left, const double* gram_right, int old_width, bool full_update,
    double alpha, double kappa, long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long row = 0; row < k; ++row) {
    const double row_sign = core_diag(row, old_width, full_update, alpha, kappa, r_max);
    for (long long col = 0; col < k; ++col) {
      const double col_sign = core_diag(col, old_width, full_update, alpha, kappa, r_max);
      total += fabs(row_sign * col_sign * gram_left[row * k + col] * gram_right[row * k + col]);
    }
  }
  return total;
}

__device__ double cross_block_raw_candidate_fro_abs_sum(
    const double* cross_left, const double* cross_right, int old_width, bool full_update,
    double alpha, double kappa, long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long raw_col = 0; raw_col < k; ++raw_col) {
    const double sign = core_diag(raw_col, old_width, full_update, alpha, kappa, r_max);
    for (long long candidate_col = 0; candidate_col < r_max; ++candidate_col) {
      total += fabs(sign * cross_left[raw_col * r_max + candidate_col] *
                    cross_right[raw_col * r_max + candidate_col]);
    }
  }
  return total;
}

__device__ double raw_candidate_cross_fro(
    const double* cross_gram, int old_width, bool full_update, double alpha, double kappa,
    long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long raw_col = 0; raw_col < k; ++raw_col) {
    const double sign = core_diag(raw_col, old_width, full_update, alpha, kappa, r_max);
    for (long long candidate_col = 0; candidate_col < r_max; ++candidate_col) {
      const double value = cross_gram[raw_col * r_max + candidate_col];
      total += sign * value * value;
    }
  }
  return total;
}

__device__ double cross_block_raw_fro_sq(
    const double* gram_left, const double* gram_right, int old_width, bool full_update,
    double alpha, double kappa, long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long row = 0; row < k; ++row) {
    const double row_sign = core_diag(row, old_width, full_update, alpha, kappa, r_max);
    for (long long col = 0; col < k; ++col) {
      const double col_sign = core_diag(col, old_width, full_update, alpha, kappa, r_max);
      total += row_sign * col_sign * gram_left[row * k + col] * gram_right[row * k + col];
    }
  }
  return total;
}

__device__ double cross_block_candidate_fro_sq(
    const double* gram_left, const double* gram_right, long long r_max) {
  double total = 0.0;
  for (long long row = 0; row < r_max; ++row) {
    for (long long col = 0; col < r_max; ++col) {
      total += gram_left[row * r_max + col] * gram_right[row * r_max + col];
    }
  }
  return total;
}

__device__ double cross_block_raw_candidate_fro(
    const double* cross_left, const double* cross_right, int old_width, bool full_update,
    double alpha, double kappa, long long r_max) {
  const long long k = 2 * r_max + 1;
  double total = 0.0;
  for (long long raw_col = 0; raw_col < k; ++raw_col) {
    const double sign = core_diag(raw_col, old_width, full_update, alpha, kappa, r_max);
    for (long long candidate_col = 0; candidate_col < r_max; ++candidate_col) {
      total += sign * cross_left[raw_col * r_max + candidate_col] *
               cross_right[raw_col * r_max + candidate_col];
    }
  }
  return total;
}

__global__ void prepare_observation_active_kernel(
    const long long* A, const long long* active_count, const float* g_A,
    unsigned char* active_membership, int* active_position, const long long* observation_count,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* expected_warmup_observations, long long d) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long n_A = *active_count;
  if (n_A == d) {
    return;
  }
  const long long row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= d) {
    return;
  }
  active_membership[row] = 0;
  if (row >= n_A) {
    return;
  }
  const long long index = A[row];
  if (index < 0 || index >= d) {
    set_first_error(fatal_estimator_status, 2);
    return;
  }
  if (row > 0 && index <= A[row - 1]) {
    set_first_error(fatal_estimator_status, 2);
    return;
  }
  if (*observation_count < *expected_warmup_observations && index != row) {
    set_first_error(fatal_estimator_status, 1);
    return;
  }
  if (!finite_float(g_A[row])) {
    set_first_error(fatal_estimator_status, 3);
    return;
  }
  active_membership[index] = 1;
  active_position[index] = static_cast<int>(row);
}

__global__ void validate_observation_header_kernel(
    const int* factor_width, const long long* observation_count,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* active_count, long long g_A_numel,
    const long long* expected_warmup_observations, long long d, long long r_max,
    double d_max, double eig_tol, double eig_abs_tol,
    double residual_abs_tol, double residual_rel_tol, long long* operation_facts) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  operation_facts[kObserveFailureStageSlot] = 0;
  operation_facts[kObserveFailureRowSlot] = -1;
  operation_facts[kObserveFailureValueBitsSlot] = 0;
  operation_facts[kObserveFailureRawMarginalBitsSlot] = 0;
  operation_facts[kObserveFailureFactorMassBitsSlot] = 0;
  const long long n_A = *active_count;
  if (n_A <= 0 || n_A > d) {
    *fatal_estimator_status = 1;
    return;
  }
  if (n_A > g_A_numel) {
    *fatal_estimator_status = 3;
    return;
  }
  const long long n_minus = *observation_count;
  const int old_width = *factor_width;
  if (n_minus < 0 || n_minus == LLONG_MAX) {
    *fatal_estimator_status = 4;
    return;
  }
  if (old_width < 0 || old_width > r_max) {
    *fatal_estimator_status = 5;
    return;
  }
  if (!isfinite(d_max) || !isfinite(eig_tol) || !isfinite(eig_abs_tol) ||
      !isfinite(residual_abs_tol) || !isfinite(residual_rel_tol) || d_max <= 0.0 ||
      eig_tol < 0.0 || eig_abs_tol < 0.0 || residual_abs_tol < 0.0 ||
      residual_rel_tol < 0.0) {
    *fatal_estimator_status = 5;
    return;
  }
  if (n_minus < *expected_warmup_observations && n_A != d) {
    *fatal_estimator_status = 1;
  }
}

__global__ void build_observation_candidate_kernel(
    const float* mu, const float* D, const float* U, const int* factor_width,
    const long long* observation_count, const int* fatal_selector_status,
    int* fatal_estimator_status, const long long* A, const unsigned char* active_membership,
    const int* active_position, const long long* active_count,
    const float* g_A, float* candidate_mu, float* candidate_D, float* candidate_U,
    float* W, float* raw_W, double* raw_D_out, double* raw_marginal_out, long long d,
    long long r_max, double d_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= d) {
    return;
  }
  const long long n_A = *active_count;
  const long long n_minus = *observation_count;
  const long long n_plus = n_minus + 1;
  const double alpha = n_minus == 0 ? 0.0 : static_cast<double>(n_minus) / static_cast<double>(n_plus);
  const double kappa =
      n_minus == 0 ? 0.0
                   : static_cast<double>(n_minus) /
                         (static_cast<double>(n_plus) * static_cast<double>(n_plus));
  const int old_width = *factor_width;
  const long long k = 2 * r_max + 1;
  const bool full_update = n_A == d;
  if (full_update) {
    if (A[row] != row) {
      set_first_error(fatal_estimator_status, 1);
      return;
    }
    if (!finite_float(g_A[row])) {
      set_first_error(fatal_estimator_status, 3);
      return;
    }
  }
  const float current_mu = mu[row];
  const float current_D = D[row];
  if (!finite_float(current_mu) || !finite_float(current_D) || current_D < 0.0f ||
      static_cast<double>(current_D) > d_max) {
    set_first_error(fatal_estimator_status, 5);
    return;
  }
  const bool active = full_update || active_membership[row] != 0;
  const int active_pos = full_update ? static_cast<int>(row) : (active ? active_position[row] : -1);
  if (active && active_pos < 0) {
    set_first_error(fatal_estimator_status, 3);
    return;
  }
  const float innovation = active
                               ? static_cast<float>(static_cast<double>(g_A[active_pos]) -
                                                     static_cast<double>(mu[row]))
                               : 0.0f;
  const double raw_D = active ? alpha * static_cast<double>(D[row]) : static_cast<double>(D[row]);
  double raw_marginal = raw_D;
  candidate_mu[row] =
      active ? static_cast<float>(static_cast<double>(current_mu) +
                                  static_cast<double>(innovation) / static_cast<double>(n_plus))
             : current_mu;
  candidate_D[row] = static_cast<float>(raw_D);
  for (long long col = 0; col < r_max; ++col) {
    const float stored = U[row * r_max + col];
    if ((col < old_width && !finite_float(stored)) ||
        (col >= old_width && stored != 0.0f)) {
      set_first_error(fatal_estimator_status, 5);
      return;
    }
    const float value = col < old_width ? stored : 0.0f;
    W[col * d + row] = value;
    raw_W[row * k + col] = value;
    raw_marginal += core_diag(col, old_width, full_update, alpha, kappa, r_max) *
                    static_cast<double>(value) * static_cast<double>(value);
  }
  for (long long col = 0; col < r_max; ++col) {
    float value = 0.0f;
    if (!full_update && active && col < old_width) {
      value = U[row * r_max + col];
    }
    W[(r_max + col) * d + row] = value;
    raw_W[row * k + r_max + col] = value;
    raw_marginal += core_diag(r_max + col, old_width, full_update, alpha, kappa, r_max) *
                    static_cast<double>(value) * static_cast<double>(value);
  }
  W[2 * r_max * d + row] = innovation;
  raw_W[row * k + 2 * r_max] = innovation;
  raw_marginal += kappa * static_cast<double>(innovation) * static_cast<double>(innovation);
  raw_D_out[row] = raw_D;
  raw_marginal_out[row] = raw_marginal;
  for (long long col = 0; col < r_max; ++col) {
    candidate_U[row * r_max + col] = 0.0f;
  }
  if (!isfinite(raw_marginal) || raw_marginal < -1.0e30) {
    set_first_error(fatal_estimator_status, 9);
  }
}

__global__ void form_signed_core_kernel(
    const float* W, double* B, double* gram, const int* info,
    const int* factor_width, const long long* observation_count,
    const long long* active_count, const int* fatal_selector_status,
    int* fatal_estimator_status, long long* operation_facts, long long d, long long r_max) {
  const long long k = 2 * r_max + 1;
  const long long pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= k * k) return;
  B[pair] = 0.0;
  gram[pair] = 0.0;
  if (info[0] != 0) {
    set_observe_failure(fatal_estimator_status, operation_facts, kObserveFailureStageQrOrEigensolver);
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long row = pair % k;
  const long long col = pair / k;
  const long long n = *observation_count;
  const double alpha = static_cast<double>(n) / (static_cast<double>(n) + 1.0);
  const double kappa = alpha / (static_cast<double>(n) + 1.0);
  double value = 0.0;
  for (long long inner = max(row, col); inner < k; ++inner) {
    value += static_cast<double>(W[inner * d + row]) *
             core_diag(inner, *factor_width, *active_count == d, alpha, kappa, r_max) *
             static_cast<double>(W[inner * d + col]);
  }
  B[pair] = value;
  gram[row * k + col] = value;
}

__global__ void project_core_kernel(
    const double* gram, const double* B, double* eigenvectors,
    double* eigenvalues, double* coefficients, double* meta, const int* info,
    const long long* active_count, const int* fatal_selector_status,
    int* fatal_estimator_status, long long* operation_facts, long long d, long long r_max,
    double eig_tol, double eig_abs_tol) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (info[1] != 0 || info[2] != 0) {
    set_observe_failure(fatal_estimator_status, operation_facts, kObserveFailureStageQrOrEigensolver);
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long k = 2 * r_max + 1;
  const bool full_update = *active_count == d;
  for (long long index = 0; index < k * r_max; ++index) coefficients[index] = 0.0;
  for (int index = 0; index < 32; ++index) meta[index] = 0.0;
  double max_abs = 0.0;
  for (long long row = 0; row < k; ++row) {
    max_abs = fmax(max_abs, fabs(eigenvalues[row]));
    for (long long col = 0; col < k; ++col) {
      eigenvectors[row * k + col] = B[col * k + row];
    }
  }
  for (long long left = 0; left < k; ++left) {
    long long best = left;
    for (long long right = left + 1; right < k; ++right) {
      if (eigenvalues[right] > eigenvalues[best]) {
        best = right;
      }
    }
    if (best != left) {
      const double eig = eigenvalues[left];
      eigenvalues[left] = eigenvalues[best];
      eigenvalues[best] = eig;
      for (long long row = 0; row < k; ++row) {
        const double vec = eigenvectors[row * k + left];
        eigenvectors[row * k + left] = eigenvectors[row * k + best];
        eigenvectors[row * k + best] = vec;
      }
    }
  }

  // Fix the sign of every eigenvector from its largest component.
  for (long long col = 0; col < k; ++col) {
    long long pivot = 0;
    double pivot_abs = 0.0;
    for (long long row = 0; row < k; ++row) {
      const double magnitude = fabs(eigenvectors[row * k + col]);
      if (magnitude > pivot_abs) {
        pivot = row;
        pivot_abs = magnitude;
      }
    }
    if (eigenvectors[pivot * k + col] < 0.0) {
      for (long long row = 0; row < k; ++row) {
        eigenvectors[row * k + col] = -eigenvectors[row * k + col];
      }
    }
  }

  const double lambda_max = fmax(eigenvalues[0], 0.0);
  const double full_negative_tol = fmax(eig_abs_tol, 64.0 * kFp64Eps * fmax(max_abs, 1.0));
  long long positive_rank = 0;
  long long negative_signed = 0;
  long long negative_roundoff = 0;
  long long threshold_discard = 0;
  long long qualifying_positive = 0;
  long long tie_drop = 0;
  for (long long col = 0; col < k; ++col) {
    const double value = eigenvalues[col];
    if (!isfinite(value)) {
      set_observe_failure(fatal_estimator_status, operation_facts, kObserveFailureStagePositiveCore);
      return;
    }
    if (value > 0.0) {
      positive_rank += 1;
      const bool qualifies = value > eig_abs_tol && value > eig_tol * lambda_max;
      if (!qualifies) {
        threshold_discard += 1;
        continue;
      }
      qualifying_positive += 1;
    } else if (value < 0.0) {
      if (full_update) {
        if (value < -full_negative_tol) {
          *fatal_estimator_status = 8;
          return;
        }
        negative_roundoff += 1;
      } else {
        negative_signed += 1;
      }
    }
  }
  long long retained = qualifying_positive < r_max ? qualifying_positive : r_max;
  long long rank_discard = qualifying_positive - retained;
  if (qualifying_positive > r_max && r_max > 0) {
    const double boundary = eigenvalues[r_max - 1];
    const double next = eigenvalues[r_max];
    const bool tied =
        fabs(boundary - next) <= eig_abs_tol + eig_tol * fmax(fabs(boundary), fabs(next));
    if (tied) {
      long long group_start = r_max - 1;
      while (group_start > 0) {
        const double lhs = eigenvalues[group_start - 1];
        const double rhs = eigenvalues[group_start];
        const bool same_group =
            fabs(lhs - rhs) <= eig_abs_tol + eig_tol * fmax(fabs(lhs), fabs(rhs));
        if (!same_group) {
          break;
        }
        group_start -= 1;
      }
      long long group_end = r_max;
      while (group_end + 1 < qualifying_positive) {
        const double lhs = eigenvalues[group_end];
        const double rhs = eigenvalues[group_end + 1];
        const bool same_group =
            fabs(lhs - rhs) <= eig_abs_tol + eig_tol * fmax(fabs(lhs), fabs(rhs));
        if (!same_group) {
          break;
        }
        group_end += 1;
      }
      tie_drop = group_end - group_start + 1;
      retained = group_start;
      rank_discard = qualifying_positive - retained;
    }
  }
  long long out_col = 0;
  for (long long eig_col = 0; eig_col < k && out_col < retained; ++eig_col) {
    const double value = eigenvalues[eig_col];
    const bool qualifies = value > eig_abs_tol && value > eig_tol * lambda_max;
    if (!qualifies) {
      continue;
    }
    const double scale = sqrt(value);
    for (long long row = 0; row < k; ++row) {
      coefficients[row * r_max + out_col] =
          static_cast<double>(__double2float_rn(eigenvectors[row * k + eig_col] * scale));
    }
    out_col += 1;
  }
  meta[kMetaEffectiveRank] = static_cast<double>(retained);
  meta[kMetaPositiveRank] = static_cast<double>(positive_rank);
  meta[kMetaNegativeSignedLast] = static_cast<double>(negative_signed);
  meta[kMetaNegativeRoundoffLast] = static_cast<double>(negative_roundoff);
  meta[kMetaThresholdDiscardLast] = static_cast<double>(threshold_discard);
  meta[kMetaRankDiscardLast] = static_cast<double>(rank_discard);
  meta[kMetaTieDropLast] = static_cast<double>(tie_drop);
  meta[kMetaRetainedBeforePostCast] = static_cast<double>(retained);
}

__global__ void validate_core_products_kernel(
    const double* gram, const double* solver_eigenvectors, double* products,
    int* fatal_estimator_status, long long* operation_facts, long long k) {
  if (*fatal_estimator_status != 0) {
    return;
  }
  // Validate the diagonal and offdiag(V^T B V) products in parallel.
  const long long pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= k * k) {
    return;
  }
  const long long row = pair / k;
  const long long col = pair - row * k;
  double value = 0.0;
  if (row == col) {
    for (long long inner = 0; inner < k; ++inner) {
      value += solver_eigenvectors[row * k + inner] * solver_eigenvectors[col * k + inner];
    }
    value = fabs(value - 1.0);
  } else {
    for (long long left = 0; left < k; ++left) {
      for (long long right = 0; right < k; ++right) {
        value += solver_eigenvectors[row * k + left] * gram[left * k + right] *
                 solver_eigenvectors[col * k + right];
      }
    }
    value *= value;
  }
  if (!isfinite(value)) {
    set_observe_failure(fatal_estimator_status, operation_facts, kObserveFailureStageResidual);
    return;
  }
  products[pair] = value;
}

__global__ void finalise_core_validation_kernel(
    const double* products, const double* eigenvalues, int* fatal_estimator_status,
    long long* operation_facts, long long k) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || *fatal_estimator_status != 0) {
    return;
  }
  double max_abs = 0.0;
  for (long long index = 0; index < k; ++index) {
    max_abs = fmax(max_abs, fabs(eigenvalues[index]));
  }
  double orthogonality_error = 0.0;
  double diagonalisation_error_sq = 0.0;
  for (long long row = 0; row < k; ++row) {
    for (long long col = 0; col < k; ++col) {
      const double value = products[row * k + col];
      if (row == col) {
        orthogonality_error = fmax(orthogonality_error, value);
      } else {
        // The product kernel stores the squared off-diagonal residual.
        diagonalisation_error_sq += value;
      }
    }
  }
  const double diagonalisation_error = sqrt(fmax(diagonalisation_error_sq, 0.0));
  const double orthogonality_tol = 256.0 * kFp32Eps * fmax(max_abs, 1.0);
  const double diagonalisation_tol = 1.0e-10 * fmax(max_abs, 1.0);
  if (!isfinite(max_abs) || !isfinite(orthogonality_error) ||
      !isfinite(diagonalisation_error) || orthogonality_error > orthogonality_tol ||
      diagonalisation_error > diagonalisation_tol) {
    set_observe_failure(fatal_estimator_status, operation_facts, kObserveFailureStageResidual);
  }
}

__global__ void form_projected_candidate_kernel(
    const float* Q, const double* raw_marginal, float* candidate_U, float* candidate_D,
    double* coefficients, double* meta, const int* fatal_selector_status,
    int* fatal_estimator_status, long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= d) {
    return;
  }
  const long long k = 2 * r_max + 1;
  const long long retained = static_cast<long long>(meta[kMetaEffectiveRank]);
  if (retained == 0) {
    const double raw_marginal_value = raw_marginal[row];
    if (!isfinite(raw_marginal_value)) {
      set_first_error(fatal_estimator_status, 9);
      return;
    }
    candidate_D[row] = static_cast<float>(fmax(raw_marginal_value, 0.0));
    return;
  }
  double factor_mass_row = 0.0;
  for (long long col = 0; col < r_max; ++col) {
    double value = 0.0;
    if (col < retained) {
      for (long long basis = 0; basis < k; ++basis) {
        value += static_cast<double>(Q[basis * d + row]) * coefficients[basis * r_max + col];
      }
    }
    const float cast_value = static_cast<float>(value);
    candidate_U[row * r_max + col] = col < retained ? cast_value : 0.0f;
    factor_mass_row += static_cast<double>(candidate_U[row * r_max + col]) *
                       static_cast<double>(candidate_U[row * r_max + col]);
  }
  const double raw_marginal_value = raw_marginal[row];
  const double remainder = raw_marginal_value - factor_mass_row;
  if (!isfinite(raw_marginal_value) || !isfinite(factor_mass_row) || !isfinite(remainder)) {
    set_first_error(fatal_estimator_status, 9);
    return;
  }
  // Row metadata is reduced in ascending row order by the finaliser.
  const double final_D = fmax(remainder, 0.0);
  candidate_D[row] = static_cast<float>(final_D);
  const double committed = final_D + factor_mass_row;
}

__global__ void compact_post_cast_candidate_kernel(
    const float* candidate_U, unsigned char* post_cast_nonzero, double* meta,
    const int* fatal_selector_status,
    int* fatal_estimator_status, long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long retained = static_cast<long long>(meta[kMetaRetainedBeforePostCast]);
  const long long col = blockIdx.x;
  if (col >= r_max) {
    return;
  }
  __shared__ int flags[kThreads];
  int nonzero = 0;
  if (col < retained) {
    for (long long row = threadIdx.x; row < d; row += blockDim.x) {
      nonzero = nonzero || candidate_U[row * r_max + col] != 0.0f;
    }
  }
  flags[threadIdx.x] = nonzero;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      flags[threadIdx.x] = flags[threadIdx.x] || flags[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    post_cast_nonzero[col] = col < retained && flags[0] ? 1 : 0;
  }
}

__global__ void copy_compacted_candidate_kernel(
    float* candidate_U, const unsigned char* post_cast_nonzero,
    double* meta, const int* fatal_selector_status,
    int* fatal_estimator_status, long long d, long long r_max) {
  if (blockIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long retained = static_cast<long long>(meta[kMetaRetainedBeforePostCast]);
  if (retained == 0) {
    if (threadIdx.x == 0) {
      meta[kMetaEffectiveRank] = 0.0;
      meta[kMetaPostCastZeroLast] = 0.0;
    }
    return;
  }
  long long write_col = 0;
  for (long long src_col = 0; src_col < retained; ++src_col) {
    const bool keep = post_cast_nonzero[src_col] != 0;
    if (keep) {
      if (write_col != src_col) {
        for (long long row = threadIdx.x; row < d; row += blockDim.x) {
          candidate_U[row * r_max + write_col] = candidate_U[row * r_max + src_col];
        }
      }
      write_col += 1;
      __syncthreads();
    }
  }
  for (long long col = write_col; col < r_max; ++col) {
    for (long long row = threadIdx.x; row < d; row += blockDim.x) {
      candidate_U[row * r_max + col] = 0.0f;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    meta[kMetaEffectiveRank] = static_cast<double>(write_col);
    meta[kMetaPostCastZeroLast] = static_cast<double>(retained - write_col);
  }
}

__device__ bool residual_item_enabled(
    long long item, long long raw_inactive_base, long long candidate_active_base,
    long long candidate_inactive_base, long long cross_active_base,
    long long cross_inactive_base, long long scalar_base, long long candidate_width,
    bool full_update) {
  if (full_update &&
      ((item >= raw_inactive_base && item < candidate_active_base) ||
       (item >= candidate_inactive_base && item < cross_active_base) ||
       (item >= cross_inactive_base && item < scalar_base) ||
       (item >= scalar_base && item - scalar_base >= 4))) {
    return false;
  }
  return !(candidate_width == 0 && item >= candidate_active_base && item < scalar_base);
}

__device__ double residual_item_row_value(
    long long item, long long row, bool active, const float* raw_W, const double* raw_D,
    const double* raw_marginal, const float* candidate_U, const float* candidate_D,
    long long k, long long r_max, long long raw_inactive_base, long long candidate_active_base,
    long long candidate_inactive_base, long long cross_active_base, long long cross_inactive_base,
    long long scalar_base, int old_width, bool full_update, double alpha, double kappa,
    long long candidate_width, int* fatal_estimator_status) {
  if (item < raw_inactive_base) {
    if (!active) return 0.0;
    const long long offset = item;
    const long long left = offset / k;
    const long long right = offset - left * k;
    return static_cast<double>(raw_W[row * k + left]) * static_cast<double>(raw_W[row * k + right]);
  }
  if (item < candidate_active_base) {
    if (active) return 0.0;
    const long long offset = item - raw_inactive_base;
    const long long left = offset / k;
    const long long right = offset - left * k;
    return static_cast<double>(raw_W[row * k + left]) * static_cast<double>(raw_W[row * k + right]);
  }
  if (item < candidate_inactive_base) {
    if (!active) return 0.0;
    const long long offset = item - candidate_active_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(candidate_U[row * r_max + left]) * static_cast<double>(candidate_U[row * r_max + right]);
  }
  if (item < cross_active_base) {
    if (active) return 0.0;
    const long long offset = item - candidate_inactive_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(candidate_U[row * r_max + left]) * static_cast<double>(candidate_U[row * r_max + right]);
  }
  if (item < cross_inactive_base) {
    if (!active) return 0.0;
    const long long offset = item - cross_active_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(raw_W[row * k + left]) * static_cast<double>(candidate_U[row * r_max + right]);
  }
  if (item < scalar_base) {
    if (active) return 0.0;
    const long long offset = item - cross_inactive_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(raw_W[row * k + left]) * static_cast<double>(candidate_U[row * r_max + right]);
  }
  const long long offset = item - scalar_base;
  const bool want_active = offset < 4;
  if (active != want_active) return 0.0;
  const double raw_q = raw_lowrank_diagonal_value(raw_W + row * k, old_width, full_update, alpha, kappa, r_max);
  double candidate_q = 0.0;
  for (long long col = 0; col < candidate_width; ++col) {
    const double value = static_cast<double>(candidate_U[row * r_max + col]);
    candidate_q += value * value;
  }
  const double raw_d = raw_D[row];
  const double d_diff = raw_d - static_cast<double>(candidate_D[row]);
  if (!isfinite(raw_marginal[row])) set_first_error(fatal_estimator_status, 9);
  if (offset == kScalarRawDiagSqActive || offset == kScalarRawDiagSqInactive) return raw_d * raw_d;
  if (offset == kScalarRawDiagRawLowrankActive || offset == kScalarRawDiagRawLowrankInactive) return raw_d * raw_q;
  if (offset == kScalarDiagDiffSqActive || offset == kScalarDiagDiffSqInactive) return d_diff * d_diff;
  return d_diff * (raw_q - candidate_q);
}

__device__ void write_residual_item(
    long long item, double value, long long raw_inactive_base, long long candidate_active_base,
    long long candidate_inactive_base, long long cross_active_base, long long cross_inactive_base,
    long long scalar_base,
    double* raw_gram_active, double* raw_gram_inactive,
  double* candidate_gram_active, double* candidate_gram_inactive, double* cross_gram_active,
  double* cross_gram_inactive, double* block_scalars) {
  if (item < raw_inactive_base) {
    raw_gram_active[item] = value;
  } else if (item < candidate_active_base) {
    raw_gram_inactive[item - raw_inactive_base] = value;
  } else if (item < candidate_inactive_base) {
    candidate_gram_active[item - candidate_active_base] = value;
  } else if (item < cross_active_base) candidate_gram_inactive[item - candidate_inactive_base] = value;
  else if (item < cross_inactive_base) cross_gram_active[item - cross_active_base] = value;
  else if (item < scalar_base) cross_gram_inactive[item - cross_inactive_base] = value;
  else block_scalars[item - scalar_base] = value;
}

__device__ void write_symmetric_residual_item(
    long long item, double value, long long base, long long dimension, double* matrix) {
  const long long offset = item - base;
  const long long left = offset / dimension;
  const long long right = offset - left * dimension;
  if (left > right) return;
  matrix[left * dimension + right] = value;
  if (left != right) matrix[right * dimension + left] = value;
}

__global__ void transpose_observation_factors_kernel(
    const float* raw_W, const float* candidate_U, float* raw_W_transposed,
    float* candidate_U_transposed, long long d, long long k, long long r) {
  const long long row = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= d) return;
  for (long long col = 0; col < k; ++col) raw_W_transposed[col * d + row] = raw_W[row * k + col];
  for (long long col = 0; col < r; ++col) candidate_U_transposed[col * d + row] = candidate_U[row * r + col];
}

__device__ double transposed_matrix_item_value(
    long long item, long long row, bool active, const float* raw_W_transposed,
    const float* candidate_U_transposed, long long d, long long k, long long r_max,
    long long raw_inactive_base, long long candidate_active_base,
    long long candidate_inactive_base, long long cross_active_base,
    long long cross_inactive_base) {
  if (item < raw_inactive_base) {
    if (!active) return 0.0;
    const long long left = item / k;
    const long long right = item - left * k;
    return static_cast<double>(raw_W_transposed[left * d + row]) *
        raw_W_transposed[right * d + row];
  }
  if (item < candidate_active_base) {
    if (active) return 0.0;
    const long long offset = item - raw_inactive_base;
    const long long left = offset / k;
    const long long right = offset - left * k;
    return static_cast<double>(raw_W_transposed[left * d + row]) *
        raw_W_transposed[right * d + row];
  }
  if (item < candidate_inactive_base) {
    if (!active) return 0.0;
    const long long offset = item - candidate_active_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(candidate_U_transposed[left * d + row]) *
        candidate_U_transposed[right * d + row];
  }
  if (item < cross_active_base) {
    if (active) return 0.0;
    const long long offset = item - candidate_inactive_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(candidate_U_transposed[left * d + row]) *
        candidate_U_transposed[right * d + row];
  }
  if (item < cross_inactive_base) {
    if (!active) return 0.0;
    const long long offset = item - cross_active_base;
    const long long left = offset / r_max;
    const long long right = offset - left * r_max;
    return static_cast<double>(raw_W_transposed[left * d + row]) *
        candidate_U_transposed[right * d + row];
  }
  const long long offset = item - cross_inactive_base;
  if (active) return 0.0;
  const long long left = offset / r_max;
  const long long right = offset - left * r_max;
  return static_cast<double>(raw_W_transposed[left * d + row]) *
      candidate_U_transposed[right * d + row];
}

__global__ void block_residual_reduction_kernel(
    const float* __restrict__ raw_W, const double* __restrict__ raw_D,
    const double* __restrict__ raw_marginal, const float* __restrict__ candidate_U,
    const float* __restrict__ candidate_D, const unsigned char* __restrict__ active_membership,
    const float* __restrict__ raw_W_transposed, const float* __restrict__ candidate_U_transposed,
    const long long* __restrict__ active_count, const int* __restrict__ factor_width,
    const long long* __restrict__ observation_count, const int* __restrict__ fatal_selector_status,
    int* __restrict__ fatal_estimator_status, double* __restrict__ raw_gram_active,
    double* __restrict__ raw_gram_inactive, double* __restrict__ candidate_gram_active,
    double* __restrict__ candidate_gram_inactive, double* __restrict__ cross_gram_active,
    double* __restrict__ cross_gram_inactive, double* __restrict__ block_scalars,
    const double* __restrict__ meta, long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long k = 2 * r_max + 1;
  const long long raw_matrix_size = k * k;
  const long long candidate_matrix_size = r_max * r_max;
  const long long cross_matrix_size = k * r_max;
  const long long raw_inactive_base = raw_matrix_size;
  const long long candidate_active_base = raw_inactive_base + raw_matrix_size;
  const long long candidate_inactive_base = candidate_active_base + candidate_matrix_size;
  const long long cross_active_base = candidate_inactive_base + candidate_matrix_size;
  const long long cross_inactive_base = cross_active_base + cross_matrix_size;
  const long long scalar_base = cross_inactive_base + cross_matrix_size;
  const long long total = scalar_base + 8;
  const long long item = static_cast<long long>(blockIdx.x);
  if (item >= total) return;
  long long symmetric_base = -1;
  long long symmetric_dimension = 0;
  double* symmetric_matrix = nullptr;
  if (item < raw_inactive_base) {
    symmetric_base = 0;
    symmetric_dimension = k;
    symmetric_matrix = raw_gram_active;
  } else if (item < candidate_active_base) {
    symmetric_base = raw_inactive_base;
    symmetric_dimension = k;
    symmetric_matrix = raw_gram_inactive;
  } else if (item < candidate_inactive_base) {
    symmetric_base = candidate_active_base;
    symmetric_dimension = r_max;
    symmetric_matrix = candidate_gram_active;
  } else if (item < cross_active_base) {
    symmetric_base = candidate_inactive_base;
    symmetric_dimension = r_max;
    symmetric_matrix = candidate_gram_inactive;
  }
  if (symmetric_base >= 0) {
    const long long offset = item - symmetric_base;
    const long long left = offset / symmetric_dimension;
    const long long right = offset - left * symmetric_dimension;
    if (left > right) return;
  }
  const long long n_A = *active_count;
  const long long n_minus = *observation_count;
  const long long n_plus = n_minus + 1;
  const double alpha = n_minus == 0 ? 0.0 : static_cast<double>(n_minus) / static_cast<double>(n_plus);
  const double kappa = n_minus == 0 ? 0.0 : static_cast<double>(n_minus) /
      (static_cast<double>(n_plus) * static_cast<double>(n_plus));
  const int old_width = *factor_width;
  const long long candidate_width = static_cast<long long>(meta[kMetaEffectiveRank]);
  const bool full_update = n_A == d;
  if (candidate_width == 0 && item >= candidate_active_base && item < scalar_base) {
    if (threadIdx.x == 0) {
      if (symmetric_base >= 0) {
        write_symmetric_residual_item(item, 0.0, symmetric_base, symmetric_dimension,
            symmetric_matrix);
      } else {
        write_residual_item(item, 0.0, raw_inactive_base, candidate_active_base,
            candidate_inactive_base, cross_active_base, cross_inactive_base, scalar_base,
            raw_gram_active, raw_gram_inactive, candidate_gram_active,
            candidate_gram_inactive, cross_gram_active, cross_gram_inactive, block_scalars);
      }
    }
    return;
  }
  const bool enabled = residual_item_enabled(
      item, raw_inactive_base, candidate_active_base, candidate_inactive_base,
      cross_active_base, cross_inactive_base, scalar_base, candidate_width, full_update);
  if (!enabled) {
    if (threadIdx.x == 0) {
      if (symmetric_base >= 0) {
        write_symmetric_residual_item(item, 0.0, symmetric_base, symmetric_dimension,
            symmetric_matrix);
      } else {
        write_residual_item(item, 0.0, raw_inactive_base, candidate_active_base,
            candidate_inactive_base, cross_active_base, cross_inactive_base, scalar_base,
            raw_gram_active, raw_gram_inactive, candidate_gram_active,
            candidate_gram_inactive, cross_gram_active, cross_gram_inactive, block_scalars);
      }
    }
    return;
  }
  __shared__ double partial[kResidualThreads];
  double sum = 0.0;
  for (long long row = threadIdx.x; row < d; row += blockDim.x) {
    const bool row_active = full_update || active_membership[row] != 0;
    if (item < scalar_base) {
      sum += transposed_matrix_item_value(
          item, row, row_active, raw_W_transposed, candidate_U_transposed, d, k, r_max,
          raw_inactive_base, candidate_active_base, candidate_inactive_base,
          cross_active_base, cross_inactive_base);
    } else {
      sum += residual_item_row_value(
          item, row, row_active, raw_W, raw_D, raw_marginal, candidate_U, candidate_D,
          k, r_max, raw_inactive_base, candidate_active_base, candidate_inactive_base,
          cross_active_base, cross_inactive_base, scalar_base, old_width, full_update,
          alpha, kappa, candidate_width, fatal_estimator_status);
    }
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (symmetric_base >= 0) {
      write_symmetric_residual_item(item, partial[0], symmetric_base, symmetric_dimension,
          symmetric_matrix);
    } else {
      write_residual_item(item, partial[0], raw_inactive_base, candidate_active_base,
          candidate_inactive_base, cross_active_base, cross_inactive_base, scalar_base,
          raw_gram_active, raw_gram_inactive, candidate_gram_active,
          candidate_gram_inactive, cross_gram_active, cross_gram_inactive, block_scalars);
    }
  }
}

__global__ void finalise_block_residual_kernel(
    double* meta, const double* raw_gram_active, const double* raw_gram_inactive,
    const double* candidate_gram_active, const double* candidate_gram_inactive,
    const double* cross_gram_active, const double* cross_gram_inactive,
    const double* block_scalars, const float* candidate_D, const float* candidate_U,
    const unsigned char* active_membership, const int* factor_width,
    const long long* observation_count, const long long* active_count,
    const int* fatal_selector_status, int* fatal_estimator_status, long long d,
    long long r_max, double residual_abs_tol, const double* row_partials,
    long long row_partial_count, long long row_partial_stride) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long n_A = *active_count;
  const long long n_minus = *observation_count;
  const long long n_plus = n_minus + 1;
  const double alpha = n_minus == 0 ? 0.0 : static_cast<double>(n_minus) / static_cast<double>(n_plus);
  const double kappa =
      n_minus == 0 ? 0.0
                   : static_cast<double>(n_minus) /
                         (static_cast<double>(n_plus) * static_cast<double>(n_plus));
  const int old_width = *factor_width;
  const bool full_update = n_A == d;
  const long long candidate_width = static_cast<long long>(meta[kMetaEffectiveRank]);
  const double raw_aa_lowrank_sq = raw_lowrank_fro_sq(
                               raw_gram_active, old_width, full_update, alpha, kappa, r_max);
  const double raw_ss_lowrank_sq = raw_lowrank_fro_sq(
                               raw_gram_inactive, old_width, full_update, alpha, kappa, r_max);
  const double raw_as_lowrank_sq = cross_block_raw_fro_sq(
      raw_gram_active, raw_gram_inactive, old_width, full_update, alpha, kappa, r_max);
  const double raw_as_sq = raw_as_lowrank_sq;
  double candidate_aa_sq = candidate_lowrank_fro_sq(candidate_gram_active, r_max);
  double candidate_ss_sq = candidate_lowrank_fro_sq(candidate_gram_inactive, r_max);
  double candidate_as_sq = cross_block_candidate_fro_sq(
      candidate_gram_active, candidate_gram_inactive, r_max);
  const double raw_aa_sq = raw_aa_lowrank_sq +
                           2.0 * block_scalars[kScalarRawDiagRawLowrankActive] +
                           block_scalars[kScalarRawDiagSqActive];
  const double raw_ss_sq = raw_ss_lowrank_sq +
                           2.0 * block_scalars[kScalarRawDiagRawLowrankInactive] +
                           block_scalars[kScalarRawDiagSqInactive];
  const double aa_lowrank_residual_sq =
      raw_aa_lowrank_sq + candidate_aa_sq -
      2.0 * raw_candidate_cross_fro(
                cross_gram_active, old_width, full_update, alpha, kappa, r_max);
  const double ss_lowrank_residual_sq =
      raw_ss_lowrank_sq + candidate_ss_sq -
      2.0 * raw_candidate_cross_fro(
                cross_gram_inactive, old_width, full_update, alpha, kappa, r_max);
  const double as_residual_sq =
      raw_as_lowrank_sq + candidate_as_sq -
      2.0 * cross_block_raw_candidate_fro(
                cross_gram_active, cross_gram_inactive, old_width, full_update, alpha, kappa,
                r_max);
  const double aa_residual_sq = aa_lowrank_residual_sq +
                                2.0 * block_scalars[kScalarDiagDiffLowrankDiffActive] +
                                block_scalars[kScalarDiagDiffSqActive];
  const double ss_residual_sq = ss_lowrank_residual_sq +
                                2.0 * block_scalars[kScalarDiagDiffLowrankDiffInactive] +
                                block_scalars[kScalarDiagDiffSqInactive];
  const double candidate_aa_sq_unclamped = raw_aa_sq + aa_residual_sq;
  const double candidate_as_sq_unclamped = raw_as_sq + as_residual_sq;
  const double candidate_ss_sq_unclamped = raw_ss_sq + ss_residual_sq;
  // The fixed trace identities are sums of scalar terms. Use the absolute
  // scalar terms as the FP64 roundoff scale, before any negative clamp.
  const double raw_aa_abs_sum =
      raw_lowrank_fro_abs_sum(raw_gram_active, old_width, full_update, alpha, kappa, r_max);
  const double raw_ss_abs_sum =
      raw_lowrank_fro_abs_sum(raw_gram_inactive, old_width, full_update, alpha, kappa, r_max);
  const double raw_as_abs_sum = cross_block_raw_fro_abs_sum(
      raw_gram_active, raw_gram_inactive, old_width, full_update, alpha, kappa, r_max);
  const double raw_aa_addends = raw_aa_abs_sum +
      fabs(2.0 * block_scalars[kScalarRawDiagRawLowrankActive]) +
      fabs(block_scalars[kScalarRawDiagSqActive]);
  const double raw_ss_addends = raw_ss_abs_sum +
      fabs(2.0 * block_scalars[kScalarRawDiagRawLowrankInactive]) +
      fabs(block_scalars[kScalarRawDiagSqInactive]);
  const double raw_as_addends = raw_as_abs_sum;
  const double candidate_aa_abs_sum = candidate_lowrank_fro_abs_sum(candidate_gram_active, r_max);
  const double candidate_ss_abs_sum = candidate_lowrank_fro_abs_sum(candidate_gram_inactive, r_max);
  double candidate_aa_addends = candidate_aa_abs_sum;
  double candidate_as_addends = 0.0;
  double candidate_ss_addends = candidate_ss_abs_sum;
  if (row_partials != nullptr) {
    for (long long block = 0; block < row_partial_count; ++block) {
      const double* partial = row_partials + block * row_partial_stride;
      candidate_aa_sq += partial[0];
      candidate_ss_sq += partial[1];
      candidate_aa_addends += partial[2];
      candidate_ss_addends += partial[3];
    }
  } else {
    for (long long row = 0; row < d; ++row) {
      const double diagonal = static_cast<double>(candidate_D[row]);
      double lowrank_diagonal = 0.0;
      for (long long col = 0; col < candidate_width; ++col) {
        const double value = static_cast<double>(candidate_U[row * r_max + col]);
        lowrank_diagonal += value * value;
      }
      const bool active = full_update || active_membership[row] != 0;
      candidate_aa_sq += active
                             ? 2.0 * diagonal * lowrank_diagonal + diagonal * diagonal
                             : 0.0;
      candidate_ss_sq += !active
                             ? 2.0 * diagonal * lowrank_diagonal + diagonal * diagonal
                             : 0.0;
      if (active) {
        candidate_aa_addends += fabs(2.0 * diagonal * lowrank_diagonal) + fabs(diagonal * diagonal);
      } else {
        candidate_ss_addends += fabs(2.0 * diagonal * lowrank_diagonal) + fabs(diagonal * diagonal);
      }
    }
  }
  for (long long row = 0; row < r_max; ++row) {
    for (long long col = 0; col < r_max; ++col) {
      candidate_as_addends += fabs(candidate_gram_active[row * r_max + col] *
                                   candidate_gram_inactive[row * r_max + col]);
    }
  }
  const double raw_aa_allowance = 32.0 * kFp64Eps * (raw_aa_addends + 1.0);
  const double raw_as_allowance = 32.0 * kFp64Eps * (raw_as_addends + 1.0);
  const double raw_ss_allowance = 32.0 * kFp64Eps * (raw_ss_addends + 1.0);
  const double candidate_aa_allowance = 32.0 * kFp64Eps * (candidate_aa_addends + 1.0);
  const double candidate_as_allowance = 32.0 * kFp64Eps * (candidate_as_addends + 1.0);
  const double candidate_ss_allowance = 32.0 * kFp64Eps * (candidate_ss_addends + 1.0);
  const double residual_aa_addends =
      raw_aa_abs_sum +
      candidate_aa_abs_sum +
      2.0 * raw_candidate_cross_fro_abs_sum(
                cross_gram_active, old_width, full_update, alpha, kappa, r_max) +
      fabs(2.0 * block_scalars[kScalarDiagDiffLowrankDiffActive]) +
      fabs(block_scalars[kScalarDiagDiffSqActive]);
  const double residual_as_addends =
      raw_as_abs_sum +
      candidate_as_addends +
      2.0 * cross_block_raw_candidate_fro_abs_sum(
                cross_gram_active, cross_gram_inactive, old_width, full_update, alpha, kappa,
                r_max);
  const double residual_ss_addends =
      raw_ss_abs_sum +
      candidate_ss_abs_sum +
      2.0 * raw_candidate_cross_fro_abs_sum(
                cross_gram_inactive, old_width, full_update, alpha, kappa, r_max) +
      fabs(2.0 * block_scalars[kScalarDiagDiffLowrankDiffInactive]) +
      fabs(block_scalars[kScalarDiagDiffSqInactive]);
  const double residual_aa_allowance = residual_abs_tol * residual_abs_tol +
      32.0 * kFp64Eps * (raw_aa_sq + candidate_aa_sq + 1.0);
  const double residual_as_allowance =
      residual_abs_tol * residual_abs_tol +
      32.0 * kFp64Eps * (raw_as_sq + candidate_as_sq + 1.0);
  const double residual_ss_allowance =
      residual_abs_tol * residual_abs_tol +
      32.0 * kFp64Eps * (raw_ss_sq + candidate_ss_sq + 1.0);
  if (!isfinite(residual_abs_tol) || residual_abs_tol < 0.0 ||
      !isfinite(raw_aa_sq) || !isfinite(raw_as_sq) || !isfinite(raw_ss_sq) ||
      !isfinite(candidate_aa_sq) || !isfinite(candidate_as_sq) || !isfinite(candidate_ss_sq) ||
      !isfinite(aa_residual_sq) || !isfinite(as_residual_sq) || !isfinite(ss_residual_sq) ||
      !isfinite(residual_aa_addends) || !isfinite(residual_as_addends) ||
      !isfinite(residual_ss_addends) ||
      !isfinite(raw_aa_addends) || !isfinite(raw_as_addends) || !isfinite(raw_ss_addends) ||
      !isfinite(candidate_aa_addends) || !isfinite(candidate_as_addends) ||
      !isfinite(candidate_ss_addends) || !isfinite(residual_aa_allowance) ||
      !isfinite(residual_as_allowance) || !isfinite(residual_ss_allowance) ||
      raw_aa_sq < -raw_aa_allowance || raw_as_sq < -raw_as_allowance ||
      raw_ss_sq < -raw_ss_allowance || candidate_aa_sq < -candidate_aa_allowance ||
      candidate_as_sq < -candidate_as_allowance ||
      candidate_ss_sq < -candidate_ss_allowance ||
      aa_residual_sq < -residual_aa_allowance || as_residual_sq < -residual_as_allowance ||
      ss_residual_sq < -residual_ss_allowance ||
      candidate_aa_sq < -candidate_aa_allowance || candidate_as_sq < -candidate_as_allowance ||
      candidate_ss_sq < -candidate_ss_allowance) {
    set_first_error(fatal_estimator_status, 10);
    return;
  }
  meta[kMetaRawAAFro] = sqrt(fmax(raw_aa_sq, 0.0));
  meta[kMetaRawASFro] = sqrt(fmax(raw_as_lowrank_sq, 0.0));
  meta[kMetaRawSSFro] = sqrt(fmax(raw_ss_sq, 0.0));
  meta[kMetaAAResidualFro] = sqrt(fmax(aa_residual_sq, 0.0));
  meta[kMetaASResidualFro] = sqrt(fmax(as_residual_sq, 0.0));
  meta[kMetaSSResidualFro] = sqrt(fmax(ss_residual_sq, 0.0));
}

__global__ void validate_projected_candidate_kernel(
    const float* candidate_mu, const float* candidate_D, const float* candidate_U,
    const double* raw_marginal,
    const double* meta, const int* fatal_selector_status, int* fatal_estimator_status,
    long long* operation_facts, long long d, long long r_max, double d_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= d) {
    return;
  }
  const float diag = candidate_D[row];
  if (!finite_float(candidate_mu[row])) {
    record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateMean);
    set_first_error(fatal_estimator_status, 11);
    return;
  }
  if (!finite_float(diag) || diag < 0.0f || static_cast<double>(diag) > d_max ||
      !isfinite(meta[kMetaCommittedTrace])) {
    if (finite_float(diag) && diag >= 0.0f && static_cast<double>(diag) > d_max) {
      double factor_mass = 0.0;
      const long long retained = static_cast<long long>(meta[kMetaEffectiveRank]);
      for (long long col = 0; col < retained; ++col) {
        const double value = static_cast<double>(candidate_U[row * r_max + col]);
        factor_mass += value * value;
      }
      record_candidate_diagonal_failure(
          fatal_estimator_status, operation_facts, row, diag, raw_marginal[row], factor_mass);
    } else {
      record_observe_failure_stage(
          operation_facts,
          !finite_float(diag) ? kObserveFailureStageNonfiniteCandidateDiagonal
          : diag < 0.0f ? kObserveFailureStageNegativeCandidateDiagonal
          : kObserveFailureStageInvalidCandidateTrace);
      set_first_error(fatal_estimator_status, 11);
    }
    return;
  }
  const long long retained = static_cast<long long>(meta[kMetaEffectiveRank]);
  for (long long col = 0; col < retained; ++col) {
    if (!finite_float(candidate_U[row * r_max + col])) {
      record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateFactor);
      set_first_error(fatal_estimator_status, 11);
      return;
    }
  }
}

__global__ void commit_projected_candidate_kernel(
    float* mu, float* D, float* U, const float* candidate_mu, const float* candidate_D,
    const float* candidate_U, const double* meta, const int* fatal_selector_status,
    const int* fatal_estimator_status,
    long long d, long long r_max) {
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= d) {
    return;
  }
  const long long effective_rank = static_cast<long long>(meta[kMetaEffectiveRank]);
  mu[row] = candidate_mu[row];
  D[row] = candidate_D[row];
  for (long long col = 0; col < r_max; ++col) {
    U[row * r_max + col] =
        col < effective_rank ? candidate_U[row * r_max + col] : 0.0f;
  }
}

__global__ void validate_observation_history_commit_kernel(
    const long long* history_count, const long long* history_pending_index,
    const long long* history_epoch, const long long* history_sequence_base,
    const int* fatal_selector_status, int* fatal_estimator_status) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || *fatal_selector_status != 0 ||
      *fatal_estimator_status != 0) {
    return;
  }
  const long long pending = *history_pending_index;
  if (pending < 0 || pending != *history_count || *history_epoch < 0 ||
      *history_sequence_base < 0 || *history_sequence_base > LLONG_MAX - pending) {
    set_first_error(fatal_estimator_status, 14);
  }
}

__global__ void reserve_observation_history_kernel(
    long long* history_count, long long* history_pending_index,
    const int* fatal_selector_status, int* fatal_estimator_status,
    long long history_capacity) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || *fatal_selector_status != 0 ||
      *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *history_count;
  if (count < 0 || count >= history_capacity || *history_pending_index != -1) {
    set_first_error(fatal_estimator_status, 12);
    return;
  }
  *history_pending_index = count;
}

__global__ void reset_observation_history_kernel(
    long long* history_count, long long* history_pending_index, long long* history_epoch,
    long long* history_sequence_base, const int* fatal_selector_status,
    int* fatal_estimator_status, long long history_capacity) {
  if (threadIdx.x != 0 || blockIdx.x != 0 || *fatal_selector_status != 0 ||
      *fatal_estimator_status != 0) {
    return;
  }
  const long long count = *history_count;
  if (count < 0 || count > history_capacity || *history_pending_index != -1 ||
      *history_epoch < 0 || *history_sequence_base < 0) {
    set_first_error(fatal_estimator_status, 13);
    return;
  }
  *history_sequence_base += count;
  *history_count = 0;
  *history_pending_index = -1;
  *history_epoch += 1;
}

__global__ void finalise_candidate_metadata_rows_kernel(
    const double* raw_marginal, const float* candidate_mu, const float* candidate_D,
    const float* candidate_U,
    const unsigned char* active_membership, const long long* active_count,
    double* partials, const int* fatal_selector_status, int* fatal_estimator_status,
    long long* operation_facts, const double* meta, long long d, long long r_max,
    double d_max) {
  extern __shared__ double shared[];
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    return;
  }
  const long long row = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  const bool full_update = *active_count == d;
  const long long candidate_width = static_cast<long long>(meta[kMetaEffectiveRank]);
  if (candidate_width < 0 || candidate_width > r_max) {
    record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateMetadata);
    set_first_error(fatal_estimator_status, 11);
    return;
  }
  double raw_trace = 0.0;
  double committed_trace = 0.0;
  double diagonal_mass = 0.0;
  double factor_mass_total = 0.0;
  double projection_mass = 0.0;
  double projection_count = 0.0;
  double diagonal_min = CUDART_INF;
  double diagonal_max = -CUDART_INF;
  double raw_marginal_max = 0.0;
  double marginal_residual = 0.0;
  double candidate_active_sq = 0.0;
  double candidate_dormant_sq = 0.0;
  double candidate_active_addends = 0.0;
  double candidate_dormant_addends = 0.0;
  for (long long index = row; index < d; index += stride) {
    const float mean = candidate_mu[index];
    const float diagonal_value = candidate_D[index];
    const double raw_value = raw_marginal[index];
    double factor_mass = 0.0;
    for (long long column = 0; column < candidate_width; ++column) {
      const double value = static_cast<double>(candidate_U[index * r_max + column]);
      factor_mass += value * value;
    }
    if (!finite_float(mean)) {
      record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateMean);
      set_first_error(fatal_estimator_status, 11);
      return;
    }
    if (!finite_float(diagonal_value) || diagonal_value < 0.0f ||
        static_cast<double>(diagonal_value) > d_max) {
      if (finite_float(diagonal_value) && diagonal_value >= 0.0f &&
          static_cast<double>(diagonal_value) > d_max) {
        record_candidate_diagonal_failure(
            fatal_estimator_status, operation_facts, index, diagonal_value, raw_value, factor_mass);
      } else {
        record_observe_failure_stage(
            operation_facts,
            !finite_float(diagonal_value) ? kObserveFailureStageNonfiniteCandidateDiagonal
            : kObserveFailureStageNegativeCandidateDiagonal);
        set_first_error(fatal_estimator_status, 11);
      }
      return;
    }
    const double diagonal = static_cast<double>(diagonal_value);
    for (long long column = 0; column < candidate_width; ++column) {
      if (!finite_float(candidate_U[index * r_max + column])) {
        record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateFactor);
        set_first_error(fatal_estimator_status, 11);
        return;
      }
    }
    const double committed = diagonal + factor_mass;
    const double remainder = raw_value - factor_mass;
    const double candidate_square =
        2.0 * diagonal * factor_mass + diagonal * diagonal;
    const double candidate_addends =
        fabs(2.0 * diagonal * factor_mass) + fabs(diagonal * diagonal);
    raw_trace += raw_value;
    committed_trace += committed;
    diagonal_mass += diagonal;
    factor_mass_total += factor_mass;
    diagonal_min = fmin(diagonal_min, diagonal);
    diagonal_max = fmax(diagonal_max, diagonal);
    raw_marginal_max = fmax(raw_marginal_max, fabs(raw_value));
    marginal_residual = fmax(marginal_residual, fabs(raw_value - committed));
    if (remainder < 0.0) {
      projection_count += 1.0;
      projection_mass += -remainder;
    }
    const bool active = full_update || active_membership[index] != 0;
    if (active) {
      candidate_active_sq += candidate_square;
      candidate_active_addends += candidate_addends;
    } else {
      candidate_dormant_sq += candidate_square;
      candidate_dormant_addends += candidate_addends;
    }
  }
  double* raw_trace_values = shared;
  double* committed_trace_values = raw_trace_values + blockDim.x;
  double* diagonal_mass_values = committed_trace_values + blockDim.x;
  double* factor_mass_values = diagonal_mass_values + blockDim.x;
  double* projection_mass_values = factor_mass_values + blockDim.x;
  double* projection_count_values = projection_mass_values + blockDim.x;
  double* diagonal_min_values = projection_count_values + blockDim.x;
  double* diagonal_max_values = diagonal_min_values + blockDim.x;
  double* raw_marginal_max_values = diagonal_max_values + blockDim.x;
  double* marginal_residual_values = raw_marginal_max_values + blockDim.x;
  double* candidate_active_sq_values = marginal_residual_values + blockDim.x;
  double* candidate_dormant_sq_values = candidate_active_sq_values + blockDim.x;
  double* candidate_active_addend_values = candidate_dormant_sq_values + blockDim.x;
  double* candidate_dormant_addend_values = candidate_active_addend_values + blockDim.x;
  raw_trace_values[threadIdx.x] = raw_trace;
  committed_trace_values[threadIdx.x] = committed_trace;
  diagonal_mass_values[threadIdx.x] = diagonal_mass;
  factor_mass_values[threadIdx.x] = factor_mass_total;
  projection_mass_values[threadIdx.x] = projection_mass;
  projection_count_values[threadIdx.x] = projection_count;
  diagonal_min_values[threadIdx.x] = diagonal_min;
  diagonal_max_values[threadIdx.x] = diagonal_max;
  raw_marginal_max_values[threadIdx.x] = raw_marginal_max;
  marginal_residual_values[threadIdx.x] = marginal_residual;
  candidate_active_sq_values[threadIdx.x] = candidate_active_sq;
  candidate_dormant_sq_values[threadIdx.x] = candidate_dormant_sq;
  candidate_active_addend_values[threadIdx.x] = candidate_active_addends;
  candidate_dormant_addend_values[threadIdx.x] = candidate_dormant_addends;
  __syncthreads();
  for (int stride_value = blockDim.x >> 1; stride_value > 0; stride_value >>= 1) {
    if (threadIdx.x < stride_value) {
      raw_trace_values[threadIdx.x] += raw_trace_values[threadIdx.x + stride_value];
      committed_trace_values[threadIdx.x] += committed_trace_values[threadIdx.x + stride_value];
      diagonal_mass_values[threadIdx.x] += diagonal_mass_values[threadIdx.x + stride_value];
      factor_mass_values[threadIdx.x] += factor_mass_values[threadIdx.x + stride_value];
      projection_mass_values[threadIdx.x] += projection_mass_values[threadIdx.x + stride_value];
      projection_count_values[threadIdx.x] += projection_count_values[threadIdx.x + stride_value];
      diagonal_min_values[threadIdx.x] = fmin(
          diagonal_min_values[threadIdx.x], diagonal_min_values[threadIdx.x + stride_value]);
      diagonal_max_values[threadIdx.x] = fmax(
          diagonal_max_values[threadIdx.x], diagonal_max_values[threadIdx.x + stride_value]);
      raw_marginal_max_values[threadIdx.x] = fmax(
          raw_marginal_max_values[threadIdx.x], raw_marginal_max_values[threadIdx.x + stride_value]);
      marginal_residual_values[threadIdx.x] = fmax(
          marginal_residual_values[threadIdx.x], marginal_residual_values[threadIdx.x + stride_value]);
      candidate_active_sq_values[threadIdx.x] +=
          candidate_active_sq_values[threadIdx.x + stride_value];
      candidate_dormant_sq_values[threadIdx.x] +=
          candidate_dormant_sq_values[threadIdx.x + stride_value];
      candidate_active_addend_values[threadIdx.x] +=
          candidate_active_addend_values[threadIdx.x + stride_value];
      candidate_dormant_addend_values[threadIdx.x] +=
          candidate_dormant_addend_values[threadIdx.x + stride_value];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const long long offset = static_cast<long long>(blockIdx.x) * 14;
    partials[offset + 0] = raw_trace_values[0];
    partials[offset + 1] = committed_trace_values[0];
    partials[offset + 2] = diagonal_mass_values[0];
    partials[offset + 3] = factor_mass_values[0];
    partials[offset + 4] = projection_mass_values[0];
    partials[offset + 5] = projection_count_values[0];
    partials[offset + 6] = diagonal_min_values[0];
    partials[offset + 7] = diagonal_max_values[0];
    partials[offset + 8] = raw_marginal_max_values[0];
    partials[offset + 9] = marginal_residual_values[0];
    partials[offset + 10] = candidate_active_sq_values[0];
    partials[offset + 11] = candidate_dormant_sq_values[0];
    partials[offset + 12] = candidate_active_addend_values[0];
    partials[offset + 13] = candidate_dormant_addend_values[0];
  }
}

__global__ void finalise_candidate_metadata_kernel(
    double* meta, const double* raw_marginal, const float* candidate_D, const float* candidate_U,
    const double* partials, long long partial_count, long long partial_stride,
    const long long* observe_i64, const double* observe_f64, long long* operation_facts,
    const int* fatal_selector_status, int* fatal_estimator_status,
    long long d, long long r_max, double residual_abs_tol, double residual_rel_tol) {
  if (threadIdx.x != 0 || blockIdx.x != 0 ||
      *fatal_selector_status != 0 || *fatal_estimator_status != 0) return;
  const long long rank_capacity = r_max;
  double raw_trace = 0.0;
  double committed_trace = 0.0;
  double diagonal_mass = 0.0;
  double total_factor_mass = 0.0;
  double diagonal_min = partials != nullptr ? CUDART_INF : static_cast<double>(candidate_D[0]);
  double diagonal_max = partials != nullptr ? -CUDART_INF : diagonal_min;
  double raw_marginal_max = 0.0;
  double marginal_residual = 0.0;
  double diagonal_projection_mass = 0.0;
  long long diagonal_projection_count = 0;
  if (partials != nullptr) {
    for (long long block = 0; block < partial_count; ++block) {
      const double* partial = partials + block * partial_stride;
      raw_trace += partial[0];
      committed_trace += partial[1];
      diagonal_mass += partial[2];
      total_factor_mass += partial[3];
      diagonal_projection_mass += partial[4];
      diagonal_projection_count += static_cast<long long>(partial[5]);
      diagonal_min = fmin(diagonal_min, partial[6]);
      diagonal_max = fmax(diagonal_max, partial[7]);
      raw_marginal_max = fmax(raw_marginal_max, partial[8]);
      marginal_residual = fmax(marginal_residual, partial[9]);
    }
  } else {
    for (long long row = 0; row < d; ++row) {
      const double raw_value = raw_marginal[row];
      double factor_mass = 0.0;
      for (long long col = 0; col < rank_capacity; ++col) {
        const double value = static_cast<double>(candidate_U[row * rank_capacity + col]);
        factor_mass += value * value;
      }
      const double committed = static_cast<double>(candidate_D[row]) + factor_mass;
      const double remainder = raw_value - factor_mass;
      raw_trace += raw_value;
      committed_trace += committed;
      diagonal_mass += static_cast<double>(candidate_D[row]);
      total_factor_mass += factor_mass;
      diagonal_min = fmin(diagonal_min, static_cast<double>(candidate_D[row]));
      diagonal_max = fmax(diagonal_max, static_cast<double>(candidate_D[row]));
      raw_marginal_max = fmax(raw_marginal_max, fabs(raw_value));
      marginal_residual = fmax(marginal_residual, fabs(raw_value - committed));
      if (remainder < 0.0) {
        diagonal_projection_count += 1;
        diagonal_projection_mass += -remainder;
      }
    }
  }
  meta[kMetaDiagonalProjectionCount] = static_cast<double>(diagonal_projection_count);
  meta[kMetaDiagonalProjectionMass] = diagonal_projection_mass;
  meta[kMetaRawTrace] = raw_trace;
  meta[kMetaCommittedTrace] = committed_trace;
  meta[kMetaMarginalResidual] = marginal_residual;
  meta[kMetaRawMarginalMax] = raw_marginal_max;
  meta[kMetaDiagonalMass] = diagonal_mass;
  meta[kMetaFactorMass] = total_factor_mass;
  meta[kMetaDiagonalMin] = diagonal_min;
  meta[kMetaDiagonalMax] = diagonal_max;

  for (int index = kMetaDiagonalMass; index <= kMetaDiagonalMax; ++index) {
    if (!isfinite(meta[index]) || meta[index] < 0.0) {
      record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateMetadata);
      set_first_error(fatal_estimator_status, 11);
      return;
    }
  }

  for (int index = 0; index <= kMetaSSResidualFro; ++index) {
    if (!isfinite(meta[index]) || meta[index] < 0.0) {
      record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateMetadata);
      set_first_error(fatal_estimator_status, 11);
      return;
    }
  }
  if (meta[kMetaEffectiveRank] > r_max) {
    record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidCandidateMetadata);
    set_first_error(fatal_estimator_status, 11);
    return;
  }
  for (int index = 0; index < 22; ++index) {
    if (observe_i64[index] < 0 || observe_i64[index] > LLONG_MAX - (d + 2 * r_max + 1)) {
      record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidObservationCounter);
      set_first_error(fatal_estimator_status, 11);
      return;
    }
  }
  for (int index = 0; index < 19; ++index) {
    if (!isfinite(observe_f64[index])) {
      record_observe_failure_stage(operation_facts, kObserveFailureStageInvalidObservationHealth);
      set_first_error(fatal_estimator_status, 11);
      return;
    }
  }
  meta[21] = meta[kMetaAAResidualFro] <= residual_abs_tol + residual_rel_tol * meta[kMetaRawAAFro] &&
             meta[kMetaASResidualFro] <= residual_abs_tol + residual_rel_tol * meta[kMetaRawASFro] &&
             meta[kMetaSSResidualFro] <= residual_abs_tol + residual_rel_tol * meta[kMetaRawSSFro] &&
             marginal_residual <= residual_abs_tol + residual_rel_tol * raw_marginal_max;
}

__global__ void finalise_observation_kernel(
    int* factor_width, long long* observation_count, long long* observe_i64,
    double* observe_f64, unsigned char* fidelity, double* meta,
    const double* raw_marginal, const float* candidate_D, const float* candidate_U,
    long long* history_count, long long* history_pending_index, long long* history_sequence_base,
    long long* history_sequence, long long* history_negative_rows,
    const int* fatal_selector_status, int* fatal_estimator_status,
    const long long* active_count, const long long* expected_warmup_observations, long long d,
    long long r_max,
    double residual_abs_tol, double residual_rel_tol) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  if (*fatal_selector_status != 0 || *fatal_estimator_status != 0) {
    *history_pending_index = -1;
    return;
  }
  const long long diagonal_projection_count = static_cast<long long>(meta[kMetaDiagonalProjectionCount]);
  const double diagonal_projection_mass = meta[kMetaDiagonalProjectionMass];
  const double raw_trace = meta[kMetaRawTrace];
  const double committed_trace = meta[kMetaCommittedTrace];
  const double marginal_residual = meta[kMetaMarginalResidual];
  const long long n_minus = *observation_count;
  const long long n_plus = n_minus + 1;
  const bool full_update = *active_count == d;
  const long long effective_rank = static_cast<long long>(meta[kMetaEffectiveRank]);
  const long long positive_rank = static_cast<long long>(meta[kMetaPositiveRank]);
  const long long negative_signed = static_cast<long long>(meta[kMetaNegativeSignedLast]);
  const long long negative_roundoff = static_cast<long long>(meta[kMetaNegativeRoundoffLast]);
  const long long threshold_discard = static_cast<long long>(meta[kMetaThresholdDiscardLast]);
  const long long rank_discard = static_cast<long long>(meta[kMetaRankDiscardLast]);
  const long long post_cast_zero = static_cast<long long>(meta[kMetaPostCastZeroLast]);
  const long long tie_drop = static_cast<long long>(meta[kMetaTieDropLast]);
  const double raw_aa_fro = meta[kMetaRawAAFro];
  const double raw_as_fro = meta[kMetaRawASFro];
  const double raw_ss_fro = meta[kMetaRawSSFro];
  const double aa_residual_fro = meta[kMetaAAResidualFro];
  const double as_residual_fro = meta[kMetaASResidualFro];
  const double ss_residual_fro = meta[kMetaSSResidualFro];
  const long long signed_width = full_update ? *factor_width + 1 : 2 * *factor_width + 1;

  *factor_width = static_cast<int>(effective_rank);
  *observation_count = n_plus;
  if (n_minus < *expected_warmup_observations) {
    observe_i64[kWarmupObservationCount] += 1;
  } else if (!full_update) {
    observe_i64[kSparseObservationCount] += 1;
  }
  observe_i64[kProjectionCount] += 1;
  if (rank_discard > 0) {
    observe_i64[kRankTruncationStepCount] += 1;
  }
  observe_i64[kSignedCoreInputWidthLast] = signed_width;
  observe_i64[kPositiveCoreRankLast] = positive_rank;
  observe_i64[kNegativeSignedCoreEigenvalueCountLast] = negative_signed;
  observe_i64[kNegativeSignedCoreEigenvalueCountTotal] += negative_signed;
  observe_i64[kNegativeRoundoffZeroCountLast] = negative_roundoff;
  observe_i64[kNegativeRoundoffZeroCountTotal] += negative_roundoff;
  const long long discarded = threshold_discard + rank_discard + post_cast_zero;
  observe_i64[kDiscardedPositiveEigenvalueCountLast] = discarded;
  observe_i64[kDiscardedPositiveEigenvalueCountTotal] += discarded;
  observe_i64[kThresholdDiscardedPositiveEigenvalueCountLast] = threshold_discard;
  observe_i64[kThresholdDiscardedPositiveEigenvalueCountTotal] += threshold_discard;
  observe_i64[kRankDiscardedPositiveEigenvalueCountLast] = rank_discard;
  observe_i64[kRankDiscardedPositiveEigenvalueCountTotal] += rank_discard;
  observe_i64[kPostCastZeroDirectionCountLast] = post_cast_zero;
  observe_i64[kPostCastZeroDirectionCountTotal] += post_cast_zero;
  observe_i64[kTieBoundaryDropDirectionCountLast] = tie_drop;
  observe_i64[kTieBoundaryDropDirectionCountTotal] += tie_drop;
  observe_i64[kDiagonalProjectionCoordinateCountLast] = diagonal_projection_count;
  observe_i64[kDiagonalProjectionCoordinateCountTotal] += diagonal_projection_count;

  observe_f64[kDiagonalProjectionMassLast] = diagonal_projection_mass;
  observe_f64[kDiagonalMassFinal] = meta[kMetaDiagonalMass];
  observe_f64[kFactorMassFinal] = meta[kMetaFactorMass];
  observe_f64[kDiagonalMin] = meta[kMetaDiagonalMin];
  observe_f64[kDiagonalMax] = meta[kMetaDiagonalMax];
  observe_f64[kDiagonalProjectionMassMax] =
      fmax(observe_f64[kDiagonalProjectionMassMax], diagonal_projection_mass);
  observe_f64[kRawTargetAAFroLast] = raw_aa_fro;
  observe_f64[kRawTargetASFroLast] = raw_as_fro;
  observe_f64[kRawTargetSSFroLast] = raw_ss_fro;
  observe_f64[kProjectionAAResidualFroLast] = aa_residual_fro;
  observe_f64[kProjectionAAResidualFroMax] =
      fmax(observe_f64[kProjectionAAResidualFroMax], aa_residual_fro);
  observe_f64[kProjectionASResidualFroLast] = as_residual_fro;
  observe_f64[kProjectionASResidualFroMax] =
      fmax(observe_f64[kProjectionASResidualFroMax], as_residual_fro);
  observe_f64[kProjectionSSResidualFroLast] = ss_residual_fro;
  observe_f64[kProjectionSSResidualFroMax] =
      fmax(observe_f64[kProjectionSSResidualFroMax], ss_residual_fro);
  observe_f64[kProjectionMarginalResidualLast] = marginal_residual;
  observe_f64[kProjectionMarginalResidualMax] =
      fmax(observe_f64[kProjectionMarginalResidualMax], marginal_residual);
  observe_f64[kRawTargetTraceLast] = raw_trace;
  observe_f64[kCommittedTraceLast] = committed_trace;

  *fidelity = static_cast<unsigned char>((*fidelity != 0) && meta[21] != 0.0);
  const long long pending = *history_pending_index;
  history_sequence[pending] = *history_sequence_base + pending;
  history_negative_rows[pending] = negative_signed;
  *history_count = pending + 1;
  *history_pending_index = -1;
}

__global__ void record_observation_failure_receipt_kernel(
    const int* fatal_selector_status, const int* fatal_estimator_status,
    const long long* active_count, const int* factor_width, long long d, long long r_max,
    long long* operation_facts, long long* flops_out, long long* measurement_error,
    long long* first_failed_step,
    long long global_step) {
  if (threadIdx.x != 0 || blockIdx.x != 0 ||
      (*fatal_selector_status == 0 && *fatal_estimator_status == 0)) {
    return;
  }
  for (int index = 0; index < 32; ++index) {
    if (index == kObserveFailureStageSlot || index == kObserveFailureRowSlot ||
        index == kObserveFailureValueBitsSlot || index == kObserveFailureRawMarginalBitsSlot ||
        index == kObserveFailureFactorMassBitsSlot) continue;
    operation_facts[index] = 0;
  }
  operation_facts[0] = *active_count;
  operation_facts[1] = d - *active_count;
  operation_facts[2] = *factor_width;
  operation_facts[3] = 2 * r_max + 1;
  operation_facts[4] = *active_count == d ? 1 : 0;
  operation_facts[5] = 0;
  operation_facts[29] = 3;
  *flops_out = 0;
  for (int index = 0; index < 4; ++index) {
    measurement_error[index] = 0;
  }
  atomicCAS(reinterpret_cast<unsigned long long*>(first_failed_step), ~0ULL,
            static_cast<unsigned long long>(global_step));
}

ObserveWorkspace workspace_from_tensors(
    at::Tensor algorithm_workspace, at::Tensor solver_workspace, long long d, long long r_max) {
  const long long k = 2 * r_max + 1;
  float* algorithm = reinterpret_cast<float*>(algorithm_workspace.data_ptr<unsigned char>());
  double* solver = reinterpret_cast<double*>(solver_workspace.data_ptr<unsigned char>());
  ObserveWorkspace ws;
  ws.candidate_mu = algorithm;
  ws.candidate_D = ws.candidate_mu + d;
  ws.candidate_U = ws.candidate_D + d;
  ws.W = ws.candidate_U + d * r_max;
  ws.raw_W = ws.W + d * k;
  ws.raw_W_transposed = ws.raw_W + d * k;
  ws.candidate_U_transposed = ws.raw_W_transposed + d * k;
  ws.active_position = reinterpret_cast<int*>(ws.candidate_U_transposed + d * r_max);
  unsigned char* algorithm_tail = reinterpret_cast<unsigned char*>(ws.active_position + d);
  ws.active_membership = algorithm_tail;
  ws.post_cast_nonzero = ws.active_membership + d;
  ws.gram = solver;
  ws.R = ws.gram + k * k;
  ws.B = ws.R + k * k;
  ws.eigenvectors = ws.B + k * k;
  ws.eigenvalues = ws.eigenvectors + k * k;
  ws.coefficients = ws.eigenvalues + k;
  ws.meta = ws.coefficients + k * r_max;
  ws.raw_D = ws.meta + 32;
  ws.raw_marginal = ws.raw_D + d;
  const long long metadata_blocks = (d + kThreads - 1) / kThreads;
  ws.row_partials = ws.raw_marginal + d;
  ws.raw_gram_active = ws.row_partials + 14 * metadata_blocks;
  ws.raw_gram_inactive = ws.raw_gram_active + k * k;
  ws.candidate_gram_active = ws.raw_gram_inactive + k * k;
  ws.candidate_gram_inactive = ws.candidate_gram_active + r_max * r_max;
  ws.cross_gram_active = ws.candidate_gram_inactive + r_max * r_max;
  ws.cross_gram_inactive = ws.cross_gram_active + k * r_max;
  ws.block_scalars = ws.cross_gram_inactive + k * r_max;
  const int64_t algorithm_bytes = d * (8 * r_max + 6) * 4 + d + r_max + (r_max > 0 ? 256 : 0);
  const int64_t algorithm_offset = ((algorithm_bytes + 255) / 256) * 256;
  ws.tau = reinterpret_cast<float*>(algorithm_workspace.data_ptr<unsigned char>() + algorithm_offset);
  ws.info = reinterpret_cast<int*>(ws.tau + k);
  const int64_t solver_bytes =
      (6 * k * k + 2 * r_max * r_max + 3 * k * r_max + k + 32 + 2 * d +
       14 * metadata_blocks + 8) * 8;
  const int64_t solver_offset = ((solver_bytes + 255) / 256) * 256;
  ws.library = solver_workspace.data_ptr<unsigned char>() + solver_offset;
  ws.library_bytes = solver_workspace.numel() - solver_offset;
  return ws;
}

}  // namespace

void launch_lowrank_observe_active_compact_out(
    at::Tensor mu, at::Tensor D, at::Tensor U_storage, at::Tensor factor_width,
    at::Tensor observation_count, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows,
    at::Tensor rank_projection_block_fidelity, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor A, at::Tensor active_count,
    at::Tensor g_A, at::Tensor expected_warmup_observations, int64_t r_max, double d_max,
    double eig_tol, double eig_abs_tol, double residual_abs_tol, double residual_rel_tol,
    at::Tensor operation_facts, at::Tensor flops_out, at::Tensor measurement_error,
    at::Tensor first_failed_step, int64_t global_step, at::Tensor algorithm_workspace,
    at::Tensor solver_workspace, cudaStream_t stream) {
  const long long d = static_cast<long long>(mu.numel());
  const long long rank_cap = static_cast<long long>(r_max);
  const long long k = 2 * rank_cap + 1;
  ObserveWorkspace ws = workspace_from_tensors(algorithm_workspace, solver_workspace, d, rank_cap);
  TORCH_CHECK(ws.library_bytes > 0 && ws.library_bytes / 4 <= INT_MAX,
              "observation library workspace capacity is invalid");
  const auto handle = at::cuda::getCurrentCUDASolverDnHandle();
  TORCH_CHECK(cusolverDnSetStream(handle, stream) == CUSOLVER_STATUS_SUCCESS,
              "cuSOLVER stream binding failed");
  const dim3 row_blocks(static_cast<unsigned int>((d + kThreads - 1) / kThreads));
  validate_observation_header_kernel<<<1, 1, 0, stream>>>(
      factor_width.data_ptr<int>(),
      reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      static_cast<long long>(g_A.numel()),
      reinterpret_cast<const long long*>(expected_warmup_observations.data_ptr<int64_t>()), d, rank_cap, d_max, eig_tol,
      eig_abs_tol, residual_abs_tol, residual_rel_tol,
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()));
  prepare_observation_active_kernel<<<row_blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()), g_A.data_ptr<float>(),
      ws.active_membership, ws.active_position,
      reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(expected_warmup_observations.data_ptr<int64_t>()), d);
  reserve_observation_history_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<long long*>(history_count.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_pending_index.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      static_cast<long long>(history_sequence.numel()));
  build_observation_candidate_kernel<<<row_blocks, kThreads, 0, stream>>>(
      mu.data_ptr<float>(), D.data_ptr<float>(), U_storage.data_ptr<float>(),
      factor_width.data_ptr<int>(), reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(A.data_ptr<int64_t>()), ws.active_membership, ws.active_position,
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()), g_A.data_ptr<float>(),
      ws.candidate_mu, ws.candidate_D, ws.candidate_U, ws.W, ws.raw_W, ws.raw_D,
      ws.raw_marginal, d, rank_cap, d_max);
  TORCH_CHECK(cusolverDnSgeqrf(handle, d, k, ws.W, d, ws.tau,
                  reinterpret_cast<float*>(ws.library), ws.library_bytes / 4, ws.info) ==
                  CUSOLVER_STATUS_SUCCESS, "cuSOLVER QR launch failed");
  form_signed_core_kernel<<<static_cast<unsigned int>((k * k + kThreads - 1) / kThreads),
                            kThreads, 0, stream>>>(
      ws.W, ws.B, ws.gram, ws.info, factor_width.data_ptr<int>(),
      reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()), d, rank_cap);
  TORCH_CHECK(cusolverDnSorgqr(handle, d, k, k, ws.W, d, ws.tau,
                  reinterpret_cast<float*>(ws.library), ws.library_bytes / 4, ws.info + 1) ==
                  CUSOLVER_STATUS_SUCCESS, "cuSOLVER Q launch failed");
  TORCH_CHECK(cusolverDnDsyevd(handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                  k, ws.B, k, ws.eigenvalues, reinterpret_cast<double*>(ws.library),
                  ws.library_bytes / 8, ws.info + 2) == CUSOLVER_STATUS_SUCCESS,
              "cuSOLVER eigensolver launch failed");
  project_core_kernel<<<1, kThreads, 0, stream>>>(
      ws.gram, ws.B, ws.eigenvectors, ws.eigenvalues, ws.coefficients, ws.meta, ws.info,
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()), d, rank_cap, eig_tol,
      eig_abs_tol);
  validate_core_products_kernel<<<static_cast<unsigned int>((k * k + kThreads - 1) / kThreads),
                                  kThreads, 0, stream>>>(
      ws.gram, ws.B, ws.R, fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()), k);
  finalise_core_validation_kernel<<<1, 1, 0, stream>>>(
      ws.R, ws.eigenvalues, fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()), k);
  form_projected_candidate_kernel<<<row_blocks, kThreads, 0, stream>>>(
      ws.W, ws.raw_marginal, ws.candidate_U, ws.candidate_D, ws.coefficients, ws.meta,
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), d,
      rank_cap);
  if (rank_cap > 0) {
    compact_post_cast_candidate_kernel<<<static_cast<unsigned int>(rank_cap), kThreads, 0, stream>>>(
        ws.candidate_U, ws.post_cast_nonzero, ws.meta, fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(), d, rank_cap);
    copy_compacted_candidate_kernel<<<1, kThreads, 0, stream>>>(
        ws.candidate_U, ws.post_cast_nonzero, ws.meta, fatal_selector_status.data_ptr<int>(),
        fatal_estimator_status.data_ptr<int>(), d, rank_cap);
  }
  transpose_observation_factors_kernel<<<row_blocks, kThreads, 0, stream>>>(
      ws.raw_W, ws.candidate_U, ws.raw_W_transposed, ws.candidate_U_transposed, d, k, rank_cap);
  const long long residual_items = 2 * k * k + 2 * rank_cap * rank_cap +
      2 * k * rank_cap + 8;
  if (residual_items > 0) {
    block_residual_reduction_kernel<<<static_cast<unsigned int>(residual_items), kResidualThreads, 0, stream>>>(
      ws.raw_W, ws.raw_D, ws.raw_marginal, ws.candidate_U, ws.candidate_D,
      ws.active_membership, ws.raw_W_transposed, ws.candidate_U_transposed,
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      factor_width.data_ptr<int>(), reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      ws.raw_gram_active, ws.raw_gram_inactive, ws.candidate_gram_active,
      ws.candidate_gram_inactive, ws.cross_gram_active, ws.cross_gram_inactive,
      ws.block_scalars, ws.meta, d, rank_cap);
  }
  const unsigned int metadata_blocks = static_cast<unsigned int>((d + kThreads - 1) / kThreads);
  const bool metadata_partials_fit =
      static_cast<unsigned long long>(metadata_blocks) * 14ULL <=
      static_cast<unsigned long long>(d);
  if (metadata_partials_fit) {
    finalise_candidate_metadata_rows_kernel<<<metadata_blocks, kThreads,
                                              14 * kThreads * sizeof(double), stream>>>(
        ws.raw_marginal, ws.candidate_mu, ws.candidate_D, ws.candidate_U, ws.active_membership,
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()), ws.row_partials,
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()), ws.meta, d, rank_cap,
        d_max);
    finalise_block_residual_kernel<<<1, 1, 0, stream>>>(
        ws.meta, ws.raw_gram_active, ws.raw_gram_inactive, ws.candidate_gram_active,
        ws.candidate_gram_inactive, ws.cross_gram_active, ws.cross_gram_inactive,
        ws.block_scalars, ws.candidate_D, ws.candidate_U, ws.active_membership,
        factor_width.data_ptr<int>(),
        reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), d,
        rank_cap, residual_abs_tol, ws.row_partials + 10, metadata_blocks, 14);
  } else {
    finalise_block_residual_kernel<<<1, 1, 0, stream>>>(
        ws.meta, ws.raw_gram_active, ws.raw_gram_inactive, ws.candidate_gram_active,
        ws.candidate_gram_inactive, ws.cross_gram_active, ws.cross_gram_inactive,
        ws.block_scalars, ws.candidate_D, ws.candidate_U, ws.active_membership,
        factor_width.data_ptr<int>(),
        reinterpret_cast<const long long*>(observation_count.data_ptr<int64_t>()),
        reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(), d,
        rank_cap, residual_abs_tol, nullptr, 0, 0);
  }
  if (metadata_partials_fit) {
    finalise_candidate_metadata_kernel<<<1, 1, 0, stream>>>(
        ws.meta, ws.raw_marginal, ws.candidate_D, ws.candidate_U, ws.row_partials,
        metadata_blocks, 14,
        reinterpret_cast<const long long*>(observe_i64.data_ptr<int64_t>()), observe_f64.data_ptr<double>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        d, rank_cap, residual_abs_tol, residual_rel_tol);
  } else {
    finalise_candidate_metadata_kernel<<<1, 1, 0, stream>>>(
        ws.meta, ws.raw_marginal, ws.candidate_D, ws.candidate_U, nullptr, 0, 0,
        reinterpret_cast<const long long*>(observe_i64.data_ptr<int64_t>()), observe_f64.data_ptr<double>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        d, rank_cap, residual_abs_tol, residual_rel_tol);
  }
  if (!metadata_partials_fit) {
    validate_projected_candidate_kernel<<<row_blocks, kThreads, 0, stream>>>(
        ws.candidate_mu, ws.candidate_D, ws.candidate_U, ws.raw_marginal, ws.meta,
        fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
        reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()), d, rank_cap, d_max);
  }
  validate_observation_history_commit_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const long long*>(history_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(history_pending_index.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(history_epoch.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(history_sequence_base.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>());
  commit_projected_candidate_kernel<<<row_blocks, kThreads, 0, stream>>>(
      mu.data_ptr<float>(), D.data_ptr<float>(), U_storage.data_ptr<float>(),
      ws.candidate_mu, ws.candidate_D, ws.candidate_U, ws.meta,
      fatal_selector_status.data_ptr<int>(),
      fatal_estimator_status.data_ptr<int>(), d, rank_cap);
  finalise_observation_kernel<<<1, kThreads, 0, stream>>>(
      factor_width.data_ptr<int>(), reinterpret_cast<long long*>(observation_count.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(observe_i64.data_ptr<int64_t>()), observe_f64.data_ptr<double>(),
      rank_projection_block_fidelity.data_ptr<unsigned char>(), ws.meta, ws.raw_marginal,
      ws.candidate_D, ws.candidate_U,
      reinterpret_cast<long long*>(history_count.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_pending_index.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_sequence_base.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_sequence.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_negative_rows.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(expected_warmup_observations.data_ptr<int64_t>()), d, rank_cap, residual_abs_tol,
      residual_rel_tol);
  record_observation_failure_receipt_kernel<<<1, 1, 0, stream>>>(
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      reinterpret_cast<const long long*>(active_count.data_ptr<int64_t>()),
      factor_width.data_ptr<int>(), d, rank_cap,
      reinterpret_cast<long long*>(operation_facts.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(flops_out.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(measurement_error.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(first_failed_step.data_ptr<int64_t>()), global_step);
}

void launch_lowrank_observation_history_reset(
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, cudaStream_t stream) {
  (void)history_sequence;
  (void)history_negative_rows;
  reset_observation_history_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<long long*>(history_count.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_pending_index.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_epoch.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(history_sequence_base.data_ptr<int64_t>()),
      fatal_selector_status.data_ptr<int>(), fatal_estimator_status.data_ptr<int>(),
      static_cast<long long>(history_sequence.numel()));
}

}  // namespace cat::lowrank
