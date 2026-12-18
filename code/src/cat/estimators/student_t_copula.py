"""Masked online Student-t copula estimator for the closed diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping

import numpy as np
import torch

from cat.common import CATConfigurationError
from cat.distributions.empirical import EmpiricalMargin, immutable_array
from cat.distributions.student_t import StudentTDistribution

from .base import EstimateResult, Estimator, _EstimatorRuntime
from cat.options import EstimatorOptions


@dataclass(frozen=True)
class StudentTFitState:
    """One atomically committed finite Student-t copula fit."""

    margins: tuple[EmpiricalMargin | None, ...]
    correlation: np.ndarray
    marginal_variances: np.ndarray
    fit_ready: bool
    observation_count: int
    state_digest: str


def _count(value: Any, *, name: str) -> int:
    """Implement the count operation for the supplied inputs."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise CATConfigurationError(f"{name} must be scalar")
        return int(value.detach().cpu().item())
    return int(value)


def _synchronise(device: torch.device) -> None:
    """Implement the synchronise operation for the supplied inputs."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _state_digest(
    margins: tuple[EmpiricalMargin | None, ...],
    correlation: np.ndarray,
    observation_count: int,
) -> str:
    """Implement the state digest operation for the supplied inputs."""
    hasher = hashlib.sha256()
    hasher.update(b"student_t_copula_fit_v1\0")
    hasher.update(int(observation_count).to_bytes(8, "little", signed=False))
    for margin in margins:
        if margin is None:
            hasher.update(b"none\0")
        else:
            hasher.update(margin.values.tobytes(order="C"))
            hasher.update(margin.probabilities.tobytes(order="C"))
    hasher.update(np.asarray(correlation, dtype="<f8").tobytes(order="C"))
    return hasher.hexdigest()


class StudentTCopulaEstimator(Estimator):
    """Own the exact masked ring, empirical margins, and latent correlation."""

    variance_score_available = False

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Allocate the fixed 256-row host fit and capacity-d CUDA outputs."""

        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if dimension <= 0:
            raise CATConfigurationError("Student-t copula dimension must be positive")
        self.distribution = StudentTDistribution()
        self.device = runtime.device
        if self.device.type != "cuda":
            raise CATConfigurationError("Student-t copula requires CUDA; CPU fallback is unsupported")
        if not torch.cuda.is_available():
            raise CATConfigurationError("Student-t copula requires the configured CUDA device")
        student = options.student_t_copula
        distribution_options = options and runtime.distribution
        if student is None:
            raise CATConfigurationError("Student-t copula requires student estimator options.")
        if distribution_options is None or distribution_options.student_t_copula is None:
            raise CATConfigurationError("Student-t copula requires student distribution options.")
        student_distribution = distribution_options.student_t_copula
        self.root_seed = int(runtime.seed)
        self.history_window = int(student.history_window)
        self.minimum_pair_support = int(student.minimum_pair_support)
        self.degrees_of_freedom = float(student_distribution.nu)
        self.uniform_clip = float(student_distribution.uniform_clip)
        self.conditional_samples = int(student_distribution.conditional_samples)
        self.refit_interval_steps = int(student.refit_interval_steps)
        if self.history_window != 256:
            raise CATConfigurationError("Student-t copula history_window must be 256")
        if self.minimum_pair_support != 16:
            raise CATConfigurationError("Student-t copula minimum_pair_support must be 16")
        if self.degrees_of_freedom != 5.0:
            raise CATConfigurationError("Student-t copula degrees of freedom must be 5")
        if self.uniform_clip != 1.0e-6 or self.conditional_samples != 64:
            raise CATConfigurationError("Student-t copula clipping/sampling contract mismatch")
        if self.refit_interval_steps != 1:
            raise CATConfigurationError("Student-t copula refit interval must be one observation")

        self.X = np.zeros((self.history_window, dimension), dtype=np.float64)
        self.M = np.zeros((self.history_window, dimension), dtype=np.bool_)
        self._observed_float = np.zeros((self.history_window, dimension), dtype=np.float64)
        self._upper_triangle = np.triu(np.ones((dimension, dimension), dtype=bool), k=1)
        self._column_indices = np.arange(dimension)
        self.step_id = np.full(self.history_window, -1, dtype=np.int64)
        self._next_row = 0
        self._retained_rows = 0
        self._column_revision = np.zeros(dimension, dtype=np.int64)
        self._margin_revision = np.full(dimension, -1, dtype=np.int64)
        self._latent_revision = np.full(dimension, -1, dtype=np.int64)
        self._fit_column_revision = np.full(dimension, -1, dtype=np.int64)
        self._latent_cache: list[np.ndarray | None] = [None] * dimension
        self._pair_support = np.zeros((dimension, dimension), dtype=np.int64)
        self.observation_count = 0
        self.fit_state: StudentTFitState | None = None
        self.margin_insufficient_support = np.zeros(dimension, dtype=np.int64)
        self.pair_insufficient_support = np.zeros((dimension, dimension), dtype=np.int64)
        self.fit_commit_count = 0
        self.fit_commit_rejected_nonfinite = 0
        self.mean_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.unconditional_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self._mean_host = torch.empty(dimension, dtype=torch.float32, pin_memory=True)
        self._variance_host = torch.empty(dimension, dtype=torch.float32, pin_memory=True)
        self.conditional_out = None
        self.variance_buffer = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.query_step = -1
        self.last_conditional_pair_mean_variance: float | None = None
        self.last_conditional_sample_standard_error: float | None = None
        self.last_conditional_sample_standard_error_max: float | None = None
        self.uniform_clip_count = 0
        self.host_telemetry: list[dict[str, Any]] = []
        self._ppf_workers = min(8, max(1, os.cpu_count() or 1))

    def _ppf(self, probabilities: np.ndarray) -> np.ndarray:
        """Evaluate the fixed FP64 Student-t inverse CDF in parallel chunks."""

        if probabilities.size < self._ppf_workers * 256 or self._ppf_workers == 1:
            return self.distribution.ppf(
                probabilities,
                degrees_of_freedom=self.degrees_of_freedom,
            )
        chunks = tuple(
            chunk for chunk in np.array_split(probabilities, self._ppf_workers) if chunk.size
        )
        with ThreadPoolExecutor(max_workers=self._ppf_workers) as executor:
            futures = tuple(
                executor.submit(
                    self.distribution.ppf,
                    chunk,
                    degrees_of_freedom=self.degrees_of_freedom,
                )
                for chunk in chunks
            )
            return np.concatenate(tuple(future.result() for future in futures))

    def _copy_query_to_host(
        self,
        A: Any,
        n_A: Any,
        S: Any,
        n_S: Any,
        g_A: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
        """Implement the copy query to host operation for the supplied inputs."""
        n_active = _count(n_A, name="active_count")
        n_dormant = _count(n_S, name="dormant_count")
        if n_active == 0 and n_dormant == 0:
            return None
        if n_active < 0 or n_dormant < 0 or n_active + n_dormant != self.dimension:
            raise CATConfigurationError("Student-t query counts must partition the managed domain")
        active_indices = np.asarray(A[:n_active].detach().cpu(), dtype=np.int64)
        dormant_indices = np.asarray(S[:n_dormant].detach().cpu(), dtype=np.int64)
        active_values = np.asarray(g_A[:n_active].detach().cpu(), dtype=np.float64)
        d2h_bytes = (
            int(getattr(n_A, "element_size", lambda: 8)())
            + int(getattr(n_S, "element_size", lambda: 8)())
            + n_active * int(A.element_size())
            + n_dormant * int(S.element_size())
            + n_active * int(g_A.element_size())
        )
        return active_indices, dormant_indices, active_values, d2h_bytes

    def _distribution_query(
        self,
        A: Any,
        n_A: Any,
        S: Any,
        n_S: Any,
        g_A: Any,
        *,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Implement the distribution query operation for the supplied inputs."""
        _synchronise(self.device)
        started = time.perf_counter_ns()
        query = self._copy_query_to_host(A, n_A, S, n_S, g_A)
        if query is None:
            return None
        active_indices, dormant_indices, active_values, d2h_bytes = query
        self.query_step = int(step)
        self.mean_out.zero_()
        self.unconditional_out.zero_()
        if dormant_indices.size:
            mean, marginal_variance, pair_variance, standard_error, standard_error_max = self.distribution.conditional_samples(
                self,
                active_indices,
                dormant_indices,
                active_values,
                step=step,
            )
            mean_array = np.asarray(mean, dtype=np.float32)
            variance_array = np.asarray(marginal_variance, dtype=np.float32)
            count = dormant_indices.size
            self._mean_host[:count].copy_(torch.from_numpy(mean_array))
            self._variance_host[:count].copy_(torch.from_numpy(variance_array))
            self.mean_out[:count].copy_(self._mean_host[:count], non_blocking=True)
            self.unconditional_out[:count].copy_(self._variance_host[:count], non_blocking=True)
            h2d_bytes = int(count * self.mean_out.element_size()) * 2
            self.last_conditional_pair_mean_variance = pair_variance
            self.last_conditional_sample_standard_error = standard_error
            self.last_conditional_sample_standard_error_max = standard_error_max
        else:
            h2d_bytes = 0
            self.last_conditional_pair_mean_variance = 0.0
            self.last_conditional_sample_standard_error = 0.0
            self.last_conditional_sample_standard_error_max = 0.0
        _synchronise(self.device)
        elapsed_ms = (time.perf_counter_ns() - started) / 1.0e6
        self.host_telemetry.append(
            {
                "global_step": int(step),
                "operation": "estimate",
                "elapsed_ms": float(elapsed_ms),
                "d2h_bytes": int(d2h_bytes),
                "h2d_bytes": int(h2d_bytes),
                "classical_estimator_backend": "scipy_fp64_host_required",
                "classical_host_execution_required": True,
            }
        )
        return self.mean_out, self.unconditional_out

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Return the prior-fit 64-sample antithetic conditional mean."""

        if self._distribution_query(A, n_A, S, n_S, g_A, step=step) is None:
            return self._result(None, semantics="logical_zero")
        return self._result(self.mean_out)

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Append exactly one masked row, then atomically refit the retained window."""

        _synchronise(self.device)
        started = time.perf_counter_ns()
        n_active = _count(n_A, name="active_count")
        if n_active == 0:
            return
        if n_active < 0 or n_active > self.dimension:
            raise CATConfigurationError("Student-t active count is out of range")
        active_indices = np.asarray(A[:n_active].detach().cpu(), dtype=np.int64)
        active_values = np.asarray(g_A[:n_active].detach().cpu(), dtype=np.float64)
        if active_indices.size != np.unique(active_indices).size:
            raise CATConfigurationError("Student-t observations contain duplicate indices")
        if not np.isfinite(active_values).all():
            raise CATConfigurationError("Student-t observations must be finite")
        row = self._next_row
        old_mask = self.M[row].copy()
        changed = old_mask.copy()
        changed[active_indices] = True
        self._column_revision[changed] += 1
        self.X[row].fill(0.0)
        self.M[row].fill(False)
        self._observed_float[row].fill(0.0)
        self.X[row, active_indices] = active_values
        self.M[row, active_indices] = True
        self._observed_float[row, active_indices] = 1.0
        changed_indices = np.flatnonzero(changed)
        if changed_indices.size:
            old_support = old_mask[changed_indices, None].astype(np.int64) * old_mask[None, :]
            new_support = (
                self.M[row, changed_indices, None].astype(np.int64)
                * self.M[row, None, :].astype(np.int64)
            )
            self._pair_support[changed_indices, :] += new_support - old_support
            self._pair_support[:, changed_indices] = self._pair_support[changed_indices, :].T
        self.step_id[row] = int(step)
        self._next_row = (row + 1) % self.history_window
        self._retained_rows = min(self._retained_rows + 1, self.history_window)
        self.observation_count += 1
        fit_commit_count_before = self.fit_commit_count
        self._refit()
        _synchronise(self.device)
        elapsed_ms = (time.perf_counter_ns() - started) / 1.0e6
        d2h_bytes = (
            int(getattr(n_A, "element_size", lambda: 8)())
            + n_active * int(A.element_size())
            + n_active * int(g_A.element_size())
        )
        self.host_telemetry.append(
            {
                "global_step": int(step),
                "operation": "observe",
                "elapsed_ms": float(elapsed_ms),
                "d2h_bytes": int(d2h_bytes),
                "h2d_bytes": (
                    self.dimension * self.mean_out.element_size()
                    if self.fit_commit_count > fit_commit_count_before
                    else 0
                ),
                "classical_estimator_backend": "scipy_fp64_host_required",
                "classical_host_execution_required": True,
            }
        )

    def _refit(self) -> None:
        """Reject an invalid candidate and invalidate its intermediate caches."""

        try:
            candidate = self._refit_candidate()
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            self._margin_revision.fill(-1)
            self._latent_revision.fill(-1)
            self._latent_cache = [None] * self.dimension
            self.fit_commit_rejected_nonfinite += 1
            return
        except Exception:
            self._margin_revision.fill(-1)
            self._latent_revision.fill(-1)
            self._latent_cache = [None] * self.dimension
            raise
        if candidate is None:
            return
        try:
            variance_array = np.asarray(candidate.marginal_variances, dtype=np.float32)
            if variance_array.shape != (self.dimension,):
                raise CATConfigurationError("Student-t marginal variance shape changed during fit")
            fit_column_revision = self._column_revision.copy()
            fit_commit_count = self.fit_commit_count + 1
            staged_variance = torch.from_numpy(variance_array)
            self._variance_host.copy_(staged_variance)
            self.variance_buffer.copy_(self._variance_host, non_blocking=True)
        except Exception:
            self._margin_revision.fill(-1)
            self._latent_revision.fill(-1)
            self._latent_cache = [None] * self.dimension
            raise
        self._fit_column_revision = fit_column_revision
        self.fit_state = candidate
        self.fit_commit_count = fit_commit_count

    def _refit_candidate(self) -> StudentTFitState | None:
        """Construct a finite fit from the retained exact values."""

        previous = self.fit_state
        margins: list[EmpiricalMargin | None] = list(previous.margins) if previous else [None] * self.dimension
        for index in range(self.dimension):
            mask = self.M[:, index]
            support = int(mask.sum())
            if support >= self.minimum_pair_support:
                if (
                    margins[index] is None
                    or self._margin_revision[index] != self._column_revision[index]
                ):
                    margins[index] = EmpiricalMargin.fit(self.X[mask, index])
                    if (not np.isfinite(margins[index].values).all()
                        or not np.isfinite(margins[index].probabilities).all()
                        or not np.isfinite(margins[index].variance)):
                        raise ValueError("non-finite Student-t margin")
                    self._margin_revision[index] = self._column_revision[index]
            else:
                self.margin_insufficient_support[index] += 1

        if previous is None:
            correlation = np.eye(self.dimension, dtype=np.float64)
        else:
            correlation = np.array(previous.correlation, dtype=np.float64, copy=True)
        complete = all(margin is not None for margin in margins)
        if complete:
            latent_values: list[np.ndarray | None] = [None] * self.dimension
            pending_indices: list[int] = []
            pending_uniforms: list[np.ndarray] = []
            for index, margin in enumerate(margins):
                if margin is None:
                    continue
                cached = self._latent_cache[index]
                if cached is None or self._latent_revision[index] != self._column_revision[index]:
                    observed_mask = self.M[:, index]
                    observed = self.X[observed_mask, index]
                    uniforms = margin.forward(observed, clip=self.uniform_clip)
                    if not np.isfinite(uniforms).all():
                        raise ValueError("non-finite Student-t uniforms")
                    pending_indices.append(index)
                    pending_uniforms.append(uniforms)
                latent_values[index] = self._latent_cache[index]
            if pending_uniforms:
                pending_latent = self._ppf(np.concatenate(pending_uniforms))
                if not np.isfinite(pending_latent).all():
                    raise ValueError("non-finite Student-t latent values")
                offset = 0
                for index, uniforms in zip(pending_indices, pending_uniforms, strict=True):
                    observed_mask = self.M[:, index]
                    count = uniforms.size
                    latent = np.zeros(self.history_window, dtype=np.float64)
                    latent[observed_mask] = pending_latent[offset : offset + count]
                    offset += count
                    self._latent_cache[index] = latent
                    self._latent_revision[index] = self._column_revision[index]
                    latent_values[index] = latent
            observed = self._observed_float
            latent = np.column_stack(tuple(value for value in latent_values if value is not None))
            changed_indices = np.flatnonzero(self._column_revision != self._fit_column_revision)
            support = self._pair_support
            upper = self._upper_triangle
            insufficient = upper & (support < self.minimum_pair_support)
            self.pair_insufficient_support[insufficient] += 1
            self.pair_insufficient_support[insufficient.T] += 1
            if previous is None:
                if bool(np.any(insufficient)):
                    complete = False
                latent_observed = latent * observed
                coordinate_sums = latent_observed.T @ observed
                coordinate_square_sums = (latent_observed * latent_observed).T @ observed
                pair_products = latent_observed.T @ latent_observed
                support_float = support.astype(np.float64, copy=False)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pair_covariance = pair_products - (
                        coordinate_sums * coordinate_sums.T / support_float
                    )
                    first_variance = coordinate_square_sums - (
                        coordinate_sums * coordinate_sums / support_float
                    )
                    second_variance = coordinate_square_sums.T - (
                        coordinate_sums.T * coordinate_sums.T / support_float
                    )
                    pair_correlation = pair_covariance / np.sqrt(first_variance * second_variance)
                valid = upper & ~insufficient & np.isfinite(pair_correlation)
                valid &= first_variance > 0.0
                valid &= second_variance > 0.0
                suspicious = (first_variance <= np.finfo(float).eps * 32 * coordinate_square_sums) | (
                    second_variance <= np.finfo(float).eps * 32 * coordinate_square_sums.T
                )
                for row, column in zip(*np.nonzero(upper & ~insufficient & suspicious), strict=True):
                    joint = self.M[:, row] & self.M[:, column]
                    first = latent[joint, row]
                    second = latent[joint, column]
                    if np.ptp(first) != 0.0 and np.ptp(second) != 0.0:
                        first = first - first.mean()
                        second = second - second.mean()
                        pair_correlation[row, column] = (first @ second) / np.sqrt((first @ first) * (second @ second))
                        valid[row, column] = np.isfinite(pair_correlation[row, column])
                    else:
                        valid[row, column] = False
                if bool(np.any(upper & ~insufficient & ~valid)):
                    raise ValueError("invalid supported Student-t pair")
                correlation[valid] = pair_correlation[valid]
                correlation[valid.T] = pair_correlation.T[valid.T]
            elif changed_indices.size:
                latent_observed = latent * observed
                changed_latent_observed = latent_observed[:, changed_indices]
                changed_observed = observed[:, changed_indices]
                coordinate_sums = changed_latent_observed.T @ observed
                other_coordinate_sums = (latent_observed.T @ changed_observed).T
                coordinate_square_sums = (changed_latent_observed * changed_latent_observed).T @ observed
                other_coordinate_square_sums = (
                    (latent_observed * latent_observed).T @ changed_observed
                ).T
                pair_products = changed_latent_observed.T @ latent_observed
                support_float = support[changed_indices, :].astype(np.float64, copy=False)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pair_covariance = pair_products - (
                        coordinate_sums * other_coordinate_sums / support_float
                    )
                    first_variance = coordinate_square_sums - (
                        coordinate_sums * coordinate_sums / support_float
                    )
                    second_variance = other_coordinate_square_sums - (
                        other_coordinate_sums * other_coordinate_sums / support_float
                    )
                    pair_correlation = pair_covariance / np.sqrt(first_variance * second_variance)
                valid = np.ones(pair_correlation.shape, dtype=bool)
                valid &= changed_indices[:, None] != self._column_indices[None, :]
                valid &= support_float >= self.minimum_pair_support
                valid &= np.isfinite(pair_correlation)
                valid &= first_variance > 0.0
                valid &= second_variance > 0.0
                supported = (changed_indices[:, None] != self._column_indices[None, :]) & (
                    support_float >= self.minimum_pair_support
                )
                suspicious = (first_variance <= np.finfo(float).eps * 32 * coordinate_square_sums) | (
                    second_variance <= np.finfo(float).eps * 32 * other_coordinate_square_sums
                )
                for row, column in zip(*np.nonzero(supported & suspicious), strict=True):
                    index = changed_indices[row]
                    joint = self.M[:, index] & self.M[:, column]
                    first = latent[joint, index]
                    second = latent[joint, column]
                    if np.ptp(first) != 0.0 and np.ptp(second) != 0.0:
                        first = first - first.mean()
                        second = second - second.mean()
                        pair_correlation[row, column] = (first @ second) / np.sqrt((first @ first) * (second @ second))
                        valid[row, column] = np.isfinite(pair_correlation[row, column])
                    else:
                        valid[row, column] = False
                if np.any(supported & ~valid):
                    raise ValueError("invalid supported Student-t pair")
                rows, columns = np.nonzero(valid)
                global_rows = changed_indices[rows]
                correlation[global_rows, columns] = pair_correlation[rows, columns]
                correlation[columns, global_rows] = pair_correlation[rows, columns]
        if not complete:
            return
        np.fill_diagonal(correlation, 1.0)
        correlation = 0.5 * (correlation + correlation.T)
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)
        repaired = eigenvectors @ np.diag(np.maximum(eigenvalues, 1.0e-6)) @ eigenvectors.T
        diagonal = np.sqrt(np.maximum(np.diag(repaired), 1.0e-12))
        repaired = repaired / diagonal[:, None] / diagonal[None, :]
        np.fill_diagonal(repaired, 1.0)
        variances = np.fromiter(
            (float(margin.variance) for margin in margins),
            dtype=np.float64,
            count=self.dimension,
        )
        if (not np.isfinite(repaired).all() or not np.isfinite(variances).all()
            or np.any(np.abs(variances) > np.finfo(np.float32).max)):
            raise ValueError("non-finite Student-t fit")
        committed_margins = tuple(margins)
        committed_correlation = immutable_array(repaired)
        committed_variances = immutable_array(variances)
        digest = _state_digest(committed_margins, committed_correlation, self.observation_count)
        return StudentTFitState(
            margins=committed_margins,
            correlation=committed_correlation,
            marginal_variances=committed_variances,
            fit_ready=True,
            observation_count=self.observation_count,
            state_digest=digest,
        )

    def _variance(self) -> torch.Tensor | None:
        """Return committed marginal variance; selector use remains disabled."""

        return self.variance_buffer if self.fit_state is not None else None

    def _has_complete_fit(self) -> bool:
        """Return whether a finite committed fit is available."""

        return self.fit_state is not None and self.fit_state.fit_ready

    def _variance_at(self, indices: Any) -> torch.Tensor | None:
        """Return committed indexed marginal variance for factual diagnostics."""

        if self.fit_state is None:
            return None
        return self.variance_buffer.index_select(0, indices)

    def _psd_report(self) -> None:
        """Non-Gaussian fits do not emit LowRank/PSD evidence."""

        return None

    def report(self) -> Mapping[str, Any]:
        """Return the committed fit and telemetry through the public estimator API."""

        return self._fit_report()

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return an owned CPU snapshot of the bounded ring and committed fit."""

        state = self.fit_state
        return {
            "format_version": "cat_student_t_copula_state_v1",
            "estimator_name": "student_t_copula",
            "dimension": self.dimension,
            "history_window": self.history_window,
            "minimum_pair_support": self.minimum_pair_support,
            "degrees_of_freedom": self.degrees_of_freedom,
            "uniform_clip": self.uniform_clip,
            "conditional_samples": self.conditional_samples,
            "X": self.X.copy(),
            "M": self.M.copy(),
            "step_id": self.step_id.copy(),
            "next_row": self._next_row,
            "retained_rows": self._retained_rows,
            "observation_count": self.observation_count,
            "fit_state": (
                {
                    "margins": tuple(
                        None
                        if margin is None
                        else {
                            "values": margin.values.copy(),
                            "probabilities": margin.probabilities.copy(),
                            "variance": margin.variance,
                            "count": margin.count,
                        }
                        for margin in state.margins
                    ),
                    "correlation": state.correlation.copy(),
                    "marginal_variances": state.marginal_variances.copy(),
                    "fit_ready": state.fit_ready,
                    "observation_count": state.observation_count,
                    "state_digest": state.state_digest,
                }
                if state is not None
                else None
            ),
            "report": dict(self.report()),
        }

    def _fit_report(self) -> Mapping[str, Any]:
        """Return non-Gaussian fit and host-telemetry evidence."""

        operation_summary: dict[str, dict[str, Any]] = {}
        flat_summary: dict[str, Any] = {}
        for operation in ("observe", "estimate"):
            records = [record for record in self.host_telemetry if record["operation"] == operation]
            elapsed = float(sum(record["elapsed_ms"] for record in records))
            summary = {
                "call_count": len(records),
                "time_ms_total": elapsed,
                "time_ms": elapsed / len(records) if records else 0.0,
                "d2h_bytes": int(sum(record["d2h_bytes"] for record in records)),
                "h2d_bytes": int(sum(record["h2d_bytes"] for record in records)),
            }
            operation_summary[operation] = summary
            for key, value in summary.items():
                flat_summary[f"classical_estimator_{operation}_{key}"] = value
        total_d2h = int(sum(record["d2h_bytes"] for record in self.host_telemetry))
        total_h2d = int(sum(record["h2d_bytes"] for record in self.host_telemetry))
        variance_diag = (
            [float(value) for value in self.fit_state.marginal_variances]
            if self.fit_state is not None
            else None
        )
        variance_trace = (
            float(np.asarray(self.fit_state.marginal_variances, dtype=np.float64).sum())
            if self.fit_state is not None
            else None
        )
        return {
            "estimator_family": "student_t_copula",
            "estimator_name": "student_t_copula",
            "distribution_name": "student_t_copula",
            "pair_family": "student_t",
            "pair_degrees_of_freedom": self.degrees_of_freedom,
            "student_t_nu": self.degrees_of_freedom,
            "conditional_samples": self.conditional_samples,
            "fit_policy": "online_masked_window",
            "empirical_forward_cdf_id": "empirical_forward_cdf",
            "margin_sample_count": (
                [margin.count for margin in self.fit_state.margins]
                if self.fit_state is not None
                else None
            ),
            "uniform_clip_count": self.uniform_clip_count,
            "latent_corr_condition_number": (
                float(np.linalg.cond(self.fit_state.correlation))
                if self.fit_state is not None
                else None
            ),
            "history_window": self.history_window,
            "minimum_pair_support": self.minimum_pair_support,
            "refit_interval_steps": self.refit_interval_steps,
            "fit_ready": self.fit_state is not None,
            "fit_commit_count": self.fit_commit_count,
            "fit_commit_rejected_nonfinite": self.fit_commit_rejected_nonfinite,
            "state_digest": self.fit_state.state_digest if self.fit_state else None,
            "fit_state_sha256": self.fit_state.state_digest if self.fit_state else None,
            "warmup_steps": int(self.runtime.expected_warmup_observations),
            "margin_insufficient_support_total": int(self.margin_insufficient_support.sum()),
            "margin_insufficient_support_max": int(self.margin_insufficient_support.max()),
            "pair_insufficient_support_total": int(self.pair_insufficient_support.sum()),
            "pair_insufficient_support_max": int(self.pair_insufficient_support.max()),
            "conditional_pair_mean_variance_mean": self.last_conditional_pair_mean_variance,
            "conditional_sample_standard_error": self.last_conditional_sample_standard_error,
            "conditional_sample_standard_error_max": self.last_conditional_sample_standard_error_max,
            "unconditional_variance_diag": variance_diag,
            "unconditional_variance_diag_available": variance_diag is not None,
            "unconditional_variance_trace": variance_trace,
            "covariance_psd_applicability": {
                "applicability": "not_applicable",
                "reason": "non_gaussian_fit",
            },
            "classical_estimator_backend": "scipy_fp64_host_required",
            "classical_host_execution_required": True,
            "classical_estimator_d2h_bytes": total_d2h,
            "classical_estimator_h2d_bytes": total_h2d,
            **flat_summary,
            "host_operation_summary": operation_summary,
            "host_telemetry_digest": hashlib.sha256(
                json.dumps(self.host_telemetry, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }


__all__ = ["StudentTCopulaEstimator", "StudentTFitState"]
