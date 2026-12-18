"""Masked online fixed-depth vine-copula estimator."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any, Mapping

import numpy as np
import torch
from scipy import optimize, special, stats

from cat.common import CATConfigurationError
from cat.distributions.empirical import EmpiricalMargin, immutable_array
from cat.distributions.vine import VineCopulaDistribution

from .base import EstimateResult, Estimator, _EstimatorRuntime
from cat.options import EstimatorOptions


@dataclass(frozen=True)
class VineFitState:
    """One immutable complete finite depth-two vine fit."""

    order: tuple[int, ...]
    margins: tuple[EmpiricalMargin | None, ...]
    tree1_families: tuple[str, ...]
    tree1_parameters: np.ndarray
    tree2_families: tuple[str, ...]
    tree2_parameters: np.ndarray
    tree1_bic: tuple[dict[str, float | None], ...]
    tree2_bic: tuple[dict[str, float | None], ...]
    tree1_support: np.ndarray
    tree2_support: np.ndarray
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


def _gaussian_log_copula_density(u: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Implement the gaussian log copula density operation for the supplied inputs."""
    x = stats.norm.ppf(u)
    y = stats.norm.ppf(v)
    denominator = 1.0 - rho * rho
    return -0.5 * np.log(denominator) - (
        rho * rho * (x * x + y * y) - 2.0 * rho * x * y
    ) / (2.0 * denominator)


def _student_log_copula_density(u: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    """Implement the student log copula density operation for the supplied inputs."""
    df = 5.0
    x = stats.t.ppf(u, df=df)
    y = stats.t.ppf(v, df=df)
    denominator = 1.0 - rho * rho
    quadratic = (x * x - 2.0 * rho * x * y + y * y) / denominator
    log_joint = (
        special.gammaln((df + 2.0) / 2.0)
        - special.gammaln(df / 2.0)
        - np.log(df * np.pi)
        - 0.5 * np.log(denominator)
        - ((df + 2.0) / 2.0) * np.log1p(quadratic / df)
    )
    log_univariate_x = (
        special.gammaln((df + 1.0) / 2.0)
        - special.gammaln(df / 2.0)
        - 0.5 * np.log(df * np.pi)
        - ((df + 1.0) / 2.0) * np.log1p((x * x) / df)
    )
    log_univariate_y = (
        special.gammaln((df + 1.0) / 2.0)
        - special.gammaln(df / 2.0)
        - 0.5 * np.log(df * np.pi)
        - ((df + 1.0) / 2.0) * np.log1p((y * y) / df)
    )
    return log_joint - log_univariate_x - log_univariate_y


def _fit_parameter(u: np.ndarray, v: np.ndarray, family: str) -> tuple[float, float] | None:
    """Implement the fit parameter operation for the supplied inputs."""
    if family == "independence":
        return 0.0, 0.0

    if family == "gaussian":
        x = stats.norm.ppf(u)
        y = stats.norm.ppf(v)

        def density(rho: float) -> np.ndarray:
            """Return the density result for the supplied inputs."""
            denominator = 1.0 - rho * rho
            return -0.5 * np.log(denominator) - (
                rho * rho * (x * x + y * y) - 2.0 * rho * x * y
            ) / (2.0 * denominator)

    else:
        df = 5.0
        x = stats.t.ppf(u, df=df)
        y = stats.t.ppf(v, df=df)
        log_univariate_x = (
            special.gammaln((df + 1.0) / 2.0)
            - special.gammaln(df / 2.0)
            - 0.5 * np.log(df * np.pi)
            - ((df + 1.0) / 2.0) * np.log1p((x * x) / df)
        )
        log_univariate_y = (
            special.gammaln((df + 1.0) / 2.0)
            - special.gammaln(df / 2.0)
            - 0.5 * np.log(df * np.pi)
            - ((df + 1.0) / 2.0) * np.log1p((y * y) / df)
        )

        def density(rho: float) -> np.ndarray:
            """Return the density result for the supplied inputs."""
            denominator = 1.0 - rho * rho
            quadratic = (x * x - 2.0 * rho * x * y + y * y) / denominator
            log_joint = (
                special.gammaln((df + 2.0) / 2.0)
                - special.gammaln(df / 2.0)
                - np.log(df * np.pi)
                - 0.5 * np.log(denominator)
                - ((df + 2.0) / 2.0) * np.log1p(quadratic / df)
            )
            return log_joint - log_univariate_x - log_univariate_y

    def objective(rho_value: float) -> float:
        """Return the objective result for the supplied inputs."""
        values = density(float(rho_value))
        if not np.isfinite(values).all():
            return float("inf")
        return -float(values.sum(dtype=np.float64))

    result = optimize.minimize_scalar(
        objective,
        method="bounded",
        bounds=(-0.95, 0.95),
        options={"xatol": 1.0e-8, "maxiter": 256},
    )
    if not bool(result.success) or not np.isfinite(result.fun) or not np.isfinite(result.x):
        return None
    return float(result.x), -float(result.fun)


def _select_family(u: np.ndarray, v: np.ndarray) -> tuple[str, float] | None:
    """Implement the select family operation for the supplied inputs."""
    sample_count = int(u.size)
    candidates: list[tuple[float, int, str, float]] = [(0.0, 0, "independence", 0.0)]
    for order, family in ((1, "gaussian"), (2, "student_t")):
        fitted = _fit_parameter(u, v, family)
        if fitted is None:
            continue
        rho, log_likelihood = fitted
        bic = -2.0 * log_likelihood + np.log(float(sample_count))
        if np.isfinite(bic):
            candidates.append((float(bic), order, family, rho))
    if not candidates:
        return None
    minimum = min(candidate[0] for candidate in candidates)
    eligible = [candidate for candidate in candidates if candidate[0] <= minimum + 1.0e-12]
    _, _, family, parameter = min(eligible, key=lambda candidate: candidate[1])
    return family, parameter


def _family_bic_scores(u: np.ndarray, v: np.ndarray) -> dict[str, float | None]:
    """Return the fixed candidate-family BIC values used by family selection."""

    sample_count = int(u.size)
    scores: dict[str, float | None] = {
        "independence": 0.0,
        "gaussian": None,
        "student_t": None,
    }
    for family in ("gaussian", "student_t"):
        fitted = _fit_parameter(u, v, family)
        if fitted is None:
            continue
        _, log_likelihood = fitted
        bic = -2.0 * log_likelihood + np.log(float(sample_count))
        if np.isfinite(bic):
            scores[family] = float(bic)
    return scores


def _digest_state(
    order: tuple[int, ...],
    margins: tuple[EmpiricalMargin | None, ...],
    tree1_families: tuple[str, ...],
    tree1_parameters: np.ndarray,
    tree2_families: tuple[str, ...],
    tree2_parameters: np.ndarray,
    observation_count: int,
) -> str:
    """Implement the digest state operation for the supplied inputs."""
    hasher = hashlib.sha256()
    hasher.update(b"vine_copula_fit_v1\0")
    hasher.update(np.asarray(order, dtype="<i8").tobytes())
    hasher.update(int(observation_count).to_bytes(8, "little", signed=False))
    for margin in margins:
        if margin is None:
            hasher.update(b"none\0")
        else:
            hasher.update(margin.values.tobytes(order="C"))
    hasher.update("\0".join(tree1_families).encode("utf-8"))
    hasher.update(np.asarray(tree1_parameters, dtype="<f8").tobytes())
    hasher.update("\0".join(tree2_families).encode("utf-8"))
    hasher.update(np.asarray(tree2_parameters, dtype="<f8").tobytes())
    return hasher.hexdigest()


def _support_summary(support: np.ndarray | None, prefix: str) -> dict[str, float | None]:
    """Implement the support summary operation for the supplied inputs."""
    if support is None or support.size == 0:
        return {
            f"{prefix}_support_min": None,
            f"{prefix}_support_q25": None,
            f"{prefix}_support_median": None,
            f"{prefix}_support_q75": None,
            f"{prefix}_support_q95": None,
        }
    values = np.asarray(support, dtype=np.float64)
    return {
        f"{prefix}_support_min": float(np.min(values)),
        f"{prefix}_support_q25": float(np.quantile(values, 0.25, method="linear")),
        f"{prefix}_support_median": float(np.quantile(values, 0.50, method="linear")),
        f"{prefix}_support_q75": float(np.quantile(values, 0.75, method="linear")),
        f"{prefix}_support_q95": float(np.quantile(values, 0.95, method="linear")),
    }


class VineCopulaEstimator(Estimator):
    """Own the masked rings, frozen families, and online edge refits."""

    variance_score_available = False

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Allocate the fixed host state and capacity-d device result buffers."""

        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if dimension < 3:
            raise CATConfigurationError("vine copula requires at least three coordinates")
        self.distribution = VineCopulaDistribution()
        self.device = runtime.device
        if self.device.type != "cuda":
            raise CATConfigurationError("vine copula requires CUDA; CPU fallback is unsupported")
        if not torch.cuda.is_available():
            raise CATConfigurationError("vine copula requires the configured CUDA device")
        vine = options.vine_copula
        distribution_options = runtime.distribution
        if vine is None:
            raise CATConfigurationError("vine copula requires vine estimator options.")
        if distribution_options is None or distribution_options.vine_copula is None:
            raise CATConfigurationError("vine copula requires vine distribution options.")
        vine_distribution = distribution_options.vine_copula
        self.root_seed = int(runtime.seed)
        self.history_window = int(vine.history_window)
        self.minimum_edge_support = int(vine.minimum_edge_support)
        self.uniform_clip = float(vine_distribution.uniform_clip)
        self.conditional_samples = int(vine_distribution.conditional_samples)
        self.parameter_refit_interval_steps = int(vine.parameter_refit_interval_steps)
        self.family_refit_interval_steps = int(vine.family_refit_interval_steps)
        self.truncation_depth = int(vine_distribution.truncation_depth)
        self.student_pair_df = float(vine_distribution.student_pair_df)
        self.family_selection_observations = int(
            runtime.family_selection_observations
            if runtime.family_selection_observations is not None
            else runtime.expected_warmup_observations
        )
        self.order = runtime.vine_order or tuple(range(dimension))
        if sorted(self.order) != list(range(dimension)):
            raise CATConfigurationError("vine_order must be a permutation of the managed coordinates")
        if self.history_window != 256 or self.minimum_edge_support != 16:
            raise CATConfigurationError("vine history/support contract must be 256/16")
        if self.uniform_clip != 1.0e-6 or self.conditional_samples != 64:
            raise CATConfigurationError("vine clipping/sampling contract mismatch")
        if self.parameter_refit_interval_steps != 1 or self.family_refit_interval_steps != 0:
            raise CATConfigurationError("vine refit intervals must be parameter=1 and family=0")
        if self.truncation_depth != 2 or self.student_pair_df != 5.0:
            raise CATConfigurationError("vine depth and Student pair df must be 2 and 5")
        if self.family_selection_observations != 256:
            raise CATConfigurationError("vine family selection occurs at the 256-observation warmup boundary")

        self.X = np.zeros((self.history_window, dimension), dtype=np.float64)
        self.M = np.zeros((self.history_window, dimension), dtype=np.bool_)
        self.step_id = np.full(self.history_window, -1, dtype=np.int64)
        self._next_row = 0
        self._retained_rows = 0
        self.observation_count = 0
        self.fit_state: VineFitState | None = None
        self.margin_insufficient_support = np.zeros(dimension, dtype=np.int64)
        self.tree1_insufficient_support = np.zeros(dimension - 1, dtype=np.int64)
        self.tree2_insufficient_support = np.zeros(dimension - 2, dtype=np.int64)
        self.fit_commit_count = 0
        self.warmup_edge_support_min: float | None = None
        self.parameter_refit_count = 0
        self.fit_commit_rejected_nonfinite = 0
        self.fit_evidence_step: int | None = None
        self.fit_evidence_valid: bool | None = None
        self.fit_evidence_invalid_steps: list[int] = []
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
        self.host_telemetry: list[dict[str, Any]] = []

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
            raise CATConfigurationError("vine query counts must partition the managed domain")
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
            self.unconditional_out[:count].copy_(
                self._variance_host[:count], non_blocking=True
            )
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
        """Return the prior-fit seeded inverse-h conditional sample mean."""

        if self.fit_state is None or not self.fit_state.fit_ready:
            return self._result(None, semantics="logical_zero")
        if self._distribution_query(A, n_A, S, n_S, g_A, step=step) is None:
            return self._result(None, semantics="logical_zero")
        return self._result(self.mean_out)

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Append one masked row and atomically commit the next finite edge state."""

        _synchronise(self.device)
        started = time.perf_counter_ns()
        n_active = _count(n_A, name="active_count")
        if n_active == 0:
            return
        if n_active < 0 or n_active > self.dimension:
            raise CATConfigurationError("vine active count is out of range")
        active_indices = np.asarray(A[:n_active].detach().cpu(), dtype=np.int64)
        active_values = np.asarray(g_A[:n_active].detach().cpu(), dtype=np.float64)
        if active_indices.size != np.unique(active_indices).size:
            raise CATConfigurationError("vine observations contain duplicate indices")
        if not np.isfinite(active_values).all():
            raise CATConfigurationError("vine observations must be finite")
        row = self._next_row
        self.X[row].fill(0.0)
        self.M[row].fill(False)
        self.X[row, active_indices] = active_values
        self.M[row, active_indices] = True
        self.step_id[row] = int(step)
        self._next_row = (row + 1) % self.history_window
        self._retained_rows = min(self._retained_rows + 1, self.history_window)
        self.observation_count += 1
        fit_commit_count_before = self.fit_commit_count
        rejected_before = self.fit_commit_rejected_nonfinite
        self._refit()
        self.fit_evidence_step = int(step)
        if self.fit_commit_rejected_nonfinite > rejected_before:
            self.fit_evidence_valid = False
            self.fit_evidence_invalid_steps.append(int(step))
        elif self.fit_commit_count > fit_commit_count_before:
            self.fit_evidence_valid = True
        else:
            self.fit_evidence_valid = None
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

    def _uniforms(self, rows: np.ndarray, coordinate: int, margin: EmpiricalMargin) -> np.ndarray:
        """Implement the uniforms operation for the supplied inputs."""
        return margin.forward(self.X[rows, coordinate], clip=self.uniform_clip)

    def _refit(self) -> None:
        """Implement the refit operation for the supplied inputs."""
        previous = self.fit_state
        if previous is None and self.observation_count < self.family_selection_observations:
            return
        margins: list[EmpiricalMargin | None] = list(previous.margins) if previous else [None] * self.dimension
        for coordinate in range(self.dimension):
            mask = self.M[:, coordinate]
            support = int(mask.sum())
            if support >= self.minimum_edge_support:
                margins[coordinate] = EmpiricalMargin.fit(self.X[mask, coordinate])
            else:
                self.margin_insufficient_support[coordinate] += 1
        if any(margin is None for margin in margins):
            return

        uniform_cache = tuple(
            None
            if margin is None
            else margin.forward(self.X[:, coordinate], clip=self.uniform_clip)
            for coordinate, margin in enumerate(margins)
        )

        initial = previous is None
        tree1_families = list(previous.tree1_families) if previous else [""] * (self.dimension - 1)
        tree1_parameters = (
            np.array(previous.tree1_parameters, dtype=np.float64, copy=True)
            if previous
            else np.zeros(self.dimension - 1, dtype=np.float64)
        )
        tree1_bic = [dict(values) for values in previous.tree1_bic] if previous else [{} for _ in range(self.dimension - 1)]
        tree1_support = np.zeros(self.dimension - 1, dtype=np.int64)
        for edge in range(self.dimension - 1):
            first = self.order[edge]
            second = self.order[edge + 1]
            rows = np.flatnonzero(self.M[:, first] & self.M[:, second])
            tree1_support[edge] = rows.size
            if initial and rows.size != self.family_selection_observations:
                return
            if rows.size < self.minimum_edge_support:
                self.tree1_insufficient_support[edge] += 1
                continue
            u = uniform_cache[first][rows]
            v = uniform_cache[second][rows]
            if initial:
                tree1_bic[edge] = _family_bic_scores(u, v)
                fitted = _select_family(u, v)
            else:
                parameter_fit = _fit_parameter(u, v, tree1_families[edge])
                fitted = None if parameter_fit is None else (tree1_families[edge], parameter_fit[0])
            if fitted is None or not np.isfinite(fitted[1]):
                self.fit_commit_rejected_nonfinite += 1
                return
            tree1_families[edge], tree1_parameters[edge] = fitted

        tree2_families = list(previous.tree2_families) if previous else [""] * (self.dimension - 2)
        tree2_parameters = (
            np.array(previous.tree2_parameters, dtype=np.float64, copy=True)
            if previous
            else np.zeros(self.dimension - 2, dtype=np.float64)
        )
        tree2_bic = [dict(values) for values in previous.tree2_bic] if previous else [{} for _ in range(self.dimension - 2)]
        tree2_support = np.zeros(self.dimension - 2, dtype=np.int64)
        for edge in range(self.dimension - 2):
            left = self.order[edge]
            middle = self.order[edge + 1]
            right = self.order[edge + 2]
            rows = np.flatnonzero(self.M[:, left] & self.M[:, middle] & self.M[:, right])
            tree2_support[edge] = rows.size
            if initial and rows.size != self.family_selection_observations:
                return
            if rows.size < self.minimum_edge_support:
                self.tree2_insufficient_support[edge] += 1
                continue
            pseudo_left = self.distribution.h_function(
                uniform_cache[left][rows], uniform_cache[middle][rows],
                family=tree1_families[edge], parameters=tree1_parameters[edge],
            )
            pseudo_right = self.distribution.h_function(
                uniform_cache[right][rows], uniform_cache[middle][rows],
                family=tree1_families[edge + 1], parameters=tree1_parameters[edge + 1],
            )
            if initial:
                tree2_bic[edge] = _family_bic_scores(pseudo_left, pseudo_right)
                fitted = _select_family(pseudo_left, pseudo_right)
            else:
                parameter_fit = _fit_parameter(
                    pseudo_left,
                    pseudo_right,
                    tree2_families[edge],
                )
                fitted = None if parameter_fit is None else (tree2_families[edge], parameter_fit[0])
            if fitted is None or not np.isfinite(fitted[1]):
                self.fit_commit_rejected_nonfinite += 1
                return
            tree2_families[edge], tree2_parameters[edge] = fitted

        try:
            if not all(family in {"independence", "gaussian", "student_t"} for family in tree1_families):
                raise ValueError("incomplete tree-one families")
            if not all(family in {"independence", "gaussian", "student_t"} for family in tree2_families):
                raise ValueError("incomplete tree-two families")
            variances = np.fromiter(
                (float(margin.variance) for margin in margins),
                dtype=np.float64,
                count=self.dimension,
            )
            numeric = np.concatenate((tree1_parameters, tree2_parameters, variances))
            if not np.isfinite(numeric).all():
                raise ValueError("non-finite vine fit")
            committed_margins = tuple(margins)
            committed_tree1_parameters = immutable_array(tree1_parameters)
            committed_tree2_parameters = immutable_array(tree2_parameters)
            committed_tree1_support = immutable_array(tree1_support, dtype=np.int64)
            committed_tree2_support = immutable_array(tree2_support, dtype=np.int64)
            committed_variances = immutable_array(variances)
            digest = _digest_state(
                self.order,
                committed_margins,
                tuple(tree1_families),
                committed_tree1_parameters,
                tuple(tree2_families),
                committed_tree2_parameters,
                self.observation_count,
            )
            self.fit_state = VineFitState(
                order=self.order,
                margins=committed_margins,
                tree1_families=tuple(tree1_families),
                tree1_parameters=committed_tree1_parameters,
                tree2_families=tuple(tree2_families),
                tree2_parameters=committed_tree2_parameters,
                tree1_bic=tuple(tree1_bic),
                tree2_bic=tuple(tree2_bic),
                tree1_support=committed_tree1_support,
                tree2_support=committed_tree2_support,
                marginal_variances=committed_variances,
                fit_ready=True,
                observation_count=self.observation_count,
                state_digest=digest,
            )
            variance_array = np.asarray(committed_variances, dtype=np.float32)
            if variance_array.shape != (self.dimension,):
                raise CATConfigurationError("Vine marginal variance shape changed during fit")
            self._variance_host.copy_(torch.from_numpy(variance_array))
            self.variance_buffer.copy_(self._variance_host, non_blocking=True)
            self.fit_commit_count += 1
            if previous is not None:
                self.parameter_refit_count += 1
            else:
                self.warmup_edge_support_min = float(min(np.min(tree1_support), np.min(tree2_support)))
        except (ValueError, FloatingPointError):
            self.fit_commit_rejected_nonfinite += 1

    def _variance(self) -> torch.Tensor | None:
        """Return committed marginal variance; selector use remains disabled."""

        return self.variance_buffer if self.fit_state is not None else None

    def _variance_at(self, indices: Any) -> torch.Tensor | None:
        """Return committed indexed marginal variance for factual diagnostics."""

        if self.fit_state is None:
            return None
        return self.variance_buffer.index_select(0, indices)

    def _psd_report(self) -> None:
        """Vine fits do not emit LowRank/PSD evidence."""

        return None

    def report(self) -> Mapping[str, Any]:
        """Return the committed fit and telemetry through the public estimator API."""

        return self._fit_report()

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return an owned CPU snapshot of the bounded ring and committed fit."""

        state = self.fit_state
        return {
            "format_version": "cat_vine_copula_state_v1",
            "estimator_name": "vine_copula",
            "dimension": self.dimension,
            "history_window": self.history_window,
            "minimum_edge_support": self.minimum_edge_support,
            "uniform_clip": self.uniform_clip,
            "conditional_samples": self.conditional_samples,
            "truncation_depth": self.truncation_depth,
            "student_pair_df": self.student_pair_df,
            "order": tuple(self.order),
            "X": self.X.copy(),
            "M": self.M.copy(),
            "step_id": self.step_id.copy(),
            "next_row": self._next_row,
            "retained_rows": self._retained_rows,
            "observation_count": self.observation_count,
            "fit_state": (
                {
                    "order": state.order,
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
                    "tree1_families": state.tree1_families,
                    "tree1_parameters": state.tree1_parameters.copy(),
                    "tree2_families": state.tree2_families,
                    "tree2_parameters": state.tree2_parameters.copy(),
                    "tree1_bic": tuple(dict(values) for values in state.tree1_bic),
                    "tree2_bic": tuple(dict(values) for values in state.tree2_bic),
                    "tree1_support": state.tree1_support.copy(),
                    "tree2_support": state.tree2_support.copy(),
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
        """Return fixed-family, support, state, and host telemetry evidence."""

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
        state = self.fit_state
        variance_diag = (
            [float(value) for value in state.marginal_variances]
            if state is not None
            else None
        )
        variance_trace = (
            float(np.asarray(state.marginal_variances, dtype=np.float64).sum())
            if state is not None
            else None
        )
        tree1_support = state.tree1_support if state else None
        tree2_support = state.tree2_support if state else None
        tree1_summary = _support_summary(tree1_support, "tree1")
        tree2_summary = _support_summary(tree2_support, "tree2")
        order_digest = hashlib.sha256(np.asarray(self.order, dtype="<i8").tobytes()).hexdigest()
        pair_families = (
            list(state.tree1_families) + list(state.tree2_families)
            if state is not None
            else None
        )
        pair_parameters = (
            [float(value) for value in state.tree1_parameters]
            + [float(value) for value in state.tree2_parameters]
            if state is not None
            else None
        )
        bic_by_edge = [*state.tree1_bic, *state.tree2_bic] if state is not None else None
        return {
            "estimator_family": "vine_copula",
            "pair_families": (
                sorted(set(state.tree1_families + state.tree2_families))
                if state is not None
                else None
            ),
            "tree1_families": list(state.tree1_families) if state is not None else None,
            "tree2_families": list(state.tree2_families) if state is not None else None,
            "student_pair_degrees_of_freedom": self.student_pair_df,
            "conditional_samples": self.conditional_samples,
            "vine_order_sha256": order_digest,
            "truncation_depth": self.truncation_depth,
            "pair_family_by_edge": pair_families,
            "pair_parameter_by_edge": pair_parameters,
            "bic_by_edge_and_family": bic_by_edge,
            "fit_policy": "online_masked_vine",
            "empirical_forward_cdf_id": "empirical_forward_cdf",
            "history_window": self.history_window,
            "minimum_edge_support": self.minimum_edge_support,
            "parameter_refit_interval_steps": 1,
            "family_refit_interval_steps": 0,
            "fit_ready": state is not None,
            "fit_commit_count": self.fit_commit_count,
            "parameter_refit_count": self.parameter_refit_count,
            "online_fit_commit_count": self.parameter_refit_count,
            "fit_commit_rejected_nonfinite": self.fit_commit_rejected_nonfinite,
            "fit_evidence_step": self.fit_evidence_step,
            "fit_evidence_valid": self.fit_evidence_valid,
            "fit_evidence_invalid_steps": list(self.fit_evidence_invalid_steps),
            "tree1_support": tree1_support.tolist() if tree1_support is not None else None,
            "tree2_support": tree2_support.tolist() if tree2_support is not None else None,
            **tree1_summary,
            **tree2_summary,
            "tree_one_online_support_min": tree1_summary["tree1_support_min"],
            "tree_one_online_support_quantiles": {
                key: tree1_summary[f"tree1_support_{key}"]
                for key in ("q25", "median", "q75", "q95")
            },
            "tree_two_online_support_min": tree2_summary["tree2_support_min"],
            "tree_two_online_support_quantiles": {
                key: tree2_summary[f"tree2_support_{key}"]
                for key in ("q25", "median", "q75", "q95")
            },
            "state_digest": state.state_digest if state else None,
            "fit_state_sha256": state.state_digest if state else None,
            "warmup_edge_support_min": self.warmup_edge_support_min,
            "margin_insufficient_support_total": int(self.margin_insufficient_support.sum()),
            "margin_insufficient_support_max": int(self.margin_insufficient_support.max()),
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


__all__ = ["VineCopulaEstimator", "VineFitState"]
