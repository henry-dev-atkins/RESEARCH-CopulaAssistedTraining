"""History-SVD ridge estimator used by its declared diagnostic protocol."""

from __future__ import annotations

from math import isfinite, sqrt
from typing import Any, Mapping

import torch

from cat.common import CATConfigurationError
from cat.kernels import build
from cat.kernels.registration import require_registered_ops

from .base import EstimateResult, Estimator, _EstimatorRuntime, require_cuda_tensor
from cat.options import EstimatorOptions


class HistorySVDRidgeEstimator(Estimator):
    """Fit a masked-history truncated SVD/ridge predictor on CUDA."""

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Initialise the HistorySVDRidgeEstimator from the supplied arguments."""
        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if not torch.cuda.is_available():
            raise CATConfigurationError("HistorySVDRidgeEstimator requires CUDA; CPU fallback is unsupported.")
        self.device = runtime.device
        if self.device.type != "cuda":
            raise CATConfigurationError("HistorySVDRidgeEstimator device must be CUDA.")
        history = options.history
        if history is None:
            raise CATConfigurationError("HistorySVDRidgeEstimator requires history options.")
        self.history_length = int(history.history_length)
        self.rank = int(history.rank)
        self.ridge = float(history.ridge)
        if self.history_length < 2 or self.rank < 1 or self.rank >= self.history_length:
            raise CATConfigurationError("History-SVD settings violate 2 <= history_length and 1 <= rank < history_length.")
        if not isfinite(self.ridge) or self.ridge <= 0.0:
            raise CATConfigurationError("History-SVD ridge must be finite and positive.")
        self.write_conditional_variance = bool(runtime.write_conditional_variance)
        self.write_unconditional_variance = bool(runtime.write_unconditional_variance)
        build.ensure_lowrank_extension_loaded(
            runtime.source_root,
            runtime.extension_build_dir,
        )
        required_ops = [
            "history_svd_observe_compact_out",
            "history_svd_active_projection_out",
            "compact_indexed_values_copy_out",
        ]
        if self.write_conditional_variance:
            required_ops.append("history_svd_conditional_variance_out")
        require_registered_ops(tuple(required_ops))
        self.X = torch.zeros((self.history_length, dimension), dtype=torch.float32, device=self.device)
        self.M = torch.zeros((self.history_length, dimension), dtype=torch.bool, device=self.device)
        self.mean_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.prediction_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.estimate_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.domain_size = torch.tensor(dimension, dtype=torch.int64, device=self.device)
        self.first_failed_step = torch.full((), -1, dtype=torch.int64, device=self.device)
        self.conditional_out = (
            torch.zeros(dimension, dtype=torch.float32, device=self.device)
            if self.write_conditional_variance
            else torch.empty(0, dtype=torch.float32, device=self.device)
        )
        self.unconditional_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.fatal_estimator_status = (
            fatal_status
            if fatal_status is not None
            else torch.zeros((), dtype=torch.int32, device=self.device)
        )
        self.history_factor = torch.zeros((dimension, self.rank), dtype=torch.float32, device=self.device)
        self.active_factor = torch.zeros((dimension, self.rank), dtype=torch.float32, device=self.device)
        self.active_residual = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self._next_row = 0
        self._retained_rows = 0
        self._observation_count = 0
        self._history_fit_observation_count = -1
        self._history_numerical_rank_device = torch.zeros((), dtype=torch.int64, device=self.device)
        jitter_values = [0.0]
        if options.psd is not None and options.psd.on_failure == "rescue":
            jitter = options.psd.jitter_initial
            while jitter <= options.psd.jitter_max:
                jitter_values.append(jitter)
                jitter *= options.psd.jitter_multiplier
        self._ridge_jitter_values = torch.tensor(
            jitter_values, dtype=torch.float32, device=self.device
        )
        self._ridge_jitters_host = tuple(float(value) for value in jitter_values)
        self._ridge_identity = torch.eye(dimension, dtype=torch.float32, device=self.device)
        self._ridge_candidates = torch.empty(
            (len(jitter_values), dimension, dimension), dtype=torch.float32, device=self.device
        )
        self._ridge_factors = torch.empty_like(self._ridge_candidates)
        self._ridge_info = torch.empty(len(jitter_values), dtype=torch.int32, device=self.device)
        self._ridge_success = torch.empty(len(jitter_values), dtype=torch.bool, device=self.device)

    def _solve_active_system(
        self,
        active_factor: torch.Tensor,
        active_residual: torch.Tensor,
        *,
        return_inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Solve the active ridge system and optionally return ridge times its inverse."""

        self._validate_active_factor(active_factor)
        require_cuda_tensor(active_residual, dtype=torch.float32, ndim=1, name="active_residual")
        if active_factor.shape[1] < 1:
            raise CATConfigurationError("History-SVD active system requires positive factor rank.")
        if active_factor.shape[0] != active_residual.numel():
            raise CATConfigurationError("History-SVD active factor and residual lengths must match.")
        K = active_factor.transpose(0, 1).matmul(active_factor)
        K.diagonal().add_(self.ridge)
        rhs = active_factor.transpose(0, 1).matmul(active_residual)
        cholesky = self._factor_ridge(K)
        q = torch.cholesky_solve(rhs.unsqueeze(1), cholesky).squeeze(1)
        inverse: torch.Tensor | None = None
        if return_inverse:
            inverse = self.ridge * torch.cholesky_inverse(cholesky)
        return q, inverse

    def _active_system_inverse(self, active_factor: torch.Tensor) -> torch.Tensor:
        """Return ridge times the inverse of the current active ridge system."""

        self._validate_active_factor(active_factor)
        if active_factor.shape[1] < 1:
            raise CATConfigurationError("History-SVD active system requires positive factor rank.")
        K = active_factor.transpose(0, 1).matmul(active_factor)
        K.diagonal().add_(self.ridge)
        return self.ridge * torch.cholesky_inverse(self._factor_ridge(K))

    @staticmethod
    def _validate_active_factor(active_factor: torch.Tensor) -> None:
        """Implement the validate active factor operation for the supplied inputs."""
        if not isinstance(active_factor, torch.Tensor):
            raise CATConfigurationError("active_factor must be a torch.Tensor.")
        if not active_factor.is_cuda:
            raise CATConfigurationError("active_factor must be a CUDA tensor; CPU fallback is unsupported.")
        if active_factor.dtype != torch.float32 or active_factor.ndim != 2:
            raise CATConfigurationError("active_factor must be a CUDA float32 matrix.")

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Return dormant predictions from the current masked-history state."""

        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(S, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="S")
        require_cuda_tensor(n_A, dtype=torch.int64, min_numel=1, name="active_count")
        require_cuda_tensor(n_S, dtype=torch.int64, min_numel=1, name="dormant_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=1, name="g_A")
        self.estimate_out.zero_()
        if self.write_conditional_variance:
            self.conditional_out.zero_()
        self._fit_current(A, n_A, g_A, S, n_S)
        torch.ops.CAT.compact_indexed_values_copy_out(
            self.prediction_out,
            S,
            n_S,
            self.domain_size,
            self.estimate_out,
            self.fatal_estimator_status,
            self.first_failed_step,
            int(step),
        )
        return self._result(self.estimate_out)

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Commit exact active values into the masked history ring."""

        del step
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(n_A, dtype=torch.int64, min_numel=1, name="active_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")
        torch.ops.CAT.history_svd_observe_compact_out(self.X[self._next_row], self.M[self._next_row], A, n_A, g_A)
        self._next_row = (self._next_row + 1) % self.history_length
        self._retained_rows = min(self.history_length, self._retained_rows + 1)
        self._observation_count += 1

    def _variance(self) -> Any:
        """Return the last fitted unconditional diagonal variance."""

        return self.unconditional_out

    def _variance_at(self, indices: Any) -> Any:
        """Return last fitted unconditional variance at counted indices."""

        require_cuda_tensor(indices, dtype=torch.int64, ndim=1, name="indices")
        return self.unconditional_out.index_select(0, indices)

    def _psd_report(self) -> Mapping[str, Any]:
        """Return History-specific scalar diagnostics for terminal export."""

        return {
            "retained_history_rows": self._retained_rows,
            "exact_observation_count_min": self._exact_observation_count_min(),
            "history_numerical_rank": self._numerical_rank_for_report(),
            "history_length": self.history_length,
            "ridge": self.ridge,
            "fatal_estimator_status": self.fatal_estimator_status,
        }

    def _summary_metrics(self) -> dict[str, Any]:
        """Return JSON-safe History diagnostics for completed run metrics."""

        counts = self.M[: self._retained_rows].sum(dim=0) if self._retained_rows else None
        quantiles: tuple[float | None, ...]
        if counts is None:
            quantiles = (None, None, None)
        else:
            q = torch.quantile(counts.to(torch.float32), torch.tensor([0.0, 0.5, 1.0], device=self.device))
            quantiles = tuple(float(value) for value in q.detach().cpu().tolist())
        return {
            "retained_history_rows": self._retained_rows,
            "exact_observation_count_min": self._exact_observation_count_min(),
            "exact_observation_count_quantiles": quantiles,
            "history_numerical_rank": self._numerical_rank_for_report(),
            "history_length": self.history_length,
            "ridge": self.ridge,
        }

    def report(self) -> Mapping[str, Any]:
        """Return scalar History facts at a synchronised report boundary."""

        return {
            "estimator_name": "history_svd_ridge",
            "estimator_role": "ablation",
            "dimension": self.dimension,
            "history_length": self.history_length,
            "rank_configured": self.rank,
            "ridge": self.ridge,
            "observation_count": self._observation_count,
            "fatal_estimator_status": int(self.fatal_estimator_status.detach().cpu().item()),
            **self._summary_metrics(),
        }

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return the bounded committed History state as an owned CPU snapshot."""

        return {
            "format_version": "cat_history_svd_ridge_state_v1",
            "estimator_name": "history_svd_ridge",
            "estimator_role": "ablation",
            "dimension": self.dimension,
            "history_length": self.history_length,
            "rank": self.rank,
            "ridge": self.ridge,
            "X": self.X.detach().cpu().clone(),
            "M": self.M.detach().cpu().clone(),
            "history_factor": self.history_factor.detach().cpu().clone(),
            "mean": self.mean_out.detach().cpu().clone(),
            "next_row": self._next_row,
            "retained_rows": self._retained_rows,
            "observation_count": self._observation_count,
            "history_fit_observation_count": self._history_fit_observation_count,
            "history_numerical_rank": self._numerical_rank_for_report(),
            "report": dict(self.report()),
        }

    def _fit_current(
        self,
        A: Any,
        n_A: Any,
        g_A: Any,
        S: Any,
        n_S: Any,
    ) -> None:
        """Implement the fit current operation for the supplied inputs."""
        B = self._fit_history_factor()
        active_factor = self.active_factor
        self.active_factor.zero_()
        self.active_residual.zero_()
        torch.ops.CAT.history_svd_active_projection_out(B, self.mean_out, A, n_A, g_A, active_factor, self.active_residual)
        q, scaled_inverse = self._solve_active_system(
            active_factor,
            self.active_residual,
            return_inverse=self.write_conditional_variance,
        )
        self.prediction_out.copy_(self.mean_out + B.matmul(q))
        if self.write_conditional_variance:
            if scaled_inverse is None:
                raise CATConfigurationError("History conditional variance requires the active-system inverse.")
            torch.ops.CAT.history_svd_conditional_variance_out(
                B,
                scaled_inverse.contiguous(),
                S,
                n_S,
                self.conditional_out,
            )

    def _fit_history_factor(self) -> torch.Tensor:
        """Implement the fit history factor operation for the supplied inputs."""
        if self._retained_rows < 2:
            raise CATConfigurationError("insufficient_history_support")
        if self._history_fit_observation_count == self._observation_count:
            return self.history_factor
        X = self.X[: self._retained_rows]
        M = self.M[: self._retained_rows]
        counts = M.sum(dim=0)
        torch._assert_async(
            (counts >= 2).all(),
            "insufficient_history_support",
        )
        self.mean_out.copy_((X * M.to(dtype=X.dtype)).sum(dim=0) / counts.to(dtype=X.dtype))
        Y = torch.where(M, X, self.mean_out.unsqueeze(0))
        C = Y - self.mean_out.unsqueeze(0)
        _, singular, Vh = torch.linalg.svd(C, full_matrices=False)
        factor_columns = min(self.rank, singular.numel())
        tolerance = max(C.shape) * torch.finfo(C.dtype).eps * singular[0]
        retained = singular[:factor_columns] > tolerance
        scale = torch.where(
            retained,
            singular[:factor_columns] / sqrt(float(self._retained_rows - 1)),
            torch.zeros_like(singular[:factor_columns]),
        )
        B = Vh[:factor_columns, :].transpose(0, 1).contiguous() * scale.unsqueeze(0)
        self.history_factor.zero_()
        self.history_factor[:, :factor_columns].copy_(B)
        self._history_numerical_rank_device.copy_(retained.sum())
        self.unconditional_out.copy_(self.history_factor.square().sum(dim=1))
        self._history_fit_observation_count = self._observation_count
        return self.history_factor

    def _retained_rank(self, singular: torch.Tensor, centred: torch.Tensor) -> int:
        """Implement the retained rank operation for the supplied inputs."""
        del singular, centred
        return self.rank

    def _numerical_rank_for_report(self) -> int:
        """Implement the numerical rank for report operation for the supplied inputs."""
        return int(self._history_numerical_rank_device.detach().cpu().item())

    def _factor_ridge(self, K: torch.Tensor) -> torch.Tensor:
        """Implement the factor ridge operation for the supplied inputs."""
        psd = self.options.psd
        if psd is None:
            raise CATConfigurationError("history_svd_ridge_psd_options_missing")
        if psd.on_failure not in {"fail", "rescue"}:
            raise CATConfigurationError("history_svd_ridge_cholesky_failure_policy_invalid")
        dimension = K.shape[0]
        if K.ndim != 2 or K.shape[1] != dimension or dimension > self.dimension:
            raise CATConfigurationError("history_svd_ridge_system_shape_invalid")
        candidate_count = self._ridge_jitter_values.numel()
        identity = self._ridge_identity[:dimension, :dimension]
        for index in range(candidate_count):
            candidate = self._ridge_candidates[index, :dimension, :dimension]
            factor = self._ridge_factors[index, :dimension, :dimension]
            candidate.copy_(K)
            candidate.add_(identity, alpha=self._ridge_jitters_host[index])
            torch.linalg.cholesky_ex(
                candidate,
                check_errors=False,
                out=(factor, self._ridge_info[index]),
            )
        torch.eq(self._ridge_info, 0, out=self._ridge_success)
        successful = self._ridge_success
        torch._assert_async(
            successful.any(),
            "history_svd_ridge_cholesky_failed",
        )
        first_success = successful.to(dtype=torch.int64).argmax()
        return self._ridge_factors[first_success, :dimension, :dimension]

    def _exact_observation_count_min(self) -> int:
        """Implement the exact observation count min operation for the supplied inputs."""
        if self._retained_rows == 0:
            return 0
        counts = self.M[: self._retained_rows].sum(dim=0)
        return int(counts.min().detach().cpu().item())
