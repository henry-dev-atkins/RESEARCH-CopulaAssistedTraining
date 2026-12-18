"""Analytic known-law conditional estimator for synthetic diagnostics."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from cat.common import CATConfigurationError
from cat.kernels import build
from cat.kernels.registration import require_registered_ops

from .base import EstimateResult, Estimator, _EstimatorRuntime, require_cuda_tensor
from cat.options import EstimatorOptions


class KnownLawConditionalEstimator(Estimator):
    """Query the protocol's immutable analytic mean and covariance."""

    variance_score_available = False
    conditional_variance_available = True

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Store the immutable analytic covariance and query buffers."""

        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if not torch.cuda.is_available():
            raise CATConfigurationError("KnownLawConditionalEstimator requires CUDA; CPU fallback is unsupported.")
        self.device = runtime.device
        if self.device.type != "cuda":
            raise CATConfigurationError("KnownLawConditionalEstimator device must be CUDA.")
        law = options.analytic_gaussian
        covariance = law.covariance if law is not None else None
        if covariance is None:
            raise CATConfigurationError("KnownLawConditionalEstimator requires analytic Gaussian covariance.")
        if not isinstance(covariance, torch.Tensor):
            covariance = torch.as_tensor(
                covariance,
                dtype=torch.float32,
                device=self.device,
            ).contiguous()
        require_cuda_tensor(
            covariance,
            dtype=torch.float32,
            ndim=2,
            min_numel=dimension * dimension,
            name="known_law_covariance",
        )
        if tuple(covariance.shape) != (dimension, dimension):
            raise CATConfigurationError("known_law_covariance must have shape [dimension, dimension].")
        build.ensure_lowrank_extension_loaded(
            runtime.source_root,
            runtime.extension_build_dir,
        )
        require_registered_ops(("known_law_conditional_prepare_out", "known_law_conditional_finalize_out"))
        self.covariance = covariance.clone()
        self.write_conditional_variance = bool(runtime.write_conditional_variance)
        self.fatal_estimator_status = (
            fatal_status
            if fatal_status is not None
            else torch.zeros((), dtype=torch.int32, device=self.device)
        )
        self.estimate_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.conditional_out = (
            torch.zeros(dimension, dtype=torch.float32, device=self.device)
            if self.write_conditional_variance
            else torch.empty(0, dtype=torch.float32, device=self.device)
        )
        self.marginal_variance = torch.diagonal(self.covariance).contiguous()
        self.system_matrix = torch.empty((dimension, dimension), dtype=torch.float32, device=self.device)
        self.mean_rhs = torch.empty(dimension, dtype=torch.float32, device=self.device)
        self.covariance_rhs = torch.empty((dimension, dimension), dtype=torch.float32, device=self.device)
        self.mean_solution = torch.empty(dimension, dtype=torch.float32, device=self.device)
        self.covariance_solution = torch.empty((dimension, dimension), dtype=torch.float32, device=self.device)
        self.mean_solve_info = torch.empty((), dtype=torch.int32, device=self.device)
        self.covariance_solve_info = torch.empty((), dtype=torch.int32, device=self.device)

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Return the analytic conditional dormant mean."""

        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(S, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="S")
        require_cuda_tensor(n_A, dtype=torch.int64, ndim=0, min_numel=1, name="active_count")
        require_cuda_tensor(n_S, dtype=torch.int64, ndim=0, min_numel=1, name="dormant_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")
        self.estimate_out.zero_()
        if self.write_conditional_variance:
            self.conditional_out.zero_()
        torch.ops.CAT.known_law_conditional_prepare_out(
            self.covariance,
            A,
            n_A,
            g_A,
            self.system_matrix,
            self.mean_rhs,
            self.covariance_rhs,
        )
        torch.linalg.solve_ex(
            self.system_matrix,
            self.mean_rhs,
            check_errors=False,
            out=(self.mean_solution, self.mean_solve_info),
        )
        torch._assert_async(self.mean_solve_info == 0)
        torch.linalg.solve_ex(
            self.system_matrix,
            self.covariance_rhs,
            check_errors=False,
            out=(self.covariance_solution, self.covariance_solve_info),
        )
        torch._assert_async(self.covariance_solve_info == 0)
        torch._assert_async(torch.isfinite(self.mean_solution).all())
        torch._assert_async(torch.isfinite(self.covariance_solution).all())
        torch.ops.CAT.known_law_conditional_finalize_out(
            self.covariance,
            A,
            n_A,
            S,
            n_S,
            self.mean_solution,
            self.covariance_solution,
            self.estimate_out,
            self.conditional_out,
            self.write_conditional_variance,
        )
        return self._result(self.estimate_out)

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Validate lifecycle externally; the analytic law does not fit."""

        del step
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(n_A, dtype=torch.int64, ndim=0, min_numel=1, name="active_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")

    def _variance(self) -> Any:
        """Return the immutable analytic marginal variance."""

        return self.marginal_variance

    def _variance_at(self, indices: Any) -> Any:
        """Return analytic marginal variance at selected indices."""

        require_cuda_tensor(indices, dtype=torch.int64, ndim=1, name="indices")
        return self.marginal_variance.index_select(0, indices)

    def _psd_report(self) -> Mapping[str, Any] | None:
        """Return analytic covariance qualification facts."""

        return {
            "dimension": self.dimension,
            "covariance_trace": self.marginal_variance.sum(),
            "variance_score_available": self.variance_score_available,
            "conditional_variance_available": True,
        }

    def report(self) -> Mapping[str, Any]:
        """Return the analytic covariance capability facts."""

        return self._psd_report() or {}

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return owned copies of the immutable analytic covariance state."""

        return {
            "covariance": self.covariance.detach().clone(),
            "marginal_variance": self.marginal_variance.detach().clone(),
        }
