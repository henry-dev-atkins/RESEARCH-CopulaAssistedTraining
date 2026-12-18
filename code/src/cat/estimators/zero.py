"""Literal-zero dormant estimator."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from .base import EstimateResult, Estimator, require_cuda_tensor


class ZeroEstimator(Estimator):
    """Represent every dormant value as a logical zero sentinel."""

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Return no value tensor for the logical-zero dormant stream."""

        del step
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(S, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="S")
        require_cuda_tensor(n_A, dtype=torch.int64, min_numel=1, name="active_count")
        require_cuda_tensor(n_S, dtype=torch.int64, min_numel=1, name="dormant_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")
        return self._result(None, semantics="logical_zero")

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Validate lifecycle externally; Zero has no fitted state."""

        del step
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(n_A, dtype=torch.int64, min_numel=1, name="active_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")

    def _variance(self) -> None:
        """Return no variance because Zero has no uncertainty model."""

        return None

    def _variance_at(self, indices: Any) -> None:
        """Return no coordinate variance for the literal-zero estimator."""

        return None

    def _psd_report(self) -> Mapping[str, Any] | None:
        """Return no PSD report because Zero has no covariance state."""

        return None

    def report(self) -> Mapping[str, Any]:
        """Return the literal-zero estimator facts."""

        return {
            "variance_score_available": self.variance_score_available,
            "conditional_variance_available": self.conditional_variance_available,
        }

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return the empty state of the literal-zero estimator."""

        return {}
