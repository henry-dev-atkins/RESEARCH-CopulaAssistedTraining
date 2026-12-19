"""Frozen warmup historical mean estimator for generated-gradient diagnostics."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from cat.common import CATConfigurationError
from cat.kernels import build
from cat.kernels.registration import require_registered_ops

from .base import EstimateResult, Estimator, _EstimatorRuntime, require_cuda_tensor
from cat.options import EstimatorOptions


class WarmupHistoricalMeanEstimator(Estimator):
    """Accumulate full-active warmup means, then serve a frozen mean vector."""

    variance_score_available = False

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Allocate CUDA mean state and enforce a positive warmup horizon."""

        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if not torch.cuda.is_available():
            raise CATConfigurationError("WarmupHistoricalMeanEstimator requires CUDA; CPU fallback is unsupported.")
        self.device = runtime.device
        if self.device.type != "cuda":
            raise CATConfigurationError("WarmupHistoricalMeanEstimator device must be CUDA.")
        self.expected_warmup_observations = int(runtime.expected_warmup_observations)
        if self.expected_warmup_observations <= 0:
            raise CATConfigurationError("WarmupHistoricalMeanEstimator requires a positive warmup count.")
        build.ensure_lowrank_extension_loaded(
            runtime.source_root,
            runtime.extension_build_dir,
        )
        require_registered_ops(("warmup_mean_observe_compact_out", "compact_indexed_values_copy_out"))
        self.fatal_estimator_status = (
            fatal_status
            if fatal_status is not None
            else torch.zeros((), dtype=torch.int32, device=self.device)
        )
        self.mean = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.estimate_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.domain_size = torch.tensor(dimension, dtype=torch.int64, device=self.device)
        self.first_failed_step = torch.full((), -1, dtype=torch.int64, device=self.device)
        self.warmup_count_device = torch.zeros((), dtype=torch.int64, device=self.device)
        self._warmup_count = 0

    @property
    def frozen(self) -> bool:
        """Return whether the declared warmup mean is complete."""

        return self._warmup_count >= self.expected_warmup_observations

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Return the frozen warmup mean for dormant coordinates."""

        del A, n_A, g_A
        require_cuda_tensor(S, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="S")
        require_cuda_tensor(n_S, dtype=torch.int64, ndim=0, min_numel=1, name="dormant_count")
        self.estimate_out.zero_()
        if not self.frozen:
            torch._assert_async(n_S == 0)
            return self._result(self.estimate_out)
        torch.ops.CAT.compact_indexed_values_copy_out(
            self.mean,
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
        """Update only during declared full-active warmup, then validate as no-op."""

        del step
        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(n_A, dtype=torch.int64, ndim=0, min_numel=1, name="active_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")
        if self.frozen:
            return
        next_count = self._warmup_count + 1
        torch.ops.CAT.warmup_mean_observe_compact_out(self.mean, A, n_A, g_A, next_count)
        self._warmup_count = next_count
        self.warmup_count_device.fill_(next_count)

    def _variance(self) -> None:
        """Return no variance score for this diagnostic estimator."""

        return None

    def _variance_at(self, indices: Any) -> None:
        """Return no indexed variance for this diagnostic estimator."""

        del indices
        return None

    def _psd_report(self) -> Mapping[str, Any] | None:
        """Return warmup completion diagnostics."""

        return {
            "warmup_count": self._warmup_count,
            "expected_warmup_observations": self.expected_warmup_observations,
            "frozen": self.frozen,
        }

    def report(self) -> Mapping[str, Any]:
        """Return warmup progress facts without launching device work."""

        return self._psd_report() or {}

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return an owned copy of the warmup mean and counters."""

        return {
            "mean": self.mean.detach().clone(),
            "warmup_count": self._warmup_count,
            "expected_warmup_observations": self.expected_warmup_observations,
            "frozen": self.frozen,
        }
