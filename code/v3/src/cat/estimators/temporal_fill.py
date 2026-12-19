"""Small temporal-fill estimator ablations."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from cat.common import CATConfigurationError
from cat.kernels import build
from cat.kernels.registration import require_registered_ops

from .base import EstimateResult, Estimator, _EstimatorRuntime, require_cuda_tensor
from cat.options import EstimatorOptions


class TemporalFillEstimator(Estimator):
    """Base implementation surface for exact-observation temporal fills."""

    method_name = "temporal_fill"

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Allocate per-coordinate CUDA state for one temporal-fill method."""

        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        if dimension <= 0:
            raise CATConfigurationError(f"{self.method_name} dimension must be positive.")
        if not torch.cuda.is_available():
            raise CATConfigurationError(f"{self.method_name} requires CUDA; CPU fallback is unsupported.")
        self.device = runtime.device
        if self.device.type != "cuda":
            raise CATConfigurationError(f"{self.method_name} device must be CUDA.")
        build.ensure_lowrank_extension_loaded(
            runtime.source_root,
            runtime.extension_build_dir,
        )
        self.fatal_selector_status = (
            runtime.fatal_selector_status
            if runtime.fatal_selector_status is not None
            else torch.zeros((), dtype=torch.int32, device=self.device)
        )
        self.fatal_estimator_status = (
            fatal_status
            if fatal_status is not None
            else torch.zeros((), dtype=torch.int32, device=self.device)
        )
        self.estimate_out = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.first_failed_step = torch.full((), -1, dtype=torch.int64, device=self.device)

    def estimate(self, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any, *, step: int) -> EstimateResult:
        """Fill dormant values from committed temporal state."""

        del A, g_A
        require_cuda_tensor(n_A, dtype=torch.int64, ndim=0, min_numel=1, name="active_count")
        require_cuda_tensor(S, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="S")
        require_cuda_tensor(n_S, dtype=torch.int64, ndim=0, min_numel=1, name="dormant_count")
        self._query_active(n_A, S, n_S, step)
        return self._result(self.estimate_out)

    def observe(self, A: Any, n_A: Any, g_A: Any, *, step: int) -> None:
        """Update temporal state from exact active observations only."""

        require_cuda_tensor(A, dtype=torch.int64, ndim=1, min_numel=self.dimension, name="A")
        require_cuda_tensor(n_A, dtype=torch.int64, ndim=0, min_numel=1, name="active_count")
        require_cuda_tensor(g_A, dtype=torch.float32, ndim=1, min_numel=self.dimension, name="g_A")
        self._observe_active(A, n_A, g_A, step)

    def _variance(self) -> None:
        """Return no variance score for temporal-fill ablations."""

        return None

    def _variance_at(self, indices: Any) -> None:
        """Return no indexed variance for temporal-fill ablations."""

        return None

    def _psd_report(self) -> Mapping[str, Any] | None:
        """Return no PSD report for temporal-fill ablations."""

        return None

    def report(self) -> Mapping[str, Any]:
        """Return estimator-owned identity facts.

        Returns:
            Estimator name and coordinate dimension.
        """

        return {
            "estimator_name": self.method_name,
            "dimension": self.dimension,
        }

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return an owned temporal-fill state snapshot at a quiescent boundary.

        Returns:
            CPU tensors for the committed estimator state plus public report fields.
        """

        return {
            "format_version": "cat_temporal_fill_state_v1",
            "estimator_name": self.method_name,
            "dimension": self.dimension,
            "state": self._snapshot_fields(),
            "report": dict(self.report()),
        }

    def _snapshot_fields(self) -> Mapping[str, Any]:
        """Return subclass-owned computational state tensors as CPU copies."""

        return {}

    def _query_active(self, n_A: Any, S: Any, n_S: Any, step: int) -> None:
        """Submit a counted query using the concrete estimator's state."""
        raise CATConfigurationError(f"{self.method_name} has no direct query implementation.")

    def _observe_active(self, A: Any, n_A: Any, g_A: Any, step: int) -> None:
        """Implement the observe active operation for the supplied inputs."""
        raise CATConfigurationError(f"{self.method_name} has no direct observation implementation.")


class LastExactEstimator(TemporalFillEstimator):
    """Reuse each coordinate's last committed exact value."""

    method_name = "last_exact"

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Initialise the LastExactEstimator from the supplied arguments."""
        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        require_registered_ops(("last_exact_observe_compact_out", "last_exact_query_compact_out"))
        self.last_value = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.observed = torch.zeros(dimension, dtype=torch.bool, device=self.device)

    def _query_active(self, n_A: Any, S: Any, n_S: Any, step: int) -> None:
        """Implement the query active operation for the supplied inputs."""
        torch.ops.CAT.last_exact_query_compact_out(self.last_value, self.observed, n_A, S, n_S,
            self.estimate_out, self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _observe_active(self, A: Any, n_A: Any, g_A: Any, step: int) -> None:
        """Implement the observe active operation for the supplied inputs."""
        torch.ops.CAT.last_exact_observe_compact_out(self.last_value, self.observed, A, n_A, g_A,
            self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _snapshot_fields(self) -> Mapping[str, Any]:
        """Return LastExact committed state tensors."""

        return {
            "last_value": self.last_value.detach().cpu().clone(),
            "observed": self.observed.detach().cpu().clone(),
        }


class CumulativeMeanEstimator(TemporalFillEstimator):
    """Use each coordinate's committed cumulative exact mean."""

    method_name = "cumulative_mean"

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Initialise the CumulativeMeanEstimator from the supplied arguments."""
        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        require_registered_ops(("cumulative_mean_observe_compact_out", "cumulative_mean_query_compact_out"))
        self.mean = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.count = torch.zeros(dimension, dtype=torch.int64, device=self.device)

    def _query_active(self, n_A: Any, S: Any, n_S: Any, step: int) -> None:
        """Implement the query active operation for the supplied inputs."""
        torch.ops.CAT.cumulative_mean_query_compact_out(self.mean, n_A, S, n_S,
            self.estimate_out, self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _observe_active(self, A: Any, n_A: Any, g_A: Any, step: int) -> None:
        """Implement the observe active operation for the supplied inputs."""
        torch.ops.CAT.cumulative_mean_observe_compact_out(self.mean, self.count, A, n_A, g_A,
            self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _snapshot_fields(self) -> Mapping[str, Any]:
        """Return cumulative-mean committed state tensors."""

        return {
            "mean": self.mean.detach().cpu().clone(),
            "count": self.count.detach().cpu().clone(),
        }


class EMAEstimator(TemporalFillEstimator):
    """Use each coordinate's committed exponential moving average."""

    method_name = "ema"
    decay = 0.9

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Initialise the EMAEstimator from the supplied arguments."""
        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        require_registered_ops(("ema_observe_compact_out", "ema_query_compact_out"))
        self.ema = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.observed = torch.zeros(dimension, dtype=torch.bool, device=self.device)

    def _query_active(self, n_A: Any, S: Any, n_S: Any, step: int) -> None:
        """Implement the query active operation for the supplied inputs."""
        torch.ops.CAT.ema_query_compact_out(self.ema, self.observed, n_A, S, n_S,
            self.estimate_out, self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _observe_active(self, A: Any, n_A: Any, g_A: Any, step: int) -> None:
        """Implement the observe active operation for the supplied inputs."""
        torch.ops.CAT.ema_observe_compact_out(self.ema, self.observed, A, n_A, g_A, self.decay,
            self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _snapshot_fields(self) -> Mapping[str, Any]:
        """Return EMA committed state tensors."""

        return {
            "ema": self.ema.detach().cpu().clone(),
            "observed": self.observed.detach().cpu().clone(),
        }


class MaxLookbackMeanEstimator(TemporalFillEstimator):
    """Use a bounded committed exact-value lookback mean."""

    method_name = "max_lookback_mean"
    lookback_observations = 8

    def __init__(
        self,
        dimension: int,
        *,
        options: EstimatorOptions,
        runtime: _EstimatorRuntime,
        fatal_status: Any | None = None,
    ) -> None:
        """Initialise the MaxLookbackMeanEstimator from the supplied arguments."""
        super().__init__(dimension, options=options, runtime=runtime, fatal_status=fatal_status)
        require_registered_ops(("max_lookback_mean_observe_compact_out", "max_lookback_mean_query_compact_out"))
        self.history = torch.zeros((dimension, self.lookback_observations), dtype=torch.float32, device=self.device)
        self.running_sum = torch.zeros(dimension, dtype=torch.float32, device=self.device)
        self.write_position = torch.zeros(dimension, dtype=torch.int64, device=self.device)
        self.valid_count = torch.zeros(dimension, dtype=torch.int64, device=self.device)

    def _query_active(self, n_A: Any, S: Any, n_S: Any, step: int) -> None:
        """Implement the query active operation for the supplied inputs."""
        torch.ops.CAT.max_lookback_mean_query_compact_out(self.running_sum, self.valid_count, n_A, S, n_S,
            self.estimate_out, self.fatal_selector_status, self.fatal_estimator_status, self.first_failed_step, int(step))

    def _observe_active(self, A: Any, n_A: Any, g_A: Any, step: int) -> None:
        """Implement the observe active operation for the supplied inputs."""
        torch.ops.CAT.max_lookback_mean_observe_compact_out(
            self.history,
            self.running_sum,
            self.write_position,
            self.valid_count,
            A,
            n_A,
            g_A,
            self.lookback_observations,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            self.first_failed_step,
            int(step),
        )

    def _snapshot_fields(self) -> Mapping[str, Any]:
        """Return max-lookback committed state tensors."""

        return {
            "history": self.history.detach().cpu().clone(),
            "running_sum": self.running_sum.detach().cpu().clone(),
            "write_position": self.write_position.detach().cpu().clone(),
            "valid_count": self.valid_count.detach().cpu().clone(),
        }
