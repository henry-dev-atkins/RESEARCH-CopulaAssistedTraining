"""MovieLens embedding-path algorithmic byte and throughput accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

def duration_raw_classification(value: float | None) -> str | None:
    """Classify non-finite duration evidence for JSON output."""
    if value is None or isfinite(value):
        return None
    if value != value:
        return "nan"
    return "positive_infinity" if value > 0 else "negative_infinity"


EMBEDDING_COMPONENT_FIELDS: tuple[str, ...] = (
    "embedding_lookup_read_bytes",
    "embedding_update_read_bytes",
    "embedding_write_bytes",
    "embedding_update_stream_bytes",
    "embedding_index_bytes",
    "embedding_metadata_bytes",
)


@dataclass
class EmbeddingByteCounter:
    """Accumulate mutually exclusive factual embedding traffic components."""

    _embedding_lookup_read_bytes: int = 0
    _embedding_update_read_bytes: int = 0
    _embedding_write_bytes: int = 0
    _embedding_update_stream_bytes: int = 0
    _embedding_index_bytes: int = 0
    _embedding_metadata_bytes: int = 0
    completed_step_throughputs: list[float] = field(default_factory=list)
    checkpoints: list[dict[str, object]] = field(default_factory=list)
    _invalid_step_time: bool = False
    _finalised: bool = False

    @property
    def embedding_lookup_read_bytes(self) -> int:
        """Return the setup-owned lookup-read total."""
        return self._embedding_lookup_read_bytes

    @property
    def embedding_update_read_bytes(self) -> int:
        """Return the setup-owned update-read total."""
        return self._embedding_update_read_bytes

    @property
    def embedding_write_bytes(self) -> int:
        """Return the setup-owned write total."""
        return self._embedding_write_bytes

    @property
    def embedding_update_stream_bytes(self) -> int:
        """Return the setup-owned update-stream total."""
        return self._embedding_update_stream_bytes

    @property
    def embedding_index_bytes(self) -> int:
        """Return the setup-owned index total."""
        return self._embedding_index_bytes

    @property
    def embedding_metadata_bytes(self) -> int:
        """Return the setup-owned metadata total."""
        return self._embedding_metadata_bytes

    def reset(self) -> None:
        """Reset all cumulative state for a new trajectory."""

        for field_name in EMBEDDING_COMPONENT_FIELDS:
            object.__setattr__(self, f"_{field_name}", 0)
        self.completed_step_throughputs.clear()
        self.checkpoints.clear()
        self._invalid_step_time = False
        self._finalised = False

    def add(self, field: str, byte_count: int) -> None:
        """Add a non-negative operation-site byte count to one component."""

        self._require_mutable()
        if field not in EMBEDDING_COMPONENT_FIELDS:
            raise ValueError(f"unknown embedding byte counter: {field}")
        if type(byte_count) is not int or byte_count < 0:
            raise ValueError("embedding byte count must be non-negative")
        object.__setattr__(self, f"_{field}", getattr(self, field) + byte_count)

    def record_completed_step(
        self,
        *,
        embedding_total_traffic_bytes: int,
        embedding_cuda_time_seconds: float,
    ) -> None:
        """Record one completed-step effective throughput observation."""

        self._require_mutable()
        if type(embedding_total_traffic_bytes) is not int or embedding_total_traffic_bytes < 0:
            raise ValueError("embedding step traffic bytes must be non-negative")
        if not isfinite(embedding_cuda_time_seconds) or embedding_cuda_time_seconds <= 0.0:
            self._invalid_step_time = True
            return
        throughput = embedding_total_traffic_bytes / embedding_cuda_time_seconds
        if not isfinite(throughput):
            self._invalid_step_time = True
            return
        self.completed_step_throughputs.append(throughput)

    def checkpoint(
        self,
        *,
        checkpoint_id: str,
        completed_steps: int,
        embedding_cuda_time_seconds: float | None,
    ) -> dict[str, object]:
        """Append and return one spec-shaped cumulative checkpoint snapshot."""

        self._require_mutable()
        if type(checkpoint_id) is not str or not checkpoint_id:
            raise ValueError("embedding checkpoint_id must be non-empty")
        if type(completed_steps) is not int or completed_steps < 0:
            raise ValueError("embedding completed_steps must be non-negative")
        row = {
            "checkpoint_id": checkpoint_id,
            "completed_steps": completed_steps,
            **self._scalar_summary(
                embedding_cuda_time_seconds=embedding_cuda_time_seconds
            ),
        }
        self.checkpoints.append(row)
        return dict(row)

    def summary(self, *, embedding_cuda_time_seconds: float | None) -> dict[str, object]:
        """Reconcile components and derive effective device-time throughput."""

        return {
            "format_version": "cat_embedding_bytes_summary_v1",
            **self._scalar_summary(
                embedding_cuda_time_seconds=embedding_cuda_time_seconds
            ),
            "checkpoints": tuple(dict(row) for row in self.checkpoints),
        }

    def finalise(
        self, *, embedding_cuda_time_seconds: float | None
    ) -> dict[str, object]:
        """Return the final summary and close the counter until reset."""

        summary = self.summary(embedding_cuda_time_seconds=embedding_cuda_time_seconds)
        self._finalised = True
        return summary

    finalize = finalise

    def _scalar_summary(
        self, *, embedding_cuda_time_seconds: float | None
    ) -> dict[str, object]:
        """Implement the scalar summary operation for the supplied inputs."""
        total = (
            self.embedding_lookup_read_bytes
            + self.embedding_update_read_bytes
            + self.embedding_write_bytes
            + self.embedding_update_stream_bytes
            + self.embedding_index_bytes
            + self.embedding_metadata_bytes
        )
        throughput: float | None = None
        throughput_reason: str | None = None
        if (
            embedding_cuda_time_seconds is not None
            and isfinite(embedding_cuda_time_seconds)
            and embedding_cuda_time_seconds > 0.0
        ):
            throughput = total / embedding_cuda_time_seconds
            if not isfinite(throughput):
                throughput = None
                throughput_reason = "nonfinite_embedding_throughput"
        else:
            throughput_reason = "zero_or_invalid_embedding_cuda_time"
        peak_throughput: float | None = None
        q95_throughput: float | None = None
        if self.completed_step_throughputs and not self._invalid_step_time:
            peak_throughput = max(self.completed_step_throughputs)
            ordered = sorted(self.completed_step_throughputs)
            rank = 0.95 * (len(ordered) - 1)
            lower = int(rank)
            upper = min(lower + 1, len(ordered) - 1)
            q95_throughput = ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])

        return {
            "embedding_lookup_read_bytes": self.embedding_lookup_read_bytes,
            "embedding_update_read_bytes": self.embedding_update_read_bytes,
            "embedding_write_bytes": self.embedding_write_bytes,
            "embedding_update_stream_bytes": self.embedding_update_stream_bytes,
            "embedding_index_bytes": self.embedding_index_bytes,
            "embedding_metadata_bytes": self.embedding_metadata_bytes,
            "embedding_total_traffic_bytes": total,
            "embedding_cuda_time_seconds": (
                embedding_cuda_time_seconds
                if embedding_cuda_time_seconds is None or isfinite(embedding_cuda_time_seconds)
                else None
            ),
            "embedding_cuda_time_raw_classification": duration_raw_classification(embedding_cuda_time_seconds),
            "embedding_effective_throughput_bytes_per_second": throughput,
            "embedding_peak_effective_throughput_bytes_per_second": peak_throughput,
            "embedding_q95_effective_throughput_bytes_per_second": q95_throughput,
            "embedding_throughput_reason": throughput_reason,
            "component_sum_reconciles": True,
        }

    def _require_mutable(self) -> None:
        """Implement the require mutable operation for the supplied inputs."""
        if self._finalised:
            raise RuntimeError("embedding byte counter is finalised; call reset first")
