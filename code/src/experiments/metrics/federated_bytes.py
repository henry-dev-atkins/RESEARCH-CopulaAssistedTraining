"""Deterministic serialized federated payload accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import math
from types import MappingProxyType
from typing import Literal

PayloadKind = Literal[
    "client_values",
    "client_indices",
    "client_metadata",
    "client_bn",
    "server_model",
    "server_bn",
    "server_estimator",
]

FEDERATED_COMPONENT_FIELDS: tuple[str, ...] = (
    "client_value_bytes",
    "client_index_bytes",
    "client_metadata_bytes",
    "client_bn_bytes",
    "server_model_bytes",
    "server_bn_bytes",
    "server_estimator_bytes",
)

FEDERATED_PAYLOAD_KINDS: tuple[str, ...] = (
    "client_values",
    "client_indices",
    "client_metadata",
    "client_bn",
    "server_model",
    "server_bn",
    "server_estimator",
)

_COMPONENT_BY_KIND: dict[str, str] = {
    "client_values": "client_value_bytes",
    "client_indices": "client_index_bytes",
    "client_metadata": "client_metadata_bytes",
    "client_bn": "client_bn_bytes",
    "server_model": "server_model_bytes",
    "server_bn": "server_bn_bytes",
    "server_estimator": "server_estimator_bytes",
}


@dataclass
class FederatedByteCounter:
    """Count serialized payload bytes at every declared communication barrier."""

    client_value_bytes: int = 0
    client_index_bytes: int = 0
    client_metadata_bytes: int = 0
    client_bn_bytes: int = 0
    server_model_bytes: int = 0
    server_bn_bytes: int = 0
    server_estimator_bytes: int = 0
    cumulative_client_message_count: int = 0
    cumulative_model_downlink_copy_count: int = 0
    cumulative_estimator_state_tensor_count: int = 0
    _by_kind: dict[PayloadKind, int] = field(default_factory=dict)
    _barriers: list[dict[str, object]] = field(default_factory=list)
    _checkpoints: list[dict[str, object]] = field(default_factory=list)
    _model_frame_digests: list[dict[str, str]] = field(default_factory=list)
    _bn_frame_digests: list[dict[str, str]] = field(default_factory=list)
    _estimator_frame_digests: list[dict[str, str]] = field(default_factory=list)
    _protocol_work: list[dict[str, object]] = field(default_factory=list)
    _finalised: bool = False
    _sealed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Seal public totals after dataclass construction."""
        object.__setattr__(self, "_sealed", True)

    @property
    def by_kind(self) -> MappingProxyType:
        """Return an immutable payload-kind view."""
        return MappingProxyType(self._by_kind)

    @property
    def barriers(self) -> tuple[dict[str, object], ...]:
        """Return copied barrier evidence."""
        return tuple(dict(row) for row in self._barriers)

    @property
    def checkpoints(self) -> tuple[dict[str, object], ...]:
        """Return copied checkpoint evidence."""
        return tuple(dict(row) for row in self._checkpoints)

    @property
    def model_frame_digests(self) -> tuple[dict[str, str], ...]:
        """Return copied model digest evidence."""
        return tuple(dict(row) for row in self._model_frame_digests)

    @property
    def bn_frame_digests(self) -> tuple[dict[str, str], ...]:
        """Return copied batch-normalisation digest evidence."""
        return tuple(dict(row) for row in self._bn_frame_digests)

    @property
    def estimator_frame_digests(self) -> tuple[dict[str, str], ...]:
        """Return copied estimator digest evidence."""
        return tuple(dict(row) for row in self._estimator_frame_digests)

    @property
    def protocol_work(self) -> tuple[dict[str, object], ...]:
        """Return copied protocol-work evidence."""
        return tuple(dict(row) for row in self._protocol_work)

    def __setattr__(self, name: str, value: object) -> None:
        """Reject direct replacement of counter totals after construction."""
        if (
            name in FEDERATED_COMPONENT_FIELDS
            or name in {
                "cumulative_client_message_count",
                "cumulative_model_downlink_copy_count",
                "cumulative_estimator_state_tensor_count",
            }
        ) and getattr(self, "_sealed", False):
            raise AttributeError(f"{name} is owned by FederatedByteCounter")
        object.__setattr__(self, name, value)

    def reset(self) -> None:
        """Reset all cumulative state for a new trajectory."""

        for field_name in FEDERATED_COMPONENT_FIELDS:
            object.__setattr__(self, field_name, 0)
        object.__setattr__(self, "cumulative_client_message_count", 0)
        object.__setattr__(self, "cumulative_model_downlink_copy_count", 0)
        object.__setattr__(self, "cumulative_estimator_state_tensor_count", 0)
        self._by_kind.clear()
        self._barriers.clear()
        self._checkpoints.clear()
        self._model_frame_digests.clear()
        self._bn_frame_digests.clear()
        self._estimator_frame_digests.clear()
        self._protocol_work.clear()
        self._finalised = False

    def record_payload(
        self,
        *,
        barrier: str,
        kind: PayloadKind,
        payload: bytes,
    ) -> None:
        """Count exact serialized bytes for one barrier and payload kind."""

        self._require_mutable()
        if not barrier:
            raise ValueError("federated byte barrier must be non-empty")
        if kind not in FEDERATED_PAYLOAD_KINDS:
            raise ValueError(f"unknown federated payload kind: {kind}")
        byte_count = len(payload)
        component_field = _COMPONENT_BY_KIND[kind]
        object.__setattr__(self, component_field, int(getattr(self, component_field)) + byte_count)
        self._by_kind[kind] = self._by_kind.get(kind, 0) + byte_count
        if kind == "client_metadata":
            object.__setattr__(self, "cumulative_client_message_count", self.cumulative_client_message_count + 1)
        elif kind == "server_model":
            object.__setattr__(self, "cumulative_model_downlink_copy_count", self.cumulative_model_downlink_copy_count + 1)
        elif kind == "server_estimator":
            object.__setattr__(self, "cumulative_estimator_state_tensor_count", self.cumulative_estimator_state_tensor_count + 1)
        payload_sha256 = sha256(payload).hexdigest()
        self._barriers.append(
            {
                "barrier": barrier,
                "kind": kind,
                "component_field": component_field,
                "payload_bytes": byte_count,
                "payload_sha256": payload_sha256,
                "serialization_buffer_reconciles": True,
            }
        )
        digest_row = {"barrier": barrier, "sha256": payload_sha256}
        if kind == "server_model":
            self._model_frame_digests.append(digest_row)
        elif kind in {"client_bn", "server_bn"}:
            self._bn_frame_digests.append(digest_row)
        elif kind == "server_estimator":
            self._estimator_frame_digests.append(digest_row)

    def record_protocol_work(
        self,
        *,
        round_id: int,
        completed_steps: int,
        record_ordinal: int,
        payload_bytes: int,
        replay_message_count: int,
        wall_time_ms: float,
        gpu_time_ms: float | None,
        gpu_time_error: str | None,
        phase_wall_time_ms: dict[str, float],
        phase_gpu_ms: dict[str, float],
    ) -> None:
        """Record one completed round's factual replay and barrier work."""

        self._require_mutable()
        counters = {
            "round_id": round_id,
            "completed_steps": completed_steps,
            "record_ordinal": record_ordinal,
            "payload_bytes": payload_bytes,
            "replay_message_count": replay_message_count,
        }
        if any(type(value) is not int or value < 0 for value in counters.values()):
            raise ValueError("federated protocol counters must be exact non-negative integers")
        if not isinstance(wall_time_ms, float) or wall_time_ms < 0:
            raise ValueError("federated protocol wall time must be a non-negative float")
        if gpu_time_ms is not None and not isinstance(gpu_time_ms, float):
            raise ValueError("federated protocol GPU time must be a float or None")
        if set(phase_wall_time_ms) != {
            "replay_models",
            "aggregate_models",
            "observe_server",
            "serialize_transfer",
        }:
            raise ValueError("federated protocol wall phases are incomplete")
        if any(not isinstance(value, float) or value < 0 for value in phase_wall_time_ms.values()):
            raise ValueError("federated protocol wall phases must be non-negative floats")
        if any(not isinstance(value, float) for value in phase_gpu_ms.values()):
            raise ValueError("federated protocol GPU phases must be floats")
        invalid = []
        if gpu_time_ms is None:
            invalid.append("gpu_time_ms=unavailable")
        elif not math.isfinite(gpu_time_ms) or gpu_time_ms < 0:
            invalid.append(f"gpu_time_ms={gpu_time_ms}")
            gpu_time_ms = None
        safe_phases = {}
        for phase, value in phase_gpu_ms.items():
            if not math.isfinite(value) or value < 0:
                invalid.append(f"{phase}={value}")
            safe_phases[phase] = value if math.isfinite(value) else None
        if gpu_time_ms is not None and phase_gpu_ms and not invalid:
            if not math.isclose(sum(phase_gpu_ms.values()), gpu_time_ms, rel_tol=0.01, abs_tol=0.005):
                invalid.append("phase_gpu_ms=unreconciled")
        if invalid:
            gpu_time_ms = None
            gpu_time_error = "; ".join(filter(None, (gpu_time_error, *invalid)))
        self._protocol_work.append(
            {
                "row_type": "protocol_work",
                "record_ordinal": record_ordinal,
                "round_id": round_id,
                "completed_steps": completed_steps,
                "payload_bytes": payload_bytes,
                "replay_message_count": replay_message_count,
                "wall_time_ms": float(wall_time_ms),
                "gpu_time_ms": None if gpu_time_ms is None else float(gpu_time_ms),
                "gpu_time_error": gpu_time_error,
                "phase_wall_time_ms": dict(phase_wall_time_ms),
                "phase_gpu_ms": safe_phases,
                "flops": None,
                "direct_resources": {"payload_bytes": int(payload_bytes)},
            }
        )

    def checkpoint(
        self,
        *,
        checkpoint_id: str,
        completed_rounds: int,
        completed_steps: int,
    ) -> dict[str, object]:
        """Append and return one spec-shaped cumulative checkpoint snapshot."""

        self._require_mutable()
        if not checkpoint_id:
            raise ValueError("federated checkpoint_id must be non-empty")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (completed_rounds, completed_steps)
        ):
            raise ValueError("federated checkpoint counts must be exact non-negative integers")
        row = {
            "checkpoint_id": checkpoint_id,
            "completed_rounds": completed_rounds,
            "completed_steps": completed_steps,
            **self._scalar_summary(),
        }
        self._checkpoints.append(row)
        return dict(row)

    def summary(self) -> dict[str, object]:
        """Return component and total payload reconciliation."""

        return {
            "format_version": "cat_federated_bytes_summary_v1",
            **self._scalar_summary(),
            "checkpoints": tuple(dict(row) for row in self.checkpoints),
            "protocol_work": tuple(dict(row) for row in self.protocol_work),
        }

    def finalise(self) -> dict[str, object]:
        """Return the final summary and close the counter until reset."""

        summary = self.summary()
        self._finalised = True
        return summary

    finalize = finalise

    def _scalar_summary(self) -> dict[str, object]:
        """Implement the scalar summary operation for the supplied inputs."""
        total = sum(int(getattr(self, field_name)) for field_name in FEDERATED_COMPONENT_FIELDS)
        buffer_total = sum(int(row["payload_bytes"]) for row in self.barriers)
        component_summary = {
            field_name: int(getattr(self, field_name))
            for field_name in FEDERATED_COMPONENT_FIELDS
        }
        return {
            **component_summary,
            "payload_bytes_by_kind": dict(sorted(self.by_kind.items())),
            "federated_payload_bytes": total,
            "barrier_count": len(self.barriers),
            "barriers": tuple(self.barriers),
            "serialized_buffer_digests": tuple(
                {
                    "barrier": row["barrier"],
                    "kind": row["kind"],
                    "payload_bytes": row["payload_bytes"],
                    "payload_sha256": row["payload_sha256"],
                }
                for row in self.barriers
            ),
            "model_frame_digests": tuple(dict(row) for row in self.model_frame_digests),
            "bn_frame_digests": tuple(dict(row) for row in self.bn_frame_digests),
            "estimator_frame_digests": tuple(
                dict(row) for row in self.estimator_frame_digests
            ),
            "protocol_work": tuple(dict(row) for row in self.protocol_work),
            "cumulative_client_message_count": self.cumulative_client_message_count,
            "cumulative_model_downlink_copy_count": (
                self.cumulative_model_downlink_copy_count
            ),
            "cumulative_estimator_state_tensor_count": (
                self.cumulative_estimator_state_tensor_count
            ),
            "component_sum_reconciles": total
            == (
                self.client_value_bytes
                + self.client_index_bytes
                + self.client_metadata_bytes
                + self.client_bn_bytes
                + self.server_model_bytes
                + self.server_bn_bytes
                + self.server_estimator_bytes
            ),
            "serialization_buffer_reconciles": total == buffer_total,
        }

    def _require_mutable(self) -> None:
        """Implement the require mutable operation for the supplied inputs."""
        if self._finalised:
            raise RuntimeError("federated byte counter is finalised; call reset first")
