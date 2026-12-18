"""Physical and workbook-normalized quantum circuit shot accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

ShotPurpose = Literal["base_loss", "gradient_acquisition", "validation"]

QUANTUM_SHOT_PURPOSES: tuple[str, ...] = (
    "base_loss",
    "gradient_acquisition",
    "validation",
)

_PURPOSE_FIELDS: dict[str, tuple[str, str]] = {
    "base_loss": (
        "quantum_base_loss_circuit_evaluations",
        "quantum_base_loss_shots",
    ),
    "gradient_acquisition": (
        "quantum_gradient_acquisition_circuit_evaluations",
        "quantum_gradient_acquisition_shots",
    ),
    "validation": (
        "quantum_validation_circuit_evaluations",
        "quantum_validation_shots",
    ),
}


def _exact_nonnegative_int(value: object, name: str) -> int:
    """Implement the exact nonnegative int operation for the supplied inputs."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass
class QuantumShotCounter:
    """Count actual circuits/shots and separate workbook gradient shots."""

    shots_per_expectation: int
    _circuit_evaluations: dict[ShotPurpose, int] = field(default_factory=dict)
    _physical_shots: dict[ShotPurpose, int] = field(default_factory=dict)
    _workbook_shifted_evaluations: int = 0
    _workbook_gradient_acquisition_shots: int = 0
    _workbook_gradient_acquisition_selected_count: int = 0
    _workbook_gradient_acquisition_completed_steps: int = 0
    _quantum_probability_scalar_transfer_count: int = 0
    _quantum_probability_scalar_transfer_bytes: int = 0
    _quantum_probability_pre_binomial_clamp_count: int = 0
    _segments: list[dict[str, object]] = field(default_factory=list)
    _checkpoints: list[dict[str, object]] = field(default_factory=list)
    _finalised: bool = False

    @property
    def circuit_evaluations(self) -> MappingProxyType:
        """Return an immutable view of circuit counts."""
        return MappingProxyType(self._circuit_evaluations)

    @property
    def physical_shots(self) -> MappingProxyType:
        """Return an immutable view of physical shot counts."""
        return MappingProxyType(self._physical_shots)

    @property
    def workbook_shifted_evaluations(self) -> int:
        """Return shifted workbook evaluation count."""
        return self._workbook_shifted_evaluations

    @property
    def workbook_gradient_acquisition_shots(self) -> int:
        """Return workbook gradient shot count."""
        return self._workbook_gradient_acquisition_shots

    @property
    def workbook_gradient_acquisition_selected_count(self) -> int:
        """Return selected-coordinate count."""
        return self._workbook_gradient_acquisition_selected_count

    @property
    def workbook_gradient_acquisition_completed_steps(self) -> int:
        """Return completed gradient steps."""
        return self._workbook_gradient_acquisition_completed_steps

    @property
    def quantum_probability_scalar_transfer_count(self) -> int:
        """Return probability scalar transfer count."""
        return self._quantum_probability_scalar_transfer_count

    @property
    def quantum_probability_scalar_transfer_bytes(self) -> int:
        """Return probability scalar transfer bytes."""
        return self._quantum_probability_scalar_transfer_bytes

    @property
    def quantum_probability_pre_binomial_clamp_count(self) -> int:
        """Return probability clamp count."""
        return self._quantum_probability_pre_binomial_clamp_count

    @property
    def segments(self) -> tuple[dict[str, object], ...]:
        """Return immutable segment snapshots."""
        return tuple(dict(row) for row in self._segments)

    @property
    def checkpoints(self) -> tuple[dict[str, object], ...]:
        """Return immutable checkpoint snapshots."""
        return tuple(dict(row) for row in self._checkpoints)

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        self.shots_per_expectation = _exact_nonnegative_int(
            self.shots_per_expectation, "shots_per_expectation"
        )
        if self.shots_per_expectation <= 0:
            raise ValueError("shots_per_expectation must be positive")

    def reset(self) -> None:
        """Reset all cumulative state for a new trajectory."""

        self._circuit_evaluations.clear()
        self._physical_shots.clear()
        object.__setattr__(self, "_workbook_shifted_evaluations", 0)
        object.__setattr__(self, "_workbook_gradient_acquisition_shots", 0)
        object.__setattr__(self, "_workbook_gradient_acquisition_selected_count", 0)
        object.__setattr__(self, "_workbook_gradient_acquisition_completed_steps", 0)
        object.__setattr__(self, "_quantum_probability_scalar_transfer_count", 0)
        object.__setattr__(self, "_quantum_probability_scalar_transfer_bytes", 0)
        object.__setattr__(self, "_quantum_probability_pre_binomial_clamp_count", 0)
        self._segments.clear()
        self._checkpoints.clear()
        self._finalised = False

    def clear_segments(self) -> None:
        """Clear realised segment records while keeping cumulative shot counts."""

        self._require_mutable()
        self._segments.clear()

    def record(self, *, purpose: ShotPurpose, example_count: int) -> None:
        """Record actual examples evaluated for exactly one purpose."""

        self._require_mutable()
        if purpose not in QUANTUM_SHOT_PURPOSES:
            raise ValueError(f"unknown quantum shot purpose: {purpose}")
        evaluations = _exact_nonnegative_int(example_count, "quantum example count")
        shots = evaluations * self.shots_per_expectation
        self._circuit_evaluations[purpose] = (
            self._circuit_evaluations.get(purpose, 0) + evaluations
        )
        self._physical_shots[purpose] = self._physical_shots.get(purpose, 0) + shots

    def record_workbook_gradient(self, *, selected_count: int, steps: int = 1) -> None:
        """Record two shifted evaluations per selected coordinate and step."""

        self._require_mutable()
        selected_count = _exact_nonnegative_int(selected_count, "quantum selected count")
        steps = _exact_nonnegative_int(steps, "quantum steps")
        evaluations = 2 * selected_count * steps
        object.__setattr__(self, "_workbook_shifted_evaluations", self._workbook_shifted_evaluations + evaluations)
        object.__setattr__(self, "_workbook_gradient_acquisition_shots", self._workbook_gradient_acquisition_shots + evaluations * self.shots_per_expectation)
        object.__setattr__(self, "_workbook_gradient_acquisition_selected_count", self._workbook_gradient_acquisition_selected_count + int(selected_count) * int(steps))
        object.__setattr__(self, "_workbook_gradient_acquisition_completed_steps", self._workbook_gradient_acquisition_completed_steps + int(steps))

    def record_host_probability_transfer(
        self,
        *,
        scalar_count: int,
        byte_count: int,
    ) -> None:
        """Record declared CUDA-to-host scalar probability transfer evidence."""

        self._require_mutable()
        scalar_count = _exact_nonnegative_int(scalar_count, "quantum scalar count")
        byte_count = _exact_nonnegative_int(byte_count, "quantum byte count")
        object.__setattr__(self, "_quantum_probability_scalar_transfer_count", self._quantum_probability_scalar_transfer_count + scalar_count)
        object.__setattr__(self, "_quantum_probability_scalar_transfer_bytes", self._quantum_probability_scalar_transfer_bytes + byte_count)

    def record_probability_clamp(self, *, count: int = 1) -> None:
        """Record raw statevector probabilities clamped before binomial sampling."""

        self._require_mutable()
        count = _exact_nonnegative_int(count, "quantum clamp count")
        object.__setattr__(self, "_quantum_probability_pre_binomial_clamp_count", self._quantum_probability_pre_binomial_clamp_count + count)

    def record_segment(
        self,
        *,
        segment: str,
        first_step: int,
        last_step: int,
        selected_count: int,
        completed_steps: int,
        cumulative_gradient_acquisition_shots_at_segment_end: int | None = None,
    ) -> dict[str, object]:
        """Append segment-level workbook shot evidence for downstream joins."""

        self._require_mutable()
        if not segment:
            raise ValueError("quantum segment must be non-empty")
        first_step = _exact_nonnegative_int(first_step, "quantum first step")
        last_step = _exact_nonnegative_int(last_step, "quantum last step")
        selected_count = _exact_nonnegative_int(selected_count, "quantum selected count")
        completed_steps = _exact_nonnegative_int(completed_steps, "quantum completed steps")
        if last_step < first_step:
            raise ValueError("quantum segment step bounds are invalid")
        step_count = completed_steps
        expected_step_count = last_step - first_step + 1
        if step_count != expected_step_count:
            raise ValueError("quantum segment step identity is inconsistent")
        shifted_evaluations_per_step = 2 * selected_count
        gradient_acquisition_shots_per_step = (
            shifted_evaluations_per_step * self.shots_per_expectation
        )
        expected_cumulative = (
            int(self._segments[-1]["cumulative_gradient_acquisition_shots_at_segment_end"])
            if self._segments
            else 0
        ) + step_count * gradient_acquisition_shots_per_step
        supplied_cumulative = (
            self.workbook_gradient_acquisition_shots
            if cumulative_gradient_acquisition_shots_at_segment_end is None
            else _exact_nonnegative_int(
                cumulative_gradient_acquisition_shots_at_segment_end,
                "quantum cumulative gradient shots",
            )
        )
        if supplied_cumulative > self.workbook_gradient_acquisition_shots:
            raise ValueError("quantum segment cumulative shots exceed recorded operations")
        if supplied_cumulative != expected_cumulative:
            raise ValueError("quantum segment cumulative shots are inconsistent")
        row = {
            "segment": segment,
            "first_step": int(first_step),
            "last_step": int(last_step),
            "step_count": step_count,
            "selected_count": int(selected_count),
            "shifted_evaluations_per_step": shifted_evaluations_per_step,
            "gradient_acquisition_shots_per_step": (
                gradient_acquisition_shots_per_step
                if step_count
                else None
            ),
            "cumulative_gradient_acquisition_shots_at_segment_end": (
                supplied_cumulative
            ),
        }
        self._segments.append(row)
        return dict(row)

    def checkpoint(
        self,
        *,
        checkpoint_id: str,
        completed_steps: int,
        selected_count: int | None = None,
    ) -> dict[str, object]:
        """Append and return one spec-shaped cumulative checkpoint snapshot."""

        self._require_mutable()
        if not checkpoint_id:
            raise ValueError("quantum checkpoint_id must be non-empty")
        completed_steps = _exact_nonnegative_int(completed_steps, "quantum completed steps")
        if completed_steps != self.workbook_gradient_acquisition_completed_steps:
            raise ValueError("quantum checkpoint steps do not match recorded operations")
        if selected_count is not None:
            selected_count = _exact_nonnegative_int(selected_count, "quantum selected count")
            if selected_count * completed_steps != self.workbook_gradient_acquisition_selected_count:
                raise ValueError("quantum checkpoint selection does not match recorded operations")
        row = {
            "checkpoint_id": checkpoint_id,
            "completed_steps": completed_steps,
            "selected_count": selected_count,
            **self._scalar_summary(),
        }
        self._checkpoints.append(row)
        return dict(row)

    def summary(self) -> dict[str, object]:
        """Return reconciled physical and workbook-normalized totals."""

        return {
            "format_version": "cat_quantum_shots_summary_v1",
            **self._scalar_summary(),
            "quantum_shot_segments": tuple(dict(row) for row in self.segments),
            "checkpoints": tuple(dict(row) for row in self.checkpoints),
        }

    def finalise(self) -> dict[str, object]:
        """Return the final summary and close the counter until reset."""

        summary = self.summary()
        self._finalised = True
        return summary

    finalize = finalise

    def _scalar_summary(self) -> dict[str, object]:
        """Implement the scalar summary operation for the supplied inputs."""
        physical_total = sum(self.physical_shots.values())
        circuit_total = sum(self.circuit_evaluations.values())
        summary: dict[str, object] = {
            "shots_per_expectation": self.shots_per_expectation,
            "workbook_shifted_evaluations": self.workbook_shifted_evaluations,
            "workbook_cumulative_gradient_acquisition_circuit_evaluations": (
                self.workbook_shifted_evaluations
            ),
            "workbook_gradient_acquisition_shots": (
                self.workbook_gradient_acquisition_shots
            ),
            "workbook_cumulative_gradient_acquisition_shots": (
                self.workbook_gradient_acquisition_shots
            ),
            "workbook_gradient_acquisition_selected_count": (
                self.workbook_gradient_acquisition_selected_count
            ),
            "workbook_gradient_acquisition_completed_steps": (
                self.workbook_gradient_acquisition_completed_steps
            ),
            "quantum_probability_scalar_transfer_count": (
                self.quantum_probability_scalar_transfer_count
            ),
            "quantum_probability_scalar_transfer_bytes": (
                self.quantum_probability_scalar_transfer_bytes
            ),
            "quantum_probability_pre_binomial_clamp_count": (
                self.quantum_probability_pre_binomial_clamp_count
            ),
            "quantum_total_circuit_evaluations": circuit_total,
            "quantum_total_shots": physical_total,
            "quantum_shots": physical_total,
            "circuit_evaluations": circuit_total,
            "shot_reconciliation_passed": physical_total
            == sum(
                self.circuit_evaluations.get(purpose, 0) * self.shots_per_expectation
                for purpose in self.circuit_evaluations
            ),
            "workbook_gradient_reconciliation_passed": (
                self.workbook_gradient_acquisition_shots
                == self.workbook_shifted_evaluations * self.shots_per_expectation
            ),
        }
        for purpose in QUANTUM_SHOT_PURPOSES:
            evaluations_field, shots_field = _PURPOSE_FIELDS[purpose]
            evaluations = self.circuit_evaluations.get(purpose, 0)
            summary[evaluations_field] = evaluations
            summary[shots_field] = self.physical_shots.get(purpose, 0)
        summary["component_sum_reconciles"] = circuit_total == sum(
            int(summary[_PURPOSE_FIELDS[purpose][0]]) for purpose in QUANTUM_SHOT_PURPOSES
        )
        return summary

    def _require_mutable(self) -> None:
        """Implement the require mutable operation for the supplied inputs."""
        if self._finalised:
            raise RuntimeError("quantum shot counter is finalised; call reset first")
