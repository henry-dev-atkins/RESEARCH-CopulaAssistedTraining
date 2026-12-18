"""Reducer for calculated ordinary training FLOP totals."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from cat.recording import CANONICAL_SECTION_IDS

INT64_MAX = 2**63 - 1


@dataclass(frozen=True, slots=True)
class FlopReduction:
    """Checked calculated FLOP totals for one ordinary trajectory.

    Inputs are realised per-section integer counts from upstream providers,
    per-step totals, and the expected trajectory total. The reducer validates
    reconciliation only. It does not own operation arithmetic.
    """

    steps: tuple[Mapping[str, Any], ...]
    training_flops: int
    model_training_flops: int
    optimizer_flops: int
    cat_estimator_flops: int
    physical_norm_flops: int

    def __post_init__(self) -> None:
        """Freeze each reconciled step row at the reduction boundary."""

        object.__setattr__(
            self,
            "steps",
            tuple(MappingProxyType(dict(step)) for step in self.steps),
        )


def reduce_calculated_flops(
    step_rows: Sequence[Mapping[str, Any]],
    *,
    applicable_sections: Sequence[str],
    training_flops: int,
) -> FlopReduction:
    """Validate section, step, and trajectory calculated FLOP totals.

    ``step_rows`` must contain ``global_step``, ``operation_flops``,
    ``operation_sections``, ``section_flops``, and ``step_flops``.
    ``applicable_sections`` names required provider outputs. The returned
    object contains normalised step rows and the checked trajectory total.
    """

    if isinstance(applicable_sections, str) or not applicable_sections:
        raise ValueError("applicable_sections must be a non-empty sequence")
    if any(type(section) is not str for section in applicable_sections):
        raise TypeError("applicable_sections must contain strings")
    sections = tuple(applicable_sections)
    if any(not section for section in sections) or len(set(sections)) != len(sections):
        raise ValueError("applicable_sections must contain unique non-empty names")
    checked_training = _checked_int64(training_flops, "training_flops")
    reduced_steps: list[dict[str, Any]] = []
    step_total = 0
    model_training_total = 0
    optimizer_total = 0
    cat_estimator_total = 0
    physical_norm_total = 0
    previous_global_step: int | None = None
    seen_global_steps: set[int] = set()
    for row in step_rows:
        if not isinstance(row, Mapping):
            raise TypeError("step rows must be mappings")
        global_step = row.get("global_step")
        if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
            raise ValueError("global_step must be a nonnegative integer")
        if global_step in seen_global_steps:
            raise ValueError(f"duplicate global_step: {global_step}")
        if previous_global_step is not None and global_step <= previous_global_step:
            raise ValueError("global_step values must be strictly increasing")
        seen_global_steps.add(global_step)
        previous_global_step = global_step
        if "section_flops" not in row:
            raise ValueError("missing calculated FLOP provider boundary: section_flops")
        if "operation_flops" not in row:
            raise ValueError("missing calculated FLOP provider boundary: operation_flops")
        if "operation_sections" not in row:
            raise ValueError("missing calculated FLOP provider boundary: operation_sections")
        operation_counts = row["operation_flops"]
        if not isinstance(operation_counts, Mapping):
            raise TypeError("operation_flops must be a mapping")
        operation_sections = row["operation_sections"]
        if not isinstance(operation_sections, Mapping):
            raise TypeError("operation_sections must be a mapping")
        section_counts = row["section_flops"]
        if not isinstance(section_counts, Mapping):
            raise TypeError("section_flops must be a mapping")
        if any(type(operation) is not str for operation in operation_counts):
            raise TypeError("operation_flops keys must be strings")
        if any(type(operation) is not str for operation in operation_sections):
            raise TypeError("operation_sections keys must be strings")
        checked_operations = {
            operation: _checked_int64(value, f"operation_flops.{operation}")
            for operation, value in operation_counts.items()
        }
        checked_operation_sections = {
            operation: _checked_owner(section, f"operation_sections.{operation}", sections)
            for operation, section in operation_sections.items()
        }
        missing_owners = sorted(set(checked_operations) - set(checked_operation_sections))
        if missing_owners:
            raise ValueError("missing operation owner: " + ", ".join(missing_owners))
        extra_owners = sorted(set(checked_operation_sections) - set(checked_operations))
        if extra_owners:
            raise ValueError("operation owner without FLOPs: " + ", ".join(extra_owners))
        missing = [section for section in sections if section not in section_counts]
        if missing:
            raise ValueError(
                "missing calculated FLOP provider boundary: "
                + ", ".join(sorted(missing))
            )
        checked_sections = {}
        for section, value in section_counts.items():
            if section not in CANONICAL_SECTION_IDS:
                raise ValueError(f"section_flops.{section} must be a canonical section")
            checked = _checked_int64(value, f"section_flops.{section}")
            if section not in sections and checked != 0:
                raise ValueError(f"extra section_flops.{section} must be zero")
            checked_sections[section] = checked
        calculated_step = sum(checked_sections.values())
        declared_step = _checked_int64(row.get("step_flops"), "step_flops")
        if calculated_step != declared_step:
            raise ValueError(
                f"section to step FLOP reconciliation failed for step {row.get('global_step')!r}"
            )
        if sum(checked_operations.values()) != declared_step:
            raise ValueError(
                f"operation to step FLOP reconciliation failed for step {row.get('global_step')!r}"
            )
        grouped_sections = {section: 0 for section in checked_sections}
        for operation, value in checked_operations.items():
            owner = checked_operation_sections[operation]
            grouped_sections[owner] += value
        if grouped_sections != checked_sections:
            raise ValueError(
                f"operation owner to section FLOP reconciliation failed for step {row.get('global_step')!r}"
            )
        model_training_step = _checked_int64(
            sum(
                checked_sections.get(section, 0)
                for section in (
                    "forward",
                    "loss",
                    "exact_values",
                    "prepare_exact_values",
                )
            ),
            "model_training_flops"
        )
        optimizer_step = _checked_int64(
            sum(
                checked_sections.get(section, 0)
                for section in ("optimizer_state", "apply_update")
            ),
            "optimizer_flops"
        )
        cat_estimator_step = _checked_int64(
            sum(
                checked_sections.get(section, 0)
                for section in ("estimate_dormant", "observe_active")
            ),
            "cat_estimator_flops"
        )
        step_total = _checked_int64(step_total + declared_step, "training_flops")
        model_training_total = _checked_int64(
            model_training_total + model_training_step,
            "model_training_flops"
        )
        optimizer_total = _checked_int64(
            optimizer_total + optimizer_step,
            "optimizer_flops"
        )
        cat_estimator_total = _checked_int64(
            cat_estimator_total + cat_estimator_step,
            "cat_estimator_flops"
        )
        if "physical_norm_flops" not in row:
            raise ValueError("missing calculated FLOP provider boundary: physical_norm_flops")
        physical_norm_flops = _checked_int64(row["physical_norm_flops"], "physical_norm_flops")
        reduced_steps.append(
            {
                "global_step": global_step,
                "operation_flops": checked_operations,
                "operation_sections": checked_operation_sections,
                "section_flops": checked_sections,
                "step_flops": declared_step,
                "model_training_flops": model_training_step,
                "optimizer_flops": optimizer_step,
                "cat_estimator_flops": cat_estimator_step,
                "physical_norm_flops": physical_norm_flops,
            }
        )
        physical_norm_total = _checked_int64(
            physical_norm_total + reduced_steps[-1]["physical_norm_flops"],
            "physical_norm_flops",
        )
    if step_total != checked_training:
        raise ValueError("step to trajectory FLOP reconciliation failed")
    return FlopReduction(
        steps=tuple(reduced_steps),
        training_flops=checked_training,
        model_training_flops=model_training_total,
        optimizer_flops=optimizer_total,
        cat_estimator_flops=cat_estimator_total,
        physical_norm_flops=physical_norm_total,
    )


def _checked_int64(value: Any, name: str) -> int:
    """Return a nonnegative signed int64 value or fail with its field name."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a nonnegative checked int64")
    if value < 0 or value > INT64_MAX:
        raise ValueError(f"{name} must be a nonnegative checked int64")
    return value


def _checked_owner(value: Any, name: str, sections: Sequence[str]) -> str:
    """Return one canonical operation owner section."""

    if not isinstance(value, str) or value not in sections:
        raise ValueError(f"{name} must be a canonical section")
    return value
