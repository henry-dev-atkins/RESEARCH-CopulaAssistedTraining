"""Spec-required ordinary training recorder for root v1.8 evidence files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

Outcome = Literal["completed", "failed"]


@dataclass(frozen=True)
class _DeviceStepActivity:
    """Hold recorder-owned selector count snapshot metadata until finalisation."""

    active_count_slot: int | None
    dormant_count_slot: int | None
    selected_index_slot: int | None
    selected_unit_mask_slot: int | None
    whole_unit_overshoot_slot: int | None
    unsupported_count_names: tuple[str, ...]
    unsupported_aggregate_names: tuple[str, ...]
    aggregate_selector_kind: str | None
    aggregate_ids_selected: tuple[str, ...]
    aggregate_unit_ids: tuple[str, ...]
    aggregate_budget_overshoot_reason: str | None
    aggregate_minimum_constraint_applied: bool
    forced_count: int
    total_count: int | None
    candidate_count: int | None
    requested_active_ratio: float | None
    requested_active_count: int | None
    flat_indices_selected: tuple[int, ...] | None
    unit_count: int
    host_selected_unit_count: int | None
    host_whole_unit_overshoot: int | None
    warmup_step: bool
    full_active: bool


@dataclass(frozen=True)
class _DeferredStepFlops:
    """Hold one calculated-FLOP provider call until selector counts are realised."""

    step: int
    examples: int
    selection: Any
    estimate: Any | None
    step_flops_provider: Callable[..., Any] | None
    full_active: bool | None = None
    flop_fact_slot: int | None = None
    host_flop_facts: dict[str, Any] | None = None
    vision_closure_fact_slot: int | None = None
    route_facts: tuple[Any, ...] | None = None
    immediate_result: Any | None = None
    immediate_error: str | None = None
    is_immediate: bool = False
    independent_physical_norm_flops: int | None = None
    runtime: Any | None = None
