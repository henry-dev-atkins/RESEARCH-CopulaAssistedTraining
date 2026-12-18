"""Shared selector engine, coordinate budgets, and canonical publication."""

from __future__ import annotations

import math
from numbers import Real
from array import array
from dataclasses import dataclass, field, replace
import hashlib
from typing import TYPE_CHECKING, Any

import torch

from cat.common import CATConfigurationError, derive_seed
from cat.index_domain import compact_domain, index_tensor

if TYPE_CHECKING:
    from cat.coordinates import _Geometry
    from cat.estimators.base import Estimator

_NATIVE_SELECTOR_MODES = {
    "random": 1,
    "random_sparse_architectural": 2,
    "max_var": 3,
    "min_var": 4,
    "cyclic": 5,
}


def cyclic_unit_schedule(
    *,
    coordinate_costs: tuple[int, ...],
    candidate_budget: int,
    selector_seed: int,
    warmup_steps: int,
    planned_steps: int,
) -> tuple[tuple[int, ...], ...]:
    """Return the deterministic cyclic unit sequence used by native selection."""

    if not coordinate_costs or any(type(cost) is not int or cost <= 0 for cost in coordinate_costs):
        raise ValueError("coordinate_costs must contain positive integers")
    total = sum(coordinate_costs)
    if type(candidate_budget) is not int or candidate_budget <= 0 or candidate_budget > total:
        raise ValueError("candidate_budget must be within the candidate domain")
    if type(selector_seed) is not int or selector_seed < 0:
        raise ValueError("selector_seed must be non-negative")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if type(planned_steps) is not int or planned_steps <= 0:
        raise ValueError("planned_steps must be positive")
    unit_count = len(coordinate_costs)
    start = selector_seed % unit_count
    rows: list[tuple[int, ...]] = []
    for step in range(planned_steps):
        if step < warmup_steps:
            rows.append(tuple(range(unit_count)))
            continue
        offset = (step - warmup_steps) % unit_count
        order = sorted(
            range(unit_count),
            key=lambda unit: (unit - start - offset) % unit_count,
        )
        selected: list[int] = []
        cost = 0
        for unit in order:
            selected.append(unit)
            cost += coordinate_costs[unit]
            if cost >= candidate_budget:
                break
        rows.append(tuple(selected))
    return tuple(rows)


def random_unit_schedule(
    *,
    coordinate_costs: tuple[int, ...],
    candidate_budget: int,
    selector_seed_by_step: tuple[int, ...],
    warmup_steps: int,
) -> tuple[tuple[int, ...], ...]:
    """Return the unstratified random unit sequence used by native selection."""

    if not coordinate_costs or any(type(cost) is not int or cost <= 0 for cost in coordinate_costs):
        raise ValueError("coordinate_costs must contain positive integers")
    total = sum(coordinate_costs)
    if type(candidate_budget) is not int or candidate_budget <= 0 or candidate_budget > total:
        raise ValueError("candidate_budget must be within the candidate domain")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if not selector_seed_by_step or any(type(seed) is not int or seed < 0 for seed in selector_seed_by_step):
        raise ValueError("selector_seed_by_step must contain non-negative integers")

    def splitmix64(value: int) -> int:
        value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
        return (value ^ (value >> 31)) & ((1 << 64) - 1)

    rows: list[tuple[int, ...]] = []
    for step, selector_seed in enumerate(selector_seed_by_step):
        if step < warmup_steps:
            rows.append(tuple(range(len(coordinate_costs))))
            continue
        keys = {
            unit: splitmix64(splitmix64(selector_seed ^ 0) ^ unit)
            for unit in range(len(coordinate_costs))
        }
        order = sorted(range(len(coordinate_costs)), key=lambda unit: (keys[unit], unit))
        selected: list[int] = []
        cost = 0
        for unit in order:
            selected.append(unit)
            cost += coordinate_costs[unit]
            if cost >= candidate_budget:
                break
        rows.append(tuple(selected))
    return tuple(rows)


def _require_step(step: int) -> int:
    """Validate one logical selector step before reading or mutating state."""

    if type(step) is not int or step < 0:
        raise CATConfigurationError("selector step must be a non-negative integer")
    return step


@dataclass(frozen=True)
class SelectorDiagnostics:
    """Device-count aliases and factual coordinate-budget diagnostics."""

    active_count_device: Any
    dormant_count_device: Any
    requested_candidate_count: int
    forced_active_count: int
    whole_unit_overshoot: int = 0
    aggregate_ids_selected: tuple[str, ...] = ()
    selected_unit_mask: tuple[float, ...] = ()
    whole_unit_overshoot_count: int = 0
    whole_unit_overshoot_reason: str | None = None
    selected_unit_ids: tuple[str, ...] = ()
    requested_variance_mass_device: Any | None = None
    selected_variance_mass_device: Any | None = None
    whole_unit_overshoot_device: Any | None = None
    selected_unit_mask_device: Any | None = None
    operation_counts_device: Any | None = None
    unit_ids: tuple[str, ...] = ()
    selector_bypassed_reason: str | None = None
    selector_score_semantics: str | None = None

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        for field_name in (
            "requested_candidate_count",
            "forced_active_count",
            "whole_unit_overshoot",
            "whole_unit_overshoot_count",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise CATConfigurationError(
                    f"selector diagnostic {field_name} must be a non-negative integer"
                )
        if self.forced_active_count > self.requested_candidate_count:
            raise CATConfigurationError("forced active count exceeds requested candidate count")
        if self.whole_unit_overshoot and self.whole_unit_overshoot_count:
            if self.whole_unit_overshoot != self.whole_unit_overshoot_count:
                raise CATConfigurationError("selector overshoot fields disagree")
        for field_name in ("aggregate_ids_selected", "selected_unit_ids", "unit_ids"):
            value = getattr(self, field_name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) for item in value):
                raise CATConfigurationError(f"selector diagnostic {field_name} must be a string tuple")
        if not isinstance(self.selected_unit_mask, tuple) or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value not in {0.0, 1.0}
            for value in self.selected_unit_mask
        ):
            raise CATConfigurationError("selected unit mask must contain finite 0/1 values")
        selected = self.aggregate_ids_selected or self.selected_unit_ids
        overshoot = self.whole_unit_overshoot_count or self.whole_unit_overshoot
        overshoot_reason = self.whole_unit_overshoot_reason
        if overshoot_reason is None:
            overshoot_reason = "whole_final_unit" if overshoot > 0 else "none"
        object.__setattr__(self, "aggregate_ids_selected", tuple(selected))
        object.__setattr__(self, "selected_unit_ids", tuple(selected))
        object.__setattr__(self, "whole_unit_overshoot_count", overshoot)
        object.__setattr__(self, "whole_unit_overshoot", overshoot)
        object.__setattr__(self, "whole_unit_overshoot_reason", overshoot_reason)


@dataclass
class SelectorEngine:
    """One setup-owned selector engine with stable public output buffers.

    CUDA execution performs scoring, ranking,
    whole-unit expansion, canonical publication and diagnostics in one registered
    CUDA operation over construction-owned descriptors and workspaces.
    """

    geometry: _Geometry
    root_seed: int
    active_ratio: float | None
    active_count: int | None
    warmup_steps: int
    fatal_selector_status: Any
    fatal_estimator_status: Any
    active_indices_buffer: Any
    dormant_indices_buffer: Any
    active_count_device: Any
    dormant_count_device: Any
    trainable_indices_tensor: Any | None = None
    forced_indices_tensor: Any | None = None
    candidate_indices_tensor: Any | None = None
    parameter_start_offsets: Any | None = None
    parameter_stop_offsets: Any | None = None
    active_parameter_descriptors: Any | None = None
    dormant_parameter_descriptors: Any | None = None
    active_owner_descriptors: Any | None = None
    dormant_owner_descriptors: Any | None = None
    active_forced_gradient_descriptors: Any | None = None
    dormant_forced_gradient_descriptors: Any | None = None
    active_exact_pack_descriptors: Any | None = None
    dormant_exact_pack_descriptors: Any | None = None
    selector_name: str = ""
    selector_unit: str = ""
    schedule: str | None = None
    _full_active_diagnostics: SelectorDiagnostics = field(init=False, repr=False)
    _last_diagnostics: SelectorDiagnostics = field(init=False, repr=False)
    _selection_seed_counters: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    _selection_warmup_step: int | None = field(default=None, init=False, repr=False)
    _last_selection_step: int | None = field(default=None, init=False, repr=False)
    _last_selection_full_active: bool | None = field(default=None, init=False, repr=False)
    _native_unit_ids: tuple[str, ...] = field(default=(), init=False, repr=False)
    _native_unit_offsets: Any | None = field(default=None, init=False, repr=False)
    _native_unit_indices: Any | None = field(default=None, init=False, repr=False)
    _native_candidate_unit_ids: Any | None = field(default=None, init=False, repr=False)
    _native_unit_costs: Any | None = field(default=None, init=False, repr=False)
    _native_max_unit_coordinate_cost: int = field(default=1, init=False, repr=False)
    _native_unit_strata: Any | None = field(default=None, init=False, repr=False)
    _native_stratum_count: int = field(default=0, init=False, repr=False)
    _native_minimum_per_stratum: int = field(default=0, init=False, repr=False)
    _native_unit_scores: Any | None = field(default=None, init=False, repr=False)
    _native_unit_keys: Any | None = field(default=None, init=False, repr=False)
    _native_unit_order: Any | None = field(default=None, init=False, repr=False)
    _native_selected_unit_mask: Any | None = field(default=None, init=False, repr=False)
    _native_operation_counts: Any | None = field(default=None, init=False, repr=False)
    _native_zero_variance: Any | None = field(default=None, init=False, repr=False)
    _native_requested_variance_mass: Any | None = field(default=None, init=False, repr=False)
    _native_selected_variance_mass: Any | None = field(default=None, init=False, repr=False)
    _native_whole_unit_overshoot: Any | None = field(default=None, init=False, repr=False)
    _native_scan_block_sums: Any | None = field(default=None, init=False, repr=False)
    _native_scan_block_offsets: Any | None = field(default=None, init=False, repr=False)
    _native_active_schedule_digest_state: Any | None = field(default=None, init=False, repr=False)
    _full_active_parameter_descriptors: Any | None = field(default=None, init=False, repr=False)
    _uses_window_schedule: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate immutable domains and prepare setup-owned native metadata."""

        device = self.active_indices_buffer.device
        if self.trainable_indices_tensor is None:
            self.trainable_indices_tensor = index_tensor(
                self.geometry.trainable_indices, device=device
            )
        if self.forced_indices_tensor is None:
            self.forced_indices_tensor = index_tensor(
                self.geometry.forced_indices, device=device
            )
        if self.candidate_indices_tensor is None:
            self.candidate_indices_tensor = index_tensor(
                self.geometry.candidate_indices, device=device
            )
        self._ensure_native_descriptor_buffers(device=device)
        self._full_active_parameter_descriptors = torch.stack(
            (
                self.parameter_start_offsets,
                self.parameter_stop_offsets - self.parameter_start_offsets,
            ),
            dim=1,
        )
        resolve_coordinate_budget(
            self.geometry,
            self.active_ratio,
            self.active_count,
        )
        if self.schedule not in {None, "global", "stratified"}:
            raise CATConfigurationError("selector schedule must be global or stratified")
        if device.type != "cuda":
            raise CATConfigurationError("Selector execution requires CUDA.")
        if self.selector_name not in _NATIVE_SELECTOR_MODES:
            raise CATConfigurationError(f"Unsupported selector {self.selector_name!r}")
        if self.selector_name == "cyclic":
            units = tuple(unit for unit in self.geometry.units
                          if not unit.forced_active and unit.sparsify_enabled)
            families = tuple(unit.family for unit in units)
            linear = len(units) == 10 and families == ("linear_row",) * 10
            resnet = families == ("resnet_basic_block",) * 8 + ("linear_row",) * 10
            if not (linear or resnet):
                raise CATConfigurationError("selector.cyclic requires ten linear rows or eighteen ResNet components")
            if linear and len({unit.coordinate_cost for unit in units}) != 1:
                raise CATConfigurationError("selector.cyclic linear rows must have equal coordinate costs")
        self._uses_window_schedule = self.selector_unit in {"vqc_vine_window", "vine_d8_window"}
        if self._uses_window_schedule:
            self._validate_window_metadata()
        else:
            eligible = tuple(
                unit
                for unit in self.geometry.units
                if not unit.forced_active and unit.sparsify_enabled
            )
            if self.selector_name == "random" and any(
                unit.family != "flat_parameter" for unit in eligible
            ):
                raise CATConfigurationError(
                    "random selector requires a flat_parameter coordinate surface"
                )
            self._prepare_native_metadata(device=device)
        self._full_active_diagnostics = SelectorDiagnostics(
            active_count_device=self.active_count_device,
            dormant_count_device=self.dormant_count_device,
            requested_candidate_count=(
                len(self.geometry.candidate_indices) + len(self.geometry.forced_indices)
            ),
            forced_active_count=len(self.geometry.forced_indices),
            whole_unit_overshoot=0,
            requested_variance_mass_device=self._native_requested_variance_mass,
            selected_variance_mass_device=self._native_selected_variance_mass,
            whole_unit_overshoot_device=self._native_whole_unit_overshoot,
            selected_unit_mask_device=self._native_selected_unit_mask,
            operation_counts_device=self._native_operation_counts,
            unit_ids=self._native_unit_ids,
            selector_bypassed_reason="all_active_budget",
            selector_score_semantics=(
                "marginal_variance_heuristic"
                if self.selector_name in {"max_var", "min_var"}
                else None
            ),
        )
        self._full_active_diagnostics = replace(self._full_active_diagnostics,
            whole_unit_overshoot_reason="none" if self._uses_window_schedule else "native_deferred",
            aggregate_ids_selected=self._native_unit_ids if self._uses_window_schedule else ())
        self._warmup_diagnostics = replace(self._full_active_diagnostics, selector_bypassed_reason="cat_warmup")
        self._partial_diagnostics = replace(self._full_active_diagnostics,
            requested_candidate_count=(
                resolve_coordinate_budget(self.geometry, self.active_ratio, self.active_count)
                + len(self.geometry.forced_indices)
            ),
            aggregate_ids_selected=(), selected_unit_ids=(),
            selector_bypassed_reason=None)
        self._last_diagnostics = self._full_active_diagnostics

    def _validate_window_metadata(self) -> None:
        """Admit only the two prescribed overlapping geometries for CAT-owned schedules."""
        budget = resolve_coordinate_budget(self.geometry, self.active_ratio, self.active_count)
        if self.selector_unit == "vqc_vine_window":
            dimension, width = 252, 26
            starts = (0, 26, 52, 78, 104, 130, 156, 182, 208, 226)
        else:
            if type(self.active_count) is not int or self.active_count not in (2, 4):
                raise CATConfigurationError("vine_d8_window requires active_count 2 or 4")
            dimension, width = 8, self.active_count
            starts = tuple(range(9 - width))
        if (self.selector_name != "random_sparse_architectural" or self.schedule not in (None, "global")
                or (self.geometry.metadata or {}).get("selector_quota") is not None):
            raise CATConfigurationError("window schedules require unstratified random_sparse_architectural selection")
        if (self.geometry.total_coordinates != dimension or self.geometry.total != dimension
                or tuple(self.geometry.trainable_indices) != tuple(range(dimension))
                or tuple(self.geometry.candidate_indices) != tuple(range(dimension))
                or self.geometry.forced_indices or budget != width):
            raise CATConfigurationError("window schedule domain or resolved budget is invalid")
        units = self.geometry.units
        if len(units) != len(starts) or len({unit.unit_id for unit in units}) != len(starts):
            raise CATConfigurationError("window schedule requires each declared component exactly once")
        for unit, start in zip(units, starts, strict=True):
            if (unit.family != self.selector_unit or unit.forced_active or not unit.sparsify_enabled
                    or unit.coordinate_cost != width or unit.flat_start != start
                    or unit.flat_stop != start + width
                    or tuple(unit.flat_indices) != tuple(range(start, start + width))):
                raise CATConfigurationError("window component membership, cost or eligibility is invalid")
        self._native_unit_ids = tuple(unit.unit_id for unit in units)

    def _ensure_native_descriptor_buffers(self, *, device: torch.device) -> None:
        """Allocate setup-owned selector descriptor outputs when no owner supplied them."""

        entry_count = len(self.geometry.entries)
        if self.parameter_start_offsets is None:
            self.parameter_start_offsets = torch.tensor(
                [entry.flat_start for entry in self.geometry.entries],
                dtype=torch.int64,
                device=device,
            )
        if self.parameter_stop_offsets is None:
            self.parameter_stop_offsets = torch.tensor(
                [entry.flat_stop for entry in self.geometry.entries],
                dtype=torch.int64,
                device=device,
            )

        for name in (
            "active_parameter_descriptors",
            "dormant_parameter_descriptors",
            "active_owner_descriptors",
            "dormant_owner_descriptors",
            "active_forced_gradient_descriptors",
            "dormant_forced_gradient_descriptors",
            "active_exact_pack_descriptors",
            "dormant_exact_pack_descriptors",
        ):
            if getattr(self, name) is None:
                setattr(
                    self,
                    name,
                    torch.zeros((entry_count, 2), dtype=torch.int64, device=device),
                )

    def _prepare_native_metadata(self, *, device: torch.device) -> None:
        """Materialise immutable unit descriptors and persistent CUDA workspaces."""

        candidates = compact_domain(self.geometry.candidate_indices)
        eligible = tuple(
            unit
            for unit in self.geometry.units
            if not unit.forced_active and unit.sparsify_enabled
        )
        offsets = array("q", [0])
        indices = array("q")
        costs = array("q")
        candidate_unit_ids = array("q")
        unit_ids: list[str] = []
        strata: list[int] = []

        if self.selector_name in {"random", "max_var", "min_var"} and not eligible:
            # A flat-coordinate selector is represented as one immutable unit per
            # candidate.  This construction happens before measured execution.
            indices.extend(int(coordinate) for coordinate in candidates)
            offsets.extend(range(1, len(candidates) + 1))
            costs.extend([1] * len(candidates))
            candidate_unit_ids.extend(range(len(candidates)))
            strata.extend([-1] * len(candidates))
        else:
            if not eligible:
                raise CATConfigurationError(
                    "claim-bearing aggregate selector has no eligible natural units"
                )
            owner = torch.full((self.geometry.total_coordinates,), -2, dtype=torch.int64)
            for run in candidates.runs:
                owner[run.start:run.stop:run.step] = -1
            indices = torch.empty(len(candidates), dtype=torch.int64)
            covered = 0
            for unit_index, unit in enumerate(eligible):
                try:
                    domain = compact_domain(unit.flat_indices)
                except ValueError as exc:
                    raise CATConfigurationError(f"natural selector unit {unit.unit_id!r} must be sorted and unique") from exc
                if type(unit.coordinate_cost) is not int or unit.coordinate_cost <= 0:
                    raise CATConfigurationError(
                        f"natural selector unit {unit.unit_id!r} coordinate cost must be a positive integer"
                    )
                if not domain or unit.coordinate_cost != len(domain):
                    raise CATConfigurationError(f"natural selector unit {unit.unit_id!r} has an incorrect coordinate cost")
                for run in domain.runs:
                    if run.start < 0 or run.stop > owner.numel():
                        raise CATConfigurationError(f"natural selector unit {unit.unit_id!r} leaves the candidate domain")
                    assigned = owner[run.start:run.stop:run.step]
                    if bool(torch.any(assigned == -2)):
                        raise CATConfigurationError(f"natural selector unit {unit.unit_id!r} leaves the candidate domain")
                    if bool(torch.any(assigned != -1)):
                        raise CATConfigurationError("claim-bearing natural selector units must be disjoint")
                    stop = covered + len(run)
                    if stop > indices.numel():
                        raise CATConfigurationError("natural selector units exceed the candidate domain")
                    indices[covered:stop] = torch.arange(run.start, run.stop, run.step, dtype=torch.int64)
                    assigned.fill_(unit_index)
                    covered = stop
                costs.append(int(unit.coordinate_cost))
                offsets.append(covered)
                unit_ids.append(str(unit.unit_id))
            if covered != len(candidates) or bool(torch.any(owner == -1)):
                raise CATConfigurationError("claim-bearing natural selector units must exactly partition candidates")
            candidate_unit_ids = owner.index_select(0, candidates.to_tensor(device="cpu"))


        quota = (
            (self.geometry.metadata or {}).get("selector_quota")
            if self.schedule == "stratified"
            else None
        )
        if quota is None:
            strata = [-1] * len(costs)
            stratum_count = 0
            minimum_per_stratum = 0
        else:
            if self.selector_name != "random_sparse_architectural":
                raise CATConfigurationError(
                    "quota-constrained aggregate selection requires random_sparse_architectural"
                )
            if not isinstance(quota, dict):
                raise CATConfigurationError("selector_quota metadata must be a mapping")
            raw_strata = quota.get("unit_strata")
            minimum_per_stratum = quota.get("minimum_per_stratum")
            if not isinstance(raw_strata, (tuple, list)) or len(raw_strata) != len(costs):
                raise CATConfigurationError(
                    "selector_quota.unit_strata must align one-to-one with natural units"
                )
            if type(minimum_per_stratum) is not int or minimum_per_stratum <= 0:
                raise CATConfigurationError(
                    "selector_quota.minimum_per_stratum must be a positive integer"
                )
            stable_labels: list[str] = []
            for label in raw_strata:
                text = str(label)
                if text not in stable_labels:
                    stable_labels.append(text)
            strata = [stable_labels.index(str(label)) for label in raw_strata]
            stratum_count = len(stable_labels)
            if stratum_count <= 0:
                raise CATConfigurationError("selector_quota requires at least one stratum")
            counts_by_stratum = [strata.count(index) for index in range(stratum_count)]
            if any(count < minimum_per_stratum for count in counts_by_stratum):
                raise CATConfigurationError(
                    "selector_quota minimum exceeds an eligible stratum cardinality"
                )
            minimum_cost = 0
            for stratum in range(stratum_count):
                costs_in_stratum = sorted(
                    costs[index] for index, value in enumerate(strata) if value == stratum
                )
                minimum_cost += sum(costs_in_stratum[:minimum_per_stratum])
            requested_budget = resolve_coordinate_budget(
                self.geometry, self.active_ratio, self.active_count
            )
            if requested_budget < minimum_cost:
                raise CATConfigurationError(
                    "coordinate budget cannot satisfy the declared structural selector quota"
                )

        unit_count = len(costs)
        if unit_count <= 0:
            raise CATConfigurationError("native selector requires at least one unit")
        self._native_unit_ids = tuple(unit_ids)
        self._native_unit_offsets = torch.as_tensor(offsets, dtype=torch.int64, device=device)
        self._native_unit_indices = torch.as_tensor(indices, dtype=torch.int64, device=device)
        self._native_candidate_unit_ids = torch.as_tensor(
            candidate_unit_ids, dtype=torch.int64, device=device
        )
        self._native_unit_costs = torch.as_tensor(costs, dtype=torch.int64, device=device)
        self._native_max_unit_coordinate_cost = max(int(cost) for cost in costs)
        self._native_unit_strata = torch.as_tensor(strata, dtype=torch.int64, device=device)
        self._native_stratum_count = int(stratum_count)
        self._native_minimum_per_stratum = int(minimum_per_stratum)
        self._native_unit_scores = torch.empty(unit_count, dtype=torch.float64, device=device)
        self._native_unit_keys = torch.empty(unit_count, dtype=torch.int64, device=device)
        self._native_unit_order = torch.empty(unit_count, dtype=torch.int64, device=device)
        self._native_selected_unit_mask = torch.empty(unit_count, dtype=torch.float32, device=device)
        self._native_operation_counts = torch.zeros(8, dtype=torch.int64, device=device)
        self._native_zero_variance = torch.zeros(
            self.geometry.total_coordinates, dtype=torch.float32, device=device
        )
        self._native_requested_variance_mass = torch.zeros((), dtype=torch.float64, device=device)
        self._native_selected_variance_mass = torch.zeros((), dtype=torch.float64, device=device)
        self._native_whole_unit_overshoot = torch.zeros((), dtype=torch.int64, device=device)
        scan_blocks = (len(candidates) + 255) // 256
        self._native_scan_block_sums = torch.empty(scan_blocks, dtype=torch.int64, device=device)
        self._native_scan_block_offsets = torch.empty(scan_blocks, dtype=torch.int64, device=device)
        seed = hashlib.sha256(
            (
                f"{self.selector_name}|"
                f"{self.root_seed}|{tuple(self._native_unit_ids)}"
            ).encode("utf-8")
        ).digest()
        self._native_active_schedule_digest_state = torch.tensor(
            [
                int.from_bytes(seed[offset:offset + 8], "little", signed=True)
                for offset in range(0, 32, 8)
            ],
            dtype=torch.int64,
            device=device,
        )

    @property
    def _native_unit_ids_public(self) -> tuple[str, ...]:
        """Return the immutable natural-unit order used by the native selector."""

        if self._native_selected_unit_mask is None:
            raise CATConfigurationError("native unit metadata is unavailable on this selector route")
        return self._native_unit_ids

    @property
    def _max_unit_coordinate_cost(self) -> int:
        """Return the setup-time maximum cost of one natural selector unit."""

        if self._native_unit_costs is None:
            return 1
        return self._native_max_unit_coordinate_cost

    @property
    def _native_selected_unit_mask_public(self) -> torch.Tensor:
        """Return the setup-owned unit mask updated in place by the native selector."""

        if self._native_selected_unit_mask is None:
            raise CATConfigurationError("native selected-unit mask is unavailable on this selector route")
        return self._native_selected_unit_mask

    @property
    def native_selected_unit_mask(self) -> torch.Tensor:
        """Return the setup-owned selected-unit mask for factual diagnostics."""

        return self._native_selected_unit_mask_public

    @property
    def native_unit_ids(self) -> tuple[str, ...]:
        """Return the setup-owned natural-unit identifiers."""

        return self._native_unit_ids_public

    def _set_selection_context(
        self,
        *,
        seed_counters: tuple[int, ...],
        warmup_step: int,
    ) -> None:
        """Bind the scientific selector counters for the next logical step."""

        if not seed_counters or len(seed_counters) > 2:
            raise CATConfigurationError(
                "selector context requires one or two unsigned 64-bit counters"
            )
        counters: list[int] = []
        for value in seed_counters:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value >= 2**64:
                raise CATConfigurationError(
                    "selector context requires one or two unsigned 64-bit counters"
                )
            counters.append(value)
        _require_step(warmup_step)
        if warmup_step < 0:
            raise CATConfigurationError("selector context warmup_step must be nonnegative")
        self._selection_seed_counters = tuple(counters)
        self._selection_warmup_step = warmup_step
        self._last_selection_step = None
        self._last_selection_full_active = None

    def set_selection_context(
        self,
        *,
        seed_counters: tuple[int, ...],
        warmup_step: int,
    ) -> None:
        """Bind explicit selector counters for a controlled diagnostic step."""

        self._set_selection_context(seed_counters=seed_counters, warmup_step=warmup_step)

    def clear_selection_context(self) -> None:
        """Restore selection to the ordinary global-step counter."""

        self._clear_selection_context()

    def _clear_selection_context(self) -> None:
        """Restore the ordinary global-step selector ABI."""

        self._selection_seed_counters = None
        self._selection_warmup_step = None
        self._last_selection_step = None
        self._last_selection_full_active = None

    @property
    def _selection_warmup_step_value(self) -> int | None:
        """Return the current context warm-up counter, if one is bound."""

        return self._selection_warmup_step

    def _seed_counters(self, step: int) -> tuple[int, ...]:
        """Return the exact child-stream counters for the current selection."""

        return self._selection_seed_counters or (_require_step(step),)

    def seed_counters(self, step: int) -> tuple[int, ...]:
        """Return the counters that determine the next scientific selection."""

        return self._seed_counters(step)

    def _selector_seed(self, step: int) -> int:
        """Return the derived CAT_SEED selector child seed for one selection."""

        _require_step(step)
        counters = (0,) if self.selector_name == "cyclic" else self._seed_counters(step)
        return derive_seed(self.root_seed, "selector", *counters)

    def _selection_is_full_active(self, step: int) -> bool:
        """Return whether setup state selects the complete trainable domain."""

        _require_step(step)
        warmup_step = (
            step
            if self._selection_warmup_step is None
            else self._selection_warmup_step
        )
        budget = resolve_coordinate_budget(
            self.geometry,
            self.active_ratio,
            self.active_count,
            step=warmup_step,
            warmup_steps=self.warmup_steps,
        )
        full_active = budget == len(self.geometry.candidate_indices)
        self._last_selection_step = step
        self._last_selection_full_active = full_active
        return full_active

    def selection_is_full_active(self, step: int) -> bool:
        """Return whether the selected budget covers the full candidate domain."""

        return self._selection_is_full_active(step)

    def select(
        self,
        estimator: Estimator,
        step: int,
    ) -> tuple[Any, Any, Any, Any]:
        """Write one deterministic active/dormant partition for ``step``."""

        if self._uses_window_schedule:
            raise CATConfigurationError("overlapping window selection is owned by the CAT setup schedule")
        _require_step(step)
        budget = resolve_coordinate_budget(
            self.geometry,
            self.active_ratio,
            self.active_count,
        )
        warmup_step = (
            step
            if self._selection_warmup_step is None
            else self._selection_warmup_step
        )
        mode = 0 if self._selection_is_full_active(step) else _NATIVE_SELECTOR_MODES[self.selector_name]
        full_active = mode == 0
        reason = "cat_warmup" if warmup_step < self.warmup_steps else "all_active_budget" if mode == 0 else None
        if mode == 0:
            return self._select_all_active(reason=reason)
        return self._select_native(estimator=estimator, step=step, budget=budget, mode=mode, reason=reason)


    def _select_all_active(self, *, reason: str | None) -> tuple[Any, Any, Any, Any]:
        """Publish the setup-owned full CAT domain without scanning coordinates."""

        if reason not in {"cat_warmup", "all_active_budget"}:
            raise CATConfigurationError("all-active selection requires a declared CAT bypass reason")
        if self._full_active_parameter_descriptors is None:
            raise CATConfigurationError("full-active selector descriptors are unavailable")
        native_op = getattr(getattr(torch.ops, "CAT", None), "publish_full_active_out", None)
        if native_op is None:
            raise CATConfigurationError("full-active selector operation is not registered")
        native_op(
            self.trainable_indices_tensor, self._full_active_parameter_descriptors,
            self.fatal_selector_status, self.fatal_estimator_status,
            self.active_indices_buffer, self.active_count_device, self.dormant_count_device,
            self.active_parameter_descriptors, self.dormant_parameter_descriptors,
            self.active_owner_descriptors, self.dormant_owner_descriptors,
            self.active_forced_gradient_descriptors, self.dormant_forced_gradient_descriptors,
            self.active_exact_pack_descriptors, self.dormant_exact_pack_descriptors,
            self._native_selected_unit_mask, self._native_operation_counts,
            self._native_requested_variance_mass, self._native_selected_variance_mass,
            self._native_whole_unit_overshoot, len(self._native_unit_ids),
            self.candidate_indices_tensor.numel(),
        )
        self._last_diagnostics = (
            self._warmup_diagnostics if reason == "cat_warmup" else self._full_active_diagnostics
        )
        return (
            self.active_indices_buffer,
            self.active_count_device,
            self.dormant_indices_buffer,
            self.dormant_count_device,
        )


    def _select_native(
        self,
        *,
        estimator: Estimator,
        step: int,
        budget: int,
        mode: int,
        reason: str | None,
    ) -> tuple[Any, Any, Any, Any]:
        """Launch the one claim-bearing selector operation without step allocations."""

        tensors = (
            self.trainable_indices_tensor,
            self.forced_indices_tensor,
            self.candidate_indices_tensor,
            self._native_candidate_unit_ids,
            self._native_unit_offsets,
            self._native_unit_indices,
            self._native_unit_costs,
            self._native_unit_strata,
            self._native_unit_scores,
            self._native_unit_keys,
            self._native_unit_order,
            self._native_selected_unit_mask,
            self._native_operation_counts,
            self._native_zero_variance,
            self._native_requested_variance_mass,
            self._native_selected_variance_mass,
            self._native_whole_unit_overshoot,
            self.parameter_start_offsets,
            self.parameter_stop_offsets,
            self.active_parameter_descriptors,
            self.dormant_parameter_descriptors,
            self.active_owner_descriptors,
            self.dormant_owner_descriptors,
            self.active_forced_gradient_descriptors,
            self.dormant_forced_gradient_descriptors,
            self.active_exact_pack_descriptors,
            self.dormant_exact_pack_descriptors,
            self._native_active_schedule_digest_state,
            self._native_scan_block_sums,
            self._native_scan_block_offsets,
        )
        if any(value is None for value in tensors):
            raise CATConfigurationError("native selector metadata was not prepared")
        if mode in (3, 4):
            variance_method = getattr(estimator, "_variance", None)
            if callable(variance_method):
                variance = estimator._variance()
            else:
                variance_value = getattr(estimator, "variance", None)
                variance = variance_value() if callable(variance_value) else variance_value
            if variance is None:
                raise CATConfigurationError(
                    f"{self.selector_name} selector requires estimator variance scores"
                )
            if not isinstance(variance, torch.Tensor) or not variance.is_cuda:
                raise CATConfigurationError("selector variance scores must remain CUDA resident")
            if variance.dtype != torch.float32 or variance.ndim != 1:
                raise CATConfigurationError("selector variance scores must be contiguous FP32 1-D")
            if not variance.is_contiguous() or variance.numel() < self.geometry.total_coordinates:
                raise CATConfigurationError("selector variance score buffer has invalid capacity")
        else:
            variance = self._native_zero_variance
        selector_seed = 0 if mode == 0 else self._selector_seed(step)
        cyclic_step = max(
            0,
            (
                step
                if self._selection_warmup_step is None
                else self._selection_warmup_step
            )
            - self.warmup_steps,
        )
        native_op = getattr(getattr(torch.ops, "CAT", None), "selector_select_out", None)
        if native_op is None:
            raise CATConfigurationError("claim-bearing selector operation is not registered")
        native_op(
            self.trainable_indices_tensor,
            self.forced_indices_tensor,
            self.candidate_indices_tensor,
            self._native_candidate_unit_ids,
            self._native_unit_offsets,
            self._native_unit_indices,
            self._native_unit_costs,
            self._native_unit_strata,
            self.parameter_start_offsets,
            self.parameter_stop_offsets,
            variance,
            int(mode),
            int(self._native_stratum_count),
            int(self._native_minimum_per_stratum),
            int(budget),
            int(selector_seed),
            int(cyclic_step),
            self.fatal_selector_status,
            self.fatal_estimator_status,
            self.active_indices_buffer,
            self.dormant_indices_buffer,
            self.active_count_device,
            self.dormant_count_device,
            self._native_unit_scores,
            self._native_unit_keys,
            self._native_unit_order,
            self._native_selected_unit_mask,
            self._native_operation_counts,
            self._native_requested_variance_mass,
            self._native_selected_variance_mass,
            self._native_whole_unit_overshoot,
            self.active_parameter_descriptors,
            self.dormant_parameter_descriptors,
            self.active_owner_descriptors,
            self.dormant_owner_descriptors,
            self.active_forced_gradient_descriptors,
            self.dormant_forced_gradient_descriptors,
            self.active_exact_pack_descriptors,
            self.dormant_exact_pack_descriptors,
            self._native_active_schedule_digest_state,
            self._native_scan_block_sums,
            self._native_scan_block_offsets,
        )
        self._last_diagnostics = (self._warmup_diagnostics if reason == "cat_warmup" else
                                  self._full_active_diagnostics if reason else self._partial_diagnostics)
        return (
            self.active_indices_buffer,
            self.active_count_device,
            self.dormant_indices_buffer,
            self.dormant_count_device,
        )

    def _active_schedule_digest(self) -> str | None:
        """Return native realised schedule digest after a caller-owned boundary."""

        state = self._native_active_schedule_digest_state
        if state is None:
            return None
        words = state.detach().cpu().tolist()
        return "".join(f"{int(word) & ((1 << 64) - 1):016x}" for word in words)

    def active_schedule_digest(self) -> str | None:
        """Return the realised active-prefix digest for factual reporting."""

        return self._active_schedule_digest()

    @property
    def _active_schedule_digest_device(self) -> Any | None:
        """Return the native digest words for recorder-owned boundary staging."""

        return self._native_active_schedule_digest_state


def resolve_coordinate_budget(
    geometry: _Geometry,
    active_ratio: float | None,
    active_count: int | None,
    *,
    step: int | None = None,
    warmup_steps: int = 0,
) -> int:
    """Resolve the exact coordinate budget; invalid requests fail rather than clamp."""

    candidate_count = len(geometry.candidate_indices)
    if candidate_count <= 0:
        raise CATConfigurationError("the candidate domain must be nonempty")
    if (active_ratio is None) == (active_count is None):
        raise CATConfigurationError("specify exactly one active budget")
    if active_ratio is not None:
        if (
            isinstance(active_ratio, bool)
            or not isinstance(active_ratio, Real)
            or not math.isfinite(active_ratio)
            or not 0.0 < active_ratio <= 1.0
        ):
            raise CATConfigurationError(
                "active_ratio must be finite and in (0, 1]"
            )
    if active_count is not None and (
        type(active_count) is not int or not 1 <= active_count <= candidate_count
    ):
        raise CATConfigurationError(
            "active_count must be an integer in [1, candidate_count]"
        )
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise CATConfigurationError("warmup_steps must be a non-negative integer")
    if step is not None:
        _require_step(step)
    if step is not None and step < warmup_steps:
        return candidate_count
    if active_ratio is not None:
        return math.ceil(active_ratio * candidate_count)
    return active_count


def validate_selector_output(
    active_indices: Any,
    dormant_indices: Any,
    diagnostics: SelectorDiagnostics,
) -> None:
    """Validate static selector aliases without synchronising device counts."""

    if active_indices is None or dormant_indices is None:
        raise CATConfigurationError("selector output buffers must be present")
    if diagnostics.active_count_device is None or diagnostics.dormant_count_device is None:
        raise CATConfigurationError("selector output requires device count aliases")
    if active_indices.dtype != torch.int64 or dormant_indices.dtype != torch.int64:
        raise CATConfigurationError("selector index buffers must be CUDA int64")
    if not active_indices.is_cuda or not dormant_indices.is_cuda:
        raise CATConfigurationError("selector index buffers must remain CUDA resident")
    if active_indices.device != dormant_indices.device:
        raise CATConfigurationError("selector index buffers must use one CUDA device")
    if active_indices.ndim != 1 or dormant_indices.ndim != 1:
        raise CATConfigurationError("selector index buffers must be rank one")
    if not active_indices.is_contiguous() or not dormant_indices.is_contiguous():
        raise CATConfigurationError("selector index buffers must be contiguous")
    for name, count, buffer in (
        ("active", diagnostics.active_count_device, active_indices),
        ("dormant", diagnostics.dormant_count_device, dormant_indices),
    ):
        if (not isinstance(count, torch.Tensor) or count.device != active_indices.device
                or count.dtype != torch.int64 or count.ndim != 0 or not count.is_contiguous()):
            raise CATConfigurationError(f"{name} selector count must be a scalar int64 on the selector device")
        torch._assert_async(
            (count >= 0) & (count <= buffer.numel()),
            f"{name} selector count exceeds its output capacity",
        )
