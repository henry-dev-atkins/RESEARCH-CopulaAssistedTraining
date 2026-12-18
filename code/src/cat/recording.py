"""Passive supplied-storage recording for CAT steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch


CANONICAL_SECTION_IDS: tuple[str, ...] = (
    "data_to_device", "select_active", "forward", "loss", "exact_values",
    "prepare_exact_values", "estimate_dormant", "optimizer_state",
    "apply_update", "observe_active",
)
FEDERATED_PROTOCOL_EVENT_IDS: tuple[str, ...] = (
    "replay_models", "aggregate_models", "observe_server", "serialize_transfer",
)
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
AVAILABLE = 0
OPEN = 1
PENDING = 2
NO_ERROR = 0
INVALID_SOURCE = 1
FLOPS_OVERFLOW = 3
COUNT_OUT_OF_RANGE = 4
CUDA_SCALAR_FLOAT32 = 1
CUDA_COUNTED_VALUES_FLOAT32 = 2
CUDA_COUNT_INT64 = 3
HOST_INT64_FLOPS = 4
CUDA_INT64_FLOPS = 5
NEGATIVE_FLOPS = 2


@dataclass(frozen=True, slots=True)
class ScalarField:
    """Describe one setup-owned CUDA float32 scalar row."""

    name: str
    field_index: int
    values: torch.Tensor


@dataclass(frozen=True, slots=True)
class CountedField:
    """Describe one setup-owned CUDA float32 counted-prefix row."""

    name: str
    field_index: int
    values: torch.Tensor
    counts: torch.Tensor
    max_count: int


@dataclass(frozen=True, slots=True)
class ExactCapture:
    """Borrow one pending exact-message row until its consumer releases it."""

    full_flag: torch.Tensor
    count: torch.Tensor
    indices: torch.Tensor
    full_indices: torch.Tensor
    values: torch.Tensor
    local_step: int


@dataclass(frozen=True, slots=True)
class RecorderLayout:
    """Hold all experiment-allocated storage used by one recorder binding."""

    capacity: int
    device: torch.device
    stream: torch.cuda.Stream
    ordinal_indices: torch.Tensor
    boundary_events: tuple[tuple[torch.cuda.Event, ...], ...]
    global_step_rows: torch.Tensor
    scalar_fields: tuple[ScalarField, ...]
    counted_fields: tuple[CountedField, ...]
    section_flops: torch.Tensor
    step_flops: torch.Tensor
    error_rows: torch.Tensor
    release_state: torch.Tensor
    exact_values: torch.Tensor | None = None
    exact_indices: torch.Tensor | None = None
    exact_full_indices: torch.Tensor | None = None
    exact_full_rows: torch.Tensor | None = None
    exact_counts: torch.Tensor | None = None
    exact_local_steps: torch.Tensor | None = None
    protocol_events: tuple[tuple[torch.cuda.Event, torch.cuda.Event], ...] | None = None
    estimate_events: tuple[tuple[torch.cuda.Event, torch.cuda.Event], ...] | None = None
    observe_events: tuple[tuple[torch.cuda.Event, torch.cuda.Event], ...] | None = None
    predicate_workspace: torch.Tensor | None = None

def _check_tensor(tensor: torch.Tensor, *, name: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
    """Reject a supplied tensor unless its fixed ABI is exact."""

    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} has the wrong shape, dtype, device or layout")


def _timed(event: torch.cuda.Event, device: torch.device) -> bool:
    """Return whether an event is timed and belongs to the recorder device."""

    event_device = getattr(event, "device", None)
    return event_device in (None, device) and bool(getattr(event, "_enable_timing", True))


def _validate_layout(layout: RecorderLayout) -> None:
    """Validate supplied storage, descriptors, events and non-overlap before binding."""

    if not isinstance(layout.capacity, int) or isinstance(layout.capacity, bool) or layout.capacity <= 0:
        raise ValueError("recorder capacity must be a positive host integer")
    if layout.device.type != "cuda" or layout.stream.device != layout.device:
        raise ValueError("recorder device and stream must be CUDA and identical")
    max_prefix = max(
        1,
        *(field.max_count for field in layout.counted_fields),
        (layout.exact_values.shape[1] if layout.exact_values is not None else 0),
    )
    _check_tensor(
        layout.ordinal_indices,
        name="ordinal_indices",
        shape=(max_prefix,),
        dtype=torch.int64,
        device=layout.device,
    )
    if len(layout.boundary_events) != layout.capacity or any(len(row) != 22 for row in layout.boundary_events):
        raise ValueError("boundary_events must have shape [capacity, 22]")
    if any(not _timed(event, layout.device) for row in layout.boundary_events for event in row):
        raise ValueError("boundary events must be timing-enabled on the recorder device")
    event_locations: dict[int, str] = {}
    event_groups = [
        (f"boundary_events[{row_index}][{column_index}]", (event,))
        for row_index, row in enumerate(layout.boundary_events)
        for column_index, event in enumerate(row)
    ]
    for name, events in (
        *event_groups,
        ("protocol_events", layout.protocol_events or ()),
        ("estimate_events", layout.estimate_events or ()),
        ("observe_events", layout.observe_events or ()),
    ):
        for index, event_pair in enumerate(events):
            pair = event_pair if isinstance(event_pair, (tuple, list)) else (event_pair,)
            for position, event in enumerate(pair):
                location = f"{name}[{index}][{position}]"
                event_id = id(event)
                previous = event_locations.get(event_id)
                if previous is not None:
                    raise ValueError(f"recorder event is aliased at {previous} and {location}")
                event_locations[event_id] = location
    _check_tensor(layout.global_step_rows, name="global_step_rows", shape=(layout.capacity,), dtype=torch.int64, device=torch.device("cpu"))
    _check_tensor(layout.section_flops, name="section_flops", shape=(layout.capacity, 10), dtype=torch.int64, device=layout.device)
    _check_tensor(layout.step_flops, name="step_flops", shape=(layout.capacity,), dtype=torch.int64, device=layout.device)
    _check_tensor(layout.error_rows, name="error_rows", shape=(layout.capacity, 4), dtype=torch.int64, device=layout.device)
    _check_tensor(layout.release_state, name="release_state", shape=(layout.capacity,), dtype=torch.uint8, device=torch.device("cpu"))
    fields = (*layout.scalar_fields, *layout.counted_fields)
    if tuple(field.field_index for field in fields) != tuple(range(len(fields))):
        raise ValueError("field indices must be unique and contiguous")
    names = tuple(field.name for field in fields)
    if any(type(name) is not str or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("recorder field names must be non-empty and unique")
    if tuple(field.name for field in layout.scalar_fields) != ("train_loss",):
        raise ValueError("ordinary scalar fields must be train_loss at index zero")
    for field in layout.scalar_fields:
        _check_tensor(field.values, name=f"scalar field {field.name}", shape=(layout.capacity,), dtype=torch.float32, device=layout.device)
    for field in layout.counted_fields:
        if not isinstance(field.max_count, int) or isinstance(field.max_count, bool) or field.max_count <= 0:
            raise ValueError(f"counted field {field.name} has invalid max_count")
        _check_tensor(field.values, name=f"counted field {field.name} values", shape=(layout.capacity, field.max_count), dtype=torch.float32, device=layout.device)
        _check_tensor(field.counts, name=f"counted field {field.name} counts", shape=(layout.capacity,), dtype=torch.int64, device=layout.device)
    extension = (
        layout.exact_values,
        layout.exact_indices,
        layout.exact_full_indices,
        layout.exact_full_rows,
        layout.exact_counts,
        layout.exact_local_steps,
        layout.protocol_events,
        layout.estimate_events,
        layout.observe_events,
    )
    sink_extension = extension[:6]
    if any(item is not None for item in sink_extension):
        if any(item is None for item in sink_extension):
            raise ValueError("federated extension must be complete")
        max_active = layout.exact_values.shape[1]
        index_capacity = layout.exact_indices.shape[1]
        if max_active <= 0 or index_capacity <= 0 or index_capacity > max_active:
            raise ValueError("exact sink max_active must be positive")
        _check_tensor(layout.exact_values, name="exact_values", shape=(layout.capacity, max_active), dtype=torch.float32, device=layout.device)
        _check_tensor(layout.exact_indices, name="exact_indices", shape=(layout.capacity, index_capacity), dtype=torch.uint32, device=layout.device)
        if index_capacity < max_active:
            _check_tensor(
                layout.exact_full_indices,
                name="exact_full_indices",
                shape=(max_active,),
                dtype=torch.uint32,
                device=layout.device,
            )
        elif (
            layout.exact_full_indices.ndim != 1
            or layout.exact_full_indices.shape != (max_active,)
            or layout.exact_full_indices.dtype != torch.uint32
            or layout.exact_full_indices.device != layout.device
            or not layout.exact_full_indices.is_contiguous()
        ):
            raise ValueError("exact_full_indices has the wrong dtype, device or layout")
        _check_tensor(layout.exact_full_rows, name="exact_full_rows", shape=(layout.capacity,), dtype=torch.uint8, device=layout.device)
        _check_tensor(layout.exact_counts, name="exact_counts", shape=(layout.capacity,), dtype=torch.int64, device=layout.device)
        _check_tensor(layout.exact_local_steps, name="exact_local_steps", shape=(layout.capacity,), dtype=torch.int64, device=torch.device("cpu"))
        if len(layout.protocol_events) != 4 or any(len(pair) != 2 or not all(_timed(event, layout.device) for event in pair) for pair in layout.protocol_events):
            raise ValueError("federated layouts require four timed protocol event pairs")
    tensors = [
        layout.global_step_rows,
        layout.ordinal_indices,
        layout.section_flops,
        layout.step_flops,
        layout.error_rows,
        layout.release_state,
    ]
    tensors.extend(field.values for field in layout.scalar_fields)
    tensors.extend(field.values for field in layout.counted_fields)
    tensors.extend(field.counts for field in layout.counted_fields)
    if layout.predicate_workspace is not None:
        _check_tensor(
            layout.predicate_workspace,
            name="predicate_workspace",
            shape=layout.predicate_workspace.shape,
            dtype=torch.bool,
            device=layout.device,
        )
        if layout.predicate_workspace.ndim != 2 or layout.predicate_workspace.shape[0] != 2:
            raise ValueError("predicate_workspace must have shape [2, capacity]")
        tensors.append(layout.predicate_workspace)
    tensors.extend(item for item in extension[:6] if item is not None)
    for index, left in enumerate(tensors):
        left_start = left.data_ptr()
        left_end = left_start + left.numel() * left.element_size()
        for right in tensors[index + 1:]:
            if left.device != right.device:
                continue
            right_start = right.data_ptr()
            right_end = right_start + right.numel() * right.element_size()
            if max(left_start, right_start) < min(left_end, right_end):
                raise ValueError("recorder layout tensors must not overlap")


class StepRecorder:
    """Record into one experiment-owned fixed CUDA layout without querying it."""

    CANONICAL_SECTION_IDS: ClassVar[tuple[str, ...]] = CANONICAL_SECTION_IDS
    FEDERATED_PROTOCOL_EVENT_IDS: ClassVar[tuple[str, ...]] = FEDERATED_PROTOCOL_EVENT_IDS

    def __init__(self, layout: RecorderLayout | None, *, section_events_enabled: bool = True) -> None:
        """Bind supplied storage or the explicit disabled recording binding."""

        if type(section_events_enabled) is not bool:
            raise ValueError("section_events_enabled must be Boolean")
        if layout is not None:
            _validate_layout(layout)
        self._layout = layout
        self._section_events_enabled = section_events_enabled
        self._slot = -1
        self._section = -1
        self._section_cursor = -1
        capacity = 0 if layout is None else layout.capacity
        self._successful_estimate_slots = [False] * capacity
        self._successful_observe_slots = [False] * capacity

    @property
    def exact_capture_available(self) -> bool:
        """Return whether setup supplied the optional exact-message sink."""

        return self._layout is not None and self._layout.exact_values is not None

    def begin_step(self, global_step: int) -> int:
        """Reset an available row and record event zero."""

        if self._layout is None:
            return -1
        if not isinstance(global_step, int) or isinstance(global_step, bool) or global_step < 0:
            raise ValueError("global_step must be a non-negative host integer")
        if self._slot >= 0:
            raise RuntimeError("a CAT step is already open")
        slot = global_step % self._layout.capacity
        if int(self._layout.release_state[slot]) != AVAILABLE:
            raise RuntimeError("recorder slot is not available")
        self._successful_estimate_slots[slot] = False
        self._successful_observe_slots[slot] = False
        self._layout.global_step_rows[slot] = -1
        for field in self._layout.scalar_fields:
            field.values[slot].zero_()
        for field in self._layout.counted_fields:
            field.values[slot].zero_()
            field.counts[slot].zero_()
        self._layout.section_flops[slot].zero_()
        self._layout.step_flops[slot].zero_()
        self._layout.error_rows[slot].zero_()
        self._layout.error_rows[slot, 1] = -1
        self._layout.error_rows[slot, 2] = INT64_MIN
        self._layout.error_rows[slot, 3] = INT64_MIN
        if self._layout.exact_values is not None:
            self._layout.exact_values[slot].zero_()
            self._layout.exact_indices[slot].zero_()
            self._layout.exact_full_rows[slot].zero_()
            self._layout.exact_counts[slot].zero_()
            self._layout.exact_local_steps[slot] = 0
        self._layout.global_step_rows[slot] = global_step
        self._layout.release_state[slot] = OPEN
        self._layout.boundary_events[slot][0].record()
        self._slot = slot
        self._section = -1
        self._section_cursor = -1
        return slot

    def begin_section(self, section: str, step: int | None = None) -> None:
        """Record the next canonical section start."""

        if self._layout is None:
            return
        if self._slot < 0:
            raise RuntimeError("begin_step must precede recording")
        if step is not None and step != int(self._layout.global_step_rows[self._slot]):
            raise ValueError("section step does not match the open recorder row")
        index = self._section_index(section)
        expected = self._section_cursor + 1
        if index != expected:
            name = CANONICAL_SECTION_IDS[expected] if expected < 10 else "end"
            raise RuntimeError(f"CAT section order mismatch; expected {name}, got {section!r}")
        self._section = index
        self._section_cursor = index
        if self._section_events_enabled:
            self._layout.boundary_events[self._slot][2 * index + 1].record()

    def add_flops(self, value: int | torch.Tensor) -> None:
        """Add a checked host integer or supplied CUDA int64 counter."""

        if self._layout is None:
            return
        if self._slot < 0:
            raise RuntimeError("begin_step must precede recording")
        if self._section < 0:
            raise RuntimeError("add_flops requires an open section")
        if isinstance(value, int) and not isinstance(value, bool):
            if value < 0:
                self._set_error(2, -1, 0, value)
                return
            self._add_device_flops(value)
            return
        if not isinstance(value, torch.Tensor) or value.ndim != 0 or value.dtype != torch.int64 or value.device != self._layout.device:
            self._set_error(1, -1, CUDA_INT64_FLOPS, CUDA_INT64_FLOPS if isinstance(value, torch.Tensor) else 0)
            return
        self._add_device_flops(value)

    def write_value(self, field: str, value: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> None:
        """Copy one declared scalar or counted prefix into the current row."""

        if self._layout is None:
            return
        if self._slot < 0:
            raise RuntimeError("begin_step must precede recording")
        scalar = None
        for item in self._layout.scalar_fields:
            if item.name == field:
                scalar = item
                break
        if scalar is not None:
            if not isinstance(value, torch.Tensor) or value.ndim != 0 or value.dtype != torch.float32 or value.device != self._layout.device:
                self._set_error(1, scalar.field_index, CUDA_SCALAR_FLOAT32, CUDA_SCALAR_FLOAT32 if isinstance(value, torch.Tensor) else 0)
                return
            workspace = self._layout.predicate_workspace
            if workspace is None:
                raise RuntimeError("recorder predicate workspace is not configured")
            finite = workspace[0, 0]
            allowed = workspace[1, 0]
            finite.copy_(torch.isfinite(value))
            self._latch_device_error(~finite, INVALID_SOURCE, 1, 0)
            torch.eq(self._layout.error_rows[self._slot, 0], NO_ERROR, out=allowed)
            torch.logical_and(finite, allowed, out=allowed)
            torch.where(allowed, value, scalar.values[self._slot], out=scalar.values[self._slot])
            return
        counted = None
        for item in self._layout.counted_fields:
            if item.name == field:
                counted = item
                break
        if counted is None:
            raise ValueError(f"unknown recorder field: {field!r}")
        if not isinstance(value, tuple) or len(value) != 2:
            self._set_error(1, counted.field_index, CUDA_COUNTED_VALUES_FLOAT32, CUDA_COUNTED_VALUES_FLOAT32 if isinstance(value, tuple) else 0)
            return
        source, count = value
        if not isinstance(source, torch.Tensor) or source.ndim != 1 or source.dtype != torch.float32 or source.device != self._layout.device or not source.is_contiguous() or source.shape[0] > counted.max_count:
            self._set_error(1, counted.field_index, CUDA_COUNTED_VALUES_FLOAT32, CUDA_COUNTED_VALUES_FLOAT32 if isinstance(source, torch.Tensor) else 0)
            return
        if not isinstance(count, torch.Tensor) or count.ndim != 0 or count.dtype != torch.int64 or count.device != self._layout.device:
            self._set_error(1, counted.field_index, CUDA_COUNT_INT64, CUDA_COUNT_INT64 if isinstance(count, torch.Tensor) else 0)
            return
        workspace = self._layout.predicate_workspace
        if workspace is None or workspace.shape[1] < source.shape[0]:
            raise RuntimeError("recorder predicate workspace is not configured")
        valid_count = workspace[0, 0]
        finite_all = workspace[1, 0]
        torch.ge(count, 0, out=valid_count)
        torch.logical_and(valid_count, count <= counted.max_count, out=valid_count)
        torch.logical_and(valid_count, count <= source.shape[0], out=valid_count)
        valid_count_value = valid_count.clone()
        self._latch_count_error(~valid_count, counted.field_index, counted.max_count, count)
        finite = workspace[0, : source.shape[0]]
        ordinals = self._layout.ordinal_indices[: source.shape[0]]
        finite.copy_(torch.isfinite(source))
        torch.logical_or(finite, ordinals >= count, out=finite)
        torch.all(finite, out=finite_all)
        finite_all_value = finite_all.clone()
        self._latch_device_error(~finite_all, INVALID_SOURCE, 1, 0)
        allowed = workspace[1, 0]
        torch.logical_and(valid_count_value, finite_all_value, out=allowed)
        torch.logical_and(allowed, self._layout.error_rows[self._slot, 0] == NO_ERROR, out=allowed)
        allowed_value = allowed.clone()
        prefix = workspace[1, : source.shape[0]]
        torch.lt(ordinals, count, out=prefix)
        torch.logical_and(prefix, allowed_value, out=prefix)
        torch.where(
            prefix,
            source,
            counted.values[self._slot, : source.shape[0]],
            out=counted.values[self._slot, : source.shape[0]],
        )
        torch.where(allowed_value, count, counted.counts[self._slot], out=counted.counts[self._slot])

    def end_section(self, section: str, step: int | None = None, *, outcome: str | None = None) -> None:
        """Record the matching canonical section end."""

        del outcome

        if self._layout is None:
            return
        if self._slot < 0:
            raise RuntimeError("begin_step must precede recording")
        if step is not None and step != int(self._layout.global_step_rows[self._slot]):
            raise ValueError("section step does not match the open recorder row")
        index = self._section_index(section)
        if index != self._section:
            raise RuntimeError(f"CAT section is not open: {section!r}")
        if self._section_events_enabled:
            self._layout.boundary_events[self._slot][2 * index + 2].record()
        self._section = -1

    def end_step(self, step: int | None = None, *, outcome: str | None = None) -> None:
        """Record event 21 and mark the row pending for external reconciliation."""

        if self._layout is None:
            return
        if self._slot < 0:
            raise RuntimeError("no CAT step is open")
        if step is not None and step != int(self._layout.global_step_rows[self._slot]):
            raise ValueError("step does not match the open recorder row")
        if self._section >= 0:
            if outcome != "failed":
                raise RuntimeError("a CAT section is still open")
            if self._section_events_enabled:
                self._layout.boundary_events[self._slot][2 * self._section + 2].record()
            self._section = -1
        self._layout.boundary_events[self._slot][21].record()
        self._layout.release_state[self._slot] = PENDING
        self._slot = -1

    def _release_slot(self, slot: int) -> None:
        """Release one pending slot after its measurement prefix is reconciled."""

        if self._layout is None:
            return
        if type(slot) is not int or not 0 <= slot < self._layout.capacity:
            raise ValueError("recorder slot is outside the recorder capacity")
        if int(self._layout.release_state[slot]) != PENDING:
            raise RuntimeError("recorder slot is not pending reconciliation")
        self._successful_estimate_slots[slot] = False
        self._successful_observe_slots[slot] = False
        self._layout.release_state[slot] = AVAILABLE

    def _boundary_events(self, slot: int) -> tuple[torch.cuda.Event, ...]:
        """Return one borrowed boundary-event row for reconciliation."""

        if self._layout is None:
            raise RuntimeError("boundary events are unavailable on a disabled recorder")
        if type(slot) is not int or not 0 <= slot < self._layout.capacity:
            raise ValueError("boundary events slot is outside the recorder capacity")
        return self._layout.boundary_events[slot]

    def _protocol_events(self) -> tuple[tuple[torch.cuda.Event, torch.cuda.Event], ...]:
        """Return the fixed setup-owned federated protocol event pairs."""

        if self._layout is None or self._layout.protocol_events is None:
            raise RuntimeError("federated protocol events are unavailable on this recorder")
        return self._layout.protocol_events

    def _event_pair(self, name: str, slot: int) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        """Return a validated setup-owned auxiliary event pair."""

        if self._layout is None:
            raise RuntimeError(f"{name} are unavailable on a disabled recorder")
        events = getattr(self._layout, name)
        if events is None:
            raise RuntimeError(f"{name} were not supplied by the experiment")
        if type(slot) is not int or not 0 <= slot < self._layout.capacity:
            raise ValueError(f"{name} slot is outside the recorder capacity")
        if int(self._layout.release_state[slot]) not in (OPEN, PENDING):
            raise RuntimeError(f"{name} slot is not active or pending")
        return events[slot]

    def capture_exact(self, active_indices: torch.Tensor, active_count: torch.Tensor, active_values: torch.Tensor, local_step: int) -> None:
        """Copy a supplied exact-active prefix into the optional federated sink."""

        if self._layout is None:
            return
        if self._layout.exact_values is None:
            raise RuntimeError("exact capture is unavailable for an ordinary layout")
        if self._slot < 0:
            raise RuntimeError("begin_step must precede recording")
        if not isinstance(local_step, int) or isinstance(local_step, bool):
            raise ValueError("local_step must be a host integer")
        max_active = self._layout.exact_values.shape[1]
        index_capacity = self._layout.exact_indices.shape[1]
        if not isinstance(active_indices, torch.Tensor) or active_indices.ndim != 1 or active_indices.shape[0] > max_active or active_indices.device != self._layout.device or active_indices.dtype != torch.uint32 or not active_indices.is_contiguous():
            raise ValueError("exact source has the wrong shape, dtype or device")
        if not isinstance(active_values, torch.Tensor) or active_values.ndim != 1 or active_values.shape[0] > max_active or active_values.device != self._layout.device or active_values.dtype != torch.float32 or not active_values.is_contiguous():
            raise ValueError("exact source has the wrong shape, dtype or device")
        if not isinstance(active_count, torch.Tensor) or active_count.ndim != 0 or active_count.dtype != torch.int64 or active_count.device != self._layout.device or active_indices.shape != active_values.shape:
            raise ValueError("exact count or prefix is invalid")
        valid_count = (
            (active_count >= 0)
            & (active_count <= max_active)
            & (active_count <= active_values.shape[0])
            & ((active_count <= index_capacity) | (active_count == max_active))
        )
        self._latch_count_error(~valid_count, 0, max_active, active_count)
        finite = torch.isfinite(active_values).logical_or(self._layout.ordinal_indices[: active_values.shape[0]] >= active_count)
        index_values = active_indices.to(dtype=torch.int64)
        prefix = self._layout.ordinal_indices[: active_indices.shape[0]] < active_count
        in_range = index_values < self._layout.exact_full_indices.shape[0]
        increasing = torch.ones_like(prefix, dtype=torch.bool)
        if active_indices.shape[0] > 1:
            pairs = self._layout.ordinal_indices[1: active_indices.shape[0]] < active_count
            increasing[1:] = (~pairs) | (index_values[1:] > index_values[:-1])
        self._latch_device_error(~finite.all(), INVALID_SOURCE, 1, 0)
        self._latch_device_error(~(in_range.logical_or(~prefix).all()), INVALID_SOURCE, 1, 0)
        self._latch_device_error(~increasing.all(), INVALID_SOURCE, 1, 0)
        allowed = valid_count & finite.all() & in_range.logical_or(~prefix).all() & increasing.all() & (self._layout.error_rows[self._slot, 0] == NO_ERROR)
        ordinals = self._layout.ordinal_indices[: active_values.shape[0]]
        prefix = allowed & (ordinals < active_count)
        torch.where(
            prefix,
            active_values,
            self._layout.exact_values[self._slot, : active_values.shape[0]],
            out=self._layout.exact_values[self._slot, : active_values.shape[0]],
        )
        full_active = allowed & (active_count == max_active)
        self._layout.exact_full_rows[self._slot] = full_active.to(dtype=torch.uint8)
        partial = allowed & ~full_active
        full_row = full_active & (index_capacity == max_active)
        source_index_capacity = min(index_capacity, active_indices.shape[0])
        exact_indices = self._layout.exact_indices[self._slot, :source_index_capacity]
        index_ordinals = self._layout.ordinal_indices[:source_index_capacity]
        torch.where(
            (partial | full_row) & (index_ordinals < active_count),
            active_indices[:source_index_capacity].view(torch.int32),
            exact_indices.view(torch.int32),
            out=exact_indices.view(torch.int32),
        )
        torch.where(allowed, active_count, self._layout.exact_counts[self._slot], out=self._layout.exact_counts[self._slot])
        self._layout.exact_local_steps[self._slot] = local_step

    def _exact_capture_for_step(self, global_step: int) -> ExactCapture:
        """Return borrowed exact-message storage for one completed step."""

        if self._layout is None or self._layout.exact_values is None:
            raise RuntimeError("exact capture is unavailable on this recorder")
        if type(global_step) is not int or global_step < 0:
            raise ValueError("global_step must be a non-negative host integer")
        slot = global_step % self._layout.capacity
        if int(self._layout.global_step_rows[slot]) != global_step:
            raise RuntimeError("exact capture has no row for the requested step")
        if int(self._layout.release_state[slot]) != PENDING:
            raise RuntimeError("exact capture row is not closed")
        return ExactCapture(
            full_flag=self._layout.exact_full_rows[slot],
            count=self._layout.exact_counts[slot],
            indices=self._layout.exact_indices[slot],
            full_indices=self._layout.exact_full_indices,
            values=self._layout.exact_values[slot],
            local_step=int(self._layout.exact_local_steps[slot]),
        )

    def exact_capture_for_step(self, global_step: int) -> ExactCapture:
        """Return borrowed exact-message storage for one completed step."""

        return self._exact_capture_for_step(global_step)

    def release_slot(self, slot: int) -> None:
        """Release one completed recorder row after reconciliation."""

        self._release_slot(slot)

    def _section_index(self, section: str) -> int:
        """Return a canonical section index or fail before mutation."""

        try:
            return CANONICAL_SECTION_IDS.index(section)
        except ValueError as error:
            raise ValueError(f"unknown CAT section: {section!r}") from error

    def _set_error(self, code: int, field_index: int, expected: int, observed: int) -> None:
        """Store the first factual error and suppress later writes."""

        errors = self._layout.error_rows[self._slot]
        first = errors[0] == NO_ERROR
        errors[0].masked_fill_(first, code)
        errors[1].masked_fill_(first, field_index)
        errors[2].masked_fill_(first, expected)
        errors[3].masked_fill_(first, observed)

    def _latch_device_error(self, invalid: torch.Tensor, code: int, expected: int, observed: torch.Tensor) -> None:
        """Latch a device-derived factual error without reading it on the host."""

        errors = self._layout.error_rows[self._slot]
        first = (errors[0] == NO_ERROR) & invalid
        errors[0].masked_fill_(first, code)
        errors[1].masked_fill_(first, -1)
        errors[2].masked_fill_(first, expected)
        if isinstance(observed, int):
            errors[3].masked_fill_(first, observed)
        else:
            torch.where(first, observed, errors[3], out=errors[3])

    def _latch_count_error(self, invalid: torch.Tensor, field_index: int, expected: int, observed: torch.Tensor) -> None:
        """Record a counted-field capacity error with its declared field index."""

        errors = self._layout.error_rows[self._slot]
        first = (errors[0] == NO_ERROR) & invalid
        errors[0].masked_fill_(first, COUNT_OUT_OF_RANGE)
        errors[1].masked_fill_(first, field_index)
        errors[2].masked_fill_(first, expected)
        torch.where(first, observed, errors[3], out=errors[3])

    def _add_device_flops(self, value: int | torch.Tensor) -> None:
        """Add a device counter after checked section and step bounds."""

        section = self._layout.section_flops[self._slot, self._section]
        step = self._layout.step_flops[self._slot]
        if isinstance(value, int):
            section_safe = section <= INT64_MAX - value
            step_safe = step <= INT64_MAX - value
            valid = section_safe & step_safe
            self._latch_device_error(~valid, FLOPS_OVERFLOW, INT64_MAX, step + value)
            allowed = valid & (self._layout.error_rows[self._slot, 0] == NO_ERROR)
            torch.where(allowed, section + value, section, out=section)
            torch.where(allowed, step + value, step, out=step)
            return
        nonnegative = value >= 0
        section_safe = section <= INT64_MAX - value
        step_safe = step <= INT64_MAX - value
        valid = nonnegative & section_safe & step_safe
        self._latch_device_error(~nonnegative, NEGATIVE_FLOPS, 0, value)
        self._latch_device_error(nonnegative & ~(section_safe & step_safe), FLOPS_OVERFLOW, INT64_MAX, step + value)
        allowed = valid & (self._layout.error_rows[self._slot, 0] == NO_ERROR)
        torch.where(allowed, section + value, section, out=section)
        torch.where(allowed, step + value, step, out=step)
