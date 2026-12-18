"""Unified measurement evidence contracts for ordinary training."""

from __future__ import annotations

import json
import math
import os
import copy
from array import array
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import torch


def _capture_temporal_host_value(value: Any) -> Any:
    """Own a supported host value without touching CUDA or arbitrary copy hooks."""
    import torch

    seen: set[int] = set()
    memo: dict[int, Any] = {}

    def inspect(item: Any) -> None:
        """Return the inspect result for the supplied inputs."""
        if id(item) in seen:
            return
        seen.add(id(item))
        if getattr(item, "is_cuda", False):
            raise TemporalFlopFactError("recorder does not support device temporal FLOP operands")
        if isinstance(item, torch.Tensor):
            if type(item) is not torch.Tensor:
                raise TemporalFlopFactError("recorder cannot capture an opaque temporal FLOP operand")
            memo[id(item)] = item.detach().clone()
        elif type(item) in (list, tuple):
            for child in item:
                inspect(child)
        elif type(item) is dict:
            for key, child in item.items():
                inspect(key)
                inspect(child)
        elif isinstance(item, int) or type(item) in (float, str, bool, type(None), bytes):
            memo[id(item)] = item
        else:
            raise TemporalFlopFactError("recorder cannot capture an opaque temporal FLOP operand")

    inspect(value)
    return copy.deepcopy(value, memo)

from cat.flops import (
    FlopCountError, LowRankFlopFactError, PartialStepFlops, StepFlops,
    TemporalFlopFactError, checked_int64,
)
from experiments.metrics.evidence import (
    _materialise_language_activity,
    language_activity_row,
    learned_estimator_evidence_applicable,
    runtime_checkpoint_evidence,

    write_language_activity,
)
from experiments.metrics.flops import reduce_calculated_flops
from experiments.metrics.timing import (
    _DeferredStepFlops,
    _DeviceStepActivity,
)
from experiments.outputs import (
    ExistingResultError,
    OrdinaryTerminalMetadata,
    _os_path,
    _path_is_file,
    append_jsonl,
    finalize_ordinary_completed_result,
    load_ordinary_status,
    ordinary_required_artifacts,
    sha256_file,
    write_atomic,
    write_json_atomic,
)
from cat.recording import CANONICAL_SECTION_IDS, NO_ERROR, PENDING, RecorderLayout, ScalarField, StepRecorder

Outcome = Literal["completed", "failed"]
ORDINARY_EVENT_RING_MAX_STEPS = 256


class MoERouteFailure(RuntimeError):
    """A route error and the exclusive prefix preceding the affected update."""

    def __init__(self, step: int, layer: int, code: int) -> None:
        """Initialise the MoERouteFailure from the supplied arguments."""
        self.confirmed_prefix = step
        super().__init__(f"MoE routing failed at step {step}, layer {layer}, code {code}")


MEASUREMENT_CHECK_PRODUCTS: tuple[str, ...] = (
    "quality",
    "wall_time",
    "gpu_time",
    "flops",
    "memory",
    "resources",
)


def _warmup_activity_step(runtime: Any, *, step: int) -> int:
    """Return the selector context counter used for warm-up activity labels."""

    selector = getattr(runtime, "selector", None)
    context_step = getattr(
        selector,
        "selection_warmup_step",
        getattr(selector, "_selection_warmup_step_value", None),
    )
    return int(step) if context_step is None else int(context_step)


def _quantile(values: Sequence[float], q: float) -> float | None:
    """Return one linear quantile for a finite sequence of timing values."""

    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight

def normalise_measurement_reasons(
    product_reasons: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Return product reason lists for the current measurement check contract.

    Args:
        product_reasons: Mapping from product name to reason-code sequence.

    Returns:
        A dictionary with one list per supplied product.
    """

    return {
        str(product): [str(reason) for reason in reasons]
        for product, reasons in product_reasons.items()
    }


def _source_config_for_metrics(config: Any | None, provenance: Mapping[str, Any]) -> str:
    """Return the source config path used by ordinary metric rows."""

    source_config = provenance.get("source_config")
    if isinstance(source_config, str):
        return source_config
    configured = getattr(config, "source_config", None)
    if configured is not None:
        return Path(configured).as_posix()
    raise RuntimeError("terminal metadata lacks source_config")


@dataclass
class UnifiedMeasurements:
    """Record wall time, CUDA time, quality, and direct resources in one pass.

    Inputs are the result directory, resolved step capacity, and optional test
    event backend. The recorder uses one training trajectory. It writes the
    v1.8 ordinary root files directly at finalisation.
    """

    result_dir: Path
    event_capacity: int
    config: Any | None = None
    workload: Any | None = None
    event_factory: Callable[[], Any] | None = None
    synchronizer: Callable[[], None] | None = None
    execution_report_reader: Callable[[], Mapping[str, Any]] | None = None
    _execution_report_inclusive: bool = field(default=False, init=False, repr=False)
    step_flops_provider: Callable[..., Any] | None = field(default=None, init=False, repr=False)
    elapsed_ms: Callable[[Any, Any], float] | None = None
    hardware_name: str | None = None
    section_events_enabled: bool = True
    diagnostic_only: bool = False
    section_flops_enabled: bool = True
    language_activity_required: bool = False
    embedding_bytes_required: bool = False
    federated_bytes_required: bool = False
    _trajectory_start_ns: int | None = None
    _trajectory_end_ns: int | None = None
    _student_post_commit_guard_prefix: int | None = None
    _student_guard_retention_failed: bool = False
    _boundary_events: list[list[Any]] = field(default_factory=list)
    _estimate_events: list[tuple[Any, Any]] = field(default_factory=list)
    _observe_events: list[tuple[Any, Any]] = field(default_factory=list)
    _protocol_events: tuple[tuple[Any, Any], ...] | None = None
    _step_recorder: StepRecorder | None = field(default=None, init=False, repr=False)
    _diagnostic_joined_steps: set[int] = field(default_factory=set, init=False, repr=False)
    _diagnostic_sealed: bool = field(default=False, init=False, repr=False)
    _step_slots: dict[int, int] = field(default_factory=dict)
    _slot_steps: dict[int, int] = field(default_factory=dict)
    _flushed_step_rows: dict[int, dict[str, Any]] = field(default_factory=dict)
    _published_step_row_count: int | None = field(default=None, init=False, repr=False)
    _train_loss_values: Any | None = None
    _train_loss_present: dict[int, bool] = field(default_factory=dict)
    _active_write_step: int | None = None
    _flushed_section_rows: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    _flushed_estimate_gpu_ms: dict[int, float] = field(default_factory=dict)
    _flushed_observe_gpu_ms: dict[int, float] = field(default_factory=dict)
    _last_flushed_completed_step: int = 0
    _generated_dense_reader: Callable[[], int] | None = field(default=None, init=False, repr=False)
    _generated_dense_confirmed: int = field(default=0, init=False)
    _native_dense_report_bound: bool = field(default=False, init=False, repr=False)
    _native_dense_confirmed: int | None = field(default=None, init=False)
    _next_submitted_step: int = 0
    _active_steps: set[int] = field(default_factory=set)
    _active_sections: set[tuple[int, str]] = field(default_factory=set)
    _active_estimates: set[int] = field(default_factory=set)
    _active_observes: set[int] = field(default_factory=set)
    _section_ordinals: dict[int, int] = field(default_factory=dict)
    _step_outcomes: dict[int, Outcome] = field(default_factory=dict)
    _section_outcomes: dict[tuple[int, str], Outcome] = field(default_factory=dict)
    _estimate_outcomes: dict[int, Outcome] = field(default_factory=dict)
    _observe_outcomes: dict[int, Outcome] = field(default_factory=dict)
    _successful_estimate_steps: set[int] = field(default_factory=set)
    _successful_observe_steps: set[int] = field(default_factory=set)
    _completed_examples: int = 0
    _completed_tokens: int = 0
    _pending_completed_work: dict[int, tuple[int, int]] = field(default_factory=dict)
    _calculated_flop_rows: list[dict[str, Any]] = field(default_factory=list)
    _flop_failure_reasons: dict[int, str] = field(default_factory=dict, init=False)
    _flop_measurement_errors: list[dict[str, Any]] = field(default_factory=list, init=False)
    _deferred_calculated_step_flops: list[_DeferredStepFlops] = field(default_factory=list)
    _training_flops: int | None = 0
    _step_activity: dict[int, dict[str, Any]] = field(default_factory=dict)
    _cat_evidence: dict[int, tuple[Any, Any | None, Any | None]] = field(default_factory=dict)
    _device_step_activity: dict[int, _DeviceStepActivity] = field(default_factory=dict)
    _active_count_snapshots: Any | None = None
    _dormant_count_snapshots: Any | None = None
    _selected_index_snapshots: Any | None = None
    _selected_index_slots: dict[int, int] = field(default_factory=dict, init=False)
    _vision_closure_fact_snapshots: Any | None = None
    _selected_unit_mask_snapshots: Any | None = None
    _whole_unit_overshoot_snapshots: Any | None = None
    _lre_observe_i64_snapshots: Any | None = None
    _lre_query_i64_snapshots: Any | None = None
    _lre_query_f64_snapshots: Any | None = None
    _lre_factor_width_snapshots: Any | None = None
    _dormant_clip_scale_snapshots: Any | None = None
    _optimiser_fact_snapshots: Any | None = None
    _optimiser_fact_presence: dict[int, frozenset[str]] = field(default_factory=dict)
    _temporal_fact_snapshots: Any | None = None
    _temporal_fact_slots: dict[int, int] = field(default_factory=dict)
    _moe_route_fact_snapshots: Any | None = None
    _moe_language_activity_snapshots: Any | None = None
    _moe_route_status_snapshots: Any | None = None
    _route_failure: Any | None = None
    _update_stream_resident_bytes: int | None = None
    _update_stream_peak_resident_bytes: int | None = None
    _cuda_peak_memory_error: str | None = field(default=None, init=False)
    _lre_observe_fact_steps: set[int] = field(default_factory=set)
    _lre_observe_fact_slots: dict[int, int] = field(default_factory=dict)
    _lre_query_rank_by_step: dict[int, Any] = field(default_factory=dict)
    _lre_observe_facts_by_step: dict[int, dict[str, int | None]] = field(default_factory=dict)
    _lre_query_facts_by_step: dict[int, dict[str, int | float | None]] = field(default_factory=dict)
    _lre_observe_errors_by_step: dict[int, str] = field(default_factory=dict)
    _lre_query_errors_by_step: dict[int, str] = field(default_factory=dict)
    _lre_query_required_by_step: dict[int, bool] = field(default_factory=dict)
    _previous_projection_count: int | None = 0
    _previous_rank_truncation_count: int | None = 0
    _previous_rescue_eigendecomposition_count: int = 0
    _previous_rescue_retry_count: int = 0
    _diagnostic_metric_rows: list[dict[str, Any]] = field(default_factory=list)
    _deferred_diagnostic_metric_rows: list[dict[str, Any]] = field(default_factory=list)
    _selected_energy_fraction_snapshots: Any | None = None
    _selected_energy_applicable_snapshots: Any | None = None
    _active_set_digest_snapshots: Any | None = None
    _last_full_active_digest_snapshot: Any | None = None
    _last_full_active_digest_step: int | None = field(default=None, init=False)
    _estimator_state_digest_snapshots: Any | None = None
    _variance_requested_snapshots: Any | None = None
    _variance_selected_snapshots: Any | None = None
    _variance_fidelity_snapshots: Any | None = None
    _language_activity_rows: list[Mapping[str, Any]] = field(default_factory=list)
    _snapshot_artifact_paths: set[str] = field(default_factory=set)
    _estimator_health_rows: list[Mapping[str, Any]] = field(default_factory=list)
    _temporal_fill_report: Mapping[str, Any] | None = None
    _final_psd_report: Mapping[str, Any] | None = None
    _workload_total_coordinates: int | None = field(default=None, init=False)
    _static_selection_reports: dict[int, Mapping[str, Any]] = field(default_factory=dict, init=False)
    _cat_diagnostic_builder: Callable[..., None] | None = field(default=None, init=False, repr=False)
    _event_capacity_was_bounded: bool = field(default=False, init=False)

    _started: bool = False
    _ended: bool = False

    def __post_init__(self) -> None:
        """Validate capacity and allocate CUDA event pairs before training."""

        if self.event_capacity <= 0:
            raise ValueError("UnifiedMeasurements requires a positive resolved step capacity")
        if self.diagnostic_only and self.event_capacity != 1:
            raise ValueError("diagnostic measurements require exactly one slot")
        cat_config = getattr(self.config, "cat", None)
        if (
            not self.diagnostic_only
            and self.event_capacity >= ORDINARY_EVENT_RING_MAX_STEPS
            and getattr(cat_config, "enabled", False) is True
        ):
            self._event_capacity_was_bounded = True
            self.event_capacity = min(self.event_capacity, ORDINARY_EVENT_RING_MAX_STEPS)
        model = getattr(self.workload, "model", None)
        if model is None and callable(getattr(self.workload, "parameters", None)):
            model = self.workload
        parameters = getattr(model, "parameters", None)
        total = None
        if callable(parameters):
            total = sum(
                int(parameter.numel())
                for parameter in parameters()
                if bool(getattr(parameter, "requires_grad", False))
            )
        self._workload_total_coordinates = None if total is None else int(total)
        use_step_recorder = self.event_factory is None
        exact_capture_required = (
            self.federated_bytes_required
            and cat_config is not None
            and self._workload_total_coordinates is not None
            and self._workload_total_coordinates > 0
        )
        if exact_capture_required and not use_step_recorder:
            raise RuntimeError("federated CAT exact capture requires the CUDA step recorder")
        self._ensure_event_backend()
        if self.federated_bytes_required:
            self._protocol_events = tuple(
                (self._new_event(), self._new_event()) for _ in range(4)
            )
        if not use_step_recorder:
            self._boundary_events = [
                [self._new_event() for _ in range(len(CANONICAL_SECTION_IDS) + 1)]
                for _ in range(self.event_capacity)
            ]
            self._estimate_events = [
                (self._new_event(), self._new_event()) for _ in range(self.event_capacity)
            ]
            self._observe_events = [
                (self._new_event(), self._new_event()) for _ in range(self.event_capacity)
            ]
        import torch

        model = getattr(self.workload, "model", None)
        if model is None and callable(getattr(self.workload, "parameters", None)):
            model = self.workload
        parameters = getattr(model, "parameters", None)
        loss_device = None
        if callable(parameters):
            try:
                loss_device = next(parameters()).device
            except StopIteration:
                loss_device = None
        if loss_device is None:
            workload_device = getattr(self.workload, "device", None)
            if workload_device is not None:
                loss_device = torch.device(workload_device)
        if loss_device is None:
            loss_device = torch.device("cpu")
        self._train_loss_values = torch.empty(
            self.event_capacity,
            dtype=torch.float32,
            device=loss_device,
        )
        if use_step_recorder:
            if loss_device.type != "cuda":
                raise RuntimeError("ordinary production recording requires CUDA storage")
            boundary_events = tuple(
                tuple(self._new_event() for _ in range(len(CANONICAL_SECTION_IDS) * 2 + 2))
                for _ in range(self.event_capacity)
            )
            exact_index_capacity = self._workload_total_coordinates
            exact_full_indices = None
            if exact_capture_required:
                hinted_index_capacity = getattr(self.workload, "_cat_exact_index_capacity", None)
                if hinted_index_capacity is not None:
                    if type(hinted_index_capacity) is not int or not 1 <= hinted_index_capacity <= self._workload_total_coordinates:
                        raise ValueError("CAT exact index capacity is outside the workload coordinate domain")
                    exact_index_capacity = hinted_index_capacity
                exact_full_indices = getattr(self.workload, "_cat_exact_full_indices", None)
                if exact_full_indices is None:
                    exact_full_indices = torch.arange(
                        self._workload_total_coordinates,
                        device=loss_device,
                        dtype=torch.int64,
                    ).to(torch.uint32)
                if (
                    not isinstance(exact_full_indices, torch.Tensor)
                    or exact_full_indices.shape != (self._workload_total_coordinates,)
                    or exact_full_indices.dtype != torch.uint32
                    or exact_full_indices.device != loss_device
                    or not exact_full_indices.is_contiguous()
                ):
                    raise ValueError("CAT exact full indices have the wrong setup storage")
            exact_values = (
                torch.empty(
                    (self.event_capacity, self._workload_total_coordinates),
                    dtype=torch.float32,
                    device=loss_device,
                )
                if exact_capture_required
                else None
            )
            exact_indices = (
                torch.empty(
                    (self.event_capacity, exact_index_capacity),
                    dtype=torch.uint32,
                    device=loss_device,
                )
                if exact_capture_required
                else None
            )
            exact_counts = (
                torch.zeros(self.event_capacity, dtype=torch.int64, device=loss_device)
                if exact_capture_required
                else None
            )
            exact_local_steps = (
                torch.zeros(self.event_capacity, dtype=torch.int64, device="cpu")
                if exact_capture_required
                else None
            )
            protocol_events = (
                self._protocol_events
                if exact_capture_required
                else None
            )
            layout = RecorderLayout(
                capacity=self.event_capacity,
                device=loss_device,
                stream=torch.cuda.current_stream(device=loss_device),
                ordinal_indices=torch.arange(
                    self._workload_total_coordinates if exact_capture_required else 1,
                    device=loss_device,
                    dtype=torch.int64,
                ),
                boundary_events=boundary_events,
                global_step_rows=torch.full((self.event_capacity,), -1, dtype=torch.int64, device="cpu"),
                scalar_fields=(ScalarField("train_loss", 0, self._train_loss_values),),
                counted_fields=(),
                section_flops=torch.zeros((self.event_capacity, len(CANONICAL_SECTION_IDS)), dtype=torch.int64, device=loss_device),
                step_flops=torch.zeros(self.event_capacity, dtype=torch.int64, device=loss_device),
                error_rows=torch.zeros((self.event_capacity, 4), dtype=torch.int64, device=loss_device),
                release_state=torch.zeros(self.event_capacity, dtype=torch.uint8, device="cpu"),
                predicate_workspace=torch.empty(
                    (2, max(1, self._workload_total_coordinates or 1)),
                    dtype=torch.bool,
                    device=loss_device,
                ),
                exact_values=exact_values,
                exact_indices=exact_indices,
                exact_full_indices=exact_full_indices if exact_capture_required else None,
                exact_full_rows=(
                    torch.zeros(self.event_capacity, dtype=torch.uint8, device=loss_device)
                    if exact_capture_required
                    else None
                ),
                exact_counts=exact_counts,
                exact_local_steps=exact_local_steps,
                protocol_events=protocol_events,
                estimate_events=tuple(
                    (self._new_event(), self._new_event()) for _ in range(self.event_capacity)
                ),
                observe_events=tuple(
                    (self._new_event(), self._new_event()) for _ in range(self.event_capacity)
                ),
            )
            self._step_recorder = StepRecorder(layout, section_events_enabled=self.section_events_enabled)
            self._boundary_events = [list(row) for row in boundary_events]
            self._estimate_events = []
            self._observe_events = []
            if self.event_factory is not None:
                self._estimate_events = [
                    (self._new_event(), self._new_event()) for _ in range(self.event_capacity)
                ]
                self._observe_events = [
                    (self._new_event(), self._new_event()) for _ in range(self.event_capacity)
                ]

        self._preallocate_selector_count_snapshots()

    @property
    def exact_capture_available(self) -> bool:
        """Return whether the setup-owned federated exact sink is present."""

        return self._step_recorder is not None and self._step_recorder.exact_capture_available

    def capture_exact(
        self,
        active_indices: Any,
        active_count: Any,
        active_values: Any,
        local_step: int,
    ) -> None:
        """Forward exact-active capture to the setup-owned CAT recorder."""

        self._require_unsealed_diagnostic()
        if self._step_recorder is None:
            if self.federated_bytes_required:
                raise RuntimeError("federated exact capture is unavailable")
            return
        self._step_recorder.capture_exact(active_indices, active_count, active_values, local_step)

    def exact_capture_for_step(self, step: int) -> Any:
        """Return borrowed setup-owned exact storage for one completed CAT step."""

        self._require_unsealed_diagnostic()
        if self._step_recorder is None:
            raise RuntimeError("exact capture is unavailable on this recorder")
        return self._step_recorder.exact_capture_for_step(step)

    def begin_diagnostic(self) -> None:
        """Start a diagnostic recorder on its bound stream without an ordinary trajectory."""

        if not self.diagnostic_only:
            raise RuntimeError("diagnostic start requires diagnostic ownership")
        self._require_unsealed_diagnostic()
        if self._started:
            raise RuntimeError("diagnostic recorder already started")
        recorder = self._step_recorder
        if recorder is None or recorder._layout is None:
            raise RuntimeError("diagnostic start requires a bound step recorder")
        layout = recorder._layout
        if layout.device.type == "cuda":
            import torch

            if torch.cuda.current_stream(device=layout.device) != layout.stream:
                raise RuntimeError("diagnostic stream differs from the recorder stream")
        self._started = True

    def begin_trajectory(self) -> None:
        """Start one inclusive ordinary trajectory before iterator work."""

        if self.diagnostic_only:
            raise RuntimeError("diagnostic measurements cannot start an ordinary trajectory")
        self._require_unsealed_diagnostic()
        if self._started:
            raise RuntimeError("ordinary trajectory already started")
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._started = True
        self._trajectory_start_ns = perf_counter_ns()

    def bind_execution_report(self, reader: Callable[[], Mapping[str, Any]]) -> None:
        """Bind the implementation-owned completion report before execution."""

        self._require_unsealed_diagnostic()
        if self._started:
            raise RuntimeError("execution report reader must be bound before the trajectory starts")
        if not callable(reader):
            raise TypeError("execution report reader must be callable")
        if self.execution_report_reader is not None and self.execution_report_reader is not reader:
            raise RuntimeError("ordinary execution report reader is already bound")
        self.execution_report_reader = reader

    def bind_cat_execution_report(self, reader: Callable[[], Mapping[str, Any]]) -> None:
        """Bind CAT's inclusive ordinal report to the recorder's exclusive prefix API."""

        self.bind_execution_report(reader)
        self._execution_report_inclusive = True

    def bind_generated_dense_reader(self, reader: Callable[[], int]) -> None:
        """Bind the generated update prefix before its trajectory starts."""

        if self._started or self._generated_dense_reader is not None or not callable(reader):
            raise RuntimeError("generated dense reader must be bound once before training")
        self._generated_dense_reader = reader

    def bind_native_dense_report(self, reader: Callable[[], Mapping[str, Any]]) -> None:
        """Bind native dense completion evidence before training starts."""

        self.bind_execution_report(reader)
        self._native_dense_report_bound = True

    def _confirm_generated_dense(self) -> None:
        """Retain the generated update prefix after a successful stream join."""

        if self._generated_dense_reader is None:
            return
        prefix = self._generated_dense_reader()
        if type(prefix) is not int or prefix < self._generated_dense_confirmed:
            raise RuntimeError("generated dense completed prefix is invalid")
        self._generated_dense_confirmed = prefix

    def _read_confirmed_completed_step(self) -> int:
        """Read the completed prefix from the bound implementation report."""

        reader = self.execution_report_reader
        if reader is None:
            raise RuntimeError("ordinary boundary requires a bound execution report reader")
        report = reader()
        if not isinstance(report, Mapping):
            raise RuntimeError("execution report reader must return a mapping")
        self._last_execution_report = report
        value = report.get("completed_global_step")
        if type(value) is not int or value < -1:
            raise RuntimeError("execution report completed_global_step must be an integer >= -1")
        if self._native_dense_report_bound:
            required = {"completed_global_step", "first_failed_step", "runtime_error", "estimator_error"}
            if not required.issubset(report):
                raise RuntimeError("native execution report is missing required fields")
            failed_step = report["first_failed_step"]
            errors = (report["runtime_error"], report["estimator_error"])
            if type(failed_step) is not int or failed_step < -1:
                raise RuntimeError("native execution report has invalid failure step")
            if any(error is not None and (type(error) is not int or error == 0) for error in errors):
                raise RuntimeError("native execution report has invalid error code")
            if value > self._next_submitted_step or failed_step >= self._next_submitted_step:
                raise RuntimeError("native execution report exceeds submitted steps")
            if failed_step >= 0 and (failed_step != value or all(error is None for error in errors)):
                raise RuntimeError("native execution report has inconsistent failure evidence")
            host_prefix = self._last_flushed_completed_step
            while (self._step_outcomes.get(host_prefix) == "completed"
                   and host_prefix in self._pending_completed_work):
                host_prefix += 1
            confirmed = min(value, host_prefix)
            for row in self._language_activity_rows:
                step = row.get("global_step")
                status = row.get("routing_status")
                if status is not None and step is not None and step < confirmed:
                    if any(int(code.item()) != 0 for code in status):
                        confirmed = step
            if self._route_failure is not None:
                confirmed = min(confirmed, self._route_failure.confirmed_prefix)
            previous = self._native_dense_confirmed
            if previous is not None and confirmed < previous:
                raise RuntimeError("native confirmed prefix moved backwards")
            self._native_dense_confirmed = confirmed
            return confirmed
        if self._execution_report_inclusive and not self._native_dense_report_bound:
            return value + 1
        return value


    def end_trajectory(self, *, outcome: Outcome) -> None:
        """Join the stream once at the final boundary and close wall time."""

        self._require_unsealed_diagnostic()
        if not self._started or self._trajectory_start_ns is None:
            raise RuntimeError("ordinary trajectory was not started")
        if self._active_steps or self._active_sections:
            raise RuntimeError("cannot end ordinary trajectory with open ranges")
        if self._active_estimates or self._active_observes:
            raise RuntimeError("cannot end ordinary trajectory with open estimator ranges")
        if outcome == "completed":
            self._synchronize()
            self._trajectory_end_ns = perf_counter_ns()
            self._check_route_statuses(max(self._step_outcomes, default=-1) + 1)
            self._confirm_generated_dense()
            if self.execution_report_reader is not None:
                confirmed_step = self._read_confirmed_completed_step()
                completed_steps = [
                    step
                    for step, step_outcome in self._step_outcomes.items()
                    if step_outcome == "completed"
                ]
                recorded_prefix = max(completed_steps, default=-1) + 1
                if confirmed_step not in {recorded_prefix, recorded_prefix - 1}:
                    raise RuntimeError(
                        f"confirmed CAT prefix {confirmed_step} does not match recorded prefix "
                        f"{recorded_prefix}"
                    )
            completed_steps = [
                step for step, step_outcome in self._step_outcomes.items()
                if step_outcome == "completed"
            ]
            self._materialize_device_step_activity()
            for step in completed_steps:
                try:
                    self._materialize_lre_observe_facts([step])
                except LowRankFlopFactError as error:
                    self._record_flop_measurement_failure(step, error)
                    self._lre_observe_fact_steps.discard(step)
                    self._lre_observe_fact_slots.pop(step, None)
                    self._lre_query_rank_by_step.pop(step, None)
            self._materialize_deferred_calculated_step_flops()
        else:
            self._synchronize()
            self._trajectory_end_ns = perf_counter_ns()
            if not self.diagnostic_only:
                if self._generated_dense_reader is not None:
                    self._check_route_statuses(max(self._step_outcomes, default=-1) + 1)
                self._confirm_generated_dense()
                confirmed = self._last_flushed_completed_step
                if self.execution_report_reader is not None:
                    confirmed = self._read_confirmed_completed_step()
                    if self._native_dense_report_bound:
                        confirmed = self._native_dense_confirmed
                        assert confirmed is not None
                else:
                    while self._step_outcomes.get(confirmed) == "completed":
                        confirmed += 1
                if self._route_failure is not None:
                    confirmed = min(confirmed, self._route_failure.confirmed_prefix)
                if confirmed < self._last_flushed_completed_step:
                    raise RuntimeError("confirmed prefix moved backwards during failure cleanup")
                report = getattr(self, "_last_execution_report", {}) if self.execution_report_reader else {}
                selected = report.get("confirmed_physical_steps") if isinstance(report, Mapping) else None
                if selected is not None:
                    if (not isinstance(selected, (tuple, list)) or len(set(selected)) != len(selected)
                            or any(type(step) is not int or step < 0 or step not in self._step_outcomes
                                   or self._step_outcomes[step] != "completed" for step in selected)):
                        raise RuntimeError("federated confirmed steps do not match submitted steps")
                    pending = sorted(step for step in selected if step in self._step_slots)
                    if any(step not in self._pending_completed_work for step in pending):
                        raise RuntimeError("federated confirmed steps lack completed work")
                    self._materialize_completed_steps(pending)
                elif confirmed > self._last_flushed_completed_step and not self._student_guard_retention_failed:
                    self._flush_completed_prefix(confirmed, synchronize=False)
                suffix = {
                    step for step in self._step_slots
                    if selected is not None or self._student_guard_retention_failed or step >= confirmed
                }
                self._language_activity_rows = [
                    row for row in self._language_activity_rows
                    if (selected is not None or row.get("global_step", -1) < confirmed)
                    and row.get("global_step") not in suffix
                ]
                self._deferred_calculated_step_flops = [
                    row for row in self._deferred_calculated_step_flops if row.step not in suffix
                ]
                self._deferred_diagnostic_metric_rows = [
                    row for row in self._deferred_diagnostic_metric_rows
                    if row.get("source_step") not in suffix
                ]
                for step in sorted(suffix):
                    self._pending_completed_work.pop(step, None)
                    getattr(self, "_cat_evidence", {}).pop(step, None)
                    if self._step_outcomes.get(step) == "completed":
                        self._step_outcomes.pop(step)
                    self._device_step_activity.pop(step, None)
                    self._lre_observe_fact_steps.discard(step)
                    self._lre_observe_fact_slots.pop(step, None)
                    self._lre_query_rank_by_step.pop(step, None)
                    self._lre_observe_facts_by_step.pop(step, None)
                    self._lre_query_facts_by_step.pop(step, None)
                    getattr(self, "_lre_observe_errors_by_step", {}).pop(step, None)
                    getattr(self, "_lre_query_errors_by_step", {}).pop(step, None)
                    getattr(self, "_lre_query_required_by_step", {}).pop(step, None)
                    self._temporal_fact_slots.pop(step, None)
                    slot = self._step_slots.pop(step)
                    self._slot_steps.pop(slot, None)
                    getattr(self, "_optimiser_fact_presence", {}).pop(slot, None)
                    if self._step_recorder is not None:
                        self._step_recorder.release_slot(slot)

        for index, row in enumerate(self._language_activity_rows):
            if "materialised_activity" not in row:
                self._language_activity_rows[index] = {
                    **row,
                    "materialised_activity": _materialise_language_activity(row),
                }

        self._ended = True

    def abort_active_ranges(self) -> None:
        """Clear incomplete bookkeeping after a primary training failure."""

        self._require_unsealed_diagnostic()
        self._active_sections.clear()
        self._active_steps.clear()
        self._active_estimates.clear()
        self._active_observes.clear()


    def begin_step(self, step: int) -> int:
        """Record the complete-step start event for a preallocated slot."""

        self._require_unsealed_diagnostic()
        if not self._started or step in self._active_steps:
            raise RuntimeError(f"invalid begin_step({step})")
        if type(step) is not int or step != self._next_submitted_step:
            raise RuntimeError(
                "global_step must be the next submitted step: "
                f"expected {self._next_submitted_step}, got {step}"
            )
        if (
            self._event_capacity_was_bounded
            and step - self._last_flushed_completed_step >= self.event_capacity
            and all(
                candidate in self._pending_completed_work
                for candidate in range(self._last_flushed_completed_step, step)
            )
        ):
            self._flush_completed_prefix(step, synchronize=True)
        slot = self._assign_slot(step)
        self._next_submitted_step += 1
        self._active_steps.add(step)
        self._active_write_step = int(step)
        self._train_loss_present[int(step)] = False
        self._section_ordinals[step] = 0
        if self._step_recorder is None:
            self._record(self._boundary_events[slot][0])
        else:
            self._step_recorder.begin_step(step)
        return slot

    def end_step(self, step: int, *, outcome: Outcome) -> None:
        """Record the complete-step end event on successful steps."""

        self._require_unsealed_diagnostic()
        if step not in self._active_steps:
            raise RuntimeError(f"step was not active: {step}")
        if outcome == "completed" and self._section_ordinals.get(step) != len(CANONICAL_SECTION_IDS):
            raise RuntimeError(f"completed step {step} did not reach all canonical sections")
        if self._step_recorder is not None:
            self._step_recorder.end_step(step, outcome=outcome)
        self._active_steps.remove(step)
        if self._active_write_step == int(step):
            self._active_write_step = None
        self._step_outcomes[step] = outcome

    def _should_flush_ordinary_prefix(self, step: int) -> bool:
        """Return whether the bounded ordinary event ring needs a prefix flush."""

        if (
            self.diagnostic_only
            or not self._event_capacity_was_bounded
        ):
            return False
        boundary = int(step) + 1
        if boundary - self._last_flushed_completed_step < self.event_capacity:
            return False
        return all(
            candidate in self._pending_completed_work
            for candidate in range(self._last_flushed_completed_step, boundary)
        )

    def _require_unsealed_diagnostic(self) -> None:
        """Prevent mutation after a diagnostic join has begun."""

        if self.diagnostic_only and self._diagnostic_sealed:
            raise RuntimeError("diagnostic recorder is sealed")

    def seal_diagnostic(self) -> None:
        """Seal diagnostic recording before recovery from an early failure."""

        if not self.diagnostic_only:
            raise RuntimeError("diagnostic sealing requires diagnostic ownership")
        self._diagnostic_sealed = True

    def closed_diagnostic_step_outcome(self, step: int) -> str | None:
        """Return the outcome of one closed pending diagnostic step, if present."""

        if not self.diagnostic_only:
            raise RuntimeError("diagnostic outcome lookup requires diagnostic ownership")
        recorder = self._step_recorder
        slot = self._step_slots.get(step)
        if slot is None or recorder is None or recorder._layout is None:
            return None
        layout = recorder._layout
        if (self._slot_steps.get(slot) != step
                or int(layout.global_step_rows[slot]) != step
                or int(layout.release_state[slot]) != PENDING):
            return None
        return self._step_outcomes.get(step)

    def join_diagnostic_step(self, step: int) -> None:
        """Join the bound stream for one closed diagnostic step."""

        if not self.diagnostic_only:
            raise RuntimeError("diagnostic join requires diagnostic ownership")
        self._require_unsealed_diagnostic()
        recorder = self._step_recorder
        if recorder is None or recorder._layout is None:
            raise RuntimeError("diagnostic join requires a bound step recorder")
        slot = self._slot_for_step(step)
        layout = recorder._layout
        if (self._slot_steps.get(slot) != step or step not in self._step_outcomes
                or int(layout.global_step_rows[slot]) != step
                or int(layout.release_state[slot]) != PENDING):
            raise RuntimeError("diagnostic step is not pending")
        self._diagnostic_sealed = True
        self._diagnostic_joined_steps.discard(step)
        if layout.device.type == "cuda":
            import torch

            if torch.cuda.current_stream(device=layout.device) != layout.stream:
                raise RuntimeError("diagnostic stream differs from the recorder stream")
            layout.stream.synchronize()
        else:
            self._synchronize()
        self._diagnostic_joined_steps.add(step)

    def join_diagnostic_stream(self) -> None:
        """Seal and join a diagnostic stream without inspecting step evidence."""

        if not self.diagnostic_only or not self._started:
            raise RuntimeError("diagnostic stream join requires a started diagnostic recorder")
        self._require_unsealed_diagnostic()
        recorder = self._step_recorder
        if recorder is None or recorder._layout is None:
            raise RuntimeError("diagnostic stream join requires a bound step recorder")
        layout = recorder._layout
        self._diagnostic_sealed = True
        if layout.device.type == "cuda":
            import torch

            if torch.cuda.current_stream(device=layout.device) != layout.stream:
                raise RuntimeError("diagnostic stream differs from the recorder stream")
            layout.stream.synchronize()
        else:
            self._synchronize()

    def reconcile_failed_diagnostic_step(self, step: int) -> dict[str, Any]:
        """Read factual failed-step evidence after its successful stream join."""

        if not self.diagnostic_only:
            raise RuntimeError("diagnostic reconciliation requires diagnostic ownership")
        recorder = self._step_recorder
        if recorder is None or recorder._layout is None or step not in self._diagnostic_joined_steps:
            raise RuntimeError("diagnostic step has no successful stream join")
        slot = self._slot_for_step(step)
        layout = recorder._layout
        if (self._slot_steps.get(slot) != step or self._step_outcomes.get(step) != "failed"
                or int(layout.global_step_rows[slot]) != step
                or int(layout.release_state[slot]) != PENDING):
            raise RuntimeError("failed diagnostic step is not pending")
        error_row = layout.error_rows[slot].detach().cpu().tolist()
        attempted = self._train_loss_present.get(step, False)
        loss = None
        finite = None
        if error_row[0] == NO_ERROR and attempted:
            if self._train_loss_values is None:
                raise RuntimeError("diagnostic train_loss storage is unavailable")
            loss = float(self._train_loss_values[slot].detach().cpu().item())
            finite = math.isfinite(loss)
        return {"outcome": "failed", "error_row": error_row, "loss_attempted": attempted,
                "loss": loss, "loss_finite": finite}

    def release_diagnostic_slot(self, step: int) -> None:
        """Reconcile joined diagnostic evidence before releasing its slot."""

        if not self.diagnostic_only:
            raise RuntimeError("diagnostic release requires diagnostic ownership")
        import torch

        recorder = self._step_recorder
        if recorder is None or recorder._layout is None or step not in self._diagnostic_joined_steps:
            raise RuntimeError("diagnostic step has no successful stream join")
        slot = self._slot_for_step(step)
        layout = recorder._layout
        if (self._slot_steps.get(slot) != step or self._step_outcomes.get(step) != "completed"
                or int(layout.global_step_rows[slot]) != step
                or int(layout.release_state[slot]) != PENDING):
            raise RuntimeError("diagnostic step is not completed and pending")
        error = layout.error_rows[slot].detach().cpu().tolist()
        if error[0] != NO_ERROR:
            raise RuntimeError(f"diagnostic recorder error: {error}")
        if not self._train_loss_present.get(step, False) or self._train_loss_values is None:
            raise RuntimeError("diagnostic train_loss is missing")
        if not bool(torch.isfinite(self._train_loss_values[slot]).item()):
            raise RuntimeError("diagnostic train_loss must be finite")
        recorder.release_slot(slot)
        self._step_slots.pop(step)
        self._slot_steps.pop(slot)
        self._diagnostic_joined_steps.remove(step)

    def write_value(self, field: str, value: Any) -> None:
        """Stage one declared scalar for the current deferred measurement row."""

        self._require_unsealed_diagnostic()
        if field != "train_loss":
            raise ValueError(f"unknown ordinary recorder field: {field!r}")
        if self._active_write_step is None or self._train_loss_values is None:
            raise RuntimeError("ordinary recorder scalar write requires an active step")
        import torch

        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 0
            or value.dtype != torch.float32
            or value.device != self._train_loss_values.device
        ):
            raise TypeError("train_loss must be a scalar FP32 tensor on the recorder device")
        if self._step_recorder is None:
            slot = self._slot_for_step(self._active_write_step)
            self._train_loss_values[slot].copy_(value)
        else:
            self._step_recorder.write_value(field, value)
        self._train_loss_present[self._active_write_step] = True

    def materialize_temporal_losses(self, start_step: int, end_step: int) -> list[float]:
        """Read staged temporal-fill losses after a completed stream boundary.

        Args:
            start_step: Inclusive first completed global step.
            end_step: Exclusive completed-prefix boundary.

        Returns:
            Finite host loss values in global-step order.

        Assumptions:
            The requested steps have completed and their losses were staged by
            ``write_value`` during the CUDA training step.

        Operations:
            Joins the current stream, flushes the completed event prefix, then
            reads the recorder-owned loss rows at this boundary.

        Use case:
            Temporal-fill diagnostics need epoch means without a per-step host
            synchronisation in the training loop.
        """

        self._require_unsealed_diagnostic()
        if type(start_step) is not int or type(end_step) is not int:
            raise TypeError("temporal loss boundaries must be integers")
        if start_step < 0 or end_step <= start_step:
            raise ValueError("temporal loss boundaries must define a positive range")
        if end_step > self._next_submitted_step:
            raise RuntimeError("temporal loss boundary exceeds submitted training steps")
        if end_step > self._last_flushed_completed_step:
            self._flush_completed_prefix(end_step, synchronize=True)
        values: list[float] = []
        for step in range(start_step, end_step):
            row = self._flushed_step_rows.get(step)
            if row is None:
                raise RuntimeError(f"temporal loss row is unavailable for step {step}")
            value = row.get("train_loss")
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise RuntimeError(f"temporal loss row is not finite for step {step}")
            values.append(float(value))
        return values

    def begin_section(self, section: str, step: int) -> None:
        """Validate canonical order and record one section start event."""

        self._require_unsealed_diagnostic()
        if step not in self._active_steps:
            raise RuntimeError(f"section opened outside active step: {step}")
        ordinal = self._section_ordinals.get(step, 0)
        if ordinal >= len(CANONICAL_SECTION_IDS) or CANONICAL_SECTION_IDS[ordinal] != section:
            raise RuntimeError(
                f"section order mismatch at step {step}: expected "
                f"{CANONICAL_SECTION_IDS[ordinal] if ordinal < len(CANONICAL_SECTION_IDS) else None!r}, "
                f"got {section!r}"
            )
        key = (step, section)
        if key in self._active_sections:
            raise RuntimeError(f"section already active: {key}")
        if self._step_recorder is not None:
            self._step_recorder.begin_section(section)
        self._active_sections.add(key)

        if section == "estimate_dormant":
            self._begin_estimate_event(step)
        elif section == "observe_active":
            self._begin_observe_event(step)

    def end_section(self, section: str, step: int, *, outcome: Outcome) -> None:
        """Close one section range and record its outcome."""

        self._require_unsealed_diagnostic()
        key = (step, section)
        if key not in self._active_sections:
            raise RuntimeError(f"section was not active: {key}")
        ordinal = self._section_ordinals[step]
        if section == "estimate_dormant":
            self._end_estimate_event(step, outcome=outcome)
        elif section == "observe_active":
            self._end_observe_event(step, outcome=outcome)
        if self._step_recorder is None:
            if outcome == "completed" and self.section_events_enabled:
                self._record(self._boundary_events[self._slot_for_step(step)][ordinal + 1])
        else:
            self._step_recorder.end_section(section, outcome=outcome)

        self._active_sections.remove(key)
        self._section_outcomes[key] = outcome
        self._section_ordinals[step] = ordinal + 1

    def record_completed_work(self, *, step: int, examples: int = 0, tokens: int = 0) -> None:
        """Stage one completed step's work until its prefix is confirmed."""

        self._require_unsealed_diagnostic()
        if type(step) is not int or self._step_outcomes.get(step) != "completed":
            raise ValueError("completed work requires a completed global step")
        if step < self._last_flushed_completed_step or step not in self._step_slots:
            raise ValueError("completed work requires an unflushed global step")
        if step in self._pending_completed_work:
            raise ValueError(f"completed work already recorded for step {step}")
        expected_step = self._last_flushed_completed_step + len(self._pending_completed_work)
        if step != expected_step:
            raise ValueError(f"completed work is out of order: expected step {expected_step}, got {step}")
        if type(examples) is not int or type(tokens) is not int or examples < 0 or tokens < 0:
            raise ValueError("completed work counts must be nonnegative integers")
        self._pending_completed_work[step] = (examples, tokens)
        if self._should_flush_ordinary_prefix(step):
            self._flush_completed_prefix(step + 1, synchronize=True)

    def record_calculated_step_flops(
        self,
        *,
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None = None,
        estimate: Any | None = None,
        step_flops_provider: Callable[..., Any] | None = None,
        flop_facts: Any | None = None,
        allow_completed_step: bool = False,
        allow_missing_provider: bool = False,
    ) -> None:
        """Record realised direct FLOPs for supported ordinary steps."""

        self._require_unsealed_diagnostic()
        has_cat_diagnostics = getattr(selection, "diagnostics", None) is not None
        if (
            (examples > 0 or has_cat_diagnostics)
            and step not in self._step_activity
            and step not in self._device_step_activity
        ):
            self._capture_step_activity(
                step=step,
                runtime=runtime,
                selection=selection,
                allow_completed_step=allow_completed_step,
            )
        if examples > 0 and step not in self._lre_observe_fact_steps:
            snapshot_kwargs = {"step": step, "runtime": runtime}
            if allow_completed_step:
                snapshot_kwargs["allow_completed_step"] = True
            self._snapshot_lre_observe_facts(**snapshot_kwargs)
        if not self._flops_applicable(private={}):
            return
        if not self.section_flops_enabled:
            return
        if examples <= 0:
            return
        if any(row.step == step for row in self._deferred_calculated_step_flops):
            raise RuntimeError(f"calculated FLOP evidence already staged for step {step}")
        provider = step_flops_provider
        if provider is None:
            provider = getattr(self.workload, "step_flops", None)
        if not callable(provider):
            workload_protocol = getattr(self.workload, "metadata", {}).get("protocol_id") \
                if isinstance(getattr(self.workload, "metadata", None), Mapping) else None
            if workload_protocol is None:
                use_case = getattr(self.config, "use_case", None)
                workload_protocol = (use_case.get("protocol_id") if isinstance(use_case, Mapping)
                                     else getattr(use_case, "protocol_id", None))
            if not allow_missing_provider and workload_protocol != "synthetic_heavy_tail_copula":
                raise RuntimeError("calculated FLOP provider is required for measured ordinary steps")
            self._deferred_calculated_step_flops.append(
                _DeferredStepFlops(
                    step=step, examples=examples, selection=None, estimate=None,
                    full_active=self._selection_is_full_active(runtime, step),
                    step_flops_provider=None, immediate_result=None, runtime=runtime,
                    immediate_error=None, is_immediate=True,
                )
            )
            return
        provider_keywords = getattr(provider, "keywords", None)
        closure_state = provider_keywords.get("closure_state") if isinstance(provider_keywords, dict) else None
        vision_slot = None
        diagnostics = getattr(selection, "diagnostics", None)
        mask = getattr(diagnostics, "selected_unit_mask_device", None)
        active_handle = getattr(diagnostics, "active_count_device", None)
        indices = getattr(selection, "active_indices", None)
        if closure_state is not None and mask is not None and active_handle is not None and indices is not None:
            import torch
            if self._vision_closure_fact_snapshots is None:
                raise RuntimeError("vision closure membership staging is unavailable")
            vision_slot = self._slot_for_step(step)
            torch.ops.CAT.vision_closure_membership_out(
                indices, active_handle,
                closure_state["closure_owners"], mask, closure_state["parameter_closure_channels"],
                closure_state["closure_sizes"], closure_state["closure_forced"],
                self._vision_closure_fact_snapshots[vision_slot],
            )
        temporal_names = {"temporal_query_flops", "temporal_observe_flops"}
        temporal_only = (
            isinstance(flop_facts, Mapping)
            and bool(flop_facts)
            and set(flop_facts).issubset({"temporal_query_flops", "temporal_observe_flops"})
        )
        fact_slot = None if temporal_only else self._snapshot_dormant_clip_scale_fact(step, flop_facts)
        independent_physical = getattr(provider, "independent_physical_norm_flops", None)
        host_facts = {
            name: value for name, value in (flop_facts.items() if isinstance(flop_facts, Mapping) else ())
            if name in {"coupled_active_coordinates", "coupled_dormant_coordinates",
                        "decoupled_coordinates", "physical_norm_flops"}
            and isinstance(value, int) and not isinstance(value, bool)
        }
        try:
            if isinstance(flop_facts, Mapping):
                host_facts.update({name: _capture_temporal_host_value(flop_facts[name])
                                   for name in temporal_names if name in flop_facts})
        except TemporalFlopFactError as error:
            self._deferred_calculated_step_flops.append(_DeferredStepFlops(
                step=step, examples=examples, selection=None, estimate=None,
                full_active=self._selection_is_full_active(runtime, step),
                step_flops_provider=None, flop_fact_slot=fact_slot, host_flop_facts=host_facts,
                runtime=runtime,
                immediate_result=error, immediate_error=str(error), is_immediate=True,
                independent_physical_norm_flops=independent_physical,
            ))
            return
        route_facts = self._snapshot_moe_route_facts(provider, step)
        if route_facts is not None:
            flop_facts = {
                **(dict(flop_facts) if isinstance(flop_facts, Mapping) else {}),
                "moe_route_facts": route_facts,
            }
        diagnostics = getattr(selection, "diagnostics", None)
        selector_counts_deferred = diagnostics is not None
        device_facts_deferred = route_facts is not None or isinstance(flop_facts, Mapping) and any(
            bool(getattr(value, "is_cuda", False)) for value in flop_facts.values()
        )
        if selector_counts_deferred or device_facts_deferred or vision_slot is not None or step in self._lre_observe_fact_steps:
            cat_owned_evidence = step in getattr(self, "_cat_evidence", {})
            self._deferred_calculated_step_flops.append(
                _DeferredStepFlops(
                    step=step,
                    examples=examples,
                    selection=None if cat_owned_evidence else selection,
                    estimate=None if cat_owned_evidence else estimate,
                    step_flops_provider=None if cat_owned_evidence else provider,
                    full_active=self._selection_is_full_active(runtime, step),
                    flop_fact_slot=fact_slot,
                    host_flop_facts=host_facts,
                    vision_closure_fact_slot=vision_slot,
                    independent_physical_norm_flops=independent_physical,
                    runtime=runtime,
                    route_facts=(flop_facts or {}).get("moe_route_facts"),
                )
            )
            return
        provider_kwargs = dict(
            step=step,
            examples=examples,
            runtime=runtime,
            selection=selection,
            estimate=estimate,
        )
        if flop_facts is not None:
            provider_kwargs["flop_facts"] = (
                {**flop_facts, **{name: host_facts[name] for name in temporal_names if name in host_facts}}
                if isinstance(flop_facts, Mapping) else flop_facts
            )
        immediate_error = None
        try:
            step_flops = provider(**provider_kwargs)
        except (LowRankFlopFactError, TemporalFlopFactError, FlopCountError) as error:
            step_flops = error
            immediate_error = str(error)
        workload_protocol = getattr(self.workload, "metadata", {}).get("protocol_id") \
            if isinstance(getattr(self.workload, "metadata", None), Mapping) else None
        defer_partial = isinstance(step_flops, PartialStepFlops) and (
            any(value is not None for value in (selection, fact_slot, route_facts, vision_slot))
            or (estimate is not None and runtime is not None
                and workload_protocol not in {"transformer_wikitext2", "moe_wikitext2"})
        )
        cat_owned_evidence = step in getattr(self, "_cat_evidence", {})
        self._deferred_calculated_step_flops.append(
            _DeferredStepFlops(
                step=step, examples=examples,
                selection=None if cat_owned_evidence else (selection if defer_partial else None),
                estimate=None if cat_owned_evidence else (estimate if defer_partial else None),
                step_flops_provider=None if cat_owned_evidence else (provider if defer_partial else None),
                full_active=self._selection_is_full_active(runtime, step),
                immediate_result=(None if defer_partial else step_flops),
                immediate_error=immediate_error,
                is_immediate=not defer_partial, flop_fact_slot=fact_slot,
                host_flop_facts=host_facts, independent_physical_norm_flops=independent_physical,
                runtime=runtime,
            )
        )

    def record_completed_cat_step(
        self,
        *,
        step: int,
        examples: int,
        runtime: Any | None = None,
        selection: Any | None = None,
        estimate: Any | None = None,
        step_flops_provider: Callable[..., Any] | None = None,
        flop_facts: Any | None = None,
    ) -> None:
        """Record deferred facts after CAT has closed its public step."""

        if selection is None and estimate is None and flop_facts is None:
            selection, estimate, flop_facts = getattr(self, "_cat_evidence", {}).get(
                step,
                (None, None, None),
            )

        self.record_calculated_step_flops(
            step=step,
            examples=examples,
            runtime=runtime,
            selection=selection,
            estimate=estimate,
            step_flops_provider=step_flops_provider,
            flop_facts=flop_facts,
            allow_completed_step=True,
            allow_missing_provider=True,
        )

    def capture_cat_step(
        self,
        *,
        step: int,
        runtime: Any,
        selection: Any,
        estimate: Any | None = None,
        flop_facts: Any | None = None,
    ) -> None:
        """Stage CAT activity and estimator facts before CAT closes the step."""

        self._require_unsealed_diagnostic()
        if step not in self._step_activity and step not in self._device_step_activity:
            self._capture_step_activity(
                step=step,
                runtime=runtime,
                selection=selection,
            )
        if (getattr(selection, "diagnostics", None) is None and step not in self._device_step_activity
                and not self._cat_enabled()):
            self._step_activity[step] = self._missing_activity_row(runtime, step=step)
        if step not in self._lre_observe_fact_steps:
            self._snapshot_lre_observe_facts(step=step, runtime=runtime)
            self._cat_evidence = getattr(self, "_cat_evidence", {})
            self._cat_evidence[step] = (selection, estimate, flop_facts)
        diagnostic_builder = getattr(self, "_cat_diagnostic_builder", None)
        if diagnostic_builder is not None:
            diagnostic_builder(
                runtime=runtime,
                step=step,
                selection=selection,
            )

    def bind_cat_diagnostic_builder(self, builder: Callable[..., None]) -> None:
        """Bind the training-owned diagnostic row builder to the CAT boundary."""

        self._require_unsealed_diagnostic()
        if not callable(builder):
            raise TypeError("CAT diagnostic builder must be callable")
        if self._started:
            raise RuntimeError("CAT diagnostic builder must be bound before trajectory start")
        self._cat_diagnostic_builder = builder

    def _snapshot_dormant_clip_scale_fact(self, step: int, facts: Any | None) -> int | None:
        """Snapshot device optimiser facts into the step's event slot."""

        if facts is None:
            return None
        value = facts.get("dormant_clip_scale_non_unit") if isinstance(facts, Mapping) else facts
        snapshot = self._dormant_clip_scale_snapshots
        if snapshot is None:
            if value is not None:
                if not getattr(value, "is_cuda", False):
                    raise RuntimeError("dormant scale metadata must remain device-resident during training")
                raise RuntimeError("device dormant scale metadata requires CUDA snapshot storage")
            if isinstance(facts, Mapping):
                for name in ("coupled_active_coordinates", "coupled_dormant_coordinates",
                             "decoupled_coordinates", "physical_norm_flops"):
                    counter = facts.get(name)
                    if isinstance(counter, bool):
                        raise TypeError(f"{name} must be an integer, not a boolean")
                    if counter is not None and not isinstance(counter, int):
                        raise RuntimeError(f"{name} requires CUDA snapshot storage or a host integer")
            return None
        import torch

        slot = self._slot_for_step(step)
        names = ("coupled_active_coordinates", "coupled_dormant_coordinates",
                 "decoupled_coordinates", "physical_norm_flops")
        if isinstance(facts, Mapping):
            for name in names:
                if isinstance(facts.get(name), bool):
                    raise TypeError(f"{name} must be an integer, not a boolean")
        present = {name for name in names if isinstance(facts, Mapping)
                   and facts.get(name) is not None and not isinstance(facts[name], int)}
        if value is not None:
            present.add("dormant_clip_scale_non_unit")
        self._optimiser_fact_presence[slot] = frozenset(present)
        if value is not None:
            if not getattr(value, "is_cuda", False):
                raise RuntimeError("dormant scale metadata must remain device-resident during training")
            if value.dtype is not torch.bool or value.numel() != 1:
                raise RuntimeError("dormant scale metadata must be a CUDA boolean scalar")
            snapshot[slot].copy_(value.reshape(()), non_blocking=True)
        integer_snapshot = self._optimiser_fact_snapshots
        if integer_snapshot is None and any(name in present for name in names):
            raise RuntimeError("device optimiser facts require CUDA snapshot storage")
        if integer_snapshot is not None and isinstance(facts, Mapping):
            import torch

            for column, name in enumerate(
                (
                    "coupled_active_coordinates",
                    "coupled_dormant_coordinates",
                    "decoupled_coordinates",
                    "physical_norm_flops",
                )
            ):
                counter = facts.get(name)
                if counter is None:
                    continue
                if isinstance(counter, int):
                    continue
                if (
                    not isinstance(counter, torch.Tensor)
                    or not counter.is_cuda
                    or counter.dtype != torch.int64
                    or counter.numel() != 1
                ):
                    raise RuntimeError(f"{name} must be a CUDA int64 scalar")
                integer_snapshot[slot, column].copy_(counter.reshape(()), non_blocking=True)
        return slot

    def _record_provider_step_flops(self, *, step: int, step_flops: Any | None) -> None:
        """Record one optional calculated-FLOP provider result."""

        if step_flops is None:
            self._flop_measurement_errors.append({
                "code": "missing_flop_evidence", "global_step": step,
                "field": "step_flops", "expected": "complete FLOP facts",
                "observed": None, "message": "FLOP provider returned no step evidence",
            })
            self._record_unknown_flop_row(step)
            return
        if isinstance(step_flops, PartialStepFlops):
            self._record_partial_flops(step, step_flops)
            return
        if not isinstance(step_flops, StepFlops):
            raise TypeError("step_flops provider must return cat.flops.StepFlops")
        self._record_step_flop_row(step=step, step_flops=step_flops)

    def _record_partial_flops(self, step: int, result: PartialStepFlops) -> None:
        """Retain known operation facts and report the missing components."""

        for name, section, reason in result.missing_components:
            if (name, section) in {("section_flops.estimate_dormant", "estimate_dormant"),
                                   ("section_flops.observe_active", "observe_active")}:
                self._flop_measurement_errors.append({
                    "code": "missing_lowrank_flop_facts", "global_step": step,
                    "field": name, "expected": "complete LowRank FLOP facts",
                    "observed": None, "message": reason,
                })
            else:
                self._flop_measurement_errors.append({
                    "code": "missing_flop_component", "global_step": step,
                    "field": name, "expected": "complete FLOP component",
                    "observed": None, "message": f"{section}: {reason}",
                })
        if result.physical_norm_flops is None:
            self._flop_measurement_errors.append({
                "code": "missing_physical_norm_flops", "global_step": step,
                "field": "physical_norm_flops", "expected": "complete physical norm FLOPs",
                "observed": None, "message": "physical norm FLOP facts are unavailable",
            })
        values = tuple(result.section_flops.values())
        step_total = None if any(value is None for value in values) else checked_int64(sum(values), "step_flops")
        if step_total is None or self._training_flops is None:
            self._training_flops = None
        else:
            try:
                self._training_flops = checked_int64(self._training_flops + step_total, "training_flops")
            except FlopCountError as error:
                self._training_flops = None
                self._flop_measurement_errors.append({
                    "code": "invalid_flop_count", "global_step": step, "field": error.field,
                    "expected": "nonnegative int64", "observed": error.observed, "message": str(error),
                })
        self._calculated_flop_rows.append({
            "global_step": step, "operation_flops": dict(result.operation_flops),
            "operation_sections": dict(result.operation_sections),
            "section_flops": dict(result.section_flops), "step_flops": step_total,
            "physical_norm_flops": result.physical_norm_flops, "training_flops": self._training_flops,
        })

    def _record_numeric_flop_error(self, step: int, error: FlopCountError, physical: int | None = None) -> None:
        """Record a confirmed invalid count without inventing any step facts."""

        self._flop_measurement_errors.append({
            "code": "invalid_provider_flop_count", "global_step": step, "field": error.field,
            "expected": "nonnegative int64", "observed": error.observed, "message": str(error),
        })
        self._record_unknown_flop_row(step, physical)

    def _record_flop_measurement_failure(self, step: int, error: Exception, physical: int | None = None) -> None:
        """Record an explicit FLOP measurement failure for one completed step."""

        if isinstance(error, TemporalFlopFactError):
            kind = "temporal"
            reason = "missing_temporal_flop_facts"
        else:
            kind = "lowrank"
            reason = "missing_lowrank_flop_facts"
        failure_reasons = getattr(self, "_flop_failure_reasons", None)
        if failure_reasons is None:
            failure_reasons = {}
            self._flop_failure_reasons = failure_reasons
        failure_reasons[step] = reason
        self._flop_measurement_errors.append({
            "code": f"missing_{kind}_flop_facts", "global_step": step,
            "field": "step_flops", "expected": "complete FLOP facts",
            "observed": None, "message": str(error),
        })
        self._record_unknown_flop_row(step, physical)

    def _record_unknown_flop_row(self, step: int, physical: int | None = None) -> None:
        """Implement the record unknown flop row operation for the supplied inputs."""
        self._training_flops = None
        self._calculated_flop_rows = [
            row for row in self._calculated_flop_rows
            if int(row.get("global_step", -1)) != int(step)
        ]
        self._calculated_flop_rows.append({
            "global_step": step, "operation_flops": {}, "operation_sections": {},
            "section_flops": {name: None for name in CANONICAL_SECTION_IDS},
            "step_flops": None, "physical_norm_flops": physical, "training_flops": None,
        })

    def _record_step_flop_row(self, *, step: int, step_flops: StepFlops) -> None:
        """Append one reconciled calculated-FLOP row from a workload provider."""
        operations = dict(step_flops.operation_flops)
        owners = dict(step_flops.operation_sections)
        supplied = dict(step_flops.section_flops)
        if set(operations) != set(owners) or any(owner not in CANONICAL_SECTION_IDS for owner in owners.values()):
            raise ValueError("FLOP operation owners must match canonical sections")
        for name, value in operations.items():
            checked_int64(value, f"operation_flops.{name}")
        checked_int64(step_flops.physical_norm_flops, "physical_norm_flops")
        extras = [name for name in supplied if name not in CANONICAL_SECTION_IDS]
        for name in extras:
            if not isinstance(name, str) or not name:
                raise TypeError("extra FLOP section names must be nonempty strings")
            raw = supplied[name]
            if type(raw) not in (str, int, float, bool, type(None)):
                raise TypeError(f"section_flops.{name} must have a JSON-safe scalar value")
            observed = str(raw) if type(raw) is float and not math.isfinite(raw) else raw
            self._flop_measurement_errors.append({"code": "noncanonical_section_flops", "global_step": step,
                "field": f"section_flops.{name}", "expected": "canonical section ID", "observed": observed,
                "message": "FLOP section is not canonical"})
        sections: dict[str, int | None] = {}
        for section in CANONICAL_SECTION_IDS:
            field = f"section_flops.{section}"
            owned = sum(value for name, value in operations.items() if owners[name] == section)
            raw = supplied.get(section, "missing")
            if type(raw) is float and not math.isfinite(raw):
                raw = str(raw)
            if type(raw) not in (str, int, float, bool, type(None)):
                raise TypeError(f"{field} must have a JSON-safe scalar value")
            if section not in supplied:
                code, expected = "missing_section_flops", "nonnegative int64"
            elif type(raw) is not int or not 0 <= raw <= 2**63 - 1:
                code, expected = "invalid_section_flops", "nonnegative int64"
            elif owned > 2**63 - 1 or raw != owned:
                code, expected = "section_flops_mismatch", owned
            else:
                sections[section] = raw
                continue
            sections[section] = None
            self._flop_measurement_errors.append({"code": code, "global_step": step, "field": field,
                                                  "expected": expected, "observed": raw,
                                                  "message": f"{field} does not match checked operation facts"})
        declared = step_flops.step_flops
        if type(declared) not in (str, int, float, bool, type(None)):
            raise TypeError("step_flops must have a JSON-safe scalar value")
        observed = str(declared) if type(declared) is float and not math.isfinite(declared) else declared
        valid_declared = type(declared) is int and 0 <= declared <= 2**63 - 1
        if not valid_declared:
            self._flop_measurement_errors.append({"code": "invalid_declared_step_flops", "global_step": step,
                "field": "step_flops", "expected": "nonnegative int64", "observed": observed,
                "message": "invalid declared step FLOPs"})
        if any(value is None for value in sections.values()):
            self._flop_measurement_errors.append({"code": "unknown_section_flops", "global_step": step,
                                                  "field": "step_flops", "expected": "complete section FLOPs",
                                                  "observed": observed, "message": "section FLOPs are incomplete"})
            declared = None
        elif sum(sections.values()) > 2**63 - 1:
            self._flop_measurement_errors.append({"code": "section_sum_overflow", "global_step": step,
                                                  "field": "step_flops", "expected": sum(sections.values()),
                                                  "observed": observed,
                                                  "message": "section FLOP sum exceeds int64"})
            declared = None
        else:
            if not valid_declared:
                declared = None
            elif declared != sum(sections.values()):
                self._flop_measurement_errors.append({"code": "declared_step_flops_mismatch", "global_step": step,
                                                      "field": "step_flops", "expected": sum(sections.values()),
                                                      "observed": declared, "message": "declared step FLOPs do not match sections"})
                declared = None
            elif extras:
                self._flop_measurement_errors.append({"code": "noncanonical_section_step_flops", "global_step": step,
                    "field": "step_flops", "expected": "canonical sections only", "observed": declared,
                    "message": "extra section prevents a checked step total"})
                declared = None
        if declared is None or self._training_flops is None:
            self._training_flops = None
        else:
            try:
                self._training_flops = checked_int64(self._training_flops + declared, "training_flops")
            except FlopCountError as error:
                self._training_flops = None
                self._flop_measurement_errors.append({"code": "invalid_flop_count", "global_step": step,
                    "field": error.field, "expected": "nonnegative int64", "observed": error.observed,
                    "message": str(error)})
        categories = {
            "model_training_flops": ("forward", "loss", "exact_values", "prepare_exact_values"),
            "optimizer_flops": ("optimizer_state", "apply_update"),
            "cat_estimator_flops": ("estimate_dormant", "observe_active"),
        }
        category_values: dict[str, int | None] = {}
        for name, section_names in categories.items():
            values = [sections[owner] for owner in section_names]
            if any(value is None for value in values):
                category_values[name] = None
                continue
            try:
                category_values[name] = checked_int64(sum(values), name)
            except FlopCountError:
                category_values[name] = None
        self._calculated_flop_rows.append({"global_step": step, "operation_flops": operations,
                                           "operation_sections": owners, "section_flops": sections,
                                           "step_flops": declared,
                                           **category_values,
                                           "physical_norm_flops": step_flops.physical_norm_flops,
                                           "training_flops": self._training_flops})

    def record_final_runtime_evidence(
        self, runtime: Any | None, *, completed_global_step: int
    ) -> None:
        """Collect final estimator evidence after the trajectory stream join.

        Args:
            runtime: Optional CAT runtime with estimator state.
            completed_global_step: Number of completed optimiser steps.

        Returns:
            None.

        Assumptions:
            Training has already ended the trajectory and joined the stream.

        Operations:
            Reads boundary-safe estimator evidence once at the final boundary.

        Use case:
            Learned ordinary runs write root estimator health evidence.
        """

        self._require_unsealed_diagnostic()
        if runtime is None or completed_global_step <= 0:
            return
        self._record_runtime_evidence(
            runtime,
            completed_global_step=completed_global_step,
            checkpoint_id=None,
            keep_psd=True,
        )
        previous = self._step_activity.get(completed_global_step - 1)
        if previous is None:
            return
        self._step_activity[completed_global_step - 1] = previous

    def record_diagnostic_metric_row(self, row: Mapping[str, Any]) -> None:
        """Buffer one checkpoint metric row for final prefix completion."""

        self._require_unsealed_diagnostic()
        output = dict(row)
        output.setdefault("row_type", "checkpoint")
        prefix = int(output["completed_global_step"])
        wall_time_key = "cumulative_training_wall_time_seconds_at_checkpoint"
        if prefix <= 0:
            raise RuntimeError("checkpoint metrics require a positive completed prefix")
        if prefix <= self._last_flushed_completed_step:
            if wall_time_key not in output:
                raise RuntimeError("retained checkpoint prefix requires its recorded wall time")
            for step in range(prefix):
                retained = self._flushed_step_rows.get(step)
                sections = self._flushed_section_rows.get(step, ())
                if (
                    self._step_outcomes.get(step) != "completed"
                    or retained is None
                    or retained.get("global_step") != step
                    or tuple(section.get("section_id") for section in sections) != CANONICAL_SECTION_IDS
                    or any(section.get("global_step") != step for section in sections)
                    ):
                    raise RuntimeError(f"retained checkpoint prefix lacks complete evidence for step {step}")
                values = (retained.get("step_gpu_ms"), *(section.get("section_gpu_ms") for section in sections))
                if any(type(value) not in (int, float) for value in values):
                    raise RuntimeError(f"retained checkpoint prefix has invalid timing evidence for step {step}")
            wall_time = output[wall_time_key]
            if type(wall_time) not in (int, float) or not math.isfinite(wall_time) or wall_time < 0:
                raise RuntimeError("retained checkpoint prefix requires finite nonnegative recorded wall time")
        elif wall_time_key not in output:
            output["cumulative_training_wall_time_seconds_at_checkpoint"] = self.snapshot_boundary()
            confirmed_step = prefix
            if self.execution_report_reader is not None:
                confirmed_step = self._read_confirmed_completed_step()
                if confirmed_step != prefix:
                    raise RuntimeError(
                        f"checkpoint prefix {prefix} does not match confirmed step {confirmed_step}"
                    )
            self._flush_completed_prefix(confirmed_step, synchronize=False)
        else:
            if self.execution_report_reader is None:
                self._flush_completed_prefix(prefix, synchronize=True)
            else:
                self._synchronize()
                confirmed_step = self._read_confirmed_completed_step()
                if confirmed_step != prefix:
                    raise RuntimeError(
                        f"checkpoint prefix {prefix} does not match confirmed step {confirmed_step}"
                    )
                self._flush_completed_prefix(confirmed_step, synchronize=False)
        self._diagnostic_metric_rows.append(output)

    def stage_diagnostic_metric_row(
        self,
        row: Mapping[str, Any],
        *,
        selected_energy_fraction_device: Any | None = None,
        selected_energy_applicable_device: Any | None = None,
        active_indices: Any | None = None,
        active_count: Any | None = None,
        full_active: bool = False,
        fatal_selector_status: Any | None = None,
        fatal_estimator_status: Any | None = None,
        estimator_state_digest_device: Any | None = None,
        variance_requested_device: Any | None = None,
        variance_selected_device: Any | None = None,
        variance_fidelity_device: Any | None = None,
    ) -> None:
        """Stage a per-step diagnostic row without forcing a measurement boundary."""

        self._require_unsealed_diagnostic()
        output = dict(row)
        prefix = int(output["completed_global_step"])
        if prefix <= 0:
            raise RuntimeError("diagnostic metric rows require a positive completed prefix")
        if (
            output.get("applicability") == "deferred"
            and estimator_state_digest_device is None
            and output.get("estimator_state_digest") is None
        ):
            raise RuntimeError(
                "deferred CAT diagnostic rows require an estimator-state digest"
            )
        if (selected_energy_fraction_device is None) != (
            selected_energy_applicable_device is None
        ):
            raise RuntimeError("selected-energy staging requires both device outputs")
        if selected_energy_fraction_device is not None:
            import torch

            if (
                self._selected_energy_fraction_snapshots is None
                or self._selected_energy_applicable_snapshots is None
            ):
                raise RuntimeError("selected-energy snapshots require CUDA recorder storage")
            if (
                not isinstance(selected_energy_fraction_device, torch.Tensor)
                or not selected_energy_fraction_device.is_cuda
                or selected_energy_fraction_device.dtype != torch.float64
                or selected_energy_fraction_device.numel() != 1
            ):
                raise RuntimeError("selected-energy fraction must be a CUDA FP64 scalar")
            if (
                not isinstance(selected_energy_applicable_device, torch.Tensor)
                or not selected_energy_applicable_device.is_cuda
                or selected_energy_applicable_device.dtype != torch.bool
                or selected_energy_applicable_device.numel() != 1
            ):
                raise RuntimeError("selected-energy applicability must be a CUDA boolean scalar")
            source_step = output.get("source_step")
            if type(source_step) is not int or source_step < 0:
                raise RuntimeError("selected-energy staging requires a nonnegative source step")
            slot = self._slot_for_step(source_step)
            self._selected_energy_fraction_snapshots[slot].copy_(
                selected_energy_fraction_device.reshape(()), non_blocking=True
            )
            self._selected_energy_applicable_snapshots[slot].copy_(
                selected_energy_applicable_device.reshape(()), non_blocking=True
            )
            output["_selected_energy_snapshot_slot"] = slot
            output["selected_mean_energy_fraction"] = None
            output["applicability"] = "deferred"
            output["validity"] = "deferred"
            output["reason"] = None
        if active_indices is not None:
            import torch

            if self._active_set_digest_snapshots is None:
                raise RuntimeError("active-set digest snapshots require CUDA recorder storage")
            source_step = output.get("source_step")
            if type(source_step) is not int or source_step < 0:
                raise RuntimeError("active-set digest staging requires a nonnegative source step")
            slot = self._slot_for_step(source_step)
            previous_step = source_step - 1
            if full_active and getattr(self, "_last_full_active_digest_step", None) == previous_step:
                cached_digest = getattr(self, "_last_full_active_digest_snapshot", None)
                if cached_digest is None:
                    raise RuntimeError("full-active digest cache is unavailable")
                self._active_set_digest_snapshots[slot].copy_(cached_digest, non_blocking=True)
            else:
                torch.ops.CAT.active_set_digest_out(
                    active_indices, active_count, fatal_selector_status,
                    fatal_estimator_status, self._active_set_digest_snapshots[slot],
                )
            if full_active:
                cached_digest = getattr(self, "_last_full_active_digest_snapshot", None)
                if cached_digest is None:
                    raise RuntimeError("full-active digest cache is unavailable")
                cached_digest.copy_(self._active_set_digest_snapshots[slot], non_blocking=True)
            self._last_full_active_digest_step = source_step if full_active else None
            output["_active_set_digest_snapshot_slot"] = slot
            output["active_set_digest"] = None
        if estimator_state_digest_device is not None:
            import torch

            if self._estimator_state_digest_snapshots is None:
                raise RuntimeError("estimator-state digest snapshots require CUDA recorder storage")
            if (
                not isinstance(estimator_state_digest_device, torch.Tensor)
                or not estimator_state_digest_device.is_cuda
                or estimator_state_digest_device.dtype != torch.int64
                or estimator_state_digest_device.numel() != 4
            ):
                raise RuntimeError("estimator-state digest must be four CUDA int64 words")
            source_step = output.get("source_step")
            if type(source_step) is not int or source_step < 0:
                raise RuntimeError("estimator-state digest staging requires a nonnegative source step")
            slot = self._slot_for_step(source_step)
            self._estimator_state_digest_snapshots[slot].copy_(
                estimator_state_digest_device.reshape(4), non_blocking=True
            )
            output["_estimator_state_digest_snapshot_slot"] = slot
            output["estimator_state_digest"] = None
        if (variance_requested_device is None) != (variance_selected_device is None):
            raise RuntimeError("variance staging requires requested and selected masses")
        if variance_requested_device is not None:
            import torch

            if (
                self._variance_requested_snapshots is None
                or self._variance_selected_snapshots is None
                or self._variance_fidelity_snapshots is None
            ):
                raise RuntimeError("variance snapshots require CUDA recorder storage")
            for value, name in (
                (variance_requested_device, "requested variance mass"),
                (variance_selected_device, "selected variance mass"),
            ):
                if (
                    not isinstance(value, torch.Tensor)
                    or not value.is_cuda
                    or value.dtype != torch.float64
                    or value.numel() != 1
                ):
                    raise RuntimeError(f"{name} must be a CUDA FP64 scalar")
            if variance_fidelity_device is None:
                raise RuntimeError("variance staging requires fidelity state")
            if (
                not isinstance(variance_fidelity_device, torch.Tensor)
                or not variance_fidelity_device.is_cuda
                or variance_fidelity_device.numel() != 1
                or variance_fidelity_device.dtype not in (torch.bool, torch.uint8)
            ):
                raise RuntimeError("variance fidelity must be a CUDA boolean or uint8 scalar")
            source_step = output.get("source_step")
            if type(source_step) is not int or source_step < 0:
                raise RuntimeError("variance staging requires a nonnegative source step")
            slot = self._slot_for_step(source_step)
            self._variance_requested_snapshots[slot].copy_(
                variance_requested_device.reshape(()), non_blocking=True
            )
            self._variance_selected_snapshots[slot].copy_(
                variance_selected_device.reshape(()), non_blocking=True
            )
            self._variance_fidelity_snapshots[slot].copy_(
                variance_fidelity_device.reshape(()), non_blocking=True
            )
            output["_variance_snapshot_slot"] = slot
            output["variance_mass_selected"] = None
            output["variance_mass_applicability"] = "deferred"
            output["variance_mass_reason"] = None
            output["variance_mass_interpretation"] = "deferred"
            for key in (
                "_variance_requested_device",
                "_variance_selected_device",
                "_variance_fidelity_device",
            ):
                output.pop(key, None)
        self._deferred_diagnostic_metric_rows.append(output)

    def _materialize_deferred_selected_energy_rows(self, completed_steps: Sequence[int]) -> None:
        """Materialise staged selected-energy scalars after the completed-prefix join."""

        if not self._deferred_diagnostic_metric_rows:
            return
        if (
            self._selected_energy_fraction_snapshots is None
            or self._selected_energy_applicable_snapshots is None
        ):
            return
        completed = set(int(step) for step in completed_steps)
        for row in self._deferred_diagnostic_metric_rows:
            slot = row.get("_selected_energy_snapshot_slot")
            source_step = row.get("source_step")
            if slot is None or source_step not in completed:
                continue
            applicable = bool(
                self._selected_energy_applicable_snapshots[int(slot)].detach().cpu().item()
            )
            fraction = float(
                self._selected_energy_fraction_snapshots[int(slot)].detach().cpu().item()
            )
            if not math.isfinite(fraction):
                raise RuntimeError("selected-energy fraction snapshot must be finite")
            row.pop("_selected_energy_snapshot_slot", None)
            row["selected_mean_energy_fraction"] = fraction if applicable else None
            row["applicability"] = "applicable" if applicable else "not_applicable"
            row["validity"] = "valid" if applicable else "invalid"
            row["reason"] = None if applicable else "estimated_update_energy_unavailable_or_degenerate"
            digest_slot = row.pop("_active_set_digest_snapshot_slot", None)
            if digest_slot is not None:
                if self._active_set_digest_snapshots is None:
                    raise RuntimeError("active-set digest snapshots are unavailable")
                digest = self._active_set_digest_snapshots[int(digest_slot)].detach().cpu().tolist()
                row["active_set_digest"] = bytes(digest).hex()
            estimator_digest_slot = row.pop("_estimator_state_digest_snapshot_slot", None)
            if estimator_digest_slot is not None:
                if self._estimator_state_digest_snapshots is None:
                    raise RuntimeError("estimator-state digest snapshots are unavailable")
                words = self._estimator_state_digest_snapshots[
                    int(estimator_digest_slot)
                ].detach().cpu().tolist()
                row["estimator_state_digest"] = "".join(
                    f"{int(word) & ((1 << 64) - 1):016x}" for word in words
                )
            variance_slot = row.pop("_variance_snapshot_slot", None)
            if variance_slot is not None:
                if (
                    self._variance_requested_snapshots is None
                    or self._variance_selected_snapshots is None
                    or self._variance_fidelity_snapshots is None
                ):
                    raise RuntimeError("variance snapshots are unavailable")
                requested = float(
                    self._variance_requested_snapshots[int(variance_slot)].detach().cpu().item()
                )
                selected = float(
                    self._variance_selected_snapshots[int(variance_slot)].detach().cpu().item()
                )
                fidelity = bool(
                    self._variance_fidelity_snapshots[int(variance_slot)].detach().cpu().item()
                )
                if (
                    not math.isfinite(requested)
                    or not math.isfinite(selected)
                    or requested <= 0.0
                    or selected < 0.0
                ):
                    row["variance_mass_selected"] = None
                    row["variance_mass_applicability"] = "not_applicable"
                    row["variance_mass_reason"] = "variance_score_unavailable_or_degenerate"
                    row["variance_mass_interpretation"] = None
                else:
                    row["variance_mass_selected"] = selected / requested
                    row["variance_mass_applicability"] = "applicable"
                    row["variance_mass_reason"] = None
                    row["variance_mass_interpretation"] = (
                        "qualified_covariance_score" if fidelity else "heuristic_only"
                    )

    def snapshot_boundary(self) -> float:
        """Return inclusive trajectory-prefix wall seconds at a checkpoint boundary."""

        self._require_unsealed_diagnostic()
        if self._ended:
            if self._trajectory_start_ns is None or self._trajectory_end_ns is None:
                raise RuntimeError("ordinary trajectory was not started or ended")
            return (self._trajectory_end_ns - self._trajectory_start_ns) / 1_000_000_000
        self._synchronize()
        boundary_clock = self._current_prefix_wall_time_seconds()
        self._check_route_statuses(max(self._step_outcomes, default=-1) + 1)
        if self._native_dense_report_bound:
            requested = max(self._step_outcomes, default=-1) + 1
            confirmed = self._read_confirmed_completed_step()
            if confirmed != requested:
                raise RuntimeError(f"snapshot prefix {requested} does not match confirmed prefix {confirmed}")
        self._confirm_generated_dense()
        return boundary_clock

    def student_warmup_boundary(
        self, completed_global_step: int, selector_receipt: Any, estimator_receipt: Any
    ) -> float:
        """Join and attribute a post-commit range failure before retaining its prefix."""
        self._require_unsealed_diagnostic()
        self._synchronize()
        boundary_clock = self._current_prefix_wall_time_seconds()
        if self.execution_report_reader is None:
            raise RuntimeError("Student warmup boundary requires an execution report")
        report = self.execution_report_reader()
        if not isinstance(report, Mapping):
            raise RuntimeError("Student warmup execution report must be a mapping")
        report_completed = report.get("completed_global_step")
        if self._execution_report_inclusive and not self._native_dense_report_bound:
            report_completed = int(report_completed) + 1
        selector_before = int(selector_receipt.item())
        estimator_before = int(estimator_receipt.item())
        if ((selector_before != 0 and report.get("runtime_error") != selector_before)
                or (estimator_before != 0 and report.get("estimator_error") != estimator_before)):
            raise RuntimeError("Student warmup latch receipt contradicts execution report")
        if selector_before != 0 or estimator_before != 0:
            raise RuntimeError(
                "Student warmup native status failed "
                f"(runtime_error={selector_before}, estimator_error={estimator_before})"
            )
        proven_guard = (
            report_completed == completed_global_step
            and report.get("first_failed_step") == -1
            and report.get("estimator_error") is None
            and (
                (
                    selector_before == 0
                    and estimator_before == 0
                    and report.get("runtime_error") == 8
                )
            )
        )
        if proven_guard:
            primary_error = RuntimeError("Student warmup range guard failed (runtime_error=8)")
            self._student_post_commit_guard_prefix = completed_global_step
            if completed_global_step > self._last_flushed_completed_step:
                try:
                    self._flush_completed_prefix(completed_global_step, synchronize=False)
                except BaseException as retention_error:
                    self._student_guard_retention_failed = True
                    primary_error.add_note(
                        f"warmup prefix retention failed: {type(retention_error).__name__}: {retention_error}"
                    )
            raise primary_error
        self._check_route_statuses(completed_global_step)
        if report_completed != completed_global_step:
            raise RuntimeError("Student warmup confirmed prefix does not match boundary")
        return boundary_clock

    def record_snapshot_completion(
        self,
        snapshot_entry: Mapping[str, Any],
        *,
        completed_global_step: int,
        checkpoint_id: str,
        cumulative_training_wall_time_seconds: float,
        checkpoint_artifact_completion_elapsed_seconds: float,
        runtime: Any | None,
    ) -> None:
        """Write one held-out producer snapshot completion row.

        Args:
            snapshot_entry: Snapshot writer row with path, digest, byte length,
                epoch, completed steps, and state digests.
            completed_global_step: Completed optimiser step at the snapshot.
            checkpoint_id: Stable checkpoint label from the producer plan.
            cumulative_training_wall_time_seconds: Wall time read at the
                allowed snapshot boundary.
            checkpoint_artifact_completion_elapsed_seconds: Time spent writing
                the snapshot artefact after the boundary.
            runtime: Optional CAT runtime used only for provenance digests.

        Returns:
            None.
        """

        self._require_unsealed_diagnostic()
        heldout_entry = snapshot_entry.get("evaluation_role") == "heldout_checkpoint"
        required = {
            "producer_result",
            "resolved_toml_sha256",
            "path",
            "byte_length",
            "sha256",
            "model_state_sha256",
        }
        required.update(
            {"snapshot_epoch", "completed_optimizer_steps"}
            if heldout_entry else {"epoch", "step"}
        )
        missing = sorted(required - set(snapshot_entry))
        if missing:
            raise ValueError(f"snapshot completion missing field(s): {missing}")
        path = Path(str(snapshot_entry["path"]))
        relative = path.as_posix()
        if path.is_absolute() or ".." in path.parts or not relative.startswith("snapshots/"):
            raise ValueError(f"snapshot path must be result-relative under snapshots/: {relative}")
        target = self.result_dir / path
        if not _path_is_file(target):
            raise FileNotFoundError(relative)
        if os.stat(_os_path(target)).st_size != int(snapshot_entry["byte_length"]):
            raise RuntimeError(f"snapshot byte length mismatch: {relative}")
        if sha256_file(target) != str(snapshot_entry["sha256"]):
            raise RuntimeError(f"snapshot SHA-256 mismatch: {relative}")
        if self.execution_report_reader is not None:
            self._synchronize()
            confirmed_step = self._read_confirmed_completed_step()
            if confirmed_step != completed_global_step:
                report = self.execution_report_reader()
                context = {
                    key: report.get(key)
                    for key in ("first_failed_step", "runtime_error", "estimator_error")
                    if key in report
                }
                estimator_report = report.get("estimator")
                if isinstance(estimator_report, Mapping):
                    context["estimator"] = dict(estimator_report)
                raise RuntimeError(
                    f"snapshot prefix {completed_global_step} does not match confirmed step "
                    f"{confirmed_step}; execution report context={context}"
                )
            completed_global_step = confirmed_step
        if completed_global_step < self._last_flushed_completed_step:
            raise RuntimeError(
                "snapshot completion prefix precedes the already flushed ordinary prefix"
            )
        if completed_global_step > self._last_flushed_completed_step:
            self._flush_completed_prefix(completed_global_step, synchronize=False)
        self._publish_confirmed_step_rows(completed_global_step)
        if _path_is_file(self.result_dir / "status.json"):
            status = load_ordinary_status(self.result_dir)
            status_step = int(completed_global_step) - 1
            if status.state == "running" and status_step > status.completed_global_step:
                from experiments.outputs import write_ordinary_status
                updates: dict[str, Any] = {"completed_global_step": status_step}
                federated_evidence = getattr(self.workload, "federated_evidence", None)
                if callable(federated_evidence):
                    committed = federated_evidence()
                    if (committed["completed_round"] != -1
                            or any(committed["client_local_prefix"].values())):
                        updates.update(
                            completed_round=committed["completed_round"],
                            client_local_prefix=committed["client_local_prefix"],
                        )
                snapshot_role = getattr(getattr(self.config, "training", None), "snapshot_role", None)
                if ("completed_round" in updates
                        or (snapshot_role != "heldout_gradient_producer" and not callable(federated_evidence))):
                    write_ordinary_status(self.result_dir, replace(status, **updates))
        self._record_runtime_evidence(
            runtime,
            completed_global_step=completed_global_step,
            checkpoint_id=checkpoint_id,
            keep_psd=False,
        )
        index_path = self.result_dir / "snapshots" / "index.json"
        try:
            with open(_os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError("snapshot completion requires snapshots/index.json") from exc
        snapshots = index.get("snapshots")
        if not isinstance(snapshots, list):
            raise RuntimeError("snapshots/index.json must contain snapshot rows")
        matches = [item for item in snapshots if item.get("path") == relative]
        if len(matches) != 1:
            raise RuntimeError(f"snapshot index lacks unique entry for {relative}")
        identity = (
            {"snapshot_epoch": int(snapshot_entry["snapshot_epoch"]),
             "completed_optimizer_steps": int(snapshot_entry["completed_optimizer_steps"])}
            if heldout_entry else
            {"epoch": int(snapshot_entry["epoch"]), "step": int(snapshot_entry["step"])}
        )
        matches[0].update(
            {
                "checkpoint_id": str(checkpoint_id),
                **identity,
                "completed_global_step": int(completed_global_step),
                "cumulative_training_wall_time_seconds_at_checkpoint": float(
                    cumulative_training_wall_time_seconds
                ),
                "checkpoint_artifact_completion_elapsed_seconds": float(
                    checkpoint_artifact_completion_elapsed_seconds
                ),
                "runtime_state_sha256": self._runtime_state_digest(runtime),
                "learning_rate_current": snapshot_entry.get("learning_rate_current"),
                "learning_rate_next": snapshot_entry.get("learning_rate_next"),
            }
        )
        write_json_atomic(index_path, index)
        self._snapshot_artifact_paths.add(relative)
        self._snapshot_artifact_paths.add("snapshots/index.json")

    def _publish_confirmed_step_rows(self, completed_global_step: int) -> None:
        """Publish complete ordinary step rows before a running status update."""

        steps = list(range(int(completed_global_step)))
        if not steps:
            return
        step_rows, _sections, _totals, _reasons = self._gpu_rows(steps)
        flop_rows = self._flop_export_rows(self._calculated_flop_rows)
        calculated_steps = {int(item["global_step"]) for item in self._calculated_flop_rows}
        flops_applicable = self._flops_applicable({})
        federated_rows: dict[int, Mapping[str, Any]] = {}
        federated_evidence = getattr(self.workload, "federated_evidence", None)
        if callable(federated_evidence):
            committed = federated_evidence()
            federated_rows = {
                int(item["physical_step"]): item
                for item in committed.get("training_rows", ())
                if isinstance(item, Mapping) and "physical_step" in item
            }
        path = self.result_dir / "steps.jsonl"
        if self._published_step_row_count is None:
            published_step_row_count = 0
            if _path_is_file(path):
                with open(_os_path(path), encoding="utf-8") as stream:
                    for expected_step, line in enumerate(stream):
                        row = json.loads(line)
                        if row.get("global_step") != expected_step:
                            raise RuntimeError("existing ordinary step rows do not form a confirmed prefix")
                        published_step_row_count = expected_step + 1
            self._published_step_row_count = published_step_row_count
        published_step_row_count = self._published_step_row_count
        stream = open(_os_path(path), "ab")
        try:
            for row in step_rows[published_step_row_count:]:
                output = dict(row)
                flop_row = flop_rows.get(int(row["global_step"]))
                if int(row["global_step"]) in calculated_steps and flop_row is not None:
                    output.update(flop_row)
                elif flops_applicable and int(row["global_step"]) not in calculated_steps:
                    output.update({
                        "operation_flops": {},
                        "operation_sections": {},
                        "section_flops": {name: None for name in CANONICAL_SECTION_IDS},
                        "step_flops": None,
                        "model_training_flops": None,
                        "optimizer_flops": None,
                        "cat_estimator_flops": None,
                        "physical_norm_flops": None,
                    })
                elif not flops_applicable:
                    for field in (
                        "operation_flops", "operation_sections", "section_flops", "step_flops",
                        "model_training_flops", "optimizer_flops", "cat_estimator_flops",
                        "physical_norm_flops", "training_flops",
                    ):
                        output.pop(field, None)
                output["row_type"] = "training_step"
                output.setdefault("cat_warmup_step", False)
                training_row = federated_rows.get(int(row["global_step"]))
                if training_row is not None:
                    output.update({key: value for key, value in training_row.items()
                                  if key not in {"physical_step", "global_step"}})
                activity = self._step_activity.get(int(row["global_step"]))
                if activity is not None:
                    output.update(self._json_activity_row(activity))
                else:
                    output.update({
                        "realised_active_coordinate_count": 0,
                        "realised_dormant_coordinate_count": 0,
                        "realised_forced_coordinate_count": 0,
                        "realised_candidate_coordinate_count": 0,
                        "realised_selected_candidate_coordinate_count": 0,
                        "functional_active_ratio": None,
                    })
                stream.write(
                    json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    + b"\n"
                )
                self._published_step_row_count += 1
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            stream.close()

    def _record_runtime_evidence(
        self,
        runtime: Any | None,
        *,
        completed_global_step: int,
        checkpoint_id: str | None,
        keep_psd: bool,
    ) -> None:
        """Buffer estimator health at checkpoint or final evidence boundaries."""

        if runtime is None or completed_global_step <= 0:
            return
        evidence = runtime_checkpoint_evidence(
            runtime,
            completed_global_step=completed_global_step,
            checkpoint_id=checkpoint_id,
        )
        health = evidence.get("estimator_health")
        if isinstance(health, Mapping):
            self._estimator_health_rows.append(dict(health))
        temporal_fill_report = evidence.get("temporal_fill_report")
        if isinstance(temporal_fill_report, Mapping):
            self._temporal_fill_report = dict(temporal_fill_report)
        psd = evidence.get("psd_report")
        if keep_psd and isinstance(psd, Mapping):
            self._final_psd_report = dict(psd)

    def _runtime_evidence_payload(self) -> dict[str, Any]:
        """Return final write payload for buffered estimator evidence."""

        payload: dict[str, Any] = {}
        if self._estimator_health_rows:
            payload["estimator_health_rows"] = list(self._estimator_health_rows)
        if self._temporal_fill_report is not None:
            payload["temporal_fill_report"] = dict(self._temporal_fill_report)
        if self._final_psd_report is not None:
            payload["psd_report"] = dict(self._final_psd_report)
        return payload

    def _current_prefix_wall_time_seconds(self) -> float:
        """Return wall seconds since `begin_trajectory()` without ending the trajectory."""

        if not self._started or self._trajectory_start_ns is None:
            raise RuntimeError("ordinary trajectory was not started")
        return (perf_counter_ns() - self._trajectory_start_ns) / 1_000_000_000

    def record_language_activity(
        self, workload: Any, batch: Any, *, selection: Any, global_step: int
    ) -> None:
        """Record required Transformer and MoE activity rows."""

        self._require_unsealed_diagnostic()
        if selection is None:
            selection = getattr(self, "_cat_evidence", {}).get(global_step, (None, None, None))[0]
        row = language_activity_row(
            workload,
            batch,
            selection=selection,
            global_step=global_step,
        )
        if row is not None:
            import torch

            routing = row.get("routing_counts")
            mask = row.get("selected_unit_mask")
            on_device = (isinstance(mask, torch.Tensor) and mask.is_cuda) or any(
                isinstance(value, torch.Tensor) and value.is_cuda for value in (routing or ())
            )
            if on_device:
                row = dict(row)
                slot = self._slot_for_step(global_step)
                if isinstance(mask, torch.Tensor) and mask.is_cuda:
                    activity = self._device_step_activity.get(global_step)
                    mask_slot = None if activity is None else activity.selected_unit_mask_slot
                    if mask_slot is None:
                        row["selected_unit_mask"] = None
                    elif self._selected_unit_mask_snapshots is None:
                        raise RuntimeError("language selector mask staging is unavailable")
                    else:
                        row["selected_unit_mask"] = self._selected_unit_mask_snapshots[mask_slot]
                if routing:
                    activity = row.get("routing_activity")
                    statuses = row.get("routing_status")
                    if (self._moe_route_fact_snapshots is None or self._moe_language_activity_snapshots is None
                            or self._moe_route_status_snapshots is None or statuses is None
                            or activity is None or len(routing) != 2 or len(activity) != 2
                            or len(statuses) != 2):
                        raise RuntimeError("MoE language activity requires two preallocated layer snapshots")
                    for layer, (counts, facts, status) in enumerate(zip(routing, activity, statuses, strict=True)):
                        self._moe_route_fact_snapshots[slot, layer].copy_(counts, non_blocking=True)
                        self._moe_language_activity_snapshots[slot, layer].copy_(facts, non_blocking=True)
                        self._moe_route_status_snapshots[slot, layer].copy_(status, non_blocking=True)
                    row["routing_counts"] = tuple(self._moe_route_fact_snapshots[slot, layer] for layer in range(2))
                    row["routing_activity"] = tuple(self._moe_language_activity_snapshots[slot, layer] for layer in range(2))
                    row["routing_status"] = self._moe_route_status_snapshots[slot]
                    row["routing_diagnostics"] = None
            self._language_activity_rows.append(row)

    def estimator_timing_metrics(self) -> dict[str, float | int | None]:
        """Return estimate and observe GPU-time distributions after a join.

        Inputs:
            None.
        Outputs:
            Flat timing metrics for successful estimate and observe calls.
        Assumptions:
            The trajectory has ended, so event elapsed reads are allowed.
        Operations:
            Reads preallocated estimate and observe event rings.
        Use case:
            Ordinary summaries report learned-estimator timing evidence.
        """

        if not self._ended:
            raise RuntimeError("estimator timing metrics require a final stream join")
        estimate_steps = sorted(
            step
            for step in self._successful_estimate_steps
            if self._estimate_outcomes.get(step) == "completed"
            and step in self._flushed_estimate_gpu_ms
        )
        observe_steps = sorted(
            step
            for step in self._successful_observe_steps
            if self._observe_outcomes.get(step) == "completed"
            and step in self._flushed_observe_gpu_ms
        )
        def distribution(prefix: str, values: list[float]) -> dict[str, float | int | None]:
            """Return the distribution result for the supplied inputs."""
            if any(not math.isfinite(value) or value < 0 for value in values):
                return {f"{prefix}_count": len(values), **{
                    f"{prefix}_{name}": None for name in ("total", "median", "q05", "q25", "q75", "q95", "min", "max")}}
            return self._prefixed_distribution(prefix, values)
        return {
            **distribution(
                "estimate_gpu_ms",
                [self._flushed_estimate_gpu_ms[step] for step in estimate_steps],
            ),
            **distribution(
                "observe_gpu_ms",
                [self._flushed_observe_gpu_ms[step] for step in observe_steps],
            ),
        }

    def finalize(
        self,
        *,
        terminal_metadata: OrdinaryTerminalMetadata | None = None,
        terminal_metrics: Mapping[str, Any] | None = None,
        partial_failure: bool = False,
    ) -> dict[str, Any]:
        """Query deferred events and write the v1.8 ordinary root contract."""

        if self.diagnostic_only:
            raise RuntimeError("diagnostic measurements cannot finalize ordinary evidence")
        if terminal_metadata is None:
            raise RuntimeError("ordinary finalization requires terminal metadata")
        if not self.section_events_enabled or not self.section_flops_enabled:
            raise RuntimeError("reduced-control recorder cannot finalize ordinary evidence")
        if not self._ended or self._trajectory_start_ns is None or self._trajectory_end_ns is None:
            raise RuntimeError("ordinary trajectory must end before finalization")
        if partial_failure:
            for name in ("steps.jsonl", "metrics.jsonl", "summary.json"):
                if (self.result_dir / name).exists():
                    raise RuntimeError(f"existing ordinary failure evidence requires review: {name}")
            if not isinstance(terminal_metadata.provenance.get("source_config"), str):
                return {}
        terminal_metrics = dict(terminal_metrics or {})
        private = {key: value for key, value in terminal_metrics.items() if str(key).startswith("_")}
        public_metrics = {key: value for key, value in terminal_metrics.items() if not str(key).startswith("_")}
        completed_steps = sorted(step for step, outcome in self._step_outcomes.items() if outcome == "completed")
        if completed_steps:
            if self.execution_report_reader is not None:
                confirmed_step = self._read_confirmed_completed_step()
                expected_step = max(completed_steps) + 1
                if confirmed_step not in {expected_step, expected_step - 1}:
                    raise RuntimeError(
                        f"final confirmed step {confirmed_step} does not match completed prefix {expected_step}"
                    )
                flush_boundary = expected_step
            else:
                confirmed_step = max(completed_steps) + 1
                flush_boundary = confirmed_step
            if flush_boundary > self._last_flushed_completed_step:
                self._flush_completed_prefix(flush_boundary, synchronize=False)
        if self._deferred_diagnostic_metric_rows:
            self._diagnostic_metric_rows.extend(self._deferred_diagnostic_metric_rows)
            self._deferred_diagnostic_metric_rows.clear()
        wall_time_seconds = (self._trajectory_end_ns - self._trajectory_start_ns) / 1_000_000_000
        step_rows, _section_rows, section_totals, gpu_reasons = self._gpu_rows(completed_steps)
        local_gpu_reasons = list(gpu_reasons)
        estimator_errors = self._estimator_timing_errors(set(completed_steps))
        timing_errors = self._gpu_observation_errors(completed_steps)
        protocol_rows = tuple(private.get("_federated_protocol_work_rows", ()))
        federated_training_rows = tuple(private.get("_federated_training_step_rows", ()))
        if any(not isinstance(row, Mapping) for row in protocol_rows):
            raise RuntimeError("federated protocol work rows must be mappings")
        if any(not isinstance(row, Mapping) for row in federated_training_rows):
            raise RuntimeError("federated training step rows must be mappings")
        training_rows_by_step = {
            int(row["physical_step"]): row for row in federated_training_rows
        }
        if len(training_rows_by_step) != len(federated_training_rows):
            raise RuntimeError("federated training rows have duplicate physical steps")
        local_training_gpu_time_ms = (sum(float(row["step_gpu_ms"]) for row in step_rows)
                                      if not local_gpu_reasons else None)
        protocol_gpu_values = [
            float(row["gpu_time_ms"])
            for row in protocol_rows
            if row.get("gpu_time_ms") is not None
        ]
        protocol_gpu_time_ms = (
            sum(protocol_gpu_values)
            if len(protocol_gpu_values) == len(protocol_rows)
            and all(math.isfinite(value) and value >= 0 for value in protocol_gpu_values)
            else None
        )
        protocol_gpu_errors = tuple(
            str(row["gpu_time_error"])
            for row in protocol_rows
            if row.get("gpu_time_error")
        )
        if protocol_gpu_errors or protocol_gpu_time_ms is None:
            gpu_reasons = [*gpu_reasons, "protocol_gpu_time_unavailable"]
            protocol_gpu_time_ms = None
        product_reasons: dict[str, list[str]] = {
            "wall_time": [] if wall_time_seconds > 0 and math.isfinite(wall_time_seconds) else ["wall_time_invalid"],
            "gpu_time": gpu_reasons,
            "flops": [],
            "memory": [],
            "sparse_conformance": [],
            "protocol_resources": [],
        }
        if self._flops_applicable(private):
            private_rows = private.get("_calculated_flop_rows")
            if private_rows is not None:
                if self._calculated_flop_rows:
                    raise RuntimeError("calculated FLOP rows have multiple owners")
                private_steps = [int(row["global_step"]) for row in private_rows]
                if len(private_steps) != len(set(private_steps)):
                    raise RuntimeError("calculated FLOP rows do not match the confirmed prefix")
                self._calculated_flop_rows = [dict(row) for row in private_rows]
            rows_by_step: dict[int, dict[str, Any]] = {}
            for row in self._calculated_flop_rows:
                step = int(row["global_step"])
                previous = rows_by_step.get(step)
                if previous is None or previous.get("step_flops") is not None:
                    rows_by_step[step] = dict(row)
            self._calculated_flop_rows = [rows_by_step[step] for step in sorted(rows_by_step)]
            recorded_steps = [row["global_step"] for row in self._calculated_flop_rows]
            if len(set(recorded_steps)) != len(recorded_steps) or any(
                step not in completed_steps for step in recorded_steps
            ):
                raise RuntimeError("calculated FLOP rows do not match the confirmed prefix")
            for step in completed_steps:
                if step not in recorded_steps:
                    self._flop_measurement_errors.append({
                        "code": "missing_flop_evidence", "global_step": step,
                        "field": "step_flops", "expected": "complete FLOP facts",
                        "observed": None, "message": "confirmed step has no FLOP provider evidence",
                    })
                    self._record_unknown_flop_row(step)
            self._calculated_flop_rows.sort(key=lambda row: row["global_step"])
            numeric_steps = {row["global_step"] for row in self._calculated_flop_rows if row["step_flops"] is not None}
            self._flop_measurement_errors = [item for item in self._flop_measurement_errors
                if not (item["code"] == "invalid_flop_count" and item["field"] == "training_flops"
                        and item["global_step"] in numeric_steps)]
            prefix: int | None = 0
            for row in self._calculated_flop_rows:
                value = row["step_flops"]
                if prefix is None or value is None:
                    prefix = None
                else:
                    checked_int64(value, "step_flops")
                    try:
                        prefix = checked_int64(prefix + value, "training_flops")
                    except FlopCountError as error:
                        prefix = None
                        if not any(item["code"] == "invalid_flop_count" and item["field"] == "training_flops"
                                   and item["global_step"] == row["global_step"] for item in self._flop_measurement_errors):
                            self._flop_measurement_errors.append({"code": "invalid_flop_count",
                                "global_step": row["global_step"], "field": "training_flops",
                                "expected": "nonnegative int64", "observed": error.observed, "message": str(error)})
                row["training_flops"] = prefix
            self._training_flops = prefix
            if private_rows is not None:
                private["_calculated_flop_rows"] = self._calculated_flop_rows
                private["_training_flops"] = prefix
        flops_summary, reduced_flop_rows = self._flop_summary(
            private,
            product_reasons["flops"],
        )
        flop_rows = self._flop_export_rows(reduced_flop_rows)
        published_ordinary_prefix = (
            self._published_step_row_count is not None
            and not federated_training_rows
            and not protocol_rows
            and self._cat_enabled()
        )
        for row in step_rows:
            physical_step = int(row["global_step"])
            row.update(flop_rows.get(physical_step, {}))
            if not published_ordinary_prefix:
                activity = self._step_activity.get(physical_step)
                if activity is None:
                    activity = (self._missing_activity_row(None, step=physical_step) if self._cat_enabled()
                                else self._default_activity_row(None))
                    self._step_activity[physical_step] = activity
                row.update(self._json_activity_row(activity))
            federated_row = training_rows_by_step.get(physical_step)
            if federated_row is not None:
                row.update({key: value for key, value in federated_row.items()
                            if key not in {"physical_step", "global_step"}})
            row.setdefault("row_type", "training_step")
        flops_applicable = flops_summary.get("flops_applicable") is not False
        dense_guard = private.get("_dense_guard")
        if not isinstance(dense_guard, Mapping):
            dense_guard = {}
        sparse_conformance_applicable = self._sparse_conformance_applicable(
            private=private,
            flops_applicable=flops_applicable,
        )
        activity_summary = self._trajectory_activity_summary(completed_steps)
        memory_summary = self._cuda_peak_memory_summary()
        if self._cuda_peak_memory_error is not None:
            product_reasons["memory"].append(self._cuda_peak_memory_error)
        summary = {
            "format_version": "cat_ordinary_summary_v1p8",
            "trajectory_kind": "ordinary_training",
            "training_wall_time_seconds": wall_time_seconds,
            "completed_training_steps": len(completed_steps),
            "failed_steps": sum(outcome == "failed" for outcome in self._step_outcomes.values()),
            "training_gpu_time_ms": local_training_gpu_time_ms,
            "step_gpu_ms": (self._distribution([float(row["step_gpu_ms"]) for row in step_rows])
                            if not local_gpu_reasons else None),
            "by_section_ms": section_totals,
            "cat_warmup_included": True,
            "throughput_examples_per_second": (
                self._completed_examples / wall_time_seconds if self._completed_examples else None
            ),
            "throughput_tokens_per_second": (
                self._completed_tokens / wall_time_seconds if self._completed_tokens else None
            ),
            "throughput_steps_per_second": (
                len(completed_steps) / wall_time_seconds if completed_steps else None
            ),
            **memory_summary,
            "flops": flops_summary,
            "estimator": self._runtime_evidence_payload(),
            "execution_checks": self._execution_checks(private.get("_execution_checks")),
            "timing_diagnostics": {
                "estimator": self.estimator_timing_metrics(),
            },
            "final_quality": {**public_metrics, "completed_global_step": len(completed_steps)},
            **activity_summary,
        }
        if protocol_rows:
            summary.update(
                {
                    "local_training_gpu_time_ms": local_training_gpu_time_ms,
                    "protocol_gpu_time_ms": protocol_gpu_time_ms,
                    "protocol_gpu_time_errors": protocol_gpu_errors,
                    "training_gpu_time_ms": (
                        local_training_gpu_time_ms + protocol_gpu_time_ms
                        if local_training_gpu_time_ms is not None and protocol_gpu_time_ms is not None
                        else None
                    ),
                }
            )
        rows_to_write: list[dict[str, Any]] = [*step_rows, *[dict(row) for row in protocol_rows]]
        if not flops_applicable:
            for output in rows_to_write:
                for field in (
                    "operation_flops", "operation_sections", "section_flops", "step_flops",
                    "model_training_flops", "optimizer_flops", "cat_estimator_flops",
                    "physical_norm_flops", "training_flops",
                ):
                    output.pop(field, None)
        if federated_training_rows or protocol_rows:
            if any("record_ordinal" not in row for row in rows_to_write):
                raise RuntimeError("federated steps require record ordinals")
            rows_to_write.sort(key=lambda row: int(row["record_ordinal"]))
        steps_path = self.result_dir / "steps.jsonl"
        existing_step_count = 0
        existing_rows: list[dict[str, Any]] = []
        use_published_ordinary_prefix = (
            self._published_step_row_count is not None
            and not federated_training_rows
            and not protocol_rows
        )
        if use_published_ordinary_prefix:
            if self._published_step_row_count != len(rows_to_write):
                raise RuntimeError(
                    "published ordinary step count does not match final in-memory rows"
                )
            if not flops_applicable:
                with open(_os_path(steps_path), encoding="utf-8") as stream:
                    existing_rows = [json.loads(line) for line in stream]
                for output in existing_rows:
                    for field in (
                        "operation_flops", "operation_sections", "section_flops", "step_flops",
                        "model_training_flops", "optimizer_flops", "cat_estimator_flops",
                        "physical_norm_flops", "training_flops",
                    ):
                        output.pop(field, None)
                payload = "".join(
                    json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                    for output in existing_rows
                )
                write_atomic(steps_path, payload.encode("utf-8"))
            rows_to_write = []
        elif _path_is_file(steps_path):
            with open(_os_path(steps_path), encoding="utf-8") as stream:
                for expected_step, line in enumerate(stream):
                    row = json.loads(line)
                    if row.get("global_step") != expected_step:
                        raise RuntimeError("existing ordinary step rows do not form a confirmed prefix")
                    existing_step_count = expected_step + 1
            if existing_step_count == len(rows_to_write):
                self._published_step_row_count = existing_step_count
                rows_to_write = []
            else:
                with open(_os_path(steps_path), encoding="utf-8") as stream:
                    existing_rows = [json.loads(line) for line in stream]
        existing_ordinals = {
            row.get("record_ordinal")
            for row in existing_rows
            if isinstance(row, Mapping) and row.get("record_ordinal") is not None
        }
        existing_global_steps = {
            row.get("global_step")
            for row in existing_rows
            if isinstance(row, Mapping) and row.get("record_ordinal") is None
        }
        new_rows: list[dict[str, Any]] = []
        existing_changed = False
        existing_by_step = {
            row.get("global_step"): index
            for index, row in enumerate(existing_rows)
            if row.get("record_ordinal") is None and row.get("global_step") is not None
        }
        for row in rows_to_write:
            output = dict(row)
            step = output.get("global_step")
            if output.get("record_ordinal") is None and step in existing_by_step:
                target = existing_rows[existing_by_step[step]]
                if any(target.get(key) != value for key, value in output.items()):
                    target.update(output)
                    existing_changed = True
                continue
            if (output.get("record_ordinal") in existing_ordinals
                    or (output.get("record_ordinal") is None and step in existing_global_steps)):
                continue
            new_rows.append(output)
        if new_rows or existing_changed:
            all_rows = [*existing_rows, *new_rows]
            all_rows.sort(key=lambda row: int(row.get("record_ordinal", 10**18)))
            payload = "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                for row in all_rows
            )
            write_atomic(self.result_dir / "steps.jsonl", payload.encode("utf-8"))
        self._ensure_snapshot_metric_rows()
        self._write_metrics(
            public_metrics,
            terminal_metadata,
            quality_errors_present="_quality_errors" in private,
            flops_applicable=flops_applicable,
            flop_rows=reduced_flop_rows,
        )
        extra_artifacts = [
            *self._write_optional_resource_summaries(private),
            *self._additional_artifact_paths(private),

        ]
        protocol_resources_applicable = self._protocol_resources_applicable(
            private,
            extra_artifacts=extra_artifacts,
        )
        if self._language_activity_required():
            if not self._language_activity_rows:
                raise RuntimeError("language activity rows are required for this protocol")
            write_language_activity(self.result_dir, self._language_activity_rows, extra_artifacts)
            protocol_resources_applicable = True
        if protocol_resources_applicable is True and not extra_artifacts:
            product_reasons["protocol_resources"].append(
                "missing_applicable_direct_resource_evidence"
            )
        sparse_conformance = self._sparse_route_evidence_details(
            private=private,
            dense_guard=dense_guard,
            applicable=sparse_conformance_applicable,
            extra_artifacts=extra_artifacts,
        )
        self._add_sparse_conformance_reasons(
            detail=sparse_conformance,
            applicable=sparse_conformance_applicable,
            reasons=product_reasons["sparse_conformance"],
        )
        cifar_setup = terminal_metadata.provenance.get("cifar_sampling_setup")
        cifar_setup_applicable = (
            getattr(getattr(self.config, "use_case", None), "protocol_id", None) == "cifar10_loss_sampling"
        )
        cifar_setup_errors = cifar_setup.get("measurement_errors", ()) if isinstance(cifar_setup, Mapping) else ()
        summary["checks"] = self._measurement_checks(
            public_metrics=public_metrics,
            quality_errors=private.get("_quality_errors", ()),
            cifar_setup_applicable=cifar_setup_applicable,
            cifar_setup_errors=cifar_setup_errors,
            product_reasons=product_reasons,
            details=self._measurement_details(
                flops_summary=flops_summary,
                extra_artifacts=extra_artifacts,
                sparse_conformance=sparse_conformance,
                sparse_conformance_applicable=sparse_conformance_applicable,
                protocol_resources_applicable=protocol_resources_applicable,
            ),
        )
        missing_activity_errors = [
            {"code": "missing_cat_selection_activity", "global_step": step,
             "field": "selection_activity", "expected": "captured CAT selection diagnostics",
             "observed": None,
             "message": "CAT selection activity was unavailable for the confirmed step"}
            for step in completed_steps
            if (self._step_activity[step].get("realised_active_coordinate_count") is None
                or self._step_activity[step].get("realised_dormant_coordinate_count") is None)
        ]
        if missing_activity_errors:
            summary["checks"]["resources"]["state"] = "error"
            summary["checks"]["resources"]["errors"].extend(missing_activity_errors)
        if estimator_errors or timing_errors:
            summary["checks"]["gpu_time"]["state"] = "error"
            summary["checks"]["gpu_time"]["errors"].extend(estimator_errors)
            summary["checks"]["gpu_time"]["errors"].extend(timing_errors)
        if partial_failure:
            return summary
        write_json_atomic(self.result_dir / "summary.json", summary)
        snapshot_artifacts = tuple(sorted(self._snapshot_artifact_paths))
        shot_artifacts = tuple(
            artifact
            for artifact in extra_artifacts
            if artifact == "shots/summary.json" or artifact.startswith("shots/")
        )
        required = (
            *ordinary_required_artifacts(
                snapshots=bool(snapshot_artifacts),
                language_activity=self.language_activity_required,
                shots=bool(shot_artifacts),
                embedding_bytes=self.embedding_bytes_required,
                federated_bytes=self.federated_bytes_required,
            ),
            *snapshot_artifacts,
            *extra_artifacts,
        )
        completed_global_step = (
            max(completed_steps)
            + (getattr(getattr(self.config, "use_case", None), "protocol_id", None) == "federated_cifar10_resnet18")
            if completed_steps else -1
        )
        federated_evidence = getattr(self.workload, "federated_evidence", None)
        if callable(federated_evidence):
            committed = federated_evidence()
            completed_global_step = committed["completed_global_step"]
            terminal_metadata = replace(
                terminal_metadata,
                status=replace(terminal_metadata.status,
                               completed_round=committed["completed_round"],
                               client_local_prefix=committed["client_local_prefix"]),
            )
        snapshot_updates: dict[str, Any] = {}
        evidence_errors: list[str] = []
        training = getattr(self.config, "training", None)
        if (getattr(getattr(self.config, "use_case", None), "protocol_id", None) == "heldout_linear_mnist"
                and getattr(training, "snapshot_role", None) == "heldout_gradient_producer"):
            from .errors import EvidenceIntegrityError
            from .outputs import contained_heldout_snapshot, validate_heldout_producer_snapshots

            try:
                contained_heldout_snapshot(self.result_dir, "snapshots/index.json")
                snapshot_updates = self._snapshot_provenance_updates()
                validate_heldout_producer_snapshots(
                    self.result_dir, config=self.config,
                    provenance={**terminal_metadata.provenance, **snapshot_updates},
                    resolved_digest=terminal_metadata.provenance["resolved_toml_sha256"],
                    completed_global_step=completed_global_step,
                )
            except (EvidenceIntegrityError, ExistingResultError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                evidence_errors.append(f"heldout producer evidence: {exc}")
        else:
            snapshot_updates = self._snapshot_provenance_updates()
        finalize_ordinary_completed_result(
            self.result_dir,
            metadata=terminal_metadata,
            required_artifacts=required,
            completed_global_step=completed_global_step,
            provenance_updates=snapshot_updates,
            evidence_errors=evidence_errors,
        )
        return summary

    def publish_ordinary_failure_rows(self, terminal_metadata: OrdinaryTerminalMetadata) -> dict[str, Any]:
        """Publish the confirmed prefix without marking the trajectory completed."""
        return self.finalize(terminal_metadata=terminal_metadata, partial_failure=True)

    def publish_federated_failure_rows(
        self, evidence: Mapping[str, Any], *, publish_summary: bool = True,
    ) -> None:
        """Write confirmed physical recorder rows with client-local identities."""
        training_rows = evidence.get("training_rows", ())
        protocol_rows = evidence.get("protocol_rows", ())
        if not isinstance(training_rows, (tuple, list)) or not isinstance(protocol_rows, (tuple, list)):
            raise RuntimeError("federated failure evidence has invalid rows")
        completed = {step for step, outcome in self._step_outcomes.items() if outcome == "completed"}
        timing = {step: row for step, row in self._flushed_step_rows.items() if step in completed}
        confirmed_steps = {item.get("physical_step") for item in training_rows
                           if item.get("physical_step") in timing}
        retained, _, section_totals, gpu_reasons = self._gpu_rows(sorted(confirmed_steps))
        timing_errors = self._gpu_observation_errors(confirmed_steps)
        estimator_errors = self._estimator_timing_errors(confirmed_steps)
        protocol_errors = []
        for row in protocol_rows:
            value = row.get("gpu_time_ms")
            reason = row.get("gpu_time_error")
            if reason or not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                protocol_errors.append({"code": "protocol_gpu_time_unavailable", "global_step": None,
                    "field": "protocol_gpu_time_ms", "expected": "finite nonnegative duration without timing errors",
                    "observed": {"round_id": row.get("round_id"), "record_ordinal": row.get("record_ordinal"),
                                 "completed_steps": row.get("completed_steps"),
                                 "gpu_time_ms": value if not isinstance(value, float) or math.isfinite(value) else str(value),
                                 "gpu_time_error": reason},
                    "message": str(reason) if reason else "invalid or unavailable protocol GPU duration"})
        timing = {row["global_step"]: row for row in retained}
        flop_reasons: list[str] = []
        flops_summary, reduced_flop_rows = self._flop_summary({}, flop_reasons, confirmed_steps=confirmed_steps)
        flop_rows = self._flop_export_rows(reduced_flop_rows)
        output = []
        for item in training_rows:
            physical = item.get("physical_step")
            if physical not in timing:
                continue
            row = dict(timing[physical])
            row.update(flop_rows.get(physical, {}))
            activity = self._step_activity.get(physical)
            if activity is not None:
                row.update(self._json_activity_row(activity))
            row.update({key: value for key, value in item.items() if key != "physical_step"})
            output.append(row)
        output.extend(dict(item) for item in protocol_rows)
        output.sort(key=lambda item: item["record_ordinal"])
        path = self.result_dir / "steps.jsonl"
        if _path_is_file(path):
            with open(_os_path(path), encoding="utf-8") as stream:
                existing = [json.loads(line) for line in stream]
            if any("global_step" not in row and "record_ordinal" not in row for row in existing):
                raise RuntimeError("existing federated failure rows conflict with confirmed evidence")
        else:
            existing = []
        reports = evidence.get("federated_client_reports")
        if publish_summary and (reports is not None or timing_errors or estimator_errors or protocol_errors):
            def unavailable(name: str, reason: str) -> dict[str, Any]:
                """Return the unavailable result for the supplied inputs."""
                return {"state": "error", "errors": [{
                    "code": reason, "global_step": None, "field": name,
                    "expected": "available measurement evidence", "observed": None,
                    "message": reason,
                }]}

            checks = {name: unavailable(name, "failed_trajectory_evidence_unavailable")
                      for name in ("quality", "gpu_time", "memory", "resources")}
            local_gpu = sum(float(row["step_gpu_ms"]) for row in retained) if retained and not gpu_reasons else None
            protocol_values = [row.get("gpu_time_ms") for row in protocol_rows]
            protocol_valid = all(isinstance(value, (int, float)) and not isinstance(value, bool)
                                 and math.isfinite(value) and value >= 0 for value in protocol_values)
            protocol_gpu = sum(protocol_values) if protocol_valid else None
            if any(row.get("gpu_time_error") for row in protocol_rows):
                protocol_gpu = None
            if local_gpu is not None and (not math.isfinite(local_gpu) or local_gpu < 0):
                gpu_reasons.append("gpu_time_not_finite")
            if not gpu_reasons and protocol_gpu is not None:
                checks["gpu_time"] = {"state": "ok", "errors": []}
            else:
                reasons = list(gpu_reasons)
                if protocol_gpu is None:
                    reasons.append("protocol_gpu_time_unavailable")
                checks["gpu_time"] = {"state": "error", "errors": [
                    unavailable("gpu_time", reason)["errors"][0] for reason in reasons]}
            if timing_errors or estimator_errors or protocol_errors:
                checks["gpu_time"]["state"] = "error"
                checks["gpu_time"]["errors"].extend([*timing_errors, *estimator_errors, *protocol_errors])
            if self._ended:
                memory_summary = self._cuda_peak_memory_summary()
                if self._cuda_peak_memory_error is None:
                    checks["memory"] = {"state": "ok", "errors": []}
                else:
                    checks["memory"] = unavailable("memory", self._cuda_peak_memory_error)
            else:
                memory_summary = {
                    "peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None,
                    "update_stream_resident_bytes": self._update_stream_resident_bytes,
                    "update_stream_peak_resident_bytes": self._update_stream_peak_resident_bytes,
                }
            start, end = self._trajectory_start_ns, self._trajectory_end_ns
            wall = (end - start) / 1_000_000_000 if start is not None and end is not None else None
            if wall is not None and math.isfinite(wall) and wall > 0:
                checks["wall_time"] = {"state": "ok", "errors": []}
            else:
                wall = None
                checks["wall_time"] = unavailable("wall_time", "failed_stop_wall_time_unavailable")
            work_confirmed = set(self._flushed_step_rows) == confirmed_steps
            if flops_summary["flops_applicable"] is False:
                flops_summary["measurement_errors"] = list(self._flop_measurement_errors)
                checks["flops"] = {"state": "not_applicable", "errors": []}
            elif self._flop_measurement_errors:
                checks["flops"] = {"state": "error", "errors": list(self._flop_measurement_errors)}
            elif flop_reasons:
                checks["flops"] = unavailable("flops", flop_reasons[0])
            else:
                checks["flops"] = {"state": "ok", "errors": []}
            summary = {"execution_checks": ({"federated_client_reports": reports} if reports is not None else {}),
                       "training_wall_time_seconds": wall, "flops": flops_summary,
                       "completed_training_steps": len(retained),
                       "local_training_gpu_time_ms": local_gpu if not gpu_reasons else None,
                       "protocol_gpu_time_ms": protocol_gpu,
                       "training_gpu_time_ms": (local_gpu + protocol_gpu if local_gpu is not None and protocol_gpu is not None else None),
                       "by_section_ms": section_totals,
                       "throughput_examples_per_second": (self._completed_examples / wall
                                                          if wall is not None and work_confirmed and self._completed_examples else None),
                       "throughput_tokens_per_second": (self._completed_tokens / wall
                                                        if wall is not None and work_confirmed and self._completed_tokens else None),
                       **memory_summary, "checks": checks}
            summary_path = self.result_dir / "summary.json"
            if not _path_is_file(summary_path):
                write_json_atomic(summary_path, summary)
        if not output and not _path_is_file(path):
            with open(_os_path(path), "x", encoding="utf-8"):
                pass
        existing_ordinals = {row.get("record_ordinal") for row in existing}
        for row in output:
            if row.get("record_ordinal") not in existing_ordinals:
                append_jsonl(self.result_dir / "steps.jsonl", row)

    def _estimator_timing_errors(self, confirmed_steps: set[int]) -> list[dict[str, Any]]:
        """Implement the estimator timing errors operation for the supplied inputs."""
        errors = []
        for kind, successful, outcomes, values in (
            ("estimate", self._successful_estimate_steps, self._estimate_outcomes, self._flushed_estimate_gpu_ms),
            ("observe", self._successful_observe_steps, self._observe_outcomes, self._flushed_observe_gpu_ms),
        ):
            for step in sorted(successful & confirmed_steps):
                if outcomes.get(step) != "completed":
                    continue
                value = values[step]
                if not math.isfinite(value) or value < 0:
                    errors.append({"code": "estimator_gpu_time_invalid", "global_step": step,
                        "field": f"{kind}_gpu_ms", "expected": "finite nonnegative duration",
                        "observed": value if math.isfinite(value) else str(value),
                        "message": f"invalid {kind} GPU duration"})
        return errors

    def _gpu_observation_errors(self, completed_steps: Sequence[int]) -> list[dict[str, Any]]:
        """Implement the gpu observation errors operation for the supplied inputs."""
        errors = []
        for step in sorted(completed_steps):
            row = self._flushed_step_rows.get(step)
            if row is None:
                continue
            values = [("step_gpu_ms", row["step_gpu_ms"]), *(
                (f"section_gpu_ms.{section}", value) for section, value in row["section_gpu_ms"].items())]
            for field, value in values:
                if not math.isfinite(value):
                    errors.append({"code": "gpu_time_not_finite", "global_step": step, "field": field,
                                   "expected": "finite nonnegative duration", "observed": str(value),
                                   "message": "nonfinite GPU duration"})
                elif value < 0:
                    errors.append({"code": "gpu_time_negative", "global_step": step, "field": field,
                                   "expected": "finite nonnegative duration", "observed": value,
                                   "message": "negative GPU duration"})
            if not row["section_sum_reconciles"]:
                step_ms = row["step_gpu_ms"]
                section_sum = row.get("section_sum_gpu_ms")
                errors.append({"code": "section_sum_reconciliation_failed", "global_step": step,
                               "field": "section_sum_gpu_ms",
                               "expected": "within max(0.005, 0.01 * step_gpu_ms)",
                               "observed": {"step_gpu_ms": step_ms if math.isfinite(step_ms) else str(step_ms),
                                            "section_sum_gpu_ms": (section_sum if section_sum is None
                                                                   or math.isfinite(section_sum) else str(section_sum))},
                               "message": "section GPU durations do not reconcile with the step duration"})
        return errors

    def _gpu_rows(
        self,
        completed_steps: Sequence[int],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float | None], list[str]]:
        """Build complete-step and section GPU rows after final stream join."""

        step_rows: list[dict[str, Any]] = []
        section_rows: list[dict[str, Any]] = []
        section_totals = {section: 0.0 for section in CANONICAL_SECTION_IDS}
        reasons: list[str] = []
        for step in completed_steps:
            if step not in self._flushed_step_rows:
                reasons.append("unflushed_gpu_time")
                continue
            row = dict(self._flushed_step_rows[step])
            step_ms = float(row["step_gpu_ms"])
            values = dict(row["section_gpu_ms"])
            for ordinal, section in enumerate(CANONICAL_SECTION_IDS):
                value = float(values[section])
                if not math.isfinite(value):
                    reasons.append("gpu_time_not_finite")
                    section_totals[section] = None
                elif value < 0:
                    reasons.append("gpu_time_negative")
                    section_totals[section] = None
                elif section_totals[section] is not None:
                    section_totals[section] += value
            section_rows.extend(dict(item) for item in self._flushed_section_rows[step])
            if not row["section_sum_reconciles"]:
                reasons.append("section_sum_reconciliation_failed")
            if not math.isfinite(step_ms):
                reasons.append("gpu_time_not_finite")
                row["step_gpu_ms"] = None
            elif step_ms < 0:
                reasons.append("gpu_time_negative")
            row["section_gpu_ms"] = {section: value if math.isfinite(value) else None
                                     for section, value in values.items()}
            if "section_sum_gpu_ms" in row and not math.isfinite(row["section_sum_gpu_ms"]):
                row["section_sum_gpu_ms"] = None
            step_rows.append(row)
        if not completed_steps:
            reasons.append("no_completed_steps")
        return step_rows, section_rows, section_totals, list(dict.fromkeys(reasons))

    def _capture_step_activity(
        self,
        *,
        step: int,
        runtime: Any | None,
        selection: Any | None,
        allow_completed_step: bool = False,
    ) -> None:
        """Capture selector activity from the selector's counted prefixes."""

        diagnostics = getattr(selection, "diagnostics", None)
        if diagnostics is None:
            self._step_activity[step] = (self._missing_activity_row(runtime, step=step) if self._cat_enabled()
                                         else self._default_activity_row(runtime))
            return
        active_count_device = getattr(diagnostics, "active_count_device", None)
        dormant_count_device = getattr(diagnostics, "dormant_count_device", None)
        forced = int(getattr(diagnostics, "forced_active_count", 0))
        total = self._runtime_total_coordinates(runtime)
        candidate = self._runtime_candidate_coordinates(runtime)
        unit_ids = tuple(str(value) for value in getattr(diagnostics, "unit_ids", ()))
        options = getattr(runtime, "options", None)
        selector = getattr(runtime, "selector", None)
        cat = getattr(self.config, "cat", None)
        configured_warmup = (
            cat.get("warmup_steps") if isinstance(cat, Mapping)
            else getattr(cat, "warmup_steps", None)
        )
        if configured_warmup is None:
            configured_warmup = getattr(selector, "warmup_steps", None)
        if configured_warmup is None:
            configured_warmup = getattr(options, "warmup_steps", 0)
        warmup_steps = int(configured_warmup or 0)
        # The activity row is keyed by this committed step. Selector context may
        # already have advanced while deferred device facts are materialised.
        warmup_activity_step = step
        full_active = self._selection_is_full_active(runtime, step) or (
            getattr(diagnostics, "selector_bypassed_reason", None)
            in {"cat_warmup", "all_active_budget"}
        )
        aggregate_ids_selected = self._host_aggregate_ids_selected(diagnostics)
        host_selected_unit_count = None
        host_whole_unit_overshoot = None
        if unit_ids and aggregate_ids_selected:
            host_selected_unit_count = len(aggregate_ids_selected)
            host_whole_unit_overshoot = int(
                getattr(
                    diagnostics,
                    "whole_unit_overshoot_count",
                    getattr(diagnostics, "whole_unit_overshoot", 0),
                )
            )
        unsupported_count_names = self._unsupported_selector_count_names(
            active_count_device,
            dormant_count_device,
        )
        selected_unit_mask_device = getattr(diagnostics, "selected_unit_mask_device", None)
        whole_unit_overshoot_device = getattr(diagnostics, "whole_unit_overshoot_device", None)
        unsupported_aggregate_names = (
            ()
            if host_selected_unit_count is not None
            else self._unsupported_aggregate_names(
                selected_unit_mask_device,
                whole_unit_overshoot_device,
                unit_count=len(unit_ids),
            )
        )
        if active_count_device is not None and "active_count_device" not in unsupported_count_names:
            self._snapshot_selector_count(
                step=step,
                value=active_count_device,
                name="active_count_device",
                buffer_name="_active_count_snapshots",
                allow_completed_step=allow_completed_step,
            )
        if dormant_count_device is not None and "dormant_count_device" not in unsupported_count_names:
            self._snapshot_selector_count(
                step=step,
                value=dormant_count_device,
                name="dormant_count_device",
                buffer_name="_dormant_count_snapshots",
                allow_completed_step=allow_completed_step,
            )
        if (host_selected_unit_count is None and not unsupported_aggregate_names and unit_ids
                and selected_unit_mask_device is not None):
            self._snapshot_selected_unit_mask(
                step=step,
                value=selected_unit_mask_device,
                unit_count=len(unit_ids),
                allow_completed_step=allow_completed_step,
            )
        if (host_selected_unit_count is None and not unsupported_aggregate_names and unit_ids
                and whole_unit_overshoot_device is not None):
            self._snapshot_selector_count(
                step=step,
                value=whole_unit_overshoot_device,
                name="whole_unit_overshoot_device",
                buffer_name="_whole_unit_overshoot_snapshots",
                allow_completed_step=allow_completed_step,
            )
        selected_index_slot = None
        if (active_count_device is not None and "active_count_device" not in unsupported_count_names
                and not full_active and getattr(selection, "active_indices", None) is not None):
            selected_index_slot = self._snapshot_selected_indices(
                step=step,
                value=getattr(selection, "active_indices", None),
            )
        self._device_step_activity[step] = _DeviceStepActivity(
            active_count_slot=(self._slot_for_step(step) if active_count_device is not None
                               and "active_count_device" not in unsupported_count_names else None),
            dormant_count_slot=(self._slot_for_step(step) if dormant_count_device is not None
                                and "dormant_count_device" not in unsupported_count_names else None),
            selected_index_slot=selected_index_slot,
            selected_unit_mask_slot=None if (
                host_selected_unit_count is not None or unsupported_aggregate_names or not unit_ids
                or selected_unit_mask_device is None
            ) else self._slot_for_step(step),
            whole_unit_overshoot_slot=None if (
                host_selected_unit_count is not None or unsupported_aggregate_names or not unit_ids
                or whole_unit_overshoot_device is None
            ) else self._slot_for_step(step),
            unsupported_count_names=unsupported_count_names,
            unsupported_aggregate_names=unsupported_aggregate_names,
            aggregate_selector_kind=self._aggregate_selector_kind(runtime),
            aggregate_ids_selected=aggregate_ids_selected,
            aggregate_unit_ids=unit_ids,
            aggregate_budget_overshoot_reason=self._aggregate_budget_overshoot_reason(diagnostics),
            aggregate_minimum_constraint_applied=self._aggregate_minimum_constraint_applied(runtime),
            forced_count=forced,
            total_count=total,
            candidate_count=candidate,
            requested_active_ratio=self._requested_active_ratio(runtime),
            requested_active_count=self._requested_active_count(runtime),
            flat_indices_selected=None,
            unit_count=len(unit_ids),
            host_selected_unit_count=host_selected_unit_count,
            host_whole_unit_overshoot=host_whole_unit_overshoot,
            warmup_step=bool(warmup_activity_step < warmup_steps),
            full_active=full_active,
        )

    def _selected_index_capacity(self, runtime: Any | None) -> int:
        """Return the compact maximum prefix needed for partial CAT rows."""

        if runtime is None and not self._runtime_selection_report(None):
            return 0
        total = self._runtime_total_coordinates(runtime)
        if total is None or total <= 0:
            return 0
        candidate = self._runtime_candidate_coordinates(runtime)
        if candidate is None or candidate <= 0:
            return 0
        forced = self._runtime_forced_coordinates(runtime)
        requested = self._requested_active_count(runtime)
        if requested is None:
            ratio = self._requested_active_ratio(runtime)
            requested = candidate if ratio is None else math.ceil(ratio * candidate)
        report = self._runtime_selection_report(runtime)
        max_unit = report.get("max_unit_coordinate_cost")
        geometry = getattr(runtime, "geometry", None)
        if geometry is None:
            geometry = getattr(runtime, "_geometry", None)
        if geometry is None:
            geometry = getattr(self.workload, "geometry", None)
        if geometry is None:
            geometry = getattr(self.workload, "_geometry", None)
        units = getattr(geometry, "units", ()) if geometry is not None else ()
        geometry_max_unit = max(
            (int(unit.coordinate_cost) for unit in units),
            default=1,
        )
        runtime_max_unit = getattr(runtime, "max_unit_coordinate_cost", None)
        if type(runtime_max_unit) is int and runtime_max_unit > 0:
            max_unit = max(max_unit if type(max_unit) is int else 1, runtime_max_unit)
        if type(max_unit) is not int or max_unit <= 0:
            max_unit = geometry_max_unit
        else:
            max_unit = max(max_unit, geometry_max_unit)
        return min(
            total,
            max(1, forced + int(requested) + max(0, int(max_unit) - 1)),
        )

    def _snapshot_selected_indices(
        self,
        *,
        step: int,
        value: Any,
    ) -> int:
        """Copy the bounded selected prefix without reading it on the host."""

        try:
            import torch
        except ImportError as error:
            raise RuntimeError("CAT selected-index staging requires torch") from error
        if (
            not isinstance(value, torch.Tensor)
            or not value.is_cuda
            or value.dtype != torch.int64
            or value.ndim != 1
            or not value.is_contiguous()
        ):
            raise RuntimeError("CAT selected indices must be a contiguous CUDA int64 buffer")
        if self._selected_index_snapshots is None:
            raise RuntimeError("CAT selected-index staging storage is missing")
        if value.device != self._selected_index_snapshots.device:
            raise RuntimeError(
                "CAT selected indices and staging storage must use the same CUDA device"
            )
        slot = self._selected_index_slots.get(int(step))
        if slot is None:
            slot = len(self._selected_index_slots)
            if slot >= self._selected_index_snapshots.shape[0]:
                raise RuntimeError("CAT selected-index staging has no free partial-row slot")
            self._selected_index_slots[int(step)] = slot
        capacity = self._selected_index_snapshots.shape[1]
        if value.shape[0] < capacity:
            raise RuntimeError("CAT selected-index buffer is shorter than its compact staging capacity")
        self._selected_index_snapshots[slot].copy_(value[:capacity], non_blocking=True)
        return slot

    def _preallocate_selector_count_snapshots(self) -> None:
        """Allocate recorder-owned CUDA count snapshots when CUDA is present."""

        try:
            import torch
        except ImportError:
            return
        if not torch.cuda.is_available():
            return
        cat_config = getattr(self.config, "cat", None)
        use_case = getattr(self.config, "use_case", None)
        if (cat_config is not None and getattr(cat_config, "closure", None) == "parameter"
                and getattr(cat_config, "selector", {}).get("unit") == "conv_out_channel"
                and getattr(use_case, "protocol_id", None) in {"mnist_convnet", "fashion_convnet"}):
            self._vision_closure_fact_snapshots = torch.empty(
                (self.event_capacity, 2), dtype=torch.int64, device="cuda")
        model = getattr(self.workload, "model", None)
        moe_route_facts = getattr(model, "moe_route_count_device_facts_for_step", None)
        if not callable(moe_route_facts):
            moe_route_facts = getattr(self.workload, "moe_route_count_device_facts_for_step", None)
        if callable(moe_route_facts):
            self._moe_route_fact_snapshots = torch.empty(
                (self.event_capacity, 2, 4), dtype=torch.int64, device="cuda"
            )
            self._moe_language_activity_snapshots = torch.empty(
                (self.event_capacity, 2, 6), dtype=torch.int64, device="cuda"
            )
            self._moe_route_status_snapshots = torch.empty(
                (self.event_capacity, 2), dtype=torch.int32, device="cuda"
            )
        self._active_count_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.int64,
            device="cuda",
        )
        self._dormant_count_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.int64,
            device="cuda",
        )
        runtime = getattr(self.workload, "cat_step", None)
        if runtime is None:
            metadata = getattr(self.workload, "metadata", {})
            if isinstance(metadata, Mapping):
                runtime = metadata.get("cat_runtime")
        index_capacity = self._selected_index_capacity(runtime)
        if index_capacity > 0:
            partial_row_capacity = self._partial_selected_index_row_capacity()
            self._selected_index_snapshots = torch.empty(
                (partial_row_capacity, index_capacity),
                dtype=torch.int64,
                device="cuda",
            )
        unit_count = self._runtime_unit_count(runtime)
        if unit_count > 0:
            self._selected_unit_mask_snapshots = torch.empty(
                (self.event_capacity, unit_count),
                dtype=torch.float32,
                device="cuda",
            )
        self._whole_unit_overshoot_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.int64,
            device="cuda",
        )
        self._lre_observe_i64_snapshots = torch.empty(
            (self.event_capacity, 4),
            dtype=torch.int64,
            device="cuda",
        )
        self._lre_query_i64_snapshots = torch.empty(
            (self.event_capacity, 7),
            dtype=torch.int64,
            device="cuda",
        )
        self._lre_query_f64_snapshots = torch.empty(
            (self.event_capacity, 2),
            dtype=torch.float64,
            device="cuda",
        )
        self._lre_factor_width_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.int64,
            device="cuda",
        )
        self._dormant_clip_scale_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.bool,
            device="cuda",
        )
        self._optimiser_fact_snapshots = torch.empty(
            (self.event_capacity, 4),
            dtype=torch.int64,
            device="cuda",
        )
        self._selected_energy_fraction_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.float64,
            device="cuda",
        )
        self._selected_energy_applicable_snapshots = torch.empty(
            self.event_capacity,
            dtype=torch.bool,
            device="cuda",
        )
        self._active_set_digest_snapshots = torch.empty(
            (self.event_capacity, 32),
            dtype=torch.uint8,
            device="cuda",
        )
        self._last_full_active_digest_snapshot = torch.empty(
            32,
            dtype=torch.uint8,
            device="cuda",
        )
        self._estimator_state_digest_snapshots = torch.empty(
            (self.event_capacity, 4),
            dtype=torch.int64,
            device="cuda",
        )
        self._variance_requested_snapshots = torch.empty(
            self.event_capacity, dtype=torch.float64, device="cuda"
        )
        self._variance_selected_snapshots = torch.empty(
            self.event_capacity, dtype=torch.float64, device="cuda"
        )
        self._variance_fidelity_snapshots = torch.empty(
            self.event_capacity, dtype=torch.uint8, device="cuda"
        )

    def bind_cat_capacity(
        self,
        capacity: int,
        *,
        energy_applicable: bool = False,
        setup_report: Mapping[str, Any] | None = None,
    ) -> None:
        """Complete CAT staging capacity without retaining the CAT runtime object."""

        self._require_unsealed_diagnostic()
        from cat.kernels.registration import require_registered_ops

        if self._started:
            raise RuntimeError("CAT runtime capacity must be bound before trajectory start")
        if energy_applicable:
            require_registered_ops(("active_set_digest_out",))
        if type(capacity) is not int or capacity < 0:
            raise ValueError("CAT selected-index capacity must be a non-negative integer")
        if setup_report is not None and not isinstance(setup_report, Mapping):
            raise TypeError("CAT setup report must be a mapping")
        selection_report = setup_report.get("selection") if isinstance(setup_report, Mapping) else None
        self._cat_setup_report = dict(selection_report if isinstance(selection_report, Mapping) else setup_report or {})
        if capacity <= 0:
            return
        current = self._selected_index_snapshots
        if current is not None and current.shape[1] >= capacity:
            return
        partial_row_capacity = self._partial_selected_index_row_capacity()
        device = current.device if current is not None else torch.device("cuda")
        self._selected_index_snapshots = torch.empty(
            (partial_row_capacity, capacity), dtype=torch.int64, device=device
        )

    def _partial_selected_index_row_capacity(self) -> int:
        """Return the event-ring rows needed for partial CAT selected indices."""

        return max(1, self.event_capacity)

    def _unsupported_selector_count_names(self, active: Any, dormant: Any) -> tuple[str, ...]:
        """Return selector count names that are not supported deferred CUDA tensors."""

        names: list[str] = []
        if active is not None and not self._is_cuda_count_tensor(active):
            names.append("active_count_device")
        if dormant is not None and not self._is_cuda_count_tensor(dormant):
            names.append("dormant_count_device")
        return tuple(names)

    def _selection_is_full_active(self, runtime: Any | None, step: int) -> bool:
        """Return the selector route decision for one activity row."""

        if runtime is None:
            return False
        selector = getattr(runtime, "selector", None)
        decision = getattr(selector, "selection_is_full_active", None)
        if decision is None:
            return False
        return bool(decision(step))

    def _unsupported_aggregate_names(
        self,
        selected_unit_mask: Any,
        whole_unit_overshoot: Any,
        *,
        unit_count: int,
    ) -> tuple[str, ...]:
        """Return aggregate fields that cannot be deferred as CUDA snapshots."""

        if unit_count <= 0:
            return ()
        names: list[str] = []
        if selected_unit_mask is not None and not self._is_cuda_mask_tensor(selected_unit_mask, unit_count=unit_count):
            names.append("selected_unit_mask_device")
        if whole_unit_overshoot is not None and not self._is_cuda_count_tensor(whole_unit_overshoot):
            names.append("whole_unit_overshoot_device")
        return tuple(names)

    def _host_aggregate_ids_selected(self, diagnostics: Any) -> tuple[str, ...]:
        """Return aggregate IDs already exposed in selector diagnostics."""

        selected = getattr(
            diagnostics,
            "aggregate_ids_selected",
            (),
        )
        if not selected:
            selected = getattr(diagnostics, "selected_unit_ids", ())
        if selected is None:
            return ()
        return tuple(str(value) for value in selected)

    def _aggregate_selector_kind(self, runtime: Any | None) -> str | None:
        """Return the configured aggregate selector name when known."""

        cat_config = getattr(self.config, "cat", None)
        selector = getattr(cat_config, "selector", None)
        if isinstance(selector, Mapping) and selector.get("name") is not None:
            return str(selector["name"])
        selector = getattr(runtime, "selector", None)
        selector_name = getattr(selector, "selector_name", None)
        if selector_name is not None:
            return str(selector_name)
        options = getattr(runtime, "options", None)
        selector_name = getattr(options, "selector_name", None)
        if selector_name is not None:
            return str(selector_name)
        return None

    def _aggregate_budget_overshoot_reason(self, diagnostics: Any) -> str | None:
        """Return the selector's whole-unit overshoot reason."""

        reason = getattr(diagnostics, "whole_unit_overshoot_reason", None)
        return None if reason is None else str(reason)

    def _aggregate_minimum_constraint_applied(self, runtime: Any | None) -> bool:
        """Return true when selector quota metadata imposes a native minimum."""

        selector = getattr(runtime, "selector", None)
        minimum = getattr(selector, "_native_minimum_per_stratum", 0)
        if type(minimum) is int:
            return minimum > 0
        return False

    def _is_cuda_count_tensor(self, value: Any) -> bool:
        """Return true when a selector count is a scalar CUDA tensor."""

        try:
            import torch
        except ImportError:
            return False
        return isinstance(value, torch.Tensor) and bool(value.is_cuda) and value.numel() == 1

    def _is_cuda_mask_tensor(self, value: Any, *, unit_count: int) -> bool:
        """Return true when a selected-unit mask is a CUDA tensor with known width."""

        try:
            import torch
        except ImportError:
            return False
        return isinstance(value, torch.Tensor) and bool(value.is_cuda) and value.numel() == unit_count

    def _is_cuda_vector_tensor(self, value: Any, *, width: int, dtype: Any) -> bool:
        """Return true for one CUDA vector with the exact telemetry ABI shape."""

        try:
            import torch
        except ImportError:
            return False
        return (
            isinstance(value, torch.Tensor)
            and bool(value.is_cuda)
            and value.dtype == dtype
            and value.dim() == 1
            and value.numel() == width
        )

    def _snapshot_selector_count(
        self,
        *,
        step: int,
        value: Any,
        name: str,
        buffer_name: str,
        allow_completed_step: bool = False,
    ) -> None:
        """Copy one selector count into the recorder-owned CUDA snapshot buffer."""

        if step in self._step_outcomes and not allow_completed_step:
            raise RuntimeError(f"device capture cannot follow a completed step: {step}")
        target = getattr(self, buffer_name)
        if target is None:
            raise RuntimeError("CAT selector count snapshots require preallocated CUDA storage")
        if not self._is_cuda_count_tensor(value):
            raise RuntimeError(f"CAT selector diagnostics {name} must be a scalar CUDA tensor")
        if value.device != target.device:
            raise RuntimeError(f"CAT selector diagnostics {name} must use the recorder CUDA device")
        target[self._slot_for_step(step)].copy_(value.reshape(()), non_blocking=True)

    def _snapshot_selected_unit_mask(
        self,
        *,
        step: int,
        value: Any,
        unit_count: int,
        allow_completed_step: bool = False,
    ) -> None:
        """Copy one selected-unit mask into recorder-owned CUDA storage."""

        if step in self._step_outcomes and not allow_completed_step:
            raise RuntimeError(f"device capture cannot follow a completed step: {step}")
        target = self._selected_unit_mask_snapshots
        if target is None:
            import torch

            target = torch.empty(
                (self.event_capacity, unit_count),
                dtype=torch.float32,
                device=value.device,
            )
            self._selected_unit_mask_snapshots = target
        if not self._is_cuda_mask_tensor(value, unit_count=unit_count):
            raise RuntimeError("CAT selector diagnostics selected_unit_mask_device must be a CUDA tensor")
        if value.device != target.device:
            raise RuntimeError("CAT selector diagnostics selected_unit_mask_device must use the recorder CUDA device")
        target[self._slot_for_step(step)].copy_(value.reshape(unit_count), non_blocking=True)

    def _snapshot_lre_observe_facts(
        self,
        *,
        step: int,
        runtime: Any | None,
        allow_completed_step: bool = False,
    ) -> None:
        """Stage estimator-owned LowRank telemetry in recorder-owned storage."""

        if runtime is None:
            return
        from cat.step import CATStep

        if not isinstance(runtime, CATStep) and not hasattr(runtime, "_lowrank_query_rank"):
            return
        if step in self._step_outcomes and not allow_completed_step:
            raise RuntimeError(f"device capture cannot follow a completed step: {step}")
        if (
            self._lre_observe_i64_snapshots is None
            or self._lre_query_i64_snapshots is None
            or self._lre_query_f64_snapshots is None
            or self._lre_factor_width_snapshots is None
        ):
            raise RuntimeError("LowRankDiagonal observe FLOP facts require preallocated CUDA storage")
        slot = self._slot_for_step(step)
        captured = runtime._capture_lowrank_telemetry(
            observe_i64_destination=self._lre_observe_i64_snapshots[slot],
            query_i64_destination=self._lre_query_i64_snapshots[slot],
            query_f64_destination=self._lre_query_f64_snapshots[slot],
            factor_width_destination=self._lre_factor_width_snapshots[slot],
            step=step,
            allow_completed_step=allow_completed_step,
        )
        if not captured:
            return
        self._lre_observe_fact_slots[int(step)] = slot
        self._lre_query_rank_by_step[int(step)] = runtime._lowrank_query_rank()
        self._lre_observe_fact_steps.add(int(step))

    def _materialize_device_step_activity(self, steps: Sequence[int] | None = None) -> None:
        """Read recorder-owned selector count snapshots after the completed stream join."""

        selected_steps = None if steps is None else set(steps)
        for step, activity in sorted(self._device_step_activity.items()):
            if selected_steps is not None and step not in selected_steps:
                continue
            if activity.unsupported_count_names:
                missing = ", ".join(activity.unsupported_count_names)
                raise RuntimeError(
                    f"CAT selector diagnostics deferred counts must be scalar CUDA tensors: {missing}"
                )
            if activity.unsupported_aggregate_names:
                missing = ", ".join(activity.unsupported_aggregate_names)
                raise RuntimeError(
                    f"CAT selector diagnostics deferred aggregate fields must be CUDA tensors: {missing}"
                )
            if (activity.flat_indices_selected is None and activity.active_count_slot is not None
                    and activity.selected_index_slot is not None):
                activity = replace(
                    activity,
                    flat_indices_selected=self._materialize_selected_indices(activity),
                )
            self._step_activity[step] = self._activity_row_from_counts(
                active=None if activity.active_count_slot is None else self._selector_count_to_int(
                    self._active_count_snapshots[activity.active_count_slot],
                    "active_count_snapshot",
                ),
                dormant=None if activity.dormant_count_slot is None else self._selector_count_to_int(
                    self._dormant_count_snapshots[activity.dormant_count_slot],
                    "dormant_count_snapshot",
                ),
                activity=activity,
            )
            self._device_step_activity.pop(step)

    def _materialize_selected_indices(
        self,
        activity: _DeviceStepActivity,
    ) -> array:
        """Materialise one historical selected prefix after the stream join."""

        if activity.full_active:
            if activity.total_count is None:
                raise RuntimeError("full-active CAT row lacks its coordinate count")
            return array("Q", range(int(activity.total_count)))
        if (activity.selected_index_slot is None
                or activity.active_count_slot is None
                or self._selected_index_snapshots is None):
            raise RuntimeError("partial CAT row lacks selected-index staging")
        count = self._selector_count_to_int(
            self._active_count_snapshots[activity.active_count_slot],
            "active_count_snapshot",
        )
        capacity = self._selected_index_snapshots.shape[1]
        if count > capacity:
            raise RuntimeError(
                "CAT selected-index prefix exceeds its compact staging capacity: "
                    f"count={count}, capacity={capacity}, "
                    f"requested_active_count={activity.requested_active_count}, "
                    f"candidate_count={activity.candidate_count}, "
                    f"forced_count={activity.forced_count}"
            )
        values = self._selected_index_snapshots[activity.selected_index_slot, :count]
        return array("Q", values.detach().cpu().tolist())

    def _materialize_lre_observe_facts(self, steps: Sequence[int] | None = None) -> None:
        """Read LowRankDiagonal branch snapshots after the completed stream join."""

        if not self._lre_observe_fact_steps:
            return
        if not hasattr(self, "_lre_observe_errors_by_step"):
            self._lre_observe_errors_by_step = {}
            self._lre_query_errors_by_step = {}
            self._lre_query_required_by_step = {}
        if steps is None:
            ordered_steps = sorted(self._lre_observe_fact_steps)
        else:
            ordered_steps = [
                int(step)
                for step in steps
                if int(step) in self._lre_observe_fact_steps
            ]
        for step in ordered_steps:
            slot = self._lre_observe_fact_slots.get(step)
            self._lre_query_required_by_step[int(step)] = self._lre_query_rank_by_step.get(int(step)) != 0
            projection_count = None
            rank_truncation_count = None
            try:
                if slot is None or self._lre_observe_i64_snapshots is None:
                    raise LowRankFlopFactError("LowRankDiagonal observation snapshots or slot are missing")
                signed_core_input_width = self._selector_count_to_int(
                    self._lre_observe_i64_snapshots[slot, 0], "lre_signed_core_input_width_snapshot")
            except LowRankFlopFactError as error:
                width_error = error
            else:
                width_error = None
            try:
                if slot is None or self._lre_observe_i64_snapshots is None:
                    raise LowRankFlopFactError("LowRankDiagonal observation snapshots or slot are missing")
                projection_count = self._selector_count_to_int(
                    self._lre_observe_i64_snapshots[slot, 1], "lre_projection_count_snapshot")
            except LowRankFlopFactError as error:
                projection_error = error
            else:
                projection_error = None
            try:
                if slot is None or self._lre_observe_i64_snapshots is None:
                    raise LowRankFlopFactError("LowRankDiagonal observation snapshots or slot are missing")
                rank_truncation_count = self._selector_count_to_int(
                    self._lre_observe_i64_snapshots[slot, 2], "lre_rank_truncation_count_snapshot")
            except LowRankFlopFactError as error:
                truncation_error = error
            else:
                truncation_error = None
            previous_projection = self._previous_projection_count
            previous_truncation = self._previous_rank_truncation_count
            if (projection_count is not None and previous_projection is not None
                    and projection_count < previous_projection):
                projection_count = None
                projection_error = LowRankFlopFactError(
                    "LowRankDiagonal projection counter moved backwards")
            if (rank_truncation_count is not None and previous_truncation is not None
                    and rank_truncation_count < previous_truncation):
                rank_truncation_count = None
                truncation_error = LowRankFlopFactError(
                    "LowRankDiagonal rank truncation counter moved backwards")
            self._previous_projection_count = projection_count
            self._previous_rank_truncation_count = rank_truncation_count
            try:
                if width_error is not None:
                    raise width_error
                if projection_error is not None:
                    raise projection_error
                if truncation_error is not None:
                    raise truncation_error
                if previous_projection is None or previous_truncation is None:
                    raise LowRankFlopFactError("LowRankDiagonal observation baseline is unavailable")
                if self._lre_factor_width_snapshots is None:
                    raise LowRankFlopFactError("LowRankDiagonal factor width snapshot is missing")
                diagonal_count = self._selector_count_to_int(
                    self._lre_observe_i64_snapshots[slot, 3],
                    "lre_diagonal_projection_count_snapshot",
                )
                projection_delta = projection_count - previous_projection
                if projection_delta not in (0, 1):
                    raise LowRankFlopFactError(
                        "per-projection diagonal history is unavailable for multi-projection steps")
                facts = {
                    "retained_rank": self._selector_count_to_int(
                        self._lre_factor_width_snapshots[slot], "lre_retained_rank_snapshot"),
                    "signed_core_input_width": signed_core_input_width,
                    "projection_count": projection_delta,
                    "diagonal_projection_counts": (() if projection_delta == 0 else (diagonal_count,)),
                    "rank_truncation_step_count": rank_truncation_count - previous_truncation,
                    "rescue_eigendecomposition_count": 0,
                    "rescue_retry_count": 0,
                }
                if any(isinstance(value, int) and value < 0 for value in facts.values()):
                    raise LowRankFlopFactError("LowRankDiagonal observe FLOP fact counters moved backwards")
            except LowRankFlopFactError as error:
                self._lre_observe_errors_by_step[int(step)] = str(error)
            else:
                self._lre_observe_facts_by_step[int(step)] = facts
            try:
                if slot is None or self._lre_query_i64_snapshots is None or self._lre_query_f64_snapshots is None:
                    raise LowRankFlopFactError("LowRankDiagonal query snapshots or slot are missing")
                query_values = [
                    self._selector_count_to_int(self._lre_query_i64_snapshots[slot, index], name)
                    for index, name in enumerate((
                        "lre_psd_rescue_count_snapshot",
                        "lre_psd_eigen_floor_rescue_count_snapshot",
                        "lre_active_diagonal_clamp_count_snapshot",
                        "lre_conditional_variance_clamp_count_snapshot",
                        "lre_jitter_diagonal_update_count_snapshot",
                        "lre_jitter_retry_count_snapshot",
                        "lre_rescue_arithmetic_flops_snapshot",
                    ))
                ]
                query_floats = [
                    self._snapshot_float_to_float(self._lre_query_f64_snapshots[slot, index], name)
                    for index, name in enumerate(
                        ("lre_psd_jitter_used_snapshot", "lre_psd_eigen_floor_snapshot")
                    )
                ]
                rescue_delta, eigen_floor_delta, active_clamp_delta, variance_clamp_delta, jitter_diagonal_delta, retry_count = query_values[:6]
                query_rank = self._lre_query_rank_by_step.get(int(step))
                if retry_count and (type(query_rank) is not int or query_rank <= 0):
                    raise LowRankFlopFactError("LowRankDiagonal retry facts require positive query rank")
                if jitter_diagonal_delta != retry_count * (query_rank if retry_count else 0):
                    raise LowRankFlopFactError("LowRankDiagonal retry facts do not match jitter updates")
                if eigen_floor_delta > 1 or rescue_delta != int(retry_count > 0 or eigen_floor_delta > 0):
                    raise LowRankFlopFactError("LowRankDiagonal rescue counters do not match executed retry facts")
                if eigen_floor_delta and query_floats[0] != 0.0:
                    raise LowRankFlopFactError("LowRankDiagonal floor rescue requires zero accepted jitter")
            except LowRankFlopFactError as error:
                self._lre_query_errors_by_step[int(step)] = str(error)
            else:
                self._lre_query_facts_by_step[int(step)] = {
                    "rescue_count": rescue_delta,
                    "eigen_floor_rescue_count": eigen_floor_delta,
                    "jitter_retry_count": retry_count,
                    "rescue_arithmetic_flops": query_values[6],
                    "active_diagonal_clamp_count": active_clamp_delta,
                    "conditional_variance_roundoff_clamp_count": variance_clamp_delta,
                    "psd_jitter_used_last": query_floats[0],
                    "psd_eigen_floor_last": query_floats[1],
                }
            self._lre_observe_fact_steps.remove(step)
            self._lre_observe_fact_slots.pop(step, None)
            self._lre_query_rank_by_step.pop(step, None)

    def _error_physical_norm_flops(self, deferred: _DeferredStepFlops, provider_error: Exception) -> int | None:
        """Resolve independently captured physical facts at the confirmed boundary."""
        values = []
        if deferred.independent_physical_norm_flops is not None:
            values.append(deferred.independent_physical_norm_flops)
        facts = deferred.host_flop_facts or {}
        if "physical_norm_flops" in facts:
            values.append(facts["physical_norm_flops"])
        if deferred.flop_fact_slot is not None:
            device_facts = self._materialize_optimiser_facts(deferred.flop_fact_slot)
            if "physical_norm_flops" in device_facts:
                values.append(device_facts["physical_norm_flops"])
        checked = []
        for value in values:
            try:
                checked.append(checked_int64(value, "physical_norm_flops"))
            except FlopCountError as error:
                if not (isinstance(provider_error, FlopCountError)
                        and provider_error.field == error.field and provider_error.observed == error.observed):
                    self._flop_measurement_errors.append({
                        "code": "invalid_provider_flop_count", "global_step": deferred.step, "field": error.field,
                        "expected": "nonnegative int64", "observed": error.observed, "message": str(error),
                    })
                return None
        if checked and any(value != checked[0] for value in checked[1:]):
            raise RuntimeError("conflicting independent physical norm FLOP facts")
        return checked[0] if checked else None

    def _materialize_deferred_calculated_step_flops(self, steps: Sequence[int] | None = None) -> None:
        """Run deferred calculated-FLOP providers with realised selector counts."""

        if not self._deferred_calculated_step_flops:
            return
        selected_steps = None if steps is None else set(steps)
        pending = []
        for deferred in self._deferred_calculated_step_flops:
            if selected_steps is not None and deferred.step not in selected_steps:
                pending.append(deferred)
                continue
            if deferred.is_immediate:
                if deferred.immediate_error is not None:
                    physical = self._error_physical_norm_flops(deferred, deferred.immediate_result)
                    if isinstance(deferred.immediate_result, FlopCountError):
                        self._record_numeric_flop_error(deferred.step, deferred.immediate_result, physical)
                    else:
                        self._record_flop_measurement_failure(deferred.step, deferred.immediate_result, physical)
                else:
                    self._record_provider_step_flops(step=deferred.step, step_flops=deferred.immediate_result)
                continue
            staged_evidence = getattr(self, "_cat_evidence", {}).get(deferred.step)
            staged_selection = staged_estimate = None
            if isinstance(staged_evidence, tuple) and len(staged_evidence) == 3:
                staged_selection, staged_estimate, _ = staged_evidence
                getattr(self, "_cat_evidence", {}).pop(deferred.step, None)
            provider = deferred.step_flops_provider
            if provider is None:
                provider = getattr(self, "step_flops_provider", None)
            if provider is None:
                provider = getattr(self.workload, "step_flops", None)
            if not callable(provider):
                continue
            row = self._step_activity.get(deferred.step)
            if row is None:
                raise RuntimeError("deferred calculated FLOPs require realised selector activity")
            source_selection = deferred.selection if deferred.selection is not None else staged_selection
            source_estimate = deferred.estimate if deferred.estimate is not None else staged_estimate
            diagnostics = getattr(source_selection, "diagnostics", None)
            overshoot = int(row.get("aggregate_whole_unit_overshoot_count") or 0)
            lre_observe_facts = self._lre_observe_facts_by_step.get(deferred.step)
            lre_query_facts = self._lre_query_facts_by_step.get(deferred.step)
            estimate = source_estimate
            if lre_observe_facts is None:
                lre_observe_facts = getattr(estimate, "lre_observe_facts", None)
            if lre_query_facts is None:
                lre_query_facts = getattr(estimate, "lre_query_facts", None)
            observe_error = getattr(self, "_lre_observe_errors_by_step", {}).get(deferred.step)
            query_error = getattr(self, "_lre_query_errors_by_step", {}).get(deferred.step)
            realised_diagnostics = SimpleNamespace(
                active_count_device=row["realised_active_coordinate_count"],
                dormant_count_device=row["realised_dormant_coordinate_count"],
                aggregate_ids_selected=(None if row.get("aggregate_ids_selected") is None
                                        else tuple(row["aggregate_ids_selected"])),
                selected_unit_ids=(None if row.get("aggregate_ids_selected") is None
                                   else tuple(row["aggregate_ids_selected"])),
                unit_ids=tuple(getattr(diagnostics, "unit_ids", ())),
                requested_candidate_count=row.get("requested_active_count"),
                forced_active_count=row["realised_forced_coordinate_count"],
                full_active=bool(row.get("full_active", deferred.full_active or False)),
                whole_unit_overshoot=overshoot,
                whole_unit_overshoot_count=overshoot,
                whole_unit_overshoot_reason=row.get("aggregate_budget_overshoot_reason"),
                lre_observe_facts=lre_observe_facts,
                lowrank_observe_facts=lre_observe_facts,
                lre_query_facts=lre_query_facts,
                lowrank_query_facts=lre_query_facts,
                lre_observe_error=observe_error,
                lre_query_error=query_error,
                dormant_clip_scale_non_unit=(
                    self._materialize_dormant_clip_scale_fact(deferred.flop_fact_slot)
                    if deferred.flop_fact_slot is not None
                    else None
                ),
                **(lre_observe_facts or {}),
                **(lre_query_facts or {}),
            )
            selection = source_selection
            if diagnostics is not None:
                selection = SimpleNamespace(
                    active_indices=getattr(source_selection, "active_indices", None),
                    dormant_indices=getattr(source_selection, "dormant_indices", None),
                    diagnostics=realised_diagnostics,
                )
            elif selection is None and estimate is not None:
                workload_protocol = getattr(self.workload, "metadata", {}).get("protocol_id") \
                    if isinstance(getattr(self.workload, "metadata", None), Mapping) else None
                if workload_protocol not in {"transformer_wikitext2", "moe_wikitext2"}:
                    selection = SimpleNamespace(
                        active_indices=None,
                        dormant_indices=None,
                        diagnostics=realised_diagnostics,
                    )
            provider_keywords = getattr(provider, "keywords", None)
            provider_kwargs = dict(
                step=deferred.step,
                examples=deferred.examples,
                selection=selection,
                estimate=estimate,
            )
            if not (isinstance(provider_keywords, Mapping) and "runtime" in provider_keywords):
                provider_kwargs["runtime"] = deferred.runtime
            materialised_facts: dict[str, Any] = dict(deferred.host_flop_facts or {})
            if deferred.vision_closure_fact_slot is not None:
                if self._vision_closure_fact_snapshots is None:
                    raise RuntimeError("vision closure membership staging is unavailable")
                valid, channels = self._vision_closure_fact_snapshots[deferred.vision_closure_fact_slot].detach().cpu().tolist()
                materialised_facts["vision_closure_valid"] = valid == 1
                materialised_facts["vision_closure_channels"] = int(channels)
            if deferred.flop_fact_slot is not None:
                materialised_facts.update(self._materialize_optimiser_facts(deferred.flop_fact_slot))
                if realised_diagnostics.dormant_clip_scale_non_unit is not None:
                    materialised_facts["dormant_clip_scale_non_unit"] = realised_diagnostics.dormant_clip_scale_non_unit
            temporal_slot = getattr(self, "_temporal_fact_slots", {}).get(deferred.step)
            if temporal_slot is not None:
                if any(name in materialised_facts for name in ("temporal_query_flops", "temporal_observe_flops")):
                    raise RuntimeError("temporal FLOP facts have conflicting sources")
                snapshot = self._temporal_fact_snapshots
                if snapshot is None:
                    raise RuntimeError("temporal FLOP fact snapshots are unavailable")
                query_flops, observe_flops = snapshot[temporal_slot].detach().cpu().tolist()
                materialised_facts["temporal_query_flops"] = int(query_flops)
                materialised_facts["temporal_observe_flops"] = int(observe_flops)
            if deferred.route_facts is not None:
                materialised_facts["moe_route_facts"] = tuple(
                    tuple(int(value) for value in row.detach().cpu().tolist())
                    for row in deferred.route_facts
                )
            if materialised_facts:
                provider_kwargs["flop_facts"] = materialised_facts
            try:
                step_flops = provider(**provider_kwargs)
            except FlopCountError as error:
                self._record_numeric_flop_error(deferred.step, error, self._error_physical_norm_flops(deferred, error))
                continue
            except LowRankFlopFactError as error:
                self._record_flop_measurement_failure(deferred.step, error, self._error_physical_norm_flops(deferred, error))
                continue
            except TemporalFlopFactError as error:
                self._record_flop_measurement_failure(deferred.step, error, self._error_physical_norm_flops(deferred, error))
                continue
            unresolved = [
                (section, reason)
                for section, reason, applicable in (
                    ("observe_active", observe_error, row["realised_active_coordinate_count"] != 0),
                    ("estimate_dormant", query_error,
                     row["realised_dormant_coordinate_count"] != 0
                     and getattr(self, "_lre_query_required_by_step", {}).get(deferred.step, True)),
                )
                if reason is not None and applicable
            ]
            if unresolved and (
                not isinstance(step_flops, PartialStepFlops)
                or any(step_flops.section_flops[section] is not None for section, _ in unresolved)
            ):
                error = LowRankFlopFactError(unresolved[0][1])
                self._record_flop_measurement_failure(
                    deferred.step, error, self._error_physical_norm_flops(deferred, error))
                continue
            self._record_provider_step_flops(step=deferred.step, step_flops=step_flops)
        self._deferred_calculated_step_flops = pending

    def _snapshot_moe_route_facts(
        self,
        provider: Callable[..., Any],
        step: int,
    ) -> tuple[Any, ...] | None:
        """Snapshot device-owned MoE route facts before deferred provider reuse."""

        for row in reversed(self._language_activity_rows):
            if row.get("global_step") != int(step):
                continue
            recorded = row.get("routing_counts")
            if recorded is not None:
                if not isinstance(recorded, tuple) or len(recorded) != 2:
                    raise RuntimeError("MoE language activity route facts are incomplete")
                return tuple(value.clone() for value in recorded)
            break
        model = getattr(provider, "keywords", {}).get("model")
        lookup = getattr(model, "moe_route_count_device_facts_for_step", None)
        if not callable(lookup):
            return None
        facts = lookup(int(step))
        if not isinstance(facts, tuple) or not facts:
            raise RuntimeError(f"MoE route facts for global_step={step} are incomplete")
        storage = self._moe_route_fact_snapshots
        if storage is None or len(facts) != 2 or any(tuple(row.shape) != (4,) for row in facts):
            raise RuntimeError("MoE route facts require preallocated two-layer storage")
        slot = self._slot_for_step(step)
        for index, row in enumerate(facts):
            storage[slot, index].copy_(row, non_blocking=True)
        return tuple(storage[slot, index].clone() for index in range(2))

    def _materialize_dormant_clip_scale_fact(self, slot: int) -> bool | None:
        """Read one snapped dormant-scale fact after the final stream join."""

        if "dormant_clip_scale_non_unit" not in self._optimiser_fact_presence.get(slot, frozenset()):
            return None
        snapshot = self._dormant_clip_scale_snapshots
        if snapshot is None:
            raise RuntimeError("dormant scale snapshot storage is unavailable")
        return bool(snapshot[slot].detach().cpu().item())

    def _materialize_optimiser_facts(self, slot: int) -> dict[str, int]:
        """Read snapped optimiser counters after the final stream join."""

        snapshot = self._optimiser_fact_snapshots
        if snapshot is None:
            raise RuntimeError("optimiser fact snapshots are unavailable")
        values = snapshot[slot].detach().cpu().tolist()
        names = ("coupled_active_coordinates", "coupled_dormant_coordinates",
                 "decoupled_coordinates", "physical_norm_flops")
        present = self._optimiser_fact_presence.get(slot, frozenset())
        return {name: int(value) for name, value in zip(names, values, strict=True) if name in present}

    def _activity_row_from_counts(
        self,
        *,
        active: int | None,
        dormant: int | None,
        activity: _DeviceStepActivity,
    ) -> dict[str, Any]:
        """Build one CAT activity row from validated selector counts."""

        total = activity.total_count
        if active is not None and dormant is not None:
            counted_total = active + dormant
            if counted_total > 2**63 - 1:
                raise RuntimeError("selector counted prefixes exceed signed 64-bit range")
            if total is None:
                total = counted_total
            elif counted_total != total:
                raise RuntimeError(
                    "selector counted prefixes do not match the trainable coordinate denominator"
                )
        if total is not None and any(value is not None and value > total for value in (active, dormant)):
            raise RuntimeError("selector count exceeds the trainable coordinate denominator")
        selected_candidate = None if active is None else max(0, active - activity.forced_count)
        aggregate_ids_selected = self._aggregate_ids_selected(activity)
        row = {
            "cat_warmup_step": activity.warmup_step,
            "full_active": activity.full_active,
            "requested_active_ratio": getattr(activity, "requested_active_ratio", None),
            "requested_active_count": activity.requested_active_count,
            "realised_active_coordinate_count": active,
            "realised_dormant_coordinate_count": dormant,
            "realised_forced_coordinate_count": activity.forced_count,
            "realised_candidate_coordinate_count": activity.candidate_count,
            "realised_selected_candidate_coordinate_count": selected_candidate,
            "flat_indices_selected": (
                None
                if activity.full_active or (
                    aggregate_ids_selected is not None
                    and getattr(activity, "aggregate_selector_kind", None) is not None
                )
                else self._selected_indices_for_activity(
                    getattr(activity, "flat_indices_selected", None),
                    active,
                )
            ),
            "functional_active_ratio": (
                None if active is None or total in {None, 0} else active / float(total)
            ),
        }
        if aggregate_ids_selected is not None:
            whole_unit_overshoot = self._aggregate_whole_unit_overshoot(activity)
            reason = activity.aggregate_budget_overshoot_reason
            if reason == "native_deferred":
                reason = "whole_final_unit" if whole_unit_overshoot else "none"
            row["aggregate_selector_kind"] = activity.aggregate_selector_kind
            row["aggregate_ids_selected"] = aggregate_ids_selected
            row["aggregate_count_available"] = activity.unit_count
            row["aggregate_count_selected"] = len(aggregate_ids_selected)
            row["aggregate_coordinate_cost_selected"] = selected_candidate
            row["aggregate_whole_unit_overshoot_count"] = whole_unit_overshoot
            row["aggregate_budget_overshoot_reason"] = reason
            row["aggregate_minimum_constraint_applied"] = activity.aggregate_minimum_constraint_applied
        return row

    @staticmethod
    def _selected_indices_for_activity(
        selected: tuple[int, ...] | array | None,
        active: int | None,
    ) -> tuple[int, ...] | array | None:
        """Keep compact histories compact until the corresponding JSON row is written."""

        if selected is None or active is None:
            return None
        if isinstance(selected, array):
            return selected[:active]
        return list(selected[:active])

    @staticmethod
    def _json_activity_row(activity: Mapping[str, Any]) -> dict[str, Any]:
        """Convert compact selector storage at the final JSON boundary only."""

        row = dict(activity)
        selected = row.get("flat_indices_selected")
        if isinstance(selected, array):
            row["flat_indices_selected"] = list(selected)
        return row

    def _aggregate_ids_selected(self, activity: _DeviceStepActivity) -> tuple[str, ...] | None:
        """Read aggregate selected IDs after the final stream join."""

        if activity.host_selected_unit_count is not None:
            return activity.aggregate_ids_selected
        if activity.selected_unit_mask_slot is None:
            return None
        if self._selected_unit_mask_snapshots is None:
            raise RuntimeError("CAT aggregate selector mask snapshot is missing")
        mask = self._selected_unit_mask_snapshots[activity.selected_unit_mask_slot]
        values = mask.detach().cpu().tolist()
        if activity.unit_count != len(values) or len(activity.aggregate_unit_ids) != len(values):
            raise RuntimeError("CAT aggregate selector mask width changed before finalisation")
        return tuple(
            unit_id
            for unit_id, value in zip(activity.aggregate_unit_ids, values, strict=True)
            if float(value) != 0.0
        )

    def _aggregate_whole_unit_overshoot(self, activity: _DeviceStepActivity) -> int | None:
        """Read aggregate whole-unit overshoot after the final stream join."""

        if activity.host_whole_unit_overshoot is not None:
            return activity.host_whole_unit_overshoot
        if activity.whole_unit_overshoot_slot is None:
            return None
        if self._whole_unit_overshoot_snapshots is None:
            raise RuntimeError("CAT aggregate selector overshoot snapshot is missing")
        return self._selector_count_to_int(
            self._whole_unit_overshoot_snapshots[activity.whole_unit_overshoot_slot],
            "whole_unit_overshoot_snapshot",
        )

    def _selector_count_to_int(self, value: Any, name: str) -> int:
        """Copy one selector count scalar after the final stream join."""

        detach = getattr(value, "detach", None)
        source = detach() if callable(detach) else value
        cpu = getattr(source, "cpu", None)
        source = cpu() if callable(cpu) else source
        item = getattr(source, "item", None)
        if callable(item):
            source = item()
        try:
            count = int(source)
        except (ValueError, TypeError, OverflowError) as error:
            if name.startswith("lre_"):
                raise LowRankFlopFactError(f"{name} must be an integer") from error
            raise
        if count < 0 or count > 2**63 - 1:
            if name.startswith("lre_"):
                raise LowRankFlopFactError(f"{name} must be a nonnegative signed 64-bit integer")
            raise RuntimeError(f"CAT selector diagnostics {name} must be a nonnegative signed 64-bit integer")
        return count

    def _snapshot_float_to_float(self, value: Any, name: str) -> float:
        """Copy one deferred FP64 value after the stream join."""

        detach = getattr(value, "detach", None)
        source = detach() if callable(detach) else value
        cpu = getattr(source, "cpu", None)
        source = cpu() if callable(cpu) else source
        item = getattr(source, "item", None)
        if callable(item):
            source = item()
        try:
            result = float(source)
        except (ValueError, TypeError, OverflowError) as error:
            raise LowRankFlopFactError(f"LowRankDiagonal {name} must be numeric") from error
        if not math.isfinite(result) or result < 0.0:
            raise LowRankFlopFactError(f"LowRankDiagonal {name} must be finite and non-negative")
        return result

    def _runtime_total_coordinates(self, runtime: Any | None) -> int | None:
        """Return the immutable trainable coordinate denominator when known."""

        del runtime
        return None if self._workload_total_coordinates is None else int(self._workload_total_coordinates)

    def _runtime_candidate_coordinates(self, runtime: Any | None) -> int | None:
        """Return the sparse-eligible candidate coordinate denominator when known."""

        report = self._runtime_selection_report(runtime)
        candidate = report.get("candidate_coordinate_count")
        if type(candidate) is int and candidate >= 0:
            return candidate
        return self._runtime_total_coordinates(runtime)

    def _runtime_unit_count(self, runtime: Any | None) -> int:
        """Return setup-time aggregate selector unit count when known."""

        unit_count = self._runtime_selection_report(runtime).get("unit_count")
        return unit_count if type(unit_count) is int and unit_count >= 0 else 0

    def _runtime_forced_coordinates(self, runtime: Any | None) -> int:
        """Return the public forced-coordinate count when available."""

        forced = self._runtime_selection_report(runtime).get("forced_active_coordinate_count")
        return forced if type(forced) is int and forced >= 0 else 0

    def _runtime_selection_report(self, runtime: Any | None) -> Mapping[str, Any]:
        """Return static selector facts from CAT's public completion report."""

        if runtime is None:
            return getattr(self, "_cat_setup_report", {})
        reports = getattr(self, "_static_selection_reports", None)
        if reports is not None:
            cached = reports.get(id(runtime))
            if cached is not None:
                return cached
            if getattr(self, "_started", False):
                return {}
        geometry = getattr(runtime, "geometry", None)
        if geometry is None:
            geometry = getattr(runtime, "_geometry", None)
        if geometry is not None:
            selector = getattr(runtime, "selector", None)
            report = {
                "candidate_coordinate_count": len(geometry.candidate_indices),
                "forced_active_coordinate_count": len(geometry.forced_indices),
                "total_coordinate_count": int(geometry.total_coordinates),
                "unit_count": len(geometry.units),
                "max_unit_coordinate_cost": getattr(
                    selector,
                    "max_unit_coordinate_cost",
                    max((int(unit.coordinate_cost) for unit in geometry.units), default=1),
                ),
            }
            if reports is not None:
                reports[id(runtime)] = report
            return report
        report_fn = getattr(runtime, "report", None)
        if not callable(report_fn):
            return {}
        report = report_fn()
        selection = report.get("selection") if isinstance(report, Mapping) else None
        selection_report = selection if isinstance(selection, Mapping) else {}
        if reports is not None:
            reports[id(runtime)] = selection_report
        return selection_report

    def _requested_active_count(self, runtime: Any | None) -> int | None:
        """Return the configured active coordinate count when it is available."""

        for owner in (getattr(runtime, "options", None), getattr(self.config, "cat", None), self.config):
            if owner is None:
                continue
            if isinstance(owner, Mapping):
                value = owner.get("active_count")
            else:
                value = getattr(owner, "active_count", None)
            if value is None:
                continue
            count = int(value)
            if count < 0:
                raise RuntimeError("requested active count must be nonnegative")
            return count
        return None

    def _requested_active_ratio(self, runtime: Any | None) -> float | None:
        """Return the configured active coordinate ratio when it is available."""

        for owner in (getattr(runtime, "options", None), getattr(self.config, "cat", None), self.config):
            if owner is None:
                continue
            if isinstance(owner, Mapping):
                value = owner.get("active_ratio")
            else:
                value = getattr(owner, "active_ratio", None)
            if value is None:
                continue
            ratio = float(value)
            if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
                raise RuntimeError("requested active ratio must be finite and in (0, 1]")
            return ratio
        return None

    def _cat_enabled(self) -> bool:
        """Identify the configured CAT route without reading device state."""
        cat = getattr(self.config, "cat", None)
        return bool(cat.get("enabled", False) if isinstance(cat, Mapping) else getattr(cat, "enabled", False))

    def _missing_activity_row(self, runtime: Any | None, *, step: int) -> dict[str, Any]:
        """Retain known geometry while leaving uncaptured selection counts unknown."""
        row = self._default_activity_row(runtime)
        report = self._runtime_selection_report(runtime)
        for field, source in (("realised_candidate_coordinate_count", "candidate_coordinate_count"),
                              ("realised_forced_coordinate_count", "forced_active_coordinate_count")):
            value = report.get(source)
            row[field] = value if type(value) is int and value >= 0 else None
        cat = getattr(self.config, "cat", None)
        options = getattr(runtime, "options", None)
        warmup = getattr(options, "warmup_steps", None)
        if warmup is None:
            warmup = cat.get("warmup_steps", 0) if isinstance(cat, Mapping) else getattr(cat, "warmup_steps", 0)
        row["cat_warmup_step"] = _warmup_activity_step(runtime, step=step) < int(warmup or 0)
        for key in ("realised_active_coordinate_count", "realised_dormant_coordinate_count",
                    "realised_selected_candidate_coordinate_count", "functional_active_ratio"):
            row[key] = None
        return row

    def _default_activity_row(self, runtime: Any | None) -> dict[str, Any]:
        """Return explicit dense ordinary activity fields."""

        total = self._runtime_total_coordinates(runtime)
        if total is None:
            raise RuntimeError(
                "dense ordinary activity requires trainable coordinate denominator"
            )
        candidate = self._runtime_candidate_coordinates(runtime)
        forced = self._runtime_forced_coordinates(runtime)
        selected_candidate = candidate if candidate is not None else max(0, total - forced)
        return {
            "cat_warmup_step": False,
            "requested_active_count": self._requested_active_count(runtime),
            "realised_active_coordinate_count": total,
            "realised_dormant_coordinate_count": 0,
            "realised_forced_coordinate_count": forced,
            "realised_candidate_coordinate_count": candidate,
            "realised_selected_candidate_coordinate_count": selected_candidate,
            "functional_active_ratio": 1.0,
        }

    def _train_step_summary(
        self,
        private: Mapping[str, Any],
        base: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Move CAT runtime summary facts into the allowed step summary file."""

        output = dict(base)
        runtime = private.get("_cat_runtime_summary")
        if isinstance(runtime, Mapping):
            for key, value in runtime.items():
                if key == "format_version":
                    continue
                output[key] = value
        return output

    def _protocol_resources_applicable(
        self,
        private: Mapping[str, Any],
        *,
        extra_artifacts: Sequence[str],
    ) -> bool | None:
        """Return whether direct protocol resources apply to this trajectory."""

        if "_protocol_resources_applicable" in private:
            return bool(private["_protocol_resources_applicable"])
        if extra_artifacts:
            return True
        if any(
            private.get(key) is not None
            for key in (
                "_quantum_shots_summary",
                "_embedding_bytes_summary",
                "_federated_bytes_summary",
                "_embedding_step_byte_rows",
            )
        ):
            return True
        return None

    def _flop_summary(
        self,
        private: Mapping[str, Any],
        reasons: list[str],
        *,
        confirmed_steps: set[int] | None = None,
    ) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
        """Reduce provider rows when they exist and otherwise record invalid evidence."""

        flops_applicable = self._flops_applicable(private)
        if not flops_applicable:
            return (
                {
                    "flops_applicable": False,
                    "training_flops": None,
                    "model_training_flops": None,
                    "optimizer_flops": None,
                    "cat_estimator_flops": None,
                    "physical_norm_flops": None,
                    "reason": "not_applicable",
                },
                (),
            )
        calculated_rows = self._calculated_flop_rows
        if confirmed_steps is not None:
            calculated_rows = [row for row in calculated_rows if row["global_step"] in confirmed_steps]
            steps = [row["global_step"] for row in calculated_rows]
            if len(steps) != len(set(steps)):
                raise RuntimeError("duplicate confirmed FLOP rows")
        if self._flop_measurement_errors:
            reasons.append("incomplete_flop_evidence")
            categories = {
                "model_training_flops": ("forward", "loss", "exact_values", "prepare_exact_values"),
                "optimizer_flops": ("optimizer_state", "apply_update"),
                "cat_estimator_flops": ("estimate_dormant", "observe_active"),
            }
            rows = []
            totals: dict[str, int | None] = {name: 0 for name in categories}
            totals["physical_norm_flops"] = 0
            training: int | None = 0
            for original in calculated_rows:
                row = dict(original)
                sections = row["section_flops"]
                def add_count(total: int | None, value: int | None, field: str) -> int | None:
                    """Return the add count result for the supplied inputs."""
                    if total is None or value is None:
                        return None
                    try:
                        return checked_int64(total + value, field)
                    except FlopCountError as error:
                        matches = [item for item in self._flop_measurement_errors
                                   if item["code"] == "invalid_flop_count"
                                   and item["global_step"] == row["global_step"] and item["field"] == field]
                        if matches and (len(matches) != 1 or matches[0]["observed"] != error.observed
                                        or matches[0]["expected"] != "nonnegative int64"):
                            raise RuntimeError(f"conflicting FLOP overflow evidence for {field} at step {row['global_step']}")
                        if not matches:
                            self._flop_measurement_errors.append({
                                "code": "invalid_flop_count", "global_step": row["global_step"],
                                "field": field, "expected": "nonnegative int64",
                                "observed": error.observed, "message": str(error),
                            })
                        return None
                for name, owners in categories.items():
                    values = [sections[owner] for owner in owners]
                    value: int | None = 0
                    for item in values:
                        value = add_count(value, item, name)
                    row[name] = value
                    totals[name] = add_count(totals[name], value, name)
                physical = row["physical_norm_flops"]
                totals["physical_norm_flops"] = add_count(totals["physical_norm_flops"], physical, "physical_norm_flops")
                training = add_count(training, row["step_flops"], "training_flops")
                rows.append(row)
            for name, value in totals.items():
                if value is not None:
                    totals[name] = checked_int64(value, name)
            if training is not None:
                training = checked_int64(training, "training_flops")
            if confirmed_steps is not None and (not rows or {row["global_step"] for row in rows} != confirmed_steps):
                totals = {name: None for name in totals}
                training = None
            return ({"flops_applicable": True, "training_flops": training, **totals,
                     "reason": "incomplete_flop_evidence"}, tuple(rows))
        failure_reasons = tuple(getattr(self, "_flop_failure_reasons", {}).values())
        if failure_reasons:
            reason = "missing_lowrank_flop_facts" if "missing_lowrank_flop_facts" in failure_reasons else "missing_temporal_flop_facts"
            reasons.append(reason)
            rows = ()
            if calculated_rows:
                rows = reduce_calculated_flops(
                    calculated_rows, applicable_sections=CANONICAL_SECTION_IDS,
                    training_flops=self._training_flops,
                ).steps
                for reduced, original in zip(rows, calculated_rows, strict=True):
                    reduced["step_flops"] = original["step_flops"]
            return ({"flops_applicable": True, "training_flops": None,
                     "model_training_flops": None, "optimizer_flops": None,
                     "cat_estimator_flops": None, "physical_norm_flops": None,
                     "reason": reason}, rows)
        rows = private.get("_calculated_flop_rows")
        sections = private.get("_applicable_flop_sections")
        training_flops = private.get("_training_flops")
        if rows is None and calculated_rows:
            rows = calculated_rows
            sections = CANONICAL_SECTION_IDS
            if confirmed_steps is None:
                training_flops = self._training_flops
            elif set(row["global_step"] for row in calculated_rows) == confirmed_steps:
                counts = [row["step_flops"] for row in calculated_rows]
                if all(type(count) is int and count >= 0 for count in counts):
                    training_flops = sum(counts)
        if confirmed_steps is not None and rows and training_flops is None:
            valid_rows = []
            for row in rows:
                try:
                    reduced = reduce_calculated_flops(
                        (row,), applicable_sections=CANONICAL_SECTION_IDS,
                        training_flops=row["step_flops"],
                    )
                except (KeyError, TypeError, ValueError):
                    reasons.append("calculated_flop_reduction_failed")
                else:
                    valid_rows.extend(reduced.steps)
            reasons.append("missing_calculated_flop_provider_boundary")
            return ({"flops_applicable": True, "training_flops": None,
                     "model_training_flops": None, "optimizer_flops": None,
                     "cat_estimator_flops": None, "physical_norm_flops": None,
                     "reason": "missing_calculated_flop_provider_boundary"}, tuple(valid_rows))
        if rows is None or sections is None or training_flops is None:
            reasons.append("missing_calculated_flop_provider_boundary")
            return (
                {
                    "flops_applicable": True,
                    "training_flops": None,
                    "model_training_flops": None,
                    "optimizer_flops": None,
                    "cat_estimator_flops": None,
                    "physical_norm_flops": None,
                    "reason": "missing_calculated_flop_provider_boundary",
                },
                (),
            )
        try:
            reduction = reduce_calculated_flops(
                rows,
                applicable_sections=sections,
                training_flops=training_flops,
            )
        except (TypeError, ValueError):
            reasons.append("calculated_flop_reduction_failed")
            return (
                {
                    "flops_applicable": True,
                    "training_flops": None,
                    "model_training_flops": None,
                    "optimizer_flops": None,
                    "cat_estimator_flops": None,
                    "physical_norm_flops": None,
                },
                (),
            )
        return (
            {
                "flops_applicable": True,
                "training_flops": reduction.training_flops,
                "model_training_flops": reduction.model_training_flops,
                "optimizer_flops": reduction.optimizer_flops,
                "cat_estimator_flops": reduction.cat_estimator_flops,
                "physical_norm_flops": reduction.physical_norm_flops,
            },
            reduction.steps,
        )

    def _flop_export_rows(
        self,
        reduced_flop_rows: Sequence[Mapping[str, Any]],
    ) -> dict[int, dict[str, Any]]:
        """Return validated per-step FLOP fields keyed by global step."""

        categories = {
            "model_training_flops": ("forward", "loss", "exact_values", "prepare_exact_values"),
            "optimizer_flops": ("optimizer_state", "apply_update"),
            "cat_estimator_flops": ("estimate_dormant", "observe_active"),
        }

        def category_total(row: Mapping[str, Any], names: Sequence[str]) -> int | None:
            """Return the category total result for the supplied inputs."""
            sections = row.get("section_flops", {})
            values = [sections.get(name) for name in names]
            if any(value is None for value in values):
                return None
            try:
                return checked_int64(sum(values), "FLOP category")
            except FlopCountError:
                return None

        return {
            int(row["global_step"]): {
                "operation_flops": dict(row["operation_flops"]),
                "operation_sections": dict(row["operation_sections"]),
                "section_flops": dict(row["section_flops"]),
                "step_flops": row["step_flops"],
                **{name: category_total(row, names) for name, names in categories.items()},
                "physical_norm_flops": row.get("physical_norm_flops"),
            }
            for row in reduced_flop_rows
        }

    def _flops_applicable(self, private: Mapping[str, Any]) -> bool:
        """Return whether this protocol has a meaningful training-FLOP value."""

        if "_flops_applicable" in private:
            return private["_flops_applicable"] is not False
        for owner in (self.workload, self.config):
            value = getattr(owner, "flops_applicable", None)
            if value is not None:
                return value is not False
            metadata = getattr(owner, "metadata", None)
            if isinstance(metadata, Mapping) and "flops_applicable" in metadata:
                return metadata["flops_applicable"] is not False
        return True

    def _sparse_conformance_applicable(
        self, *, private: Mapping[str, Any], flops_applicable: bool
    ) -> bool:
        """Return true when this result must prove sparse route conformance.

        Args:
            flops_applicable: Whether the current protocol exposes calculated
                FLOPs.

        Returns:
            True only for routes with declared sparse operation sites.

        Assumptions:
            Required FLOP validation cases identify routes that can make sparse
            FLOP claims.

        Operations:
            Reads direct route facts and current FLOP applicability.

        Use case:
            Terminal status writes null for dense and non-sparse results.
        """

        if not flops_applicable:
            return False
        dense_guard = private.get("_dense_guard")
        if not isinstance(dense_guard, Mapping):
            return any(
                key in private
                for key in (
                    "_operation_site_counts",
                    "_forbidden_dense_operation_site_counts",
                )
            )
        return any(
            key in private
            for key in (
                "_dense_guard",
                "_operation_site_counts",
                "_forbidden_dense_operation_site_counts",
            )
        )

    def _sparse_route_evidence_details(
        self,
        *,
        private: Mapping[str, Any],
        dense_guard: Mapping[str, Any],
        applicable: bool,
        extra_artifacts: Sequence[str],
    ) -> dict[str, Any]:
        """Return retained sparse route evidence details for one result."""

        operation_site_counts = private.get("_operation_site_counts")
        forbidden_dense_operation_site_counts = private.get(
            "_forbidden_dense_operation_site_counts"
        )
        required_operation_sites = (
            tuple(str(site) for site in operation_site_counts)
            if isinstance(operation_site_counts, Mapping)
            else ()
        )
        forbidden_dense_operation_sites = (
            tuple(str(site) for site in forbidden_dense_operation_site_counts)
            if isinstance(forbidden_dense_operation_site_counts, Mapping)
            else ()
        )
        operation_site_counts_valid = self._operation_site_counts_valid(
            operation_site_counts=operation_site_counts,
            forbidden_dense_operation_site_counts=forbidden_dense_operation_site_counts,
            required_operation_sites=required_operation_sites,
            forbidden_dense_operation_sites=forbidden_dense_operation_sites,
        )

        return {
            "applicable": applicable,
            "dense_guard_passed": dense_guard.get("passed"),
            "dense_guard_applicability": dense_guard.get("applicability"),
            "direct_sparse_route_required": applicable,
            "selected_gradient_parity_passed": private.get(
                "_selected_gradient_parity_passed"
            ),
            "all_active_parity_passed": private.get("_all_active_parity_passed"),
            "route_fixture_passed": private.get("_route_fixture_passed"),
            "required_operation_sites": list(required_operation_sites),
            "operation_site_counts": (
                dict(operation_site_counts)
                if isinstance(operation_site_counts, Mapping)
                else None
            ),
            "forbidden_dense_operation_sites": list(forbidden_dense_operation_sites),
            "forbidden_dense_operation_site_counts": (
                dict(forbidden_dense_operation_site_counts)
                if isinstance(forbidden_dense_operation_site_counts, Mapping)
                else None
            ),
            "operation_site_counts_valid": operation_site_counts_valid,

        }

    def _operation_site_counts_valid(
        self,
        *,
        operation_site_counts: Any,
        forbidden_dense_operation_site_counts: Any,
        required_operation_sites: Sequence[str],
        forbidden_dense_operation_sites: Sequence[str],
    ) -> bool:
        """Return true when required sparse sites run and forbidden dense sites do not."""

        if not isinstance(operation_site_counts, Mapping) or not operation_site_counts:
            return False
        if not isinstance(forbidden_dense_operation_site_counts, Mapping):
            return False
        for site in required_operation_sites:
            count = operation_site_counts.get(site)
            if type(count) is not int or count <= 0:
                return False
        for site in forbidden_dense_operation_sites:
            count = forbidden_dense_operation_site_counts.get(site, 0)
            if type(count) is not int or count > 0:
                return False
        return True

    def _add_sparse_conformance_reasons(
        self,
        *,
        detail: Mapping[str, Any],
        applicable: bool,
        reasons: list[str],
    ) -> None:
        """Add sparse conformance reasons only for applicable sparse claims.

        Args:
            private: Private terminal metrics supplied by training.
            dense_guard: Dense guard summary for the executed route.
            applicable: Whether sparse conformance applies to this result.
            reasons: Mutable product reason list.

        Returns:
            None.

        Assumptions:
            Missing direct route evidence is invalid only for sparse claims.

        Operations:
            Checks dense guard, selected-gradient parity, and all-active parity.

        Use case:
            Build product-local sparse conformance validity.
        """

        if not applicable:
            return
        dense_guard_passed = detail.get("dense_guard_passed")
        if type(dense_guard_passed) is not bool:
            reasons.append("missing_dense_guard_evidence")
        elif dense_guard_passed is False:
            reasons.append("dense_guard_failed")
        checks = (
            ("selected_gradient_parity_passed", "selected_gradient_parity"),
            ("all_active_parity_passed", "all_active_parity"),
            ("route_fixture_passed", "route_fixture"),
        )
        for check_field, reason_prefix in checks:
            value = detail.get(check_field)
            if type(value) is not bool:
                reasons.append(f"missing_{reason_prefix}_evidence")
            elif value is False:
                reasons.append(f"{reason_prefix}_failed")
        if detail.get("operation_site_counts") is None:
            reasons.append("missing_operation_site_count_evidence")
        elif detail.get("forbidden_dense_operation_site_counts") is None:
            reasons.append("missing_operation_site_count_evidence")
        elif detail.get("operation_site_counts_valid") is not True:
            reasons.append("operation_site_counts_invalid")


    def _normalised_case_ids(self, value: Any) -> tuple[str, ...]:
        """Return non-empty FLOP validation case IDs from an existing owner."""

        if isinstance(value, str) or not isinstance(value, Sequence):
            raise TypeError("required FLOP validation cases must be a sequence")
        return tuple(str(item) for item in value if str(item))

    def _measurement_details(
        self,
        *,
        flops_summary: Mapping[str, Any],
        extra_artifacts: Sequence[str],
        sparse_conformance: Mapping[str, Any],
        sparse_conformance_applicable: bool,
        protocol_resources_applicable: bool | None,
    ) -> dict[str, Mapping[str, Any]]:
        """Return product details required by the measurement-check contract."""

        return {
            "wall_time": {
                "inclusive_training_wall_time_seconds": (
                    None
                    if self._trajectory_start_ns is None or self._trajectory_end_ns is None
                    else (self._trajectory_end_ns - self._trajectory_start_ns) / 1_000_000_000
                ),
            },
            "gpu_time": {
                "completed_step_event_pairs": len([
                    outcome for outcome in self._step_outcomes.values() if outcome == "completed"
                ]),
                "canonical_section_ids": list(CANONICAL_SECTION_IDS),
            },
            "flops": {
                "flops_applicable": flops_summary.get("flops_applicable") is not False,
                "calculated_training_flops": flops_summary.get("training_flops"),
            },
            "sparse_conformance": sparse_conformance,
            "protocol_resources": {
                "applicable": protocol_resources_applicable,
                "direct_resource_artifacts": list(extra_artifacts),
            },
        }

    def _measurement_checks(
        self,
        *,
        public_metrics: Mapping[str, Any],
        product_reasons: Mapping[str, Sequence[str]],
        details: Mapping[str, Mapping[str, Any]],
        quality_errors: Sequence[Mapping[str, Any]] = (),
        cifar_setup_applicable: bool = False,
        cifar_setup_errors: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, dict[str, Any]]:
        """Return independent factual measurement checks for summary.json."""

        if isinstance(quality_errors, (str, bytes)) or not isinstance(quality_errors, Sequence):
            raise RuntimeError("quality errors must be a sequence of mappings")
        required = {"code", "global_step", "field", "expected", "observed", "message"}
        if any(not isinstance(error, Mapping) or set(error) != required for error in quality_errors):
            raise RuntimeError("quality errors must contain all required fields")
        if (isinstance(cifar_setup_errors, (str, bytes)) or not isinstance(cifar_setup_errors, Sequence)
                or any(not isinstance(error, Mapping) or set(error) != required for error in cifar_setup_errors)):
            raise RuntimeError("CIFAR setup errors must contain all required fields")
        reason_map = {
            "quality": (),
            "wall_time": tuple(product_reasons.get("wall_time", ())),
            "gpu_time": tuple(product_reasons.get("gpu_time", ())),
            "flops": tuple(product_reasons.get("flops", ())),
            "memory": tuple(product_reasons.get("memory", ())),
            "resources": tuple(product_reasons.get("protocol_resources", ())) + tuple(
                product_reasons.get("sparse_conformance", ())
            ),
        }
        checks: dict[str, dict[str, Any]] = {}
        for name, reasons in reason_map.items():
            if name == "quality" and quality_errors:
                state = "error"
            elif name == "quality" and not public_metrics:
                state = "not_applicable"
            elif name == "flops" and details.get("flops", {}).get("flops_applicable") is False:
                state = "not_applicable"
            elif (
                name == "resources"
                and details.get("protocol_resources", {}).get("applicable") is not True
                and details.get("sparse_conformance", {}).get("applicable") is not True
                and not cifar_setup_applicable
            ):
                state = "not_applicable"
            elif name == "resources" and cifar_setup_errors:
                state = "error"
            else:
                state = "error" if reasons else "ok"
            checks[name] = {
                "state": state,
                "errors": [dict(error) for error in quality_errors] if name == "quality" else [
                    {
                        "code": reason,
                        "global_step": None,
                        "field": name,
                        "expected": None,
                        "observed": None,
                        "message": reason,
                    }
                    for reason in reasons
                ],
            }
            if name == "flops" and self._flop_measurement_errors:
                checks[name] = {"state": "error", "errors": list(self._flop_measurement_errors)}
            if name == "resources" and cifar_setup_errors:
                checks[name]["errors"].extend(dict(error) for error in cifar_setup_errors)
        return checks

    def _execution_checks(self, value: Any) -> dict[str, Any]:
        """Return factual execution checks without turning them into claims.

        Inputs are optional terminal execution facts supplied through private
        terminal metrics.  Missing facts produce an empty object.  A
        non-mapping value is invalid because execution checks are structured
        evidence owned by the summary.
        """

        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError("execution checks must be a mapping")
        return dict(value)

    def _segment_metric_rows(self, completed_steps: Sequence[int]) -> list[dict[str, Any]]:
        """Reduce recorded warm-up and sparse coordinate counts into segment rows.

        Args:
            completed_steps: Successful global steps in execution order.

        Returns:
            One factual row for each contiguous warm-up or sparse phase.

        Assumptions:
            ``_step_activity`` contains integer coordinate counts for the
            successful steps that are eligible for segment reporting.

        Operations:
            Group adjacent activity rows by their warm-up label and reduce
            counts before deriving the coordinate-weighted ratios.

        Use case:
            Preserve the declared CAT warm-up/sparse boundary in metrics.jsonl.
        """

        cat_config = getattr(self.config, "cat", None)
        if isinstance(cat_config, Mapping):
            cat_enabled = bool(cat_config.get("enabled", False))
        else:
            cat_enabled = bool(getattr(cat_config, "enabled", False))
        if not cat_enabled:
            return []

        groups: list[tuple[bool, list[int]]] = []
        for step in completed_steps:
            activity = self._step_activity.get(step)
            if activity is None:
                continue
            warmup = bool(activity.get("cat_warmup_step", False))
            if not groups or groups[-1][0] != warmup:
                groups.append((warmup, [step]))
            else:
                groups[-1][1].append(step)

        rows: list[dict[str, Any]] = []
        for segment_id, (warmup, steps) in enumerate(groups):
            active_total = 0
            dormant_total = 0
            candidate_total = 0
            selected_candidate_total = 0
            forced_total = 0
            requested_counts: list[int] = []
            complete_activity = True
            complete_candidate = True
            complete_forced = True
            for step in steps:
                activity = self._step_activity[step]
                active = activity.get("realised_active_coordinate_count")
                dormant = activity.get("realised_dormant_coordinate_count")
                candidate = activity.get("realised_candidate_coordinate_count")
                forced = activity.get("realised_forced_coordinate_count")
                if candidate is None:
                    complete_candidate = False
                else:
                    candidate_total += int(candidate)
                if forced is None:
                    complete_forced = False
                else:
                    forced_total += int(forced)
                requested = activity.get("requested_active_count")
                if requested is not None:
                    requested_counts.append(int(requested))
                if active is None or dormant is None:
                    complete_activity = False
                    continue
                active_total += int(active)
                dormant_total += int(dormant)
                selected_candidate_total += int(
                    activity.get("realised_selected_candidate_coordinate_count") or 0
                )
            coordinate_total = active_total + dormant_total
            rows.append(
                {
                    "row_type": "segment",
                    "segment_id": segment_id,
                    "segment_kind": "warmup" if warmup else "sparse",
                    "segment_start_global_step": steps[0],
                    "segment_end_global_step": steps[-1] + 1,
                    "segment_completed_steps": len(steps),
                    "segment_requested_active_count": (
                        requested_counts[0]
                        if requested_counts and len(set(requested_counts)) == 1
                        else None
                    ),
                    "segment_candidate_coordinate_count": candidate_total if complete_candidate else None,
                    "segment_selected_candidate_coordinate_count": selected_candidate_total if complete_activity else None,
                    "segment_forced_active_coordinate_count": forced_total if complete_forced else None,
                    "segment_active_coordinate_count": active_total if complete_activity else None,
                    "segment_dormant_coordinate_count": dormant_total if complete_activity else None,
                    "segment_actual_candidate_a_t": (
                        None
                        if not complete_activity or not complete_candidate or candidate_total == 0
                        else selected_candidate_total / float(candidate_total)
                    ),
                    "segment_functional_a_t": (
                        None
                        if not complete_activity or coordinate_total == 0
                        else active_total / float(coordinate_total)
                    ),
                    "segment_available_for_CAT": (
                        None
                        if not complete_activity or not complete_candidate or coordinate_total == 0
                        else candidate_total / float(coordinate_total)
                    ),
                }
            )
        return rows

    def _selector_metric_rows(self, completed_steps: Sequence[int]) -> Iterator[dict[str, Any]]:
        """Return typed per-step CAT selector facts from saved activity counts."""

        cat_config = getattr(self.config, "cat", None)
        if isinstance(cat_config, Mapping):
            cat_enabled = bool(cat_config.get("enabled", False))
        else:
            cat_enabled = bool(getattr(cat_config, "enabled", False))
        if not cat_enabled:
            return

        for step in completed_steps:
            activity = self._step_activity.get(step)
            if activity is None:
                continue
            active = activity.get("realised_active_coordinate_count")
            dormant = activity.get("realised_dormant_coordinate_count")
            candidate = activity.get("realised_candidate_coordinate_count")
            selected_candidate = activity.get("realised_selected_candidate_coordinate_count")
            if active is None or dormant is None:
                continue
            coordinate_total = int(active) + int(dormant)
            candidate_total = int(candidate or 0)
            selected_total = int(selected_candidate or 0)
            selected_indices = activity.get("flat_indices_selected")
            if isinstance(selected_indices, array):
                selected_indices = list(selected_indices[: int(active)])
            yield {
                "row_type": "step_diagnostic",
                "global_step": int(step),
                "completed_global_step": int(step) + 1,
                "cat_warmup_step": bool(activity.get("cat_warmup_step", False)),
                "requested_active_ratio": activity.get("requested_active_ratio"),
                "requested_active_count": activity.get("requested_active_count"),
                "candidate_coordinate_count": candidate,
                "selected_candidate_coordinate_count": selected_candidate,
                "forced_active_coordinate_count": activity.get(
                    "realised_forced_coordinate_count"
                ),
                "active_coordinate_count": active,
                "dormant_coordinate_count": dormant,
                "actual_candidate_a_t": (
                    None if candidate_total == 0 else selected_total / float(candidate_total)
                ),
                "functional_a_t": (
                    None if coordinate_total == 0 else int(active) / float(coordinate_total)
                ),
                "available_for_CAT": (
                    None if coordinate_total == 0 else candidate_total / float(coordinate_total)
                ),
                "flat_indices_selected": selected_indices,
                "selected_mean_energy_fraction": activity.get(
                    "selected_mean_energy_fraction"
                ),
                "variance_mass_selected": activity.get("variance_mass_selected"),
            }

    def _merged_diagnostic_metric_rows(
        self,
        selector_metric_rows: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Join selector facts into the staged diagnostic row for each completed step."""

        rows = [dict(row) for row in self._diagnostic_metric_rows]
        diagnostic_by_prefix: dict[int, dict[str, Any]] = {}
        for row in rows:
            if row.get("row_type") != "step_diagnostic":
                continue
            prefix = row.get("completed_global_step")
            if type(prefix) is not int:
                continue
            if prefix in diagnostic_by_prefix:
                raise RuntimeError(
                    f"multiple diagnostic rows exist for completed prefix {prefix}"
                )
            diagnostic_by_prefix[prefix] = row

        unmatched: list[dict[str, Any]] = []
        for selector_row in selector_metric_rows:
            prefix = selector_row.get("completed_global_step")
            if type(prefix) is int and prefix in diagnostic_by_prefix:
                target = diagnostic_by_prefix[prefix]
                for key, value in selector_row.items():
                    if value is not None or key not in target:
                        target[key] = value
            else:
                unmatched.append(dict(selector_row))
        return rows + unmatched

    def _write_metrics(
        self,
        public_metrics: Mapping[str, Any],
        terminal_metadata: OrdinaryTerminalMetadata,
        *,
        quality_errors_present: bool,
        flops_applicable: bool,
        flop_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        """Write one terminal quality row from workload evaluation output."""

        completed_steps = [
            step for step, outcome in self._step_outcomes.items() if outcome == "completed"
        ]
        language_metric_rows: list[dict[str, Any]] = []
        if self._language_activity_required():
            for pending in self._language_activity_rows:
                activity = _materialise_language_activity(pending)
                if pending.get("protocol_id") == "moe_wikitext2":
                    language_metric_rows.append(
                        {
                            "row_type": "step_diagnostic",
                            "metric_row_id": len(language_metric_rows),
                            "trajectory_kind": "ordinary_training",
                            "source_config": _source_config_for_metrics(
                                self.config,
                                terminal_metadata.provenance,
                            ),
                            "resolved_toml_sha256": terminal_metadata.provenance[
                                "resolved_toml_sha256"
                            ],
                            **{
                                field: activity[field]
                                for field in (
                                    "global_step",
                                    "active_expert_block_fraction",
                                    "active_expert_route_fraction",
                                    "moe_reroute_fraction",
                                    "moe_load_cv_pre_reroute",
                                    "moe_load_cv_post_reroute",
                                )
                            },
                        }
                    )
        use_case = getattr(self.config, "use_case", None)
        protocol_id = (use_case.get("protocol_id") if isinstance(use_case, Mapping)
                       else getattr(use_case, "protocol_id", None))
        if protocol_id is None and "synthetic_heavy_tail_copula" in str(
                terminal_metadata.provenance.get("source_config", "")):
            protocol_id = "synthetic_heavy_tail_copula"
        selector_metric_rows = list(self._selector_metric_rows(completed_steps))
        diagnostic_metric_rows = self._merged_diagnostic_metric_rows(selector_metric_rows)
        self._diagnostic_metric_rows = diagnostic_metric_rows
        self._prepare_metric_prefix_caches(completed_steps, flop_rows)
        self._ensure_snapshot_metric_rows(protocol_id=protocol_id)
        diagnostic_metric_rows = list(self._diagnostic_metric_rows)
        segment_rows = self._segment_metric_rows(completed_steps)
        terminal_metrics = {
            key: value for key, value in public_metrics.items()
            if not key.startswith("_")
        }
        terminal_step = len(completed_steps)
        snapshot_rows: list[Mapping[str, Any]] = []
        if protocol_id == "heldout_linear_mnist":
            index_path = self.result_dir / "snapshots" / "index.json"
            try:
                with open(_os_path(index_path), encoding="utf-8") as stream:
                    snapshot_index = json.load(stream)
                if isinstance(snapshot_index, Mapping) and isinstance(snapshot_index.get("snapshots"), list):
                    snapshot_rows = [row for row in snapshot_index["snapshots"] if isinstance(row, Mapping)]
            except (OSError, ValueError, TypeError):
                snapshot_rows = []
        terminal_wall_time = (
            max((float(row.get("cumulative_training_wall_time_seconds_at_checkpoint", 0.0))
                 for row in snapshot_rows
                 if row.get("cumulative_training_wall_time_seconds_at_checkpoint") is not None), default=0.0)
            if protocol_id == "heldout_linear_mnist" else
            ((self._trajectory_end_ns - self._trajectory_start_ns) / 1_000_000_000
             if self._trajectory_start_ns is not None and self._trajectory_end_ns is not None else 0.0)
        )
        terminal_metric_protocols = {None, "mnist_linear", "heldout_linear_mnist", "federated_cifar10_resnet18"}
        if ((terminal_metrics or protocol_id in terminal_metric_protocols) and protocol_id in terminal_metric_protocols
                and (
                    not diagnostic_metric_rows
                    or protocol_id is None
                    or quality_errors_present
                    or not any(
                        row.get("cumulative_training_wall_time_seconds_at_checkpoint") is not None
                        for row in diagnostic_metric_rows
                    )
                )
                and not (
                    diagnostic_metric_rows
                    and any(key in public_metrics for key in ("auc", "validation_bce", "ndcg_at_10"))
                )
                ):
            diagnostic_metric_rows.append({
                "row_type": "checkpoint" if protocol_id in {None, "heldout_linear_mnist"} else (
                    "step_diagnostic" if not diagnostic_metric_rows else "terminal"
                ),
                "completed_global_step": terminal_step,
                "cumulative_training_wall_time_seconds_at_checkpoint": terminal_wall_time,
                **terminal_metrics,
            })
        del public_metrics
        for language_row in language_metric_rows:
            append_jsonl(self.result_dir / "metrics.jsonl", language_row)
        metric_row_id = len(language_metric_rows)
        for health in self._estimator_health_rows:
            append_jsonl(
                self.result_dir / "metrics.jsonl",
                {
                    "row_type": "estimator_health",
                    "metric_row_id": metric_row_id,
                    "trajectory_kind": "ordinary_training",
                    "source_config": _source_config_for_metrics(
                        self.config,
                        terminal_metadata.provenance,
                    ),
                    "resolved_toml_sha256": terminal_metadata.provenance[
                        "resolved_toml_sha256"
                    ],
                    **dict(health),
                },
            )
            metric_row_id += 1
        diagnostic_start = metric_row_id
        for metric_row_id, buffered in enumerate(
            diagnostic_metric_rows,
        ):
            append_jsonl(
                self.result_dir / "metrics.jsonl",
                self._checkpoint_row(
                    buffered,
                    terminal_metadata,
                    metric_row_id=diagnostic_start + metric_row_id,
                    flops_applicable=flops_applicable,
                    flop_rows=flop_rows,
                ),
            )
        metric_row_id = diagnostic_start + len(diagnostic_metric_rows)
        for buffered in segment_rows:
            append_jsonl(
                self.result_dir / "metrics.jsonl",
                {
                    "metric_row_id": metric_row_id,
                    "trajectory_kind": "ordinary_training",
                    "source_config": _source_config_for_metrics(
                        self.config,
                        terminal_metadata.provenance,
                    ),
                    "resolved_toml_sha256": terminal_metadata.provenance[
                        "resolved_toml_sha256"
                    ],
                    **buffered,
                },
            )
            metric_row_id += 1
        metrics_path = self.result_dir / "metrics.jsonl"
        if not _path_is_file(metrics_path):
            with open(_os_path(metrics_path), "x", encoding="utf-8"):
                pass

    def _ensure_snapshot_metric_rows(self, *, protocol_id: str | None = None) -> None:
        """Attach retained snapshot identity to checkpoint metrics.

        Existing evaluator rows keep their quality values. Snapshots without an
        evaluator row receive an identity row at the same completed step. Validate
        index structure before removing metrics for snapshots no longer retained.
        """

        if protocol_id is None:
            use_case = getattr(self.config, "use_case", None)
            protocol_id = (use_case.get("protocol_id") if isinstance(use_case, Mapping)
                           else getattr(use_case, "protocol_id", None))
        if (
            protocol_id == "heldout_linear_mnist"
            and getattr(getattr(self.config, "training", None), "snapshot_role", None)
            == "heldout_gradient_producer"
        ):
            return
        if protocol_id in {
            "bert_glue_full", "bert_glue_houlsby_peft", "other_protocol", None,
        }:
            return

        index_path = self.result_dir / "snapshots" / "index.json"
        if not _path_is_file(index_path):
            return
        with open(_os_path(index_path), encoding="utf-8") as stream:
            index = json.load(stream)
        snapshots = index.get("snapshots") if isinstance(index, Mapping) else None
        if not isinstance(snapshots, list):
            raise RuntimeError("snapshot index must contain a snapshots list")
        if any(not isinstance(snapshot, Mapping) for snapshot in snapshots):
            raise RuntimeError("snapshot index contains a non-object row")
        heldout_index = False
        if not heldout_index and protocol_id != "synthetic_heavy_tail_copula":
            snapshots = [
                snapshot for snapshot in snapshots
                if "checkpoint" in str(snapshot.get("evaluation_role", "")).lower()
            ]
        if not snapshots:
            return
        for snapshot in snapshots:
            checkpoint_id = snapshot.get("checkpoint_id")
            completed_step = snapshot.get("completed_global_step", snapshot.get("step"))
            if not isinstance(checkpoint_id, str) or not checkpoint_id:
                raise RuntimeError("snapshot index row lacks checkpoint_id")
            if type(completed_step) is not int or completed_step < 0:
                raise RuntimeError("snapshot index prefix must be a nonnegative integer")
        retained_ids = {
            snapshot["checkpoint_id"]
            for snapshot in snapshots
        }
        if len(retained_ids) != len(snapshots):
            raise RuntimeError("snapshot index contains duplicate checkpoint IDs")
        retained_steps = {
            snapshot.get("completed_global_step", snapshot.get("step"))
            for snapshot in snapshots
        }
        if len(retained_steps) != len(snapshots):
            raise RuntimeError("snapshot index contains duplicate checkpoint prefixes")
        self._diagnostic_metric_rows = [
            row
            for row in self._diagnostic_metric_rows
            if row.get("row_type") != "checkpoint"
            or str(row.get("checkpoint_id")) in retained_ids
            or (row.get("checkpoint_id") is None
                and row.get("completed_global_step") in retained_steps)
        ]
        existing = {
            str(row["checkpoint_id"])
            for row in self._diagnostic_metric_rows
            if row.get("row_type") == "checkpoint" and "checkpoint_id" in row
        }
        existing_by_id = {
            str(row["checkpoint_id"]): row
            for row in self._diagnostic_metric_rows
            if row.get("row_type") == "checkpoint" and "checkpoint_id" in row
        }
        existing_by_step = {
            int(row["completed_global_step"]): row
            for row in self._diagnostic_metric_rows
            if type(row.get("completed_global_step")) is int
        }
        for snapshot in snapshots:
            checkpoint_id = snapshot["checkpoint_id"]
            completed_global_step = (
                snapshot["completed_global_step"]
                if "completed_global_step" in snapshot
                else snapshot["step"]
            )
            identity = {
                "row_type": "checkpoint",
                "completed_global_step": completed_global_step,
                "checkpoint_id": checkpoint_id,
                "path": str(snapshot["path"]),
                "sha256": str(snapshot["sha256"]),
                "cumulative_training_wall_time_seconds_at_checkpoint": float(
                    snapshot["cumulative_training_wall_time_seconds_at_checkpoint"]
                ),
                "checkpoint_artifact_completion_elapsed_seconds": float(
                    snapshot["checkpoint_artifact_completion_elapsed_seconds"]
                ),
            }
            if checkpoint_id in existing:
                existing_by_id[checkpoint_id].update(identity)
                continue
            existing_row = existing_by_step.get(completed_global_step)
            if existing_row is None:
                self._diagnostic_metric_rows.append(identity)
                existing_by_step[completed_global_step] = identity
            else:
                existing_row.update(identity)
            existing.add(checkpoint_id)
            existing_by_id[checkpoint_id] = identity

    def _checkpoint_row(
        self,
        row: Mapping[str, Any],
        terminal_metadata: OrdinaryTerminalMetadata,
        *,
        metric_row_id: int,
        flops_applicable: bool,
        flop_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Complete one buffered checkpoint row with same-prefix resources."""

        completed_step = int(row["completed_global_step"])
        completed_indices = [
            step for step, outcome in self._step_outcomes.items()
            if outcome == "completed" and step < completed_step
        ]
        output = {
            "row_type": "checkpoint",
            "metric_row_id": metric_row_id,
            "trajectory_kind": "ordinary_training",
            "source_config": _source_config_for_metrics(self.config, terminal_metadata.provenance),
            "resolved_toml_sha256": terminal_metadata.provenance["resolved_toml_sha256"],
            **dict(row),
            "cumulative_training_gpu_time_ms_at_checkpoint": self._gpu_prefix(completed_indices),
            "cumulative_functional_a_t_at_checkpoint": self._cumulative_functional_ratio(
                completed_indices
            ),
        }
        use_case = getattr(self.config, "use_case", None)
        protocol_id = (use_case.get("protocol_id") if isinstance(use_case, Mapping)
                       else getattr(use_case, "protocol_id", None))
        is_heavy_tail = (protocol_id == "synthetic_heavy_tail_copula"
                         or "synthetic_heavy_tail_copula" in str(terminal_metadata.provenance.get("source_config", "")))
        if is_heavy_tail:
            output["cumulative_functional_a_t_at_checkpoint"] = None
        if protocol_id == "cifar10_kd" and not self._cat_enabled():
            output["cumulative_functional_a_t_at_checkpoint"] = None
        if is_heavy_tail:
            output["cumulative_training_gpu_time_ms_at_checkpoint"] = None
        output["row_type"] = str(row.get("row_type", "checkpoint"))
        wall_time = output.get("cumulative_training_wall_time_seconds_at_checkpoint")
        if output["row_type"] == "step_diagnostic" and wall_time is None:
            return output
        if wall_time is None:
            raise RuntimeError("checkpoint row lacks trajectory-prefix wall time")
        output["cumulative_training_wall_time_seconds_at_checkpoint"] = float(wall_time)
        if flops_applicable:
            output["cumulative_training_flops_at_checkpoint"] = self._flop_prefix_or_none(
                completed_indices,
                flop_rows=flop_rows,
            )
        return output

    def _gpu_prefix(self, completed_indices: Sequence[int]) -> float | None:
        """Return stored GPU milliseconds for one completed step prefix."""

        if completed_indices:
            boundary = max(completed_indices) + 1
            if list(completed_indices) == list(range(boundary)):
                cached = getattr(self, "_metric_gpu_prefixes", None)
                if isinstance(cached, Mapping) and boundary in cached:
                    return cached[boundary]

        rows, _, _, reasons = self._gpu_rows(completed_indices)
        unavailable_reasons = {
            "unflushed_gpu_time",
            "gpu_time_not_finite",
            "gpu_time_negative",
        }
        temporal_facts_deferred = any(
            error.get("code") == "missing_temporal_flop_facts"
            for error in getattr(self, "_flop_measurement_errors", ())
        )
        diagnostic = getattr(self, "config", None)
        diagnostic = getattr(diagnostic, "diagnostic", None)
        if isinstance(diagnostic, Mapping):
            diagnostic_kind = diagnostic.get("kind")
        else:
            diagnostic_kind = getattr(diagnostic, "kind", None)
        temporal_fill_fixture = diagnostic_kind == "linear_mnist_temporal_fill"
        if ((any(reason in unavailable_reasons for reason in reasons)
             or ("section_sum_reconciliation_failed" in reasons
                 and not temporal_facts_deferred
                 and not temporal_fill_fixture))
                ) and completed_indices:
            return None
        return sum(float(row["step_gpu_ms"]) for row in rows)

    def _flop_prefix_or_none(
        self,
        completed_indices: Sequence[int],
        *,
        flop_rows: Sequence[Mapping[str, Any]],
    ) -> int | None:
        """Return the exact calculated FLOP prefix or explicit missing data."""

        if completed_indices:
            boundary = max(completed_indices) + 1
            if list(completed_indices) == list(range(boundary)):
                cached = getattr(self, "_metric_flop_prefixes", None)
                if isinstance(cached, Mapping) and boundary in cached:
                    return cached[boundary]

        if not flop_rows:
            return None
        rows = {int(row["global_step"]): row["step_flops"] for row in flop_rows}
        original_rows = {
            int(row["global_step"]): row["step_flops"]
            for row in self._calculated_flop_rows
        }
        for step, value in original_rows.items():
            if step not in rows or rows[step] is None:
                rows[step] = value
        if any(step not in rows or rows[step] is None for step in completed_indices):
            return None
        try:
            return checked_int64(sum(rows[step] for step in completed_indices), "training_flops")
        except FlopCountError:
            return None

    def _cumulative_functional_ratio(self, steps: Sequence[int] | None = None) -> float | None:
        """Return summed active coordinates divided by summed trainable coordinates."""

        if steps:
            boundary = max(steps) + 1
            if list(steps) == list(range(boundary)):
                cached = getattr(self, "_metric_activity_prefixes", None)
                if isinstance(cached, Mapping) and boundary in cached:
                    return cached[boundary]

        selected = (
            list(steps)
            if steps is not None
            else [step for step, outcome in self._step_outcomes.items() if outcome == "completed"]
        )
        active_total = 0
        coordinate_total = 0
        for step in selected:
            activity = self._step_activity.get(step)
            if activity is None:
                return None
            active = activity.get("realised_active_coordinate_count")
            dormant = activity.get("realised_dormant_coordinate_count")
            if active is None or dormant is None:
                return None
            active_total += int(active)
            coordinate_total += int(active) + int(dormant)
        if coordinate_total == 0:
            return None
        return active_total / float(coordinate_total)

    def _prepare_metric_prefix_caches(
        self,
        completed_steps: Sequence[int],
        flop_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        """Prepare linear-time prefix facts used by terminal metric rows."""

        gpu_prefixes: dict[int, float | None] = {0: 0.0}
        gpu_total = 0.0
        gpu_valid = True
        activity_prefixes: dict[int, float | None] = {0: None}
        active_total = 0
        coordinate_total = 0
        activity_valid = True
        flop_prefixes: dict[int, int | None] = {0: 0}
        flop_total = 0
        flop_valid = True
        flop_by_step = {
            int(row["global_step"]): row.get("step_flops")
            for row in flop_rows
        }
        for row in self._calculated_flop_rows:
            flop_by_step.setdefault(int(row["global_step"]), row.get("step_flops"))
        for step in completed_steps:
            gpu_row = self._flushed_step_rows.get(step)
            value = None if gpu_row is None else gpu_row.get("step_gpu_ms")
            section_values = () if gpu_row is None else gpu_row.get("section_gpu_ms", {}).values()
            invalid_section = any(
                not isinstance(section_value, (int, float))
                or not math.isfinite(float(section_value))
                or float(section_value) < 0
                for section_value in section_values
            )
            if (not isinstance(value, (int, float)) or not math.isfinite(float(value))
                    or float(value) < 0 or invalid_section
                    or (gpu_row is not None and not gpu_row.get("section_sum_reconciles", False))):
                gpu_valid = False
            elif gpu_valid:
                gpu_total += float(value)
            gpu_prefixes[step + 1] = gpu_total if gpu_valid else None

            activity = self._step_activity.get(step)
            active = None if activity is None else activity.get("realised_active_coordinate_count")
            dormant = None if activity is None else activity.get("realised_dormant_coordinate_count")
            if not isinstance(active, int) or not isinstance(dormant, int):
                activity_valid = False
            elif activity_valid:
                active_total += active
                coordinate_total += active + dormant
            activity_prefixes[step + 1] = (
                active_total / float(coordinate_total)
                if activity_valid and coordinate_total else None
            )

            value = flop_by_step.get(step)
            if not isinstance(value, int) or value < 0:
                flop_valid = False
            elif flop_valid:
                try:
                    flop_total = checked_int64(flop_total + value, "training_flops")
                except FlopCountError:
                    flop_valid = False
            flop_prefixes[step + 1] = flop_total if flop_valid else None
        self._metric_gpu_prefixes = gpu_prefixes
        self._metric_activity_prefixes = activity_prefixes
        self._metric_flop_prefixes = flop_prefixes

    def _trajectory_activity_summary(self, completed_steps: Sequence[int]) -> dict[str, float | None]:
        """Return spec v1.8 complete-trajectory coordinate activity reductions."""

        active_total = 0
        dormant_total = 0
        selected_candidate_total = 0
        candidate_total = 0
        forced_total = 0
        requested_total = 0
        requested_steps = 0
        aggregate_available_total = 0
        aggregate_selected_total = 0
        aggregate_coordinate_cost_total = 0
        aggregate_steps = 0
        included_steps = 0
        for step in completed_steps:
            activity = self._step_activity.get(step)
            if activity is None:
                continue
            active = activity.get("realised_active_coordinate_count")
            dormant = activity.get("realised_dormant_coordinate_count")
            selected_candidate = activity.get("realised_selected_candidate_coordinate_count")
            candidate = activity.get("realised_candidate_coordinate_count")
            forced = activity.get("realised_forced_coordinate_count")
            requested = activity.get("requested_active_count")
            if active is None or dormant is None:
                continue
            active_total += int(active)
            dormant_total += int(dormant)
            selected_candidate_total += int(selected_candidate or 0)
            candidate_total += int(candidate or 0)
            forced_total += int(forced or 0)
            if requested is not None:
                requested_total += int(requested)
                requested_steps += 1
            aggregate_selected = activity.get("aggregate_count_selected")
            if aggregate_selected is not None:
                aggregate_available_total += int(activity.get("aggregate_count_available", 0) or 0)
                aggregate_selected_total += int(aggregate_selected)
                aggregate_coordinate_cost_total += int(
                    activity.get("aggregate_coordinate_cost_selected", 0) or 0
                )
                aggregate_steps += 1
            included_steps += 1
        coordinate_total = active_total + dormant_total
        complete_activity = included_steps == len(completed_steps)
        summary = {
            "trajectory_functional_a_t": (
                None if not complete_activity or coordinate_total == 0 else active_total / float(coordinate_total)
            ),
            "trajectory_actual_candidate_a_t": (
                None if not complete_activity or candidate_total == 0 else selected_candidate_total / float(candidate_total)
            ),
            "trajectory_available_for_CAT": (
                None if not complete_activity or coordinate_total == 0 else candidate_total / float(coordinate_total)
            ),
            "trajectory_forced_active_fraction": (
                None if not complete_activity or coordinate_total == 0 else forced_total / float(coordinate_total)
            ),
            "trajectory_active_coordinate_count_mean": (
                None if not complete_activity or included_steps == 0 else active_total / float(included_steps)
            ),
            "trajectory_requested_active_count_mean": (
                None if requested_steps == 0 else requested_total / float(requested_steps)
            ),
        }
        if aggregate_steps:
            summary.update(
                {
                    "trajectory_aggregate_count_available_mean": (
                        aggregate_available_total / float(aggregate_steps)
                    ),
                    "trajectory_aggregate_count_selected_mean": (
                        aggregate_selected_total / float(aggregate_steps)
                    ),
                    "trajectory_aggregate_coordinate_cost_selected_mean": (
                        aggregate_coordinate_cost_total / float(aggregate_steps)
                    ),
                }
            )
        return summary

    def _write_optional_resource_summaries(self, private: Mapping[str, Any]) -> list[str]:
        """Write direct resource summaries already supplied by workloads."""

        extra_artifacts: list[str] = []
        resources = (
            ("_quantum_shots_summary", "shots/summary.json"),
            ("_embedding_bytes_summary", "embedding_bytes/summary.json"),
            ("_federated_bytes_summary", "federated_bytes/summary.json"),
        )
        for key, relative in resources:
            value = private.get(key)
            if value is not None:
                write_json_atomic(self.result_dir / relative, value)
                extra_artifacts.append(relative)
        rows = private.get("_embedding_step_byte_rows")
        if rows:
            for row in rows:
                append_jsonl(self.result_dir / "embedding_bytes/step_bytes.jsonl", row)
            extra_artifacts.append("embedding_bytes/step_bytes.jsonl")
        return extra_artifacts


    def _language_activity_required(self) -> bool:
        """Return true for ordinary language protocols that require activity files."""

        return bool(self.language_activity_required)

    def _learned_estimator_required(self) -> bool:
        """Return true when config requires learned estimator root evidence.

        Args:
            None.

        Returns:
            True only for CAT configs with an applicable learned estimator name.

        Assumptions:
            Config shape follows the resolved experiment CAT table.

        Operations:
            Reads the resolved CAT estimator record when CAT is present.

        Use case:
            Finalisation requires learned roots from config applicability.
        """

        cat_config = getattr(self.config, "cat", None)
        if cat_config is None:
            return False
        estimator_config = getattr(cat_config, "estimator", None)
        if not isinstance(estimator_config, Mapping):
            return False
        return learned_estimator_evidence_applicable(estimator_config.get("name"))

    def _additional_artifact_paths(self, private: Mapping[str, Any]) -> tuple[str, ...]:
        """Validate workload-supplied ordinary artifact paths.

        Inputs are private terminal metrics. `_additional_artifacts` may contain
        relative result-root file paths already written by the workload. The
        method rejects paths that cannot be safely hashed by finalization.
        """

        raw = private.get("_additional_artifacts")
        if raw is None:
            return ()
        if isinstance(raw, str) or not isinstance(raw, Sequence):
            raise TypeError("_additional_artifacts must be a sequence of relative file paths")
        forbidden = {"status.json", "artifact_hashes.json"}
        paths: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, str):
                raise TypeError("_additional_artifacts entries must be strings")
            if not item.strip():
                raise ValueError("_additional_artifacts entries must be non-empty paths")
            path = Path(item)
            relative = path.as_posix()
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"_additional_artifacts path must be result-relative: {item}")
            if relative in forbidden:
                raise ValueError(f"_additional_artifacts cannot include {relative}")
            if relative in seen:
                raise ValueError(f"duplicate _additional_artifacts path: {relative}")
            target = self.result_dir / path
            if target.is_dir():
                raise ValueError(f"_additional_artifacts path must be a file: {relative}")
            if not target.is_file():
                raise FileNotFoundError(relative)
            seen.add(relative)
            paths.append(relative)
        return tuple(paths)

    def _runtime_state_digest(self, runtime: Any | None) -> str | None:
        """Return an optional snapshot-time CAT runtime digest."""

        if runtime is None:
            return None
        digest = getattr(runtime, "active_schedule_digest", None)
        if not callable(digest):
            return None
        value = digest()
        return str(value) if value is not None else None

    def _snapshot_provenance_updates(self) -> dict[str, Any]:
        """Return final held-out snapshot index provenance when present."""

        if "snapshots/index.json" not in self._snapshot_artifact_paths:
            return {}
        index_path = self.result_dir / "snapshots" / "index.json"
        if not _path_is_file(index_path):
            raise ExistingResultError("required snapshot index is missing")
        payload = {
            "path": "snapshots/index.json",
            "sha256": sha256_file(index_path),
        }
        try:
            import json

            with open(_os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ExistingResultError("required snapshot index is unreadable") from exc
        if not isinstance(index, Mapping):
            raise ExistingResultError("required snapshot index must be an object")
        if "snapshots" not in index:
            raise ExistingResultError("required snapshot index is missing snapshots")
        snapshots = index["snapshots"]
        if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Sequence):
            raise ExistingResultError("required snapshot index snapshots must be an array")
        if any(not isinstance(row, Mapping) for row in snapshots):
            raise ExistingResultError("required snapshot index rows must be objects")
        for row in snapshots:
            identity_field = "step" if "step" in row else "completed_global_step"
            if (
                identity_field not in row
                or type(row[identity_field]) is not int
                or row[identity_field] < 0
                or ("epoch" not in row and "snapshot_epoch" not in row)
            ):
                raise ExistingResultError(
                    "required snapshot index rows need an exact step identity"
                )
        payload["snapshot_count"] = len(snapshots)
        payload["snapshot_epochs"] = [
            int(row["epoch"] if "epoch" in row else row["snapshot_epoch"])
            for row in snapshots
        ]
        return {"heldout_snapshot_index": payload}

    def _distribution(self, values: Sequence[float]) -> dict[str, Any]:
        """Return stable summary statistics for GPU time values."""

        return {
            "count": len(values),
            "total": sum(values),
            "median": median(values) if values else None,
            "q05": _quantile(values, 0.05),
            "q25": _quantile(values, 0.25),
            "q75": _quantile(values, 0.75),
            "q95": _quantile(values, 0.95),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }

    def _cuda_peak_memory_summary(self) -> dict[str, int | None]:
        """Return CUDA allocator peaks observed since trajectory start.

        Inputs:
            None.
        Outputs:
            Peak allocated and reserved byte counts, or None for injected test
            backends that do not expose torch CUDA counters.
        Assumptions:
            Real ordinary training has already required CUDA event timing.
        Operations:
            Reads torch CUDA peak counters after the final stream join.
        Use case:
            Ordinary summaries expose device memory evidence for analysis.
        """

        try:
            import torch

            allocated = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
        except (ImportError, RuntimeError):
            self._cuda_peak_memory_error = "cuda_peak_memory_unavailable"
            return {
                "peak_cuda_allocated_bytes": None,
                "peak_cuda_reserved_bytes": None,
                "update_stream_resident_bytes": self._update_stream_resident_bytes,
                "update_stream_peak_resident_bytes": self._update_stream_peak_resident_bytes,
            }
        return {
            "peak_cuda_allocated_bytes": int(allocated),
            "peak_cuda_reserved_bytes": int(reserved),
            "update_stream_resident_bytes": self._update_stream_resident_bytes,
            "update_stream_peak_resident_bytes": self._update_stream_peak_resident_bytes,
        }

    def _prefixed_distribution(
        self,
        prefix: str,
        values: Sequence[float],
    ) -> dict[str, float | int | None]:
        """Return the exact flat estimator timing metric fields."""

        distribution = self._distribution(values)
        return {
            f"{prefix}_count": int(distribution["count"]),
            f"{prefix}_total": float(distribution["total"]),
            f"{prefix}_median": distribution["median"],
            f"{prefix}_q05": distribution["q05"],
            f"{prefix}_q25": distribution["q25"],
            f"{prefix}_q75": distribution["q75"],
            f"{prefix}_q95": distribution["q95"],
            f"{prefix}_min": distribution["min"],
            f"{prefix}_max": distribution["max"],
        }

    def _begin_estimate_event(self, step: int) -> None:
        """Record the estimate start event for a preallocated slot."""

        if step in self._active_estimates:
            raise RuntimeError(f"estimate event already active: {step}")
        if self._estimate_events:
            self._record(self._estimate_events[self._slot_for_step(step)][0])
        self._active_estimates.add(step)

    def record_estimate_operation_succeeded(self, step: int) -> None:
        """Count one runtime estimate call that returned normally.

        Args:
            step: Zero-based optimiser step for the current estimate call.

        Returns:
            None.
        """

        self._require_unsealed_diagnostic()
        if step not in self._active_estimates:
            raise RuntimeError(f"estimate operation was not active: {step}")
        self._successful_estimate_steps.add(step)

    def _end_estimate_event(self, step: int, *, outcome: Outcome) -> None:
        """Close one estimate event slot and retain its outcome."""

        if step not in self._active_estimates:
            raise RuntimeError(f"estimate event was not active: {step}")
        if outcome == "completed" and step not in self._successful_estimate_steps:
            self._successful_estimate_steps.add(step)
        if self._estimate_events:
            self._record(self._estimate_events[self._slot_for_step(step)][1])
        self._active_estimates.remove(step)
        self._estimate_outcomes[step] = outcome

    def _begin_observe_event(self, step: int) -> None:
        """Record the observe start event for a preallocated slot."""

        if step in self._active_observes:
            raise RuntimeError(f"observe event already active: {step}")
        if self._observe_events:
            self._record(self._observe_events[self._slot_for_step(step)][0])
        self._active_observes.add(step)

    def record_observe_operation_succeeded(self, step: int) -> None:
        """Count one runtime observe call that returned normally.

        Args:
            step: Zero-based optimiser step for the current observe call.

        Returns:
            None.
        """

        self._require_unsealed_diagnostic()
        if step not in self._active_observes:
            raise RuntimeError(f"observe operation was not active: {step}")
        self._successful_observe_steps.add(step)

    def _end_observe_event(self, step: int, *, outcome: Outcome) -> None:
        """Close one observe event slot and retain its outcome."""

        if step not in self._active_observes:
            raise RuntimeError(f"observe event was not active: {step}")
        if outcome == "completed" and step not in self._successful_observe_steps:
            self._successful_observe_steps.add(step)
        if self._observe_events:
            self._record(self._observe_events[self._slot_for_step(step)][1])
        self._active_observes.remove(step)
        self._observe_outcomes[step] = outcome

    def _assign_slot(self, step: int) -> int:
        """Assign one reusable event slot to a global step.

        Args:
            step: Zero-based global optimiser step.

        Returns:
            Preallocated event slot for this step.

        Assumptions:
            A slot may be reused only after prefix flushing has copied its
            elapsed values into global-step rows.

        Operations:
            Maps ``step % event_capacity`` and rejects a live prior owner.

        Use case:
            Ordinary runs can keep event storage bounded by checkpoint gaps.
        """

        if step < 0:
            raise RuntimeError(f"ordinary event ring requires nonnegative global step: {step}")
        if step in self._step_slots or step in self._step_outcomes:
            raise RuntimeError(f"ordinary event ring duplicate global step: {step}")
        slot = int(step) % int(self.event_capacity)
        prior = self._slot_steps.get(slot)
        if prior is not None:
            raise RuntimeError(
                f"ordinary event ring slot {slot} still holds unflushed step {prior} "
                f"with capacity {self.event_capacity}"
            )
        self._step_slots[int(step)] = slot
        self._slot_steps[slot] = int(step)
        return slot

    def _slot_for_step(self, step: int) -> int:
        """Return the active event slot for one global step."""

        try:
            return self._step_slots[int(step)]
        except KeyError as exc:
            raise RuntimeError(f"ordinary event ring has no slot for step {step}") from exc

    def _flush_completed_prefix(self, completed_global_step: int, *, synchronize: bool) -> None:
        """Store completed prefix timing rows and free their event slots.

        Args:
            completed_global_step: Exclusive global-step boundary.
            synchronize: True when this call owns the allowed stream join.

        Returns:
            None.

        Assumptions:
            The caller invokes this only at checkpoint or final boundaries.

        Operations:
            Reads elapsed values for completed unflushed steps and stores them
            by global step before the backing event slots can be reused.

        Use case:
            Prefix metrics and final rows keep global step as evidence identity.
        """

        completed_global_step = int(completed_global_step)
        if completed_global_step <= self._last_flushed_completed_step:
            raise RuntimeError("ordinary event ring prefix flush must move forward")
        if synchronize:
            self._synchronize()
        if self.execution_report_reader is not None:
            confirmed = self._read_confirmed_completed_step()
            if confirmed < self._last_flushed_completed_step:
                raise RuntimeError("confirmed prefix moved backwards during flush")
            if confirmed < completed_global_step:
                if confirmed > self._last_flushed_completed_step:
                    self._flush_completed_prefix(confirmed, synchronize=False)
                raise RuntimeError(
                    f"requested prefix {completed_global_step} exceeds confirmed prefix {confirmed}"
                )
        expected_steps = list(range(self._last_flushed_completed_step, completed_global_step))
        missing = [
            step
            for step in expected_steps
            if self._step_outcomes.get(step) != "completed"
        ]
        if missing:
            raise RuntimeError(
                f"ordinary event ring prefix flush has incomplete step(s): {missing}"
            )
        missing_work = [step for step in expected_steps if step not in self._pending_completed_work]
        if missing_work:
            raise RuntimeError(f"ordinary event ring prefix lacks completed work for step(s): {missing_work}")
        self._check_route_statuses(completed_global_step)
        if synchronize:
            self._confirm_generated_dense()
        self._materialize_completed_steps(expected_steps)
        self._publish_confirmed_step_rows(completed_global_step)
        self._last_flushed_completed_step = completed_global_step

    def _materialize_completed_steps(self, expected_steps: Sequence[int]) -> None:
        """Retain joined step facts before releasing their event slots."""
        if self._device_step_activity:
            self._materialize_device_step_activity(expected_steps)
        if self._cat_enabled():
            for step in expected_steps:
                if step not in self._step_activity:
                    self._step_activity[step] = self._missing_activity_row(None, step=step)
        self._materialize_deferred_selected_energy_rows(expected_steps)
        for index, row in enumerate(self._language_activity_rows):
            if row.get("global_step") in expected_steps and "materialised_activity" not in row:
                row = dict(row)
                activity = self._step_activity.get(row["global_step"], {})
                selected = activity.get("aggregate_ids_selected")
                if selected is not None:
                    selected_ids = frozenset(selected)
                    row["selected_unit_mask"] = tuple(float(unit_id in selected_ids) for unit_id in row["unit_ids"])
                self._language_activity_rows[index] = {
                    "global_step": row["global_step"],
                    "protocol_id": row["protocol_id"],
                    "materialised_activity": _materialise_language_activity(row),
                }
        for step in expected_steps:
            fact_steps = getattr(self, "_lre_observe_fact_steps", None)
            if fact_steps is None or step in fact_steps:
                try:
                    self._materialize_lre_observe_facts([step])
                except LowRankFlopFactError as error:
                    from experiments.workloads.mnist import MNISTConvNet, _vision_image_flop_provider

                    deferred = next((item for item in self._deferred_calculated_step_flops
                                     if item.step == step), None)
                    provider = None if deferred is None else deferred.step_flops_provider
                    if provider is None:
                        provider = getattr(self, "step_flops_provider", None)
                    if provider is None:
                        provider = getattr(self.workload, "step_flops", None)
                    binding = getattr(provider, "keywords", {})
                    cat = getattr(binding.get("config"), "cat", None)
                    is_vision_closure = (getattr(provider, "func", None) is _vision_image_flop_provider
                        and isinstance(binding.get("model"), MNISTConvNet)
                        and getattr(cat, "closure", None) == "parameter"
                        and getattr(cat, "selector", {}).get("unit") == "conv_out_channel")
                    if is_vision_closure:
                        activity = self._step_activity[step]
                        if not hasattr(self, "_lre_observe_errors_by_step"):
                            self._lre_observe_errors_by_step = {}
                            self._lre_query_errors_by_step = {}
                            self._lre_query_required_by_step = {}
                        query_required = self._lre_query_rank_by_step.get(step) != 0
                        self._lre_query_required_by_step[step] = query_required
                        if activity["realised_active_coordinate_count"] != 0 and step not in self._lre_observe_facts_by_step:
                            self._lre_observe_errors_by_step[step] = str(error)
                        if (activity["realised_dormant_coordinate_count"] != 0 and query_required
                                and step not in self._lre_query_facts_by_step):
                            self._lre_query_errors_by_step[step] = str(error)
                    else:
                        self._record_flop_measurement_failure(step, error)
                        self._deferred_calculated_step_flops = [
                            item for item in self._deferred_calculated_step_flops if item.step != step
                        ]
                    self._lre_observe_fact_steps.discard(step)
                    self._lre_observe_fact_slots.pop(step, None)
                    self._lre_query_rank_by_step.pop(step, None)
            self._materialize_deferred_calculated_step_flops([step])
        for step in expected_steps:
            self._store_flushed_step(step)
            examples, tokens = self._pending_completed_work.pop(step)
            self._completed_examples += examples
            self._completed_tokens += tokens
            getattr(self, "_temporal_fact_slots", {}).pop(step, None)
            getattr(self, "_selected_index_slots", {}).pop(step, None)
            slot = self._step_slots.pop(step)
            self._slot_steps.pop(slot, None)
            getattr(self, "_optimiser_fact_presence", {}).pop(slot, None)
            if self._step_recorder is not None:
                self._step_recorder.release_slot(slot)

    def _check_route_statuses(self, completed_global_step: int) -> None:
        """Check staged route failures after the caller's stream join."""

        if self._native_dense_report_bound:
            self._read_confirmed_completed_step()
        route_failure = None
        for row in self._language_activity_rows:
            step = row.get("global_step")
            status = row.get("routing_status")
            if status is None or step is None or step >= completed_global_step:
                continue
            for layer, value in enumerate(status):
                code = int(value.item())
                if code:
                    route_failure = MoERouteFailure(step, layer, code)
                    break
            if route_failure is not None:
                break
        if self.execution_report_reader is not None:
            report = self.execution_report_reader()
            failure_step = report.get("first_failed_step", -1)
            runtime_error = report.get("runtime_error")
            estimator_error = report.get("estimator_error")
            report_completed = report.get("completed_global_step")
            if self._execution_report_inclusive and not self._native_dense_report_bound:
                report_completed = int(report_completed) + 1
            if type(failure_step) is not int or failure_step < -1:
                raise RuntimeError("CAT runtime report first_failed_step must be an integer >= -1")
            failed = failure_step >= 0 or runtime_error is not None or estimator_error is not None
            proven_guard = (
                self._student_post_commit_guard_prefix is not None
                and completed_global_step <= self._student_post_commit_guard_prefix
                and report_completed == self._student_post_commit_guard_prefix
                and failure_step == -1 and runtime_error == 8 and estimator_error is None
            )
            in_prefix = (failure_step < 0 or failure_step < completed_global_step) and not proven_guard
            route_first = route_failure is not None and (
                not failed or (failure_step >= 0 and route_failure.confirmed_prefix < failure_step)
                or (route_failure.confirmed_prefix == failure_step
                    and runtime_error == code and estimator_error is None)
            )
            if failed and in_prefix and not route_first:
                raise RuntimeError(
                    f"CAT trajectory failed at step {failure_step} "
                    f"(runtime_error={runtime_error}, estimator_error={estimator_error})"
                )
        if route_failure is not None:
            self._route_failure = route_failure
            if route_failure.confirmed_prefix > self._last_flushed_completed_step:
                self._flush_completed_prefix(route_failure.confirmed_prefix, synchronize=False)
            raise route_failure

    def _store_flushed_step(self, step: int) -> None:
        """Store immutable GPU elapsed rows for one completed global step."""

        slot = self._slot_for_step(step)
        if self._train_loss_present.get(step, False):
            import torch

            if not bool(torch.isfinite(self._train_loss_values[slot]).item()):
                raise RuntimeError("train_loss must be finite")
        boundaries = self._boundary_events[slot]
        recorder_boundaries = self._step_recorder is not None and len(boundaries) >= 22
        timing_boundaries = (
            [boundaries[0], *(boundaries[index] for index in range(2, 22, 2))]
            if recorder_boundaries else boundaries
        )
        step_end_index = len(CANONICAL_SECTION_IDS)
        step_ms = self._elapsed(timing_boundaries[0], timing_boundaries[step_end_index])
        values: dict[str, float] = {}
        section_rows: list[dict[str, Any]] = []
        for ordinal, section in enumerate(CANONICAL_SECTION_IDS):
            value = (
                self._elapsed(timing_boundaries[ordinal], timing_boundaries[ordinal + 1])
                if self._section_outcomes.get((step, section)) == "completed"
                else float("nan")
            )
            values[section] = value
            section_rows.append(
                {
                    "global_step": step,
                    "event_slot": slot,
                    "section_ordinal": ordinal,
                    "section_id": section,
                    "section_gpu_ms": value,
                }
            )
        section_sum = sum(values.values())
        tolerance = max(0.005, 0.01 * step_ms)
        reconciles = (
            math.isfinite(section_sum)
            and abs(step_ms - section_sum) <= tolerance
        )
        self._flushed_step_rows[step] = {
            "global_step": step,
            "event_slot": slot,
            "step_gpu_ms": step_ms,
            "section_gpu_ms": values,
            "section_sum_gpu_ms": section_sum,
            "section_sum_reconciles": reconciles,
            "event_query_boundary_id": 20 if recorder_boundaries else step_end_index,
        }
        self._flushed_section_rows[step] = section_rows
        if self._estimate_outcomes.get(step) == "completed":
            estimate_events = (
                self._estimate_events[slot]
                if self._estimate_events
                else (
                    boundaries[(1 + 2 * CANONICAL_SECTION_IDS.index("estimate_dormant")) if recorder_boundaries else CANONICAL_SECTION_IDS.index("estimate_dormant")],
                    boundaries[(2 + 2 * CANONICAL_SECTION_IDS.index("estimate_dormant")) if recorder_boundaries else CANONICAL_SECTION_IDS.index("estimate_dormant") + 1],
                )
            )
            self._flushed_estimate_gpu_ms[step] = self._elapsed(
                estimate_events[0], estimate_events[1]
            )
        if self._observe_outcomes.get(step) == "completed":
            observe_events = (
                self._observe_events[slot]
                if self._observe_events
                else (
                    boundaries[(1 + 2 * CANONICAL_SECTION_IDS.index("observe_active")) if recorder_boundaries else CANONICAL_SECTION_IDS.index("observe_active")],
                    boundaries[(2 + 2 * CANONICAL_SECTION_IDS.index("observe_active")) if recorder_boundaries else CANONICAL_SECTION_IDS.index("observe_active") + 1],
                )
            )
            self._flushed_observe_gpu_ms[step] = self._elapsed(
                observe_events[0], observe_events[1]
            )
        if self._train_loss_present.get(step, False):
            self._flushed_step_rows[step]["train_loss"] = float(
                self._train_loss_values[slot].detach().cpu().item()
            )
        else:
            self._flushed_step_rows[step]["train_loss"] = None

    def _ensure_event_backend(self) -> None:
        """Require CUDA event timing and fail loudly without CPU fallback."""

        if self.event_factory is not None and self.synchronizer is not None and self.elapsed_ms is not None:
            return
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("ordinary training requires CUDA event timing via torch") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("ordinary training requires CUDA; CPU fallback is unsupported")
        self.event_factory = lambda: torch.cuda.Event(enable_timing=True)
        self.synchronizer = lambda: torch.cuda.current_stream().synchronize()
        self.elapsed_ms = lambda start, end: float(start.elapsed_time(end))
        self.hardware_name = torch.cuda.get_device_name()

    def _new_event(self) -> Any:
        """Return one event from the configured backend."""

        assert self.event_factory is not None
        return self.event_factory()

    def protocol_events(self) -> tuple[tuple[Any, Any], ...]:
        """Return setup-owned federated protocol timing pairs."""

        self._require_unsealed_diagnostic()
        if self._protocol_events is None:
            raise RuntimeError("federated protocol events were not allocated")
        if self._step_recorder is not None:
            return self._step_recorder._protocol_events()
        return self._protocol_events

    def _record(self, event: Any) -> None:
        """Record a backend event and fail if the event is invalid."""

        record = getattr(event, "record", None)
        if record is None:
            raise RuntimeError("event backend lacks record()")
        record()

    def _synchronize(self) -> None:
        """Join the active CUDA stream at an allowed boundary."""

        assert self.synchronizer is not None
        self.synchronizer()

    def _elapsed(self, start: Any, end: Any) -> float:
        """Read elapsed milliseconds after the final stream join."""

        assert self.elapsed_ms is not None
        return float(self.elapsed_ms(start, end))
def prepare_unified_measurements(config: Any, **kwargs: Any) -> UnifiedMeasurements:
    """Build the ordinary measurement recorder from direct execution facts."""

    return UnifiedMeasurements(config=config, **kwargs)


__all__ = [
    "MEASUREMENT_CHECK_PRODUCTS",
    "UnifiedMeasurements",
    "normalise_measurement_reasons",
    "prepare_unified_measurements",
]
