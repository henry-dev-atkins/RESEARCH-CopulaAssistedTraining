"""The single public CAT construction and execution boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import random
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import torch

from .coordinates import _Geometry, _prepare_geometry, validate_parameter_bindings
from .common import CATConfigurationError, derive_seed
from .kernels import build as native_build
from .estimators.base import EstimateResult, Estimator, _build_estimator_for_cat
from .estimators.lowrank_diagonal import LowRankDiagonalEstimator
from .options import CATOptions, DistributionOptions, EstimatorOptions, SelectorOptions
from .recording import StepRecorder
from .optimisers.adamw import AdamWOptimiser
from .optimisers.conditional_adam import ConditionalAdamOptimiser
from .optimisers.sgd import SGDOptimiser
from .kernels.registration import require_registered_ops
from .selectors.base import (
    SelectorEngine,
    resolve_coordinate_budget,
)
from .diagnostics import selected_mean_energy_fraction, variance_mass_report


class _ImmutableReportDict(dict[str, Any]):
    """JSON-compatible mapping that rejects mutation after report construction."""

    def _reject(self, *_args: Any, **_kwargs: Any) -> None:
        """Implement the reject operation for the supplied inputs."""
        raise TypeError("CAT reports are immutable")

    __delitem__ = __setitem__ = __ior__ = clear = pop = popitem = setdefault = update = _reject


class _ImmutableReportList(list[Any]):
    """JSON-compatible sequence that rejects mutation after report construction."""

    def _reject(self, *_args: Any, **_kwargs: Any) -> None:
        """Implement the reject operation for the supplied inputs."""
        raise TypeError("CAT reports are immutable")

    __delitem__ = __iadd__ = __imul__ = __setitem__ = append = clear = extend = insert = pop = remove = reverse = sort = _reject

@dataclass(frozen=True, slots=True)
class StepOutputs:
    """Public result of one submitted CAT step."""

    global_step: int
    prediction: torch.Tensor | None
    loss: torch.Tensor | None
    record_slot: int

    def __post_init__(self) -> None:
        """Reject result carriers outside the detached tensor contract."""

        if self.prediction is not None and not isinstance(self.prediction, torch.Tensor):
            raise CATConfigurationError("prediction must be a tensor or None")
        if self.loss is not None and not isinstance(self.loss, torch.Tensor):
            raise CATConfigurationError("loss must be a tensor or None")


def _private_quantum_schedule(
    model: torch.nn.Module,
    options: CATOptions,
    selector: SelectorOptions,
    geometry: _Geometry,
) -> tuple[tuple[int, ...], ...] | None:
    """Build quantum rows inside CAT setup for immutable shot identities."""

    if (
        getattr(selector, "selector_unit", None) not in {"quantum_parameter", "vqc_vine_window", "vine_d8_window"}
        or getattr(selector, "selector_name", None) != "random_sparse_architectural"
    ):
        return None
    if options.planned_steps <= 0:
        raise CATConfigurationError("quantum CAT setup requires planned_steps")
    budget = resolve_coordinate_budget(
        geometry,
        options.active_ratio,
        options.active_count,
    )
    rows: list[tuple[int, ...]] = []
    eligible = tuple(unit for unit in geometry.units if not unit.forced_active and unit.sparsify_enabled)
    if selector.selector_unit in {"vqc_vine_window", "vine_d8_window"}:
        rows.extend([tuple(geometry.trainable_indices)] * min(int(options.warmup_steps), int(options.planned_steps)))
        group = 0
        while len(rows) < int(options.planned_steps):
            order = list(eligible)
            counters = (budget, group) if selector.selector_unit == "vine_d8_window" else (group,)
            random.Random(derive_seed(int(options.seed), "selector", *counters)).shuffle(order)
            remaining = int(options.planned_steps) - len(rows)
            rows.extend(tuple(unit.flat_indices) for unit in order[:remaining])
            group += 1
        return tuple(rows)
    for step in range(int(options.planned_steps)):
        if step < int(options.warmup_steps):
            rows.append(tuple(int(index) for index in geometry.trainable_indices))
            continue
        units = list(eligible)
        random.Random(
            derive_seed(int(options.seed), "selector", step)
        ).shuffle(units)
        selected = [int(index) for index in geometry.forced_indices]
        for unit in units:
            selected.extend(int(index) for index in unit.flat_indices)
            if len(selected) >= budget:
                break
        rows.append(tuple(sorted(selected)))
    del model
    return tuple(rows)


def _detach_output(name: str, value: Any) -> torch.Tensor | None:
    """Implement the detach output operation for the supplied inputs."""
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise CATConfigurationError(f"{name} must be a tensor or None")
    return value.detach()


def _report_value(value: Any) -> Any:
    """Copy report values to host-owned immutable-compatible Python values."""

    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return _ImmutableReportList(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise CATConfigurationError("report mapping keys must be strings")
        if len(set(value)) != len(value):
            raise CATConfigurationError("report mapping keys must be unique")
        return _ImmutableReportDict({key: _report_value(item) for key, item in value.items()})
    if isinstance(value, tuple):
        return _ImmutableReportList(_report_value(item) for item in value)
    if isinstance(value, list):
        return _ImmutableReportList(_report_value(item) for item in value)
    return value


def _report_error(value: Any) -> Any:
    """Return null for an unset device error latch."""

    value = _report_value(value)
    return None if value in (None, 0) else value


class CATStep:
    """Own private geometry and execute one complete CAT transaction."""

    def __init__(
        self,
        model: torch.nn.Module,
        options: CATOptions,
        selector: Any,
        estimator: Estimator | None,
        distribution: DistributionOptions,
        loss_fn: Callable[..., Any],
        exact_values_fn: Callable[..., Any],
        recorder: StepRecorder | None,
        geometry: _Geometry,
        optimiser: Any | None = None,
        report_metadata: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        """Initialise the CATStep from the supplied arguments."""
        self._model = model
        self._options = options
        self._selector = selector
        self._estimator = estimator
        self._host_estimator_counts = (
            (torch.zeros_like(geometry.active_count), torch.zeros_like(geometry.dormant_count))
            if getattr(getattr(estimator, "options", None), "name", None)
            in ("student_t_copula", "vine_copula") else None
        )
        self._retire_lre_history = isinstance(estimator, LowRankDiagonalEstimator)
        self._distribution = distribution
        self._loss_fn = loss_fn
        self._exact_values_fn = exact_values_fn
        self._recorder = recorder
        prepare_batch = getattr(model, "_cat_prepare_batch", None)
        if prepare_batch is not None and not callable(prepare_batch):
            raise CATConfigurationError("model._cat_prepare_batch must be callable when provided")
        self._prepare_batch = prepare_batch
        self._prepare_batch_fn = prepare_batch
        self._write_value = getattr(recorder, "write_value", None) if recorder is not None else None
        if self._write_value is not None and not callable(self._write_value):
            raise CATConfigurationError("recorder.write_value must be callable when provided")
        self._record_observe_operation_succeeded = (
            getattr(recorder, "record_observe_operation_succeeded", None)
            if recorder is not None else None
        )
        if (self._record_observe_operation_succeeded is not None
                and not callable(self._record_observe_operation_succeeded)):
            raise CATConfigurationError(
                "recorder.record_observe_operation_succeeded must be callable when provided"
            )
        self._capture_exact = None
        self._exact_indices_u32 = None
        self._geometry = geometry
        self._partition_validation_scratch = torch.empty((), dtype=torch.int64, device=geometry.active_count.device)
        self._optimiser = optimiser
        self._exact_update_operation = SimpleNamespace(
            global_indices=None, count_device=None, values=None, semantics="materialised",
        )
        self._estimated_update_operation = SimpleNamespace(
            global_indices=None, count_device=None, values=None, semantics="estimated",
            conditional_variance=None,
        )
        self._report_metadata = report_metadata
        self._cat_selection_schedule_device = None
        self._cat_selection_schedule_full_active_shortcut = False
        schedule = _private_quantum_schedule(model, options, selector, geometry)
        self._cat_selection_schedule_host = schedule
        self._window_schedule_diagnostics = None
        if schedule is not None:
            if selector._uses_window_schedule:
                by_window = {
                    tuple(unit.flat_indices): replace(selector._partial_diagnostics,
                        aggregate_ids_selected=(unit.unit_id,), selected_unit_ids=(unit.unit_id,))
                    for unit in geometry.units
                }
                self._window_schedule_diagnostics = tuple(
                    selector._warmup_diagnostics if ordinal < options.warmup_steps else by_window[row]
                    for ordinal, row in enumerate(schedule))
            elif getattr(selector, "selector_name", None) in {
                "cyclic", "random_sparse_architectural"
            }:
                unit_ids = tuple(selector._native_unit_ids)
                diagnostics = []
                requested = resolve_coordinate_budget(
                    geometry, options.active_ratio, options.active_count
                ) + len(geometry.forced_indices)
                for ordinal, row in enumerate(schedule):
                    if ordinal < options.warmup_steps:
                        diagnostics.append(selector._warmup_diagnostics)
                        continue
                    row_indices = {int(index): None for index in row}
                    selected_units = tuple(
                        unit for unit in geometry.units
                        if not unit.forced_active
                        and unit.sparsify_enabled
                        and all(int(index) in row_indices for index in unit.flat_indices)
                    )
                    selected_ids = tuple(unit.unit_id for unit in selected_units)
                    overshoot = max(0, len(row) - requested)
                    diagnostics.append(replace(
                        selector._partial_diagnostics,
                        active_count_device=geometry.active_count,
                        dormant_count_device=geometry.dormant_count,
                        aggregate_ids_selected=selected_ids,
                        selected_unit_ids=selected_ids,
                        selected_unit_mask=tuple(
                            1.0 if unit_id in selected_ids else 0.0
                            for unit_id in unit_ids
                        ),
                        whole_unit_overshoot=overshoot,
                        whole_unit_overshoot_count=overshoot,
                        whole_unit_overshoot_reason=("whole_final_unit" if overshoot else "none"),
                    ))
                self._window_schedule_diagnostics = tuple(diagnostics)
        if schedule is not None:
            rows = schedule
            if len(rows) != int(options.planned_steps) or any(not row for row in rows):
                raise CATConfigurationError("private CAT schedule must have one non-empty row per planned step")
            if any(type(index) is not int for row in rows for index in row):
                raise CATConfigurationError("private CAT schedule rows must contain host integers")
            if any(
                any(index < 0 or index >= geometry.total_coordinates for index in row)
                or any(left >= right for left, right in zip(row, row[1:], strict=False))
                for row in rows
            ):
                raise CATConfigurationError("private CAT schedule contains invalid or duplicate coordinates")
            max_active_count = max(len(row) for row in rows)
            active_rows = torch.empty(
                (len(rows), max_active_count),
                dtype=torch.int64,
                device=geometry.active_indices.device,
            )
            active_counts = torch.tensor([len(row) for row in rows], dtype=torch.int64, device=geometry.active_count.device)
            for step, row in enumerate(rows):
                active_rows[step, :len(row)] = torch.as_tensor(row, dtype=torch.int64, device=active_rows.device)
            self._cat_selection_schedule_device = (active_rows, active_counts)
        self._next_submitted_step = 0
        self._replay_partition_is_full = False
        self._host_failed_step = -1
        self._completed_step_device = torch.full((), -1, dtype=torch.int64, device=geometry.active_count.device)
        self._first_failed_step_device = torch.full_like(self._completed_step_device, -1)
        self._last_selection = SimpleNamespace(
            diagnostics=SimpleNamespace(active_count_device=geometry.active_count,
                                        dormant_count_device=geometry.dormant_count),
            active_indices=geometry.active_indices, active_count=geometry.active_count,
            dormant_indices=geometry.dormant_indices, dormant_count=geometry.dormant_count)
        self._last_estimate = None
        self._last_flop_facts = None
        if recorder is not None and bool(getattr(recorder, "exact_capture_available", False)):
            self._capture_exact = recorder.capture_exact
            self._exact_indices_u32 = torch.empty_like(self._geometry.active_indices, dtype=torch.uint32)
        self._energy_applicable = (isinstance(estimator, LowRankDiagonalEstimator)
                                   and selector.selector_name in {"max_var", "min_var"})
        if self._energy_applicable:
            require_registered_ops(("selected_mean_energy_fraction_out",))
        self._selected_mean_energy_fraction_device = (
            torch.zeros((), dtype=torch.float64, device=geometry.exact_values.device)
            if self._energy_applicable else None)
        self._selected_mean_energy_fraction_applicable_device = (
            torch.zeros((), dtype=torch.bool, device=geometry.exact_values.device)
            if self._energy_applicable else None)
        self._selected_variance_fidelity_device = (
            torch.zeros((), dtype=torch.uint8, device=geometry.exact_values.device)
            if self._energy_applicable else None
        )

    def _segment_descriptors(self, source: str) -> torch.Tensor:
        """Return one private selector-owned descriptor array for workload internals."""

        if source == "active":
            return self._selector.active_parameter_descriptors
        if source == "dormant":
            return self._selector.dormant_parameter_descriptors
        raise CATConfigurationError(f"Unsupported segment descriptor source: {source!r}")

    def _resident_update_stream_tensors(self, estimate: EstimateResult) -> tuple[Any, ...]:
        """Return borrowed update operands for CAT-owned measurement staging."""

        tensors = (
            self._last_selection.active_indices,
            self._last_selection.dormant_indices,
            self._geometry.exact_values,
        )
        if estimate.values is not None:
            return (*tensors, estimate.values)
        return tensors

    def _capture_lowrank_telemetry(self, **destinations: Any) -> bool:
        """Copy LowRank telemetry through the CAT-owned estimator boundary."""

        if not isinstance(self._estimator, LowRankDiagonalEstimator):
            return False
        return self._estimator._copy_step_telemetry(**destinations)

    def _lowrank_query_rank(self) -> int | None:
        """Return the private LowRank query capacity for CAT-owned accounting."""

        if not isinstance(self._estimator, LowRankDiagonalEstimator):
            return None
        return int(self._estimator.r_max)

    def _begin_section(self, section: str, step: int) -> None:
        """Open one recorder section for compact or step-indexed recorders."""

        if self._recorder is None:
            return
        if isinstance(self._recorder, StepRecorder):
            self._recorder.begin_section(section)
        else:
            self._recorder.begin_section(section, step)

    def _end_section(self, section: str, step: int, *, outcome: str) -> None:
        """Close one recorder section for compact or step-indexed recorders."""

        if self._recorder is None:
            return
        if isinstance(self._recorder, StepRecorder):
            self._recorder.end_section(section, outcome=outcome)
        else:
            self._recorder.end_section(section, step, outcome=outcome)

    def _end_step(self, step: int, *, outcome: str) -> None:
        """Close one recorder step for compact or step-indexed recorders."""

        if self._recorder is None:
            return
        if isinstance(self._recorder, StepRecorder):
            self._recorder.end_step(outcome=outcome)
        else:
            self._recorder.end_step(step, outcome=outcome)

    def step(self, batch: Any, *, global_step: int) -> StepOutputs:
        """Run transfer, selection, computation, update and observation in order."""

        if type(global_step) is not int or global_step < 0:
            raise ValueError("global_step must be a non-negative integer")
        if self._host_failed_step >= 0:
            raise RuntimeError("CAT cannot submit after a synchronous failure")
        expected = self._next_submitted_step
        if global_step != expected:
            raise ValueError(f"CAT steps must be strictly monotonic, expected {expected}")
        slot = -1
        begin_succeeded = self._recorder is None
        step_closed = False
        try:
            if self._recorder is not None:
                slot = self._recorder.begin_step(global_step)
                slot = -1 if slot is None else int(slot)
                begin_succeeded = True
            self._begin_section("data_to_device", global_step)
            if self._prepare_batch is None:
                device_batch = self._move_batch(batch, self._geometry.exact_values.device)
            else:
                device_batch = self._prepare_batch(batch, step=global_step)
            self._end_section("data_to_device", global_step, outcome="completed")
            self._begin_section("select_active", global_step)
            active, active_count, dormant, dormant_count = self._select(global_step)
            diagnostics = getattr(self._selector, "_last_diagnostics", None)
            if diagnostics is None:
                diagnostics = self._last_selection.diagnostics
                diagnostics.active_count_device = active_count
                diagnostics.dormant_count_device = dormant_count
            self._last_selection.diagnostics = diagnostics
            self._last_selection.active_indices = active
            self._last_selection.active_count = active_count
            self._last_selection.dormant_indices = dormant
            self._last_selection.dormant_count = dormant_count
            self._end_section("select_active", global_step, outcome="completed")
            self._begin_section("forward", global_step)
            prediction = self._call_model(device_batch, active, active_count, global_step)
            self._end_section("forward", global_step, outcome="completed")
            self._begin_section("loss", global_step)
            loss = self._call_loss(prediction, device_batch)
            if isinstance(loss, torch.Tensor) and self._write_value is not None:
                self._write_value("train_loss", loss.detach())
            self._end_section("loss", global_step, outcome="completed")
            self._begin_section("exact_values", global_step)
            self._call_exact(device_batch, prediction, loss, active, active_count, global_step)
            self._end_section("exact_values", global_step, outcome="completed")
            self._post_acquisition(
                global_step,
                capture_ordinary=True,
                defer_device_checks=True,
            )
            self._end_step(
                global_step,
                outcome="failed" if self._host_failed_step == global_step else "completed",
            )
            step_closed = True
            if self._host_failed_step == global_step:
                # Device latches are reported through the deferred step report.
                # Host-side failures still raise at this boundary.
                if (
                    _report_error(getattr(self._selector, "fatal_selector_status", None)) is None
                    and _report_error(
                        getattr(getattr(self, "_estimator", None), "fatal_estimator_status", None)
                    ) is None
                ):
                    self._raise_if_device_failure(global_step)
            self._next_submitted_step = global_step + 1
        except BaseException as primary_error:
            if self._host_failed_step < 0:
                self._host_failed_step = global_step
            if begin_succeeded and not step_closed:
                try:
                    self._end_step(global_step, outcome="failed")
                except BaseException as cleanup_error:
                    primary_error.add_note(
                        f"CAT failed-step cleanup also failed: {cleanup_error!r}"
                    )
            raise
        return StepOutputs(
            global_step,
            _detach_output("prediction", prediction),
            _detach_output("loss", loss),
            slot,
        )

    def _raise_if_device_failure(
        self,
        global_step: int,
        *,
        message_prefix: str = "CAT device transaction failed",
    ) -> None:
        """Stop the public transaction when a native failure latch is set."""

        runtime_error = _report_error(getattr(self._selector, "fatal_selector_status", None))
        estimator_error = _report_error(
            getattr(self._estimator, "fatal_estimator_status", None)
        )
        if runtime_error is None and estimator_error is None:
            return
        observation_failure_stage = None
        estimator = self._estimator
        if estimator_error is not None and hasattr(estimator, "report"):
            estimator_report = estimator.report()
            observation_failure_stage = estimator_report.get("observe_failure_stage")
        failure_detail = (
            f", observe_failure_stage={observation_failure_stage}"
            if observation_failure_stage is not None
            else ""
        )
        raise RuntimeError(
            f"{message_prefix} "
            f"at step {int(global_step)} "
            f"(runtime_error={runtime_error}, estimator_error={estimator_error}{failure_detail})"
        )

    def _check_replay_device_failure(self, global_step: int) -> None:
        """Check replay failure latches after the caller joins its CUDA stream."""

        self._raise_if_device_failure(
            global_step,
            message_prefix="Replay device transaction failed",
        )

    def _post_acquisition(
        self,
        global_step: int,
        *,
        exact_values: torch.Tensor | None = None,
        exact_values_validated: bool = False,
        capture_ordinary: bool = False,
        defer_device_checks: bool = False,
    ) -> None:
        """Use the same guarded estimate, update, observation and commit body for replay."""
        active = self._geometry.active_indices
        active_count = self._geometry.active_count
        dormant = self._geometry.dormant_indices
        dormant_count = self._geometry.dormant_count
        exact_values = self._geometry.exact_values if exact_values is None else exact_values
        if not exact_values_validated:
            self._begin_section("prepare_exact_values", global_step)
            self._prepare_exact_values(active, active_count)
            self._end_section("prepare_exact_values", global_step, outcome="completed")
        if self._estimator is not None:
            self._begin_section("estimate_dormant", global_step)
            full_active = self._selector._selection_is_full_active(global_step)
            estimator_name = getattr(getattr(self._estimator, "options", None), "name", None)
            if full_active and estimator_name == "zero":
                estimate = EstimateResult(None, "logical_zero", None)
            elif full_active and estimator_name == "lowrank_diagonal":
                estimate_buffer = getattr(self._estimator, "mean_out", None)
                if estimate_buffer is None:
                    estimate_buffer = getattr(self._estimator, "estimate_out", None)
                if estimate_buffer is None:
                    raise CATConfigurationError(
                        "setup-proven all-active estimator has no estimate buffer"
                    )
                if (
                    not isinstance(estimate_buffer, torch.Tensor)
                    or estimate_buffer.device != self._geometry.exact_values.device
                    or estimate_buffer.dtype != torch.float32
                    or estimate_buffer.ndim != 1
                    or not estimate_buffer.is_contiguous()
                    or estimate_buffer.numel() < self._geometry.total
                ):
                    raise CATConfigurationError(
                        "setup-proven all-active estimator buffer must be contiguous CUDA FP32 storage"
                    )
                dormant_count.zero_()
                estimate = EstimateResult(estimate_buffer, "estimated", None)
            else:
                if exact_values is self._geometry.exact_values:
                    estimate = self._estimate_dormant(active, active_count, dormant, dormant_count, global_step)
                else:
                    estimate = self._estimate_dormant(
                        active,
                        active_count,
                        dormant,
                        dormant_count,
                        global_step,
                        exact_values=exact_values,
                    )
            self._end_section("estimate_dormant", global_step, outcome="completed")
            self._last_estimate = estimate
            self._begin_section("optimizer_state", global_step)
            if exact_values is self._geometry.exact_values:
                self._prepare_update(
                    active,
                    active_count,
                    dormant,
                    estimate,
                    global_step,
                    defer_device_checks=True,
                )
            else:
                self._prepare_update(
                    active,
                    active_count,
                    dormant,
                    estimate,
                    global_step,
                    exact_values=exact_values,
                    defer_device_checks=True,
                )
            self._end_section("optimizer_state", global_step, outcome="completed")
            self._begin_section("apply_update", global_step)
            if exact_values is self._geometry.exact_values:
                self._apply_update(
                    active,
                    active_count,
                    dormant,
                    dormant_count,
                    estimate,
                    global_step,
                    defer_device_checks=True,
                )
            else:
                self._apply_update(
                    active,
                    active_count,
                    dormant,
                    dormant_count,
                    estimate,
                    global_step,
                    exact_values=exact_values,
                    defer_device_checks=True,
                )
            facts = getattr(self._optimiser, "_completed_operation_facts", None)
            self._last_flop_facts = facts() if callable(facts) else None
            self._end_section("apply_update", global_step, outcome="completed")
            self._begin_section("observe_active", global_step)
            if self._selected_variance_fidelity_device is not None:
                self._selected_variance_fidelity_device.copy_(
                    self._estimator.rank_projection_block_fidelity,
                    non_blocking=True,
                )
            observation_count = active_count
            if self._host_estimator_counts is not None:
                observation_count, _ = self._gate_host_estimator_counts(active_count, dormant_count)
            if exact_values is self._geometry.exact_values:
                self._estimator.observe(active, observation_count, self._geometry.exact_values, step=global_step)
            else:
                self._estimator.observe(active, observation_count, exact_values, step=global_step)
            if not defer_device_checks:
                selector_status = getattr(self._selector, "fatal_selector_status", None)
                estimator_status = getattr(self._estimator, "fatal_estimator_status", None)
                if (isinstance(selector_status, torch.Tensor) and int(selector_status.item()) != 0
                        or isinstance(estimator_status, torch.Tensor) and int(estimator_status.item()) != 0):
                    if self._host_failed_step < 0:
                        self._host_failed_step = global_step
                    self._end_section("observe_active", global_step, outcome="failed")
                    return
            if capture_ordinary:
                recorder = getattr(
                    self,
                    "_record_observe_operation_succeeded",
                    getattr(self._recorder, "record_observe_operation_succeeded", None),
                )
                if recorder is not None:
                    recorder(global_step)
            if self._retire_lre_history:
                self._estimator._reset_observation_history()
            capture = getattr(self._recorder, "capture_cat_step", None)
            if capture_ordinary and callable(capture):
                capture(
                    step=global_step,
                    runtime=self,
                    selection=self._last_selection,
                    estimate=self._last_estimate,
                    flop_facts=self._last_flop_facts,
                )
            self._commit_step(global_step)
            self._end_section("observe_active", global_step, outcome="completed")
        else:
            for section in ("estimate_dormant", "optimizer_state", "apply_update", "observe_active"):
                self._begin_section(section, global_step)
                self._end_section(section, global_step, outcome="completed")
            if not defer_device_checks:
                selector_status = getattr(self._selector, "fatal_selector_status", None)
                if isinstance(selector_status, torch.Tensor) and int(selector_status.item()) != 0:
                    if self._host_failed_step < 0:
                        self._host_failed_step = global_step

    def _commit_step(self, global_step: int) -> None:
        """Enqueue the guarded device commit after recorder capture has succeeded."""

        if self._estimator is None:
            return
        torch.ops.CAT.commit_cat_step_out(
            self._selector.fatal_selector_status,
            self._estimator.fatal_estimator_status,
            self._completed_step_device,
            self._first_failed_step_device,
            global_step,
        )

    def _replay_exact_updates(
        self,
        messages: Any,
        *,
        synchronization_stream: Any = None,
        defer_synchronization: bool = False,
        return_result: bool = True,
        selection_seed_prefix: tuple[int, ...] = (),
        selection_warmup_from_local_step: bool = False,
    ) -> Mapping[str, Any] | None:
        """Replay prevalidated messages through retained storage and the ordinary body."""
        for message in messages:
            global_step = message["local_step"]
            outcome = "failed"
            primary_error: BaseException | None = None
            try:
                if self._recorder:
                    self._recorder.begin_step(global_step)
                count = message["active_indices"].numel()
                full_replay = count == self._geometry.total_coordinates
                seed_counters = (*selection_seed_prefix, int(global_step))
                self._set_selection_context(
                    seed_counters=seed_counters,
                    warmup_step=(
                        int(global_step)
                        if selection_warmup_from_local_step
                        else (0 if full_replay else self._selector.warmup_steps)
                    ),
                )
                if full_replay:
                    if not self._replay_partition_is_full:
                        self._publish_replay_partition(self._geometry.active_indices, count, global_step)
                        self._replay_partition_is_full = True
                else:
                    self._replay_partition_is_full = False
                    self._geometry.active_indices[:count].copy_(message["active_indices"], non_blocking=True)
                    self._geometry.active_count.fill_(count)
                    self._publish_replay_partition(self._geometry.active_indices, count, global_step)
                replay_exact_values = message["exact_values"]
                self._geometry.exact_values[:count].copy_(
                    replay_exact_values,
                    non_blocking=True,
                )
                self._post_acquisition(
                    global_step,
                    exact_values_validated=True,
                    defer_device_checks=defer_synchronization,
                )
                self._next_submitted_step = global_step + 1
                outcome = "completed"
            except BaseException as error:
                primary_error = error
                if self._host_failed_step < 0:
                    self._host_failed_step = global_step
                raise
            finally:
                self._clear_selection_context()
                if self._recorder:
                    try:
                        self._recorder.end_step(outcome=outcome)
                    except BaseException as cleanup_error:
                        if primary_error is None:
                            raise
                        primary_error.add_note(f"Replay recorder cleanup failed: {cleanup_error!r}")
        if defer_synchronization:
            return None
        try:
            if synchronization_stream is None:
                torch.cuda.synchronize()
            else:
                synchronize = getattr(synchronization_stream, "synchronize", None)
                if not callable(synchronize):
                    raise TypeError("Replay synchronisation stream must expose synchronize()")
                synchronize()
        except BaseException:
            if self._host_failed_step < 0 and messages:
                self._host_failed_step = messages[-1]["local_step"]
            raise
        if messages:
            self._check_replay_device_failure(messages[-1]["local_step"])
        report = self.report() if return_result else None
        runtime_error = (
            report["runtime_error"]
            if report is not None
            else _report_error(getattr(self._selector, "fatal_selector_status", None))
        )
        estimator_error = (
            report["estimator_error"]
            if report is not None
            else _report_error(getattr(self._estimator, "fatal_estimator_status", None))
        )
        if runtime_error is not None or estimator_error is not None:
            raise RuntimeError(
                "Replay device transaction failed "
                f"(runtime_error={runtime_error}, estimator_error={estimator_error})"
            )
        if not return_result:
            return None
        if isinstance(self._estimator, LowRankDiagonalEstimator):
            estimator_payload = {
                "mu": self._estimator.mu.detach().clone(),
                "D": self._estimator.D.detach().clone(),
                "U_storage": self._estimator.U_storage.detach().clone(),
                "factor_width": int(self._estimator.factor_width.item()),
                "observation_count": int(self._estimator.observation_count_device.item()),
            }
        else:
            estimator_payload = {}
        return _ImmutableReportDict({
            "model": {name: value.detach().clone() for name, value in self._geometry.parameters},
            "estimator": estimator_payload,
            "report": report,
        })

    def _call_model(self, batch: Any, active: torch.Tensor, count: torch.Tensor, step: int) -> Any:
        """Implement the call model operation for the supplied inputs."""
        return self._model(batch, active_indices=active, active_count=count, global_step=step, recorder=self._recorder)

    def _call_loss(self, prediction: Any, batch: Any) -> Any:
        """Implement the call loss operation for the supplied inputs."""
        return self._loss_fn(prediction, batch, recorder=self._recorder)

    def _call_exact(self, batch: Any, prediction: Any, loss: Any, active: torch.Tensor, count: torch.Tensor, step: int) -> None:
        """Implement the call exact operation for the supplied inputs."""
        torch.ops.CAT.prepare_exact_output_out(
            self._geometry.exact_values,
            self._selector.fatal_selector_status,
            self._estimator.fatal_estimator_status,
        )
        result = self._exact_values_fn(
            batch,
            prediction,
            loss,
            active_indices=active,
            active_count=count,
            exact_out=self._geometry.exact_values,
            global_step=step,
            recorder=self._recorder,
        )
        if result is not None:
            raise CATConfigurationError("CAT exact acquisition must write exact_out and return None.")

    def _prepare_exact_values(self, active: torch.Tensor, active_count: torch.Tensor) -> None:
        """Validate the counted exact prefix and capture it at the declared boundary."""

        values = self._geometry.exact_values
        if values.dtype != torch.float32 or not values.is_contiguous():
            raise CATConfigurationError("exact workspace must be contiguous float32")
        latch = getattr(self._selector, "fatal_selector_status", None)
        if not isinstance(latch, torch.Tensor):
            raise CATConfigurationError("CAT exact validation requires selector fatal status tensor.")
        native_validate = getattr(getattr(torch.ops, "CAT", None), "validate_exact_values_out", None)
        if native_validate is None:
            raise CATConfigurationError("CAT exact validation native operation is unavailable.")
        native_validate(values, active_count, latch, self._estimator.fatal_estimator_status)
        if self._capture_exact is not None:
            self._exact_indices_u32.copy_(active)
            self._capture_exact(
                self._exact_indices_u32,
                active_count,
                values,
                self._next_submitted_step,
            )

    def _estimate_dormant(
        self,
        active: torch.Tensor,
        active_count: torch.Tensor,
        dormant: torch.Tensor,
        dormant_count: torch.Tensor,
        step: int,
        *,
        exact_values: torch.Tensor | None = None,
    ) -> EstimateResult:
        """Fit/query dormant values and retain the declared energy diagnostic."""

        exact_values = self._geometry.exact_values if exact_values is None else exact_values
        if self._host_estimator_counts is not None:
            active_count, dormant_count = self._gate_host_estimator_counts(active_count, dormant_count)
        estimate = self._estimator.estimate(
            active,
            active_count,
            dormant,
            dormant_count,
            exact_values,
            step=step,
        )
        if self._energy_applicable:
            selected_mean_energy_fraction(
                active,
                active_count,
                exact_values,
                self._selector.candidate_indices_tensor,
                estimate.values,
                dormant_count,
                self._selector.fatal_selector_status,
                self._estimator.fatal_estimator_status,
                self._selected_mean_energy_fraction_device,
                self._selected_mean_energy_fraction_applicable_device,
            )
        return estimate

    def _gate_host_estimator_counts(
        self, active_count: torch.Tensor, dormant_count: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Implement the gate host estimator counts operation for the supplied inputs."""
        active, dormant = self._host_estimator_counts
        torch.ops.CAT.host_estimator_count_gate_out(
            active_count, dormant_count, self._geometry.total,
            self._selector.fatal_selector_status, self._estimator.fatal_estimator_status,
            active, dormant,
        )
        return active, dormant

    def _select(self, step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return selector-owned counted aliases without host count reads."""

        if self._cat_selection_schedule_device is not None:
            active_rows, active_counts = self._cat_selection_schedule_device
            if self._cat_selection_schedule_full_active_shortcut and self._selector._selection_is_full_active(step):
                reason = "cat_warmup" if step < self._selector.warmup_steps else "all_active_budget"
                self._selector._select_all_active(reason=reason)
                return (
                    self._geometry.active_indices,
                    self._geometry.active_count,
                    self._geometry.dormant_indices,
                    self._geometry.dormant_count,
                )
            self._publish_counted_partition(active_rows[step], active_counts[step], trusted=True)
            if self._window_schedule_diagnostics is not None:
                self._selector._last_diagnostics = self._window_schedule_diagnostics[step]
            return (self._geometry.active_indices, self._geometry.active_count,
                    self._geometry.dormant_indices, self._geometry.dormant_count)

        select = getattr(self._selector, "select", None)
        if callable(select):
            return select(self._estimator, step)
        return (
            self._geometry.active_indices,
            self._geometry.active_count,
            self._geometry.dormant_indices,
            self._geometry.dormant_count,
        )

    def _publish_counted_partition(
        self, indices: torch.Tensor, count: torch.Tensor, *, trusted: bool = False
    ) -> None:
        """Publish a canonical counted schedule into retained transaction storage."""
        selector = self._selector
        publish = (
            torch.ops.CAT.publish_counted_partition_trusted_out
            if trusted
            else torch.ops.CAT.publish_counted_partition_out
        )
        publish(
            indices,
            count,
            selector.trainable_indices_tensor,
            selector.forced_indices_tensor,
            selector.parameter_start_offsets,
            selector.parameter_stop_offsets,
            selector.fatal_selector_status,
            selector.fatal_estimator_status,
            self._partition_validation_scratch,
            self._geometry.active_indices,
            self._geometry.dormant_indices,
            self._geometry.active_count,
            self._geometry.dormant_count,
            selector.active_parameter_descriptors,
            selector.dormant_parameter_descriptors,
            selector.active_owner_descriptors,
            selector.dormant_owner_descriptors,
            selector.active_forced_gradient_descriptors,
            selector.dormant_forced_gradient_descriptors,
            selector.active_exact_pack_descriptors,
            selector.dormant_exact_pack_descriptors)

    def _publish_replay_partition(self, indices: torch.Tensor, count: int, step: int) -> None:
        """Publish a replay partition through the setup-proved full-domain route when valid."""
        if count == self._geometry.total_coordinates:
            reason = "cat_warmup" if step < self._selector.warmup_steps else "all_active_budget"
            self._selector._select_all_active(reason=reason)
            return
        count_device = self._geometry.active_count
        count_device.fill_(count)
        self._publish_counted_partition(indices, count_device)

    def _apply(self, active: torch.Tensor, active_count: torch.Tensor, dormant: torch.Tensor, dormant_count: torch.Tensor, estimate: EstimateResult, step: int) -> None:
        """Apply through the setup-owned optimiser when one is configured."""

        if self._optimiser is None:
            return
        self._prepare_update(active, active_count, dormant, estimate, step)
        self._apply_update(active, active_count, dormant, dormant_count, estimate, step)

    def _prepare_update(
        self,
        active: torch.Tensor,
        active_count: torch.Tensor,
        dormant: torch.Tensor,
        estimate: EstimateResult,
        step: int,
        *,
        exact_values: torch.Tensor | None = None,
        defer_device_checks: bool = False,
    ) -> None:
        """Prepare one optimiser logical step."""

        if self._optimiser is None:
            return
        exact_values = self._geometry.exact_values if exact_values is None else exact_values
        active_descriptor = self._selector.active_parameter_descriptors
        dormant_descriptor = self._selector.dormant_parameter_descriptors
        self._optimiser._prepare_logical_step(
            step,
            self._options.planned_steps,
            estimate,
            active_indices=active,
            active_values=self._geometry.exact_values if exact_values is None else exact_values,
            active_segment_descriptor=active_descriptor,
            dormant_indices=None if self._selector._selection_is_full_active(step) else dormant,
            dormant_segment_descriptor=None if self._selector._selection_is_full_active(step) else dormant_descriptor,
            defer_device_checks=defer_device_checks,
        )

    def _apply_update(
        self,
        active: torch.Tensor,
        active_count: torch.Tensor,
        dormant: torch.Tensor,
        dormant_count: torch.Tensor,
        estimate: EstimateResult,
        step: int,
        *,
        exact_values: torch.Tensor | None = None,
        defer_device_checks: bool = False,
    ) -> None:
        """Apply one prepared optimiser logical step."""

        if self._optimiser is None:
            return
        exact_values = self._geometry.exact_values if exact_values is None else exact_values
        active_descriptor = self._selector.active_parameter_descriptors
        dormant_descriptor = self._selector.dormant_parameter_descriptors
        conditional_variance = None
        if (
            bool(getattr(self._optimiser, "require_conditional_variance", False))
            and estimate.semantics == "estimated"
            and estimate.values is not None
        ):
            conditional_variance = estimate.conditional_variance_diag
        exact_operation = self._exact_update_operation
        exact_operation.global_indices = active
        exact_operation.count_device = active_count
        exact_operation.values = exact_values
        estimated_operation = self._estimated_update_operation
        estimated_operation.global_indices = dormant
        estimated_operation.count_device = dormant_count
        estimated_operation.values = estimate.values
        estimated_operation.semantics = estimate.semantics
        estimated_operation.conditional_variance = conditional_variance
        for parameter_id in range(len(self._optimiser.parameter_records)):
            self._optimiser.apply_global_native_indexed(
                exact_operation,
                source="exact",
                segment_descriptor=active_descriptor,
                segment_id=parameter_id,
                defer_device_checks=defer_device_checks,
            )
            if not self._selector._selection_is_full_active(step):
                self._optimiser.apply_global_native_indexed(
                    estimated_operation,
                    source="estimated",
                    segment_descriptor=dormant_descriptor,
                    segment_id=parameter_id,
                    defer_device_checks=defer_device_checks,
                )
        self._optimiser._finish_logical_step()

    def _move_batch(self, batch: Any, device: torch.device) -> Any:
        """Copy tensor leaves to the setup device while preserving metadata."""

        if isinstance(batch, torch.Tensor):
            return batch.to(device=device, non_blocking=True)
        if isinstance(batch, tuple):
            return tuple(self._move_batch(item, device) for item in batch)
        if isinstance(batch, list):
            return [self._move_batch(item, device) for item in batch]
        if isinstance(batch, dict):
            return {key: self._move_batch(item, device) for key, item in batch.items()}
        return batch

    def _fatal_status_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return CAT-owned failure tensors to CAT-bound callback code."""

        return self._selector.fatal_selector_status, self._estimator.fatal_estimator_status

    def _estimator_report(self) -> Mapping[str, Any]:
        """Return estimator evidence through the CAT-owned callback boundary."""

        report = self._estimator.report()
        if not isinstance(report, Mapping):
            raise CATConfigurationError("CAT estimator report must be a mapping")
        return report

    def _optimiser_for_callbacks(self) -> Any | None:
        """Return the CAT-owned optimiser to setup-bound callback code."""

        return self._optimiser

    def _selector_for_callbacks(self) -> Any:
        """Return the CAT-owned selector to setup-bound native callback code."""

        return self._selector

    def _submitted_state(self) -> tuple[Any, EstimateResult | None]:
        """Return the last submitted selection and estimate to CAT-owned callbacks."""

        return self._last_selection, self._last_estimate

    def _submitted_evidence(self) -> tuple[Any, EstimateResult | None, Any]:
        """Return the last submitted CAT evidence to CAT-owned callbacks."""

        return self._last_selection, self._last_estimate, self._last_flop_facts

    def _selected_energy_telemetry(self) -> tuple[Any, Any, Any, Any, Any]:
        """Return CAT-owned selected-energy inputs for recorder staging."""

        return (
            self._selected_mean_energy_fraction_applicable_device,
            self._selected_mean_energy_fraction_device,
            self._estimator,
            self._selector,
            self._selected_variance_fidelity_device,
        )

    def _checkpoint_estimator(self) -> Any | None:
        """Return the estimator to the CAT-owned checkpoint evidence boundary."""

        return self._estimator

    def _set_selection_context(
        self,
        *,
        seed_counters: tuple[int, ...],
        warmup_step: int,
    ) -> None:
        """Bind selector counters for one workload-owned logical step."""

        self._selector._set_selection_context(
            seed_counters=seed_counters,
            warmup_step=warmup_step,
        )

    def _clear_selection_context(self) -> None:
        """Clear the workload selection context after one logical step."""

        self._selector._clear_selection_context()

    def _selection_is_full_active(self, step: int) -> bool:
        """Return whether the selected budget covers the full candidate domain."""

        return self._selector.selection_is_full_active(step)

    def _borrow_estimator_observation_workspace(self, target: Any) -> None:
        """Lend CAT-owned estimator observation storage to a compatible target."""

        borrow = getattr(target, "_borrow_observation_workspace_from", None)
        if borrow is None:
            raise CATConfigurationError("target estimator cannot borrow observation workspace")
        borrow(self._estimator)

    def _selected_index_capacity(self) -> int:
        """Return the CAT-owned compact capacity needed for selected-index evidence."""

        geometry = self._geometry
        total = int(geometry.total_coordinates)
        candidate = len(geometry.candidate_indices)
        if total <= 0 or candidate <= 0:
            return 0
        options = self._options
        requested = getattr(options, "active_count", None)
        if type(requested) is not int or requested <= 0:
            ratio = getattr(options, "active_ratio", None)
            requested = candidate if ratio is None else int(torch.ceil(torch.tensor(float(ratio) * candidate)).item())
        forced = len(geometry.forced_indices)
        max_unit = getattr(self._selector, "max_unit_coordinate_cost", None)
        if type(max_unit) is not int or max_unit <= 0:
            max_unit = max((int(unit.coordinate_cost) for unit in geometry.units), default=1)
        return min(total, max(1, forced + requested + max(0, max_unit - 1)))

    def report(self) -> Mapping[str, Any]:
        """Return an immutable factual completion report."""

        estimator = getattr(self, "_estimator", None)
        selector = getattr(self, "_selector", None)
        selection = getattr(self, "_last_selection", None)
        diagnostics = getattr(selector, "_last_diagnostics", getattr(selection, "diagnostics", None))
        geometry = getattr(self, "_geometry", None)
        if diagnostics is None and selector is not None:
            diagnostics = getattr(selector, "_last_diagnostics", None)

        selection_report: dict[str, Any] = {}
        if geometry is not None:
            max_unit_coordinate_cost = getattr(selector, "max_unit_coordinate_cost", None)
            if type(max_unit_coordinate_cost) is not int or max_unit_coordinate_cost <= 0:
                max_unit_coordinate_cost = max(
                    (int(unit.coordinate_cost) for unit in geometry.units),
                    default=1,
                )
            selection_report = {
                "candidate_coordinate_count": len(geometry.candidate_indices),
                "forced_active_coordinate_count": len(geometry.forced_indices),
                "total_coordinate_count": int(geometry.total_coordinates),
                "unit_count": len(geometry.units),
                "max_unit_coordinate_cost": max_unit_coordinate_cost,
                "selected_index_capacity": self._selected_index_capacity(),
                "energy_applicable": bool(getattr(self, "_energy_applicable", False)),
            }
        if selection is not None and geometry is not None:
            active_count = int(_report_value(selection.active_count))
            dormant_count = int(_report_value(selection.dormant_count))
            forced_count = len(geometry.forced_indices)
            candidate_count = len(geometry.candidate_indices)
            full_active = getattr(diagnostics, "selector_bypassed_reason", None) in {
                "cat_warmup", "all_active_budget",
            }
            if full_active:
                active_indices = None
                selected_indices = None
            else:
                active_indices = tuple(
                    int(value)
                    for value in selection.active_indices[:active_count].detach().cpu().tolist()
                )
                candidate_indices = frozenset(int(value) for value in geometry.candidate_indices)
                selected_indices = tuple(
                    value for value in active_indices if value in candidate_indices
                )
            total_count = int(getattr(geometry, "total_coordinates"))
            selected_candidate_count = candidate_count if full_active else len(selected_indices)
            selected_energy_applicable = _report_value(
                getattr(self, "_selected_mean_energy_fraction_applicable_device", None)
            )
            selection_report.update({
                "selector": getattr(selector, "selector_name", ""),
                "requested_active_ratio": getattr(getattr(self, "_options", None), "active_ratio", None),
                "requested_active_count": getattr(getattr(self, "_options", None), "active_count", None),
                "candidate_coordinate_count": candidate_count,
                "max_unit_coordinate_cost": getattr(
                    selector,
                    "max_unit_coordinate_cost",
                    max((int(unit.coordinate_cost) for unit in geometry.units), default=1),
                ),
                "selected_candidate_coordinate_count": selected_candidate_count,
                "forced_active_coordinate_count": forced_count,
                "active_coordinate_count": active_count,
                "dormant_coordinate_count": dormant_count,
                "actual_candidate_a_t": (
                    None if candidate_count == 0 else selected_candidate_count / candidate_count
                ),
                "functional_a_t": None if total_count == 0 else active_count / total_count,
                "available_for_CAT": None if total_count == 0 else candidate_count / total_count,
                "flat_indices_selected": None if active_indices is None else list(active_indices),
                "candidate_flat_indices_selected": selected_indices,
                "selected_mean_energy_fraction": (
                    _report_value(getattr(self, "_selected_mean_energy_fraction_device", None))
                    if selected_energy_applicable is True else None
                ),
                "selected_mean_energy_fraction_applicable": selected_energy_applicable,
                "variance_mass_selected": None,
                "selector_score_semantics": (
                    getattr(diagnostics, "selector_score_semantics", None)
                    if diagnostics is not None else None
                ),
            })
            selection_report.update(
                variance_mass_report(
                    estimator,
                    getattr(selector, "selector_name", ""),
                    diagnostics,
                    fidelity_device=getattr(self, "_selected_variance_fidelity_device", None),
                )
            )
            selector_unit = getattr(selector, "selector_unit", None)
            if selector_unit is not None and selector_unit not in {"coordinate", "flat_parameter"}:
                selection_report.update(
                    {
                        "aggregate_selector_kind": selector_unit,
                        "aggregate_ids_selected": _report_value(
                            getattr(diagnostics, "aggregate_ids_selected", ())
                        ) if diagnostics is not None else [],
                        "aggregate_count_selected": len(
                            getattr(diagnostics, "aggregate_ids_selected", ())
                        ) if diagnostics is not None else 0,
                    }
                )
            for name in (
                "whole_unit_overshoot_count",
                "whole_unit_overshoot_reason",
                "selected_unit_ids",
            ):
                if diagnostics is not None and hasattr(diagnostics, name):
                    selection_report[name] = _report_value(getattr(diagnostics, name))

        operations: dict[str, Any] = {}
        if diagnostics is not None and hasattr(diagnostics, "operation_counts_device"):
            counts = getattr(diagnostics, "operation_counts_device")
            if counts is not None:
                operations["selector"] = _report_value(counts)
        first_failed_step = int(self._first_failed_step_device.item())
        if self._host_failed_step >= 0:
            first_failed_step = (self._host_failed_step if first_failed_step < 0
                                 else min(first_failed_step, self._host_failed_step))
        payload = {
            "completed_global_step": (
                int(self._completed_step_device.item())
            ),
            "first_failed_step": first_failed_step,
            "runtime_error": _report_error(getattr(selector, "fatal_selector_status", None)),
            "estimator_error": _report_error(
                getattr(estimator, "fatal_estimator_status", None)
            ),
            "estimator": _report_value(estimator.report() if estimator is not None else {}),
            "selection": selection_report,
            "operations": operations,
        }
        report_metadata = getattr(self, "_report_metadata", None)
        if report_metadata is not None:
            metadata = report_metadata()
            if not isinstance(metadata, Mapping):
                raise CATConfigurationError("CAT report metadata must be a mapping")
            payload.update(metadata)
        return _report_value(payload)

    def snapshot_state(self) -> Mapping[str, Any]:
        """Return owned scientific model and estimator state copies."""

        estimator = getattr(self, "_estimator", None)
        if (self._host_failed_step >= 0 or int(self._first_failed_step_device.item()) >= 0
                or int(self._selector.fatal_selector_status.item()) != 0
                or int(self._estimator.fatal_estimator_status.item()) != 0):
            raise RuntimeError("Cannot snapshot a failed CAT transaction")
        return {"model": {name: value.detach().clone() for name, value in self._geometry.parameters},
                "estimator": estimator.snapshot_state() if estimator is not None else {},
                "completed_global_step": int(self._completed_step_device.item())}

def build_cat_step(
    model: torch.nn.Module,
    *,
    options: CATOptions,
    selector: SelectorOptions,
    estimator: EstimatorOptions,
    distribution: DistributionOptions,
    loss_fn: Callable[..., Any],
    exact_values_fn: Callable[..., Any],
    recorder: StepRecorder | None = None,
) -> CATStep:
    """Build one fully allocated CAT step without executing a batch."""

    if model is None or not isinstance(options, CATOptions):
        raise TypeError("model and options are required")
    if not isinstance(selector, SelectorOptions) or not isinstance(estimator, EstimatorOptions):
        raise TypeError("selector and estimator must use their typed options")
    if not isinstance(distribution, DistributionOptions):
        raise TypeError("distribution must use DistributionOptions")
    if not callable(loss_fn) or not callable(exact_values_fn):
        raise TypeError("loss_fn and exact_values_fn must be callable")
    if options.active_ratio is None and options.active_count is None:
        raise ValueError("one active budget is required")
    if options.active_ratio is not None and options.active_count is not None:
        raise ValueError("active_ratio and active_count are mutually exclusive")
    managed_parameters = tuple(
        parameter for parameter in model.parameters() if getattr(parameter, "requires_grad", True)
    )
    if not managed_parameters:
        raise CATConfigurationError(
            "CAT requires at least one trainable parameter"
        )
    first_parameter = managed_parameters[0]
    device = first_parameter.device
    if device.type != "cuda":
        raise RuntimeError("CAT requires CUDA; CPU fallback is unsupported")
    geometry = _prepare_geometry(model, device, selector_unit=selector.unit, active_count=options.active_count)
    validate_parameter_bindings(geometry.parameter_bindings)
    candidate_budget = resolve_coordinate_budget(
        geometry,
        options.active_ratio,
        options.active_count,
    )
    active_set_regime = (
        "always_all_active"
        if candidate_budget == len(geometry.candidate_indices)
        else "may_be_partial"
    )
    if (
        active_set_regime == "may_be_partial"
        and estimator.name in {
            "lowrank_diagonal",
            "history_svd_ridge",
            "student_t_copula",
            "vine_copula",
        }
        and options.warmup_steps < 2
    ):
        raise CATConfigurationError(
            "partial learned CAT requires at least two full-active warm-up observations"
        )
    if (estimator.name == "zero" and options.optimizer is not None
            and options.optimizer.rule == "conditional_adam"
            and active_set_regime == "may_be_partial"):
        raise CATConfigurationError("Zero estimator cannot drive partial conditional_adam")
    if hasattr(model, "_bind_coordinate_data"):
        bind_coordinates = model._bind_coordinate_data
        if not callable(bind_coordinates):
            raise CATConfigurationError("model._bind_coordinate_data must be callable")
        result = bind_coordinates(geometry.parameters, geometry.offsets, geometry.component_ids,
                                  geometry.component_families, geometry.component_runs, geometry.forced_runs)
        if result is not None:
            raise CATConfigurationError("model._bind_coordinate_data must return None")
    fitted = _build_estimator_for_cat(
        estimator,
        distribution=distribution,
        dimension=geometry.total,
        device=device,
        seed=options.seed,
        expected_warmup_observations=options.warmup_steps,
        warmup_steps_configured=options.warmup_steps,
        conditional_variance=(
            options.optimizer is not None
            and options.optimizer.rule == "conditional_adam"
            and active_set_regime == "may_be_partial"
        ),
        conditional_trace=False,
        unconditional_variance=False,
        unconditional_trace=False,
        gain=False,
        active_set_regime=active_set_regime,
    )
    fatal_selector_status = fitted.runtime.fatal_selector_status
    fatal_estimator_status = fitted.fatal_estimator_status
    selector_engine = SelectorEngine(
        geometry=geometry,
        root_seed=options.seed,
        active_ratio=options.active_ratio,
        active_count=options.active_count,
        warmup_steps=int(options.warmup_steps),
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        active_indices_buffer=geometry.active_indices,
        dormant_indices_buffer=geometry.dormant_indices,
        active_count_device=geometry.active_count,
        dormant_count_device=geometry.dormant_count,
        selector_name=selector.name,
        selector_unit=selector.unit,
        schedule=selector.schedule,
    )
    native_build.ensure_lowrank_extension_loaded()
    require_registered_ops(("publish_full_active_out", "prepare_exact_output_out"))
    optimiser = _build_configured_optimiser(
        model,
        options,
        geometry,
        fatal_selector_status,
        fatal_estimator_status,
    )
    return CATStep(
        model,
        options,
        selector_engine,
        fitted,
        distribution,
        loss_fn,
        exact_values_fn,
        recorder,
        geometry,
        optimiser,

    )


def _build_configured_optimiser(
    model: torch.nn.Module,
    options: CATOptions,
    geometry: _Geometry,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
) -> Any:
    """Validate one configured rule and allocate its CAT optimiser state."""

    if options.optimizer is None:
        raise CATConfigurationError("CAT optimiser options are required")
    config = asdict(options.optimizer)
    schedule = options.optimizer.lr_schedule
    if (
        getattr(schedule, "kind", None) == "linear_warmup_epochs_cosine"
        and getattr(schedule, "warmup_optimizer_steps", None) is not None
    ):
        config["_steps_per_epoch"] = int(schedule.warmup_optimizer_steps) // int(schedule.warmup_epochs)
    config["update_rule"] = options.optimizer.rule
    rule = options.optimizer.rule
    if rule not in {"sgd", "momentum", "adamw", "conditional_adam"}:
        raise CATConfigurationError("optimizer.update_rule must select a supported CAT optimiser")
    entries = tuple(entry for entry in geometry.entries if entry.requires_grad)
    scope = options.optimizer.weight_decay_scope
    if scope == "none":
        membership = tuple(False for _ in entries)
    elif scope in {"active_only", "exact_plus_estimated_stream", "all_trainable"}:
        membership = tuple(True for _ in entries)
    else:
        groups = tuple(getattr(entry, "parameter_group", None) for entry in entries)
        if any(group not in {"decay", "no_decay"} for group in groups):
            raise CATConfigurationError("declared_parameter_group requires every managed parameter group")
        membership = tuple(group == "decay" for group in groups)
        if not any(membership) or all(membership):
            raise CATConfigurationError("declared_parameter_group requires decay and no_decay parameters")
    parameter_group_records = tuple(
        (entry.name, 1.0 if member else 0.0)
        for entry, member in zip(entries, membership, strict=True)
    )
    training = config
    common = {
        "decay_parameter_membership": membership,
        "parameter_group_records": parameter_group_records,
        "fatal_selector_status": fatal_selector_status,
        "fatal_estimator_status": fatal_estimator_status,
    }
    if rule in {"sgd", "momentum"}:
        optimiser_type = SGDOptimiser
    elif rule == "adamw":
        optimiser_type = AdamWOptimiser
    else:
        optimiser_type = ConditionalAdamOptimiser
    return optimiser_type(
        geometry.parameters,
        training,
        options.optimizer,
        geometry,
        **common,
    )
