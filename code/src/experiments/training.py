"""Sole training loop and direct instrumentation of the ten canonical sections."""

from __future__ import annotations

import math
import json
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from cat.common import CATConfigurationError
from cat.recording import CANONICAL_SECTION_IDS

from cat.diagnostics import (
    clear_verification_section_token,
    set_verification_section_token,
    variance_mass_report,
)

from .outputs import (
    OrdinaryTerminalMetadata,
    build_protocol_summary,
    build_temporal_epoch_evidence,
    record_checkpoint_metric_rows,
    snapshot_completion_rows,
    snapshot_index_rows,
    sha256_file,
    validate_vision_quality,
)
from .workloads import _StepResult

__all__ = ["CANONICAL_SECTION_IDS"]

MappingResult = dict[str, Any]


def build_optimiser(
    named_parameters: Sequence[tuple[str, torch.nn.Parameter]],
    options: Any,
    *,
    parameter_group_membership: Sequence[bool] | None = None,
) -> tuple[torch.optim.Optimizer, str]:
    """Build the pinned ordinary PyTorch optimiser from typed numerical options.

    The parameter sequence is positional.  Group membership is supplied in the
    same order and is never inferred from parameter names.
    """

    if not named_parameters:
        raise CATConfigurationError("ordinary optimiser requires managed parameters")
    if options is None:
        raise CATConfigurationError("ordinary optimiser requires typed options")
    names = tuple(str(name) for name, _ in named_parameters)
    parameters = tuple(parameter for _, parameter in named_parameters)
    if any(not isinstance(parameter, torch.nn.Parameter) for parameter in parameters):
        raise CATConfigurationError("ordinary optimiser parameters must be torch.nn.Parameter objects")
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        raise CATConfigurationError("ordinary optimiser parameters must be unique")
    if parameter_group_membership is None:
        membership = tuple(False for _ in parameters)
    else:
        membership = tuple(bool(value) for value in parameter_group_membership)
        if len(membership) != len(parameters):
            raise CATConfigurationError("parameter-group membership must match managed parameters")
    scope = str(options.weight_decay_scope)
    if scope not in {"none", "active_only", "exact_plus_estimated_stream", "all_trainable", "declared_parameter_group"}:
        raise CATConfigurationError(f"unsupported weight-decay scope: {scope!r}")
    if scope == "declared_parameter_group" and (not any(membership) or all(membership)):
        raise CATConfigurationError("declared_parameter_group must contain two non-empty groups")
    if scope == "none":
        if any(membership):
            raise CATConfigurationError("weight-decay membership must be empty for scope='none'")
    elif scope in {"active_only", "exact_plus_estimated_stream", "all_trainable"}:
        if not all(membership):
            raise CATConfigurationError("weight-decay membership must cover all parameters for this scope")
    offsets: list[tuple[int, int, bool]] = []
    offset = 0
    for parameter, member in zip(parameters, membership, strict=True):
        stop = offset + int(parameter.numel())
        offsets.append((offset, stop, member))
        offset = stop
    actual_groups = tuple(
        (name, 1.0 if member else 0.0)
        for (name, _), member in zip(named_parameters, membership, strict=True)
    )
    rule = str(options.rule)
    mode = str(options.weight_decay_mode)
    if mode not in {"none", "coupled", "decoupled"}:
        raise CATConfigurationError(f"unsupported weight-decay mode: {mode!r}")
    if mode == "decoupled" and rule not in {"adamw", "conditional_adam"}:
        raise CATConfigurationError("decoupled weight decay requires an Adam-family optimiser")
    if mode == "coupled" and rule not in {"sgd", "momentum"}:
        raise CATConfigurationError("coupled weight decay requires SGD or momentum")
    decay = float(options.weight_decay)
    if not math.isfinite(decay) or decay < 0.0:
        raise CATConfigurationError("weight decay must be finite and nonnegative")
    if mode == "none" and decay != 0.0:
        raise CATConfigurationError("zero weight-decay mode requires zero weight decay")
    if rule not in {"sgd", "momentum", "adamw", "conditional_adam"}:
        raise CATConfigurationError(f"unsupported ordinary update rule: {rule!r}")
    learning_rate = float(options.learning_rate)
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise CATConfigurationError("ordinary optimiser learning rate must be finite and positive")
    groups: list[dict[str, Any]]
    if scope == "declared_parameter_group":
        groups = [
            {"params": [parameter for parameter, member in zip(parameters, membership, strict=True) if member]},
            {"params": [parameter for parameter, member in zip(parameters, membership, strict=True) if not member]},
        ]
    else:
        groups = [{"params": list(parameters)}]
    for group in groups:
        if not group["params"]:
            raise CATConfigurationError("ordinary optimiser groups must be non-empty")
    group_decay = (
        (decay if membership_value else 0.0)
        for membership_value in ((True, False) if scope == "declared_parameter_group" else (True,))
    )
    for group, value in zip(groups, group_decay, strict=True):
        group["weight_decay"] = value if mode == "decoupled" else 0.0
    if rule in {"sgd", "momentum"}:
        momentum = 0.0 if rule == "sgd" else float(options.momentum or 0.0)
        if not 0.0 <= momentum < 1.0:
            raise CATConfigurationError("SGD momentum must be in [0, 1)")
        optimiser = torch.optim.SGD(
            groups,
            lr=learning_rate,
            momentum=momentum,
            dampening=0.0,
            weight_decay=0.0,
            nesterov=False,
            maximize=False,
            foreach=False,
            differentiable=False,
            fused=False,
        )
    else:
        beta1 = float(options.beta1 or 0.9)
        beta2 = float(options.beta2 or 0.999)
        eps = float(options.eps or 1.0e-8)
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0 and eps > 0.0):
            raise CATConfigurationError("AdamW betas and epsilon are invalid")
        optimiser = torch.optim.AdamW(
            groups,
            lr=learning_rate,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=0.0,
            amsgrad=False,
            maximize=False,
            foreach=False,
            capturable=False,
            differentiable=False,
            fused=False,
        )
    # PyTorch normally allocates optimiser state on the first step.  The
    # protocol requires this state to exist before the first measured batch.
    for parameter in parameters:
        state = optimiser.state[parameter]
        if rule == "momentum":
            state["momentum_buffer"] = torch.zeros_like(parameter)
        elif rule in {"adamw", "conditional_adam"}:
            state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
            state["exp_avg"] = torch.zeros_like(parameter)
            state["exp_avg_sq"] = torch.zeros_like(parameter)
    optimiser.cat_implementation_tag = "torch_pinned_optimiser_v1"
    optimiser.cat_ordered_parameter_groups = actual_groups
    optimiser.cat_parameter_names = names
    return optimiser, str(optimiser.cat_implementation_tag)


@dataclass(frozen=True)
class DenseTrainingStep:
    """Execute the ten dense sections using setup-owned workload and optimiser state."""

    config: Any
    workload: Any
    runtime: Any
    optimiser: Any

    def data_to_device(self, state: _TrainingStepState) -> Any:
        """Move the current batch to the workload device and return it."""
        return self.workload.data_to_device(state.batch, step=state.step)

    def forward(self, state: _TrainingStepState) -> Any:
        """Return predictions for the selected coordinates and current batch."""
        return self.workload.forward(state.selection, state.batch, step=state.step)

    def loss(self, state: _TrainingStepState) -> Any:
        """Return the workload loss for the current prediction and batch."""
        return self.workload.loss(state.prediction, state.batch, step=state.step)

    def exact_values(self, state: _TrainingStepState) -> Any:
        """Acquire exact values and return the evidence."""
        return self.workload.acquire_exact(state.selection, state.loss, step=state.step)

    def optimizer_state(self, state: _TrainingStepState) -> None:
        """Prepare optimiser state from exact and estimated values."""
        self.workload.prepare_optimizer_state(
                                            state.selection, state.exact_active,
                                            state.estimate, step=state.step,
                                            )

    def apply_update(self, state: _TrainingStepState) -> _StepResult:
        """Apply exact and estimated values before any observation is committed."""
        result = self.workload.apply_update(
                                state.selection, state.exact_active,
                                state.estimate, step=state.step,
                                )
        if result is None:
            raise RuntimeError("workload apply_update must return its completed operation result")
        return result

    def select_active(self, state: _TrainingStepState) -> None:
        """Leave model-owned seeded dropout to its explicit forward call."""
        return None

    def prepare_exact_values(self, state: _TrainingStepState) -> Any:
        """Return the dense exact evidence without CAT packing."""
        return state.exact

    def estimate_dormant(self, state: _TrainingStepState) -> None:
        """Dense training has no dormant estimate."""
        return None

    def observe_active(self, state: _TrainingStepState) -> None:
        """Dense training has no estimator state to observe."""
        return None



@dataclass
class CATTrainingStep:
    """Submit each batch to the setup-owned public CAT step."""

    config: Any
    workload: Any
    cat_step: Any
    optimiser: Any
    recorder: Any | None = None

    def __post_init__(self) -> None:
        """Initialise operations resolved by the outer setup boundary."""

        self._prepare_batch: Callable[..., Any] | None = None
        self._recorder_for_batch: Callable[[Any], Any] | None = None
        self._cat_step_for_batch: Callable[[Any], Any] | None = None

    def step(
        self,
        batch: Any,
        *,
        global_step: int,
        recorder: Any | None = None,
        federated: bool = False,
    ) -> Any:
        """Execute one complete CAT transaction through the public boundary."""
        if federated:
            if self._recorder_for_batch is None:
                raise RuntimeError("federated CAT recorder resolver must be bound during setup")
            bound_recorder = self._recorder_for_batch(batch)
        else:
            bound_recorder = self.recorder
        if bound_recorder is None:
            raise RuntimeError("CAT recorder must be bound during workload construction")
        if federated:
            if bound_recorder.recorder is not recorder:
                raise RuntimeError("federated CAT binding does not own the training recorder")
            local_step = batch.local_successful_step
            bound_recorder.prepare(physical_step=global_step, client_id=batch.client_id,
                                   local_step=local_step)
        else:
            if bound_recorder is not recorder:
                raise RuntimeError("training recorder does not match the CAT construction recorder")
            local_step = global_step
        prepared_batch = (
            self._prepare_batch(batch, step=local_step)
            if self._prepare_batch is not None
            else batch
        )
        return self.cat_step.step(prepared_batch, global_step=local_step)


@dataclass
class _TrainingStepState:
    """Mutable state for one ordinary training-step transaction.

    Args:
        workload: Workload object that owns data, forward, loss, gradient, and update calls.
        batch: Current batch payload before or after device movement.
        step: Zero-based optimiser step.
        recorder: Ordinary recorder that observes section and estimator timing.
        resolved_step: Dense or CAT operations resolved before measured sections start.
        selection: Active-coordinate selection produced by the runtime.
        prediction: Workload prediction for the current batch.
        loss: Workload loss for the current prediction.
        exact: Exact active-gradient evidence before runtime packing.
        exact_active: Exact active update payload after runtime packing.
        estimate: Dormant estimate payload.

    Returns:
        A mutable carrier used only by module-level section body functions.
    """

    workload: Any
    batch: Any
    step: int
    recorder: Any
    resolved_step: DenseTrainingStep | CATTrainingStep
    step_flops_provider: Callable[..., Any] | None = None
    native_control: Any | None = None
    selection: Any = None
    prediction: Any = None
    loss: Any = None
    exact: Any = None
    exact_active: Any = None
    estimate: Any = None
    update_result: _StepResult | Any = None


def _note_cleanup_failure(primary: BaseException, operation: str, error: BaseException) -> None:
    """Attach cleanup evidence without replacing the primary exception."""

    try:
        message = str(error)
    except BaseException:
        message = "exception message unavailable because formatting failed"
    try:
        try:
            notes = BaseException.__getattribute__(primary, "__notes__")
        except AttributeError:
            notes = []
        if not isinstance(notes, list):
            if isinstance(notes, str):
                notes = [notes]
            elif isinstance(notes, tuple):
                notes = [note for note in notes if isinstance(note, str)]
            else:
                notes = []
            BaseException.__setattr__(primary, "__notes__", notes)
        BaseException.add_note(primary, f"{operation}: {type(error).__name__}: {message}")
    except BaseException:
        pass


def run_step_transaction(
    *,
    workload: Any,
    batch: Any,
    step: int,
    recorder: Any,
    resolved_step: DenseTrainingStep | CATTrainingStep,
    step_flops_provider: Callable[..., Any] | None = None,
    native_control: Any | None = None,
) -> MappingResult:
    """Execute one predict-before-commit transaction in canonical section order.

    Args:
        workload: Workload object for one optimiser transaction.
        batch: Raw batch payload for this transaction.
        step: Zero-based optimiser step.
        recorder: Ordinary recorder that owns section state.
        resolved_step: Dense or CAT operations resolved outside measured bodies.

    Returns:
        Mapping with prediction, loss, selection, exact active payload, and estimate.
    """

    recorder.begin_step(step)
    state = _TrainingStepState(
        workload=workload,
        batch=batch,
        step=step,
        recorder=recorder,
        resolved_step=resolved_step,
        step_flops_provider=step_flops_provider,
        native_control=native_control,
    )
    current_section: str | None = None
    try:
        current_section = "data_to_device"
        state.batch = _run_section(
            recorder,
            current_section,
            step,
            resolved_step.data_to_device,
            state,
        )

        current_section = "select_active"
        state.selection = _run_section(recorder, current_section, step, resolved_step.select_active, state)

        current_section = "forward"
        state.prediction = _run_section(
            recorder,
            current_section,
            step,
            resolved_step.forward,
            state,
        )

        current_section = "loss"
        state.loss = _run_section(
            recorder,
            current_section,
            step,
            resolved_step.loss,
            state,
        )

        current_section = "exact_values"
        state.exact = _run_section(recorder, current_section, step, resolved_step.exact_values, state)

        current_section = "prepare_exact_values"
        state.exact_active = _run_section(
            recorder,
            current_section,
            step,
            resolved_step.prepare_exact_values,
            state,
        )

        current_section = "estimate_dormant"
        state.estimate = _run_section(
            recorder,
            current_section,
            step,
            resolved_step.estimate_dormant,
            state,
        )

        current_section = "optimizer_state"
        _run_section(
            recorder,
            current_section,
            step,
            resolved_step.optimizer_state,
            state,
        )

        current_section = "apply_update"
        state.update_result = _run_section(
            recorder,
            current_section,
            step,
            resolved_step.apply_update,
            state,
        )

        current_section = "observe_active"
        _run_section(recorder, current_section, step, resolved_step.observe_active, state)
    except BaseException as primary_error:
        try:
            recorder.end_step(step, outcome="failed")
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "failed step close", cleanup_error)
        raise

    recorder.end_step(step, outcome="completed")
    examples, tokens = _work_counts(state.workload, state.batch)
    recorder.record_completed_work(step=step, examples=examples, tokens=tokens)
    return {
        "prediction": state.prediction,
        "loss": state.loss,
        "selection": state.selection,
        "exact_active": state.exact_active,
        "estimate": state.estimate,
    }


def _run_section(
    recorder: Any,
    section: str,
    step: int,
    body: Callable[..., Any],
    state: _TrainingStepState | None = None,
) -> Any:
    """Run one measured canonical section and clear its verification token.

    Args:
        recorder: Ordinary recorder with section begin and end methods.
        section: Canonical section identifier.
        step: Zero-based optimiser step.
        body: Zero-argument body, or one-argument body when ``state`` is supplied.
        state: Optional training-step state for resolved module-level bodies.

    Returns:
        The value returned by ``body``.
    """

    set_verification_section_token(step, section)
    try:
        recorder.begin_section(section, step)
    except BaseException as primary_error:
        try:
            clear_verification_section_token()
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "token clear", cleanup_error)
        raise
    try:
        if state is None:
            value = body()
        else:
            value = body(state)
        if section == "loss" and isinstance(value, torch.Tensor):
            detached_loss = value.detach()
            if detached_loss.numel() == 1:
                detached_loss = detached_loss.reshape(())
            recorder.write_value("train_loss", detached_loss)
        if section == "observe_active" and state is not None:
            examples, _ = _work_counts(state.workload, state.batch)
            recorder.record_calculated_step_flops(
                step=step,
                examples=examples,
                runtime=state.resolved_step.runtime,
                selection=state.selection,
                estimate=state.estimate,
                step_flops_provider=state.step_flops_provider,
                flop_facts=(
                    getattr(state.update_result, "flop_facts", None)
                    if getattr(state.update_result, "successful_commit", False)
                    else None
                ),
                allow_missing_provider=True,
            )
            recorder.record_language_activity(
                state.workload,
                state.batch,
                selection=state.selection,
                global_step=step,
            )
            if state.native_control is not None:
                state.native_control.commit(step)
    except BaseException as primary_error:
        try:
            recorder.end_section(section, step, outcome="failed")
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "failed section close", cleanup_error)
        try:
            clear_verification_section_token()
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "token clear", cleanup_error)
        raise
    try:
        recorder.end_section(section, step, outcome="completed")
    except BaseException as primary_error:
        try:
            clear_verification_section_token()
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "token clear", cleanup_error)
        raise
    else:
        clear_verification_section_token()
    return value


def resolve_training_step(
                        config: Any,
                        workload: Any,
                        cat_step: Any | None,
                        optimiser: Any,
                        recorder: Any | None = None,
                        ) -> DenseTrainingStep | CATTrainingStep:
    """Resolve the concrete training class once, before batch iteration starts."""
    required = () if cat_step is not None else (
        "data_to_device",
        "forward",
        "loss",
        "acquire_exact",
        "prepare_optimizer_state",
        "apply_update",
    )
    for name in required:
        operation = getattr(workload, name, None)
        if not callable(operation):
            raise TypeError(f"workload must provide callable {name}")
    if cat_step is None:
        return DenseTrainingStep(config, workload, cat_step, optimiser)
    cat_step_operation = getattr(cat_step, "step", None)
    if not callable(cat_step_operation):
        raise TypeError("CAT step must provide callable step")
    return CATTrainingStep(config, workload, cat_step, optimiser, recorder)


def run_training(
    *,
    workload: Any,
    batches: Iterable[Any],
    recorder: Any,
    runtime: Any | None = None,
    cat_step: Any | None = None,
    cat_step_for_batch: Callable[..., Any] | None = None,
    step_flops_provider: Callable[..., Any] | None = None,
    terminal_metadata: OrdinaryTerminalMetadata | None = None,
    planned_steps: int | None = None,
    snapshot_after_steps: Mapping[int, Any] | None = None,
    snapshot_writer: Callable[..., Any] | None = None,
    generated_dense: bool = False,
    progress_sink: Callable[[int], None] | None = None,
) -> MappingResult:
    """Run one complete trajectory from step zero; interrupted runs never resume."""

    if planned_steps is None:
        planned_steps = _planned_optimizer_steps(
            getattr(recorder, "config", None),
            workload,
        )
    if planned_steps < 0:
        raise ValueError("planned_steps must be non-negative")
    snapshot_after_steps = dict(snapshot_after_steps or {})
    deferred_final_snapshot: tuple[int, Any] | None = None
    epoch_diagnostics = _temporal_fill_epoch_diagnostics_enabled(workload, recorder)
    epoch_steps = _epoch_step_count(workload) if epoch_diagnostics else None
    temporal_epochs: dict[tuple[int, str], tuple[int, float]] = {}
    resolved_step = resolve_training_step(
        getattr(recorder, "config", None),
        workload,
        cat_step if cat_step is not None else runtime,
        getattr(workload, "optimiser", None),
    )
    if isinstance(resolved_step, CATTrainingStep):
        resolved_step.recorder = recorder
        resolved_step._execution_report = resolved_step.cat_step.report
        prepare_batch = getattr(workload, "data_to_device", None)
        if prepare_batch is not None and not callable(prepare_batch):
            raise TypeError("workload data_to_device must be callable when provided")
        resolved_step._prepare_batch = prepare_batch
        recorder_for_batch = getattr(workload, "cat_recorder_for_batch", None)
        if recorder_for_batch is not None and not callable(recorder_for_batch):
            raise TypeError("workload cat_recorder_for_batch must be callable when provided")
        resolved_step._recorder_for_batch = recorder_for_batch
    if cat_step_for_batch is not None and not callable(cat_step_for_batch):
        raise TypeError("workload cat_step_for_batch must be callable when provided")
    if cat_step_for_batch is None:
        cat_step_for_batch = getattr(workload, "cat_step_for_batch", None)
        if cat_step_for_batch is not None and not callable(cat_step_for_batch):
            raise TypeError("workload cat_step_for_batch must be callable when provided")
    if isinstance(resolved_step, CATTrainingStep):
        resolved_step._cat_step_for_batch = cat_step_for_batch
    record_completed_cat_step = getattr(workload, "record_completed_cat_step", None)
    if record_completed_cat_step is not None and not callable(record_completed_cat_step):
        raise TypeError("workload record_completed_cat_step must be callable when provided")
    if step_flops_provider is None:
        step_flops_provider = getattr(workload, "step_flops", None)
    if step_flops_provider is not None and not callable(step_flops_provider):
        raise TypeError("workload step_flops must be callable when provided")
    federated_snapshot_confirm = getattr(workload, "federated_snapshot_confirm", None)
    federated_snapshot_rollback = getattr(workload, "federated_snapshot_rollback", None)
    federated_evidence = getattr(workload, "federated_evidence", None)
    if federated_evidence is not None and not callable(federated_evidence):
        raise TypeError("workload federated_evidence must be callable when provided")
    for name, operation in (
        ("federated_snapshot_confirm", federated_snapshot_confirm),
        ("federated_snapshot_rollback", federated_snapshot_rollback),
    ):
        if operation is not None and not callable(operation):
            raise TypeError(f"workload {name} must be callable when provided")
    completed_steps = 0
    if (generated_dense
            and isinstance(resolved_step, DenseTrainingStep)
            and resolved_step.runtime is None
            and getattr(workload, "native_control", None) is None):
        bind_generated = getattr(recorder, "bind_generated_dense_reader", None)
        if callable(bind_generated):
            bind_generated(lambda: completed_steps)
    checkpoint_runtime = (
        resolved_step.cat_step
        if isinstance(resolved_step, CATTrainingStep)
        else resolved_step.runtime
    )
    student_guard_receipts = None
    cat_warmup_steps = 0
    cat_estimator_name: str | None = None
    check_route_statuses = getattr(recorder, "_check_route_statuses", None)
    if check_route_statuses is not None and not callable(check_route_statuses):
        raise TypeError("recorder._check_route_statuses must be callable when provided")
    final_evidence = getattr(recorder, "record_final_runtime_evidence", None)
    if final_evidence is not None and not callable(final_evidence):
        raise TypeError("recorder.record_final_runtime_evidence must be callable when provided")
    metadata = getattr(workload, "metadata", {})
    range_guard = metadata.get("student_warmup_range_guard") if isinstance(metadata, Mapping) else None
    if isinstance(resolved_step, CATTrainingStep):
        bind_cat_capacity = getattr(recorder, "bind_cat_capacity", None)
        cat_setup_report = resolved_step.cat_step.report()
        recorder_config = getattr(recorder, "config", None)
        cat_config = getattr(recorder_config, "cat", None)
        setup_warmup_steps = getattr(cat_config, "warmup_steps", 0)
        if type(setup_warmup_steps) is int and setup_warmup_steps >= 0:
            cat_warmup_steps = setup_warmup_steps
        setup_estimator_report = cat_setup_report.get("estimator", {})
        if isinstance(setup_estimator_report, Mapping):
            setup_name = setup_estimator_report.get("estimator_name")
            if isinstance(setup_name, str):
                cat_estimator_name = setup_name
            setup_warmup_steps = setup_estimator_report.get("warmup_steps")
            if not isinstance(setup_warmup_steps, int):
                setup_warmup_steps = setup_estimator_report.get("warmup_steps_configured")
            if type(setup_warmup_steps) is int and setup_warmup_steps >= 0:
                cat_warmup_steps = setup_warmup_steps
        cat_selection_report = cat_setup_report.get("selection", {})
        selected_index_capacity = cat_selection_report.get("selected_index_capacity")
        energy_applicable = cat_selection_report.get("energy_applicable") is True
        if callable(bind_cat_capacity) and type(selected_index_capacity) is int:
            capacity_kwargs = {"energy_applicable": energy_applicable}
            if cat_setup_report:
                capacity_kwargs["setup_report"] = cat_setup_report
            bind_cat_capacity(selected_index_capacity, **capacity_kwargs)
        bind_report = getattr(recorder, "bind_cat_execution_report", None)
        if not callable(bind_report):
            bind_report = getattr(recorder, "bind_execution_report", None)
        report = resolved_step._execution_report
        federated_report = getattr(workload, "federated_execution_report", None)
        if callable(bind_report) and callable(federated_report):
            bind_report(federated_report)
        elif callable(bind_report):
            bind_report(report)
        bind_cat_diagnostic_builder = getattr(recorder, "bind_cat_diagnostic_builder", None)
        if callable(bind_cat_diagnostic_builder):
            bind_cat_diagnostic_builder(
                lambda *, runtime, step, selection: _record_selected_energy_metric_row(
                    recorder=recorder,
                    runtime=runtime,
                    step=step,
                    selection=selection,
                )
            )
    else:
        native_control = getattr(workload, "native_control", None)
        bind_report = getattr(recorder, "bind_native_dense_report" if native_control is not None
                              else "bind_execution_report", None)
        report = getattr(native_control if native_control is not None else resolved_step.runtime,
                         "report", None)
        if callable(bind_report) and callable(report):
            bind_report(report)
    recorder.begin_trajectory()
    last_result: MappingResult = {}
    try:
        for step, batch in enumerate(batches):
            if planned_steps == 0:
                raise RuntimeError("zero planned steps require an empty train loader")
            if step >= planned_steps:
                raise RuntimeError("batch iterator exceeded the resolved optimizer-step plan")
            if isinstance(resolved_step, CATTrainingStep):
                if resolved_step._cat_step_for_batch is not None:
                    owner = resolved_step._cat_step_for_batch(batch)
                    prepare_batch = resolved_step._prepare_batch
                    recorder_for_batch = resolved_step._recorder_for_batch
                    cat_step_for_batch_owner = resolved_step._cat_step_for_batch
                    resolved_step = CATTrainingStep(
                        resolved_step.config,
                        workload,
                        owner,
                        getattr(owner, "optimiser", None),
                        recorder,
                    )
                    resolved_step._prepare_batch = prepare_batch
                    resolved_step._recorder_for_batch = recorder_for_batch
                    resolved_step._cat_step_for_batch = cat_step_for_batch_owner
                    resolved_step._execution_report = owner.report
                outputs = resolved_step.step(
                    batch,
                    global_step=step,
                    recorder=recorder,
                    federated=cat_step_for_batch is not None,
                )
                last_result = {
                    "prediction": outputs.prediction,
                    "loss": outputs.loss,
                    "selection": None,
                    "exact_active": None,
                    "estimate": None,
                }
                examples, tokens = _work_counts(workload, batch)
                recorder.record_language_activity(
                    workload,
                    batch,
                    selection=None,
                    global_step=step,
                )
                recorder.record_completed_work(step=step, examples=examples, tokens=tokens)
                recorder.record_completed_cat_step(
                    step=step,
                    examples=examples,
                    step_flops_provider=step_flops_provider,
                )
                if record_completed_cat_step is not None:
                    record_completed_cat_step(step=step, recorder=recorder)
            else:
                last_result = _run_step_transaction(
                    workload=workload,
                    batch=batch,
                    step=step,
                    recorder=recorder,
                    resolved_step=resolved_step,
                    step_flops_provider=step_flops_provider,
                    native_control=native_control,
                )
            completed_steps = step + 1
            if progress_sink is not None:
                progress_sink(completed_steps)
            warmup_boundary_seconds = None
            if isinstance(resolved_step, CATTrainingStep):
                if completed_steps == cat_warmup_steps and (callable(range_guard) or cat_estimator_name == "student_t_copula"):
                    if callable(range_guard):
                        guard_status = range_guard()
                        if (not isinstance(guard_status, tuple) or len(guard_status) != 2
                                or not all(isinstance(status, torch.Tensor) for status in guard_status)):
                            raise RuntimeError(
                                "Student warmup guard must return selector and estimator status tensors"
                            )
                        selector_status, estimator_status = guard_status
                        if selector_status.device != estimator_status.device:
                            raise RuntimeError("Student warmup statuses must share the guard device")
                        selector_receipt = torch.empty_like(selector_status)
                        estimator_receipt = torch.empty_like(estimator_status)
                        selector_receipt.copy_(selector_status, non_blocking=True)
                        estimator_receipt.copy_(estimator_status, non_blocking=True)
                        student_guard_receipts = (selector_receipt, estimator_receipt)
                        warmup_boundary_seconds = float(
                            recorder.student_warmup_boundary(
                                completed_steps, selector_receipt, estimator_receipt,
                            )
                        )
                    else:
                        warmup_boundary_seconds = float(recorder.snapshot_boundary())
                    execution_report = _raise_if_deferred_cat_failure(
                        resolved_step._execution_report, check_route_statuses
                    )
                    if cat_estimator_name == "student_t_copula":
                        estimator_report = execution_report.get("estimator")
                        if not isinstance(estimator_report, Mapping) or estimator_report.get("fit_ready") is not True:
                            raise RuntimeError("Student estimator warmup has no complete finite fit")
            if epoch_diagnostics:
                assert epoch_steps is not None
                if completed_steps % epoch_steps == 0:
                    epoch_losses = recorder.materialize_temporal_losses(
                        completed_steps - epoch_steps,
                        completed_steps,
                    )
                    if not epoch_losses:
                        raise RuntimeError("temporal-fill epoch evidence requires completed losses")
                    epoch = completed_steps // epoch_steps
                    temporal_epochs[(completed_steps, f"epoch_{epoch}")] = (
                        epoch, sum(epoch_losses) / len(epoch_losses)
                    )
            if snapshot_writer is not None and completed_steps in snapshot_after_steps:
                role = snapshot_after_steps[completed_steps]
                if terminal_metadata is None:
                    raise RuntimeError("scientific snapshot writing requires terminal metadata")
                if completed_steps == planned_steps:
                    deferred_final_snapshot = (completed_steps, role)
                else:
                    if isinstance(resolved_step, CATTrainingStep):
                        _raise_if_deferred_cat_failure(
                            resolved_step._execution_report, check_route_statuses
                        )
                    cumulative_seconds = (warmup_boundary_seconds if warmup_boundary_seconds is not None
                                          else float(recorder.snapshot_boundary()))
                    from time import perf_counter

                    completion_start = perf_counter()
                    snapshot_entry = snapshot_writer(
                        result_dir=recorder.result_dir,
                        global_step=completed_steps,
                        epoch=role,
                        resolved_toml_sha256=terminal_metadata.provenance["resolved_toml_sha256"],
                        cumulative_training_wall_time_seconds=cumulative_seconds,
                    )
                    completion_elapsed = perf_counter() - completion_start
                    recorder.record_snapshot_completion(
                        snapshot_entry,
                        completed_global_step=completed_steps,
                        checkpoint_id=str(role),
                        cumulative_training_wall_time_seconds=cumulative_seconds,
                        checkpoint_artifact_completion_elapsed_seconds=completion_elapsed,
                        runtime=checkpoint_runtime,
                    )
                    if federated_snapshot_confirm is not None:
                        federated_snapshot_confirm()
        if completed_steps != planned_steps:
            raise RuntimeError(
                f"trajectory completed {completed_steps} steps but resolved plan requires {planned_steps}"
            )
        if isinstance(resolved_step, CATTrainingStep):
            _raise_if_deferred_cat_failure(
                resolved_step._execution_report, check_route_statuses
            )
        recorder.end_trajectory(outcome="completed")
    except BaseException as primary_error:
        if federated_snapshot_rollback is not None:
            try:
                federated_snapshot_rollback()
            except BaseException as cleanup_error:
                _note_cleanup_failure(primary_error, "federated snapshot rollback", cleanup_error)
        try:
            recorder.abort_active_ranges()
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "active range abort", cleanup_error)
        try:
            recorder.end_trajectory(outcome="failed")
        except BaseException as cleanup_error:
            _note_cleanup_failure(primary_error, "failed trajectory close", cleanup_error)
        raise

    if deferred_final_snapshot is not None:
        if terminal_metadata is None:
            raise RuntimeError("final scientific snapshot requires terminal metadata")
        from time import perf_counter

        step, role = deferred_final_snapshot
        cumulative_seconds = float(recorder.snapshot_boundary())
        completion_start = perf_counter()
        try:
            snapshot_entry = snapshot_writer(
                result_dir=recorder.result_dir,
                global_step=step,
                epoch=role,
                resolved_toml_sha256=terminal_metadata.provenance["resolved_toml_sha256"],
                cumulative_training_wall_time_seconds=cumulative_seconds,
            )
            completion_elapsed = perf_counter() - completion_start
            recorder.record_snapshot_completion(
                snapshot_entry,
                completed_global_step=step,
                checkpoint_id=str(role),
                cumulative_training_wall_time_seconds=cumulative_seconds,
                checkpoint_artifact_completion_elapsed_seconds=completion_elapsed,
                runtime=checkpoint_runtime,
            )
            if federated_snapshot_confirm is not None:
                federated_snapshot_confirm()
        except BaseException as primary_error:
            if federated_snapshot_rollback is not None:
                try:
                    federated_snapshot_rollback()
                except BaseException as cleanup_error:
                    _note_cleanup_failure(primary_error, "federated snapshot rollback", cleanup_error)
            raise

    terminal_metrics: Mapping[str, Any] | None = None
    from .measurements import UnifiedMeasurements

    if isinstance(recorder, UnifiedMeasurements) and terminal_metadata is not None:
        terminal_metrics = {}
        if getattr(workload, "evaluator", None) is not None:
            terminal_metrics = workload.evaluator()
        extra_metrics = workload.evaluate_after_training_range(
            result_dir=recorder.result_dir,
            terminal_metadata=terminal_metadata,
            completed_steps=completed_steps,
        )
        if not isinstance(extra_metrics, Mapping):
            raise RuntimeError("workload.evaluate_after_training_range must return a mapping")
        from .workloads import is_vision_epoch_config
        vision_epoch = is_vision_epoch_config(getattr(recorder, "config", None))
        terminal_metrics = build_protocol_summary(
            terminal_metrics=terminal_metrics,
            extra_metrics=extra_metrics,
            completed_steps=completed_steps,
            vision_epoch=vision_epoch,
            temporal_epochs=temporal_epochs if epoch_diagnostics else None,
            recorder=recorder,
        )
        additional_artifacts = getattr(workload, "additional_artifacts", ())
        post_range_artifacts = terminal_metrics.get("_additional_artifacts", ())
        if post_range_artifacts is None:
            post_range_artifacts = ()
        if isinstance(post_range_artifacts, str) or not isinstance(post_range_artifacts, Iterable):
            raise RuntimeError("_additional_artifacts must be a sequence of relative file paths")
        if isinstance(additional_artifacts, str) or not isinstance(additional_artifacts, Sequence):
            raise RuntimeError("workload.additional_artifacts must be a sequence of relative file paths")
        merged_artifacts = tuple(dict.fromkeys([*post_range_artifacts, *additional_artifacts]))
        if merged_artifacts:
            terminal_metrics = {
                **dict(terminal_metrics),
                "_additional_artifacts": merged_artifacts,
            }
    evidence_runtime = cat_step if cat_step is not None else runtime
    cat_summary = _runtime_summary(evidence_runtime)
    if final_evidence is not None:
        final_evidence(evidence_runtime, completed_global_step=completed_steps)
    if terminal_metrics is None:
        terminal_metrics = {"_dense_guard": cat_summary.get("dense_guard")}
    else:
        terminal_metrics = dict(terminal_metrics)
        if cat_summary:
            terminal_metrics.setdefault("_cat_runtime_summary", cat_summary)
            terminal_metrics.setdefault("_dense_guard", cat_summary.get("dense_guard"))

    config = getattr(recorder, "config", None)
    if (terminal_metadata is not None and getattr(getattr(config, "control", None), "kind", None) == "teacher_prerequisite"
            and getattr(getattr(config, "use_case", None), "protocol_id", None) == "cifar10_kd"):
        from .workloads import vision_config_steps_per_epoch
        from .workloads.cifar10 import verified_teacher_final_snapshot

        full_steps = vision_config_steps_per_epoch(config) * int(config.training.epochs)
        if completed_steps == full_steps:
            final_snapshot, _ = verified_teacher_final_snapshot(
                config, Path(recorder.result_dir), completed_steps, terminal_metadata.provenance,
            )
            terminal_metadata = replace(
                terminal_metadata,
                provenance={**terminal_metadata.provenance, "teacher_final_snapshot": final_snapshot},
            )
    finalize = getattr(recorder, "finalize", None)
    if callable(finalize):
        finalize(terminal_metadata=terminal_metadata, terminal_metrics=terminal_metrics)
        # Direct bounded producer harnesses also own terminal status publication.
        # Keep the stored value as the last completed zero-based optimiser step.
        if terminal_metadata is not None and federated_evidence is None:
            from .outputs import write_ordinary_status
            status_path = recorder.result_dir / "status.json"
            if status_path.is_file():
                write_ordinary_status(
                    recorder.result_dir,
                    replace(
                        terminal_metadata.status,
                        state="completed",
                        completed_global_step=completed_steps - 1,
                    ),
                )
    else:
        trace = getattr(recorder, "finalize_trace", None)
        if callable(trace):
            trace()
    return last_result


def _vision_quality_errors(
    terminal: Mapping[str, Any], extra: Mapping[str, Any], completed_steps: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Delegate vision quality validation to the output owner."""

    return validate_vision_quality(terminal, extra, completed_steps)


def _record_checkpoint_metric_rows(
    recorder: Any,
    terminal_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Delegate the legacy test seam to the output-owned validator."""

    return record_checkpoint_metric_rows(recorder, terminal_metrics)


def _validate_checkpoint_metric_row(
    row: Any,
    completion_rows: Mapping[tuple[int, str], Mapping[str, Any]],
    snapshot_index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return one checkpoint metric row after identity and digest checks."""

    if not isinstance(row, Mapping):
        raise RuntimeError("_checkpoint_metric_rows entries must be mappings")
    required = {
        "completed_global_step",
        "checkpoint_id",
        "path",
        "sha256",
        "cumulative_training_wall_time_seconds_at_checkpoint",
    }
    missing = sorted(required - set(row))
    if missing:
        raise RuntimeError(f"checkpoint metric row missing field(s): {missing}")
    completed_step = int(row["completed_global_step"])
    checkpoint_id = str(row["checkpoint_id"])
    snapshot_path = str(row["path"])
    snapshot_sha256 = str(row["sha256"])
    completion = completion_rows.get((completed_step, checkpoint_id))
    if completion is None:
        raise RuntimeError(
            f"checkpoint metric row has no matching snapshot index row: {checkpoint_id}"
        )
    for field, expected in (
        ("path", snapshot_path),
        ("sha256", snapshot_sha256),
    ):
        if str(completion.get(field)) != expected:
            raise RuntimeError(f"checkpoint metric row {field} does not match snapshot completion")
    completion_wall_time = float(
        completion["cumulative_training_wall_time_seconds_at_checkpoint"]
    )
    if float(row["cumulative_training_wall_time_seconds_at_checkpoint"]) != completion_wall_time:
        raise RuntimeError("checkpoint metric row wall time does not match snapshot completion")
    index_row = snapshot_index.get(snapshot_path)
    if index_row is None:
        raise RuntimeError(f"checkpoint metric row snapshot missing from index: {snapshot_path}")
    if str(index_row.get("sha256")) != snapshot_sha256:
        raise RuntimeError("checkpoint metric row snapshot digest does not match index")
    snapshot_file = Path(snapshot_path)
    if snapshot_file.is_absolute() or ".." in snapshot_file.parts:
        raise RuntimeError("checkpoint metric row snapshot path must be result-relative")
    absolute_snapshot = Path(completion.get("_result_dir", "")) / snapshot_file
    if absolute_snapshot.is_file() and sha256_file(absolute_snapshot) != snapshot_sha256:
        raise RuntimeError("checkpoint metric row snapshot digest does not match file")
    return dict(row)


def _snapshot_completion_rows(result_dir: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Retain the historical test seam for the output-owned reader."""

    return snapshot_completion_rows(result_dir)


def _snapshot_index_rows(result_dir: Path) -> dict[str, dict[str, Any]]:
    """Retain the historical test seam for the output-owned reader."""

    return snapshot_index_rows(result_dir)


def _temporal_fill_epoch_diagnostics_enabled(workload: Any, recorder: Any) -> bool:
    """Implement the temporal fill epoch diagnostics enabled operation for the supplied inputs."""
    from .measurements import UnifiedMeasurements

    if not isinstance(recorder, UnifiedMeasurements):
        return False
    config = getattr(recorder, "config", None)
    if _mapping_value(getattr(config, "diagnostic", None), "kind") != "linear_mnist_temporal_fill":
        return False
    if int(_mapping_value(getattr(config, "training", None), "max_steps", 0) or 0) != 0:
        return False
    evaluator = getattr(workload, "evaluator", None)
    if not callable(evaluator):
        raise RuntimeError("temporal-fill epoch evidence requires a workload evaluator")
    record = getattr(recorder, "record_diagnostic_metric_row", None)
    if not callable(record):
        raise RuntimeError("timing recorder lacks diagnostic metric row support")
    return True


def _mapping_value(source: Any, key: str, default: Any = None) -> Any:
    """Implement the mapping value operation for the supplied inputs."""
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _epoch_step_count(workload: Any) -> int:
    """Implement the epoch step count operation for the supplied inputs."""
    loader = getattr(workload, "train_loader", None)
    try:
        steps = int(len(loader))
    except (TypeError, AttributeError) as exc:
        raise RuntimeError("temporal-fill epoch evidence requires a sized train_loader") from exc
    if steps <= 0:
        raise RuntimeError("temporal-fill epoch evidence requires a non-empty train_loader")
    return steps


def _join_temporal_epoch_rows(
    metrics: Mapping[str, Any],
    epochs: Mapping[tuple[int, str], tuple[int, float]],
) -> dict[str, Any]:
    """Delegate temporal evidence joining to the output owner."""

    return build_temporal_epoch_evidence(metrics, epochs)


def _planned_optimizer_steps(config: Any | None, workload: Any | None) -> int:
    """Implement the planned optimizer steps operation for the supplied inputs."""
    if config is None:
        if workload is None:
            raise ValueError("recorder construction requires resolved config or workload")
        return _planned_optimizer_steps_from_workload(workload, None)
    from .workloads import planned_steps

    loader = getattr(workload, "train_loader", None) if workload is not None else None
    return planned_steps(config, loader)


def _planned_optimizer_steps_from_workload(workload: Any, recorder: Any | None) -> int:
    """Return the planned step count from a sized loader or explicit workload plan."""

    planned_steps = getattr(workload, "planned_steps", None)
    metadata = getattr(workload, "metadata", None)
    if planned_steps is None and isinstance(metadata, Mapping) and "planned_optimizer_steps" in metadata:
        planned_steps = metadata["planned_optimizer_steps"]
    if planned_steps is not None:
        if type(planned_steps) is not int or planned_steps <= 0:
            raise ValueError("workload planned_steps must be a positive integer")
        return planned_steps
    try:
        return len(workload.train_loader)
    except (AttributeError, TypeError) as exc:
        raise ValueError("workload must provide a sized train_loader or positive planned_steps") from exc


def _completed_work_counts(batch: Any) -> tuple[int, int]:
    """Implement the completed work counts operation for the supplied inputs."""
    examples = 0
    tokens = 0
    if isinstance(batch, (tuple, list)) and batch:
        first = batch[0]
        shape = getattr(first, "shape", ())
        if shape:
            examples = int(shape[0])
            if len(shape) >= 2:
                tokens = int(shape[0]) * int(shape[1])
    elif isinstance(batch, Mapping):
        first = next(iter(batch.values()), None)
        shape = getattr(first, "shape", ())
        if shape:
            examples = int(shape[0])
    else:
        shape = getattr(batch, "shape", ())
        if shape:
            examples = int(shape[0])
            if len(shape) >= 2:
                tokens = int(shape[0]) * int(shape[1])
        else:
            inputs = getattr(batch, "inputs", None)
            input_shape = getattr(inputs, "shape", ())
            if input_shape:
                examples = int(input_shape[0])
                if len(input_shape) >= 2:
                    tokens = int(input_shape[0]) * int(input_shape[1])
    return examples, tokens


def _work_counts(workload: Any, batch: Any) -> tuple[int, int]:
    """Return completed work using a workload-owned descriptor when required."""

    provider = getattr(workload, "completed_work_counts", None)
    if provider is None:
        return _completed_work_counts(batch)
    if not callable(provider):
        raise TypeError("workload.completed_work_counts must be callable")
    counts = provider(batch)
    if not isinstance(counts, tuple) or len(counts) != 2:
        raise TypeError("workload.completed_work_counts must return (examples, tokens)")
    examples, tokens = counts
    if type(examples) is not int or type(tokens) is not int or examples < 0 or tokens < 0:
        raise ValueError("workload completed work counts must be nonnegative integers")
    return examples, tokens


def _runtime_summary(runtime: Any | None) -> dict[str, Any]:
    """Implement the runtime summary operation for the supplied inputs."""
    cat = runtime
    if cat is None:
        return {}
    report = cat.report
    if not callable(report):
        raise TypeError("CAT runtime must expose report()")
    return dict(report())


def _raise_if_deferred_cat_failure(
    report: Callable[[], Mapping[str, Any]],
    check_route_statuses: Callable[[int], None] | None,
) -> Mapping[str, Any]:
    """Raise the final CAT failure after the implementation-owned boundary read."""

    if not callable(report):
        raise TypeError("CAT execution report must be callable")
    payload = report()
    if not isinstance(payload, Mapping):
        raise TypeError("CAT runtime report must return a mapping")
    first_failed_step = payload.get("first_failed_step", -1)
    if type(first_failed_step) is not int or first_failed_step < -1:
        raise RuntimeError("CAT runtime report first_failed_step must be an integer >= -1")
    runtime_error = payload.get("runtime_error")
    estimator_error = payload.get("estimator_error")
    if first_failed_step >= 0 or runtime_error is not None or estimator_error is not None:
        if check_route_statuses is not None and first_failed_step >= 0:
            check_route_statuses(first_failed_step)
        raise RuntimeError(
            f"CAT trajectory failed at step {first_failed_step} "
            f"(runtime_error={runtime_error}, estimator_error={estimator_error})"
        )
    return payload


def _record_selected_energy_metric_row(
    *, recorder: Any, runtime: Any | None, step: int, selection: Any | None
) -> None:
    """Buffer one successful selected-energy source row when the resolved route requires it."""

    if runtime is None:
        return
    telemetry = getattr(runtime, "_selected_energy_telemetry", None)
    if callable(telemetry):
        (
            applicable_tensor,
            fraction_tensor,
            estimator,
            selector,
            fidelity_tensor,
        ) = telemetry()
    else:
        applicable_tensor = getattr(runtime, "selected_mean_energy_fraction_applicable_device", None)
        fraction_tensor = getattr(runtime, "selected_mean_energy_fraction_device", None)
        estimator = getattr(runtime, "estimator", None)
        selector = getattr(runtime, "selector", None)
        fidelity_tensor = None
    if getattr(estimator, "variance_score_available", True) is False:
        return
    if applicable_tensor is None or fraction_tensor is None:
        return
    stage = getattr(recorder, "stage_diagnostic_metric_row", None)
    if not callable(stage):
        raise RuntimeError(
            "selected-energy diagnostics require recorder-owned deferred staging"
        )
    if estimator is None:
        raise RuntimeError("deferred CAT diagnostic rows require the runtime estimator")
    estimator_state_digest_device = getattr(estimator, "pre_observation_state_digest_device", None)
    if estimator_state_digest_device is None:
        raise RuntimeError(
            "deferred CAT diagnostic rows require the estimator's "
            "pre-observation state digest"
        )
    selector_diagnostics = getattr(selection, "diagnostics", None)
    if selector_diagnostics is None or selector_diagnostics.selected_variance_mass_device is None:
        raise RuntimeError("selected-energy source row requires selector variance diagnostics")
    variance_report = variance_mass_report(
        estimator,
        getattr(selector, "selector_name", "max_var"),
        selector_diagnostics,
        defer_device_values=True,
        fidelity_device=fidelity_tensor,
    )
    row = {
        "row_type": "step_diagnostic",
        "completed_global_step": int(step) + 1,
        "source_step": int(step),
        "source_identity": "W15.19.21",
        "variance_mass_selected": variance_report.get("variance_mass_selected"),
        "variance_mass_applicability": variance_report.get("variance_mass_applicability"),
        "variance_mass_reason": variance_report.get("variance_mass_reason"),
        "variance_mass_interpretation": variance_report.get("variance_mass_interpretation"),
        "variance_source_estimator": variance_report.get("variance_source_estimator"),
        "variance_available": variance_report.get("variance_available"),
        "selected_mean_energy_fraction": (
            None
        ),
        "applicability": "deferred",
        "validity": "deferred",
        "reason": None,
        "estimator_state_digest": None,
        "active_set_digest": None,
    }
    variance_requested_device = variance_report.pop("_variance_requested_device", None)
    variance_selected_device = variance_report.pop("_variance_selected_device", None)
    variance_fidelity_device = variance_report.pop("_variance_fidelity_device", None)
    full_active = getattr(selector_diagnostics, "selector_bypassed_reason", None) in {
        "cat_warmup", "all_active_budget",
    }
    stage(
        row,
        selected_energy_fraction_device=fraction_tensor,
        selected_energy_applicable_device=applicable_tensor,
        active_indices=selection.active_indices,
        active_count=selector_diagnostics.active_count_device,
        full_active=full_active,
        fatal_selector_status=selector.fatal_selector_status,
        fatal_estimator_status=estimator.fatal_estimator_status,
        estimator_state_digest_device=estimator_state_digest_device,
        variance_requested_device=variance_requested_device,
        variance_selected_device=variance_selected_device,
        variance_fidelity_device=variance_fidelity_device,
    )


# Private test fixtures retain their direct transaction probe. Production
# validation workers use the public `run_step_transaction` entrypoint.
_run_step_transaction = run_step_transaction
