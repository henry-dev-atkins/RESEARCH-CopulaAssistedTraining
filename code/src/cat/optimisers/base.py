"""Shared sparse application surface and optimiser setup state."""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable, Literal, Mapping, Sequence

import torch

from cat.common import CATConfigurationError
from cat.estimators.base import EstimateResult
from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    OptimizerOptions,
)

from .schedule import resolve_learning_rate


def _require_logical_counter(value: int, field_name: str) -> int:
    """Validate one exact optimiser counter before schedule or state work."""

    if type(value) is not int or value < 0:
        raise CATConfigurationError(f"{field_name} must be a non-negative integer")
    return value

from .clipping import ClipPreparationContext, ClipScaleAliases, LogicalStreamClipper

UpdateSource = Literal["exact", "estimated"]
DormantSemantics = Literal["estimated", "logical_zero"]


def _config_mapping(value: Any, *, name: str) -> dict[str, Any]:
    """Materialise one validated configuration record for the CAT optimiser."""

    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    raise CATConfigurationError(f"{name} must be a mapping or validated configuration record.")




def _typed_optimizer_options(
    training_cfg: Mapping[str, Any],
    optimizer_cfg: Mapping[str, Any],
) -> OptimizerOptions:
    """Create the one typed optimiser operand used by the schedule provider."""

    schedule = training_cfg.get("lr_schedule", optimizer_cfg.get("lr_schedule", {"kind": "constant"}))
    if not isinstance(schedule, Mapping):
        raise CATConfigurationError("learning-rate schedule must be a table")
    kind = schedule.get("kind")
    if kind == "constant":
        typed_schedule = ConstantSchedule()
    elif kind == "cosine":
        typed_schedule = CosineSchedule(kind=kind, min_learning_rate=float(schedule["min_learning_rate"]))
    elif kind == "linear_warmup_epochs_cosine":
        steps_per_epoch = training_cfg.get("_steps_per_epoch", training_cfg.get("steps_per_epoch"))
        if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
            raise CATConfigurationError("epoch schedule requires resolved training._steps_per_epoch")
        typed_schedule = EpochWarmupCosineSchedule(
            kind=kind,
            warmup_epochs=int(schedule["warmup_epochs"]),
            warmup_start_factor=float(schedule["warmup_start_factor"]),
            min_learning_rate=float(schedule["min_learning_rate"]),
            warmup_optimizer_steps=int(schedule["warmup_epochs"]) * steps_per_epoch,
        )
    elif kind == "linear_warmup_fraction_linear_decay":
        typed_schedule = FractionWarmupLinearSchedule(
            kind=kind,
            warmup_fraction=float(schedule["warmup_fraction"]),
            start_learning_rate=float(schedule["start_learning_rate"]),
            final_learning_rate=float(schedule["final_learning_rate"]),
        )
    else:
        raise CATConfigurationError(f"unsupported learning-rate schedule: {kind!r}")
    return OptimizerOptions(
        rule=str(training_cfg.get("update_rule", optimizer_cfg.get("rule", "sgd"))),
        learning_rate=float(optimizer_cfg.get("learning_rate", training_cfg.get("learning_rate", 0.0))),
        weight_decay=float(optimizer_cfg.get("weight_decay", training_cfg.get("weight_decay", 0.0))),
        weight_decay_mode=str(optimizer_cfg.get("weight_decay_mode", "none")),
        weight_decay_scope=str(optimizer_cfg.get("weight_decay_scope", "none")),
        grad_clip_norm=float(optimizer_cfg.get("grad_clip_norm", training_cfg.get("grad_clip_norm", 0.0))),
        grad_clip_scope=str(optimizer_cfg.get("grad_clip_scope", "none")),
        momentum=float(optimizer_cfg["momentum"])
        if optimizer_cfg.get("momentum") is not None
        else None,
        beta1=float(optimizer_cfg["beta1"]) if optimizer_cfg.get("beta1") is not None else None,
        beta2=float(optimizer_cfg["beta2"]) if optimizer_cfg.get("beta2") is not None else None,
        eps=float(optimizer_cfg["eps"]) if optimizer_cfg.get("eps") is not None else None,
        lr_schedule=typed_schedule,
    )


@dataclass(frozen=True)
class _ParameterRecord:
    """Resolved managed parameter span in the global flat coordinate domain."""

    name: str
    parameter: torch.Tensor
    flat_start: int
    flat_stop: int

    @property
    def coordinate_count(self) -> int:
        """Return the number of global coordinates owned by this parameter."""

        return self.flat_stop - self.flat_start


@dataclass
class LogicalStepTransaction:
    """Private prepared operands for one visible CAT-owned update transaction."""

    completed_optimizer_steps: int
    planned_optimizer_steps: int
    learning_rate: float
    clip_scale_active: torch.Tensor
    clip_scale_dormant: torch.Tensor
    dormant_clip_scale_non_unit: torch.Tensor
    empty_indices: torch.Tensor
    empty_values: torch.Tensor
    adam_steps_prepared: list[bool]
    source_descriptors: dict[UpdateSource, torch.Tensor]


class SparseUpdateApplier:
    """Apply counted parameter-local exact and dormant logical streams."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, Any]],
        training_cfg: Mapping[str, Any] | Any,
        optimizer_cfg: OptimizerOptions,
        flat_offsets: Any,
        *,
        decay_parameter_membership: tuple[bool, ...],
        parameter_group_records: tuple[tuple[str, float], ...] = (),
        fatal_selector_status: Any,
        fatal_estimator_status: Any,
    ) -> None:
        """Bind stable parameters, descriptors, policy, and fatal latches."""

        self.named_parameters = tuple(named_parameters)
        if not isinstance(optimizer_cfg, OptimizerOptions):
            raise TypeError("optimizer_cfg must be OptimizerOptions")
        self.training_cfg = _config_mapping(training_cfg, name="training_cfg")
        self.optimizer_cfg = asdict(optimizer_cfg)
        self._typed_optimizer_options = optimizer_cfg
        self.weight_decay = self._typed_optimizer_options.weight_decay
        self.flat_offsets = flat_offsets
        self.decay_parameter_membership = decay_parameter_membership
        self.parameter_group_records = tuple(parameter_group_records)
        self.fatal_selector_status = fatal_selector_status
        self.fatal_estimator_status = fatal_estimator_status
        self.parameter_records = self._normalise_parameter_records()
        if len(self.decay_parameter_membership) != len(self.parameter_records):
            raise CATConfigurationError("Decay parameter membership must match managed parameters.")
        if any(type(value) is not bool for value in self.decay_parameter_membership):
            raise CATConfigurationError("Decay parameter membership must contain booleans only.")
        is_adam = str(self.optimizer_cfg.get("update_rule")) in {"adamw", "conditional_adam"}
        scope = str(self.optimizer_cfg.get("weight_decay_scope", "none"))
        if (
            is_adam
            and scope == "declared_parameter_group"
            and (not any(self.decay_parameter_membership) or all(self.decay_parameter_membership))
        ):
            raise CATConfigurationError(
                "Adam parameter groups must contain two non-empty resolved groups."
            )
        if is_adam and not self.parameter_group_records:
            raise CATConfigurationError("Adam parameter groups require ordered group records.")
        actual_groups = tuple(
            (record.name, 1.0 if member else 0.0)
            for record, member in zip(self.parameter_records, self.decay_parameter_membership, strict=True)
        )
        if self.parameter_group_records and self.parameter_group_records != actual_groups:
            raise CATConfigurationError("parameter group records do not match setup metadata")
        self.total_coordinates = self.parameter_records[-1].flat_stop if self.parameter_records else 0
        self._validate_latch(self.fatal_selector_status, "fatal_selector_status")
        self._validate_latch(self.fatal_estimator_status, "fatal_estimator_status")
        device = self.parameter_records[0].parameter.device
        self._unit_clip_scale = torch.ones((), dtype=torch.float64, device=device)
        self._unit_clip_scale_non_unit = torch.zeros((), dtype=torch.bool, device=device)
        self._unit_physical_norm_flops = torch.zeros((), dtype=torch.int64, device=device)
        self._empty_indices = torch.empty(0, dtype=torch.int64, device=device)
        self._empty_values = torch.empty(0, dtype=torch.float32, device=device)
        self._full_active_indices = torch.arange(
            self.total_coordinates,
            dtype=torch.int64,
            device=device,
        )
        self._local_coordinate_descriptors = tuple(
            torch.arange(
                record.coordinate_count,
                dtype=torch.int64,
                device=device,
            )
            for record in self.parameter_records
        )
        self._row_coordinate_descriptors = tuple(
            (
                self._local_coordinate_descriptors[parameter_id][
                    : record.coordinate_count // record.parameter.shape[0]
                ]
                if record.parameter.ndim >= 1
                else self._empty_indices
            )
            for parameter_id, record in enumerate(self.parameter_records)
        )
        self._full_active_count = torch.tensor(
            self.total_coordinates,
            dtype=torch.int64,
            device=device,
        )
        self._full_active_segment_descriptors = torch.tensor(
            [
                [record.flat_start, record.coordinate_count]
                for record in self.parameter_records
            ],
            dtype=torch.int64,
            device=device,
        )
        self._clipper = self._build_logical_stream_clipper()
        self._cat_disabled_clip_norm = torch.tensor(
            float(self.training_cfg.get("grad_clip_norm", 0.0)),
            dtype=torch.float64,
            device=device,
        )
        self._coupled_active_coordinates = torch.zeros((), dtype=torch.int64, device=device)
        self._coupled_dormant_coordinates = torch.zeros((), dtype=torch.int64, device=device)
        self._decoupled_coordinates = torch.zeros((), dtype=torch.int64, device=device)
        self._logical_step: LogicalStepTransaction | None = None
        self._cat_disabled_last_completed_step = [-1 for _ in self.parameter_records]

    def _decay_coefficient(self, parameter_id: int, source: str) -> float:
        """Resolve one positional decay coefficient for a logical stream."""

        weight_decay = float(getattr(self, "weight_decay", 0.0))
        if not weight_decay:
            return 0.0
        scope = str(self.optimizer_cfg.get("weight_decay_scope", "none"))
        if scope == "declared_parameter_group":
            return weight_decay if self.decay_parameter_membership[parameter_id] else 0.0
        if scope == "active_only":
            return weight_decay if source == "exact" else 0.0
        if scope in {"exact_plus_estimated_stream", "all_trainable"}:
            return weight_decay
        if scope == "none":
            return 0.0
        raise CATConfigurationError(f"Unsupported weight_decay_scope={scope!r}.")

    def _allocate_adam_time(self) -> None:
        """Allocate scalar time and group denominators once during construction."""

        device = self.parameter_records[0].parameter.device
        group_ids = {
            member: index
            for index, member in enumerate(dict.fromkeys(self.decay_parameter_membership))
        }
        self._adam_group_membership = torch.tensor(
            [group_ids[value] for value in self.decay_parameter_membership],
            dtype=torch.int64,
            device=device,
        )
        self._adam_group_count = len(group_ids)
        self._adam_denominators = torch.zeros(
            (len(self.parameter_records), 2), dtype=torch.float64, device=device
        )
        self._adam_step_vector = torch.zeros(
            len(self.parameter_records), dtype=torch.float64, device=device
        )
        self.adam_steps = tuple(
            self._adam_step_vector[parameter_id]
            for parameter_id in range(len(self.parameter_records))
        )

    def _prepare_logical_step(
        self,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
        estimate_result: EstimateResult,
        *,
        active_indices: torch.Tensor | None = None,
        active_values: torch.Tensor | None = None,
        active_segment_descriptor: torch.Tensor | None = None,
        dormant_indices: torch.Tensor | None = None,
        dormant_segment_descriptor: torch.Tensor | None = None,
        defer_device_checks: bool = False,
    ) -> None:
        """Prepare one guarded optimiser transaction before sparse mutation."""

        if self._logical_step is not None:
            raise CATConfigurationError("SparseUpdateApplier logical step is already prepared.")
        completed = _require_logical_counter(
            completed_optimizer_steps, "completed_optimizer_steps"
        )
        planned = _require_logical_counter(planned_optimizer_steps, "planned_optimizer_steps")
        if planned <= 0 or completed < 0 or completed >= planned:
            raise CATConfigurationError("Invalid optimiser step counters for sparse transaction.")
        learning_rate = self._resolve_learning_rate(completed, planned)
        clip_selection = None
        if active_indices is not None or active_values is not None:
            if active_indices is None or active_segment_descriptor is None:
                raise CATConfigurationError(
                    "Positive clipping context requires active indices and active segment descriptors."
                )
            clip_selection = ClipPreparationContext(
                active_indices=active_indices,
                active_segment_descriptor=active_segment_descriptor,
                dormant_indices=dormant_indices,
                dormant_segment_descriptor=dormant_segment_descriptor,
            )
        clip_scales = self._prepare_clip_scales(clip_selection, active_values, estimate_result)
        self._coupled_active_coordinates.zero_()
        self._coupled_dormant_coordinates.zero_()
        self._decoupled_coordinates.zero_()
        source_descriptors: dict[UpdateSource, torch.Tensor] = {}
        if active_segment_descriptor is not None:
            self._validate_prepared_segment_descriptor(
                active_segment_descriptor,
                "active_segment_descriptor",
                defer_device_checks=defer_device_checks,
            )
            source_descriptors["exact"] = active_segment_descriptor
        if dormant_segment_descriptor is not None:
            self._validate_prepared_segment_descriptor(
                dormant_segment_descriptor,
                "dormant_segment_descriptor",
                defer_device_checks=defer_device_checks,
            )
            source_descriptors["estimated"] = dormant_segment_descriptor
        if not source_descriptors:
            raise CATConfigurationError("Sparse transaction prepare requires at least one source descriptor.")
        transaction = LogicalStepTransaction(
            completed_optimizer_steps=completed,
            planned_optimizer_steps=planned,
            learning_rate=learning_rate,
            clip_scale_active=clip_scales.active,
            clip_scale_dormant=clip_scales.dormant,
            dormant_clip_scale_non_unit=clip_scales.dormant_non_unit,
            empty_indices=self._empty_indices,
            empty_values=self._empty_values,
            adam_steps_prepared=[False for _ in self.parameter_records],
            source_descriptors=source_descriptors,
        )
        self._logical_step = transaction
        self._prepare_adam_steps(transaction)

    def _finish_logical_step(self) -> None:
        """Validate and close the current sparse optimiser transaction."""

        transaction = self._require_logical_step()
        if transaction.adam_steps_prepared and not all(transaction.adam_steps_prepared):
            raise CATConfigurationError("Adam logical step preparation is incomplete.")
        self._logical_step = None

    def _prepare_clip_scales(
        self,
        selection: ClipPreparationContext | None,
        g_A: torch.Tensor | None,
        result: EstimateResult,
    ) -> ClipScaleAliases:
        """Prepare deterministic logical-stream clip scales before mutation."""

        grad_clip_norm = self._require_finite_float(
            self.training_cfg.get("grad_clip_norm", 0.0),
            "training.grad_clip_norm",
        )
        if grad_clip_norm < 0.0:
            raise CATConfigurationError("training.grad_clip_norm must be nonnegative.")
        if grad_clip_norm == 0.0:
            if self.optimizer_cfg.get("grad_clip_scope", "none") != "none":
                raise CATConfigurationError("Zero gradient clipping requires grad_clip_scope='none'.")
            return ClipScaleAliases(
                active=self._unit_clip_scale,
                dormant=self._unit_clip_scale,
                dormant_non_unit=self._unit_clip_scale_non_unit,
            )
        if self._clipper is None:
            raise CATConfigurationError(
                "Positive logical-stream clipping requires a configured native clipper."
            )
        return self._clipper.prepare(selection, g_A, result)

    def _completed_operation_facts(self) -> dict[str, torch.Tensor]:
        """Return device facts after the current logical update has committed."""

        transaction = self._logical_step
        if transaction is not None:
            raise CATConfigurationError("Step FLOP facts are unavailable before update completion.")
        clipper = self._clipper
        scale_fact = (
            self._unit_clip_scale_non_unit
            if clipper is None
            else clipper.clip_scale_dormant_non_unit
        )
        return {
            "coupled_active_coordinates": self._coupled_active_coordinates,
            "coupled_dormant_coordinates": self._coupled_dormant_coordinates,
            "decoupled_coordinates": self._decoupled_coordinates,
            "dormant_clip_scale_non_unit": scale_fact,
            "physical_norm_flops": (
                self._clipper.physical_norm_flops
                if self._clipper is not None
                else self._unit_physical_norm_flops
            ),
        }

    def _record_applied_segment_facts(self, *, source: UpdateSource, segment_descriptor: torch.Tensor, segment_id: int) -> None:
        """Accumulate realised coordinate facts from one applied descriptor row."""

        count = segment_descriptor[segment_id, 1]
        coefficient = self._decay_coefficient(segment_id, source)
        mode = str(self.optimizer_cfg.get("weight_decay_mode", "none"))
        if coefficient == 0.0:
            return
        if mode == "coupled":
            target = (
                self._coupled_active_coordinates
                if source == "exact"
                else self._coupled_dormant_coordinates
            )
            target.add_(count)
        elif mode == "decoupled":
            self._decoupled_coordinates.add_(count)

    def _build_logical_stream_clipper(self) -> LogicalStreamClipper | None:
        """Implement the build logical stream clipper operation for the supplied inputs."""
        grad_clip_norm = self._require_finite_float(
            self.training_cfg.get("grad_clip_norm", 0.0),
            "training.grad_clip_norm",
        )
        if grad_clip_norm < 0.0:
            raise CATConfigurationError("training.grad_clip_norm must be nonnegative.")
        grad_clip_scope = self.optimizer_cfg.get("grad_clip_scope", "none")
        if grad_clip_norm == 0.0:
            if grad_clip_scope != "none":
                raise CATConfigurationError("Zero gradient clipping requires grad_clip_scope='none'.")
            return None
        if grad_clip_scope not in {"exact_only", "exact_plus_estimated_stream"}:
            raise CATConfigurationError(
                "Positive gradient clipping requires grad_clip_scope='exact_only' "
                "or 'exact_plus_estimated_stream'."
            )
        return LogicalStreamClipper(
            self.parameter_records,
            clip_norm=grad_clip_norm,
            scope=grad_clip_scope,
            active_decay_coefficients=tuple(
                self._decay_coefficient(parameter_id, "exact")
                if self.optimizer_cfg.get("weight_decay_mode", "none") == "coupled"
                else 0.0
                for parameter_id in range(len(self.parameter_records))
            ),
            dormant_decay_coefficients=tuple(
                self._decay_coefficient(parameter_id, "estimated")
                if self.optimizer_cfg.get("weight_decay_mode", "none") == "coupled"
                else 0.0
                for parameter_id in range(len(self.parameter_records))
            ),
            fatal_selector_status=self.fatal_selector_status,
            fatal_estimator_status=self.fatal_estimator_status,
        )

    def _prepare_adam_steps(self, transaction: LogicalStepTransaction) -> None:
        """Implement the prepare adam steps operation for the supplied inputs."""
        adam_steps = getattr(self, "adam_steps", ())
        if not adam_steps:
            transaction.adam_steps_prepared = []
            return
        beta1 = float(getattr(self, "beta1"))
        beta2 = float(getattr(self, "beta2"))
        torch.ops.CAT.adam_prepare_step_(
            self._adam_step_vector,
            self._adam_group_membership,
            self._adam_group_count,
            beta1,
            beta2,
            self._adam_denominators,
            transaction.completed_optimizer_steps,
            self.fatal_selector_status,
            self.fatal_estimator_status,
        )
        for parameter_id in range(len(self.parameter_records)):
            transaction.adam_steps_prepared[parameter_id] = True

    def _require_logical_step(self) -> LogicalStepTransaction:
        """Implement the require logical step operation for the supplied inputs."""
        transaction = self._logical_step
        if transaction is None:
            raise CATConfigurationError("SparseUpdateApplier requires a prepared logical step.")
        return transaction

    def _resolve_learning_rate(self, completed_optimizer_steps: int, planned_optimizer_steps: int) -> float:
        """Resolve the one closed schedule value for the next logical update."""

        return resolve_learning_rate(
            self._typed_optimizer_options,
            completed_optimizer_steps=completed_optimizer_steps,
            planned_optimizer_steps=planned_optimizer_steps,
        )

    @staticmethod
    def _require_finite_float(value: Any, name: str) -> float:
        """Implement the require finite float operation for the supplied inputs."""
        if value is None:
            raise CATConfigurationError(f"{name} is required.")
        resolved = float(value)
        if not math.isfinite(resolved):
            raise CATConfigurationError(f"{name} must be finite.")
        return resolved

    def _validate_native_indexed_static(
        self,
        global_indices: torch.Tensor,
        count_device: torch.Tensor,
        values: torch.Tensor | None,
        *,
        source: UpdateSource,
        semantics: DormantSemantics | None,
        conditional_variance: torch.Tensor | None,
        segment_descriptor: torch.Tensor,
        segment_id: int,
    ) -> tuple[_ParameterRecord, torch.Tensor, torch.Tensor | None, DormantSemantics | None]:
        """Validate native-indexed static contracts without reading descriptor rows."""

        if source not in {"exact", "estimated"}:
            raise CATConfigurationError("Sparse update source must be exact or estimated.")
        if source == "exact":
            if values is None:
                raise CATConfigurationError("Exact sparse updates require values.")
            if semantics is not None:
                raise CATConfigurationError("Exact sparse updates must use semantics=None.")
        elif semantics == "estimated":
            if values is None:
                raise CATConfigurationError("Estimated dormant updates require values.")
        elif semantics == "logical_zero":
            if values is not None:
                raise CATConfigurationError("Logical-zero dormant updates require values=None.")
        else:
            raise CATConfigurationError("Estimated sparse updates require estimated or logical_zero semantics.")
        if source == "exact" and conditional_variance is not None:
            raise CATConfigurationError("Exact sparse updates must not carry conditional variance.")
        allow_conditional_variance = bool(getattr(self, "require_conditional_variance", False))
        if conditional_variance is not None and not allow_conditional_variance:
            raise CATConfigurationError("This sparse update rule does not consume conditional variance.")

        if segment_id < 0 or segment_id >= len(self.parameter_records):
            raise CATConfigurationError("Segment id is outside the managed parameter table.")
        record = self.parameter_records[segment_id]
        indices = global_indices
        count = count_device
        self._validate_tensor(indices, "global_indices", torch.int64, ndim=1)
        self._validate_tensor(count, "count_device", torch.int64, ndim=0)
        self._validate_tensor(segment_descriptor, "segment_descriptor", torch.int64, ndim=2)
        device = record.parameter.device
        for operand_name, operand in (("count_device", count), ("segment_descriptor", segment_descriptor)):
            if operand.device != device:
                raise CATConfigurationError(f"{operand_name} must use the managed parameter CUDA device.")
        expected_descriptor_shape = (len(self.parameter_records), 2)
        if tuple(segment_descriptor.shape) != expected_descriptor_shape:
            raise CATConfigurationError(
                "Segment descriptor must have shape [managed_parameters, 2]."
            )
        if indices.device != record.parameter.device:
            raise CATConfigurationError("global_indices must use the managed parameter CUDA device.")
        if values is not None:
            self._validate_tensor(values, "values", torch.float32, ndim=1)
            if values.device != record.parameter.device:
                raise CATConfigurationError("values must use the managed parameter CUDA device.")
            if values.numel() != indices.numel():
                raise CATConfigurationError("Compact value and index buffers must have equal capacity.")
        if conditional_variance is not None:
            self._validate_tensor(conditional_variance, "conditional_variance", torch.float32, ndim=1)
            if conditional_variance.device != record.parameter.device:
                raise CATConfigurationError("conditional_variance must use the managed parameter CUDA device.")
            if conditional_variance.numel() != indices.numel():
                raise CATConfigurationError("Compact conditional variance must match index capacity.")
        return record, indices, values, semantics

    def _normalise_parameter_records(self) -> tuple[_ParameterRecord, ...]:
        """Implement the normalise parameter records operation for the supplied inputs."""
        if isinstance(self.flat_offsets, Mapping):
            managed_names = {name for name, _ in self.named_parameters}
            supplied_names = set(self.flat_offsets)
            missing = managed_names - supplied_names
            extra = supplied_names - managed_names
            if missing or extra:
                raise CATConfigurationError(
                    f"Flat span names must match managed parameters exactly. Missing={sorted(missing, key=repr)!r}, extra={sorted(extra, key=repr)!r}."
                )
        spans = self._flat_span_lookup()
        records: list[_ParameterRecord] = []
        expected_start = 0
        seen_names: set[str] = set()
        for name, parameter in self.named_parameters:
            if name in seen_names:
                raise CATConfigurationError("Managed parameter names must be unique.")
            seen_names.add(name)
            if name not in spans:
                raise CATConfigurationError(f"Missing flat span for managed parameter {name}.")
            flat_start, flat_stop = spans[name]
            self._validate_parameter(parameter, name)
            if flat_start != expected_start or flat_stop <= flat_start:
                raise CATConfigurationError("Managed parameter spans must be contiguous and ordered.")
            if flat_stop - flat_start != parameter.numel():
                raise CATConfigurationError("Managed parameter span length must match parameter numel.")
            records.append(_ParameterRecord(name, parameter, flat_start, flat_stop))
            expected_start = flat_stop
        if not records:
            raise CATConfigurationError("SparseUpdateApplier requires at least one managed parameter.")
        return tuple(records)

    def _flat_span_lookup(self) -> dict[str, tuple[int, int]]:
        """Implement the flat span lookup operation for the supplied inputs."""
        if isinstance(self.flat_offsets, Mapping):
            return {
                str(name): self._coerce_span(value, str(name))
                for name, value in self.flat_offsets.items()
            }
        entries = getattr(self.flat_offsets, "entries", None)
        if entries is None:
            raise CATConfigurationError("flat_offsets must be a span mapping or private span records.")
        return {
            str(entry.canonical_name): self._coerce_span(entry, str(entry.canonical_name))
            for entry in entries
        }

    @staticmethod
    def _coerce_span(value: Any, name: str) -> tuple[int, int]:
        """Implement the coerce span operation for the supplied inputs."""
        if hasattr(value, "flat_start") and hasattr(value, "flat_stop"):
            start, stop = value.flat_start, value.flat_stop
        else:
            try:
                start, stop = value
            except (TypeError, ValueError) as exc:
                raise CATConfigurationError(f"Flat span for {name} must contain start and stop.") from exc
        if type(start) is not int or type(stop) is not int:
            raise CATConfigurationError(f"Flat span for {name} must contain exact integer bounds.")
        return start, stop

    @staticmethod
    def _validate_parameter(parameter: Any, name: str) -> None:
        """Implement the validate parameter operation for the supplied inputs."""
        if not isinstance(parameter, torch.Tensor):
            raise CATConfigurationError(f"Managed parameter {name} must be a torch.Tensor.")
        if not parameter.is_cuda:
            raise CATConfigurationError(f"Managed parameter {name} must be CUDA; CPU fallback is unsupported.")
        if parameter.dtype != torch.float32:
            raise CATConfigurationError(f"Managed parameter {name} must be FP32.")
        if not parameter.is_contiguous():
            raise CATConfigurationError(f"Managed parameter {name} must be contiguous.")

    @staticmethod
    def _validate_latch(latch: Any, name: str) -> None:
        """Implement the validate latch operation for the supplied inputs."""
        SparseUpdateApplier._validate_tensor(latch, name, torch.int32)
        if latch.numel() != 1:
            raise CATConfigurationError(f"{name} must be a scalar CUDA int32 tensor.")

    @staticmethod
    def _validate_tensor(tensor: Any, name: str, dtype: torch.dtype, *, ndim: int | None = None) -> None:
        """Implement the validate tensor operation for the supplied inputs."""
        if not isinstance(tensor, torch.Tensor):
            raise CATConfigurationError(f"{name} must be a torch.Tensor.")
        if not tensor.is_cuda:
            raise CATConfigurationError(f"{name} must be CUDA; CPU fallback is unsupported.")
        if tensor.dtype != dtype:
            raise CATConfigurationError(f"{name} must have dtype {dtype}.")
        if not tensor.is_contiguous():
            raise CATConfigurationError(f"{name} must be contiguous.")
        if ndim is not None and tensor.ndim != ndim:
            raise CATConfigurationError(f"{name} must have rank {ndim}.")

    def _validate_prepared_segment_descriptor(
        self,
        descriptor: Any,
        name: str,
        *,
        defer_device_checks: bool = False,
    ) -> None:
        """Validate a setup-owned source descriptor table without reading rows."""

        self._validate_tensor(descriptor, name, torch.int64, ndim=2)
        if descriptor.device != self.parameter_records[0].parameter.device:
            raise CATConfigurationError(f"{name} must match the parameter CUDA device.")
        if tuple(descriptor.shape) != (len(self.parameter_records), 2):
            raise CATConfigurationError(f"{name} must have shape [managed_parameters, 2].")
        if defer_device_checks:
            return
        zero_rows = descriptor[:, 1] == 0
        starts_ok = descriptor[:, 0] >= 0
        stops_ok = descriptor[:, 1] >= 0
        valid_rows = torch.logical_or(zero_rows, torch.logical_and(starts_ok, stops_ok))
        if not defer_device_checks and not bool(torch.all(valid_rows).item()):
            raise CATConfigurationError(f"{name} must contain managed spans or zero rows.")

    @torch.no_grad()
    def apply_global_native_indexed(
        self,
        global_indices: torch.Tensor | Any,
        count_device: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
        *,
        source: UpdateSource,
        semantics: DormantSemantics | str | None = None,
        conditional_variance: torch.Tensor | None = None,
        segment_descriptor: torch.Tensor,
        segment_id: int,
        defer_device_checks: bool = False,
    ) -> None:
        """Apply one counted native indexed parameter-local segment."""

        transaction = self._require_logical_step()
        if not isinstance(global_indices, torch.Tensor):
            compact = global_indices
            global_indices = getattr(compact, "global_indices", None)
            count_device = getattr(compact, "count_device", count_device)
            values = getattr(compact, "values", values)
            compact_semantics = getattr(compact, "semantics", semantics)
            semantics = None if source == "exact" and compact_semantics == "materialised" else compact_semantics
            conditional_variance = getattr(compact, "conditional_variance", conditional_variance)
        if isinstance(global_indices, torch.Tensor) and global_indices.numel() == 0:
            return
        if (not defer_device_checks and
                (int(self.fatal_selector_status.item()) != 0
                 or int(self.fatal_estimator_status.item()) != 0)):
            return
        if count_device is None:
            raise CATConfigurationError("Sparse update count_device is required.")
        record, indices, values, semantics = self._validate_native_indexed_static(
            global_indices,
            count_device,
            values,
            source=source,
            semantics=semantics,
            conditional_variance=conditional_variance,
            segment_descriptor=segment_descriptor,
            segment_id=segment_id,
        )
        prepared_descriptor = transaction.source_descriptors.get(source)
        if prepared_descriptor is None:
            raise CATConfigurationError("Sparse update source was not prepared for this logical step.")
        if segment_descriptor is not prepared_descriptor:
            raise CATConfigurationError("Sparse update descriptor does not match the prepared source alias.")
        if indices.numel() == 0:
            return
        self._record_applied_segment_facts(
            source=source,
            segment_descriptor=segment_descriptor,
            segment_id=segment_id,
        )

        update_rule = self.training_cfg.get("update_rule")
        logical_zero = semantics == "logical_zero"
        update_values = transaction.empty_values if logical_zero else values
        if update_values is None:
            raise CATConfigurationError("Sparse update values are required for the selected semantics.")
        clip_scale = (
            transaction.clip_scale_active if source == "exact" else transaction.clip_scale_dormant
        )
        parameter = record.parameter.view(-1)
        effective_weight_decay = self._decay_coefficient(segment_id, source)
        if update_rule == "sgd":
            torch.ops.CAT.compact_indexed_sgd_update_trusted_(
                parameter,
                indices,
                update_values,
                record.flat_start,
                record.flat_stop,
                transaction.learning_rate,
                effective_weight_decay,
                clip_scale,
                self.fatal_selector_status,
                self.fatal_estimator_status,
                segment_descriptor,
                segment_id,
                logical_zero,
            )
            return

        if update_rule == "momentum":
            momentum_buffers = getattr(self, "momentum_buffers")
            torch.ops.CAT.compact_indexed_momentum_update_trusted_(
                parameter,
                momentum_buffers[segment_id].view(-1),
                indices,
                update_values,
                record.flat_start,
                record.flat_stop,
                transaction.learning_rate,
                float(getattr(self, "momentum")),
                effective_weight_decay,
                clip_scale,
                self.fatal_selector_status,
                self.fatal_estimator_status,
                segment_descriptor,
                segment_id,
                logical_zero,
            )
            return

        if update_rule in {"adamw", "conditional_adam"}:
            if not transaction.adam_steps_prepared:
                raise CATConfigurationError("Adam logical step preparation is required before application.")
            if update_rule == "conditional_adam":
                if source == "estimated" and semantics == "logical_zero":
                    raise CATConfigurationError(
                        "conditional_adam dormant logical-Zero updates are unsupported."
                    )
                if source == "estimated" and semantics == "estimated" and conditional_variance is None:
                    raise CATConfigurationError("conditional_adam dormant updates require conditional variance.")
            first_moments = getattr(self, "first_moments")
            second_moments = getattr(self, "second_moments")
            if update_rule == "conditional_adam" and source == "estimated":
                if conditional_variance is None:
                    raise CATConfigurationError("conditional_adam estimated updates require conditional variance.")
                torch.ops.CAT.compact_indexed_adamw_update_with_second_moment_trusted_(
                    parameter,
                    first_moments[segment_id].view(-1),
                    second_moments[segment_id].view(-1),
                    self._adam_step_vector[segment_id],
                    self._adam_denominators[segment_id],
                    indices,
                    update_values,
                    conditional_variance,
                    record.flat_start,
                    record.flat_stop,
                    transaction.learning_rate,
                    effective_weight_decay,
                    float(getattr(self, "beta1")),
                    float(getattr(self, "beta2")),
                    float(getattr(self, "eps")),
                    clip_scale,
                    self.fatal_selector_status,
                    self.fatal_estimator_status,
                    segment_descriptor,
                    segment_id,
                    logical_zero,
                )
                return
            torch.ops.CAT.compact_indexed_adamw_update_trusted_(
                parameter,
                first_moments[segment_id].view(-1),
                second_moments[segment_id].view(-1),
                self._adam_step_vector[segment_id],
                self._adam_denominators[segment_id],
                indices,
                update_values,
                record.flat_start,
                record.flat_stop,
                transaction.learning_rate,
                effective_weight_decay,
                float(getattr(self, "beta1")),
                float(getattr(self, "beta2")),
                float(getattr(self, "eps")),
                clip_scale,
                self.fatal_selector_status,
                self.fatal_estimator_status,
                segment_descriptor,
                segment_id,
                logical_zero,
            )
            return

        raise CATConfigurationError(f"Unsupported sparse update rule {update_rule!r}.")

    def _apply_global(
        self,
        global_indices: torch.Tensor,
        count_device: torch.Tensor,
        values: torch.Tensor | None,
        *,
        source: UpdateSource,
        semantics: DormantSemantics | None,
        conditional_variance: torch.Tensor | None = None,
        segment_descriptor: torch.Tensor,
        segment_id: int,
    ) -> None:
        """Apply one descriptor-addressed global segment through the native path."""

        self.apply_global_native_indexed(
            global_indices,
            count_device,
            values,
            source=source,
            semantics=semantics,
            conditional_variance=conditional_variance,
            segment_descriptor=segment_descriptor,
            segment_id=segment_id,
        )

    def _apply_rows_native(
        self,
        parameter_id: int,
        row_indices: torch.Tensor,
        row_values: torch.Tensor,
        *,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
        conditional_variance: torch.Tensor | None = None,
    ) -> None:
        """Apply complete CAT-disabled rows through the bound optimiser rule.

        ``row_indices`` addresses the first tensor dimension.  ``row_values``
        has shape ``[len(row_indices), *parameter.shape[1:]]``.  This surface is
        intentionally unavailable to CAT-enabled active/dormant application.
        """

        record = self._cat_disabled_record(parameter_id)
        if record.parameter.ndim < 1:
            raise CATConfigurationError("row application requires a parameter with rank at least one")
        self._validate_local_index_tensor(row_indices, record.parameter.shape[0], "row_indices")
        expected = (row_indices.numel(), *record.parameter.shape[1:])
        self._validate_update_tensor(row_values, expected, "row_values", record.parameter)
        row_width = record.parameter.numel() // record.parameter.shape[0]
        row_descriptor = self._row_coordinate_descriptors[parameter_id]
        local = (row_indices[:, None] * row_width + row_descriptor[None, :]).reshape(-1)
        variance_flat = None
        if conditional_variance is not None:
            self._validate_update_tensor(
                conditional_variance,
                expected,
                "conditional_variance",
                record.parameter,
            )
            variance_flat = conditional_variance.reshape(-1)
        self._apply_cat_disabled_local(
            parameter_id,
            local,
            row_values.reshape(-1),
            completed_optimizer_steps=completed_optimizer_steps,
            planned_optimizer_steps=planned_optimizer_steps,
            conditional_variance=variance_flat,
        )

    def _apply_indexed_rows(
        self,
        parameter_id: int,
        row_indices: torch.Tensor,
        column_indices: torch.Tensor,
        values: torch.Tensor,
        *,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
        conditional_variance: torch.Tensor | None = None,
    ) -> None:
        """Apply CAT-disabled entries addressed by explicit matrix rows/columns."""

        record = self._cat_disabled_record(parameter_id)
        if record.parameter.ndim != 2:
            raise CATConfigurationError("indexed-row application requires a rank-two parameter")
        self._validate_local_index_tensor(
            row_indices, record.parameter.shape[0], "row_indices", require_unique_sorted=False
        )
        self._validate_local_index_tensor(
            column_indices, record.parameter.shape[1], "column_indices", require_unique_sorted=False
        )
        if row_indices.shape != column_indices.shape:
            raise CATConfigurationError("row_indices and column_indices must have identical shape")
        self._validate_update_tensor(values, tuple(row_indices.shape), "values", record.parameter)
        local = row_indices * record.parameter.shape[1] + column_indices
        self._validate_unique_sorted(local, "row/column coordinate pairs")
        if conditional_variance is not None:
            self._validate_update_tensor(
                conditional_variance,
                tuple(row_indices.shape),
                "conditional_variance",
                record.parameter,
            )
        self._apply_cat_disabled_local(
            parameter_id,
            local,
            values,
            completed_optimizer_steps=completed_optimizer_steps,
            planned_optimizer_steps=planned_optimizer_steps,
            conditional_variance=conditional_variance,
        )

    def _apply_flat_native(
        self,
        parameter_id: int,
        local_indices: torch.Tensor,
        values: torch.Tensor,
        *,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
        conditional_variance: torch.Tensor | None = None,
    ) -> None:
        """Apply one CAT-disabled parameter-local flat sparse update."""

        record = self._cat_disabled_record(parameter_id)
        self._validate_local_index_tensor(local_indices, record.coordinate_count, "local_indices")
        self._validate_update_tensor(values, tuple(local_indices.shape), "values", record.parameter)
        if conditional_variance is not None:
            self._validate_update_tensor(
                conditional_variance,
                tuple(local_indices.shape),
                "conditional_variance",
                record.parameter,
            )
        self._apply_cat_disabled_local(
            parameter_id,
            local_indices,
            values,
            completed_optimizer_steps=completed_optimizer_steps,
            planned_optimizer_steps=planned_optimizer_steps,
            conditional_variance=conditional_variance,
        )

    def _apply_parameter_update(
        self,
        parameter_id: int,
        update: torch.Tensor,
        *,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
        conditional_variance: torch.Tensor | None = None,
    ) -> None:
        """Apply one CAT-disabled full-parameter optimiser update."""

        record = self._cat_disabled_record(parameter_id)
        self._validate_update_tensor(update, tuple(record.parameter.shape), "update", record.parameter)
        if conditional_variance is not None:
            self._validate_update_tensor(
                conditional_variance,
                tuple(record.parameter.shape),
                "conditional_variance",
                record.parameter,
            )
        local = self._local_coordinate_descriptors[parameter_id]
        self._apply_cat_disabled_local(
            parameter_id,
            local,
            update.reshape(-1),
            completed_optimizer_steps=completed_optimizer_steps,
            planned_optimizer_steps=planned_optimizer_steps,
            conditional_variance=None
            if conditional_variance is None
            else conditional_variance.reshape(-1),
        )

    def _apply_direct_parameter_update(
        self,
        parameter_id: int,
        delta: torch.Tensor,
    ) -> None:
        """Apply one ordered CAT-disabled additive parameter mutation."""

        record = self._cat_disabled_record(parameter_id)
        self._validate_update_tensor(delta, tuple(record.parameter.shape), "delta", record.parameter)
        with torch.no_grad():
            record.parameter.add_(delta)

    def _apply_direct_parameter_updates(
        self,
        parameter_ids: Sequence[int],
        deltas: Sequence[torch.Tensor],
    ) -> None:
        """Apply an ordered CAT-disabled sequence of additive mutations."""

        if len(parameter_ids) != len(deltas):
            raise CATConfigurationError("parameter_ids and deltas must have identical length")
        if any(type(parameter_id) is not int for parameter_id in parameter_ids):
            raise CATConfigurationError("parameter_ids must contain only integer parameter IDs")
        if len(set(parameter_ids)) != len(parameter_ids):
            raise CATConfigurationError("direct multi-parameter updates require unique parameter IDs")
        for parameter_id, delta in zip(parameter_ids, deltas, strict=True):
            self._apply_direct_parameter_update(parameter_id, delta)

    def _cat_disabled_record(self, parameter_id: int) -> _ParameterRecord:
        """Implement the cat disabled record operation for the supplied inputs."""
        if self._logical_step is not None:
            raise CATConfigurationError(
                "CAT-disabled application methods cannot run inside a CAT logical transaction"
            )
        if type(parameter_id) is not int or parameter_id < 0 or parameter_id >= len(self.parameter_records):
            raise CATConfigurationError("parameter_id is outside the managed parameter table")
        return self.parameter_records[parameter_id]

    @staticmethod
    def _validate_update_tensor(
        tensor: torch.Tensor,
        shape: tuple[int, ...],
        name: str,
        parameter: torch.Tensor,
    ) -> None:
        """Implement the validate update tensor operation for the supplied inputs."""
        if not isinstance(tensor, torch.Tensor):
            raise CATConfigurationError(f"{name} must be a torch.Tensor")
        if tensor.device != parameter.device or tensor.dtype != parameter.dtype:
            raise CATConfigurationError(f"{name} must match the parameter device and dtype")
        if not tensor.is_contiguous():
            raise CATConfigurationError(f"{name} must be contiguous")
        if tuple(tensor.shape) != shape:
            raise CATConfigurationError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
        torch._assert_async(torch.isfinite(tensor).all())

    @staticmethod
    def _validate_local_index_tensor(
        indices: torch.Tensor,
        limit: int,
        name: str,
        *,
        require_unique_sorted: bool = True,
    ) -> None:
        """Implement the validate local index tensor operation for the supplied inputs."""
        if not isinstance(indices, torch.Tensor):
            raise CATConfigurationError(f"{name} must be a torch.Tensor")
        if indices.dtype != torch.int64 or indices.ndim != 1 or not indices.is_contiguous():
            raise CATConfigurationError(f"{name} must be a contiguous rank-one int64 tensor")
        if indices.numel() == 0:
            return
        torch._assert_async(((indices >= 0) & (indices < limit)).all())
        if require_unique_sorted:
            SparseUpdateApplier._validate_unique_sorted(indices, name)

    @staticmethod
    def _validate_unique_sorted(indices: torch.Tensor, name: str) -> None:
        """Implement the validate unique sorted operation for the supplied inputs."""
        if indices.numel() > 1:
            torch._assert_async(torch.all(indices[1:] > indices[:-1]))

    def _apply_cat_disabled_local(
        self,
        parameter_id: int,
        local_indices: torch.Tensor,
        values: torch.Tensor,
        *,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
        conditional_variance: torch.Tensor | None,
    ) -> None:
        """Apply one validated CAT-disabled local coordinate stream."""

        completed = _require_logical_counter(
            completed_optimizer_steps, "completed_optimizer_steps"
        )
        planned = _require_logical_counter(
            planned_optimizer_steps, "planned_optimizer_steps"
        )
        if planned <= 0 or completed >= planned:
            raise CATConfigurationError("Invalid optimiser step counters for CAT-disabled update.")
        record = self._cat_disabled_record(parameter_id)
        if local_indices.device != record.parameter.device:
            raise CATConfigurationError("local indices must be on the managed parameter device")
        if values.numel() != local_indices.numel():
            raise CATConfigurationError("values must align one-to-one with local indices")
        if conditional_variance is not None and conditional_variance.numel() != local_indices.numel():
            raise CATConfigurationError("conditional variance must align with local indices")
        learning_rate = self._resolve_learning_rate(
            completed,
            planned,
        )
        parameter_flat = record.parameter.view(-1)
        selected_parameter = parameter_flat.index_select(0, local_indices)
        effective_decay = self._decay_coefficient(parameter_id, "exact")
        update_rule = str(self.training_cfg.get("update_rule"))
        z = values
        if update_rule in {"sgd", "momentum"} and effective_decay:
            z = z.add(selected_parameter, alpha=effective_decay)
        clip_norm = float(self.training_cfg.get("grad_clip_norm", 0.0))
        if clip_norm > 0.0 and z.numel():
            norm = torch.linalg.vector_norm(z.to(dtype=torch.float64))
            scale = torch.clamp(
                self._cat_disabled_clip_norm / norm.clamp_min(1.0e-30),
                max=1.0,
            ).to(dtype=z.dtype)
            z = z * scale

        with torch.no_grad():
            if update_rule == "sgd":
                parameter_flat.index_add_(0, local_indices, z, alpha=-learning_rate)
                return
            if update_rule == "momentum":
                buffers = getattr(self, "momentum_buffers", None)
                if buffers is None:
                    raise CATConfigurationError("momentum application requires momentum buffers")
                buffer_flat = buffers[parameter_id].view(-1)
                previous = buffer_flat.index_select(0, local_indices)
                next_buffer = previous.mul(float(getattr(self, "momentum"))).add(z)
                buffer_flat.index_copy_(0, local_indices, next_buffer)
                parameter_flat.index_add_(0, local_indices, next_buffer, alpha=-learning_rate)
                return
            if update_rule not in {"adamw", "conditional_adam"}:
                raise CATConfigurationError(f"unsupported CAT-disabled update rule {update_rule!r}")
            if update_rule == "conditional_adam" and conditional_variance is None:
                raise CATConfigurationError("conditional_adam requires conditional variance")
            if conditional_variance is not None:
                torch._assert_async(torch.all(conditional_variance >= 0))
            first = getattr(self, "first_moments")[parameter_id].view(-1)
            second = getattr(self, "second_moments")[parameter_id].view(-1)
            step = getattr(self, "adam_steps")[parameter_id]
            last_completed = self._cat_disabled_last_completed_step[parameter_id]
            if completed < last_completed or completed > last_completed + 1:
                raise CATConfigurationError(
                    "CAT-disabled Adam steps must be sequential and may repeat only for segments "
                    "of the same logical optimiser step"
                )
            if completed > last_completed:
                torch._assert_async(step == completed)
                step.add_(1.0)
                self._cat_disabled_last_completed_step[parameter_id] = completed
            beta1 = float(getattr(self, "beta1"))
            beta2 = float(getattr(self, "beta2"))
            previous_first = first.index_select(0, local_indices)
            previous_second = second.index_select(0, local_indices)
            next_first = previous_first.mul(beta1).add(z, alpha=1.0 - beta1)
            second_input = z.square()
            if conditional_variance is not None:
                second_input = second_input.add(conditional_variance)
            next_second = previous_second.mul(beta2).add(second_input, alpha=1.0 - beta2)
            first.index_copy_(0, local_indices, next_first)
            second.index_copy_(0, local_indices, next_second)
            bias_first = next_first / (1.0 - beta1 ** step)
            bias_second = next_second / (1.0 - beta2 ** step)
            rule_step = bias_first / (bias_second.sqrt() + float(getattr(self, "eps")))
            if effective_decay:
                parameter_flat.index_add_(
                    0,
                    local_indices,
                    selected_parameter,
                    alpha=-learning_rate * effective_decay,
                )
            parameter_flat.index_add_(0, local_indices, rule_step, alpha=-learning_rate)
