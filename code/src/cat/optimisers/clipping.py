"""Deterministic logical-stream clipping primitives."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch

from cat.common import CATConfigurationError


@dataclass(frozen=True)
class ClipScaleAliases:
    """Setup-owned active and dormant FP64 device scale aliases."""

    active: Any
    dormant: Any
    dormant_non_unit: Any


@dataclass(frozen=True)
class ClipPreparationContext:
    """Descriptor-addressed active stream metadata for one logical step."""

    active_indices: Any
    active_segment_descriptor: Any
    dormant_indices: Any | None
    dormant_segment_descriptor: Any | None


class LogicalStreamClipper:
    """Compute the declared FP64 norm without materialising a full stream."""

    def __init__(
        self,
        parameter_records: tuple[Any, ...],
        *,
        clip_norm: float,
        scope: Literal["none", "exact_only", "exact_plus_estimated_stream"],
        active_decay_coefficients: tuple[float, ...] = (),
        dormant_decay_coefficients: tuple[float, ...] = (),
        fatal_selector_status: Any,
        fatal_estimator_status: Any,
    ) -> None:
        """Store static clipping policy and workspace capacity."""

        self.parameter_records = parameter_records
        self.parameter_count = len(parameter_records)
        self.clip_norm = clip_norm
        self.scope = scope
        self.active_decay_coefficients = (
            tuple(self._finite_decay(value, "active_decay_coefficients") for value in active_decay_coefficients)
            if active_decay_coefficients
            else (0.0,) * self.parameter_count
        )
        self.dormant_decay_coefficients = (
            tuple(self._finite_decay(value, "dormant_decay_coefficients") for value in dormant_decay_coefficients)
            if dormant_decay_coefficients
            else (0.0,) * self.parameter_count
        )
        self.fatal_selector_status = fatal_selector_status
        self.fatal_estimator_status = fatal_estimator_status
        if self.parameter_count <= 0:
            raise CATConfigurationError("LogicalStreamClipper requires managed parameters.")
        self._validate_parameter_records(parameter_records)
        if self.scope not in {"exact_only", "exact_plus_estimated_stream"}:
            raise CATConfigurationError("Positive gradient clipping requires a supported clip scope.")
        if self.clip_norm <= 0.0:
            raise CATConfigurationError("LogicalStreamClipper requires a positive clip norm.")
        if len(self.active_decay_coefficients) != self.parameter_count:
            raise CATConfigurationError("Active decay coefficients must match managed parameters.")
        if len(self.dormant_decay_coefficients) != self.parameter_count:
            raise CATConfigurationError("Dormant decay coefficients must match managed parameters.")
        device = parameter_records[0].parameter.device
        self.clip_partial_sums = torch.empty(2 * self.parameter_count, dtype=torch.float64, device=device)
        self.clip_scale_active = torch.ones((), dtype=torch.float64, device=device)
        self.clip_scale_dormant = torch.ones((), dtype=torch.float64, device=device)
        self.clip_scale_dormant_non_unit = torch.zeros((), dtype=torch.bool, device=device)
        self.physical_norm_flops = torch.zeros((), dtype=torch.int64, device=device)
        tree_leaves = max(
            2 * self.parameter_count,
            *(int(record.parameter.numel()) for record in parameter_records),
        )
        padded_tree_leaves = 1 << (tree_leaves - 1).bit_length()
        self.workspace = torch.empty(
            padded_tree_leaves * torch.finfo(torch.float64).bits // 8,
            dtype=torch.uint8,
            device=device,
        )
        self.empty_values = torch.empty(0, dtype=torch.float32, device=device)

    def prepare(self, selection: Any, g_A: Any, result: Any) -> ClipScaleAliases:
        """Prepare deterministic scales without changing logical inputs."""

        self._require_ops()
        self.clip_scale_dormant_non_unit.zero_()
        context = self._resolve_context(selection)
        if g_A is None:
            raise CATConfigurationError("Positive clipping requires exact active values.")
        active_values = g_A
        self._validate_values(active_values, "exact active values")
        if (context.dormant_indices is None) != (context.dormant_segment_descriptor is None):
            raise CATConfigurationError("Dormant clipping indices and descriptors must be supplied together.")
        include_dormant = (
            self.scope == "exact_plus_estimated_stream"
            and context.dormant_segment_descriptor is not None
        )
        if include_dormant and result is None:
            raise CATConfigurationError("exact_plus_estimated_stream clipping requires dormant estimate context.")
        torch.ops.CAT.logical_stream_clip_begin_out(
            self.fatal_selector_status,
            self.fatal_estimator_status,
            self.clip_partial_sums,
            self.clip_scale_active,
            self.clip_scale_dormant,
            self.physical_norm_flops,
        )
        for parameter_id, record in enumerate(self.parameter_records):
            torch.ops.CAT.logical_segment_clip_sumsq_out(
                record.parameter.view(-1),
                context.active_indices,
                active_values,
                record.flat_start,
                record.flat_stop,
                self.active_decay_coefficients[parameter_id],
                False,
                context.active_segment_descriptor,
                parameter_id,
                2 * parameter_id,
                self.fatal_selector_status,
                self.fatal_estimator_status,
                self.clip_partial_sums,
                self.workspace,
                self.physical_norm_flops,
            )
            if include_dormant:
                dormant = result
                dormant_indices = context.dormant_indices
                if dormant_indices is None:
                    raise CATConfigurationError(
                        "exact_plus_estimated_stream clipping requires dormant indices."
                    )
                dormant_values = getattr(dormant, "values", None)
                logical_zero = getattr(dormant, "semantics", None) == "logical_zero"
                if not logical_zero:
                    self._validate_values(dormant_values, "estimated dormant values")
                torch.ops.CAT.logical_segment_clip_sumsq_out(
                    record.parameter.view(-1),
                    dormant_indices,
                    self.empty_values if logical_zero else dormant_values,
                    record.flat_start,
                    record.flat_stop,
                    self.dormant_decay_coefficients[parameter_id],
                    logical_zero,
                    context.dormant_segment_descriptor,
                    parameter_id,
                    2 * parameter_id + 1,
                    self.fatal_selector_status,
                    self.fatal_estimator_status,
                    self.clip_partial_sums,
                    self.workspace,
                    self.physical_norm_flops,
                )
        torch.ops.CAT.logical_stream_clip_finalize_out(
            self.clip_norm,
            1 if self.scope == "exact_only" else 2,
            self.fatal_selector_status,
            self.fatal_estimator_status,
            self.clip_partial_sums,
            self.clip_scale_active,
            self.clip_scale_dormant,
            self.workspace,
            self.physical_norm_flops,
        )
        # Keep the branch fact on the active stream.  The measurement recorder
        # snapshots this scalar later without synchronising the training step.
        torch.ne(self.clip_scale_dormant, 1.0, out=self.clip_scale_dormant_non_unit)
        return ClipScaleAliases(
            active=self.clip_scale_active,
            dormant=self.clip_scale_dormant,
            dormant_non_unit=self.clip_scale_dormant_non_unit,
        )

    @staticmethod
    def _finite_decay(value: Any, name: str) -> float:
        """Implement the finite decay operation for the supplied inputs."""
        resolved = float(value)
        if not math.isfinite(resolved):
            raise CATConfigurationError(f"{name} must contain finite values")
        return resolved

    @staticmethod
    def _validate_parameter_records(records: tuple[Any, ...]) -> None:
        """Implement the validate parameter records operation for the supplied inputs."""
        expected_start = 0
        device = None
        for record in records:
            parameter = getattr(record, "parameter", None)
            start = getattr(record, "flat_start", None)
            stop = getattr(record, "flat_stop", None)
            if not isinstance(parameter, torch.Tensor) or not parameter.is_cuda:
                raise CATConfigurationError("managed clipping parameters must be CUDA tensors")
            if parameter.dtype != torch.float32 or not parameter.is_contiguous():
                raise CATConfigurationError("managed clipping parameters must be contiguous FP32 tensors")
            if type(start) is not int or type(stop) is not int or start != expected_start or stop <= start:
                raise CATConfigurationError("managed clipping spans must be exact, ordered and non-empty")
            if stop - start != parameter.numel():
                raise CATConfigurationError("managed clipping span length must match parameter size")
            if device is None:
                device = parameter.device
            elif parameter.device != device:
                raise CATConfigurationError("managed clipping parameters must use one CUDA device")
            expected_start = stop

    @staticmethod
    def _validate_values(values: Any, name: str) -> None:
        """Implement the validate values operation for the supplied inputs."""
        if not isinstance(values, torch.Tensor) or not values.is_cuda:
            raise CATConfigurationError(f"{name} must be a CUDA tensor")
        if values.dtype != torch.float32 or values.ndim != 1 or not values.is_contiguous():
            raise CATConfigurationError(f"{name} must be a contiguous CUDA FP32 vector")

    @staticmethod
    def _resolve_context(selection: Any) -> ClipPreparationContext:
        """Implement the resolve context operation for the supplied inputs."""
        if isinstance(selection, ClipPreparationContext):
            return selection
        active_indices = getattr(selection, "active_indices", None)
        active_descriptor = getattr(selection, "active_segment_descriptor", None)
        dormant_indices = getattr(selection, "dormant_indices", None)
        dormant_descriptor = getattr(selection, "dormant_segment_descriptor", None)
        if active_indices is None or active_descriptor is None:
            raise CATConfigurationError(
                "Positive clipping requires active indices and active segment descriptors."
            )
        return ClipPreparationContext(
            active_indices=active_indices,
            active_segment_descriptor=active_descriptor,
            dormant_indices=dormant_indices,
            dormant_segment_descriptor=dormant_descriptor,
        )

    @staticmethod
    def _require_attr(value: Any, name: str) -> Any:
        """Implement the require attr operation for the supplied inputs."""
        resolved = getattr(value, name, None)
        if resolved is None:
            raise CATConfigurationError(f"Positive clipping requires estimate_result.{name}.")
        return resolved

    @staticmethod
    def _require_ops() -> None:
        """Implement the require ops operation for the supplied inputs."""
        namespace = getattr(torch.ops, "CAT", None)
        missing = [
            name
            for name in (
                "logical_stream_clip_begin_out",
                "logical_segment_clip_sumsq_out",
                "logical_stream_clip_finalize_out",
            )
            if namespace is None or not hasattr(namespace, name)
        ]
        if missing:
            raise CATConfigurationError(
                "Positive clipping requires registered native CUDA clipping ops: "
                + ", ".join(missing)
            )
