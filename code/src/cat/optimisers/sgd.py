"""SGD and momentum sparse-update semantics."""

from __future__ import annotations

from typing import Any

import torch

from cat.common import CATConfigurationError

from .base import SparseUpdateApplier


class SGDOptimiser(SparseUpdateApplier):
    """Apply SGD, including momentum as the same optimiser family."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Validate supported SGD-family semantics and allocate rule state."""

        super().__init__(*args, **kwargs)
        options = self._typed_optimizer_options
        if options.rule not in {"sgd", "momentum"}:
            raise CATConfigurationError("SGDOptimiser supports only sgd and momentum rules.")
        self.update_rule = options.rule
        self.learning_rate = options.learning_rate
        weight_decay = options.weight_decay
        decay_mode = options.weight_decay_mode
        decay_scope = options.weight_decay_scope
        if weight_decay == 0.0:
            if decay_mode != "none" or decay_scope != "none":
                raise CATConfigurationError(
                    "Zero-decay SGD requires weight_decay_mode=weight_decay_scope='none'."
                )
        else:
            if decay_mode != "coupled":
                raise CATConfigurationError(
                    "Positive SGD/momentum weight decay must use coupled mode."
                )
            if decay_scope not in {
                "active_only",
                "exact_plus_estimated_stream",
                "all_trainable",
                "declared_parameter_group",
            }:
                raise CATConfigurationError("Positive SGD/momentum decay requires a declared decay scope.")
        self.weight_decay = weight_decay

        self.momentum = 0.0
        self.momentum_buffers: tuple[torch.Tensor, ...] = ()
        if self.update_rule == "sgd":
            return

        if options.momentum is None:
            raise CATConfigurationError("Momentum requires a momentum coefficient.")
        self.momentum = options.momentum
        self.momentum_buffers = tuple(
            torch.zeros_like(record.parameter, memory_format=torch.preserve_format)
            for record in self.parameter_records
        )

    def _apply_full_active_exact(
        self,
        values: Any,
        *,
        completed_optimizer_steps: int,
        planned_optimizer_steps: int,
    ) -> None:
        """Apply one full-domain exact SGD-family update without sparse descriptors."""

        self._validate_tensor(values, "values", torch.float32, ndim=1)
        if values.numel() != self.total_coordinates:
            raise CATConfigurationError(
                "Full-active exact values must cover exactly the managed domain."
            )
        self._prepare_logical_step(
            completed_optimizer_steps,
            planned_optimizer_steps,
            None,
            active_indices=self._full_active_indices,
            active_values=values,
            active_segment_descriptor=self._full_active_segment_descriptors,
            defer_device_checks=True,
        )
        try:
            self._require_logical_step()
            for segment_id, _ in enumerate(self.parameter_records):
                self.apply_global_native_indexed(
                    self._full_active_indices,
                    self._full_active_count,
                    values,
                    source="exact",
                    semantics=None,
                    segment_descriptor=self._full_active_segment_descriptors,
                    segment_id=segment_id,
                    defer_device_checks=True,
                )
        finally:
            self._finish_logical_step()
