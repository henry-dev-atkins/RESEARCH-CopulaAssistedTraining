"""AdamW sparse-update semantics."""

from __future__ import annotations

import math
from typing import Any

import torch

from cat.common import CATConfigurationError

from .base import SparseUpdateApplier


class _AdamTensorOptimiser(SparseUpdateApplier):
    """Shared no-decay/no-clipping Adam-family tensor recurrence."""

    update_rule_name = "adamw"
    require_conditional_variance = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Validate Adam-family semantics and allocate moment state."""

        super().__init__(*args, **kwargs)
        options = self._typed_optimizer_options
        if options.rule != self.update_rule_name:
            raise CATConfigurationError(
                f"{type(self).__name__} requires update_rule='{self.update_rule_name}'."
            )
        self.learning_rate = options.learning_rate
        weight_decay = options.weight_decay
        decay_mode = options.weight_decay_mode
        decay_scope = options.weight_decay_scope
        if weight_decay == 0.0:
            if decay_mode != "none" or decay_scope != "none":
                raise CATConfigurationError(
                    "Zero-decay Adam-family updates require weight_decay_mode=weight_decay_scope='none'."
                )
        else:
            if decay_mode != "decoupled":
                raise CATConfigurationError(
                    "Positive Adam-family weight decay must use decoupled mode."
                )
            if decay_scope not in {
                "active_only",
                "exact_plus_estimated_stream",
                "all_trainable",
                "declared_parameter_group",
            }:
                raise CATConfigurationError("Positive Adam-family decay requires a declared decay scope.")
        self.weight_decay = weight_decay
        if options.beta1 is None or options.beta2 is None or options.eps is None:
            raise CATConfigurationError("Adam-family optimiser options are incomplete.")
        self.beta1 = options.beta1
        self.beta2 = options.beta2
        self.eps = options.eps
        self.first_moments = tuple(
            torch.zeros_like(record.parameter, memory_format=torch.preserve_format)
            for record in self.parameter_records
        )
        self.second_moments = tuple(
            torch.zeros_like(record.parameter, memory_format=torch.preserve_format)
            for record in self.parameter_records
        )
        self._allocate_adam_time()

    @staticmethod
    def _require_positive_float(value: Any, name: str) -> float:
        """Implement the require positive float operation for the supplied inputs."""
        resolved = _AdamTensorOptimiser._coerce_float(value, name)
        if resolved <= 0.0:
            raise CATConfigurationError(f"{name} must be finite and positive.")
        return resolved

    @staticmethod
    def _require_nonnegative_float(value: Any, name: str) -> float:
        """Implement the require nonnegative float operation for the supplied inputs."""
        resolved = _AdamTensorOptimiser._coerce_float(value, name)
        if resolved < 0.0:
            raise CATConfigurationError(f"{name} must be finite and nonnegative.")
        return resolved

    @staticmethod
    def _require_unit_interval_float(value: Any, name: str) -> float:
        """Implement the require unit interval float operation for the supplied inputs."""
        resolved = _AdamTensorOptimiser._coerce_float(value, name)
        if not 0.0 <= resolved < 1.0:
            raise CATConfigurationError(f"{name} must satisfy 0 <= value < 1.")
        return resolved

    @staticmethod
    def _coerce_float(value: Any, name: str) -> float:
        """Implement the coerce float operation for the supplied inputs."""
        if value is None:
            raise CATConfigurationError(f"{name} is required.")
        resolved = float(value)
        if not math.isfinite(resolved):
            raise CATConfigurationError(f"{name} must be finite.")
        return resolved


class AdamWOptimiser(_AdamTensorOptimiser):
    """Apply Adam moments with imputed-square dormant second moments."""
