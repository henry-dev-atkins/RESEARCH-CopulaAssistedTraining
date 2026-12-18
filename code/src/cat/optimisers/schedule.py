"""Typed learning-rate schedule evaluation."""

from __future__ import annotations

import math

from cat.common import CATConfigurationError
from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    OptimizerOptions,
)


def _inclusive_linear(start: float, stop: float, index: int, count: int) -> float:
    """Implement the inclusive linear operation for the supplied inputs."""
    if count <= 1:
        return stop
    return start + (stop - start) * (index / (count - 1))


def resolve_learning_rate(
    optimizer: OptimizerOptions,
    *,
    completed_optimizer_steps: int,
    planned_optimizer_steps: int,
) -> float:
    """Evaluate one typed schedule over an explicit half-open step horizon."""

    step = completed_optimizer_steps
    total = planned_optimizer_steps
    if type(step) is not int or type(total) is not int or total <= 0 or not 0 <= step < total:
        raise CATConfigurationError("learning-rate schedule step is outside the planned horizon")
    base = optimizer.learning_rate
    schedule = optimizer.lr_schedule
    if isinstance(schedule, ConstantSchedule):
        value = base
    elif isinstance(schedule, CosineSchedule):
        if not 0.0 <= schedule.min_learning_rate < base:
            raise CATConfigurationError("cosine minimum learning rate is outside [0, base)")
        value = (
            base
            if total == 1
            else schedule.min_learning_rate
            + 0.5 * (base - schedule.min_learning_rate)
            * (1.0 + math.cos(math.pi * step / (total - 1)))
        )
    elif isinstance(schedule, EpochWarmupCosineSchedule):
        warmup = schedule.warmup_optimizer_steps
        if warmup is None or not 1 <= warmup < total:
            raise CATConfigurationError("epoch schedule requires 1 <= warmup_optimizer_steps < T")
        if not 0.0 <= schedule.min_learning_rate < base:
            raise CATConfigurationError("cosine minimum learning rate is outside [0, base)")
        if step < warmup:
            value = _inclusive_linear(schedule.warmup_start_factor * base, base, step, warmup)
        else:
            decay_steps = total - warmup
            value = (
                schedule.min_learning_rate
                if decay_steps == 1
                else schedule.min_learning_rate
                + 0.5 * (base - schedule.min_learning_rate)
                * (1.0 + math.cos(math.pi * (step - warmup) / (decay_steps - 1)))
            )
    elif isinstance(schedule, FractionWarmupLinearSchedule):
        if schedule.start_learning_rate != 0.0 or schedule.final_learning_rate != 0.0:
            raise CATConfigurationError("fractional schedule start and final rates must be zero")
        warmup = math.ceil(schedule.warmup_fraction * total)
        value = (
            _inclusive_linear(schedule.start_learning_rate, base, step, warmup)
            if step < warmup
            else _inclusive_linear(base, schedule.final_learning_rate, step - warmup, total - warmup)
        )
    else:
        raise CATConfigurationError("unsupported learning-rate schedule")
    if not math.isfinite(value) or value < 0.0:
        raise CATConfigurationError("resolved learning rate is non-finite or negative")
    return float(value)


__all__ = ["resolve_learning_rate"]
