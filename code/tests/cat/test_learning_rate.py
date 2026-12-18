"""Strict optimizer schedule tests."""

from __future__ import annotations

import math
import inspect

import pytest

from cat.common import CATConfigurationError
from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    OptimizerOptions,
)
from cat.optimisers.schedule import resolve_learning_rate
from cat.optimisers.schedule import resolve_learning_rate as public_resolve_learning_rate


def test_base_has_no_second_learning_rate_provider() -> None:
    import cat.optimisers.base as base

    assert "def resolve_learning_rate(" not in inspect.getsource(base)


def _optimizer(schedule: object, learning_rate: float = 1.0) -> OptimizerOptions:
    return OptimizerOptions(
        rule="sgd",
        learning_rate=learning_rate,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=schedule,
    )


def test_schedule_resolver_is_the_existing_base_resolver() -> None:
    assert public_resolve_learning_rate is resolve_learning_rate


def test_constant_schedule() -> None:
    assert resolve_learning_rate(
        _optimizer(ConstantSchedule(), learning_rate=0.2),
        completed_optimizer_steps=3,
        planned_optimizer_steps=10,
    ) == 0.2


def test_cosine_schedule_uses_inclusive_endpoints() -> None:
    cfg = _optimizer(CosineSchedule(kind="cosine", min_learning_rate=0.1))
    assert resolve_learning_rate(cfg, completed_optimizer_steps=0, planned_optimizer_steps=5) == 1.0
    assert math.isclose(
        resolve_learning_rate(cfg, completed_optimizer_steps=2, planned_optimizer_steps=5),
        0.55,
    )
    assert math.isclose(
        resolve_learning_rate(cfg, completed_optimizer_steps=4, planned_optimizer_steps=5),
        0.1,
    )
    assert resolve_learning_rate(cfg, completed_optimizer_steps=0, planned_optimizer_steps=1) == 1.0


def test_epoch_warmup_then_cosine() -> None:
    cfg = _optimizer(EpochWarmupCosineSchedule(
        kind="linear_warmup_epochs_cosine",
        warmup_epochs=2,
        warmup_start_factor=0.1,
        min_learning_rate=0.01,
        warmup_optimizer_steps=4,
    ))
    values = [
        resolve_learning_rate(cfg, completed_optimizer_steps=i, planned_optimizer_steps=8)
        for i in range(8)
    ]
    assert values[0] == 0.1
    assert values[3] == 1.0
    assert math.isclose(values[-1], 0.01)


def test_epoch_warmup_cosine_decay_interior_values() -> None:
    """The decay phase follows cosine at both interior points and its endpoints."""

    cfg = _optimizer(EpochWarmupCosineSchedule(
        kind="linear_warmup_epochs_cosine",
        warmup_epochs=2,
        warmup_start_factor=0.1,
        min_learning_rate=0.01,
        warmup_optimizer_steps=4,
    ))
    values = [
        resolve_learning_rate(cfg, completed_optimizer_steps=i, planned_optimizer_steps=8)
        for i in range(4, 8)
    ]
    assert values == pytest.approx([1.0, 0.7525, 0.2575, 0.01])


def test_epoch_warmup_cosine_one_point_decay_uses_minimum() -> None:
    """A single decay step uses the minimum without dividing by zero."""

    cfg = _optimizer(EpochWarmupCosineSchedule(
        kind="linear_warmup_epochs_cosine",
        warmup_epochs=1,
        warmup_start_factor=0.1,
        min_learning_rate=0.01,
        warmup_optimizer_steps=3,
    ))
    assert resolve_learning_rate(cfg, completed_optimizer_steps=3, planned_optimizer_steps=4) == 0.01


def test_fractional_warmup_and_decay() -> None:
    cfg = _optimizer(FractionWarmupLinearSchedule(
        kind="linear_warmup_fraction_linear_decay",
        warmup_fraction=0.25,
        start_learning_rate=0.0,
        final_learning_rate=0.0,
    ))
    values = [
        resolve_learning_rate(cfg, completed_optimizer_steps=i, planned_optimizer_steps=8)
        for i in range(8)
    ]
    assert values[:2] == [0.0, 1.0]
    assert values[-1] == 0.0


def test_schedule_rejects_out_of_horizon_step() -> None:
    with pytest.raises(CATConfigurationError):
        resolve_learning_rate(
            _optimizer(ConstantSchedule()),
            completed_optimizer_steps=2,
            planned_optimizer_steps=2,
        )


def test_one_point_schedule_segments_use_declared_endpoints_without_division_by_zero() -> None:
    """Warmup and decay segments of one point resolve to their declared endpoints."""

    epoch = _optimizer(EpochWarmupCosineSchedule(
        kind="linear_warmup_epochs_cosine",
        warmup_epochs=1,
        warmup_start_factor=0.25,
        min_learning_rate=0.1,
        warmup_optimizer_steps=1,
    ))
    assert resolve_learning_rate(epoch, completed_optimizer_steps=0, planned_optimizer_steps=2) == 1.0
    assert resolve_learning_rate(epoch, completed_optimizer_steps=1, planned_optimizer_steps=2) == 0.1

    fractional = _optimizer(FractionWarmupLinearSchedule(
        kind="linear_warmup_fraction_linear_decay",
        warmup_fraction=0.5,
        start_learning_rate=0.0,
        final_learning_rate=0.0,
    ))
    assert resolve_learning_rate(fractional, completed_optimizer_steps=0, planned_optimizer_steps=2) == 1.0
    assert resolve_learning_rate(fractional, completed_optimizer_steps=1, planned_optimizer_steps=2) == 0.0
