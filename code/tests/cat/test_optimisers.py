"""Direct tests for optimiser ownership, construction, and update operands."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch

from cat import (
    CATOptions,
    DistributionOptions,
    EstimatorOptions,
    SelectorOptions,
    build_cat_step,
)
from cat.estimators.base import EstimateResult
from cat.options import ConstantSchedule, OptimizerOptions
from cat.optimisers.adamw import AdamWOptimiser
from cat.optimisers.base import SparseUpdateApplier
from cat.optimisers.conditional_adam import ConditionalAdamOptimiser
from cat.optimisers.sgd import SGDOptimiser


pytestmark = pytest.mark.cuda


class _Model(torch.nn.Module):
    """Small CUDA model with two managed FP32 parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Parameter(torch.ones(2, device="cuda"))
        self.second = torch.nn.Parameter(torch.ones(2, device="cuda"))

    def forward(self, batch: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return a value without running during construction."""

        del kwargs
        return batch + self.first.sum() + self.second.sum()


def _options(rule: str) -> OptimizerOptions:
    """Return valid public options for one CAT optimiser rule."""

    values: dict[str, Any] = {
        "rule": rule,
        "learning_rate": 0.1,
        "weight_decay": 0.0,
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "grad_clip_norm": 0.0,
        "grad_clip_scope": "none",
        "momentum": 0.9 if rule == "momentum" else None,
        "beta1": 0.9 if rule in {"adamw", "conditional_adam"} else None,
        "beta2": 0.999 if rule in {"adamw", "conditional_adam"} else None,
        "eps": 1.0e-8 if rule in {"adamw", "conditional_adam"} else None,
        "lr_schedule": ConstantSchedule(),
    }
    return OptimizerOptions(**values)


def _build(rule: str) -> Any:
    """Construct one CAT step without executing a batch or callback."""

    return build_cat_step(
        _Model(),
        options=CATOptions(
            seed=13,
            closure="None",
            compute_level="cpp_kernel",
            planned_steps=1,
            active_count=4 if rule == "conditional_adam" else 1,
            optimizer=_options(rule),
        ),
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=EstimatorOptions(name="zero"),
        distribution=DistributionOptions(),
        loss_fn=lambda *_args, **_kwargs: None,
        exact_values_fn=lambda *_args, **_kwargs: None,
    )


def _manual_sgd(*, weight_decay: float = 0.0) -> SGDOptimiser:
    """Construct one native SGD applier for direct operand tests."""

    parameter = torch.nn.Parameter(torch.tensor([2.0, 3.0], device="cuda"))
    training = {
        "update_rule": "sgd",
        "learning_rate": 0.1,
        "weight_decay": weight_decay,
        "grad_clip_norm": 0.0,
        "lr_schedule": {"kind": "constant"},
    }
    optimizer = OptimizerOptions(
        rule="sgd",
        learning_rate=0.1,
        weight_decay=weight_decay,
        weight_decay_mode="coupled" if weight_decay else "none",
        weight_decay_scope="all_trainable" if weight_decay else "none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=ConstantSchedule(),
    )
    return SGDOptimiser(
        (("weight", parameter),),
        training,
        optimizer,
        {"weight": (0, 2)},
        decay_parameter_membership=(bool(weight_decay),),
        parameter_group_records=(("weight", 1.0 if weight_decay else 0.0),),
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
    )


def _manual_adam() -> AdamWOptimiser:
    """Construct one native AdamW applier for preparation and update tests."""

    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="cuda"))
    training = {
        "update_rule": "adamw",
        "learning_rate": 0.1,
        "weight_decay": 0.0,
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "grad_clip_norm": 0.0,
        "grad_clip_scope": "none",
        "beta1": 0.9,
        "beta2": 0.99,
        "eps": 1.0e-8,
        "lr_schedule": {"kind": "constant"},
    }
    config = OptimizerOptions(
        rule="adamw",
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=0.9,
        beta2=0.99,
        eps=1.0e-8,
        lr_schedule=ConstantSchedule(),
    )
    return AdamWOptimiser(
        (("weight", parameter),),
        training,
        config,
        {"weight": (0, 2)},
        decay_parameter_membership=(False,),
        parameter_group_records=(("weight", 0.0),),
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
    )


def test_F1906_cat_owns_the_selected_optimiser_without_gradient_framework() -> None:
    """CAT owns the selected optimiser and does not construct a gradient framework."""

    source = inspect.getsource(SparseUpdateApplier)
    assert "torch.optim" not in source
    assert "torch.autograd" not in source
    assert isinstance(_build("sgd")._optimiser, SGDOptimiser)


@pytest.mark.parametrize(
    ("rule", "expected"),
    (
        ("sgd", SGDOptimiser),
        ("momentum", SGDOptimiser),
        ("adamw", AdamWOptimiser),
        ("conditional_adam", ConditionalAdamOptimiser),
    ),
)
def test_F1927_construction_allocates_only_configured_rule_state(
    rule: str,
    expected: type[Any],
) -> None:
    """Construction binds one configured rule and allocates only its required state."""

    optimiser = _build(rule)._optimiser
    assert isinstance(optimiser, expected)
    if rule == "sgd":
        assert optimiser.momentum_buffers == ()
        assert not hasattr(optimiser, "first_moments")
        assert not hasattr(optimiser, "second_moments")
    elif rule == "momentum":
        assert len(optimiser.momentum_buffers) == 2
        assert not hasattr(optimiser, "first_moments")
        assert not hasattr(optimiser, "second_moments")
    else:
        assert not hasattr(optimiser, "momentum_buffers") or optimiser.momentum_buffers == ()
        assert len(optimiser.first_moments) == 2
        assert len(optimiser.second_moments) == 2
        assert len(optimiser.adam_steps) == 2


def test_F2003_literal_zero_uses_no_value_and_still_applies_coupled_decay() -> None:
    """Logical Zero supplies zero input while the configured SGD decay still moves state."""

    optimiser = _manual_sgd(weight_decay=0.5)
    descriptor = torch.tensor([[0, 1]], dtype=torch.int64, device="cuda")
    optimiser._prepare_logical_step(
        0,
        1,
        EstimateResult(None, "logical_zero", None),
        dormant_segment_descriptor=descriptor,
    )
    optimiser.apply_global_native_indexed(
        torch.tensor([0], dtype=torch.int64, device="cuda"),
        torch.tensor(1, dtype=torch.int64, device="cuda"),
        None,
        source="estimated",
        semantics="logical_zero",
        segment_descriptor=descriptor,
        segment_id=0,
    )
    optimiser._finish_logical_step()
    torch.cuda.synchronize()

    assert optimiser.parameter_records[0].parameter.detach().tolist() == pytest.approx([1.9, 3.0])


def test_F2004_adam_time_advances_in_scalar_preparation() -> None:
    """Adam preparation advances time without receiving a coordinate update input."""

    optimiser = _manual_adam()
    descriptor = torch.tensor([[0, 2]], dtype=torch.int64, device="cuda")
    optimiser._prepare_logical_step(
        0,
        1,
        EstimateResult(None, "logical_zero", None),
        active_segment_descriptor=descriptor,
    )
    torch.cuda.synchronize()

    assert optimiser._adam_step_vector.tolist() == pytest.approx([1.0])
    torch.testing.assert_close(
        optimiser._adam_denominators,
        torch.tensor([[0.1, 0.01]], dtype=torch.float64, device="cuda"),
    )
    optimiser._finish_logical_step()


def test_F2048_coordinate_update_reads_prepared_denominator_without_advancing_time() -> None:
    """An Adam coordinate update consumes prepared denominators and leaves time unchanged."""

    optimiser = _manual_adam()
    descriptor = torch.tensor([[0, 2]], dtype=torch.int64, device="cuda")
    optimiser._prepare_logical_step(
        0,
        1,
        EstimateResult(None, "logical_zero", None),
        active_segment_descriptor=descriptor,
    )
    before = optimiser._adam_step_vector.detach().clone()
    optimiser.apply_global_native_indexed(
        torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
        torch.tensor(2, dtype=torch.int64, device="cuda"),
        torch.tensor([1.0, -1.0], dtype=torch.float32, device="cuda"),
        source="exact",
        semantics=None,
        segment_descriptor=descriptor,
        segment_id=0,
    )
    optimiser._finish_logical_step()
    torch.cuda.synchronize()

    torch.testing.assert_close(optimiser._adam_step_vector, before)


def test_F2049_indexed_update_passes_the_declared_native_operand_contract() -> None:
    """The indexed path passes parameter spans, compact data, coefficients, latches, and descriptors."""

    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)
    for operand in (
        "record.parameter",
        "record.flat_start",
        "record.flat_stop",
        "indices",
        "transaction.learning_rate",
        "effective_weight_decay",
        "clip_scale",
        "self.fatal_selector_status",
        "self.fatal_estimator_status",
        "segment_descriptor",
        "segment_id",
        "logical_zero",
    ):
        assert operand in source
