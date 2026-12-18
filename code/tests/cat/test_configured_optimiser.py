"""Focused tests for configured CAT optimiser construction."""

from __future__ import annotations

from collections.abc import Callable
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
from cat.options import ConstantSchedule, OptimizerOptions
from cat.optimisers.adamw import AdamWOptimiser
from cat.optimisers.base import SparseUpdateApplier
from cat.optimisers.conditional_adam import ConditionalAdamOptimiser
from cat.optimisers.sgd import SGDOptimiser
from experiments import training


pytestmark = pytest.mark.cuda


class _TwoParameterModel(torch.nn.Module):
    """Small CUDA model with two managed parameters and no construction work."""

    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Parameter(torch.ones(2, device="cuda"))
        self.second = torch.nn.Parameter(torch.ones(2, device="cuda"))

    def forward(self, batch: Any, **kwargs: Any) -> torch.Tensor:
        """Return a simple tensor if a caller accidentally executes the model."""

        del kwargs
        return batch + self.first.sum() + self.second.sum()


def _configuration(rule: str, *, learning_rate: float = 0.1) -> dict[str, Any]:
    """Return valid typed-optimiser constructor inputs for one rule."""

    config: dict[str, Any] = {
        "rule": rule,
        "learning_rate": learning_rate,
        "weight_decay": 0.0,
        "grad_clip_norm": 0.0,
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "grad_clip_scope": "none",
        "momentum": None,
        "beta1": None,
        "beta2": None,
        "eps": None,
        "lr_schedule": ConstantSchedule(),
    }
    if rule == "momentum":
        config["momentum"] = 0.9
    if rule in {"adamw", "conditional_adam"}:
        config.update(
            {
                "weight_decay": 0.1,
                "beta1": 0.9,
                "beta2": 0.999,
                "eps": 1.0e-8,
                "weight_decay_mode": "decoupled",
                "weight_decay_scope": "all_trainable",
            }
        )
    return config


def _build(
    model: torch.nn.Module,
    rule: str,
    calls: list[str],
    *,
    learning_rate: float = 0.1,
) -> Any:
    """Construct a CAT step through the typed public optimiser boundary."""

    options = CATOptions(
        seed=7,
        closure="None",
        compute_level="cpp_kernel",
        planned_steps=1,
        active_count=4 if rule == "conditional_adam" else 1,
        optimizer=OptimizerOptions(**_configuration(rule, learning_rate=learning_rate)),
    )
    return build_cat_step(
        model,
        options=options,
        selector=SelectorOptions(name="random", unit="flat_parameter"),
        estimator=EstimatorOptions(name="zero"),
        distribution=DistributionOptions(),
        loss_fn=lambda *args, **kwargs: calls.append("loss"),
        exact_values_fn=lambda *args, **kwargs: calls.append("exact"),
    )


@pytest.mark.parametrize(
    ("rule", "expected"),
    (
        ("sgd", SGDOptimiser),
        ("momentum", SGDOptimiser),
        ("adamw", AdamWOptimiser),
        ("conditional_adam", ConditionalAdamOptimiser),
    ),
)
def test_public_builder_binds_one_rule_specific_optimiser(
    rule: str,
    expected: type[Any],
) -> None:
    """Build one configured optimiser without running model or callback work."""

    model = _TwoParameterModel()
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    calls: list[str] = []

    step = _build(model, rule, calls)

    assert isinstance(step._optimiser, expected)
    assert calls == []
    assert all(torch.equal(before[name], value) for name, value in model.named_parameters())
    if rule == "sgd":
        assert step._optimiser.momentum_buffers == ()
    elif rule == "momentum":
        assert len(step._optimiser.momentum_buffers) == 2
    else:
        assert len(step._optimiser.first_moments) == 2
        assert len(step._optimiser.second_moments) == 2
        assert len(step._optimiser.adam_steps) == 2


@pytest.mark.parametrize("rule", ("momentum", "adamw", "conditional_adam"))
def test_rule_state_is_setup_zero_and_uses_fixed_tensor_layout(rule: str) -> None:
    """Optimiser state exists before execution and has the declared zero layout."""

    step = _build(_TwoParameterModel(), rule, [])
    optimiser = step._optimiser

    if rule == "momentum":
        assert all(torch.count_nonzero(buffer).item() == 0 for buffer in optimiser.momentum_buffers)
        assert not hasattr(optimiser, "first_moments")
        assert not hasattr(optimiser, "second_moments")
        return

    assert not hasattr(optimiser, "momentum_buffers") or optimiser.momentum_buffers == ()
    assert all(torch.count_nonzero(buffer).item() == 0 for buffer in optimiser.first_moments)
    assert all(torch.count_nonzero(buffer).item() == 0 for buffer in optimiser.second_moments)
    assert optimiser._adam_step_vector.dtype == torch.float64
    assert optimiser._adam_denominators.dtype == torch.float64
    assert torch.count_nonzero(optimiser._adam_step_vector).item() == 0
    assert torch.count_nonzero(optimiser._adam_denominators).item() == 0


@pytest.mark.parametrize("rule", ("sgd", "momentum", "adamw", "conditional_adam"))
def test_configured_builder_allocates_only_selected_rule_state(rule: str) -> None:
    """Each configured optimiser owns only the state required by its update rule."""

    optimiser = _build(_TwoParameterModel(), rule, [])._optimiser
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
        assert optimiser.beta1 == pytest.approx(0.9)
        assert optimiser.beta2 == pytest.approx(0.999)
        assert optimiser.eps == pytest.approx(1.0e-8)


def test_sgd_and_momentum_native_branches_have_only_declared_state_inputs() -> None:
    """SGD passes no state tensor, while momentum passes only its momentum buffer and scalar."""

    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)
    sgd = source[source.index('if update_rule == "sgd":') : source.index('if update_rule == "momentum":')]
    momentum = source[source.index('if update_rule == "momentum":') : source.index('if update_rule in {"adamw", "conditional_adam"}:')]
    assert "momentum_buffers" not in sgd
    assert "compact_indexed_sgd_update_trusted_(" in sgd
    assert "momentum_buffers = getattr(self, \"momentum_buffers\")" in momentum
    assert "float(getattr(self, \"momentum\"))" in momentum


def test_temporal_momentum_runtime_uses_declared_zero_decay_contract() -> None:
    """The CAT momentum boundary retains the declared temporal optimiser values."""

    optimiser = _build(_TwoParameterModel(), "momentum", [], learning_rate=1.0)._optimiser

    assert optimiser.update_rule == "momentum"
    assert optimiser.learning_rate == 1.0
    assert optimiser.momentum == 0.9
    assert optimiser.weight_decay == 0.0
    assert optimiser._typed_optimizer_options.weight_decay_mode == "none"
    assert optimiser._typed_optimizer_options.weight_decay_scope == "none"
    assert optimiser._typed_optimizer_options.grad_clip_norm == 0.0
    assert optimiser._typed_optimizer_options.grad_clip_scope == "none"
    assert optimiser._typed_optimizer_options.lr_schedule.kind == "constant"


def test_ordinary_momentum_constructor_pins_zero_dampening_and_non_nesterov() -> None:
    source = inspect.getsource(training.build_optimiser)

    assert "dampening=0.0" in source
    assert "nesterov=False" in source
    assert "maximize=False" in source
    assert "foreach=False" in source
    assert "differentiable=False" in source
    assert "fused=False" in source
    assert "amsgrad=False" in source


@pytest.mark.parametrize(
    "change",
    (
        lambda config: config.update(rule="unknown"),
        lambda config: config.update(weight_decay_scope="none"),
        lambda config: config.update(beta1=1.0),
    ),
)
def test_typed_options_reject_invalid_rule_or_group_configuration(
    change: Callable[[dict[str, Any]], None],
) -> None:
    """Reject malformed setup before returning a CAT step."""

    config = _configuration("adamw")
    change(config)

    with pytest.raises(ValueError):
        OptimizerOptions(**config)


def test_public_builder_exposes_ordered_parameter_group_records() -> None:
    """Expose parameter names and decay coefficients in model order."""

    model = _TwoParameterModel()
    step = _build(model, "adamw", [])

    assert step._optimiser.parameter_group_records == (("first", 1.0), ("second", 1.0))


def test_ordinary_builder_records_ordered_decay_membership_without_digest() -> None:
    """Keep ordinary decay membership as ordered names and coefficients."""

    source = inspect.getsource(training.build_optimiser)

    assert "actual_groups = tuple" in source
    assert "optimiser.cat_ordered_parameter_groups = actual_groups" in source
    assert "optimiser.cat_parameter_names = names" in source
    assert "digest" not in source.lower()
