"""Experiment-owned dense optimiser construction preserves the pinned update law."""

from __future__ import annotations

import inspect
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from cat.options import CosineSchedule, OptimizerOptions
from experiments import training
from experiments.config import load_and_validate_config
from experiments.workloads import _reference, mnist


@pytest.mark.parametrize("rule", ("sgd", "momentum", "adamw", "conditional_adam"))
def test_build_optimiser_constructs_pinned_rule_and_eager_state(rule: str) -> None:
    """The ordinary optimiser has exact flags and all required state before stepping."""

    parameter = torch.nn.Parameter(torch.ones(3))
    options = OptimizerOptions(
        rule=rule,
        learning_rate=0.07,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=0.9 if rule == "momentum" else None,
        beta1=0.9 if rule in {"adamw", "conditional_adam"} else None,
        beta2=0.999 if rule in {"adamw", "conditional_adam"} else None,
        eps=1.0e-8 if rule in {"adamw", "conditional_adam"} else None,
        lr_schedule=CosineSchedule(kind="cosine", min_learning_rate=0.007),
    )

    optimiser, tag = training.build_optimiser((("weight", parameter),), options)

    assert tag == "torch_pinned_optimiser_v1"
    assert optimiser.defaults["foreach"] is False
    assert optimiser.defaults["fused"] is False
    assert optimiser.defaults["differentiable"] is False
    assert optimiser.defaults["maximize"] is False
    assert optimiser.defaults["weight_decay"] == 0.0
    state = optimiser.state[parameter]
    if rule == "momentum":
        assert set(state) == {"momentum_buffer"}
        assert torch.count_nonzero(state["momentum_buffer"]) == 0
    elif rule in {"adamw", "conditional_adam"}:
        assert set(state) == {"step", "exp_avg", "exp_avg_sq"}
        assert state["step"].item() == 0
    else:
        assert state == {}


@pytest.mark.parametrize("rule", ("adamw", "conditional_adam"))
def test_adam_step_scalar_cpu_on_meta(rule: str) -> None:
    """Keep non-capturable Adam steps on CPU and moments with their parameter."""

    parameter = torch.nn.Parameter(torch.empty(3, device="meta"))
    options = OptimizerOptions(
        rule=rule,
        learning_rate=0.07,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=0.9,
        beta2=0.999,
        eps=1.0e-8,
        lr_schedule=CosineSchedule(kind="cosine", min_learning_rate=0.007),
    )

    optimiser, _ = training.build_optimiser((("weight", parameter),), options)
    state = optimiser.state[parameter]
    assert state["step"].device.type == "cpu"
    assert state["step"].item() == 0
    assert state["exp_avg"].device.type == "meta"
    assert state["exp_avg_sq"].device.type == "meta"


@pytest.mark.parametrize("rule", ("adamw", "conditional_adam"))
@pytest.mark.parametrize("decay", (0.0, 0.03))
@pytest.mark.parametrize("clip", (0.0, 0.5))
def test_dense_adam_cpu_matches_pinned_torch(rule: str, decay: float, clip: float) -> None:
    """Compare eager state and three real dense updates with pinned AdamW."""
    config = load_and_validate_config(Path("configs/paper-suite/linear_mnist/baseline_torch/seed0/experiment.toml"))
    model, oracle = mnist.MNISTLinear(), mnist.MNISTLinear()
    oracle.load_state_dict(model.state_dict())
    geometry = mnist._build_linear_geometry(model, config)
    options = OptimizerOptions(rule=rule, learning_rate=0.07, weight_decay=decay,
        weight_decay_mode="decoupled" if decay else "none",
        weight_decay_scope="declared_parameter_group" if decay else "none",
        grad_clip_norm=clip, grad_clip_scope="exact_only" if clip else "none",
        momentum=None, beta1=0.9, beta2=0.999, eps=1e-8,
        lr_schedule=CosineSchedule(kind="cosine", min_learning_rate=0.0))
    optimiser, _, spans = _reference.build_dense_optimiser(model, geometry, config, options)
    parameters, oracle_parameters = tuple(model.parameters()), tuple(oracle.parameters())
    membership = (bool(decay), False)
    if decay:
        assert [group["params"] for group in optimiser.param_groups] == [[parameters[0]], [parameters[1]]]
        groups = [{"params": [oracle_parameters[0]], "weight_decay": decay},
                  {"params": [oracle_parameters[1]], "weight_decay": 0.0}]
    else:
        assert optimiser.param_groups[0]["params"] == list(parameters)
        groups = [{"params": list(oracle_parameters), "weight_decay": 0.0}]
    expected = torch.optim.AdamW(groups, lr=0.07, betas=(0.9, 0.999), eps=1e-8,
                                 foreach=False, fused=False, capturable=False)
    persistent = tuple(parameter.grad for parameter in parameters)
    for parameter in parameters:
        state = optimiser.state[parameter]
        assert state["step"].device.type == "cpu" and state["step"].item() == 0
        assert torch.count_nonzero(state["exp_avg"]) == 0
        assert torch.count_nonzero(state["exp_avg_sq"]) == 0
    for step in range(3):
        exact = torch.linspace(-0.2 + step * 0.03, 0.3, spans[-1].stop)
        for span, parameter in zip(spans, oracle_parameters, strict=True):
            parameter.grad = exact[span.start:span.stop].reshape_as(parameter).clone()
        if clip:
            norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten().double() for p in oracle_parameters]))
            scale = min(1.0, clip / (norm.item() + 1e-12))
            for parameter in oracle_parameters:
                parameter.grad.mul_(scale)
        rate = 0.5 * 0.07 * (1.0 + math.cos(math.pi * step / 2))
        for group in expected.param_groups:
            group["lr"] = rate
        expected.step()
        _reference.apply_dense_optimiser(optimiser, spans, exact, options, step=step,
                                         planned_steps=3, decay_membership=membership)
        assert [group["lr"] for group in optimiser.param_groups] == [rate] * len(expected.param_groups)
        for actual, wanted, original_grad in zip(parameters, oracle_parameters, persistent, strict=True):
            assert actual.grad is original_grad
            torch.testing.assert_close(actual.grad, wanted.grad)
            torch.testing.assert_close(actual, wanted, rtol=2e-6, atol=2e-7)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(optimiser.state[actual][key], expected.state[wanted][key])


def test_dense_update_has_no_grad_scaler_or_host_scalar_transfer() -> None:
    """Dense updates use fixed device checks and never construct GradScaler."""

    source = inspect.getsource(_reference.apply_dense_optimiser)
    assert "GradScaler" not in source
    assert ".item()" not in source
    assert ".cpu()" not in source
    assert "torch._assert_async" in source


def test_native_cat_optimiser_owner_does_not_construct_torch_optim() -> None:
    source = inspect.getsource(_reference.build_native_optimizer_applier)

    assert "SparseUpdateApplier" in source
    assert "torch.optim" not in source
    assert "build_optimiser" not in source


def test_dense_controls_use_typed_options_without_resolved_policy_catalogues() -> None:
    """Dense controls pass the typed optimiser options directly to the update owner."""

    source = inspect.getsource(_reference.build_dense_optimiser)
    assert "ResolvedOptimizerSemantics" not in source
    assert "operation-family" not in source
    assert "build_optimiser(" in source


def test_dense_clipping_uses_bound_stable_span_order() -> None:
    """Dense norm and clipping passes consume the bound parameter spans in order."""

    source = inspect.getsource(_reference.apply_dense_optimiser)
    assert "for index, span in enumerate(spans):" in source
    assert "torch.linalg.vector_norm(" in source
    assert "out=partial_norms[index]" in source
    assert "for span in spans:" in source
    assert "span.parameter.grad.mul_" in source


@pytest.mark.cuda
@pytest.mark.parametrize("rule", ("sgd", "momentum", "adamw", "conditional_adam"))
@pytest.mark.parametrize("decay", (0.0, 0.03))
@pytest.mark.parametrize("clip", (0.0, 0.5))
def test_dense_optimiser_owner_preserves_pinned_numerics(rule: str, decay: float, clip: float) -> None:
    """Compare the real dense consumer with independent torch updates on MNIST parameters."""
    assert _reference.build_optimiser is training.build_optimiser
    assert training.build_optimiser.__module__ == "experiments.training"
    import cat.optimisers.base as cat_base
    assert not hasattr(cat_base, "build_optimiser")
    config = load_and_validate_config(Path("configs/paper-suite/linear_mnist/baseline_torch/seed0/experiment.toml"))
    model, oracle = mnist.MNISTLinear().cuda(), mnist.MNISTLinear().cuda()
    oracle.load_state_dict(model.state_dict())
    geometry = mnist._build_linear_geometry(model, config)
    adam = rule in {"adamw", "conditional_adam"}
    mode = "none" if not decay else ("decoupled" if adam else "coupled")
    scope = "declared_parameter_group" if decay else "none"
    membership = (bool(decay), False)
    options = OptimizerOptions(rule=rule, learning_rate=0.07, weight_decay=decay,
        weight_decay_mode=mode, weight_decay_scope=scope, grad_clip_norm=clip,
        grad_clip_scope="exact_only" if clip else "none", momentum=0.9 if rule == "momentum" else None,
        beta1=0.9 if adam else None, beta2=0.999 if adam else None, eps=1e-8 if adam else None,
        lr_schedule=CosineSchedule(kind="cosine", min_learning_rate=0.007))
    optimiser, tag, spans = _reference.build_dense_optimiser(model, geometry, config, options)
    assert tag == "torch_pinned_optimiser_v1"
    assert tuple(span.parameter for span in spans) == tuple(model.parameters())
    oracle_parameters = tuple(oracle.parameters())
    actual_groups = tuple(
        tuple(parameter for parameter in group["params"])
        for group in optimiser.param_groups
    )
    if decay:
        assert actual_groups == ((tuple(model.parameters())[0],), (tuple(model.parameters())[1],))
    else:
        assert actual_groups == (tuple(model.parameters()),)
    assert tuple(optimiser.cat_parameter_gradients) == tuple(parameter.grad for parameter in model.parameters())
    if clip:
        assert optimiser.cat_partial_norms.shape == (len(spans),)
        assert optimiser.cat_partial_norms.dtype == torch.float64
        assert optimiser.cat_total_norm.shape == ()
        assert optimiser.cat_clip_scale.shape == ()
        assert optimiser.cat_finite_flag.dtype == torch.bool
    else:
        assert not hasattr(optimiser, "cat_partial_norms")
        assert not hasattr(optimiser, "cat_total_norm")
        assert not hasattr(optimiser, "cat_clip_scale")
    if rule == "adamw" and decay == 0.03 and clip == 0.0:
        config = replace(
            config,
            training=replace(
                config.training,
                precision=replace(config.training.precision, policy="fp16_mixed_static"),
            ),
        )
        mixed_optimizer, _, _ = _reference.build_dense_optimiser(model, geometry, config, options)
        assert mixed_optimizer.cat_found_inf.dtype == torch.float32
        assert mixed_optimizer.cat_inverse_loss_scale.item() == pytest.approx(1.0 / 1024.0)
        assert mixed_optimizer.cat_finite_flag.dtype == torch.bool
        assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
        assert all(gradient.dtype == torch.float32 for gradient in mixed_optimizer.cat_parameter_gradients)
    groups = [dict(params=[oracle_parameters[0]], weight_decay=decay if adam else 0.0),
              dict(params=[oracle_parameters[1]], weight_decay=0.0)]
    expected = (torch.optim.AdamW(groups, lr=0.07, betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False)
                if adam else torch.optim.SGD(groups, lr=0.07, momentum=0.9 if rule == "momentum" else 0.0,
                                            foreach=False, fused=False))
    for parameter in model.parameters():
        assert parameter.grad is not None
        if adam:
            assert set(optimiser.state[parameter]) == {"step", "exp_avg", "exp_avg_sq"}
            assert optimiser.state[parameter]["step"].item() == 0
        elif rule == "momentum":
            assert torch.count_nonzero(optimiser.state[parameter]["momentum_buffer"]) == 0
    for step in range(3):
        exact = torch.linspace(-0.2 + step * 0.03, 0.3, spans[-1].stop, device="cuda")
        expected.zero_grad(set_to_none=True)
        for span, parameter, member in zip(spans, oracle_parameters, membership, strict=True):
            parameter.grad = exact[span.start:span.stop].reshape_as(parameter).clone()
            if mode == "coupled" and member:
                parameter.grad.add_(parameter.detach(), alpha=decay)
        if clip:
            norm = torch.linalg.vector_norm(torch.cat([parameter.grad.flatten().double() for parameter in oracle_parameters]))
            scale = min(1.0, clip / (float(norm.item()) + 1e-12))
            for parameter in oracle_parameters:
                parameter.grad.mul_(scale)
        learning_rate = 0.007 + 0.5 * (0.07 - 0.007) * (1.0 + math.cos(math.pi * step / 2))
        for group in expected.param_groups:
            group["lr"] = learning_rate
        expected.step()
        _reference.apply_dense_optimiser(optimiser, spans, exact, options,
            step=step, planned_steps=3, decay_membership=membership)
        assert all(group["lr"] == learning_rate for group in optimiser.param_groups)
        for actual, wanted in zip(model.parameters(), oracle_parameters, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=2e-6, atol=2e-7)
