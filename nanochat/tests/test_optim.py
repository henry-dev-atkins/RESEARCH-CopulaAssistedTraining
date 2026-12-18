"""Optimizer invariants and a direct reference of upstream Muon matrix math."""

import copy
import math

import pytest

torch = pytest.importorskip("torch")
from nanochat.optim import MuonAdamW, _muon_direction, build_optimizer  # noqa: E402
from nanochat.cat import CATConfig, CATController  # noqa: E402
from nanochat.gpt import GPT, GPTConfig  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = torch.nn.ModuleDict({
            "wte": torch.nn.Embedding(17, 4),
            "h": torch.nn.ModuleList([
                torch.nn.Linear(4, 8, bias=True),
                torch.nn.Linear(8, 4, bias=False),
                torch.nn.Linear(4, 8, bias=False),
            ]),
        })
        self.lm_head = torch.nn.Linear(4, 17, bias=False)
        self.scale = torch.nn.Parameter(torch.ones(()))


def fill_gradients(model, step=0):
    generator = torch.Generator().manual_seed(3100 + step)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, dtype=p.dtype, generator=generator)


class CATTinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = torch.nn.ModuleDict({
            "h": torch.nn.ModuleList([
                torch.nn.ModuleDict({"proj": torch.nn.Linear(4, 4, bias=False)})
                for _ in range(3)
            ])
        })
        self.output = torch.nn.Linear(4, 1, bias=False)


def test_cat_adamw_cached_virtual_updates_match_materialized_updates():
    torch.manual_seed(71)
    materialized_model = CATTinyModel()
    virtual_model = copy.deepcopy(materialized_model)
    materialized_cat = CATController(materialized_model, CATConfig(
        domain="eligible", min_matrix_numel=1, chunk_size=5,
        active_fraction=0.5, rank=2, warmup_steps=2, refresh_interval=0,
        selector="cyclic", seed=19,
    ))
    virtual_cat = CATController(virtual_model, CATConfig(
        domain="eligible", min_matrix_numel=1, chunk_size=5,
        active_fraction=0.5, rank=2, warmup_steps=2, refresh_interval=0,
        selector="cyclic", seed=19,
    ))
    materialized_optimizer = build_optimizer(materialized_model, "adamw", 0.01, 0.1)
    virtual_optimizer = build_optimizer(
        virtual_model, "adamw", 0.01, 0.1, cat_controller=virtual_cat
    )
    for step in range(4):
        for model, controller, optimizer, virtual in (
            (materialized_model, materialized_cat, materialized_optimizer, False),
            (virtual_model, virtual_cat, virtual_optimizer, True),
        ):
            optimizer.zero_grad(set_to_none=True)
            controller.begin_step(step)
            fill_gradients(model, step)
            for name in controller.inactive_names:
                controller.params[name].grad = None
            if virtual and controller.inactive_names:
                controller.complete_step(materialize=False)
                controller.clip_grad_norm_(1.0)
            else:
                controller.complete_step()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if virtual:
                assert all(controller.params[name].grad is None
                           for name in controller.inactive_names)
    for actual, expected in zip(virtual_model.parameters(), materialized_model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_layer_closure_omits_skipped_parameters_from_adamw():
    model = CATTinyModel()
    controller = CATController(model, CATConfig(
        domain="eligible", min_matrix_numel=1, chunk_size=5,
        active_fraction=1 / 3, rank=2, warmup_steps=0, refresh_interval=0,
        selector="cyclic", seed=19, closure="layer",
    ))
    optimizer = build_optimizer(model, "adamw", 0.01, 0.0, cat_controller=controller)
    before = {name: parameter.detach().clone() for name, parameter in controller.params.items()}
    optimizer.zero_grad(set_to_none=True)
    controller.begin_step(0)
    for name in controller.active_names:
        controller.params[name].grad = torch.ones_like(controller.params[name])
    controller.complete_step(materialize=False)
    optimizer.step()
    for name in controller.forced_names:
        torch.testing.assert_close(controller.params[name], before[name])


def test_layer_closure_uses_cat_adamw_with_virtual_gradients():
    model = CATTinyModel()
    controller = CATController(model, CATConfig(
        domain="eligible", min_matrix_numel=1, chunk_size=5,
        active_fraction=1 / 3, rank=2, warmup_steps=0, refresh_interval=0,
        selector="cyclic", seed=19, closure="layer",
    ))
    optimizer = build_optimizer(model, "adamw", 0.01, 0.0, cat_controller=controller)

    assert type(optimizer).__name__ == "CATAdamW"


def test_cat_muon_consumes_virtual_gradients():
    model = CATTinyModel()
    controller = CATController(model, CATConfig(
        domain="eligible", min_matrix_numel=1, chunk_size=5,
        active_fraction=1 / 3, rank=2, warmup_steps=0, refresh_interval=0,
        selector="cyclic", seed=19,
    ))
    optimizer = build_optimizer(
        model,
        "muon",
        0.02,
        0.0,
        cat_controller=controller,
    )

    optimizer.zero_grad(set_to_none=True)
    controller.begin_step(0)
    for name in controller.active_names:
        controller.params[name].grad = torch.ones_like(controller.params[name])
    controller.complete_step(materialize=False)
    controller.clip_grad_norm_(1.0)
    inactive = tuple(controller._predicted_inactive_names)

    optimizer.step()

    assert inactive
    assert all(controller.params[name] in optimizer.state for name in inactive)
    assert not controller._virtual_ready


def test_nanochat_reference_profile_matches_upstream_group_contract():
    model = GPT(GPTConfig(
        sequence_len=8,
        vocab_size=17,
        n_layer=2,
        n_embd=32,
        n_head=2,
        n_kv_head=2,
    ))
    optimizer = build_optimizer(
        model,
        "muon",
        0.02,
        0.28,
        optimizer_profile="nanochat_reference",
        embedding_learning_rate=0.3,
        unembedding_learning_rate=0.008,
        scalar_learning_rate=0.5,
    )

    groups = {group["label"]: group for group in optimizer.param_groups}

    assert set(groups) == {
        "lm_head",
        "embedding",
        "value_embeddings",
        "residual_scalars",
        "x0_scalars",
        "smear_scalars",
        "muon",
    }
    assert groups["lm_head"]["lr"] == pytest.approx(0.008 * (32 / 768) ** -0.5)
    assert groups["embedding"]["lr"] == pytest.approx(0.3 * (32 / 768) ** -0.5)
    assert groups["value_embeddings"]["lr"] == pytest.approx(0.3 * (32 / 768) ** -0.5 * 0.5)
    assert groups["residual_scalars"]["lr"] == pytest.approx(0.005)
    assert groups["x0_scalars"]["lr"] == pytest.approx(0.5)
    assert groups["smear_scalars"]["lr"] == pytest.approx(0.2)
    assert groups["muon"]["lr"] == pytest.approx(0.02)
    assert groups["muon"]["beta2"] == pytest.approx(0.9)


def test_cat_can_skip_inactive_optimizer_updates():
    model = CATTinyModel()
    controller = CATController(model, CATConfig(
        domain="eligible", min_matrix_numel=1, chunk_size=5,
        active_fraction=1 / 3, rank=2, warmup_steps=0, refresh_interval=0,
        selector="cyclic", seed=19, closure="layer", update_inactive=False,
    ))
    optimizer = build_optimizer(model, "adamw", 0.01, 0.0, cat_controller=controller)
    before = {name: parameter.detach().clone() for name, parameter in controller.params.items()}
    optimizer.zero_grad(set_to_none=True)
    controller.begin_step(0)
    for name in controller.active_names:
        controller.params[name].grad = torch.ones_like(controller.params[name])
    controller.complete_step(materialize=False)
    controller.clip_grad_norm_(1.0)
    optimizer.step()

    for name in controller._predicted_inactive_names:
        torch.testing.assert_close(controller.params[name], before[name])


@pytest.mark.parametrize("name", ["adamw", "sgd"])
def test_dense_baselines_match_native_torch(name):
    torch.manual_seed(12)
    model = TinyModel()
    reference = copy.deepcopy(model)
    optimizer = build_optimizer(model, name, learning_rate=0.01, weight_decay=0.1)
    groups = [
        {"params": [p for p in reference.parameters() if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in reference.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
    if name == "adamw":
        expected = torch.optim.AdamW(groups, lr=0.01, betas=(0.9, 0.95), eps=1e-8, fused=False)
    else:
        expected = torch.optim.SGD(groups, lr=0.01, momentum=0.9, nesterov=True)
    for step in range(3):
        fill_gradients(model, step)
        fill_gradients(reference, step)
        optimizer.step()
        expected.step()
    for actual, target in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["adamw", "sgd", "muon"])
def test_state_reload_continues_exactly(name):
    torch.manual_seed(23)
    model = TinyModel()
    optimizer = build_optimizer(model, name, 0.01, 0.1)
    fill_gradients(model)
    optimizer.step()
    clone = copy.deepcopy(model)
    restored = build_optimizer(clone, name, 0.01, 0.1)
    restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for step in range(1, 4):
        fill_gradients(model, step)
        fill_gradients(clone, step)
        optimizer.step()
        restored.step()
    for actual, expected in zip(model.parameters(), clone.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_muon_zero_gradients_and_missing_gradients_are_distinct():
    model = TinyModel()
    optimizer = build_optimizer(model, "muon", 0.02, 0.1)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    skipped = model.transformer.h[0].weight
    skipped.grad = None
    optimizer.step()
    assert skipped not in optimizer.state
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all()
        if p is skipped or p.ndim < 2:
            torch.testing.assert_close(p, initial[name], rtol=0, atol=0)
        else:
            assert not torch.equal(p, initial[name])
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                assert value.dtype == torch.float32
                assert torch.isfinite(value).all()


def test_auxiliary_adamw_matches_torch():
    torch.manual_seed(5)
    model = TinyModel()
    optimizer = build_optimizer(model, "muon", 0.02, 0.1, aux_learning_rate=0.003)
    actual = model.lm_head.weight
    expected = torch.nn.Parameter(actual.detach().clone())
    reference = torch.optim.AdamW([expected], lr=0.003, betas=(0.9, 0.95), weight_decay=0.1, fused=False)
    for step in range(4):
        fill_gradients(model, step)
        expected.grad = actual.grad.clone()
        optimizer.step()
        reference.step()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)


def upstream_reference(p, grad, momentum_buffer, variance_buffer, lr, wd):
    """Literal FP32 reference equations, independent of implementation helpers.

    Coefficients and equations follow the upstream September 2026 optim.py.
    This intentionally bypasses grouping, flattening, and production helpers.
    """
    coefficients = [
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ]
    momentum_buffer.lerp_(grad, 0.05)
    x = grad.lerp(momentum_buffer, 0.95)
    target = x.norm() / math.sqrt(x.size(0))
    x = x * (target / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    x = x / (x.norm() * 1.01 + 1e-6)
    for a, b, c in coefficients:
        if x.size(0) > x.size(1):
            A = x.T @ x
            x = a * x + x @ (b * A + c * A @ A)
        else:
            A = x @ x.T
            x = a * x + (b * A + c * A @ A) @ x
    x = x * (math.sqrt(min(x.shape)) / x.norm().clamp_min(1e-6))
    axis = -1 if x.size(0) >= x.size(1) else -2
    v_mean = x.square().mean(dim=axis, keepdim=True)
    norm = (v_mean.sum() * x.size(axis)).sqrt()
    variance_buffer.lerp_(v_mean, 0.05)
    inverse_std = variance_buffer.clamp_min(1e-10).rsqrt()
    new_norm = (v_mean * x.size(axis) * inverse_std.square()).sum().sqrt()
    update = x * inverse_std * (norm / new_norm.clamp_min(1e-10))
    effective_lr = lr * math.sqrt(max(1.0, p.size(0) / p.size(1)))
    p.sub_(effective_lr * update + effective_lr * wd * p * (update * p >= 0))
    return update


@pytest.mark.parametrize("shape", [(4, 4), (8, 4), (4, 8)])
def test_modern_muon_matches_direct_upstream_matrix_reference(shape):
    torch.manual_seed(44)
    actual = torch.nn.Parameter(torch.randn(shape))
    expected = actual.detach().clone()
    optimizer = MuonAdamW([dict(params=[actual], kind="muon", lr=0.02,
                               weight_decay=0.1, momentum=0.95, beta2=0.95, ns_steps=5)])
    momentum = torch.zeros_like(expected)
    variance = torch.zeros((shape[0], 1) if shape[0] >= shape[1] else (1, shape[1]))
    for _ in range(4):
        grad = torch.randn(shape)
        actual.grad = grad.clone()
        update = upstream_reference(expected, grad, momentum, variance, 0.02, 0.1)
        optimizer.step()
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(optimizer.state[actual]["momentum_buffer"], momentum)
        torch.testing.assert_close(optimizer.state[actual]["second_momentum_buffer"], variance,
                                   rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(update.norm(), torch.tensor(math.sqrt(min(shape))), rtol=2e-5, atol=2e-5)


def test_muon_groups_preserve_learning_rate_ratio_and_cover_parameters_once():
    model = TinyModel()
    optimizer = build_optimizer(model, "muon", 0.02, 0.1, aux_learning_rate=0.001)
    seen = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(seen) == len(set(seen)) == len(list(model.parameters()))
    for group in optimizer.param_groups:
        target = 0.02 if group["kind"] == "muon" else 0.001
        assert group["initial_lr"] == group["lr"] == target
        group["lr"] = group["initial_lr"] * 0.5
        assert group["lr"] == target / 2
    assert isinstance(optimizer, torch.optim.Optimizer)
    optimizer.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("name", ["adamw", "sgd", "muon"])
def test_native_gradscaler_steps_and_skips_overflow(name):
    model = TinyModel()
    optimizer = build_optimizer(model, name, 0.02, 0.1)
    scaler = torch.amp.GradScaler("cpu")
    before = [p.detach().clone() for p in model.parameters()]
    scaler.scale(sum(p.square().sum() for p in model.parameters())).backward()
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before))

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(sum(p.square().sum() for p in model.parameters())).backward()
    next(model.parameters()).grad.fill_(float("inf"))
    before = [p.detach().clone() for p in model.parameters()]
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
    for p, old in zip(model.parameters(), before):
        torch.testing.assert_close(p, old, rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [dict(muon_steps=0), dict(muon_steps=6),
                                    dict(muon_momentum=1.0), dict(muon_beta2=-0.1)])
def test_invalid_muon_hyperparameters_fail(kwargs):
    with pytest.raises(ValueError):
        build_optimizer(TinyModel(), "muon", 0.02, 0.1, **kwargs)


def test_bfloat16_state_remains_float32_after_reload():
    model = TinyModel().to(dtype=torch.bfloat16)
    optimizer = build_optimizer(model, "muon", 0.02, 0.1)
    fill_gradients(model)
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    optimizer.load_state_dict(saved)
    for saved_group, group in zip(saved["param_groups"], optimizer.param_groups):
        for saved_id, p in zip(saved_group["params"], group["params"]):
            for name, value in optimizer.state[p].items():
                if isinstance(value, torch.Tensor):
                    assert value.dtype == torch.float32
                    torch.testing.assert_close(value, saved["state"][saved_id][name], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(4, 4), (8, 4), (4, 8)])
@pytest.mark.parametrize("steps", [1, 3, 5])
def test_batched_muon_matches_independent_numpy_svd_oracle(shape, steps):
    """This is a tensor-execution test, separate from NumPy-only math checks."""
    import numpy as np
    from test_optim_reference import empty_state, muon_direction_numpy

    rng = np.random.default_rng(361)
    # Mix dense, zero, and rank-deficient matrices within one batched call.
    gradient = np.stack([rng.normal(size=shape), np.zeros(shape), np.zeros(shape)]).astype(np.float32)
    gradient[2, 0, 0] = 1
    tensor_gradient = torch.from_numpy(gradient.copy())
    before_gradient = tensor_gradient.clone()
    variance_shape = empty_state(shape)[1].shape
    momentum = torch.zeros((3, *shape), dtype=torch.float32)
    variance = torch.zeros((3, *variance_shape), dtype=torch.float32)
    reference_states = [empty_state(shape) for _ in range(3)]
    for _ in range(3):
        direction = _muon_direction(tensor_gradient, momentum, variance, 0.95, 0.95, steps, False)
        for index in range(3):
            expected, next_momentum, next_variance = muon_direction_numpy(
                gradient[index], *reference_states[index], steps=steps)
            reference_states[index] = next_momentum, next_variance
            np.testing.assert_allclose(direction[index].numpy(), expected, atol=4e-5, rtol=4e-4)
            np.testing.assert_allclose(momentum[index].numpy(), next_momentum, atol=2e-7, rtol=2e-6)
            np.testing.assert_allclose(variance[index].numpy(), next_variance, atol=4e-5, rtol=4e-4)
        torch.testing.assert_close(tensor_gradient, before_gradient, rtol=0, atol=0)


def test_muon_missing_gradient_between_steps_preserves_that_parameters_state():
    model = TinyModel()
    optimizer = build_optimizer(model, "muon", 0.02, 0.1)
    fill_gradients(model)
    optimizer.step()
    skipped = model.transformer.h[0].weight
    before_parameter = skipped.detach().clone()
    before_state = copy.deepcopy(optimizer.state[skipped])
    fill_gradients(model, 1)
    skipped.grad = None
    optimizer.step()
    torch.testing.assert_close(skipped, before_parameter, rtol=0, atol=0)
    assert optimizer.state[skipped]["step"] == before_state["step"]
    for key in ("momentum_buffer", "second_momentum_buffer"):
        torch.testing.assert_close(optimizer.state[skipped][key], before_state[key], rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (4,)])
def test_invalid_muon_matrix_shapes_fail_early(shape):
    with pytest.raises(ValueError, match="nonempty, equal-shaped matrices"):
        MuonAdamW([dict(params=[torch.nn.Parameter(torch.empty(shape))], kind="muon", lr=0.02,
                        weight_decay=0.1, momentum=0.95, beta2=0.95, ns_steps=5)])


def test_fractional_polar_iteration_count_fails_early():
    with pytest.raises(ValueError, match="muon_steps"):
        build_optimizer(TinyModel(), "muon", 0.02, 0.1, muon_steps=1.5)
