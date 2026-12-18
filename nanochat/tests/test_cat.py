"""CPU tests of the research contract; no tokenizer, downloads or GPU required."""

import copy
from dataclasses import replace

import pytest
import torch
from torch import nn

from nanochat.cat import CATConfig, CATController
from nanochat.gpt import GPT, GPTConfig


class TinyModel(nn.Module):
    """Small network with the same parameter naming contract as nanochat GPT."""

    def __init__(self, width=3, layers=3):
        super().__init__()
        self.input = nn.Linear(width, width, bias=False)
        self.transformer = nn.ModuleDict({"h": nn.ModuleList([
            nn.ModuleDict({"proj": nn.Linear(width, width, bias=False)})
            for _ in range(layers)
        ])})
        self.output = nn.Linear(width, 1, bias=False)
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x):
        x = self.input(x)
        for layer in self.transformer["h"]:
            x = torch.tanh(layer["proj"](x))
        return self.output(x) * self.scale


def config(**kwargs):
    return replace(CATConfig(domain="all", min_matrix_numel=1, chunk_size=5), **kwargs)


def test_layer_closure_selects_complete_transformer_layers():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic",
    ))
    controller.begin_step(0)
    active_layers = set(controller.active_layer_indices)
    assert len(active_layers) == 2
    assert active_layers == {2, 3}
    for layer in range(4):
        names = {name for name in controller.eligible_names
                 if name.startswith(f"transformer.h.{layer}.")}
        selected = names.intersection(controller.active_names)
        assert bool(selected) is (layer in active_layers)


def test_layer_closure_keeps_small_fraction_within_layer_budget():
    controller = CATController(TinyModel(layers=12), config(
        active_fraction=0.1, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic",
    ))

    controller.begin_step(0)

    assert len(controller.active_layer_indices) == 1


def test_cyclic_layer_closure_covers_prefix_with_requested_average_budget():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic",
    ))

    selected_counts = []
    selected_layers = []
    for step in range(4):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        selected_counts.append(len(controller.active_layer_indices))
        selected_layers.append(set(controller.active_layer_indices))
        exact_gradients(controller, 1.0)
        controller.complete_step()

    assert selected_counts == [2, 1, 1, 4]
    assert selected_layers[-1] == {0, 1, 2, 3}
    assert sum(selected_counts) / 4 == 2


def test_layer_coverage_uses_refresh_cadence_when_configured():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=2, selector="cyclic",
    ))

    selected_counts = []
    for step in range(4):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        selected_counts.append(len(controller.active_layer_indices))
        exact_gradients(controller, 1.0)
        controller.complete_step()

    assert selected_counts == [2, 4, 2, 4]


def test_layer_selection_can_balance_skipped_forward_blocks():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic", skip_inactive_layers=True,
    ))

    selected_layers = []
    for step in range(4):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        selected_layers.append(set(controller.active_layer_indices))
        exact_gradients(controller, 1.0)
        controller.complete_step()

    assert selected_layers == [{2, 3}, {2, 3}, {2, 3}, {2, 3}]


def test_window_selector_rotates_forward_preserving_layer_masks():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="window",
    ))

    selected_layers = []
    for step in range(4):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        selected_layers.append(set(controller.active_layer_indices))
        exact_gradients(controller, 1.0)
        controller.complete_step()

    assert selected_layers == [{0, 1}, {2, 3}, {0, 1}, {2, 3}]


def test_window_selector_preserves_fractional_layer_budget():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.3, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="window", skip_inactive_layers=True,
    ))

    selected_counts = []
    for step in range(5):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        selected_counts.append(len(controller.active_layer_indices))
        exact_gradients(controller, 1.0)
        controller.complete_step()

    assert selected_counts == [1, 1, 1, 1, 2]
    assert sum(selected_counts) / len(selected_counts) == 1.2


def test_layer_coverage_credit_survives_checkpoint_resume():
    cfg = config(active_fraction=0.5, closure="layer", warmup_steps=0,
                 refresh_interval=0, selector="cyclic")
    controller = CATController(TinyModel(layers=4), cfg)
    for step in range(2):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        exact_gradients(controller, 1.0)
        controller.complete_step()
    state = copy.deepcopy(controller.state_dict())

    resumed = CATController(TinyModel(layers=4), cfg)
    resumed.load_state_dict(state)
    for step in range(2, 6):
        for first, second in zip(controller.params.values(), resumed.params.values()):
            first.grad = None
            second.grad = None
        controller.begin_step(step)
        resumed.begin_step(step)
        assert controller.active_layer_indices == resumed.active_layer_indices
        exact_gradients(controller, 1.0)
        exact_gradients(resumed, 1.0)
        controller.complete_step()
        resumed.complete_step()


def test_layer_closure_freezes_parameters_outside_selected_layers():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic",
    ))

    controller.begin_step(0)
    selected_layers = set(controller.active_layer_indices)
    global_names = {
        name for name in controller.params
        if not name.startswith("transformer.h.")
    }

    assert global_names.isdisjoint(controller.active_names)
    assert all(
        name.startswith(tuple(f"transformer.h.{layer}." for layer in selected_layers))
        for name in controller.active_names
    )


def test_layer_closure_keeps_gpt_shared_parameters_active():
    model = GPT(GPTConfig(
        sequence_len=12, vocab_size=67, n_layer=4, n_embd=24, n_head=3, n_kv_head=3,
        window_pattern="L",
    ))
    controller = CATController(model, config(
        active_fraction=0.5, closure="layer", warmup_steps=0, refresh_interval=0,
    ))

    controller.begin_step(0)

    assert {
        "transformer.wte.weight", "lm_head.weight", "resid_lambdas", "x0_lambdas",
        "smear_gate.weight", "smear_lambda", "backout_lambda",
    }.issubset(controller.active_names)


def test_layer_closure_cat_allocates_estimator_state_for_inactive_matrices():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic",
    ))
    assert controller.blocks

    controller.begin_step(0)
    exact_gradients(controller, 1.0)
    metrics = controller.complete_step()

    assert controller._predicted_inactive_names
    assert all(controller.params[name].grad is not None
               for name in controller._predicted_inactive_names)
    assert metrics["estimator_bytes"] > 0
    assert metrics["covariance_rank"] == 0


def test_layer_closure_non_cat_keeps_estimator_disabled():
    controller = CATController(TinyModel(layers=4), config(
        method="zero", active_fraction=0.5, closure="layer", warmup_steps=0,
        refresh_interval=0, selector="cyclic",
    ))
    assert controller.blocks == []


def test_layer_closure_without_inactive_updates_skips_unused_estimator_state():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=2,
        refresh_interval=2, selector="cyclic", update_inactive=False,
    ))

    assert controller.blocks == []
    assert controller.estimated_max_state_bytes == 0
    full_exact = []
    warmup = []
    refresh = []
    for step in range(4):
        for parameter in controller.params.values():
            parameter.grad = None
        metadata = controller.begin_step(step)
        full_exact.append(metadata["full_exact"])
        warmup.append(metadata["warmup"])
        refresh.append(metadata["refresh"])
        exact_gradients(controller, 1.0)
        metrics = controller.complete_step()
        assert metrics["estimator_bytes"] == 0

    assert full_exact == [True, True, False, True]
    assert warmup == [True, True, False, False]
    assert refresh == [False, False, False, True]


def test_layer_closure_cat_uses_full_estimator_warmup_and_refresh_steps():
    controller = CATController(TinyModel(layers=4), config(
        active_fraction=0.5, closure="layer", warmup_steps=2,
        refresh_interval=2, selector="cyclic",
    ))

    active_layers = []
    full_exact = []
    for step in range(4):
        for parameter in controller.params.values():
            parameter.grad = None
        controller.begin_step(step)
        active_layers.append(set(controller.active_layer_indices))
        exact_gradients(controller, 1.0)
        full_exact.append(controller.complete_step()["full_exact"])

    assert active_layers[0] == set(range(4))
    assert active_layers[1] == set(range(4))
    assert active_layers[2] == {2, 3}
    assert active_layers[3] == set(range(4))

    assert full_exact == [True, True, False, True]


def exact_gradients(controller, value):
    for index, name in enumerate(controller.active_names):
        p = controller.params[name]
        p.grad = torch.full_like(p, value + index / 10)


def train_step(model, optimizer, controller, step, x, y):
    optimizer.zero_grad(set_to_none=True)
    meta = controller.begin_step(step)
    loss = (model(x) - y).square().mean()
    loss.backward()
    controller.complete_step()
    optimizer.step()
    return loss.detach().clone(), tuple(controller.active_names), meta


def test_global_woodbury_matches_dense_conditional_and_preserves_exact_gradients():
    torch.manual_seed(91)
    controller = CATController(TinyModel(), config(warmup_steps=0, refresh_interval=0, rank=2,
                                                  selector="cyclic", active_fraction=0.34))
    controller._rank = 2
    # Install a known fitted distribution. Each block shares the SAME latent basis.
    for block in controller.blocks:
        n = block.end - block.start
        block.mean.copy_(torch.randn(n) * 0.2)
        block.factor = torch.randn(n, 2) * 0.3
        block.variance.copy_(block.factor.square().sum(1) + 1.0)
        block.observations = 4
    controller.begin_step(0)
    exact = set(controller.active_names)
    for name in exact:
        controller.params[name].grad = torch.randn_like(controller.params[name])
    snapshots = {name: (p.grad, p.grad.clone()) for name, p in controller.params.items() if name in exact}
    mean = torch.cat([b.mean for b in controller.blocks]).double()
    factor = torch.cat([b.factor for b in controller.blocks]).double()
    diagonal = torch.cat([controller._diagonal(b) for b in controller.blocks]).double()
    active = torch.cat([torch.full((b.end-b.start,), b.name in exact, dtype=torch.bool)
                        for b in controller.blocks])
    observed = torch.cat([controller._gradient(b) for b in controller.blocks if b.name in exact]).double()
    covariance = torch.diag(diagonal) + factor @ factor.T
    expected = mean[~active] + covariance[~active][:, active] @ torch.linalg.solve(
        covariance[active][:, active], observed - mean[active])
    metrics = controller.complete_step()
    actual = torch.cat([controller._gradient(b) for b in controller.blocks if b.name not in exact])
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-5)
    for name, (tensor, snapshot) in snapshots.items():
        assert controller.params[name].grad is tensor
        assert torch.equal(tensor, snapshot)
    assert metrics["minimum_active_diagonal"] > 0
    assert metrics["actual_active_fraction"] > metrics["requested_active_fraction"]


def test_predictions_never_update_inactive_statistics_and_partial_steps_never_fit_factors():
    controller = CATController(TinyModel(), config(warmup_steps=2, refresh_interval=0, selector="cyclic"))
    for step in range(2):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        exact_gradients(controller, step + 1)
        controller.complete_step()
    before = copy.deepcopy(controller.state_dict())
    for p in controller.params.values():
        p.grad = None
    controller.begin_step(2)
    inactive = set(controller.inactive_names)
    exact_gradients(controller, 9)
    controller.complete_step()
    after = controller.state_dict()
    assert after["full_probe_count"] == before["full_probe_count"]
    for previous, current in zip(before["blocks"], after["blocks"]):
        assert torch.equal(previous["factor"], current["factor"])
        assert torch.equal(previous["probe_mean"], current["probe_mean"])
        if current["name"] in inactive:
            assert current["observations"] == previous["observations"]
            assert torch.equal(previous["mean"], current["mean"])
            assert torch.equal(previous["variance"], current["variance"])
        else:
            assert current["observations"] == previous["observations"] + 1


def test_incremental_factor_matches_dense_ema_covariance_before_rank_truncation():
    """The global Gram compression is an exact covariance update at sufficient rank."""
    controller = CATController(TinyModel(width=2, layers=2), config(rank=4, warmup_steps=4,
                                                                  beta=0.7, active_fraction=0.5))
    torch.manual_seed(7)
    d = controller.total_parameters
    covariance = torch.zeros(d, d)
    probe_mean = None
    for step in range(4):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        for p in controller.params.values():
            p.grad = torch.randn_like(p)
        gradient = torch.cat([controller._gradient(b) for b in controller.blocks])
        if probe_mean is None:
            probe_mean = gradient.clone()
        else:
            innovation = gradient - probe_mean
            covariance = 0.7 * covariance + 0.7 * 0.3 * torch.outer(innovation, innovation)
            probe_mean = probe_mean + 0.3 * innovation
        controller.complete_step()
        factor = torch.cat([b.factor.float() for b in controller.blocks])
        torch.testing.assert_close(factor @ factor.T, covariance, atol=3e-6, rtol=3e-5)
        assert controller.estimator_bytes <= controller.estimated_max_state_bytes


def test_frozen_matrices_remove_backward_weight_gemms_but_preserve_input_gradient_path():
    torch.manual_seed(1)
    dense = TinyModel()
    sparse = copy.deepcopy(dense)
    x = torch.randn(4, 3)
    dense_loss = dense(x).square().mean()
    with torch.autograd.profiler.profile(use_cpu=True) as dense_profile:
        dense_loss.backward()
    controller = CATController(sparse, config(method="zero", active_fraction=1/3,
                                              warmup_steps=0, refresh_interval=0, selector="cyclic"))
    controller.begin_step(0)
    sparse_loss = sparse(x).square().mean()
    with torch.autograd.profiler.profile(use_cpu=True) as sparse_profile:
        sparse_loss.backward()
    assert torch.equal(dense_loss, sparse_loss)
    for name in controller.inactive_names:
        assert sparse.get_parameter(name).grad is None
        assert not sparse.get_parameter(name).requires_grad
    # An upstream parameter remains differentiable through the frozen matrices.
    torch.testing.assert_close(sparse.input.weight.grad, dense.input.weight.grad)
    dense_mm = sum(event.name == "aten::mm" for event in dense_profile.function_events)
    sparse_mm = sum(event.name == "aten::mm" for event in sparse_profile.function_events)
    assert dense_mm - sparse_mm == len(controller.inactive_names)
    controller.complete_step()
    for name in controller.inactive_names:
        assert sparse.get_parameter(name).requires_grad
        assert torch.count_nonzero(sparse.get_parameter(name).grad) == 0


@pytest.mark.parametrize("method", ["cat", "zero", "last", "ema"])
def test_all_active_matches_dense_adamw_trajectory_exactly(method):
    torch.manual_seed(43)
    dense = TinyModel()
    wrapped = copy.deepcopy(dense)
    dense_optimizer = torch.optim.AdamW(dense.parameters(), lr=0.01, weight_decay=0.1)
    wrapped_optimizer = torch.optim.AdamW(wrapped.parameters(), lr=0.01, weight_decay=0.1)
    controller = CATController(wrapped, config(method=method, active_fraction=1.0))
    x, y = torch.randn(6, 3), torch.randn(6, 1)
    initial_rng = torch.get_rng_state()
    for step in range(4):
        dense_optimizer.zero_grad(set_to_none=True)
        loss = (dense(x)-y).square().mean()
        loss.backward()
        dense_optimizer.step()
        actual, _, _ = train_step(wrapped, wrapped_optimizer, controller, step, x, y)
        assert torch.equal(actual, loss.detach())
        for expected_p, actual_p in zip(dense.parameters(), wrapped.parameters()):
            assert torch.equal(expected_p, actual_p)
    assert controller.blocks == []
    assert controller.estimator_bytes == 0
    assert torch.equal(initial_rng, torch.get_rng_state())


@pytest.mark.parametrize("selector", ["random", "cyclic"])
def test_checkpoint_resume_matches_next_masks_gradients_optimizer_and_parameters(selector):
    torch.manual_seed(13)
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    cfg = config(warmup_steps=3, refresh_interval=3, selector=selector, rank=2)
    controller = CATController(model, cfg)
    x, y = torch.randn(5, 3), torch.randn(5, 1)
    for step in range(4):
        train_step(model, optimizer, controller, step, x, y)
    model_state = copy.deepcopy(model.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    controller_state = copy.deepcopy(controller.state_dict())
    resumed = TinyModel()
    resumed.load_state_dict(model_state)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.005)
    resumed_optimizer.load_state_dict(optimizer_state)
    resumed_controller = CATController(resumed, cfg)
    resumed_controller.load_state_dict(controller_state)
    for step in range(4, 9):
        expected_loss, expected_mask, _ = train_step(model, optimizer, controller, step, x, y)
        actual_loss, actual_mask, _ = train_step(resumed, resumed_optimizer, resumed_controller, step, x, y)
        assert actual_mask == expected_mask
        assert torch.equal(expected_loss, actual_loss)
        for expected_p, actual_p in zip(model.parameters(), resumed.parameters()):
            assert torch.equal(expected_p, actual_p)
        assert torch.equal(controller._rng.get_state(), resumed_controller._rng.get_state())


def test_mask_is_constant_through_microbatches_and_abort_restores_rng_flags_and_state():
    torch.manual_seed(14)
    model = TinyModel()
    controller = CATController(model, config(warmup_steps=0, refresh_interval=0))
    rng_before = controller._rng.get_state().clone()
    global_rng_before = torch.get_rng_state().clone()
    controller.begin_step(0)
    names = controller.inactive_names
    assert torch.equal(global_rng_before, torch.get_rng_state())
    x = torch.ones(3, 3)
    for _ in range(2):
        model(x).square().mean().backward()
        assert controller.inactive_names == names
        assert all(controller.params[name].grad is None for name in names)
    with pytest.raises(RuntimeError, match="previous step"):
        controller.begin_step(1)
    with pytest.raises(RuntimeError, match="checkpoint"):
        controller.state_dict()
    controller.abort_step()
    assert all(p.requires_grad and p.grad is None for p in model.parameters())
    assert torch.equal(rng_before, controller._rng.get_state())
    assert all(b.observations == 0 for b in controller.blocks)
    controller.begin_step(0)
    assert controller.inactive_names == names
    controller.abort_step()


def test_nonfinite_exact_gradient_aborts_without_learning():
    controller = CATController(TinyModel(), config(warmup_steps=2))
    controller.begin_step(0)
    exact_gradients(controller, 1)
    controller.params[controller.active_names[0]].grad.fill_(float("inf"))
    with pytest.raises(FloatingPointError, match="nonfinite exact"):
        controller.complete_step()
    assert controller.full_probe_count == 0
    assert all(b.observations == 0 for b in controller.blocks)
    assert all(p.requires_grad and p.grad is None for p in controller.params.values())


def test_finite_gradient_moment_overflow_aborts_before_any_statistics_change():
    controller = CATController(TinyModel(), config(warmup_steps=1, refresh_interval=0))
    controller.begin_step(0)
    exact_gradients(controller, 1)
    controller.complete_step()
    before = copy.deepcopy(controller.state_dict())
    for p in controller.params.values():
        p.grad = None
    controller.begin_step(1)
    exact_gradients(controller, 1e30)  # Finite float32 gradients, overflowing squared innovations.
    with pytest.raises(FloatingPointError, match="moment update would overflow"):
        controller.complete_step()
    after = controller.state_dict()
    assert after["full_probe_count"] == before["full_probe_count"]
    for expected, actual in zip(before["blocks"], after["blocks"]):
        assert actual["observations"] == expected["observations"]
        for key in ("mean", "variance", "probe_mean", "factor"):
            assert torch.equal(expected[key], actual[key])
    assert all(p.requires_grad and p.grad is None for p in controller.params.values())


@pytest.mark.parametrize("method", ["last", "ema"])
def test_history_baselines_only_learn_exact_values(method):
    controller = CATController(TinyModel(), config(method=method, warmup_steps=2,
                                                  refresh_interval=0, selector="cyclic", beta=0.5))
    for step, value in enumerate([2.0, 4.0]):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        for name in controller.active_names:
            controller.params[name].grad = torch.full_like(controller.params[name], value)
        controller.complete_step()
    for p in controller.params.values():
        p.grad = None
    controller.begin_step(2)
    exact_gradients(controller, 100.0)
    controller.complete_step()
    expected = 4.0 if method == "last" else 3.0
    for name in controller.inactive_names:
        assert torch.equal(controller.params[name].grad, torch.full_like(controller.params[name], expected))
    for block in controller.blocks:
        if block.name in controller.inactive_names:
            assert block.observations == 2
            assert torch.equal(block.mean, torch.full_like(block.mean, expected))


@pytest.mark.parametrize("kwargs", [
    {"active_fraction": -0.1}, {"active_fraction": 1.1}, {"active_fraction": float("nan")},
    {"rank": 0}, {"rank": 1.5}, {"beta": 1.0}, {"beta": -0.1},
    {"variance_floor": 0}, {"ridge": -1}, {"warmup_steps": -1},
    {"refresh_interval": -1}, {"selector": "unknown"}, {"factor_dtype": "float16"},
    {"chunk_size": 0}, {"method": "dense"}, {"domain": "layer"}, {"variance_floor": 1e-100},
    {"variance_floor": 1e300},
])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_checkpoint_rejects_incompatible_config():
    model = TinyModel()
    controller = CATController(model, config())
    other = CATController(copy.deepcopy(model), config(rank=2))
    with pytest.raises(ValueError, match="configuration"):
        other.load_state_dict(controller.state_dict())


def test_eligible_domain_preserves_forced_gradients_and_reduces_state():
    torch.manual_seed(81)
    model = TinyModel()
    cfg = config(domain="eligible", warmup_steps=2, refresh_interval=0, rank=2)
    controller = CATController(model, cfg)
    assert CATConfig().domain == "eligible"
    assert {b.name for b in controller.blocks} == set(controller.eligible_names)
    assert controller.modeled_parameters == controller.eligible_parameters
    full_domain = CATController(copy.deepcopy(model), replace(cfg, domain="all"))
    assert controller.estimated_max_state_bytes < full_domain.estimated_max_state_bytes
    for step in range(3):
        for p in model.parameters():
            p.grad = None
        metadata = controller.begin_step(step)
        exact_gradients(controller, step + 1.0)
        forced_before = {name: (controller.params[name].grad, controller.params[name].grad.clone())
                         for name in controller.forced_names}
        controller.complete_step()
        for name, (original, value) in forced_before.items():
            assert controller.params[name].grad is original
            assert torch.equal(controller.params[name].grad, value)
        assert metadata["estimator_domain"] == "eligible"
        assert metadata["modeled_parameters"] == controller.eligible_parameters
        assert metadata["total_parameters"] == controller.total_parameters
        assert metadata["forced_parameters"] > 0
    assert controller._rank > 0


def test_finite_scaled_moments_do_not_overflow_an_unscaled_temporary_square():
    controller = CATController(TinyModel(width=2, layers=2), config(
        domain="eligible", warmup_steps=1, refresh_interval=0, beta=0.5))
    for step, value in enumerate((0.0, 2e19)):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        for name in controller.active_names:
            controller.params[name].grad = torch.full_like(controller.params[name], value)
        controller.complete_step()
    for block in controller.blocks:
        if block.name in controller.active_names:
            # delta**2 exceeds float32 max; beta*(1-beta)*delta**2 does not.
            torch.testing.assert_close(block.variance, torch.full_like(block.variance, 1e38), rtol=2e-6, atol=0)


def test_finite_large_probe_gram_survives_symmetrization():
    controller = CATController(TinyModel(width=1, layers=1), config(
        domain="eligible", warmup_steps=2, beta=0.5, active_fraction=0, rank=1))
    for step, value in enumerate((0.0, 3e19)):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        for name in controller.active_names:
            controller.params[name].grad = torch.full_like(controller.params[name], value)
        controller.complete_step()
    assert controller.full_probe_count == 2
    assert controller._rank == 1
    factor = controller.blocks[0].factor
    torch.testing.assert_close(factor.square(), torch.full_like(factor, 2.25e38), rtol=3e-6, atol=0)


@pytest.mark.parametrize("method", ["cat", "ema"])
def test_zero_beta_replaces_extreme_finite_observations_without_subtraction_overflow(method):
    controller = CATController(TinyModel(), config(method=method, beta=0, warmup_steps=3))
    for step, value in enumerate((2e38, -2e38, 2e38)):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        for name in controller.active_names:
            controller.params[name].grad = torch.full_like(controller.params[name], value)
        controller.complete_step()
        for block in controller.blocks:
            torch.testing.assert_close(block.mean, torch.full_like(block.mean, value))
            if method == "cat":
                assert torch.count_nonzero(block.variance) == 0
                assert block.factor.shape[1] == 0
    assert controller._rank == 0


@pytest.mark.parametrize("domain", ["eligible", "all"])
def test_zero_active_matrices_use_the_correct_statistical_domain(domain):
    controller = CATController(TinyModel(), config(domain=domain, warmup_steps=2,
        active_fraction=0, refresh_interval=0, rank=1))
    for step in range(2):
        for p in controller.params.values():
            p.grad = None
        controller.begin_step(step)
        exact_gradients(controller, float(step))
        controller.complete_step()
    before = copy.deepcopy(controller.state_dict())
    for p in controller.params.values():
        p.grad = None
    metadata = controller.begin_step(2)
    exact_gradients(controller, 5.0)
    metrics = controller.complete_step()
    assert metadata["active_matrices"] == 0
    assert metadata["eligible_matrices"] == len(controller.eligible_names)
    assert metadata["active_parameters"] == controller.forced_parameters
    assert metrics["full_probe_count"] == 2
    assert metrics["partial_steps"] == 1
    if domain == "eligible":
        assert metrics["minimum_active_diagonal"] is None
        for old, block in zip(before["blocks"], controller.blocks):
            torch.testing.assert_close(controller._gradient(block), old["mean"])
    else:
        assert metrics["minimum_active_diagonal"] > 0
        assert any(not torch.equal(controller._gradient(block), old["mean"])
                   for old, block in zip(before["blocks"], controller.blocks)
                   if block.name in controller.inactive_names)


def test_noncontiguous_parameter_completion_writes_every_coordinate():
    model = TinyModel(width=3)
    for layer in model.transformer["h"]:
        weight = layer["proj"].weight
        layer["proj"].weight = nn.Parameter(weight.detach().T)
    controller = CATController(model, config(method="last", warmup_steps=1,
        active_fraction=0, refresh_interval=0))
    controller.begin_step(0)
    exact_gradients(controller, 2.0)
    controller.complete_step()
    remembered = {name: p.grad.clone() for name, p in controller.params.items()}
    for p in controller.params.values():
        p.grad = None
    controller.begin_step(1)
    exact_gradients(controller, 99.0)
    controller.complete_step()
    for name in controller.inactive_names:
        assert not controller.params[name].is_contiguous()
        torch.testing.assert_close(controller.params[name].grad, remembered[name])


def _assert_checkpoint_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_checkpoint_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_checkpoint_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("corruption", ["last_shape", "last_nonfinite", "negative_variance",
                                         "dtype_overflow", "negative_counter", "bad_rng", "bad_names"])
def test_checkpoint_rejection_is_atomic_even_after_valid_earlier_blocks(corruption):
    controller = CATController(TinyModel(), config(warmup_steps=2))
    controller.begin_step(0)
    exact_gradients(controller, 1.0)
    controller.complete_step()
    before = copy.deepcopy(controller.state_dict())
    corrupt = copy.deepcopy(before)
    corrupt["blocks"][0]["mean"].add_(100)
    if corruption == "last_shape":
        corrupt["blocks"][-1]["mean"] = torch.zeros(100)
    elif corruption == "last_nonfinite":
        corrupt["blocks"][-1]["mean"].fill_(float("nan"))
    elif corruption == "negative_variance":
        corrupt["blocks"][-1]["variance"].fill_(-1)
    elif corruption == "dtype_overflow":
        corrupt["blocks"][-1]["mean"] = corrupt["blocks"][-1]["mean"].double().fill_(1e300)
    elif corruption == "negative_counter":
        corrupt["partial_steps"] = -1
    elif corruption == "bad_rng":
        corrupt["rng"] = torch.zeros(1, dtype=torch.uint8)
    else:
        corrupt["active_names"] = ("unknown.weight",)
    with pytest.raises(ValueError):
        controller.load_state_dict(corrupt)
    _assert_checkpoint_equal(before, controller.state_dict())


def test_checkpoint_load_copies_tensor_storage_and_preserves_original_frozen_flags():
    model = TinyModel()
    model.input.weight.requires_grad_(False)
    cfg = config(warmup_steps=1, refresh_interval=0)
    controller = CATController(model, cfg)
    controller.begin_step(0)
    exact_gradients(controller, 1.0)
    controller.complete_step()
    restored_model = copy.deepcopy(model)
    restored = CATController(restored_model, cfg)
    restored.load_state_dict(controller.state_dict())
    controller.blocks[0].mean.add_(5)
    assert not torch.equal(controller.blocks[0].mean, restored.blocks[0].mean)
    for p in restored.params.values():
        p.grad = None
    restored.begin_step(1)
    restored.abort_step()
    assert not restored_model.input.weight.requires_grad
    assert all(p.requires_grad for p in restored.params.values())


def test_external_freeze_between_steps_is_rejected_without_changing_flags():
    model = TinyModel()
    controller = CATController(model, config(warmup_steps=0))
    model.output.weight.requires_grad_(False)
    with pytest.raises(RuntimeError, match="trainability changed"):
        controller.begin_step(0)
    assert not model.output.weight.requires_grad
    assert not controller._pending


@pytest.mark.parametrize("domain", ["eligible", "all"])
@pytest.mark.parametrize("selector", ["random", "cyclic"])
def test_no_eligible_matrices_bypass_selection_and_state_allocation(domain, selector):
    model = nn.Linear(3, 2)
    controller = CATController(model, config(domain=domain, selector=selector,
        warmup_steps=0, active_fraction=0, refresh_interval=0))
    metadata = controller.begin_step(0)
    loss = model(torch.ones(2, 3)).square().mean()
    loss.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    metrics = controller.complete_step()
    assert metadata["eligible_matrices"] == metadata["active_matrices"] == 0
    assert metadata["actual_active_fraction"] == 1
    assert metrics["full_exact"]
    assert metrics["estimator_bytes"] == controller.estimated_max_state_bytes == 0
    for p, expected in zip(model.parameters(), gradients):
        assert p.requires_grad
        torch.testing.assert_close(p.grad, expected)
