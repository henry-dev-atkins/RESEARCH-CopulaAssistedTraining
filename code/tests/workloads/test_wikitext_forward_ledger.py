"""CPU controls for executed WikiText forward work and its FLOP ledger."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import pytest
import torch
import torch.nn.functional as functional
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.config import load_and_validate_config
from experiments.workloads import wikitext2


@pytest.fixture
def small_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use six actual layers with small CPU workspaces and a distinct vocabulary."""
    for name, value in {"_D_MODEL": 16, "_HEAD_COUNT": 4, "_HEAD_WIDTH": 4,
                        "_FFN_WIDTH": 64, "_VOCABULARY_SIZE": 23,
                        "_SEQUENCE_LENGTH": 4}.items():
        monkeypatch.setattr(wikitext2, name, value)


def make_model(kind: str) -> torch.nn.Module:
    """Build the real eval model with ordinary, closure, or all-expert routing."""
    saved_state = torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(19)
        if kind == "transformer":
            model = wikitext2.WikiText2Transformer(root_seed=7, batch_size=2)
        else:
            model = wikitext2.WikiText2MoE(root_seed=7, batch_size=2, all_experts=kind == "all")
            if kind == "closure":
                for layer in model.layers:
                    if isinstance(layer.ffn, wikitext2._Top2MoEFFN):
                        layer.ffn.bind_parameter_closure([0, 2, 3])
    finally:
        torch.random.set_rng_state(saved_state)
    model.eval()
    return model


def route_facts(model: torch.nn.Module, step: int) -> tuple[tuple[int, ...], ...] | None:
    """Read the actual step's host route counts from a real MoE model."""
    if isinstance(model, wikitext2.WikiText2MoE):
        return model.moe_route_count_facts_for_step(step)
    return None


def expected_forward(batch: int, length: int, kind: str,
                     counts: tuple[tuple[int, ...], ...] | None) -> int:
    """Count the six-layer graph using the SPEC scalar operation conventions."""
    n, d, h, f, v = batch * length, 16, 4, 64, 23
    norm = n * (7 * d + 3)
    linear_dd = 2 * n * d * d + n * d
    attention = batch * h * length * (4 * length * 4 + length + 4 * length - 1)
    attention += batch * h * length * length
    dense_ffn = 2 * n * d * f + n * f + 9 * n * f + 2 * n * f * d + n * d
    body = 0
    route_index = 0
    for layer in range(6):
        body += 2 * norm + 4 * linear_dd + attention + n * d + 2 * n * d
        if kind != "transformer" and layer in (2, 5):
            assert counts is not None
            routes = 4 if kind == "all" else 2
            routed = sum(counts[route_index])
            assert routed == n * routes
            route_index += 1
            expert = routed * (2 * d * f + f + 9 * f + 2 * f * d + d)
            combine = n * d * (2 * routes - 1)
            body += 2 * n * d * 4 + n * 4 + n * (4 * routes - 1)
            body += expert + combine + n * d
        else:
            body += dense_ffn + n * f + n * d
    return n * d + body + norm + 2 * n * d * v + n * v


def expected_non_gelu_forward(batch: int, length: int, kind: str,
                              counts: tuple[tuple[int, ...], ...] | None) -> int:
    """Remove the unestablished activation count from the independent ledger."""
    tokens = batch * length
    gelu_tokens = 6 * tokens if kind == "transformer" else 4 * tokens + sum(map(sum, counts))
    return expected_forward(batch, length, kind, counts) - 9 * gelu_tokens * 64


def provider(model: torch.nn.Module, kind: str, counts: tuple[tuple[int, ...], ...] | None) -> Any:
    """Call the real provider with valid config and completed optimiser facts."""
    family = "transformer_wikitext2" if kind == "transformer" else "moe_wikitext2"
    config = load_and_validate_config(f"configs/test-suite/{family}/reference_condition/experiment.toml")
    config = replace(config, training=replace(config.training, steps_per_epoch=1, max_steps=10))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 100, "physical_norm_flops": 0}
    if counts is not None:
        facts["moe_route_facts"] = counts
    return wikitext2._wikitext_flop_provider(
        config=config, coordinate_count=100, component_ids=(), moe=kind != "transformer",
        model=model, step=0, examples=2, runtime=None, selection=None, estimate=None,
        flop_facts=facts,
    )


class EmbeddingAddObserver(TorchDispatchMode):
    """Count adds consuming the two actual embedding output storages."""

    def __init__(self, outputs: dict[str, list[torch.Tensor]]) -> None:
        self.outputs = outputs
        self.adds = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if func is torch.ops.aten.add.Tensor and len(args) >= 2:
            token = self.outputs.get("token", [])
            position = self.outputs.get("position", [])
            if token and position and all(isinstance(x, torch.Tensor) for x in args[:2]):
                pointers = {args[0].data_ptr(), args[1].data_ptr()}
                if pointers == {token[-1].data_ptr(), position[-1].data_ptr()}:
                    self.adds += 1
        return func(*args, **(kwargs or {}))


def test_model_seed_is_cpu_only_and_restores_state(small_dimensions: None) -> None:
    """Repeat model construction without changing the caller's CPU RNG state."""
    before = torch.random.get_rng_state()
    first = make_model("transformer")
    torch.testing.assert_close(torch.random.get_rng_state(), before)
    second = make_model("transformer")
    torch.testing.assert_close(torch.random.get_rng_state(), before)
    for first_parameter, second_parameter in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(first_parameter, second_parameter, rtol=0, atol=0)


def test_embedding_lookup_once(small_dimensions: None) -> None:
    """Count each real embedding module call during one CPU forward pass."""
    model = make_model("transformer")
    outputs: dict[str, list[torch.Tensor]] = {"token": [], "position": []}
    model.token_embedding.register_forward_hook(lambda _m, _i, out: outputs["token"].append(out))
    model.position_embedding.register_forward_hook(lambda _m, _i, out: outputs["position"].append(out))
    model(torch.arange(6, dtype=torch.int64).reshape(2, 3), global_step=0)
    assert len(outputs["token"]) == 1
    assert len(outputs["position"]) == 1


def test_embedding_add_once(small_dimensions: None) -> None:
    """Count additions consuming the real token and position embedding outputs."""
    model = make_model("transformer")
    outputs: dict[str, list[torch.Tensor]] = {"token": [], "position": []}
    model.token_embedding.register_forward_hook(lambda _m, _i, out: outputs["token"].append(out))
    model.position_embedding.register_forward_hook(lambda _m, _i, out: outputs["position"].append(out))
    observer = EmbeddingAddObserver(outputs)
    with observer:
        model(torch.arange(6, dtype=torch.int64).reshape(2, 3), global_step=0)
    assert observer.adds == 1


def test_ledger_embedding_addition(small_dimensions: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The six-layer ledger includes one embedding and twelve residual additions."""
    model = make_model("transformer")
    additions: list[int] = []
    original_add = wikitext2.residual_add_flops

    def observe_add(count: int) -> int:
        """Record additions while retaining the real FLOP calculation."""
        additions.append(count)
        return original_add(count)

    monkeypatch.setattr(wikitext2, "residual_add_flops", observe_add)
    wikitext2._wikitext_transformer_forward_flops(
        batch=2, sequence_length=3, moe=False, model=model, step=0, route_facts=None,
    )
    assert additions == [2 * 3 * 16] * 13


def test_ledger_tied_head_has_bias(small_dimensions: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ledger charges bias for the tied vocabulary projection."""
    model = make_model("transformer")
    head_biases: list[bool] = []
    original_linear = wikitext2.linear_forward_flops

    def observe_linear(batch: int, input_width: int, output_width: int, *, bias: bool) -> int:
        """Record the head bias while retaining the real linear FLOP calculation."""
        if output_width == 23:
            head_biases.append(bias)
        return original_linear(batch, input_width, output_width, bias=bias)

    monkeypatch.setattr(wikitext2, "linear_forward_flops", observe_linear)
    wikitext2._wikitext_transformer_forward_flops(
        batch=2, sequence_length=3, moe=False, model=model, step=0, route_facts=None,
    )
    assert head_biases == [True]


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
def test_actual_embedding_and_tied_projection_operations(
        small_dimensions: None, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """One actual embedding sum and a biased tied head preserve forward state."""
    model = make_model(kind)
    reference = copy.deepcopy(model)
    tokens = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    outputs: dict[str, list[torch.Tensor]] = {"token": [], "position": []}
    model.token_embedding.register_forward_hook(lambda _m, _i, out: outputs["token"].append(out))
    model.position_embedding.register_forward_hook(lambda _m, _i, out: outputs["position"].append(out))
    original_linear = functional.linear
    heads: list[Any] = []

    def linear(inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """Observe the actual tied projection while forwarding the real operation."""
        if weight is model.token_embedding.weight:
            heads.append(bias)
        return original_linear(inputs, weight, bias)

    monkeypatch.setattr(functional, "linear", linear)
    observer = EmbeddingAddObserver(outputs)
    with observer:
        actual = model(tokens, global_step=0)
    positions = torch.arange(3, dtype=torch.int64)
    hidden = reference.token_embedding(tokens) + reference.position_embedding(positions).unsqueeze(0)
    for layer in reference.layers:
        hidden = layer(hidden, global_step=0)
    pre_norm = hidden
    hidden = reference.final_norm(hidden)
    expected = original_linear(hidden, reference.token_embedding.weight, reference.output_head.bias)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), tuple(model.parameters()), allow_unused=True)
    expected_grads = torch.autograd.grad(expected.sum(), tuple(reference.parameters()), allow_unused=True)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        if actual_grad is None or expected_grad is None:
            assert actual_grad is None and expected_grad is None
        else:
            torch.testing.assert_close(actual_grad, expected_grad)
    for key, value in {"tokens": tokens, "positions": positions, "pre_final_norm": pre_norm,
                       "final_norm": hidden, "logits": expected}.items():
        torch.testing.assert_close(model.native_state[key], value.detach())
    for actual_layer, reference_layer in zip(model.layers, reference.layers, strict=True):
        for key in ("input", "post_attention", "norm1", "norm2"):
            torch.testing.assert_close(actual_layer.native_state[key], reference_layer.native_state[key])
        for key in ("input", "query", "key", "value", "probabilities",
                    "dropped_probabilities", "context"):
            torch.testing.assert_close(actual_layer.attention.native_state[key],
                                       reference_layer.attention.native_state[key])
        if isinstance(actual_layer.ffn, wikitext2._Top2MoEFFN):
            for key in ("input", "router_logits", "top_indices", "top_values", "weights"):
                torch.testing.assert_close(actual_layer.ffn.native_state[key],
                                           reference_layer.ffn.native_state[key])
            assert actual_layer.ffn.native_state["shape"] == reference_layer.ffn.native_state["shape"]
            assert actual_layer.ffn.native_state["native_dispatch"] is False
            for key in ("route_positions", "route_ranks"):
                for actual_value, expected_value in zip(actual_layer.ffn.native_state[key],
                                                         reference_layer.ffn.native_state[key], strict=True):
                    torch.testing.assert_close(actual_value, expected_value)
            for expert, expected_expert in zip(actual_layer.ffn.experts, reference_layer.ffn.experts, strict=True):
                for key in ("input", "pre_gelu", "dropped"):
                    torch.testing.assert_close(expert.native_state[key], expected_expert.native_state[key])
            for expert_id, positions in enumerate(actual_layer.ffn.native_state["route_positions"]):
                count = positions.numel()
                torch.testing.assert_close(actual_layer.ffn.native_state["expert_values"][expert_id, :count],
                                           reference_layer.ffn.native_state["expert_values"][expert_id, :count])
        else:
            for key in ("input", "pre_gelu", "linear2_input"):
                torch.testing.assert_close(actual_layer.ffn.native_state[key], reference_layer.ffn.native_state[key])
    assert len(outputs["token"]) == len(outputs["position"]) == 1
    assert observer.adds == 1
    assert heads == [model.output_head.bias]
    assert 2 * 3 * 16 == 96
    assert 2 * (2 * 3) * 16 * 23 == 4416


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
@pytest.mark.parametrize("length", [3, 4])
def test_small_forward_ledger_matches_executed_embedding_and_head(
        small_dimensions: None, monkeypatch: pytest.MonkeyPatch, kind: str, length: int) -> None:
    """Compare the complete ledger with independent six-layer scalar arithmetic."""
    model = make_model(kind)
    model(torch.arange(2 * length, dtype=torch.int64).reshape(2, length), global_step=0)
    counts = route_facts(model, 0)
    expected = expected_non_gelu_forward(2, length, kind, counts)
    additions: list[int] = []
    head_biases: list[bool] = []
    original_add = wikitext2.residual_add_flops
    original_linear = wikitext2.linear_forward_flops

    def observe_add(count: int) -> int:
        """Record each ledger residual or embedding addition."""
        additions.append(count)
        return original_add(count)

    def observe_linear(batch: int, input_width: int, output_width: int, *, bias: bool) -> int:
        """Record the tied projection's separately counted bias."""
        if output_width == 23:
            head_biases.append(bias)
        return original_linear(batch, input_width, output_width, bias=bias)

    monkeypatch.setattr(wikitext2, "residual_add_flops", observe_add)
    monkeypatch.setattr(wikitext2, "linear_forward_flops", observe_linear)
    actual = wikitext2._wikitext_transformer_forward_flops(
        batch=2, sequence_length=length, moe=kind != "transformer", model=model, step=0,
        route_facts=counts,
    )
    assert 2 * length * 16 != 2 * length * 23
    assert additions == [2 * length * 16] * 13
    assert head_biases == [True]
    assert actual == expected


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
def test_real_wikitext_provider_publishes_corrected_forward(small_dimensions: None, kind: str) -> None:
    """The real provider publishes and reconciles the independently counted forward."""
    model = make_model(kind)
    model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)
    counts = route_facts(model, 0)
    row = provider(model, kind, counts)
    expected = expected_non_gelu_forward(2, 4, kind, counts)
    assert row.operation_flops["wikitext_forward_non_gelu"] == expected
    assert row.operation_sections["wikitext_forward_non_gelu"] == "forward"
    assert row.section_flops["forward"] is not None
    assert row.section_flops["exact_values"] is not None
    assert row.operation_flops["wikitext_loss_logit_backward"] == 2 * 2 * 4 * 23
    for section, section_total in row.section_flops.items():
        if section_total is not None:
            assert section_total == sum(
                value for operation, value in row.operation_flops.items()
                if row.operation_sections[operation] == section
            )


@pytest.mark.parametrize("kind", ["top2", "closure", "all"])
@pytest.mark.parametrize("length", [3, 4])
def test_moe_gate_softmax_matches_executed_routes(
        small_dimensions: None, monkeypatch: pytest.MonkeyPatch, kind: str, length: int) -> None:
    """Gate softmax uses the actual two or four routes in both MoE layers."""
    model = make_model(kind)
    original_softmax = torch.softmax
    widths: list[int] = []

    def observe_softmax(inputs: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Observe router logits and delegate to the real softmax."""
        if inputs.ndim == 2:
            widths.append(inputs.shape[-1])
        return original_softmax(inputs, *args, **kwargs)

    monkeypatch.setattr(torch, "softmax", observe_softmax)
    model(torch.arange(2 * length, dtype=torch.int64).reshape(2, length), global_step=0)
    routes = 4 if kind == "all" else 2
    assert widths == [routes, routes]
    counts = route_facts(model, 0)
    assert counts is not None and all(sum(row) == 2 * length * routes for row in counts)
    expected = expected_non_gelu_forward(2, length, kind, counts)
    original_flops = wikitext2.softmax_forward_flops
    ledger_gates: list[tuple[int, int]] = []

    def observe_gate_flops(rows: int, classes: int) -> int:
        """Record the actual gate ledger arguments and delegate the count."""
        ledger_gates.append((rows, classes))
        return original_flops(rows, classes)

    monkeypatch.setattr(wikitext2, "softmax_forward_flops", observe_gate_flops)
    actual = wikitext2._wikitext_transformer_forward_flops(
        batch=2, sequence_length=length, moe=True, model=model, step=0, route_facts=counts,
    )
    assert ledger_gates == [(2 * length, routes), (2 * length, routes)]
    assert sum(original_flops(rows, width) for rows, width in ledger_gates) == 2 * (2 * length) * (4 * routes - 1)
    assert actual == expected
    if length == 4:
        assert provider(model, kind, counts).operation_flops["wikitext_forward_non_gelu"] == expected
