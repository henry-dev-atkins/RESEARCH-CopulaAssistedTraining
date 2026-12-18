"""Host checks for the tied WikiText output bias and its accounting."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as functional

from experiments.config import UseCaseConfig, load_and_validate_config
from experiments.workloads import StepSeededDropout, lowrank_memory_metadata_for_config, wikitext2
from experiments.workloads._reference import _model_parameter_provenance, decay_parameter_projection
from cat.estimators.lowrank_diagonal import estimate_lowrank_memory_capacity
from cat.flops import selected_linear_row_gradient_flops
from tests.workloads.test_wikitext_forward_ledger import make_model, route_facts, small_dimensions


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
def test_wikitext_head_bias_forward_and_alias(small_dimensions: None, kind: str) -> None:
    """The actual head shares its weight and adds its own trainable bias."""
    model = make_model(kind)
    head = model.output_head
    assert head.weight is model.token_embedding.weight
    assert torch.count_nonzero(head.bias) == 0
    assert sum(parameter is head.weight for parameter in model.parameters()) == 1
    tokens = torch.arange(8, dtype=torch.int64).reshape(2, 4)
    with torch.no_grad():
        head.bias.copy_(torch.arange(23, dtype=torch.float32) / 10)
        logits = model(tokens, global_step=0)
    expected = functional.linear(model.native_state["final_norm"], head.weight, head.bias)
    torch.testing.assert_close(logits, expected)
    assert not torch.equal(logits, functional.linear(model.native_state["final_norm"], head.weight))


@pytest.mark.parametrize("kind,surface", [
    ("transformer", "transformer_natural_component"), ("transformer", "attention_head"),
    ("transformer", "ffn_block"), ("top2", "expert"), ("top2", "attention_head"),
])
def test_wikitext_head_bias_forced_geometry_and_decay(
        small_dimensions: None, kind: str, surface: str) -> None:
    """Every bias coordinate is forced and has the declared no-decay role."""
    model = make_model(kind)
    protocol = "transformer_wikitext2" if kind == "transformer" else "moe_wikitext2"
    config = SimpleNamespace(use_case=UseCaseConfig(name=protocol, protocol_id=protocol),
                             cat=SimpleNamespace(selector={"unit": surface}, closure="gradient"))
    build = wikitext2._build_transformer_map if kind == "transformer" else wikitext2._build_expert_map
    geometry = build(model, config)
    entry = next(entry for entry in geometry.entries if entry.name == "output_head.bias")
    assert entry.parameter_group == "no_decay"
    assert entry.offset_end - entry.offset_start == 23
    assert all(index in geometry.forced_indices and index not in geometry.candidate_indices
               for index in range(entry.offset_start, entry.offset_end))
    entries = tuple(item for item in geometry.entries if item.requires_grad and item.cat_managed)
    bias_index = next(index for index, item in enumerate(entries) if item.name == "output_head.bias")
    declared, _ = decay_parameter_projection(geometry, "declared_parameter_group")
    all_trainable, _ = decay_parameter_projection(geometry, "all_trainable")
    assert not declared[bias_index]
    assert all_trainable[bias_index]
    owner = next(item for item in entries if item.name == "token_embedding.weight")
    assert "output_head.weight" in owner.aliases
    provenance = _model_parameter_provenance(model, geometry.parameters)
    token = next(item for item in provenance if item["name"] == "token_embedding.weight")
    assert "output_head.weight" in token["aliases"]
    assert any(item["name"] == "output_head.bias" for item in provenance)
    state = model.state_dict()
    assert state["token_embedding.weight"].data_ptr() == state["output_head.weight"].data_ptr()
    assert state["output_head.bias"].shape == (23,)


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
@pytest.mark.parametrize("partial", [False, True])
def test_wikitext_head_bias_explicit_adjoint_matches_autograd(
        small_dimensions: None, monkeypatch: pytest.MonkeyPatch, kind: str, partial: bool) -> None:
    """Compare the real explicit reduction with cross-entropy autograd."""
    masks: dict[StepSeededDropout, torch.Tensor] = {}
    consumed: set[StepSeededDropout] = set()

    def forward(module: StepSeededDropout, value: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Apply a deterministic CPU mask while retaining the autograd graph."""
        assert module.training and value.device.type == "cpu"
        ordinal = torch.arange(value.numel(), dtype=torch.int64).reshape(value.shape)
        mask = (ordinal + module.stable_module_id + global_step) % 10 != 0
        masks[module] = mask
        return value * mask.to(dtype=value.dtype) / (1.0 - module.probability)

    def backward(module: StepSeededDropout, gradient: torch.Tensor) -> torch.Tensor:
        """Apply this module's saved forward mask to its CPU input adjoint."""
        mask = masks[module]
        assert gradient.device.type == "cpu" and gradient.shape == mask.shape
        consumed.add(module)
        return gradient * mask.to(dtype=gradient.dtype) / (1.0 - module.probability)

    monkeypatch.setattr(StepSeededDropout, "forward", forward)
    monkeypatch.setattr(StepSeededDropout, "backward_out", backward)
    model = make_model(kind)
    model.train()
    tokens = torch.arange(8, dtype=torch.int64).reshape(2, 4)
    targets = torch.arange(8, dtype=torch.int64).reshape(2, 4).flip(1)
    logits = model(tokens, global_step=0)
    loss = functional.cross_entropy(logits.reshape(-1, 23), targets.reshape(-1))
    loss.backward()
    expected = model.output_head.bias.grad.detach().clone()
    pairs = tuple(model.named_parameters())
    offsets = []
    end = 0
    for _, parameter in pairs:
        start, end = end, end + parameter.numel()
        offsets.append((start, end))
    protocol = "transformer_wikitext2" if kind == "transformer" else "moe_wikitext2"
    surface = "transformer_natural_component" if kind == "transformer" else "expert"
    config = SimpleNamespace(use_case=UseCaseConfig(name=protocol, protocol_id=protocol),
                             cat=SimpleNamespace(selector={"unit": surface}, closure="gradient"))
    build = wikitext2._build_transformer_map if kind == "transformer" else wikitext2._build_expert_map
    geometry = build(model, config)
    selected = sorted(set(geometry.forced_indices) | set(geometry.units[0].flat_indices)) if partial else range(end)
    indices = torch.tensor(list(selected), dtype=torch.int64)
    assert not partial or 0 < indices.numel() < end
    values = wikitext2._wikitext_explicit_adjoint(
        model=model, state={"last_targets": targets}, parameter_pairs=pairs,
        parameter_offsets=tuple(offsets), active_indices=indices,
        active_count=torch.tensor(indices.numel(), dtype=torch.int64),
        fatal_selector_status=torch.zeros((), dtype=torch.int32),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32),
        candidate_names=wikitext2._candidate_linear_names(model, config),
        copy_native_full_parameters=False, use_native_selected_ops=False,
        values=torch.empty(end), active_prefix=indices,
        active_prefix_mask=torch.ones(indices.numel(), dtype=torch.bool),
    )
    span = dict(zip((name for name, _ in pairs), offsets, strict=True))["output_head.bias"]
    torch.testing.assert_close(values[span[0]:span[1]], expected, rtol=2e-4, atol=2e-5)
    embedding_span = dict(zip((name for name, _ in pairs), offsets, strict=True))["token_embedding.weight"]
    torch.testing.assert_close(values[embedding_span[0]:embedding_span[1]],
                               model.token_embedding.weight.grad.reshape(-1), rtol=2e-4, atol=2e-5)
    assert consumed == set(masks)
    assert any(mask.numel() >= 10 and bool(mask.any()) and not bool(mask.all()) for mask in masks.values())
    before = model.output_head.bias.detach().clone()
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
    optimiser.step()
    torch.testing.assert_close(model.output_head.bias, before - 0.1 * expected)


@pytest.mark.parametrize("kind,route,partial", [
    ("transformer", "ordinary", False), ("top2", "ordinary", False), ("all", "ordinary", False),
    ("transformer", "dense", False), ("top2", "dense", False),
    ("transformer", "tensor", False), ("top2", "tensor", False),
    ("transformer", "cpp_kernel", False), ("top2", "cpp_kernel", False),
    ("transformer", "tensor", True), ("top2", "tensor", True),
    ("transformer", "cpp_kernel", True), ("top2", "cpp_kernel", True),
])
def test_wikitext_head_bias_gradient_flop_routes(
        small_dimensions: None, kind: str, route: str, partial: bool) -> None:
    """Count the head bias reduction once in the exact-values section."""
    model = make_model(kind)
    model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)
    family = "transformer_wikitext2" if kind == "transformer" else "moe_wikitext2"
    config = load_and_validate_config(f"configs/test-suite/{family}/reference_condition/experiment.toml")
    config = replace(config, training=replace(config.training, steps_per_epoch=1, max_steps=10))
    config = replace(config, cat=None if route == "ordinary" else replace(
        config.cat, compute_level=route, warmup_steps=0,
    ))
    runtime = None
    selection = None
    coordinate_count = sum(parameter.numel() for parameter in model.parameters())
    if config.cat is not None:
        active = coordinate_count
        runtime = SimpleNamespace(
            selector=SimpleNamespace(selection_is_full_active=lambda _step: not partial),
            estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
        )
        if partial:
            build = wikitext2._build_transformer_map if kind == "transformer" else wikitext2._build_expert_map
            geometry = build(model, config)
            active = len(geometry.forced_indices) + len(geometry.units[0].flat_indices)
            assert 0 < active < geometry.total_coordinates == coordinate_count
        selection = SimpleNamespace(diagnostics=SimpleNamespace(
            active_count_device=active,
            dormant_count_device=coordinate_count - active,
        ))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0,
             "dormant_clip_scale_non_unit": 0}
    if kind != "transformer":
        facts["moe_route_facts"] = route_facts(model, 0)
    row = wikitext2._wikitext_flop_provider(
        config=config, coordinate_count=coordinate_count, moe=kind != "transformer", model=model,
        step=0, examples=2, runtime=runtime, selection=selection, estimate=None, flop_facts=facts,
    )
    assert row.operation_flops["wikitext_head_bias_gradient"] == 23 * 7
    assert row.operation_sections["wikitext_head_bias_gradient"] == "exact_values"
    assert row.section_flops["exact_values"] is not None


@pytest.mark.parametrize("tokens", [0, 1, 2])
def test_wikitext_head_bias_gradient_small_reductions(
        small_dimensions: None, monkeypatch: pytest.MonkeyPatch, tokens: int) -> None:
    """Compare the real provider and a linear-gradient primitive at small extents."""
    monkeypatch.setattr(wikitext2, "_SEQUENCE_LENGTH", 1)
    config = load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml"
    )
    config = replace(config, cat=None, training=replace(config.training, steps_per_epoch=1, max_steps=10))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    row = wikitext2._wikitext_flop_provider(
        config=config, coordinate_count=100, moe=False, model=None, step=0, examples=tokens,
        runtime=None, selection=None, estimate=None, flop_facts=facts,
    )
    expected = 23 * max(tokens - 1, 0)
    assert row.operation_flops["wikitext_head_bias_gradient"] == expected
    with_bias = selected_linear_row_gradient_flops(batch=tokens, input_width=16, active_rows=23, bias=True)
    without_bias = selected_linear_row_gradient_flops(batch=tokens, input_width=16, active_rows=23, bias=False)
    assert with_bias - without_bias == expected


@pytest.mark.parametrize("kind,expected", [("transformer", 8_626_840), ("top2", 11_782_304)])
def test_wikitext_head_bias_lowrank_memory_metadata(
        monkeypatch: pytest.MonkeyPatch, kind: str, expected: int) -> None:
    """Compare public memory metadata with the actual unique full model count."""
    saved_state = torch.random.get_rng_state()
    try:
        torch.random.default_generator.manual_seed(19)
        model = (wikitext2.WikiText2Transformer(root_seed=7, batch_size=1) if kind == "transformer"
                 else wikitext2.WikiText2MoE(root_seed=7, batch_size=1))
    finally:
        torch.random.set_rng_state(saved_state)
    family = "transformer_wikitext2" if kind == "transformer" else "moe_wikitext2"
    config = load_and_validate_config(f"configs/test-suite/{family}/reference_condition/experiment.toml")
    metadata = lowrank_memory_metadata_for_config(config)
    assert sum(parameter.numel() for parameter in model.parameters()) == expected
    assert metadata.parameter_count == expected
    rank = config.cat.estimator["lowrank"]["r_max"]
    queries: list[tuple[str, int, int]] = []

    def no_extension(*args: object, **kwargs: object) -> None:
        """Keep the state-byte formula test independent of native loading."""
        return None

    def workspace(name: str, *, d: int, r_max: int, **kwargs: object) -> dict[str, int]:
        """Record dimensions without querying a native device workspace."""
        queries.append((name, d, r_max))
        return {"algorithm_workspace_bytes": 0, "solver_workspace_bytes": 0}

    from cat.estimators import lowrank_diagonal
    monkeypatch.setattr(lowrank_diagonal.build, "ensure_lowrank_extension_loaded", no_extension)
    monkeypatch.setattr(lowrank_diagonal.build, "query_workspace_sizes", workspace)
    estimate = estimate_lowrank_memory_capacity(dimension=metadata.parameter_count, r_max=rank,
                                               dtype_bytes=metadata.dtype_bytes,
                                               optimiser_state_multiplier=2,
                                               active_set_regime="may_be_partial", device="cpu")
    assert estimate.state_bytes == expected * (2 + rank) * 4
    assert len(queries) == 2 and all(d == expected and r == rank for _, d, r in queries)
