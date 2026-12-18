"""Host controls for truthful partial WikiText FLOP publication."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.flops import (
    PartialStepFlops,
    StepFlops,
    TemporalFlopFactError,
    learning_rate_schedule_flops,
    optimiser_section_flops,
)
from experiments import outputs, runner
from experiments.config import ControlConfig, load_and_validate_config
from experiments.metrics.evidence import _materialise_language_activity, language_activity_row, write_language_activity
from experiments.metrics.timing import _DeferredStepFlops
from experiments.workloads import wikitext2
from experiments.workloads._reference import (
    _baseline_geometry, apply_dense_optimiser, build_dense_optimiser, decay_parameter_projection,
)
from tests.experiments.test_outputs import _finalized_recorder, _public_workload, _write_ordinary_test_provenance
from tests.experiments.test_training_sections import _recorder
from tests.workloads.test_wikitext_forward_ledger import expected_forward, make_model, route_facts, small_dimensions
from tests.workloads.test_glue_cat_partial_flops import _host_deferred_recorder


def wiki_config(kind: str, route: str = "ordinary", policy: str = "fp32") -> Any:
    """Load a real local config and select a host-only accounting predicate."""
    family = "transformer_wikitext2" if kind == "transformer" else "moe_wikitext2"
    config = load_and_validate_config(f"configs/test-suite/{family}/reference_condition/experiment.toml")
    training = replace(config.training, steps_per_epoch=1, max_steps=10,
                       precision=replace(config.training.precision, policy=policy))
    cat = None if route == "ordinary" else replace(config.cat, compute_level=route)
    return replace(config, training=training, cat=cat)


def wiki_provider(model: Any, kind: str, config: Any, *, selection: Any = None,
                  runtime: Any = None, component_ids: tuple[str, ...] | None = None) -> Any:
    """Call the actual provider with real model route facts and host optimiser facts."""
    facts: dict[str, Any] = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                            "decoupled_coordinates": 100, "physical_norm_flops": 0}
    counts = route_facts(model, 0)
    if counts is not None:
        facts["moe_route_facts"] = counts
    explicit = {} if component_ids is None else {"component_ids": component_ids}
    return wikitext2._wikitext_flop_provider(
        config=config, coordinate_count=100, **explicit,
        moe=kind != "transformer", model=model, step=0, examples=2,
        runtime=runtime, selection=selection, estimate=None, flop_facts=facts,
    )


def missing_ids(row: PartialStepFlops, section: str) -> set[str]:
    """Return the named missing components for one section."""
    return {name for name, owner, _reason in row.missing_components if owner == section}


@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_wikitext_missing_count_fails_closed(small_dimensions: None, missing: str) -> None:
    """Reject a WikiText step when optimiser facts are incomplete."""
    model = make_model("transformer")
    config = wiki_config("transformer", "tensor")
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: False),
        estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
    )
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    with pytest.raises(TemporalFlopFactError, match="optimiser"):
        wiki_provider(model, "transformer", config, selection=selection, runtime=runtime)


@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_wikitext_missing_diagnostics_deferred_real_provider(small_dimensions: None, missing: str) -> None:
    """Keep a missing selector observation through deferred real-provider accounting."""
    recorder = _host_deferred_recorder(1)
    model = make_model("transformer")
    config = wiki_config("transformer", "tensor")
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: False),
        estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
    )
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    recorder._step_activity[0] = {"realised_active_coordinate_count": None,
                                  "realised_dormant_coordinate_count": None,
                                  "realised_forced_coordinate_count": 0}
    seen: list[Any] = []

    def provider(**kwargs: Any) -> Any:
        """Forward the recorder's historical selection to the real provider."""
        seen.append(kwargs["selection"])
        return wikitext2._wikitext_flop_provider(
            config=config, coordinate_count=100, moe=False, model=model,
            flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                        "decoupled_coordinates": 100, "physical_norm_flops": 0}, **kwargs,
        )

    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=selection, estimate=None,
        step_flops_provider=provider,
    )]
    recorder._materialize_deferred_calculated_step_flops([0])
    assert len(seen) == 1 and getattr(seen[0], "diagnostics", None) is None
    row = recorder._calculated_flop_rows[0]
    assert row["operation_flops"]
    assert row["step_flops"] is not None
    assert all(value is not None for value in row["section_flops"].values())
    assert not recorder._flop_measurement_errors


@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_wikitext_missing_selection_language_activity(tmp_path: Path, missing: str) -> None:
    """Missing CAT membership is not a dense language observation."""
    config = wiki_config("transformer", "tensor")
    workload = SimpleNamespace(
        metadata={"protocol_id": "transformer_wikitext2", "eligible_attention_head_count": 4,
                  "eligible_ffn_block_count": 8, "selector_unit": "transformer_natural_component",
                  "route_id": "transformer_wikitext2__cat", "cat_runtime": SimpleNamespace()},
        model=torch.nn.Linear(1, 1),
    )
    recorder = _recorder(tmp_path, event_capacity=1, workload=workload, config=config,
                         language_activity_required=True)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    recorder.record_language_activity(workload, (torch.zeros((1, 4)),), selection=selection, global_step=0)
    row = _materialise_language_activity(recorder._language_activity_rows[0])
    assert row["token_count"] == 4
    assert row["active_attention_head_fraction"] is None
    assert row["active_ffn_block_fraction"] is None


@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
@pytest.mark.parametrize("positions", [(0,), (1,), (0, 1, 2), ()])
def test_wikitext_missing_activity_preserves_full_prefix(
        tmp_path: Path, missing: str, positions: tuple[int, ...]) -> None:
    """A missing membership invalidates its full language prefix, not its token count."""
    workload = SimpleNamespace(
        metadata={"protocol_id": "transformer_wikitext2", "eligible_attention_head_count": 4,
                  "eligible_ffn_block_count": 8, "selector_unit": "transformer_natural_component",
                  "route_id": "transformer_wikitext2__cat", "cat_runtime": SimpleNamespace()},
        model=torch.nn.Linear(1, 1),
    )
    diagnostics = SimpleNamespace(
        unit_ids=("layer:0:attention_head:0", "layer:0:ffn_block:0"),
        selected_unit_ids=("layer:0:attention_head:0", "layer:0:ffn_block:0"),
        selected_unit_mask_device=None,
    )
    observed = SimpleNamespace(diagnostics=diagnostics)
    absent = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    pending = [language_activity_row(workload, (torch.zeros((1, 4)),),
                                    selection=absent if step in positions else observed,
                                    global_step=step) for step in range(3)]
    write_language_activity(tmp_path, pending, [])
    rows = [json.loads(line) for line in (tmp_path / "language_activity/step_activity.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "language_activity/summary.json").read_text())
    assert [row["token_count"] for row in rows] == [4, 4, 4]
    assert summary["token_count"] == 12
    for step in positions:
        assert rows[step]["active_attention_head_fraction"] is None
        assert rows[step]["active_ffn_block_fraction"] is None
    for step in set(range(3)) - set(positions):
        assert rows[step]["active_attention_head_fraction"] == 0.25
        assert rows[step]["active_ffn_block_fraction"] == 0.125
    assert summary["active_attention_head_fraction"] == (None if positions else 0.25)
    assert summary["active_ffn_block_fraction"] == (None if positions else 0.125)


@pytest.mark.parametrize("case", ["missing_physical", "zero", "missing_coordinates"])
def test_wikitext_physical_and_optimiser_missing_facts(small_dimensions: None, case: str) -> None:
    """Keep independent WikiText work when optimiser facts are unavailable."""
    model = make_model("transformer")
    config = decay_config("transformer", "adamw", "declared_parameter_group", True)
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    if case == "missing_physical": facts.pop("physical_norm_flops")
    if case == "missing_coordinates": facts.pop("decoupled_coordinates")
    if case != "zero":
        expected = "physical norm" if case == "missing_physical" else "optimiser"
        with pytest.raises(TemporalFlopFactError, match=expected):
            wikitext2._wikitext_flop_provider(config=config, coordinate_count=100,
                moe=False, model=model, step=0, examples=1, runtime=None, selection=None,
                estimate=None, flop_facts=facts)
        return
    result = wikitext2._wikitext_flop_provider(config=config, coordinate_count=100,
        moe=False, model=model, step=0, examples=1, runtime=None, selection=None,
        estimate=None, flop_facts=facts)
    assert result.physical_norm_flops == (None if case == "missing_physical" else 0)
    assert result.operation_flops["wikitext_loss"] > 0
    if case == "missing_coordinates":
        assert result.section_flops["optimizer_state"] is None
        assert result.section_flops["apply_update"] is None


@pytest.mark.parametrize("scale", [None, False])
def test_wikitext_missing_dormant_scale(small_dimensions: None, scale: bool | None) -> None:
    """Do not invent conditional scale arithmetic for a missing receipt."""
    model = make_model("transformer")
    config = decay_config("transformer", "adamw", "declared_parameter_group", True)
    config = replace(config, training=replace(config.training, update_rule="conditional_adam"),
                     optimizer=replace(config.optimizer, rule="conditional_adam",
                                       grad_clip_scope="exact_plus_estimated_stream"))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="zero")))
    selection = SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=50, dormant_count_device=50))
    estimate = SimpleNamespace(dormant=SimpleNamespace(semantics="estimated"))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    if scale is not None: facts["dormant_clip_scale_non_unit"] = scale
    if scale is None:
        with pytest.raises(TemporalFlopFactError, match="optimiser"):
            wikitext2._wikitext_flop_provider(config=config, coordinate_count=100, moe=False, model=model,
                step=0, examples=1, runtime=runtime, selection=selection, estimate=estimate, flop_facts=facts)
        return
    row = wikitext2._wikitext_flop_provider(config=config, coordinate_count=100, moe=False, model=model,
        step=0, examples=1, runtime=runtime, selection=selection, estimate=estimate, flop_facts=facts)
    assert row.physical_norm_flops == 0 and row.operation_flops["wikitext_loss"] > 0
    assert (row.section_flops["optimizer_state"] is None) == (scale is None)
    assert (row.section_flops["apply_update"] is None) == (scale is None)


def route_provider(kind: str, route: str, batch: int) -> tuple[PartialStepFlops, Any]:
    """Exercise the actual provider with a real model and realised routing."""
    model = make_model(kind)
    model(torch.arange(batch * 4, dtype=torch.int64).reshape(batch, 4), global_step=0)
    config = wiki_config(kind, "ordinary" if route in {"ordinary", "baseline_cpp"} else route)
    if route == "baseline_cpp":
        config = replace(config, control=ControlConfig(kind="baseline_cpp"))
    runtime = None if config.cat is None else SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: True),
        estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
    )
    facts: dict[str, Any] = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                            "decoupled_coordinates": 100, "physical_norm_flops": 0}
    counts = route_facts(model, 0)
    if counts is not None:
        facts["moe_route_facts"] = counts
    row = wikitext2._wikitext_flop_provider(
        config=config, coordinate_count=100, moe=kind != "transformer", model=model,
        step=0, examples=batch, runtime=runtime, selection=None, estimate=None, flop_facts=facts,
    )
    return row, counts


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
@pytest.mark.parametrize("batch", [1, 2])
def test_wikitext_exact_gelu_forward_partial(small_dimensions: None, kind: str, batch: int) -> None:
    """Publish the complete forward arithmetic for an ordinary route."""
    row, counts = route_provider(kind, "ordinary", batch)
    assert isinstance(row, StepFlops)
    assert row.section_flops["forward"] is not None
    assert row.operation_flops["wikitext_exact_gelu_forward"] > 0
    gelu_tokens = 6 * batch * 4 if kind == "transformer" else 4 * batch * 4 + sum(map(sum, counts))
    expected = expected_forward(batch, 4, kind, counts) - 9 * gelu_tokens * 64
    assert row.operation_flops["wikitext_forward_non_gelu"] == expected
    assert row.operation_sections["wikitext_forward_non_gelu"] == "forward"
    assert row.section_flops["exact_values"] is not None


@pytest.mark.parametrize("kind,route,explicit", [
    ("transformer", "ordinary", False), ("transformer", "dense", False),
    ("transformer", "tensor", True), ("transformer", "cpp_kernel", True),
    ("transformer", "baseline_cpp", True), ("top2", "ordinary", True),
    ("all", "ordinary", True),
])
@pytest.mark.parametrize("batch", [1, 2])
def test_wikitext_explicit_tied_head_input_adjoint(
        small_dimensions: None, kind: str, route: str, explicit: bool, batch: int) -> None:
    """Count the tied-head input adjoint only where the explicit route runs it."""
    if route in {"dense", "tensor", "cpp_kernel"}:
        with pytest.raises(TemporalFlopFactError, match="optimiser"):
            route_provider(kind, route, batch)
        return
    row, _ = route_provider(kind, route, batch)
    name = "wikitext_tied_head_input_adjoint"
    assert (name in row.operation_flops) == explicit
    if explicit:
        assert row.operation_flops[name] == 2 * batch * 4 * 23 * 16
        assert row.operation_sections[name] == "exact_values"
    assert "wikitext_tied_head_backward" in row.operation_flops
    if isinstance(row, StepFlops):
        assert row.section_flops["exact_values"] is not None
    else:
        assert row.section_flops["exact_values"] is None


def decay_config(kind: str, rule: str, scope: str, clip: bool) -> Any:
    """Resolve valid optimiser settings for the real dense setup controls."""
    config = wiki_config(kind)
    decay = 0.0 if scope == "none" else 0.01
    mode = "none" if not decay else ("coupled" if rule == "sgd" else "decoupled")
    clip_norm = 1.0 if clip else 0.0
    return replace(
        config,
        training=replace(config.training, update_rule=rule, rule=rule,
                         weight_decay=decay, grad_clip_norm=clip_norm),
        optimizer=replace(config.optimizer, rule=rule, weight_decay=decay,
                          weight_decay_mode=mode, weight_decay_scope=scope,
                          grad_clip_norm=clip_norm,
                          grad_clip_scope=config.optimizer.grad_clip_scope if clip else "none",
                          momentum=None,
                          beta1=config.optimizer.beta1 if rule == "adamw" else None,
                          beta2=config.optimizer.beta2 if rule == "adamw" else None,
                          eps=config.optimizer.eps if rule == "adamw" else None),
    )


@pytest.mark.parametrize("kind", ["transformer", "top2"])
@pytest.mark.parametrize("rule", ["sgd", "adamw"])
@pytest.mark.parametrize("clip", [False, True])
def test_wikitext_dense_decay_optimizer_setup(
        small_dimensions: None, kind: str, rule: str, clip: bool) -> None:
    """Construct the actual dense optimiser with consistent clipping settings."""
    model = make_model(kind)
    config = decay_config(kind, rule, "declared_parameter_group", clip)
    geometry = _baseline_geometry(model, config)
    options = wikitext2._wikitext_optimizer_options(config)
    assert (options.grad_clip_norm > 0) == clip
    assert (options.grad_clip_scope != "none") == clip
    optimiser, _, spans = build_dense_optimiser(model, geometry, config, options)
    assert len(spans) > 0
    assert isinstance(optimiser, torch.optim.SGD if rule == "sgd" else torch.optim.AdamW)


@pytest.mark.parametrize("kind", ["transformer", "top2"])
@pytest.mark.parametrize("rule", ["sgd", "adamw"])
@pytest.mark.parametrize("scope", ["none", "declared_parameter_group", "all_trainable"])
@pytest.mark.parametrize("clip", [False, True])
def test_wikitext_dense_decay_facts_match_optimizer_groups(
        small_dimensions: None, kind: str, rule: str, scope: str, clip: bool) -> None:
    """Count decay from the real optimiser membership and retain scalar storage."""
    model = make_model(kind)
    config = decay_config(kind, rule, scope, clip)
    decay = 0.0 if scope == "none" else 0.01
    mode = "none" if not decay else ("coupled" if rule == "sgd" else "decoupled")
    geometry = _baseline_geometry(model, config)
    membership, _ = decay_parameter_projection(geometry, scope)
    options = wikitext2._wikitext_optimizer_options(config)
    optimiser, _, spans = build_dense_optimiser(model, geometry, config, options)
    selected = {id(span.parameter) for span, member in zip(spans, membership, strict=True) if member}
    if scope == "declared_parameter_group":
        assert any(member and span.parameter.ndim >= 2 for span, member in zip(spans, membership, strict=True))
        assert any(member and "embedding" in span.name for span, member in zip(spans, membership, strict=True))
        assert all(not member for span, member in zip(spans, membership, strict=True)
                   if span.name.endswith("bias") or "norm" in span.name)
    if rule == "adamw" and decay:
        group_selected = {id(parameter) for group in optimiser.param_groups if group["weight_decay"] == decay
                          for parameter in group["params"]}
        assert group_selected == selected
        expected_decay = sum(parameter.numel() for group in optimiser.param_groups
                             if group["weight_decay"] == decay for parameter in group["params"])
    else:
        expected_decay = sum(span.parameter.numel() for span, member in zip(spans, membership, strict=True)
                             if member) if decay else 0
    if rule == "sgd" and decay and not clip:
        before = [span.parameter.detach().clone() for span in spans]
        apply_dense_optimiser(optimiser, spans, torch.zeros(geometry.total_coordinates), options,
                              step=0, planned_steps=10, decay_membership=membership)
        for span, original, member in zip(spans, before, membership, strict=True):
            torch.testing.assert_close(span.parameter.grad, original * (decay if member else 0.0))
    names = ("coupled_active_coordinates", "coupled_dormant_coordinates",
             "decoupled_coordinates", "physical_norm_flops")
    tensors = {name: torch.zeros((), dtype=torch.int64) for name in names}
    identities = {name: id(value) for name, value in tensors.items()}
    for _ in range(2):
        facts = wikitext2._wikitext_dense_update_facts(config, geometry, spans, membership, tensors)
        assert {name: id(value) for name, value in facts.items()} == identities
        assert int(facts["coupled_active_coordinates"]) == (expected_decay if mode == "coupled" else 0)
        assert int(facts["decoupled_coordinates"]) == (expected_decay if mode == "decoupled" else 0)
        assert int(facts["coupled_dormant_coordinates"]) == 0
        assert int(facts["physical_norm_flops"]) == (2 * geometry.total_coordinates + 2 * len(spans) if clip else 0)
    host_facts = {name: int(value) for name, value in facts.items()}
    if kind != "transformer":
        model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)
        host_facts["moe_route_facts"] = route_facts(model, 0)
    row = wikitext2._wikitext_flop_provider(
        config=config, geometry=geometry, moe=kind != "transformer", model=model,
        step=0, examples=2, runtime=None, selection=None, estimate=None, flop_facts=host_facts,
    )
    schedule = learning_rate_schedule_flops(options, completed_optimizer_steps=0, planned_optimizer_steps=10)
    expected = optimiser_section_flops(**wikitext2._wikitext_optimiser_facts(
        config, active_coordinates=geometry.total_coordinates, dormant_coordinates=0,
        dormant_semantics="none", schedule_flops=schedule, flop_facts=host_facts))
    assert row.section_flops["optimizer_state"] == expected["optimizer_state"]
    assert row.section_flops["apply_update"] == expected["apply_update"]
    assert row.section_flops["exact_values"] is not None
    assert row.physical_norm_flops == host_facts["physical_norm_flops"]


@pytest.mark.parametrize("kind", ["transformer", "top2", "all"])
@pytest.mark.parametrize("explicit_units", [False, True])
def test_wikitext_provider_complete_backward_facts(
        small_dimensions: None, kind: str, explicit_units: bool) -> None:
    """Publish complete realised backward arithmetic on ordinary routes."""
    model = make_model(kind)
    model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)
    config = wiki_config(kind)
    row = wiki_provider(model, kind, config,
                        component_ids=("layer:0:attention_head:0",) if explicit_units else None)
    assert isinstance(row, StepFlops)
    assert row.section_flops["exact_values"] > 0
    assert row.section_flops["forward"] > 0
    assert row.step_flops == sum(row.section_flops.values())
    assert row.section_flops["loss"] is not None
    assert row.section_flops["optimizer_state"] is not None
    assert row.section_flops["apply_update"] is not None
    assert row.physical_norm_flops == 0


@pytest.mark.parametrize("route", ["ordinary", "dense", "tensor", "cpp_kernel"])
@pytest.mark.parametrize("policy", ["fp32", "fp16_mixed_static"])
def test_wikitext_prepare_facts_follow_actual_boundary(
        small_dimensions: None, route: str, policy: str) -> None:
    """Distinguish dense zero preparation from unverified CAT preparation."""
    model = make_model("transformer")
    config = wiki_config("transformer", route, policy)
    runtime = None if route == "ordinary" else SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: True),
        estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
    )
    selection = None if runtime is None else SimpleNamespace(diagnostics=SimpleNamespace())
    if route == "ordinary":
        row = wiki_provider(model, "transformer", config, selection=selection, runtime=runtime)
        assert isinstance(row, StepFlops)
        assert row.section_flops["prepare_exact_values"] == 0
        return
    with pytest.raises(TemporalFlopFactError, match="optimiser"):
        wiki_provider(model, "transformer", config, selection=selection, runtime=runtime)


@pytest.mark.parametrize("closed", [False, True])
def test_wikitext_parameter_closure_forward_is_partial(
        small_dimensions: None, monkeypatch: pytest.MonkeyPatch, closed: bool) -> None:
    """Only the reduced-width Transformer forward loses its complete total."""
    monkeypatch.setattr(wikitext2, "_FFN_WIDTH", 128)
    model = make_model("transformer")
    widths: list[int] = []
    original_linear = torch.nn.functional.linear

    def observe_linear(inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """Record actual FFN first-layer widths while forwarding the real operation."""
        if weight.shape == (64, 16) or weight.shape == (128, 16):
            widths.append(int(weight.shape[0]))
        return original_linear(inputs, weight, bias)

    if closed:
        for layer in model.layers:
            layer.ffn.bind_parameter_closure([0])
    monkeypatch.setattr(torch.nn.functional, "linear", observe_linear)
    model(torch.arange(8, dtype=torch.int64).reshape(2, 4), global_step=0)
    assert widths == [64 if closed else 128] * 6
    config = wiki_config("transformer", "tensor" if closed else "ordinary")
    if closed:
        config = replace(config, cat=replace(config.cat, closure="parameter"))
    runtime = None if not closed else SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: True),
        estimator=SimpleNamespace(options=SimpleNamespace(name="zero")),
    )
    if closed:
        with pytest.raises(TemporalFlopFactError, match="optimiser"):
            wiki_provider(model, "transformer", config, runtime=runtime)
        return
    row = wiki_provider(model, "transformer", config, runtime=runtime)
    assert isinstance(row, StepFlops)
    assert row.section_flops["forward"] > 0


@pytest.mark.parametrize("route", ["immediate", "deferred"])
def test_wikitext_partial_real_recorder_publication(
        small_dimensions: None, tmp_path: Path, route: str) -> None:
    """Publish actual WikiText partial facts through the real recorder and verifier."""
    model = make_model("transformer")
    config = wiki_config("transformer")
    workload = _public_workload(1)
    calls: list[int] = []

    def actual_provider(**kwargs: Any) -> Any:
        """Forward the recorder call to the real WikiText provider."""
        calls.append(kwargs["step"])
        return wiki_provider(model, "transformer", config)

    workload.step_flops = actual_provider
    root = tmp_path / "result"
    root.mkdir()
    output_config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")

    def setup(recorder: Any) -> None:
        """Stage synthetic host selector facts while delegating the real recorder."""
        if route != "deferred":
            return
        original = recorder.record_calculated_step_flops

        def record(**kwargs: Any) -> None:
            """Defer the actual provider until realised host counts are available."""
            step = kwargs["step"]
            activity = dict(recorder._default_activity_row(kwargs["runtime"]))
            activity.update(realised_active_coordinate_count=1, realised_dormant_coordinate_count=0,
                            realised_forced_coordinate_count=0)
            recorder._step_activity[step] = activity
            kwargs["selection"] = SimpleNamespace(diagnostics=SimpleNamespace())
            before = len(calls)
            original(**kwargs)
            assert len(calls) == before
        recorder.record_calculated_step_flops = record

    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=True, config=output_config, protocol_id="mnist_linear",
                        steps=2, recorder_setup=setup)
    assert calls == [0, 1]
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["flops"]["state"] == "ok"
    assert summary["flops"]["training_flops"] is not None
    assert all(row["step_flops"] is not None and row["model_training_flops"] is not None for row in rows)
    assert all(row["section_flops"]["exact_values"] is not None for row in rows)
    assert all(row["section_flops"]["prepare_exact_values"] == 0 for row in rows)
    assert all(row["section_flops"]["optimizer_state"] is not None and row["physical_norm_flops"] == 0 for row in rows)
    assert all(row["cumulative_training_flops_at_checkpoint"] is None for row in metrics
               if row["row_type"] == "checkpoint")
    assert summary["checks"]["flops"]["errors"] == []
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": outputs.sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": runner._ordinary_required_artifacts_for_config(output_config)}
    before = {name: (root / name).read_bytes() for name in outputs._actual_relative_files(root)}
    assert outputs.verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {name: (root / name).read_bytes() for name in before}
    for damage in ("numeric_step", "numeric_total"):
        clone = tmp_path / damage
        clone.mkdir()
        for name, data in before.items():
            target = clone / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if damage == "numeric_step":
            copied_rows = [json.loads(line) for line in (clone / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
            copied_rows[0]["step_flops"] = 1
            outputs.write_atomic(clone / "steps.jsonl", ("\n".join(json.dumps(row) for row in copied_rows) + "\n").encode())
        else:
            document = json.loads((clone / "summary.json").read_text(encoding="utf-8"))
            document["flops"]["training_flops"] = 1
            outputs.write_json_atomic(clone / "summary.json", document)
        with pytest.raises(outputs.ExistingResultError, match="FLOP"):
            outputs.verify_ordinary_reusable_or_block(clone, **kwargs)
    assert before == {name: (root / name).read_bytes() for name in before}
