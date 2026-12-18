"""Exercise GLUE CAT FLOP facts without executing a device transaction."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.flops import PartialStepFlops, StepFlops
from experiments.metrics.timing import _DeferredStepFlops
from experiments import outputs
from experiments.config import load_and_validate_config
from experiments.workloads import glue
from experiments.workloads import mnist
from tests.experiments.test_measurement_contracts import _host_retry_owner, _host_retry_recorder, _host_runtime
from tests.experiments import test_partial_flop_transaction_publication as fixture


def _case(kind: str, estimator: str, full: bool) -> tuple[Any, Any, Any, Any]:
    """Create host representations of a realised GLUE selector and estimator."""
    family = "bert_glue_full" if kind == "full" else "bert_glue_houlsby_peft"
    config = load_and_validate_config(f"configs/test-suite/{family}/reference_condition/experiment.toml")
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: full),
        estimator=SimpleNamespace(options=SimpleNamespace(name=estimator)),
    )
    query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
             "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
             "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
    unit = "layer:0:ffn_block:0" if kind == "full" else "adapter:0:rank16:0"
    diagnostics = SimpleNamespace(active_count_device=(10 if full and kind == "full" else
                                                       20 if full else 4),
                                  dormant_count_device=0 if full else (6 if kind == "full" else 16),
                                  selected_unit_ids=(unit,),
                                  retained_rank=2, projection_count=1,
                                  rank_truncation_step_count=0, diagonal_projection_counts=(0,),
                                  lre_query_facts=query)
    estimate = SimpleNamespace(lre_query_facts=query, retained_rank=2, projection_count=1,
                               rank_truncation_step_count=0, diagonal_projection_counts=(0,))
    return config, runtime, SimpleNamespace(diagnostics=diagnostics), estimate


def _provider(kind: str, estimator: str, full: bool, *, batch: int = 1, clipped: bool = True) -> Any:
    """Call the real provider with complete simulated host facts."""
    config, runtime, selection, estimate = _case(kind, estimator, full)
    if not clipped:
        config = replace(config, training=replace(config.training, grad_clip_norm=0.0),
                         optimizer=replace(config.optimizer, grad_clip_norm=0.0))
    dimension = 20 if kind == "peft" else 10
    unit = "layer:0:ffn_block:0" if kind == "full" else "adapter:0:rank16:0"
    return glue._glue_flop_provider(
        config=config, coordinate_count=dimension, trainable_count=dimension, component_ids=(unit,),
        peft=kind == "peft", step=0 if full else 200, examples=batch,
        runtime=runtime, selection=selection, estimate=estimate,
        flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 4, "physical_norm_flops": 19,
                    "dormant_clip_scale_non_unit": False},
    )


@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_glue_missing_selection_keeps_independent_provider_facts(missing: str) -> None:
    """Do not infer GLUE selector arithmetic from an absent observation."""
    config, runtime, _, estimate = _case("full", "zero", False)
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    row = glue._glue_flop_provider(
        config=config, coordinate_count=10, trainable_count=10, component_ids=(), peft=False,
        step=200, examples=1, runtime=runtime, selection=selection, estimate=estimate,
        flop_facts={"physical_norm_flops": 0},
    )
    assert row.operation_flops["glue_loss"] > 0
    assert row.physical_norm_flops == 0
    assert row.operation_flops["glue_forward_non_gelu"] > 0
    assert row.operation_flops["glue_estimator_query"] == 0
    assert row.operation_flops["glue_estimator_observe"] == 0


@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_glue_missing_count_keeps_optimiser_unknown(missing: str) -> None:
    """Keep count-dependent optimiser work unknown when selector counts are unavailable."""
    config, runtime, observed, estimate = _case("full", "zero", False)
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 4, "physical_norm_flops": 19,
             "dormant_clip_scale_non_unit": False}

    def provider(selection: Any, active_runtime: Any, supplied_facts: dict[str, Any] = facts) -> Any:
        """Calculate GLUE work for the supplied realised selector facts."""
        return glue._glue_flop_provider(
            config=config, coordinate_count=10, trainable_count=10, component_ids=(), peft=False,
            step=200, examples=1, runtime=active_runtime, selection=selection, estimate=estimate,
            flop_facts=supplied_facts,
        )

    sparse = provider(observed, runtime)
    all_active = provider(SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=10, dormant_count_device=0)), runtime)
    zero = provider(SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=0, dormant_count_device=10)), runtime)
    dense = provider(None, None)
    assert sparse.operation_flops["glue_apply_update"] > 0
    assert sparse.operation_flops["glue_apply_update"] != all_active.operation_flops["glue_apply_update"]
    assert zero.operation_flops["glue_estimator_query"] == 0
    assert dense.operation_flops["glue_apply_update"] > 0
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    row = provider(selection, runtime)
    assert "glue_apply_update" not in row.operation_flops
    assert row.section_flops["apply_update"] is None
    assert any(section == "apply_update" for _, section, _ in row.missing_components)
    missing_physical = provider(
        selection,
        runtime,
        {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
         "decoupled_coordinates": 4, "dormant_clip_scale_non_unit": False},
    )
    assert missing_physical.physical_norm_flops is None


@pytest.mark.parametrize("kind", ["full", "peft"])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("missing", ["active", "dormant"])
def test_glue_partial_selector_counts_keep_dependent_work_unknown(
        kind: str, full: bool, missing: str) -> None:
    """Keep independent GLUE facts when one observed selector count is absent."""
    config, runtime, selection, estimate = _case(kind, "zero", full)
    dimension = 20 if kind == "peft" else 10
    observed_active = dimension if full else 4
    selection.diagnostics.active_count_device = None if missing == "active" else observed_active
    selection.diagnostics.dormant_count_device = None if missing == "dormant" else dimension - observed_active
    row = glue._glue_flop_provider(
        config=config, coordinate_count=dimension, trainable_count=dimension,
        component_ids=(), peft=kind == "peft", step=0 if full else 200,
        examples=1, runtime=runtime, selection=selection, estimate=estimate,
        flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 4, "physical_norm_flops": 19,
                    "dormant_clip_scale_non_unit": False},
    )
    assert row.operation_flops["glue_forward_non_gelu"] > 0
    assert row.operation_flops["glue_loss"] > 0
    assert row.operation_flops["glue_estimator_query"] == 0
    assert row.operation_flops["glue_estimator_observe"] == 0
    assert row.physical_norm_flops == 19
    assert "glue_apply_update" not in row.operation_flops
    assert row.section_flops["apply_update"] is None


@pytest.mark.parametrize("estimator", ["zero", "lowrank_diagonal"])
@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_glue_missing_selection_partial_publication(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, estimator: str, missing: str) -> None:
    """Publish missing selection using the real GLUE builder's bound provider."""
    from cat.recording import CANONICAL_SECTION_IDS
    from experiments import training
    from experiments.config import serialize_resolved_toml_utf8
    from experiments.measurements import UnifiedMeasurements
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms, _write_ordinary_test_provenance
    from tests.workloads.test_glue_workload import _cpu_workload_from_real_row_config

    folder = ("sst2_cat_ar0p5_zero_random_gradient_tensor" if estimator == "zero" else
              "sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor")
    source = Path(f"configs/paper-suite/bert_glue_houlsby_peft/{folder}/seed0/experiment.toml")
    built = _cpu_workload_from_real_row_config(source, monkeypatch, tmp_path=tmp_path)
    raw = copy.deepcopy(built.config.raw)
    raw["data"].update(root=str(tmp_path), prepared_manifest=str(tmp_path / "manifest.json"),
                       batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False)
    raw["training"]["max_steps"] = 1
    publication_config = replace(built.config, raw=raw)
    runtime = built.runtime
    runtime._estimator = SimpleNamespace(
        options=SimpleNamespace(name=estimator),
        dimension=20,
        factor_width=2,
        observation_count_device=0,
        D=None,
        U_storage=None,
        report=lambda: {
            "rank_projection_block_fidelity": True,
            "solve_clamp_fraction_fidelity": True,
            "factor_width": 2,
            "solve_metrics_applicable": False,
            "committed_trace_last": 0.0,
        },
        psd_report=lambda: {},
        summary_metrics=lambda: {},
    )
    selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
    root = tmp_path / "result"
    root.mkdir()

    outputs.write_atomic(root / "resolved.toml", serialize_resolved_toml_utf8(raw))
    digest = outputs.sha256_file(root / "resolved.toml")
    identity = {"test": "ordinary_outputs"}
    metadata = outputs.OrdinaryTerminalMetadata(
        status=outputs.initial_ordinary_status(), seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1p8", "source_config": source.as_posix(),
                    "resolved_toml_sha256": digest, "execution_identity": identity},
    )
    _HostEvent.counter = 0
    recorder = UnifiedMeasurements(root, event_capacity=1, config=publication_config,
                                   workload=built.workload, event_factory=_HostEvent,
                                   synchronizer=lambda: None, elapsed_ms=_elapsed_ms,
                                   hardware_name="host test")
    recorder.begin_trajectory()
    recorder.begin_step(0)
    recorder.capture_cat_step(step=0, runtime=runtime, selection=selection)
    recorder.record_calculated_step_flops(
        step=0, examples=2, runtime=runtime, selection=selection,
        flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 4, "physical_norm_flops": 19},
    )
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=2)
    recorder.end_trajectory(outcome="completed")
    assert built.workload.snapshot_after_steps == {1: "epoch_1"}
    wall = recorder.snapshot_boundary()
    entry = built.workload.snapshot_writer(result_dir=root, global_step=1, epoch="epoch_1",
                                           resolved_toml_sha256=digest,
                                           cumulative_training_wall_time_seconds=wall)
    recorder.record_snapshot_completion(entry, completed_global_step=1, checkpoint_id="epoch_1",
                                        cumulative_training_wall_time_seconds=wall,
                                        checkpoint_artifact_completion_elapsed_seconds=0.0, runtime=runtime)
    metrics = built.workload.evaluate_after_training_range(result_dir=root, terminal_metadata=metadata,
                                                           completed_steps=1)
    assert len(metrics["_checkpoint_metric_rows"]) == 1
    terminal_metrics = training._record_checkpoint_metric_rows(recorder, metrics)
    recorder.finalize(terminal_metadata=metadata, terminal_metrics=terminal_metrics)
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert rows[0]["realised_active_coordinate_count"] is None
    assert rows[0]["operation_flops"]["glue_loss"] > 0
    assert rows[0]["physical_norm_flops"] == 19
    assert "glue_apply_update" not in rows[0]["operation_flops"]
    assert summary["checks"]["resources"]["errors"] == [{
        "code": "missing_cat_selection_activity", "global_step": 0, "field": "selection_activity",
        "expected": "captured CAT selection diagnostics", "observed": None,
        "message": "CAT selection activity was unavailable for the confirmed step",
    }]
    assert outputs.load_ordinary_status(root).state == "completed"
    _write_ordinary_test_provenance(root, identity=identity)
    with pytest.raises(outputs.ExistingResultError, match="metrics.jsonl"):
        outputs.verify_ordinary_reusable_or_block(
            root, expected_digest=outputs.sha256_file(root / "resolved.toml"),
            expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(snapshots=True),
        )


@pytest.mark.parametrize("case", ["missing_physical", "zero", "missing_coordinates"])
def test_glue_cat_physical_and_optimiser_missing_facts(case: str) -> None:
    """Retain known GLUE facts when an independent optimiser fact is absent."""
    config, runtime, selection, estimate = _case("full", "zero", False)
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0,
             "dormant_clip_scale_non_unit": False}
    if case == "missing_physical": facts.pop("physical_norm_flops")
    if case == "missing_coordinates": facts.pop("decoupled_coordinates")
    result = glue._glue_flop_provider(config=config, coordinate_count=10, trainable_count=10,
        component_ids=(), peft=False, step=200, examples=1, runtime=runtime,
        selection=selection, estimate=estimate, flop_facts=facts)
    assert result.physical_norm_flops == (None if case == "missing_physical" else 0)
    assert result.operation_flops["glue_loss"] > 0
    if case == "missing_coordinates":
        assert result.section_flops["optimizer_state"] is None
        assert result.section_flops["apply_update"] is None


def test_glue_dense_without_clipping_has_zero_physical_norm() -> None:
    """Disabled clipping is a known zero even without a receipt."""
    config = load_and_validate_config("configs/paper-suite/bert_glue_full/sst2_baseline_torch/seed0/experiment.toml")
    config = replace(config, training=replace(config.training, grad_clip_norm=0.0),
                     optimizer=replace(config.optimizer, grad_clip_norm=0.0, grad_clip_scope="none"))
    row = glue._glue_flop_provider(config=config, coordinate_count=10, trainable_count=10,
        component_ids=(), peft=False, step=0, examples=1, runtime=None, selection=None, estimate=None)
    assert row.physical_norm_flops == 0


@pytest.mark.parametrize("scale", [None, False])
def test_glue_cat_missing_dormant_scale(scale: bool | None) -> None:
    """The realised conditional scale is independent optimiser evidence."""
    config, runtime, selection, estimate = _case("full", "temporal_fill", False)
    config = replace(config, training=replace(config.training, update_rule="conditional_adam", grad_clip_norm=1.0),
                     optimizer=replace(config.optimizer, rule="conditional_adam", grad_clip_norm=1.0,
                                       grad_clip_scope="exact_plus_estimated_stream"))
    facts = {"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
             "decoupled_coordinates": 0, "physical_norm_flops": 0}
    if scale is not None: facts["dormant_clip_scale_non_unit"] = scale
    row = glue._glue_flop_provider(config=config, coordinate_count=10, trainable_count=10,
        component_ids=(), peft=False, step=200, examples=1, runtime=runtime,
        selection=selection, estimate=estimate, flop_facts=facts)
    assert row.physical_norm_flops == 0 and row.operation_flops["glue_loss"] > 0
    assert (row.section_flops["apply_update"] is None) == (scale is None)


@pytest.mark.parametrize("kind", ["full", "peft"])
@pytest.mark.parametrize("estimator", ["zero", "lowrank_diagonal"])
@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("clipped", [True, False])
def test_glue_cat_provider_partial_evidence(kind: str, estimator: str, full: bool, clipped: bool) -> None:
    """Publish realised CAT forward and acquisition arithmetic."""
    result = _provider(kind, estimator, full, clipped=clipped)
    assert isinstance(result, (PartialStepFlops, StepFlops))
    assert result.section_flops["forward"] > 0
    assert result.section_flops["exact_values"] > 0
    assert result.section_flops["loss"] == glue.cross_entropy_forward_flops(1, 2)
    assert result.physical_norm_flops == (19 if clipped else 0)
    missing = {(name, section) for name, section, _ in getattr(result, "missing_components", ())}
    assert ("glue_exact_gelu_forward", "forward") not in missing
    assert ("glue_selected_gradient", "exact_values") not in missing
    assert ("glue_peft_frozen_backbone_adjoint", "exact_values") not in missing
    family = "bert_glue_full" if kind == "full" else "bert_glue_houlsby_peft"
    ordinary = load_and_validate_config(f"configs/paper-suite/{family}/sst2_baseline_torch/seed0/experiment.toml")
    baseline = glue._glue_flop_provider(config=ordinary, coordinate_count=10, trainable_count=10,
                                        component_ids=(), peft=kind == "peft", step=0, examples=1,
                                        runtime=None, selection=None, estimate=None)
    assert result.operation_flops["glue_forward_non_gelu"] == baseline.operation_flops["glue_forward_non_gelu"]
    assert "glue_selected_gradient" in result.operation_flops
    assert result.operation_flops["glue_selector_arithmetic"] == 0
    assert result.section_flops["select_active"] == 0
    assert result.section_flops["prepare_exact_values"] == 0
    active = (20 if kind == "peft" else 10) if full else 4
    dormant = (20 if kind == "peft" else 10) - active
    semantics = "none" if dormant == 0 else "logical_zero" if estimator == "zero" else "estimated"
    clip_dormant = dormant if clipped else 0
    clip_active = active if clipped else 0
    zero_dormant = clip_dormant if semantics == "logical_zero" else 0
    materialised = clip_active + clip_dormant - zero_dormant
    expected = glue.optimiser_section_flops(
        active_coordinates=active, dormant_coordinates=dormant, dormant_semantics=semantics,
        update_rule="adamw", adam_group_count=2, decoupled_decay_coordinates=4,
        decoupled_decay_group_count=1, logical_norm_coordinates=clip_active + clip_dormant,
        materialised_norm_value_coordinates=materialised, zero_dormant_no_decay_coordinates=zero_dormant,
        value_scale_coordinates=materialised, conditional_variance_scale_coordinates=0,
    )
    assert result.operation_flops["glue_apply_update"] == expected["apply_update"]
    assert result.operation_flops["glue_optimiser_prepare"] in {
        expected["optimizer_state"], expected["optimizer_state"] + 2
    }
    if estimator == "zero":
        assert result.operation_flops["glue_estimator_query"] == 0
        assert result.operation_flops["glue_estimator_observe"] == 0
    else:
        rank = 8 if kind == "peft" else 2
        assert result.operation_flops["glue_estimator_query"] == glue.lowrank_conditional_query_flops(
            active=active, dormant=dormant, rank=rank, request_mean=True,
            projection_ridge=True, rescue_arithmetic_flops=0, psd_jitter_used_last=0.0,
        )
        assert result.operation_flops["glue_estimator_observe"] == glue.lowrank_observation_projection_flops(
            active=active, dimension=active + dormant, rank=rank, retained_rank=2,
            projection_count=1, rank_truncation_step_count=0, diagonal_projection_counts=(0,),
        )

    other = _provider("full", estimator, full, clipped=clipped) if kind == "peft" else None
    if other is not None:
            assert result.operation_flops["glue_forward_non_gelu"] > other.operation_flops["glue_forward_non_gelu"]
    if kind == "full" and estimator == "zero" and full and clipped:
        unknown = _provider(kind, "temporal_fill", full)
        assert unknown.section_flops["estimate_dormant"] is None
        assert unknown.section_flops["observe_active"] is None
        assert "glue_estimator_query" not in unknown.operation_flops
        assert "glue_estimator_observe" not in unknown.operation_flops
    if estimator == "lowrank_diagonal" and not full and clipped:
        for missing in ("query", "observation", "both"):
            _assert_independent_lowrank_provider_facts(kind, missing)


def _assert_independent_lowrank_provider_facts(kind: str, missing: str) -> None:
    """Retain each proved LowRank component when the other receipt is unavailable."""
    config, runtime, selection, estimate = _case(kind, "lowrank_diagonal", False)
    if missing in {"query", "both"}:
        selection.diagnostics.lre_query_facts = None
        estimate.lre_query_facts = None
    if missing in {"observation", "both"}:
        selection.diagnostics.retained_rank = None
        estimate.retained_rank = None
    dimension = 20 if kind == "peft" else 10
    result = glue._glue_flop_provider(
        config=config, coordinate_count=dimension, trainable_count=dimension,
        component_ids=(), peft=kind == "peft", step=200, examples=1,
        runtime=runtime, selection=selection, estimate=estimate,
        flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                    "decoupled_coordinates": 4, "physical_norm_flops": 19,
                    "dormant_clip_scale_non_unit": False},
    )
    complete = _provider(kind, "lowrank_diagonal", False)
    assert isinstance(result, PartialStepFlops)
    assert result.physical_norm_flops == 19
    for name in ("glue_forward_non_gelu", "glue_loss", "glue_optimiser_prepare", "glue_apply_update"):
        assert result.operation_flops[name] == complete.operation_flops[name]
    missing_rows = {name: (section, reason) for name, section, reason in result.missing_components}
    for component, section, absent in (
        ("glue_estimator_query", "estimate_dormant", missing in {"query", "both"}),
        ("glue_estimator_observe", "observe_active", missing in {"observation", "both"}),
    ):
        if absent:
            assert component not in result.operation_flops
            assert result.section_flops[section] is None
            assert missing_rows[component][0] == section and missing_rows[component][1]
        else:
            assert result.operation_flops[component] == complete.operation_flops[component]
            assert result.section_flops[section] == complete.section_flops[section]
            assert component not in missing_rows


def _host_deferred_recorder(capacity: int) -> Any:
    """Create host snapshot storage for a prefix awaiting completion."""
    recorder = _host_retry_recorder(capacity)
    recorder.execution_report_reader = None
    recorder._native_dense_report_bound = False
    recorder._last_flushed_completed_step = 0
    recorder._step_outcomes = {}
    recorder._pending_completed_work = {step: (1, 0) for step in range(capacity)}
    recorder._device_step_activity = {}
    recorder._slot_steps = {step: step for step in range(capacity)}
    recorder._step_recorder = None
    recorder._lowrank_flop_error = None
    recorder._step_activity = {step: {"realised_active_coordinate_count": 4,
        "realised_dormant_coordinate_count": 6, "realised_forced_coordinate_count": 0}
        for step in range(capacity)}
    recorder._calculated_flop_rows = []
    recorder._publish_confirmed_step_rows = lambda completed_global_step: None
    recorder._training_flops = 0
    recorder._completed_examples = 0
    recorder._completed_tokens = 0
    return recorder


def _capture_then_complete(recorder: Any, step: int, owner: Any) -> None:
    """Stage the owner's snapshot before marking its step complete."""
    assert step not in recorder._step_outcomes
    recorder._snapshot_lre_observe_facts(step=step, runtime=_host_runtime(owner))
    assert recorder._lre_observe_fact_slots[step] == step
    assert recorder._lre_query_rank_by_step[step] == owner.r_max
    assert step in recorder._lre_observe_fact_steps
    recorder._step_outcomes[step] = "completed"


@pytest.mark.parametrize(
    ("damage", "query_missing", "observe_missing"),
    [("observe", False, True), ("width", False, True),
     ("query_i64", True, False), ("query_f64", True, False),
     ("slot", True, True), ("invalid_query", True, False),
     ("invalid_observe", False, True)],
)
def test_glue_lowrank_deferred_snapshot_independence(
        monkeypatch: pytest.MonkeyPatch, damage: str, query_missing: bool, observe_missing: bool,
        ) -> None:
    """Flush real CPU snapshots through the recorder and the GLUE provider."""
    recorder = _host_deferred_recorder(1)
    recorder._optimiser_fact_presence = {0: frozenset({"physical_norm_flops"})}
    config, runtime, selection, _ = _case("full", "lowrank_diagonal", False)
    owner = _host_retry_owner(2, observation_width=3, retries=0, updates=0, arithmetic=0)
    _capture_then_complete(recorder, 0, owner)
    if damage == "observe":
        recorder._lre_observe_i64_snapshots = None
    elif damage == "width":
        recorder._lre_factor_width_snapshots = None
    elif damage == "query_i64":
        recorder._lre_query_i64_snapshots = None
    elif damage == "query_f64":
        recorder._lre_query_f64_snapshots = None
    elif damage == "slot":
        recorder._lre_observe_fact_slots.pop(0)
    elif damage == "invalid_query":
        recorder._lre_query_i64_snapshots[0, 5] = -1
    elif damage == "invalid_observe":
        recorder._lre_observe_i64_snapshots[0, 1] = -1
    calls: list[int] = []

    def provider(**kwargs: Any) -> Any:
        """Forward the recorder's realised receipt to the real GLUE provider."""
        calls.append(kwargs["step"])
        kwargs["runtime"] = runtime if kwargs.get("runtime") is None else kwargs["runtime"]
        return glue._glue_flop_provider(
            config=config, coordinate_count=10, trainable_count=10, component_ids=(), peft=False,
            **kwargs, flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                                  "decoupled_coordinates": 4, "physical_norm_flops": 19,
                                  "dormant_clip_scale_non_unit": False},
        )

    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=selection, estimate=None,
        step_flops_provider=provider,
    )]
    stored: list[int] = []
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", stored.append)
    recorder._flush_completed_prefix(1, synchronize=False)
    assert recorder._optimiser_fact_presence == {}
    assert calls == [0] and stored == [0]
    assert recorder._last_flushed_completed_step == 1 and not recorder._step_slots
    assert len(recorder._calculated_flop_rows) == 1
    row = recorder._calculated_flop_rows[0]
    assert row["global_step"] == 0 and row["step_flops"] is None
    assert row["physical_norm_flops"] == 19
    expected = _provider("full", "lowrank_diagonal", False)
    errors = {error["field"]: error for error in recorder._flop_measurement_errors
              if error["code"] == "missing_flop_component"}
    for name, section, absent in (
        ("glue_estimator_query", "estimate_dormant", query_missing),
        ("glue_estimator_observe", "observe_active", observe_missing),
    ):
        if absent:
            assert name not in row["operation_flops"] and row["section_flops"][section] is None
            assert section in errors[name]["message"]
        else:
            assert row["operation_flops"][name] == expected.operation_flops[name]
            assert name not in errors


def test_glue_lowrank_deferred_rebaseline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not assign a cumulative observation across a missing baseline."""
    recorder = _host_deferred_recorder(3)
    config, runtime, selection, _ = _case("full", "lowrank_diagonal", False)
    calls: list[int] = []

    def provider(**kwargs: Any) -> Any:
        """Send the actual deferred receipt into GLUE accounting."""
        calls.append(kwargs["step"])
        kwargs["runtime"] = runtime if kwargs.get("runtime") is None else kwargs["runtime"]
        return glue._glue_flop_provider(
            config=config, coordinate_count=10, trainable_count=10, component_ids=(), peft=False,
            **kwargs, flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                                  "decoupled_coordinates": 4, "physical_norm_flops": 19,
                                  "dormant_clip_scale_non_unit": False},
        )

    recorder._deferred_calculated_step_flops = []
    for step in range(3):
        owner = _host_retry_owner(2, observation_width=3, retries=0, updates=0,
                                  projection_count=step + 1, arithmetic=0)
        _capture_then_complete(recorder, step, owner)
        recorder._deferred_calculated_step_flops.append(_DeferredStepFlops(
            step=step, examples=1, selection=selection, estimate=None,
            step_flops_provider=provider,
        ))
    snapshots = recorder._lre_observe_i64_snapshots
    recorder._lre_observe_i64_snapshots = None
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    recorder._flush_completed_prefix(1, synchronize=False)
    recorder._lre_observe_i64_snapshots = snapshots
    recorder._flush_completed_prefix(2, synchronize=False)
    recorder._flush_completed_prefix(3, synchronize=False)
    assert calls == [0, 1, 2] and not recorder._step_slots
    rows = recorder._calculated_flop_rows
    assert [row["global_step"] for row in rows] == [0, 1, 2]
    assert all("glue_estimator_query" in row["operation_flops"] for row in rows)
    assert all("glue_estimator_observe" not in rows[step]["operation_flops"] for step in (0, 1))
    assert rows[2]["operation_flops"]["glue_estimator_observe"] == _provider(
        "full", "lowrank_diagonal", False).operation_flops["glue_estimator_observe"]
    assert {error["global_step"] for error in recorder._flop_measurement_errors
            if error["field"] == "glue_estimator_observe"} == {0, 1}


@pytest.mark.parametrize("backwards", ["projection", "truncation"])
def test_glue_lowrank_deferred_backwards_baselines(
        monkeypatch: pytest.MonkeyPatch, backwards: str,
        ) -> None:
    """Reject backwards counters without losing the other counter's baseline."""
    recorder = _host_deferred_recorder(4)
    recorder._previous_projection_count = 4
    recorder._previous_rank_truncation_count = 4
    config, runtime, selection, _ = _case("full", "lowrank_diagonal", False)
    calls: list[int] = []

    def provider(**kwargs: Any) -> Any:
        calls.append(kwargs["step"])
        kwargs["runtime"] = runtime if kwargs.get("runtime") is None else kwargs["runtime"]
        return glue._glue_flop_provider(
            config=config, coordinate_count=10, trainable_count=10, component_ids=(), peft=False,
            **kwargs, flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                                  "decoupled_coordinates": 4, "physical_norm_flops": 19,
                                  "dormant_clip_scale_non_unit": False},
        )

    projections = (5, 4, 5, 6) if backwards == "projection" else (5, 6, 7, 8)
    truncations = (5, 4, 5, 6) if backwards == "truncation" else (5, 6, 7, 8)
    recorder._deferred_calculated_step_flops = []
    for step in range(4):
        owner = _host_retry_owner(2, observation_width=3, retries=0, updates=0,
                                  projection_count=projections[step], arithmetic=0)
        _capture_then_complete(recorder, step, owner)
        recorder._lre_observe_i64_snapshots[step, 2] = truncations[step]
        recorder._deferred_calculated_step_flops.append(_DeferredStepFlops(
            step=step, examples=1, selection=selection, estimate=None,
            step_flops_provider=provider,
        ))
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    recorder._flush_completed_prefix(1, synchronize=False)
    assert recorder._previous_projection_count == recorder._previous_rank_truncation_count == 5
    recorder._flush_completed_prefix(2, synchronize=False)
    if backwards == "projection":
        assert recorder._previous_projection_count is None
        assert recorder._previous_rank_truncation_count == 6
    else:
        assert recorder._previous_rank_truncation_count is None
        assert recorder._previous_projection_count == 6
    recorder._flush_completed_prefix(3, synchronize=False)
    if backwards == "projection":
        assert recorder._previous_projection_count == 5
        assert recorder._previous_rank_truncation_count == 7
    else:
        assert recorder._previous_rank_truncation_count == 5
        assert recorder._previous_projection_count == 7
    recorder._flush_completed_prefix(4, synchronize=False)
    rows = recorder._calculated_flop_rows
    assert calls == [0, 1, 2, 3] and not recorder._step_slots
    assert [row["global_step"] for row in rows] == [0, 1, 2, 3]
    query = glue.lowrank_conditional_query_flops(
        active=4, dormant=6, rank=2, request_mean=True, projection_ridge=True,
        rescue_arithmetic_flops=0, psd_jitter_used_last=0.0)
    observation = glue.lowrank_observation_projection_flops(
        active=4, dimension=10, rank=2, retained_rank=2, projection_count=1,
        rank_truncation_step_count=1, diagonal_projection_counts=(0,))
    assert all(row["operation_flops"]["glue_estimator_query"] == query for row in rows)
    assert [row["operation_flops"].get("glue_estimator_observe") for row in rows] == [
        observation, None, None, observation]
    errors = [error for error in recorder._flop_measurement_errors
              if error["field"] == "glue_estimator_observe"]
    assert [error["global_step"] for error in errors] == [1, 2]
    assert "backwards" in errors[0]["message"] and "baseline" in errors[1]["message"]


@pytest.mark.parametrize("damage", [
    "projection_absent", "projection_invalid", "truncation_absent", "truncation_invalid",
    "observe_absent", "factor_absent", "signed_invalid",
])
def test_glue_lowrank_deferred_baseline_input_controls(
        monkeypatch: pytest.MonkeyPatch, damage: str,
        ) -> None:
    """Track each baseline across absent or invalid observation inputs."""
    recorder = _host_deferred_recorder(4)
    recorder._previous_projection_count = 4
    recorder._previous_rank_truncation_count = 4
    config, runtime, selection, _ = _case("full", "lowrank_diagonal", False)
    calls: list[int] = []

    def provider(**kwargs: Any) -> Any:
        calls.append(kwargs["step"])
        kwargs["runtime"] = runtime if kwargs.get("runtime") is None else kwargs["runtime"]
        return glue._glue_flop_provider(
            config=config, coordinate_count=10, trainable_count=10, component_ids=(), peft=False,
            **kwargs, flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                                  "decoupled_coordinates": 4, "physical_norm_flops": 19,
                                  "dormant_clip_scale_non_unit": False},
        )

    recorder._deferred_calculated_step_flops = []
    for step in range(4):
        owner = _host_retry_owner(2, observation_width=3, retries=0, updates=0,
                                  projection_count=step + 5, arithmetic=0)
        _capture_then_complete(recorder, step, owner)
        recorder._lre_observe_i64_snapshots[step, 2] = step + 5
        recorder._deferred_calculated_step_flops.append(_DeferredStepFlops(
            step=step, examples=1, selection=selection, estimate=None,
            step_flops_provider=provider,
        ))
    snapshots = recorder._lre_observe_i64_snapshots
    factor = recorder._lre_factor_width_snapshots
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    recorder._flush_completed_prefix(1, synchronize=False)
    assert recorder._previous_projection_count == recorder._previous_rank_truncation_count == 5

    class MissingCell:
        """Represent one unavailable observation scalar without changing its neighbours."""
        def __init__(self, source: Any, column: int) -> None:
            self.source = source
            self.column = column

        def __getitem__(self, key: tuple[int, int]) -> Any:
            if key == (1, self.column):
                return None
            return self.source[key]

    if damage.endswith("_absent") and damage.startswith(("projection", "truncation")):
        recorder._lre_observe_i64_snapshots = MissingCell(snapshots, 1 if damage.startswith("projection") else 2)
    elif damage == "observe_absent":
        recorder._lre_observe_i64_snapshots = None
    elif damage == "factor_absent":
        recorder._lre_factor_width_snapshots = None
    elif damage == "signed_invalid":
        snapshots[1, 0] = -1
    else:
        snapshots[1, 1 if damage.startswith("projection") else 2] = -1
    recorder._flush_completed_prefix(2, synchronize=False)
    projection_missing = damage.startswith("projection") or damage == "observe_absent"
    truncation_missing = damage.startswith("truncation") or damage == "observe_absent"
    assert recorder._previous_projection_count == (None if projection_missing else 6)
    assert recorder._previous_rank_truncation_count == (None if truncation_missing else 6)
    recorder._lre_observe_i64_snapshots = snapshots
    recorder._lre_factor_width_snapshots = factor
    recorder._flush_completed_prefix(3, synchronize=False)
    assert recorder._previous_projection_count == recorder._previous_rank_truncation_count == 7
    recorder._flush_completed_prefix(4, synchronize=False)
    assert recorder._previous_projection_count == recorder._previous_rank_truncation_count == 8
    rows = recorder._calculated_flop_rows
    assert calls == [0, 1, 2, 3] and not recorder._step_slots
    assert [row["global_step"] for row in rows] == [0, 1, 2, 3]
    query = glue.lowrank_conditional_query_flops(
        active=4, dormant=6, rank=2, request_mean=True, projection_ridge=True,
        rescue_arithmetic_flops=0, psd_jitter_used_last=0.0)
    observation = glue.lowrank_observation_projection_flops(
        active=4, dimension=10, rank=2, retained_rank=2, projection_count=1,
        rank_truncation_step_count=1, diagonal_projection_counts=(0,))
    assert all(row["operation_flops"]["glue_estimator_query"] == query for row in rows)
    step2 = None if projection_missing or truncation_missing else observation
    assert [row["operation_flops"].get("glue_estimator_observe") for row in rows] == [
        observation, None, step2, observation]
    errors = [error for error in recorder._flop_measurement_errors
              if error["field"] == "glue_estimator_observe"]
    assert [error["global_step"] for error in errors] == ([1, 2] if step2 is None else [1])
    reason = ("projection_count" if damage.startswith("projection") else
              "rank_truncation_count" if damage.startswith("truncation") else
              "snapshots or slot" if damage == "observe_absent" else
              "factor width" if damage == "factor_absent" else "signed_core_input_width")
    assert reason in errors[0]["message"]
    if step2 is None:
        assert "baseline" in errors[1]["message"]


def test_glue_lowrank_deferred_non_glue_missing_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a non-GLUE provider's factual unknown row when its receipt is missing."""
    recorder = _host_deferred_recorder(1)
    owner = _host_retry_owner(2, observation_width=3, retries=0, updates=0, arithmetic=0)
    _capture_then_complete(recorder, 0, owner)
    recorder._lre_observe_i64_snapshots = None
    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: True),
                              estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal")))
    model = SimpleNamespace(linear=torch.nn.Linear(1, 2))
    unit_ids = ("linear_row:0", "linear_row:1")
    assert mnist._linear_active_rows(geometry=None, selection=None, row_width=2, output_width=2,
                                     dense=True, unit_ids=unit_ids, coordinate_count=4) == 2
    calls: list[int] = []

    def provider(**kwargs: Any) -> Any:
        """Forward to the actual MNIST provider and retain its normal error."""
        calls.append(kwargs["step"])
        return mnist._linear_image_flop_provider(
            config=config, model=model, coordinate_count=4,
            unit_ids=unit_ids, **kwargs)

    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        estimate=None, step_flops_provider=provider,
    )]
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    recorder._flush_completed_prefix(1, synchronize=False)
    assert calls == [0]
    assert recorder._calculated_flop_rows[0]["operation_flops"] == {}
    assert recorder._calculated_flop_rows[0]["step_flops"] is None
    assert any(error["code"] == "missing_lowrank_flop_facts" and error["global_step"] == 0
               for error in recorder._flop_measurement_errors)


def test_glue_lowrank_deferred_transfer_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not convert an unexpected snapshot transfer failure into a FLOP error."""
    recorder = _host_deferred_recorder(1)
    owner = _host_retry_owner(2, observation_width=3, retries=0, updates=0, arithmetic=0)
    _capture_then_complete(recorder, 0, owner)
    recorder._deferred_calculated_step_flops = []
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    reached: list[str] = []

    def failed_transfer(value: Any, name: str) -> int:
        """Represent a failed host transfer at the actual materialisation boundary."""
        reached.append(name)
        raise RuntimeError("snapshot transfer sentinel")

    monkeypatch.setattr(recorder, "_selector_count_to_int", failed_transfer)
    with pytest.raises(RuntimeError, match="^snapshot transfer sentinel$"):
        recorder._flush_completed_prefix(1, synchronize=False)
    assert reached == ["lre_signed_core_input_width_snapshot"]
    assert recorder._last_flushed_completed_step == 0 and recorder._step_slots == {0: 0}
    assert recorder._flop_measurement_errors == []


@pytest.mark.parametrize("route", ["immediate", "deferred"])
@pytest.mark.parametrize("kind", ["full", "peft"])
@pytest.mark.parametrize(("estimator", "receipt"), [
    ("zero", "complete"), ("lowrank_diagonal", "complete"),
    ("lowrank_diagonal", "query"), ("lowrank_diagonal", "observation"),
    ("lowrank_diagonal", "both"),
])
def test_glue_cat_partial_evidence_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               route: str, kind: str, estimator: str, receipt: str) -> None:
    """Publish the real GLUE provider with a simulated CAT receipt on a CPU transaction."""
    original = fixture._Transaction

    class NoAccounting(original):
        """Run the same CPU transaction without a calculated FLOP row."""

        def step_flops(self, *, step: int, selection: Any, **kwargs: Any) -> None:
            self.calls.append((step, selection))
            return None

    monkeypatch.setattr(fixture, "_Transaction", NoAccounting)
    control, before = fixture._transaction(tmp_path / "control", route, "complete")

    class GLUETransaction(original):
        """Keep the real CPU transaction and replace only its accounting provider."""

        def step_flops(self, *, step: int, selection: Any, **kwargs: Any) -> Any:
            self.calls.append((step, selection))
            config, runtime, simulated, estimate = _case(kind, estimator, route == "immediate" and receipt == "complete")
            selection = simulated
            if route == "deferred" and receipt == "complete":
                dimension = 20 if kind == "peft" else 10
                selection.diagnostics.active_count_device = 2
                selection.diagnostics.dormant_count_device = dimension - 2
            if receipt in {"query", "both"}:
                selection.diagnostics.lre_query_facts = None
                estimate.lre_query_facts = None
            if receipt in {"observation", "both"}:
                selection.diagnostics.retained_rank = None
                estimate.retained_rank = None
            dimension = 20 if kind == "peft" else 10
            return glue._glue_flop_provider(
                config=config, coordinate_count=dimension, trainable_count=dimension, component_ids=(),
                peft=kind == "peft", step=step, examples=kwargs["examples"], runtime=runtime,
                selection=selection, estimate=estimate,
                    planned_optimizer_steps=kwargs.get("planned_optimizer_steps"),
                flop_facts={"coupled_active_coordinates": 0, "coupled_dormant_coordinates": 0,
                            "decoupled_coordinates": 4, "physical_norm_flops": 19,
                            "dormant_clip_scale_non_unit": False},
            )

    monkeypatch.setattr(fixture, "_Transaction", GLUETransaction)
    root = tmp_path / "result"
    actual, facts = fixture._transaction(root, route, "complete")
    assert fixture._same(control.observations, actual.observations)
    assert fixture._same(before["rng"], facts["rng"])
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert outputs.load_ordinary_status(root).state == "completed"
    complete_ledger = receipt == "complete"
    assert (summary["flops"]["training_flops"] is not None) == complete_ledger
    assert all((row["step_flops"] is not None) == complete_ledger
               and row["section_flops"]["forward"] > 0 for row in rows)
    assert all(row["section_flops"]["loss"] == glue.cross_entropy_forward_flops(1, 2) for row in rows)
    assert all(row["physical_norm_flops"] == 19 for row in rows)
    active = (20 if kind == "peft" else 10) if route == "immediate" and receipt == "complete" else (
        2 if route == "deferred" and receipt == "complete" else 4
    )
    dimension = 20 if kind == "peft" else 10
    schedule_config = _case(
        kind, estimator, route == "immediate" and receipt == "complete"
    )[0]
    expected_forward = glue._bert_forward_flops(batch=1, peft=kind == "peft")
    expected_forward -= glue.BERT_LAYER_COUNT * glue.gelu_forward_flops(
        glue.BERT_SEQUENCE_LENGTH * glue.BERT_FFN_WIDTH)
    expected_optimiser = glue.optimiser_section_flops(
        active_coordinates=active, dormant_coordinates=dimension - active,
        dormant_semantics="none" if active == dimension else (
            "logical_zero" if estimator == "zero" else "estimated"),
        update_rule="adamw", adam_group_count=2, decoupled_decay_coordinates=4,
        decoupled_decay_group_count=1, logical_norm_coordinates=dimension,
        materialised_norm_value_coordinates=(active if estimator == "zero" else dimension),
        zero_dormant_no_decay_coordinates=(dimension - active if estimator == "zero" else 0),
        value_scale_coordinates=(active if estimator == "zero" else dimension),
        conditional_variance_scale_coordinates=0,
    )
    expected_operations = {
        "glue_forward_non_gelu": (expected_forward, "forward"),
        "glue_loss": (glue.cross_entropy_forward_flops(1, 2), "loss"),
        "glue_optimiser_prepare": (expected_optimiser["optimizer_state"], "optimizer_state"),
        "glue_apply_update": (expected_optimiser["apply_update"], "apply_update"),
    }
    for row in rows:
        for name, (value, section) in expected_operations.items():
            expected_value = value
            if name == "glue_optimiser_prepare":
                expected_value += glue._glue_schedule_flops(
                    schedule_config,
                    step=row["global_step"],
                    planned_steps=max(
                        row["global_step"] + 1,
                        int(schedule_config.training.max_steps or 0),
                    ),
                )
            assert row["operation_flops"][name] == expected_value
            assert row["operation_sections"][name] == section
    errors = summary["checks"]["flops"]["errors"]
    for row in rows:
        for name, section, absent in (
            ("glue_estimator_query", "estimate_dormant", receipt in {"query", "both"}),
            ("glue_estimator_observe", "observe_active", receipt in {"observation", "both"}),
        ):
            if absent:
                assert name not in row["operation_flops"] and row["section_flops"][section] is None
                assert any(error["global_step"] == row["global_step"] and error["field"] == name
                           and section in error["message"] for error in errors)
            else:
                assert name in row["operation_flops"] and row["operation_sections"][name] == section
                if estimator == "zero":
                    value = 0
                elif name == "glue_estimator_query":
                    value = glue.lowrank_conditional_query_flops(
                        active=active, dormant=dimension - active, rank=8 if kind == "peft" else 2,
                        request_mean=True, projection_ridge=True, rescue_arithmetic_flops=0,
                        psd_jitter_used_last=0.0)
                else:
                    value = glue.lowrank_observation_projection_flops(
                        active=active, dimension=dimension, rank=8 if kind == "peft" else 2,
                        retained_rank=2, projection_count=1, rank_truncation_step_count=0,
                        diagonal_projection_counts=(0,))
                assert row["operation_flops"][name] == value
    assert not {(row["global_step"], row["field"]) for row in errors if row["code"] == "missing_flop_component"} & {
        (step, name) for step in range(3) for name in (
            "glue_exact_gelu_forward", "glue_selected_gradient", "glue_peft_frozen_backbone_adjoint")}
    assert outputs.verify_ordinary_reusable_or_block(
        root, expected_digest=facts["digest"], expected_execution_identity=facts["identity"],
        required_artifacts=facts["required"],
    ) == root
    if route == "deferred" and kind == "full" and estimator == "lowrank_diagonal" and receipt == "complete":
        original_files = {name: (root / name).read_bytes() for name in outputs._actual_relative_files(root)}
        reuse_args = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
                      "required_artifacts": facts["required"]}
        for damage in ("one", "all"):
            clone = tmp_path / f"removed_{damage}"
            clone.mkdir()
            for name, data in original_files.items():
                path = clone / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            changed = copy.deepcopy(summary)
            saved_errors = changed["checks"]["flops"]["errors"]
            matching = [index for index, error in enumerate(saved_errors)
                        if error["global_step"] == 0 and error["code"] == "missing_flop_component"]
            if not matching:
                continue
            removed = matching[:1] if damage == "one" else matching
            changed["checks"]["flops"]["errors"] = [error for index, error in enumerate(saved_errors)
                                                   if index not in removed]
            outputs.write_json_atomic(clone / "summary.json", changed)
            with pytest.raises(outputs.ExistingResultError, match="FLOP"):
                outputs.verify_ordinary_reusable_or_block(clone, **reuse_args)
        assert original_files == {name: (root / name).read_bytes() for name in original_files}
