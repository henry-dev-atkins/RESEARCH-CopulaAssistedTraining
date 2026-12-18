"""Canonical training transaction and timing-product tests."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence
from uuid import uuid4

import pytest
import torch

from cat.flops import StepFlops
import experiments.measurements as measurements_module
import experiments.training as training
from experiments.measurements import UnifiedMeasurements
from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8
from experiments.outputs import OrdinaryTerminalMetadata, initial_ordinary_status
from experiments.workloads import scientific_snapshot_writer
from experiments.outputs import _runtime_estimator_state
from tests.experiments.test_outputs import host_only_gate
from experiments.training import (
    CANONICAL_SECTION_IDS,
    DenseTrainingStep,
    _record_checkpoint_metric_rows,
    _run_step_transaction,
    resolve_training_step,
    run_training,
    _StepResult,
)

EXPECTED_SECTIONS = (
    "data_to_device",
    "select_active",
    "forward",
    "loss",
    "exact_values",
    "prepare_exact_values",
    "estimate_dormant",
    "optimizer_state",
    "apply_update",
    "observe_active",
)


def test_training_calls_the_public_cat_step_boundary() -> None:
    """Training delegates the complete transaction through the public CAT step."""

    source = inspect.getsource(training.CATTrainingStep.step)
    assert "self.cat_step.step" in source
    assert "torch.ops" not in source
    assert "_prepare_batch_fn" not in source


def test_training_does_not_import_private_output_helpers() -> None:
    """Training keeps output publication behind its public owner boundary."""

    source = inspect.getsource(training)
    assert "_write_snapshot" not in source
    assert "_private_output" not in source


@pytest.fixture
def repository_root() -> Path:
    """Return the checkout root without loading shared CUDA collection hooks."""

    return Path(__file__).resolve().parents[2]


def test_scientific_snapshots_are_evaluation_evidence_not_restart_state() -> None:
    source = inspect.getsource(scientific_snapshot_writer)
    assert "write_scientific_snapshot" in source
    assert "evaluation_role=" in source
    assert "load_state_dict" not in source
    assert "resume" not in source.lower()
    assert "optimizer_state" not in source
    assert "dataloader" not in source.lower()
    assert "rng" not in source.lower()
    assert "restart" not in source.lower()


def test_random_selector_without_variance_outputs_does_not_stage_energy_row() -> None:
    """Random CAT routes do not create deferred variance rows with null sources."""

    staged: list[object] = []
    runtime = SimpleNamespace(
        selected_mean_energy_fraction_applicable_device=None,
        selected_mean_energy_fraction_device=None,
        estimator=SimpleNamespace(variance_score_available=True),
    )
    runtime._selected_energy_telemetry = lambda: (
        runtime.selected_mean_energy_fraction_applicable_device,
        runtime.selected_mean_energy_fraction_device,
        runtime._estimator,
        None,
        None,
    )
    recorder = SimpleNamespace(stage_diagnostic_metric_row=lambda row, **kwargs: staged.append(row))

    training._record_selected_energy_metric_row(
        recorder=recorder,
        runtime=runtime,
        step=0,
        selection=SimpleNamespace(diagnostics=None),
    )

    assert staged == []


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("missing", ("selection", "diagnostics", "random", "complete_max", "complete_min"))
def test_missing_selector_activity_does_not_stage_energy_row(missing: str) -> None:
    """Require variance evidence for applicable selectors and retain its device handles."""
    staged: list[tuple[object, dict[str, object]]] = []
    selector_name = "random" if missing == "random" else "min_var" if missing == "complete_min" else "max_var"
    count = torch.tensor(1, dtype=torch.int64)
    requested = torch.tensor(10.0, dtype=torch.float64)
    selected = torch.tensor(3.0, dtype=torch.float64)
    runtime = SimpleNamespace(
        selected_mean_energy_fraction_applicable_device=torch.tensor(True),
        selected_mean_energy_fraction_device=torch.tensor(0.3),
        selector=SimpleNamespace(selector_name=selector_name, fatal_selector_status=torch.tensor(0)),
        estimator=SimpleNamespace(variance_score_available=missing != "random",
                                  options=SimpleNamespace(name="lowrank_diagonal"),
                                  pre_observation_state_digest_device=torch.tensor(0),
                                  fatal_estimator_status=torch.tensor(0)),
    )
    runtime._selected_energy_telemetry = lambda: (
        runtime.selected_mean_energy_fraction_applicable_device,
        runtime.selected_mean_energy_fraction_device,
        runtime._estimator,
        runtime._selector,
        None,
    )
    recorder = SimpleNamespace(stage_diagnostic_metric_row=lambda row, **kwargs: staged.append((row, kwargs)))
    diagnostics = SimpleNamespace(active_count_device=count, requested_variance_mass_device=requested,
                                  selected_variance_mass_device=selected)
    selection = None if missing == "selection" else SimpleNamespace(
        active_indices=torch.tensor([0]), diagnostics=None if missing == "diagnostics" else diagnostics)
    if missing in {"selection", "diagnostics"}:
        with pytest.raises(RuntimeError, match="requires selector variance diagnostics"):
            training._record_selected_energy_metric_row(recorder=recorder, runtime=runtime, step=0, selection=selection)
        assert staged == []
    else:
        training._record_selected_energy_metric_row(recorder=recorder, runtime=runtime, step=0, selection=selection)
        if missing == "random":
            assert staged == []
        else:
            assert len(staged) == 1
            row, facts = staged[0]
            assert row["variance_mass_applicability"] == "deferred"
            assert row["variance_source_estimator"] == "lowrank_diagonal"
            assert facts["variance_requested_device"] is requested
            assert facts["variance_selected_device"] is selected
            assert facts["active_count"] is count


def test_scientific_snapshot_writer_records_current_and_next_schedule_rates(tmp_path: Path) -> None:
    """Snapshot completion metadata records the shared schedule rates at its prefix."""

    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/reference_condition/experiment.toml"
    )
    writer = scientific_snapshot_writer(
        config=config,
        model=torch.nn.Linear(2, 1),
        planned_optimizer_steps=3,
    )

    entry = writer(
        result_dir=tmp_path,
        global_step=1,
        epoch="epoch_1",
        resolved_toml_sha256="d" * 64,
        cumulative_training_wall_time_seconds=1.0,
    )

    assert entry["learning_rate_current"] == 1.0
    assert entry["learning_rate_next"] == 1.0
    snapshot = torch.load(tmp_path / entry["path"], map_location="cpu", weights_only=False)
    assert snapshot["schedule_metadata"] == {
        "learning_rate_current": 1.0, "learning_rate_next": 1.0,
    }
    assert hashlib.sha256((tmp_path / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]

    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_snapshot_completion(
        entry, completed_global_step=1, checkpoint_id="epoch_1",
        cumulative_training_wall_time_seconds=1.0,
        checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None,
    )

    final_entry = writer(
        result_dir=tmp_path,
        global_step=3,
        epoch="epoch_3",
        resolved_toml_sha256="d" * 64,
        cumulative_training_wall_time_seconds=2.0,
    )
    assert final_entry["learning_rate_current"] == 1.0
    assert final_entry["learning_rate_next"] is None
    final_snapshot = torch.load(tmp_path / final_entry["path"], map_location="cpu", weights_only=False)
    assert final_snapshot["schedule_metadata"] == {
        "learning_rate_current": 1.0, "learning_rate_next": None,
    }


def test_scientific_snapshot_writer_preserves_public_estimator_snapshot_state(tmp_path: Path) -> None:
    """CAT checkpoints retain the public estimator snapshot and its digest."""

    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/reference_condition/experiment.toml"
    )
    runtime = SimpleNamespace(
        estimator=SimpleNamespace(snapshot_state=lambda: {"observation_count": 3})
    )
    assert _runtime_estimator_state(runtime) == {"observation_count": 3}
    writer = scientific_snapshot_writer(
        config=config,
        model=torch.nn.Linear(2, 1),
        runtime_getter=lambda: runtime,
        planned_optimizer_steps=1,
    )

    entry = writer(
        result_dir=tmp_path,
        global_step=1,
        epoch="epoch_1",
        resolved_toml_sha256="d" * 64,
        cumulative_training_wall_time_seconds=1.0,
    )

    assert entry["estimator_state_sha256"]
    payload = torch.load(tmp_path / entry["path"], map_location="cpu", weights_only=False)
    assert payload["estimator_state"] == {"observation_count": 3}


def test_host_heavy_tail_snapshot_writer_preserves_state_and_identity(tmp_path: Path) -> None:
    """Heavy-tail snapshots retain scientific state and distinct prefix identities."""

    config = load_and_validate_config(
        "configs/paper-suite/synthetic_heavy_tail_copula/baseline_full_exact/seed0/experiment.toml"
    )
    model = torch.nn.Linear(2, 1)
    runtime = SimpleNamespace(estimator=SimpleNamespace(snapshot_state=lambda: {"observation_count": 3}))
    writer = scientific_snapshot_writer(
        config=config, model=model, runtime_getter=lambda: runtime,
        planned_optimizer_steps=2, name_prefix="evaluation", evaluation_role_prefix="evaluation",
    )
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    first = writer(result_dir=tmp_path, global_step=1, epoch="step_1",
                   resolved_toml_sha256="d" * 64, cumulative_training_wall_time_seconds=1.0)
    recorder.record_snapshot_completion(
        first, completed_global_step=1, checkpoint_id="step_1",
        cumulative_training_wall_time_seconds=1.0,
        checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None,
    )
    second = writer(result_dir=tmp_path, global_step=2, epoch="step_2",
                    resolved_toml_sha256="d" * 64, cumulative_training_wall_time_seconds=2.0)
    payload = torch.load(tmp_path / second["path"], map_location="cpu", weights_only=False)
    assert payload["estimator_state"] == {"observation_count": 3}
    torch.testing.assert_close(payload["model_state"]["weight"], model.weight)
    assert not {"optimizer_state", "dataloader", "rng_state", "resume_state"} & payload.keys()
    assert first["path"] != second["path"]
    assert first["sha256"] and second["sha256"]
    index = json.loads((tmp_path / "snapshots/index.json").read_text(encoding="utf-8"))
    assert [(row["step"], row["path"], row["sha256"]) for row in index["snapshots"]] == [
        (1, first["path"], first["sha256"]), (2, second["path"], second["sha256"]),
    ]
    with pytest.raises(ValueError, match="duplicate snapshot"):
        writer(result_dir=tmp_path, global_step=2, epoch="step_2",
               resolved_toml_sha256="d" * 64, cumulative_training_wall_time_seconds=2.0)


def test_host_heavy_tail_snapshot_training_prefixes(tmp_path: Path) -> None:
    """Intermediate and final snapshots contain the state of their confirmed prefix."""

    config = load_and_validate_config(
        "configs/paper-suite/synthetic_heavy_tail_copula/baseline_full_exact/seed0/experiment.toml"
    )
    root = tmp_path / "result"
    root.mkdir()
    (root / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    workload = _Workload(planned_steps=2)
    workload.model = torch.nn.Linear(1, 1, bias=False)
    workload.model.weight.data.zero_()

    def apply_update(selection: object, exact_active: object, estimate: object, *, step: int) -> _StepResult:
        with torch.no_grad():
            workload.model.weight.add_(1)
        return _StepResult(successful_commit=True)

    workload.apply_update = apply_update
    writer = scientific_snapshot_writer(config=config, model=workload.model, planned_optimizer_steps=2)
    run_training(
        workload=workload, batches=[10, 20], recorder=_recorder(root, event_capacity=1),
        terminal_metadata=_terminal_metadata(), planned_steps=2,
        snapshot_after_steps={1: "step_1", 2: "step_2"}, snapshot_writer=writer,
    )
    rows = json.loads((root / "snapshots/index.json").read_text(encoding="utf-8"))["snapshots"]
    assert [row["step"] for row in rows] == [1, 2]
    for step, row in enumerate(rows, start=1):
        payload = torch.load(root / row["path"], map_location="cpu", weights_only=False)
        assert payload["step"] == step
        assert payload["model_state"]["weight"].item() == step


def test_host_heavy_tail_snapshot_real_final_status(tmp_path: Path) -> None:
    """The actual recorder and writer agree with runner validation at step 256."""

    from experiments.runner import _validate_heavy_tail_snapshot_index

    config = load_and_validate_config(
        "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/snapshot_baseline/experiment.toml"
    )
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    root = tmp_path / "result"
    _heavy_tail_host_result(root, config=config, planned_steps=256, resolved_bytes=resolved, digest=digest)
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == 255
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(row["source_config"] == config.source_config.as_posix() for row in rows)
    _validate_heavy_tail_snapshot_index(root, planned_steps=256, resolved_digest=digest, config=config)


def _heavy_tail_host_result(root: Path, *, config: object, planned_steps: int, resolved_bytes: bytes,
                            digest: str) -> None:
    """Run actual host training, snapshot writing and ordinary finalisation."""

    root.mkdir(parents=True, exist_ok=True)
    (root / "resolved.toml").write_bytes(resolved_bytes)
    workload = _Workload(planned_steps=planned_steps)
    workload.model = torch.nn.Linear(1, 1, bias=False)
    writer = scientific_snapshot_writer(config=config, model=workload.model, planned_optimizer_steps=planned_steps,
                                        name_prefix="evaluation", evaluation_role_prefix="evaluation")
    metadata = _terminal_metadata()
    metadata = OrdinaryTerminalMetadata(status=metadata.status, seed=metadata.seed, device=metadata.device,
                                        provenance={**metadata.provenance, "resolved_toml_sha256": digest,
                                                    "source_config": Path(config.source_config).as_posix()})
    run_training(workload=workload, batches=range(planned_steps), recorder=_recorder(root, event_capacity=planned_steps),
                 terminal_metadata=metadata, planned_steps=planned_steps,
                 snapshot_after_steps={step: f"step_{step}" for step in range(256, planned_steps + 1, 256)},
                 snapshot_writer=writer)


def test_measurements_keep_the_factual_single_current_stream_scope() -> None:
    source = inspect.getsource(UnifiedMeasurements)
    backend = inspect.getsource(UnifiedMeasurements._ensure_event_backend)
    assert "torch.cuda.Stream" not in source
    assert "new_stream" not in source
    assert "torch.cuda.current_stream().synchronize()" in backend


def test_canonical_step_transaction_has_no_forbidden_host_or_stream_operations() -> None:
    source = inspect.getsource(training._run_step_transaction)
    for token in (
        "torch.cuda.synchronize()",
        "Event.synchronize()",
        "Event.elapsed_time()",
        ".item()",
        ".tolist()",
        ".cpu()",
        "bool(tensor)",
    ):
        assert token not in source

ESTIMATOR_TIMING_KEYS = {
    "estimate_gpu_ms_count",
    "estimate_gpu_ms_total",
    "estimate_gpu_ms_median",
    "estimate_gpu_ms_q05",
    "estimate_gpu_ms_q25",
    "estimate_gpu_ms_q75",
    "estimate_gpu_ms_q95",
    "estimate_gpu_ms_min",
    "estimate_gpu_ms_max",
    "observe_gpu_ms_count",
    "observe_gpu_ms_total",
    "observe_gpu_ms_median",
    "observe_gpu_ms_q05",
    "observe_gpu_ms_q25",
    "observe_gpu_ms_q75",
    "observe_gpu_ms_q95",
    "observe_gpu_ms_min",
    "observe_gpu_ms_max",
}


class _Workload:
    dropout_modules: tuple[object, ...] = ()
    cat_step_for_batch = None

    def __init__(self, *, planned_steps: int, fail_step: int | None = None) -> None:
        self.train_loader = range(planned_steps)
        self.snapshot_after_steps: dict[int, str] = {}
        self.snapshot_writer = None
        self.metadata = {}
        self.model = SimpleNamespace(
            parameters=lambda: iter((torch.nn.Parameter(torch.ones(1)),)),
        )
        self.fail_step = fail_step
        self.evaluator = lambda: {"validation_accuracy": 0.75, "validation_cross_entropy": 0.25}
        self.additional_artifacts = ()
        self.evaluate_after_training_range = lambda **_kwargs: {}

    def data_to_device(self, batch, *, step: int):
        return {"value": batch, "step": step}

    def forward(self, selection, batch, *, step: int):
        assert selection is None
        return batch["value"] + step

    def loss(self, prediction, batch, *, step: int):
        if self.fail_step == step:
            raise RuntimeError("intentional loss failure")
        return torch.as_tensor(prediction - batch["value"], dtype=torch.float32)

    def acquire_exact(self, selection, loss, *, step: int):
        assert selection is None
        return {"loss": loss, "step": step}

    def prepare_optimizer_state(self, selection, exact_active, estimate, *, step: int) -> None:
        assert selection is None
        assert estimate is None

    def apply_update(self, selection, exact_active, estimate, *, step: int) -> _StepResult:
        assert selection is None
        assert estimate is None
        return _StepResult(successful_commit=True)

    def record_completed_cat_step(self, *, step: int, recorder: object) -> None:
        del step, recorder


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _work_dir(repository_root: Path, name: str) -> Path:
    path = repository_root / "temp" / "tests" / f"{name}_{uuid4().hex}"
    path.mkdir(parents=True)
    (path / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    return path


def _public_model(total_coordinates: int) -> SimpleNamespace:
    """Return a model exposing the public trainable-parameter interface."""

    return SimpleNamespace(
        parameters=lambda: iter((torch.nn.Parameter(torch.ones(total_coordinates)),)),
    )


def test_training_progress_sink_reports_only_successful_transaction_prefix(tmp_path: Path) -> None:
    """Publish host progress after each committed transaction."""
    progress: list[int] = []
    workload = _Workload(planned_steps=2)
    recorder = _recorder(tmp_path, event_capacity=2)

    run_training(
        workload=workload,
        batches=workload.train_loader,
        recorder=recorder,
        terminal_metadata=_terminal_metadata(),
        planned_steps=2,
        progress_sink=progress.append,
    )

    assert progress == [1, 2]


def test_cat_post_step_evidence_precedes_bounded_work_flush() -> None:
    """CAT evidence must use the step slot before completed-work flushing can release it."""
    source = inspect.getsource(run_training)

    language_activity = source.index("recorder.record_language_activity(")
    completed_cat_step = source.index("recorder.record_completed_cat_step(")
    completed_work = source.index("recorder.record_completed_work(step=step")

    assert language_activity < completed_work
    assert completed_cat_step < completed_work


def test_cat_post_step_evidence_retains_runtime_for_deferred_telemetry() -> None:
    """Deferred CAT FLOP publication must retain the runtime needed for estimator facts."""
    source = inspect.getsource(run_training)
    call = source.split("recorder.record_completed_cat_step(", 1)[1].split(")", 1)[0]
    assert "runtime=resolved_step.cat_step" in call


def test_training_progress_sink_excludes_failed_transaction(tmp_path: Path) -> None:
    """Do not publish a progress prefix for a failed transaction."""
    progress: list[int] = []
    workload = _Workload(planned_steps=2, fail_step=1)
    recorder = _recorder(tmp_path, event_capacity=2)

    with pytest.raises(RuntimeError, match="intentional loss failure"):
        run_training(
            workload=workload,
            batches=workload.train_loader,
            recorder=recorder,
            planned_steps=2,
            progress_sink=progress.append,
        )

    assert progress == [1]


def test_apply_update_rejects_missing_completed_result() -> None:
    workload = SimpleNamespace(
        apply_update=lambda _selection, _exact_active, _estimate, *, step: None,
    )
    resolved = DenseTrainingStep(config=None, workload=workload, runtime=None, optimiser=None)
    state = SimpleNamespace(selection=None, exact_active=object(), estimate=None, step=0)

    with pytest.raises(RuntimeError, match="must return its completed operation result"):
        resolved.apply_update(state)


class _Event:
    def record(self) -> None:
        return None


class _OrderedEvent:
    counter = 0

    def __init__(self) -> None:
        self.index = _OrderedEvent.counter
        _OrderedEvent.counter += 1

    def record(self) -> None:
        return None


def _recorder(root: Path, *, event_capacity: int, **kwargs: object) -> UnifiedMeasurements:
    kwargs.setdefault(
        "workload",
        SimpleNamespace(model=_public_model(1)),
    )
    return UnifiedMeasurements(
        root,
        event_capacity=event_capacity,
        event_factory=_Event,
        synchronizer=lambda: None,
        elapsed_ms=lambda _start, _end: 1.0,
        **kwargs,
    )


def _terminal_metadata() -> OrdinaryTerminalMetadata:
    digest = "a" * 64
    return OrdinaryTerminalMetadata(
        status=initial_ordinary_status(
        ),
        seed=0,
        device="cuda",
        provenance={
            "format_version": "cat_provenance_v1",
            "resolved_toml_sha256": digest,
            "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
            "execution_identity": {"test": "training_sections"},
        },
    )


def _step_flops(value: int) -> StepFlops:
    """Return one complete canonical StepFlops object for recorder tests."""

    sections = {section: 0 for section in CANONICAL_SECTION_IDS}
    sections["forward"] = int(value)
    return StepFlops(
        operation_flops={"test": int(value)},
        operation_sections={"test": "forward"},
        section_flops=sections,
        step_flops=int(value),
        physical_norm_flops=0,
    )


def _flop_provider(values: Sequence[int]) -> object:
    """Return a workload with deterministic per-step calculated FLOPs."""

    def provider(
        *,
        step: int,
        examples: int,
        runtime: object | None,
        selection: object | None = None,
        estimate: object | None = None,
    ) -> StepFlops:
        """Return the configured FLOPs for one completed step."""

        del examples, runtime, selection, estimate
        return _step_flops(values[step])

    return SimpleNamespace(
        model=_public_model(1),
        step_flops=provider,
        record_completed_cat_step=lambda **_kwargs: None,
    )


def _record_completed_step(recorder: UnifiedMeasurements, step: int, *, record_work: bool = True) -> None:
    """Record one successful complete step against the fake event backend."""

    recorder.begin_step(step)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, step)
        recorder.end_section(section, step, outcome="completed")
    recorder.end_step(step, outcome="completed")
    if record_work:
        recorder.record_completed_work(step=step, examples=0, tokens=0)


def test_moe_activity_is_written_to_metrics_for_each_successful_step(
    tmp_path: Path,
) -> None:
    """MoE activity fields are retained in the main metrics stream after final flush."""

    workload = SimpleNamespace(
        metadata={
            "protocol_id": "moe_wikitext2",
            "route_id": "moe_wikitext2__cat",
            "eligible_attention_head_count": 0,
            "eligible_ffn_block_count": 0,
            "eligible_expert_count": 8,
        },
        model=SimpleNamespace(
            parameters=lambda: iter((torch.nn.Parameter(torch.ones(1)),)),
            routing_counts=([3, 3, 0, 0], [3, 3, 0, 0]),
            routing_diagnostics=(),
        ),
    )
    recorder = _recorder(
        tmp_path,
        event_capacity=1,
        workload=workload,
        language_activity_required=True,
    )
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_language_activity(
        workload,
        (torch.zeros((2, 3), dtype=torch.int64), torch.zeros(2, dtype=torch.int64)),
        selection=None,
        global_step=0,
    )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={})

    rows = _jsonl(tmp_path / "metrics.jsonl")
    activity = next(row for row in rows if row.get("row_type") == "step_diagnostic")
    assert activity["global_step"] == 0
    assert {
        "active_expert_block_fraction",
        "active_expert_route_fraction",
        "moe_reroute_fraction",
        "moe_load_cv_pre_reroute",
        "moe_load_cv_post_reroute",
    } <= activity.keys()


@pytest.mark.parametrize("flush_prefix", [False, True])
def test_host_wikitext_activity_preserves_prefix_before_workspace_reuse(tmp_path: Path, flush_prefix: bool) -> None:
    """Language outputs retain each confirmed selection and routing prefix."""

    unit_ids = tuple(f"layer:{layer}:expert:{expert}" for layer in (2, 5) for expert in range(4))
    mask = torch.tensor([1., 1., 0., 0., 1., 1., 0., 0.])
    counts = [torch.tensor([2, 2, 0, 0]), torch.tensor([2, 2, 0, 0])]
    pre = [torch.tensor([[0, 1], [0, 1]]) for _ in range(2)]
    post = [value.clone() for value in pre]
    diagnostics = SimpleNamespace(unit_ids=unit_ids, selected_unit_ids=(), selected_unit_mask_device=mask)
    selection = SimpleNamespace(diagnostics=diagnostics)
    model = SimpleNamespace(parameters=lambda: iter((torch.nn.Parameter(torch.ones(1)),)), routing_counts=counts,
                            routing_diagnostics=tuple({"pre_indices": a, "post_indices": b, "post_counts": c}
                                                      for a, b, c in zip(pre, post, counts, strict=True)))
    workload = SimpleNamespace(metadata={"protocol_id": "moe_wikitext2", "route_id": "moe_wikitext2__cat", "eligible_expert_count": 8}, model=model)
    recorder = _recorder(tmp_path, event_capacity=1 if flush_prefix else 2,
                         workload=workload, language_activity_required=True)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_language_activity(workload, (torch.zeros((1, 2)),), selection=selection, global_step=0)
    if flush_prefix:
        recorder._flush_completed_prefix(1, synchronize=True)
    mask.copy_(torch.tensor([1., 1., 1., 1., 1., 1., 1., 1.]))
    for count in counts:
        count.copy_(torch.tensor([1, 1, 1, 1]))
    for value in post:
        value.copy_(torch.tensor([[2, 3], [2, 3]]))
    _record_completed_step(recorder, 1)
    recorder.record_language_activity(workload, (torch.zeros((1, 2)),), selection=selection, global_step=1)
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={})
    rows = _jsonl(tmp_path / "language_activity/step_activity.jsonl")
    assert [row["active_expert_block_fraction"] for row in rows] == [0.5, 1.0]
    assert [row["moe_reroute_fraction"] for row in rows] == [0.0, 1.0]
    metrics = [row for row in _jsonl(tmp_path / "metrics.jsonl") if row.get("row_type") == "step_diagnostic"]
    assert [row["active_expert_block_fraction"] for row in metrics] == [0.5, 1.0]
    assert [row["moe_reroute_fraction"] for row in metrics] == [0.0, 1.0]
    summary = _json(tmp_path / "language_activity/summary.json")
    assert summary["active_expert_block_fraction"] == 0.75
    assert summary["moe_reroute_fraction"] == 0.5


def test_host_wikitext_activity_failed_suffix_is_discarded(tmp_path: Path) -> None:
    """Failure cleanup keeps confirmed language facts and discards the suffix."""

    model = SimpleNamespace(parameters=lambda: iter((torch.nn.Parameter(torch.ones(1)),)),
                            routing_counts=([2, 2, 0, 0], [2, 2, 0, 0]), routing_diagnostics=None)
    workload = SimpleNamespace(metadata={"protocol_id": "moe_wikitext2", "route_id": "moe_wikitext2__cat", "eligible_expert_count": 8}, model=model)
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload, language_activity_required=True)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_language_activity(workload, (torch.zeros((1, 2)),), selection=None, global_step=0)
    recorder.begin_step(1)
    recorder.record_language_activity(workload, (torch.zeros((1, 2)),), selection=None, global_step=1)
    recorder.end_step(1, outcome="failed")
    recorder.end_trajectory(outcome="failed")
    assert [row["global_step"] for row in recorder._language_activity_rows] == [0]
    assert recorder._language_activity_rows[0]["materialised_activity"]["active_expert_block_fraction"] == 0.5


def test_failed_training_has_no_retry_fallback_or_resume_route() -> None:
    """The training loop propagates one failure and starts only from step zero."""

    source = inspect.getsource(run_training)
    assert "interrupted runs never resume" in source
    assert "retry" not in source.lower()
    assert "fallback" not in source.lower()
    assert "lower_rank" not in source.lower()


def test_unified_measurements_begin_step_returns_its_host_ring_slot(tmp_path: Path) -> None:
    """The ordinary recorder exposes the allocated host slot to CAT step outputs."""

    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.begin_trajectory()
    assert recorder.begin_step(0) == 0


def test_unified_measurements_materializes_temporal_losses_at_a_boundary(
    tmp_path: Path,
) -> None:
    """Temporal-fill loss values are read only after the completed prefix is flushed."""

    recorder = _recorder(tmp_path, event_capacity=2)
    joins: list[str] = []
    recorder.synchronizer = lambda: joins.append("joined")
    recorder.begin_trajectory()
    for step, value in enumerate((1.25, 2.5)):
        recorder.begin_step(step)
        recorder.write_value("train_loss", torch.tensor(value, dtype=torch.float32))
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=0, tokens=0)

    assert recorder.materialize_temporal_losses(0, 2) == [1.25, 2.5]
    assert joins == ["joined"]


def test_final_summary_adds_protocol_gpu_time_to_successful_training_steps(
    tmp_path: Path,
) -> None:
    """The federated GPU-time product sums local successful steps and protocol work."""

    root = _work_dir(tmp_path, "training_gpu_time_accounting")
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms
    _HostEvent.counter = 0
    recorder = UnifiedMeasurements(root, event_capacity=2, workload=SimpleNamespace(model=_public_model(1)),
                                   event_factory=_HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=lambda start, end: _elapsed_ms(start, end) / 14.0)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)
    recorder.end_trajectory(outcome="completed")
    for step in (0, 1):
        boundaries = recorder._boundary_events[recorder._slot_for_step(step)]
    assert _elapsed_ms(boundaries[2], boundaries[3]) == 1.0
    from experiments.metrics.federated_bytes import FederatedByteCounter
    counter = FederatedByteCounter()
    phases = {"replay_models": 0.5, "aggregate_models": 1.0,
              "observe_server": 1.0, "serialize_transfer": 1.0}
    counter.record_protocol_work(round_id=0, completed_steps=2, record_ordinal=2,
                                 payload_bytes=8, replay_message_count=2, wall_time_ms=4.0,
                                 gpu_time_ms=3.5, gpu_time_error=None,
                                 phase_wall_time_ms=phases, phase_gpu_ms=phases)
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={
            "_federated_protocol_work_rows": tuple(counter.protocol_work),
            "_federated_training_step_rows": (
                {"row_type": "training_step", "record_ordinal": 0, "physical_step": 0,
                 "global_step": 0, "client_id": 0, "round_id": 0, "local_step": 0},
                {"row_type": "training_step", "record_ordinal": 1, "physical_step": 1,
                 "global_step": 0, "client_id": 1, "round_id": 0, "local_step": 0},
            ),
        },
    )

    summary = _json(root / "summary.json")
    assert summary["local_training_gpu_time_ms"] == pytest.approx(2.0)
    assert summary["protocol_gpu_time_ms"] == 3.5
    assert summary["training_gpu_time_ms"] == pytest.approx(5.5)
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    for row in _jsonl(root / "steps.jsonl"):
        if row["row_type"] == "training_step":
            if row["step_gpu_ms"] is not None and all(value is not None for value in row["section_gpu_ms"].values()):
                assert row["section_sum_reconciles"]
                assert sum(row["section_gpu_ms"].values()) == pytest.approx(row["step_gpu_ms"])


def _temporal_terminal_metadata() -> OrdinaryTerminalMetadata:
    digest = "b" * 64
    return OrdinaryTerminalMetadata(
        status=initial_ordinary_status(
        ),
        seed=0,
        device="cuda",
        provenance={
            "format_version": "cat_provenance_v1",
            "resolved_toml_sha256": digest,
            "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
            "execution_identity": {"test": "temporal_training_sections"},
        },
    )


def _temporal_config() -> object:
    return type(
        "Config",
        (),
        {
            "diagnostic": {"kind": "linear_mnist_temporal_fill"},
            "training": {"max_steps": 0},
            "cat": {"enabled": False},
        },
    )()


def test_section_ids_are_exact_and_unique() -> None:
    assert CANONICAL_SECTION_IDS == EXPECTED_SECTIONS
    assert len(set(CANONICAL_SECTION_IDS)) == 10


def test_estimator_timing_metrics_have_exact_fields_and_success_counts(
    repository_root: Path,
) -> None:
    """Baseline sections do not count as estimator calls."""

    root = _work_dir(repository_root, "training_sections_estimator_metrics")
    run_training(
        workload=_Workload(planned_steps=2),
        batches=[10, 20],
        recorder=_recorder(root, event_capacity=2),
        terminal_metadata=_terminal_metadata(),
    )
    summary = _json(root / "summary.json")
    metrics = summary["timing_diagnostics"]["estimator"]

    assert set(metrics) == ESTIMATOR_TIMING_KEYS
    assert metrics["estimate_gpu_ms_count"] == 2
    assert metrics["observe_gpu_ms_count"] == 2






def test_training_source_has_no_runtime_abort_hook_dependency() -> None:
    """The ordinary loop never probes non-spec CAT runtime lifecycle hooks."""

    source = inspect.getsource(_run_step_transaction) + inspect.getsource(run_training)

    assert "abort_step" not in source
    assert "_abort_runtime" not in source


def test_training_source_has_no_private_cat_recorder_binding() -> None:
    """CAT recording is bound during public construction, not training iteration."""

    source = inspect.getsource(training)

    assert "_" + "bind_recorder" not in source
    assert "_bind_cat_measurements" not in source


def test_fashion_mnist_builder_accepts_and_forwards_recorder_factory() -> None:
    """Fashion-MNIST keeps the recorder factory on both delegated build routes."""
    import inspect
    from experiments.workloads import fashion_mnist

    signature = inspect.signature(fashion_mnist.build_fashion_mnist_workload)
    assert "recorder_factory" in signature.parameters
    source = inspect.getsource(fashion_mnist.build_fashion_mnist_workload)
    assert source.count("recorder_factory=recorder_factory") == 3


def test_run_step_transaction_has_no_per_step_body_creation() -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(_run_step_transaction)))
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    nested_functions = [
        node.name
        for statement in function.body
        for node in ast.walk(statement)
        if isinstance(node, ast.FunctionDef)
    ]
    assert [node for node in ast.walk(function) if isinstance(node, ast.Lambda)] == []
    assert nested_functions == []


def test_resolved_training_step_has_no_callback_or_lambda_lifecycle() -> None:
    """The resolved training bundle contains direct step operations only."""

    import experiments.training as training
    from experiments.workloads import Workload

    dense = training.resolve_training_step(None, _Workload(planned_steps=1), None, None)
    assert type(dense) is training.DenseTrainingStep
    fields = set(training.DenseTrainingStep.__dataclass_fields__)
    assert fields == {"config", "workload", "runtime", "optimiser"}
    assert set(training.CATTrainingStep.__dataclass_fields__) == {
        "config",
        "workload",
        "cat_step",
        "optimiser",
        "recorder",
    }
    source = inspect.getsource(training.resolve_training_step)
    run_training_source = inspect.getsource(training.run_training)
    bundle_source = inspect.getsource(Workload)
    forbidden = (
        "after_" + "observe",
        "post_" + "evaluation",
        "checkpoint_" + "boundary",
        "callback",
    )

    assert not [field for field in fields if "callback" in field or "lifecycle" in field]
    assert "lambda" not in source
    assert 'getattr(workload, "evaluate_after_training_range"' not in run_training_source
    assert "workload.evaluate_after_training_range(" in run_training_source
    assert not [term for term in forbidden if term in source]
    assert not [term for term in forbidden if term in bundle_source]


def test_missing_required_workload_operation_fails_at_boundary() -> None:
    """Reject an incomplete workload before the first batch enters training."""

    incomplete = _Workload(planned_steps=1)
    incomplete.data_to_device = None
    with pytest.raises(TypeError, match="data_to_device"):
        resolve_training_step(None, incomplete, None, None)


def test_resolved_training_step_uses_one_cat_boundary_for_closure_and_compute() -> None:
    """A configured CAT object is selected once and remains the measured step boundary."""

    import experiments.training as training

    cat_step = SimpleNamespace(
        options=SimpleNamespace(closure="parameter", compute_level="tensor"),
        step=lambda batch, *, global_step: (batch, global_step),
    )
    resolved = training.resolve_training_step(None, _Workload(planned_steps=1), cat_step, None)

    assert type(resolved) is training.CATTrainingStep
    assert resolved.cat_step is cat_step
    assert resolved.cat_step.options.closure == "parameter"
    assert resolved.cat_step.options.compute_level == "tensor"


def test_training_loop_dispatches_only_to_the_resolved_cat_step_boundary() -> None:
    """The trajectory loop does not redispatch CAT internals per batch."""

    import experiments.training as training

    run_source = inspect.getsource(training.run_training)
    cat_source = inspect.getsource(training.CATTrainingStep.step)
    assert run_source.count("resolve_training_step(") == 1
    assert "estimate_dormant" not in run_source
    assert "select_active" not in run_source
    assert "profiler" not in run_source
    assert cat_source.count("self.cat_step.step(") == 1
    assert "_submitted_evidence" not in inspect.getsource(training.run_training)
    assert "outputs.flop_facts" not in inspect.getsource(training.run_training)
    assert "selector" not in cat_source
    assert "estimator" not in cat_source


def test_measured_training_bodies_do_not_branch_on_runtime() -> None:
    """Dense and CAT choices are resolved before measured section bodies."""

    import experiments.training as training

    for cls in (training.DenseTrainingStep,):
        section_methods = {
            "data_to_device": "data_to_device",
            "select_active": "select_active",
            "forward": "forward",
            "loss": "loss",
            "exact_values": "exact_values",
            "prepare_exact_values": "prepare_exact_values",
            "estimate_dormant": "estimate_dormant",
            "optimizer_state": "optimizer_state",
            "apply_update": "apply_update",
            "observe_active": "observe_active",
        }
        for section in CANONICAL_SECTION_IDS:
            source = inspect.getsource(getattr(cls, section_methods[section]))
            tree = ast.parse(textwrap.dedent(source))
            branches = [
                        node for node in ast.walk(tree)
                        if isinstance(node, (ast.If, ast.IfExp))
                        and "runtime" in ast.unparse(node.test)
                        ]
            assert branches == []


def test_run_training_resolves_training_step_once_before_iteration(monkeypatch: pytest.MonkeyPatch) -> None:
    """A trajectory resolves dense or CAT behaviour once before measured steps."""

    events: list[str] = []
    import experiments.training as training

    workload = _Workload(planned_steps=2)
    resolved_step = resolve_training_step(None, workload, None, None)

    def fake_resolve_training_step(
        config: object,
        workload: object,
        runtime: object | None,
        optimiser: object,
    ) -> object:
        del config, workload, runtime, optimiser
        events.append("resolve")
        return resolved_step

    def fake_run_step_transaction(**kwargs: object) -> dict[str, object]:
        events.append(f"step:{kwargs['step']}")
        assert kwargs["resolved_step"] is resolved_step
        return {"loss": 1.0}

    class Recorder:
        result_dir = Path("temp/tests/training_sections_resolve_once")

        def begin_trajectory(self) -> None:
            events.append("begin_trajectory")

        def end_trajectory(self, outcome: str) -> None:
            events.append(f"end_trajectory:{outcome}")

        def finalize_trace(self) -> None:
            events.append("finalize_trace")

    monkeypatch.setattr(training, "resolve_training_step", fake_resolve_training_step)
    monkeypatch.setattr(training, "_run_step_transaction", fake_run_step_transaction)
    run_training(
        workload=workload,
        batches=[10, 20],
        recorder=Recorder(),
    )

    assert events.count("resolve") == 1
    assert events.index("resolve") < events.index("begin_trajectory")


def test_run_step_transaction_records_calculated_step_flops_once() -> None:
    events: list[str] = []

    class Recorder:
        def begin_step(self, step: int) -> None:
            events.append(f"begin:{step}")

        def begin_section(self, section: str, step: int) -> None:
            del step
            events.append(f"section:{section}")

        def end_section(self, section: str, step: int, outcome: str) -> None:
            del step, outcome
            events.append(f"close:{section}")

        def end_step(self, step: int, outcome: str) -> None:
            del step
            events.append(f"end:{outcome}")

        def record_completed_work(self, **kwargs: object) -> None:
            del kwargs

        def record_calculated_step_flops(self, **kwargs: object) -> None:
            events.append(f"flops:{kwargs['step']}:{kwargs['examples']}")

        def record_language_activity(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

    workload = SimpleNamespace(
        dropout_modules=(),
        data_to_device=lambda batch, step: batch,
        forward=lambda selection, batch, step: events.append("predict") or "prediction",
        loss=lambda prediction, batch, step: events.append("loss") or "loss",
        acquire_exact=lambda selection, loss, step: events.append("acquire") or "exact",
        prepare_optimizer_state=lambda selection, exact, estimate, step: events.append("optimiser"),
        apply_update=lambda selection, exact, estimate, step: (
            events.append("commit") or _StepResult(successful_commit=True)
        ),
    )

    result = _run_step_transaction(
        workload=workload,
        batch=([],),
        step=0,
        recorder=Recorder(),
        resolved_step=resolve_training_step(None, workload, None, None),
    )

    assert result["estimate"] is None
    assert events.index("predict") < events.index("commit")
    assert events.count("flops:0:0") == 1
    assert events.index("flops:0:0") < events.index("close:observe_active")
    sections = [event.removeprefix("section:") for event in events if event.startswith("section:")]
    assert tuple(sections) == CANONICAL_SECTION_IDS


def test_run_step_transaction_writes_applicable_loss_to_public_recorder() -> None:
    recorded: list[tuple[str, torch.Tensor]] = []

    class Recorder:
        def begin_step(self, step: int) -> None:
            del step

        def begin_section(self, section: str, step: int) -> None:
            del section, step

        def end_section(self, section: str, step: int, outcome: str) -> None:
            del section, step, outcome

        def end_step(self, step: int, outcome: str) -> None:
            del step, outcome

        def record_completed_work(self, **kwargs: object) -> None:
            del kwargs

        def write_value(self, field: str, value: torch.Tensor) -> None:
            recorded.append((field, value))

        def record_calculated_step_flops(self, **kwargs: object) -> None:
            del kwargs

        def record_language_activity(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

    workload = SimpleNamespace(
        dropout_modules=(),
        data_to_device=lambda batch, step: batch,
        forward=lambda selection, batch, step: torch.tensor(1.0, requires_grad=True),
        loss=lambda prediction, batch, step: prediction * 3.0,
        acquire_exact=lambda selection, loss, step: None,
        prepare_optimizer_state=lambda selection, exact, estimate, step: None,
        apply_update=lambda selection, exact, estimate, step: _StepResult(successful_commit=True),
    )

    _run_step_transaction(
        workload=workload,
        batch=([],),
        step=0,
        recorder=Recorder(),
        resolved_step=resolve_training_step(None, workload, None, None),
    )

    assert len(recorded) == 1
    assert recorded[0][0] == "train_loss"
    assert recorded[0][1].item() == 3.0
    assert not recorded[0][1].requires_grad


def test_unified_measurements_flushes_staged_loss_with_the_step_row(tmp_path: Path) -> None:
    """The ordinary recorder copies train loss only when its deferred row is flushed."""

    recorder = _recorder(tmp_path, event_capacity=1)
    device = recorder._train_loss_values.device
    workload = SimpleNamespace(
        dropout_modules=(),
        data_to_device=lambda batch, step: batch,
        forward=lambda selection, batch, step: torch.ones((), device=device, requires_grad=True),
        loss=lambda prediction, batch, step: prediction * 3.0,
        acquire_exact=lambda selection, loss, step: None,
        prepare_optimizer_state=lambda selection, exact, estimate, step: None,
        apply_update=lambda selection, exact, estimate, step: _StepResult(successful_commit=True),
    )
    recorder.begin_trajectory()
    _run_step_transaction(
        workload=workload,
        batch=([],),
        step=0,
        recorder=recorder,
        resolved_step=resolve_training_step(None, workload, None, None),
    )
    recorder.end_trajectory(outcome="completed")
    recorder._flush_completed_prefix(1, synchronize=False)

    assert recorder._flushed_step_rows[0]["train_loss"] == 3.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_unified_measurements_rejects_nonfinite_training_loss(tmp_path: Path, value: float) -> None:
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    recorder.begin_step(0)

    recorder.write_value("train_loss", torch.tensor(value, device=recorder._train_loss_values.device))
    with pytest.raises(RuntimeError, match="train_loss must be finite"):
        recorder._store_flushed_step(0)


def test_unified_measurements_records_nonmonotonic_complete_step_costs(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder._record_provider_step_flops(step=0, step_flops=_step_flops(10))
    recorder._record_provider_step_flops(step=1, step_flops=_step_flops(5))

    assert [row["step_flops"] for row in recorder._calculated_flop_rows] == [10, 5]
    assert recorder._training_flops == 15


def test_flush_completed_prefix_materialises_and_releases_only_the_confirmed_prefix(
    tmp_path: Path,
) -> None:
    """Flush at a boundary stores the completed prefix and releases its event slot."""

    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder._flush_completed_prefix(1, synchronize=False)

    assert recorder._last_flushed_completed_step == 1
    assert 0 in recorder._flushed_step_rows
    assert recorder._step_slots == {}


def test_flush_completed_prefix_rejects_pending_or_failed_steps() -> None:
    """The deferred flush cannot publish a prefix containing an unsuccessful step."""

    recorder = _recorder(Path("temp") / "flush_failure_prefix", event_capacity=2)
    recorder._step_outcomes = {0: "completed", 1: "failed"}

    with pytest.raises(RuntimeError, match="incomplete step"):
        recorder._flush_completed_prefix(2, synchronize=False)

    assert recorder._last_flushed_completed_step == 0
    assert recorder._flushed_step_rows == {}


def test_checkpoint_flush_reads_the_bound_execution_report(tmp_path: Path) -> None:
    """Checkpoint evidence uses the implementation-owned confirmed prefix."""

    recorder = _recorder(tmp_path, event_capacity=1)
    reports: list[int] = []
    joins: list[str] = []
    recorder.synchronizer = lambda: joins.append("joined")

    def read_report() -> dict[str, int]:
        assert joins == ["joined"]
        reports.append(1)
        return {"completed_global_step": 1}

    recorder.bind_execution_report(read_report)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_diagnostic_metric_row(
        {"completed_global_step": 1, "cumulative_training_wall_time_seconds_at_checkpoint": 0.1}
    )

    assert reports
    assert recorder._last_flushed_completed_step == 1


def test_checkpoint_flush_rejects_mismatched_execution_prefix(tmp_path: Path) -> None:
    """A joined checkpoint cannot publish beyond the confirmed prefix."""
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {"completed_global_step": 0})
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    with pytest.raises(RuntimeError, match="checkpoint prefix 1 does not match confirmed step 0"):
        recorder.record_diagnostic_metric_row(
            {"completed_global_step": 1, "cumulative_training_wall_time_seconds_at_checkpoint": 0.1}
        )
    assert recorder._last_flushed_completed_step == 0


def test_federated_training_uses_each_live_client_step() -> None:
    """The training loop submits each client's own step and retains physical order."""

    class Recorder:
        config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="federated_cifar10_resnet18"))

        def __init__(self) -> None:
            self.work: list[int] = []

        def begin_trajectory(self) -> None:
            pass

        def end_trajectory(self, *, outcome: str) -> None:
            assert outcome == "completed"

        def record_completed_work(self, *, step: int, examples: int, tokens: int) -> None:
            assert (examples, tokens) == (1, 0)
            self.work.append(step)

        def record_completed_cat_step(self, **kwargs: object) -> None:
            del kwargs

        def record_language_activity(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

    class ClientStep:
        def __init__(self, client: int, recorder: Recorder) -> None:
            self.client = client
            self.recorder = Binding(client, recorder)
            self._recorder = self.recorder
            self.steps: list[int] = []
            self.last_selection = None
            self.last_estimate = None
            self.last_flop_facts = None
            self.options = SimpleNamespace(warmup_steps=0)
            self.estimator = None

        def step(self, batch: Any, *, global_step: int) -> Any:
            assert batch.client_id == self.client
            assert global_step == batch.local_successful_step == len(self.steps)
            self.steps.append(global_step)
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)

        def report(self) -> dict[str, Any]:
            return {"completed_global_step": len(self.steps) - 1, "first_failed_step": -1,
                    "runtime_error": None, "estimator_error": None}

    class Binding:
        def __init__(self, client: int, recorder: Recorder) -> None:
            self.client = client
            self.recorder = recorder
            self.physical: list[int] = []

        def prepare(self, *, physical_step: int, client_id: int, local_step: int) -> None:
            assert client_id == self.client
            assert local_step == len(self.physical)
            self.physical.append(physical_step)

    recorder = Recorder()
    clients = [ClientStep(client, recorder) for client in range(4)]
    batches = [SimpleNamespace(client_id=client, local_successful_step=round_id, round_id=round_id)
               for round_id in range(2) for client in range(4)]
    workload = SimpleNamespace(
        metadata={}, completed_work_counts=lambda batch: (1, 0),
        cat_step_for_batch=lambda batch: clients[batch.client_id],
        cat_recorder_for_batch=lambda batch: clients[batch.client_id].recorder,
        record_completed_cat_step=lambda **_kwargs: None,
    )
    run_training(workload=workload, batches=batches, recorder=recorder,
                 cat_step=clients[0], cat_step_for_batch=workload.cat_step_for_batch,
                 planned_steps=len(batches))
    assert [owner.steps for owner in clients] == [[0, 1]] * 4
    assert [owner.recorder.physical for owner in clients] == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert recorder.work == list(range(8))


def test_training_keeps_enqueue_ordinal_separate_from_confirmed_prefix() -> None:
    """The next-step ordinal drives execution while completion reporting uses a separate confirmed prefix."""

    import experiments.training as training

    source = inspect.getsource(training.run_training)
    assert "resolved_step.step(" in source
    assert "federated=cat_step_for_batch is not None" in source
    assert "completed_steps = step + 1" in source
    assert "execution_report[\"completed_global_step\"] = completed_step + 1" not in source
    assert "bind_report(read_completed_cat_prefix)" not in source
    assert "bind_report(report)" in source


def test_cat_training_step_uses_setup_bound_operations() -> None:
    """CAT batch execution must not discover optional workload operations per step."""

    from experiments.training import CATTrainingStep

    source = inspect.getsource(CATTrainingStep.step)
    assert "getattr(" not in source
    assert "self._prepare_batch" in source
    assert "self._recorder_for_batch" in source


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("abort_fails,close_fails,malformed_notes", [
    (False, False, False), (True, False, False), (False, True, False),
    (True, True, False), (True, True, True),
])
def test_training_preserves_primary_when_trajectory_cleanup_fails(
        monkeypatch: pytest.MonkeyPatch, abort_fails: bool, close_fails: bool,
        malformed_notes: bool,
        ) -> None:
    """A failed trajectory keeps its primary error through both cleanup attempts."""

    events: list[str] = []
    primary = RuntimeError("training failed")
    if malformed_notes:
        primary.__notes__ = "earlier evidence"

    class UnformattableError(RuntimeError):
        def __str__(self) -> str:
            raise RuntimeError("formatting failed")

    class Recorder:
        def begin_trajectory(self) -> None:
            events.append("begin")

        def abort_active_ranges(self) -> None:
            events.append("abort")
            if abort_fails:
                raise UnformattableError()

        def end_trajectory(self, *, outcome: str) -> None:
            events.append(f"end:{outcome}")
            if close_fails:
                raise RuntimeError("close failed")

    def fail_step(**_kwargs: object) -> None:
        raise primary

    monkeypatch.setattr(training, "resolve_training_step", lambda *_args: SimpleNamespace(runtime=None))
    monkeypatch.setattr(training, "_run_step_transaction", fail_step)
    with pytest.raises(RuntimeError) as caught:
        run_training(workload=SimpleNamespace(), batches=[0], recorder=Recorder(), planned_steps=1)
    assert caught.value is primary
    assert events == ["begin", "abort", "end:failed"]
    notes = getattr(primary, "__notes__", [])
    if abort_fails:
        assert any("abort" in note and "formatting failed" in note for note in notes)
    if close_fails:
        assert any("close" in note and "close failed" in note for note in notes)
    if malformed_notes:
        assert "earlier evidence" in notes


def test_training_closes_cat_trajectory_as_failed_when_final_report_is_failed() -> None:
    """A deferred CAT failure must not be finalised as a successful trajectory."""

    events: list[str] = []

    class Recorder:
        def bind_execution_report(self, reader: object) -> None:
            self.reader = reader

        def record_completed_work(self, **kwargs: object) -> None:
            del kwargs

        def record_completed_cat_step(self, **kwargs: object) -> None:
            del kwargs

        def record_language_activity(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def begin_trajectory(self) -> None:
            events.append("begin")

        def end_trajectory(self, outcome: str) -> None:
            events.append(f"end:{outcome}")

    recorder = Recorder()

    class Cat:
        def __init__(self) -> None:
            self.recorder = recorder
            self._recorder = recorder
            self.last_selection = None
            self.last_estimate = None
            self.last_flop_facts = None

        def step(self, batch: object, *, global_step: int) -> SimpleNamespace:
            del batch, global_step
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)

        def report(self) -> dict[str, object]:
            return {
                "completed_global_step": 0,
                "first_failed_step": 1,
                "runtime_error": None,
                "estimator_error": 36,
            }

    workload = _Workload(planned_steps=2)
    with pytest.raises(RuntimeError, match="CAT trajectory failed at step 1"):
        run_training(
            workload=workload,
            batches=(0, 1),
            recorder=recorder,
            cat_step=Cat(),
            planned_steps=2,
        )

    assert events == ["begin", "end:failed"]


def test_training_reports_cat_failure_before_writing_a_later_snapshot() -> None:
    """A deferred CAT failure must stop a later snapshot from hiding its confirmed prefix."""

    events: list[str] = []
    snapshots: list[dict[str, object]] = []

    class Recorder:
        def bind_execution_report(self, reader: object) -> None:
            self.reader = reader

        def record_completed_work(self, **kwargs: object) -> None:
            del kwargs

        def record_completed_cat_step(self, **kwargs: object) -> None:
            del kwargs

        def record_language_activity(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def begin_trajectory(self) -> None:
            events.append("begin")

        def end_trajectory(self, outcome: str) -> None:
            events.append(f"end:{outcome}")

        def snapshot_boundary(self) -> float:
            raise AssertionError("the failed CAT trajectory must not reach snapshot timing")

    recorder = Recorder()

    class Cat:
        def __init__(self) -> None:
            self.recorder = recorder
            self._recorder = recorder
            self.last_selection = None
            self.last_estimate = None
            self.last_flop_facts = None

        def step(self, batch: object, *, global_step: int) -> SimpleNamespace:
            del batch, global_step
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)

        def report(self) -> dict[str, object]:
            return {
                "completed_global_step": 0,
                "first_failed_step": 1,
                "runtime_error": None,
                "estimator_error": 36,
            }

    with pytest.raises(RuntimeError, match="CAT trajectory failed at step 1"):
        run_training(
            workload=_Workload(planned_steps=2),
            batches=(0, 1),
            recorder=recorder,
            cat_step=Cat(),
            terminal_metadata=_terminal_metadata(),
            planned_steps=2,
            snapshot_after_steps={1: "epoch_1"},
            snapshot_writer=lambda **kwargs: snapshots.append(kwargs),
        )

    assert snapshots == []
    assert events == ["begin", "end:failed"]


def test_training_binds_one_implementation_owned_completion_reader_before_start() -> None:
    """Training binds CAT or dense completion reporting before the recorder starts."""

    source = inspect.getsource(training.run_training)

    assert source.count("bind_report(") >= 2
    assert "recorder.begin_trajectory()" in source
    assert source.index("bind_report(") < source.index("recorder.begin_trajectory()")


def test_training_passes_resolved_cat_runtime_to_checkpoint_evidence() -> None:
    """Scheduled checkpoints must read health from the runtime that executed the CAT step."""

    source = inspect.getsource(training.run_training)

    assert "checkpoint_runtime =" in source
    assert source.count("runtime=checkpoint_runtime") == 2


def test_training_module_owns_trajectory_iteration_and_reporting() -> None:
    """The conventional loop and its completion reporting live in training.py."""

    source = inspect.getsource(training.run_training)
    assert "for step, batch in enumerate(batches):" in source
    assert "_record_selected_energy_metric_row(" in source
    assert 'recorder.end_trajectory(outcome="completed")' in source
    assert "workload.evaluate_after_training_range(" in source


def test_failed_checkpoint_boundary_stops_before_the_next_batch_is_acquired(
    repository_root: Path,
) -> None:
    """A failed mandatory boundary retains the completed prefix and requests no later batch."""

    root = _work_dir(repository_root, "training_sections_boundary_failure_before_next_batch")
    recorder = _recorder(root, event_capacity=2)
    acquired: list[int] = []

    def batches():
        for value in (10, 20):
            acquired.append(value)
            yield value

    def failed_boundary() -> float:
        raise RuntimeError("latched step reported at mandatory boundary")

    recorder.snapshot_boundary = failed_boundary  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="latched step"):
        run_training(
            workload=_Workload(planned_steps=2),
            batches=batches(),
            recorder=recorder,
            terminal_metadata=_terminal_metadata(),
            snapshot_after_steps={1: "epoch_1"},
            snapshot_writer=lambda **_kwargs: {},
        )

    assert acquired == [10]


def test_ordinary_summary_uses_only_current_trajectory_rows() -> None:
    """Ordinary timing distributions do not inspect other runs or seed directories."""

    source = inspect.getsource(UnifiedMeasurements.finalize).lower()

    for forbidden in (".glob(", ".rglob(", "cross_run", "across_seed", "other result"):
        assert forbidden not in source
    assert "self._distribution([float(row[\"step_gpu_ms\"]) for row in step_rows])" in source


def test_checkpoint_and_post_range_evaluation_stay_outside_step_timing() -> None:
    """Checkpoint completion is recorded at step boundaries and post-range evaluation follows trajectory closure."""

    source = inspect.getsource(training.run_training)
    loop_start = source.index("        for step, batch in enumerate(batches):")
    loop_end = source.index("    recorder.end_trajectory(outcome=\"completed\")")
    loop_source = source[loop_start:loop_end]
    assert "record_snapshot_completion(" in loop_source
    assert "evaluate_after_training_range" not in loop_source
    assert "evaluate" not in loop_source.lower()
    assert "validation" not in loop_source.lower()
    assert source.index("recorder.end_trajectory(outcome=\"completed\")") < source.index(
        "workload.evaluate_after_training_range("
    )


def test_post_range_checkpoint_evaluators_use_saved_model_state_and_restore_training_state() -> None:
    """Vision checkpoint evaluators read saved states and restore the live model after evaluation."""

    from experiments.workloads import fashion_mnist, mnist

    for evaluator in (
        mnist._mnist_checkpoint_quality_rows,
        fashion_mnist._fashion_mnist_checkpoint_quality_rows,
    ):
        source = inspect.getsource(evaluator)
        assert "torch.load" in source
        assert "model_state" in source
        assert "finally:" in source
        assert "model.load_state_dict(original_state, strict=True)" in source
        assert "model.train(original_training)" in source
        assert "optimizer" not in source.lower()




def test_training_source_keeps_full_path_guard_out_of_ordinary_loop() -> None:
    """Ordinary training keeps full-path guard ownership in explicit fixtures."""

    import experiments.training as training

    source = inspect.getsource(training)

    assert "DensePathGuard" not in source
    assert "dense_path_fixture_id" not in source
    assert "enable_native_cuda_api=True" not in source
    assert "_guarded_training_batches" not in source
    assert "_dense_path_guard_for_runtime" not in source
    assert "_ordinary_dense_path_guard" not in source
    assert "_note_dense_path_selection" not in source
    assert "set_verification_section_token" in source
    assert "clear_verification_section_token" in source


def test_timing_recorder_does_not_host_copy_selector_counts_during_step(
    repository_root: Path,
) -> None:
    root = _work_dir(repository_root, "training_sections_deferred_selector_counts")

    class DeferredCount:
        def cpu(self) -> object:
            raise AssertionError("selector count copied before final boundary")

    recorder = _recorder(root, event_capacity=1)
    recorder.record_calculated_step_flops(
        step=0,
        examples=0,
        runtime=SimpleNamespace(
        model=_public_model(10),
            options=SimpleNamespace(active_count=0, warmup_steps=0),
        ),
        selection=SimpleNamespace(
            diagnostics=SimpleNamespace(
                active_count_device=DeferredCount(),
                dormant_count_device=DeferredCount(),
                requested_candidate_count=3,
                forced_active_count=1,
                whole_unit_overshoot=0,
            ),
        ),
    )

    assert recorder._step_activity == {}


def test_ws007_capture_failure_closes_final_section_without_success(
                                                                tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch,
                                                                ) -> None:
    """A measurement capture failure fails the transaction before successful bookkeeping."""
    workload = _Workload(planned_steps=1)
    recorder = _recorder(tmp_path, event_capacity=1, workload=workload)

    def fail_capture(**kwargs: object) -> None:
        """Verify the final section is open when capture fails."""
        assert (0, "observe_active") in recorder._active_sections
        raise RuntimeError("capture failed")

    monkeypatch.setattr(recorder, "record_calculated_step_flops", fail_capture)
    recorder.begin_trajectory()
    with pytest.raises(RuntimeError, match="capture failed"):
        _run_step_transaction(
                            workload=workload, batch=1, step=0, recorder=recorder,
                            resolved_step=resolve_training_step(None, workload, None, None),
                            )

    assert recorder._section_outcomes[(0, "observe_active")] == "failed"
    assert recorder._step_outcomes[0] == "failed"
    assert recorder._active_sections == set()
    assert recorder._completed_examples == 0
    assert recorder._last_flushed_completed_step == 0
    assert recorder._next_submitted_step == 1
    recorder.end_trajectory(outcome="failed")


def test_timing_recorder_hot_step_capture_has_no_selector_count_host_read() -> None:
    record_source = inspect.getsource(UnifiedMeasurements.record_calculated_step_flops)
    capture_source = inspect.getsource(UnifiedMeasurements._capture_step_activity)

    for token in (".cpu(", ".item(", "int("):
        assert token not in record_source
    for token in (".cpu(", ".item(", "_selector_count_to_int"):
        assert token not in capture_source


def test_aggregate_metric_capture_has_no_hot_step_host_read() -> None:
    capture_source = inspect.getsource(UnifiedMeasurements._capture_step_activity)
    activity_source = inspect.getsource(UnifiedMeasurements._activity_row_from_counts)

    for token in (".cpu(", ".item(", "tolist("):
        assert token not in capture_source
    assert "_aggregate_ids_selected" in activity_source


def test_completed_timing_trajectory_writes_current_terminal_contract(
    tmp_path: Path,
) -> None:
    root = _work_dir(tmp_path, "training_sections_completed")
    workload = _Workload(planned_steps=2)
    from experiments import outputs
    workload.model = torch.nn.Linear(1, 1)
    workload.evaluator = lambda: {"validation_accuracy": 0.75, "validation_cross_entropy": 0.25,
                                  "model_state_sha256": outputs._state_digest(workload.model.state_dict())}
    resolved = b'[use_case]\nprotocol_id = "mnist_linear"\nname = "linear_mnist"\n[control]\nkind = "baseline_torch"\n'
    (root / "resolved.toml").write_bytes(resolved)
    metadata = _terminal_metadata()
    metadata.provenance["resolved_toml_sha256"] = hashlib.sha256(resolved).hexdigest()
    config = SimpleNamespace(use_case=SimpleNamespace(protocol_id="mnist_linear"),
                             training=SimpleNamespace(epochs=1, max_steps=2))
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms
    _HostEvent.counter = 0
    recorder = UnifiedMeasurements(root, event_capacity=2, workload=workload, config=config,
                                   event_factory=_HostEvent, synchronizer=lambda: None,
                                   elapsed_ms=lambda start, end: _elapsed_ms(start, end) / 10.0)

    result = run_training(
        workload=workload,
        batches=[10, 20],
        recorder=recorder,
        terminal_metadata=metadata,
    )

    assert result["loss"] == 1
    required = {
        "resolved.toml",
        "metrics.jsonl",
        "steps.jsonl",
        "summary.json",
        "provenance.json",
        "status.json",
    }
    assert required <= {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    assert not (root / "gpu_time").exists()
    assert not (root / "flop_counting").exists()

    summary = _json(root / "summary.json")
    status = _json(root / "status.json")
    provenance = _json(root / "provenance.json")
    assert summary["completed_training_steps"] == 2
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    assert status["state"] == "completed"
    assert set(status) == {
        "format",
        "state",
        "completed_global_step",
        "failure_stage",
        "failed_section",
        "exception_type",
        "exception_message",
    }
    assert "artifact_hashes" not in provenance
    metrics = _jsonl(root / "metrics.jsonl")
    assert [row["metric_row_id"] for row in metrics] == [0]


def test_post_range_additional_artifacts_survive_workload_artifact_merge(
    repository_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-range and workload artefacts are preserved in first-seen order."""

    root = _work_dir(repository_root, "training_sections_additional_artifacts")
    workload = _Workload(planned_steps=0)
    workload.additional_artifacts = ("runner.json", "post.json")
    captured: dict[str, object] = {}

    def evaluate_after_training_range(**kwargs: object) -> dict[str, object]:
        """Return post-range metric metadata with extra artefacts."""

        result_dir = kwargs["result_dir"]
        assert isinstance(result_dir, Path)
        return {
            "validation_accuracy": 0.5,
            "_additional_artifacts": ("post.json", "metric.json"),
        }

    class FakeUnifiedMeasurements:
        """Capture terminal metrics without writing result artefacts."""

        def __init__(self, result_dir: Path) -> None:
            self.result_dir = result_dir
            self.config = None

        def begin_trajectory(self) -> None:
            return None

        def end_trajectory(self, *, outcome: str) -> None:
            assert outcome == "completed"

        def finalize(self, **kwargs: object) -> None:
            captured.update(kwargs)

    workload.evaluate_after_training_range = evaluate_after_training_range
    import experiments.measurements as measurements

    monkeypatch.setattr(measurements, "UnifiedMeasurements", FakeUnifiedMeasurements)

    run_training(
        workload=workload,
        batches=[],
        recorder=FakeUnifiedMeasurements(root),
        terminal_metadata=_terminal_metadata(),
        planned_steps=0,
    )

    assert captured["terminal_metrics"]["_additional_artifacts"] == (
        "post.json",
        "metric.json",
        "runner.json",
    )




def test_event_ring_rejects_unflushed_slot_reuse(
    repository_root: Path,
) -> None:
    """A reused slot is invalid until its previous step has been flushed."""

    root = _work_dir(repository_root, "training_sections_event_ring_exhaustion")
    recorder = _recorder(root, event_capacity=2)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)

    with pytest.raises(RuntimeError, match="unflushed"):
        recorder.begin_step(2)


def test_begin_step_requires_next_submitted_global_step(
    repository_root: Path,
) -> None:
    """The recorder accepts only the next zero-based global step."""

    root = _work_dir(repository_root, "training_sections_global_step_order")
    recorder = _recorder(root, event_capacity=2)
    recorder.begin_trajectory()

    with pytest.raises(RuntimeError, match="next submitted step"):
        recorder.begin_step(1)

    _record_completed_step(recorder, 0)

    with pytest.raises(RuntimeError, match="expected 1, got 2"):
        recorder.begin_step(2)


@pytest.mark.usefixtures("host_only_gate")
def test_end_trajectory_reads_final_wall_clock_after_final_sync(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The final wall clock closes before post-sync materialisation runs."""

    root = tmp_path
    events: list[str] = []
    recorder = UnifiedMeasurements(
        root,
        event_capacity=1,
        workload=SimpleNamespace(model=_public_model(1)),
        event_factory=_Event,
        synchronizer=lambda: events.append("sync"),
        elapsed_ms=lambda _start, _end: 1.0,
    )
    monkeypatch.setattr(
        measurements_module,
        "perf_counter_ns",
        lambda: events.append("clock") or len(events),
    )
    materialize = recorder._materialize_completed_steps
    materialized_steps: list[list[int]] = []

    def record_materialization(expected_steps: Sequence[int]) -> None:
        """Trace and execute the real completed-prefix materialisation."""
        events.append("materialize")
        materialize(expected_steps)
        materialized_steps.append(list(expected_steps))

    monkeypatch.setattr(recorder, "_materialize_completed_steps", record_materialization)

    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.end_trajectory(outcome="completed")
    assert events == ["clock", "sync", "clock"]
    assert not materialized_steps
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={})

    assert events[:4] == ["clock", "sync", "clock", "materialize"]
    assert materialized_steps == [[0]]
    assert recorder._last_flushed_completed_step == 1


def test_end_trajectory_accepts_inclusive_confirmed_cat_step(
    tmp_path: Path,
) -> None:
    """The final join must reject recorder rows beyond CAT's confirmed prefix."""

    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.bind_execution_report(lambda: {"completed_global_step": 1})
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)

    recorder.end_trajectory(outcome="completed")


def test_deferred_report_materialisation_has_no_hidden_stream_join() -> None:
    """Deferred reports rely on the caller's existing stream join."""

    end_source = inspect.getsource(UnifiedMeasurements.end_trajectory)
    end_source = end_source.replace(" ", "")
    assert end_source.index("self._synchronize()") < end_source.index(
        "self._materialize_device_step_activity()"
    )
    assert end_source.index("self._synchronize()") < end_source.index(
        "self._materialize_lre_observe_facts("
    )
    assert end_source.index("self._synchronize()") < end_source.index(
        "self._materialize_deferred_calculated_step_flops()"
    )
    for name in (
        "_materialize_device_step_activity",
        "_materialize_lre_observe_facts",
        "_materialize_deferred_calculated_step_flops",
    ):
        source = inspect.getsource(getattr(UnifiedMeasurements, name))
        assert "synchronize" not in source
        assert "_synchronize" not in source


def test_snapshot_boundary_after_end_uses_stopped_wall_time(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """A closed trajectory boundary does not read the live clock."""

    root = _work_dir(repository_root, "training_sections_stopped_snapshot_boundary")
    events: list[str] = []
    clock_values = iter([10_000_000, 60_000_000])

    def fake_perf_counter_ns() -> int:
        """Return start and stop clocks, then reject later live reads."""

        callers = {frame.function for frame in inspect.stack()}
        if "snapshot_boundary" in callers:
            raise AssertionError("snapshot_boundary read the live clock after end_trajectory")
        events.append("clock")
        return next(clock_values)

    recorder = UnifiedMeasurements(
        root,
        event_capacity=1,
        workload=SimpleNamespace(model=_public_model(1)),
        event_factory=_Event,
        synchronizer=lambda: events.append("sync"),
        elapsed_ms=lambda _start, _end: 1.0,
    )
    monkeypatch.setattr(measurements_module, "perf_counter_ns", fake_perf_counter_ns)
    monkeypatch.setattr(
        recorder,
        "_materialize_device_step_activity",
        lambda: events.append("materialize_device"),
    )
    monkeypatch.setattr(
        recorder,
        "_materialize_deferred_calculated_step_flops",
        lambda: events.append("materialize_flops"),
    )

    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.end_trajectory(outcome="completed")

    assert recorder.snapshot_boundary() == 0.05
    assert events == ["clock", "sync", "clock", "materialize_device", "materialize_flops"]


def test_dense_timing_trajectory_marks_sparse_conformance_not_applicable(
    repository_root: Path,
) -> None:
    """Dense ordinary timing emits null sparse conformance validity."""

    root = _work_dir(repository_root, "training_sections_dense_sparse_null")

    run_training(
        workload=_Workload(planned_steps=1),
        batches=[10],
        recorder=_recorder(root, event_capacity=1),
        terminal_metadata=_terminal_metadata(),
    )
    checks = _json(root / "summary.json")["checks"]

    assert checks["resources"]["state"] == "not_applicable"
    assert checks["resources"]["errors"] == []



def test_terminal_metric_row_writes_zero_calculated_training_flops(
    repository_root: Path,
) -> None:
    """A true zero calculated FLOP total stays present in metrics.jsonl."""

    root = _work_dir(repository_root, "training_sections_terminal_zero_flops")
    recorder = _recorder(root, event_capacity=1, workload=_flop_provider((0,)))
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_calculated_step_flops(
        step=0,
        examples=1,
        runtime=None,
    )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.75},
    )

    rows = _jsonl(root / "metrics.jsonl")

    assert len(rows) == 1
    assert rows[0]["cumulative_training_flops_at_checkpoint"] == 0


def test_calculated_flops_report_estimator_query_and_observe_costs(
    repository_root: Path,
) -> None:
    """Calculated resource rows retain both LowRank maintenance sections."""

    recorder = _recorder(
        _work_dir(repository_root, "training_sections_estimator_flops"),
        event_capacity=1,
    )
    sections = {section: 0 for section in CANONICAL_SECTION_IDS}
    sections["estimate_dormant"] = 11
    sections["observe_active"] = 13
    recorder._record_step_flop_row(
        step=0,
        step_flops=StepFlops(
            operation_flops={"query": 11, "observe": 13},
            operation_sections={"query": "estimate_dormant", "observe": "observe_active"},
            section_flops=sections,
            step_flops=24,
            physical_norm_flops=0,
        ),
    )

    row = recorder._calculated_flop_rows[0]
    assert row["cat_estimator_flops"] == 24
    assert row["section_flops"]["estimate_dormant"] == 11
    assert row["section_flops"]["observe_active"] == 13


def test_calculated_flops_require_a_workload_provider(repository_root: Path) -> None:
    """A measured ordinary step fails when no direct FLOP provider exists."""

    root = _work_dir(repository_root, "training_sections_missing_flop_provider")
    recorder = _recorder(root, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)

    with pytest.raises(RuntimeError, match="calculated FLOP provider"):
        recorder.record_calculated_step_flops(
            step=0,
            examples=1,
            runtime=None,
        )


def test_buffered_metric_rows_write_exact_checkpoint_flop_prefixes(
    repository_root: Path,
) -> None:
    """Buffered metric rows include zero and positive FLOP prefixes."""

    root = _work_dir(repository_root, "training_sections_buffered_flop_prefixes")
    recorder = _recorder(root, event_capacity=2, workload=_flop_provider((0, 7)))
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_calculated_step_flops(
        step=0,
        examples=1,
        runtime=None,
    )
    recorder.record_diagnostic_metric_row(
        {
            "completed_global_step": 1,
            "validation_accuracy": 0.70,
        }
    )
    _record_completed_step(recorder, 1)
    recorder.record_calculated_step_flops(
        step=1,
        examples=1,
        runtime=None,
    )
    recorder.record_diagnostic_metric_row(
        {
            "completed_global_step": 2,
            "validation_accuracy": 0.75,
        }
    )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.80},
    )

    rows = _jsonl(root / "metrics.jsonl")

    assert [row["cumulative_training_flops_at_checkpoint"] for row in rows] == [0, 7, 7]


def test_metric_rows_write_explicit_missing_applicable_flops(
    repository_root: Path,
) -> None:
    """Applicable runs with no calculated rows write explicit missing FLOPs."""

    root = _work_dir(repository_root, "training_sections_missing_flops")
    recorder = _recorder(root, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_diagnostic_metric_row(
        {
            "completed_global_step": 1,
            "validation_accuracy": 0.70,
        }
    )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.75},
    )

    rows = _jsonl(root / "metrics.jsonl")

    assert [row["cumulative_training_flops_at_checkpoint"] for row in rows] == [None, None]


class _FitEstimator:
    """Small learned estimator with generic health and PSD evidence."""

    options = SimpleNamespace(name="history_svd_ridge")

    def state_dict(self) -> dict[str, int]:
        """Return deterministic estimator state."""

        return {"fit": 1}

    def summary_metrics(self) -> dict[str, int]:
        """Return deterministic fit metrics."""

        return {
            "fit_commit_count": 1,
            "history_numerical_rank": 1,
            "covariance_trace": 2,
        }

    def psd_report(self) -> dict[str, object]:
        """Return deterministic PSD evidence."""

        return {"applicability": "valid", "minimum_eigenvalue": 0.0}


class _NonApplicableEstimator:
    """Estimator that must not be queried for learned root evidence."""

    def psd_report(self) -> dict[str, object]:
        """Raise if non-applicable evidence is collected."""

        raise AssertionError("non-applicable estimator evidence was collected")




def _runtime(estimator_name: str, estimator: object) -> SimpleNamespace:
    """Return the runtime shape used by estimator evidence collection."""

    return SimpleNamespace(
        estimator=estimator,
        options=SimpleNamespace(estimator_name=estimator_name),
    )


def _snapshot_entry(
    root: Path,
    filename: str,
    payload: bytes,
    *,
    snapshot_epoch: int,
    completed_optimizer_steps: int,
) -> dict[str, object]:
    """Write one snapshot file and return its completion row payload."""

    snapshot_dir = root / "snapshots"
    snapshot_dir.mkdir(exist_ok=True)
    path = snapshot_dir / filename
    path.write_bytes(payload)
    snapshot_bytes = path.read_bytes()
    relative_path = f"snapshots/{filename}"
    resolved_toml_sha256 = "a" * 64
    row = {
        "epoch": int(snapshot_epoch),
        "step": int(completed_optimizer_steps),
        "path": relative_path,
        "byte_length": len(snapshot_bytes),
        "sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
        "model_state_sha256": "b" * 64,
        "resolved_toml_sha256": resolved_toml_sha256,
    }
    index_path = snapshot_dir / "index.json"
    if index_path.exists():
        index = _json(index_path)
        rows = [
            existing
            for existing in index["snapshots"]
            if existing["epoch"] != int(snapshot_epoch)
        ]
    else:
        rows = []
    rows.append(row)
    rows.sort(key=lambda item: item["epoch"])
    index_path.write_text(
        json.dumps(
            {
                "format": "cat_snapshot_index",
                "producer_seed": 0,
                "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
                "resolved_toml_sha256": resolved_toml_sha256,
                "snapshots": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "producer_result": root.as_posix(),
        **row,
    }


def test_snapshot_index_retains_schedule_rates(tmp_path: Path) -> None:
    """Snapshot index entries retain the current and next learning rates."""

    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    entry = _snapshot_entry(
        tmp_path,
        "epoch_001.pt",
        b"snapshot",
        snapshot_epoch=1,
        completed_optimizer_steps=1,
    )
    entry.update({"learning_rate_current": 0.5, "learning_rate_next": 0.25})
    recorder.record_snapshot_completion(
        entry,
        completed_global_step=1,
        checkpoint_id="epoch_1",
        cumulative_training_wall_time_seconds=0.1,
        checkpoint_artifact_completion_elapsed_seconds=0.01,
        runtime=None,
    )

    indexed = _json(tmp_path / "snapshots" / "index.json")["snapshots"][0]
    assert indexed["learning_rate_current"] == 0.5
    assert indexed["learning_rate_next"] == 0.25


def test_snapshot_completion_accepts_a_prefix_flushed_by_epoch_metrics(tmp_path: Path) -> None:
    """Temporal-fill epoch metrics and its snapshot may share one completed prefix."""

    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_diagnostic_metric_row(
        {
            "completed_global_step": 1,
            "cumulative_training_wall_time_seconds_at_checkpoint": 0.1,
        }
    )
    entry = _snapshot_entry(
        tmp_path,
        "epoch_001.pt",
        b"snapshot-after-epoch-metrics",
        snapshot_epoch=1,
        completed_optimizer_steps=1,
    )

    recorder.record_snapshot_completion(
        entry,
        completed_global_step=1,
        checkpoint_id="epoch_1",
        cumulative_training_wall_time_seconds=0.1,
        checkpoint_artifact_completion_elapsed_seconds=0.01,
        runtime=None,
    )

    assert recorder._last_flushed_completed_step == 1


def test_confirmed_boundary_persists_rows_before_status(tmp_path: Path) -> None:
    """Two confirmed snapshot boundaries retain parseable rows and their status ordinal."""

    from experiments.outputs import load_ordinary_status, write_ordinary_status

    write_ordinary_status(tmp_path, initial_ordinary_status())
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        entry = _snapshot_entry(
                tmp_path, f"epoch_{step + 1}.pt", bytes([step]),
                snapshot_epoch=step + 1, completed_optimizer_steps=step + 1,
                )
        recorder.record_snapshot_completion(
                entry, completed_global_step=step + 1, checkpoint_id=f"epoch_{step + 1}",
                cumulative_training_wall_time_seconds=float(step + 1),
                checkpoint_artifact_completion_elapsed_seconds=0.01, runtime=None,
                )
        assert load_ordinary_status(tmp_path).state == "running"
        assert load_ordinary_status(tmp_path).completed_global_step == step
        assert [row["global_step"] for row in _jsonl(tmp_path / "steps.jsonl")] == list(range(step + 1))


def _finalize_with_runtime(
    root: Path,
    *,
    estimator_name: str,
    estimator: object,
) -> None:
    """Finalize one recorder after collecting final runtime evidence."""

    config = SimpleNamespace(
        cat={"estimator": {"name": estimator_name}},
    )
    runtime = _runtime(estimator_name, estimator)
    recorder = _recorder(root, event_capacity=1, config=config)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=0, tokens=0)
    recorder.end_trajectory(outcome="completed")
    recorder.record_final_runtime_evidence(runtime, completed_global_step=1)
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.75},
    )


def _finalize_with_snapshot_runtime(
    root: Path,
    *,
    estimator_name: str,
    estimator: object,
) -> None:
    """Write two checkpoint boundaries and one final boundary for evidence tests."""

    config = SimpleNamespace(
        cat={"estimator": {"name": estimator_name}},
    )


    runtime = _runtime(estimator_name, estimator)
    recorder = _recorder(root, event_capacity=2, config=config)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_snapshot_completion(
        _snapshot_entry(
            root,
            "epoch_001.pt",
            b"snapshot-one",
            snapshot_epoch=1,
            completed_optimizer_steps=1,
        ),
        completed_global_step=1,
        checkpoint_id="epoch_1",
        cumulative_training_wall_time_seconds=0.25,
        checkpoint_artifact_completion_elapsed_seconds=0.05,
        runtime=runtime,
    )
    _record_completed_step(recorder, 1)
    recorder.record_snapshot_completion(
        _snapshot_entry(
            root,
            "epoch_002.pt",
            b"snapshot-two",
            snapshot_epoch=2,
            completed_optimizer_steps=2,
        ),
        completed_global_step=2,
        checkpoint_id="epoch_2",
        cumulative_training_wall_time_seconds=0.50,
        checkpoint_artifact_completion_elapsed_seconds=0.04,
        runtime=runtime,
    )
    recorder.end_trajectory(outcome="completed")
    recorder.record_final_runtime_evidence(runtime, completed_global_step=2)
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.75},
    )



def test_metrics_rows_are_typed_and_export_estimator_health(
    repository_root: Path,
) -> None:
    """Ordinary metrics identify checkpoint and estimator-health records."""

    root = _work_dir(repository_root, "training_sections_typed_metrics")
    _finalize_with_runtime(
        root,
        estimator_name="history_svd_ridge",
        estimator=_FitEstimator(),
    )

    rows = _jsonl(root / "metrics.jsonl")

    assert [row["row_type"] for row in rows] == ["estimator_health", "checkpoint"]
    assert rows[0]["completed_global_step"] == 1
    assert rows[0]["format_version"] == "cat_estimator_health_v1"


def test_metrics_rows_export_warmup_and_sparse_segments(
    repository_root: Path,
) -> None:
    """Ordinary metrics preserve coordinate-weighted warm-up and sparse phases."""

    root = _work_dir(repository_root, "training_sections_segment_metrics")
    recorder = _recorder(
        root,
        event_capacity=2,
        config=SimpleNamespace(cat={"enabled": True}),
    )
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)
    recorder._step_activity = {
        0: {
            "cat_warmup_step": True,
            "requested_active_count": 10,
            "flat_indices_selected": [0, 1, 2],
            "realised_active_coordinate_count": 100,
            "realised_dormant_coordinate_count": 0,
            "realised_forced_coordinate_count": 0,
            "realised_candidate_coordinate_count": 100,
            "realised_selected_candidate_coordinate_count": 100,
        },
        1: {
            "cat_warmup_step": False,
            "requested_active_count": 10,
            "flat_indices_selected": [0, 1],
            "realised_active_coordinate_count": 40,
            "realised_dormant_coordinate_count": 60,
            "realised_forced_coordinate_count": 0,
            "realised_candidate_coordinate_count": 100,
            "realised_selected_candidate_coordinate_count": 40,
        },
    }
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.75},
    )

    rows = _jsonl(root / "metrics.jsonl")
    diagnostics = [row for row in rows if row.get("row_type") == "step_diagnostic"]
    segments = [row for row in rows if row.get("row_type") == "segment"]

    assert [row["global_step"] for row in diagnostics] == [0, 1]
    assert diagnostics[0]["candidate_coordinate_count"] == 100
    assert diagnostics[1]["active_coordinate_count"] == 40
    assert diagnostics[1]["actual_candidate_a_t"] == 0.4
    assert diagnostics[0]["flat_indices_selected"] == [0, 1, 2]
    assert [row["segment_kind"] for row in segments] == ["warmup", "sparse"]
    assert [row["segment_functional_a_t"] for row in segments] == [1.0, 0.4]
    assert [row["segment_actual_candidate_a_t"] for row in segments] == [1.0, 0.4]


def test_temporal_fill_timing_writes_epoch_convergence_rows(
    tmp_path: Path,
) -> None:
    from tests.experiments.test_temporal_checkpoint_evaluation import _run_temporal_case

    root = tmp_path
    events, _model = _run_temporal_case(root)
    assert events.index("snapshot_recorded:epoch_1") < events.index("end:completed")
    assert events.index("end:completed") < events.index("snapshot_recorded:epoch_2")
    assert events.index("snapshot_recorded:epoch_2") < events.index("checkpoint_evaluation")
    assert events.index("snapshot_recorded:epoch_2") < events.index("live_evaluation")
    assert events.index("live_evaluation") < events.index("checkpoint_evaluation")

    rows = _jsonl(root / "metrics.jsonl")
    assert [row["metric_row_id"] for row in rows] == [0, 1, 2]
    epoch_rows = rows[:-1]
    assert [row["completed_epoch"] for row in epoch_rows] == [1, 2]
    assert [row["completed_global_step"] for row in epoch_rows] == [2, 4]
    assert [row["checkpoint_id"] for row in epoch_rows] == ["epoch_1", "epoch_2"]
    assert [
        row["cumulative_training_wall_time_seconds_at_checkpoint"]
        for row in epoch_rows
    ] == [
        row["cumulative_training_wall_time_seconds_at_checkpoint"]
        for row in _json(root / "snapshots" / "index.json")["snapshots"]
    ]
    assert rows[-1]["cumulative_training_wall_time_seconds_at_checkpoint"] == epoch_rows[-1][
        "cumulative_training_wall_time_seconds_at_checkpoint"
    ]
    assert [
        row["cumulative_training_gpu_time_ms_at_checkpoint"]
        for row in epoch_rows
        ] == [None, None]
    for row in epoch_rows:
        assert row["source_config"] == _terminal_metadata().provenance["source_config"]
        assert row["resolved_toml_sha256"] == _terminal_metadata().provenance["resolved_toml_sha256"]
        assert isinstance(row["train_loss"], float)
        assert isinstance(row["validation_accuracy"], float)
        assert isinstance(row["validation_cross_entropy"], float)
    assert "completed_epoch" not in rows[-1]


def test_non_temporal_timing_keeps_terminal_only_metrics(
    repository_root: Path,
) -> None:
    root = _work_dir(repository_root, "training_sections_non_temporal")

    run_training(
        workload=_Workload(planned_steps=4),
        batches=[10, 20, 30, 40],
        recorder=_recorder(root, event_capacity=4),
        terminal_metadata=_terminal_metadata(),
    )

    rows = _jsonl(root / "metrics.jsonl")
    assert len(rows) == 1
    assert rows[0]["metric_row_id"] == 0
    assert "completed_epoch" not in rows[0]


def test_snapshot_completion_records_one_row_per_snapshot(
    repository_root: Path,
) -> None:
    """Held-out producer snapshots write one completion row per snapshot."""

    root = _work_dir(repository_root, "training_sections_snapshot_completion")
    snapshot_entry = _snapshot_entry(
        root,
        "epoch_001.pt",
        b"snapshotdata",
        snapshot_epoch=1,
        completed_optimizer_steps=1,
    )
    recorder = _recorder(root, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.record_snapshot_completion(
        snapshot_entry,
        completed_global_step=1,
        checkpoint_id="1",
        cumulative_training_wall_time_seconds=0.25,
        checkpoint_artifact_completion_elapsed_seconds=0.05,
        runtime=SimpleNamespace(),
    )

    index = _json(root / "snapshots" / "index.json")
    rows = index["snapshots"]

    assert len(rows) == 1
    assert index["source_config"] == "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"
    assert index["resolved_toml_sha256"] == snapshot_entry["resolved_toml_sha256"]
    assert rows[0]["checkpoint_id"] == "1"
    assert rows[0]["epoch"] == 1
    assert rows[0]["completed_global_step"] == 1
    assert rows[0]["step"] == 1
    assert rows[0]["path"] == "snapshots/epoch_001.pt"
    assert rows[0]["sha256"] == snapshot_entry["sha256"]
    assert rows[0]["cumulative_training_wall_time_seconds_at_checkpoint"] == 0.25
    assert rows[0]["checkpoint_artifact_completion_elapsed_seconds"] == 0.05


def test_record_snapshot_completion_uses_supplied_boundary_only() -> None:
    """Snapshot completion does not create a second wall-time boundary."""

    source = inspect.getsource(UnifiedMeasurements.record_snapshot_completion)

    assert "snapshot_boundary" not in source
    assert "perf_counter" not in source
    assert "_current_prefix_wall_time_seconds" not in source


def test_deferred_final_snapshot_records_stopped_wall_time(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """The final snapshot row uses the stopped training duration."""

    root = _work_dir(repository_root, "training_sections_final_snapshot_stopped_wall_time")
    workload = _Workload(planned_steps=1)
    workload.snapshot_after_steps = {1: "final"}
    payload = b"finalsnapshot"
    snapshot_sha = __import__("hashlib").sha256(payload).hexdigest()
    clock_values = iter([0, 123_000_000])

    def fake_perf_counter_ns() -> int:
        """Return trajectory start and end clocks only."""

        callers = {frame.function for frame in inspect.stack()}
        if "snapshot_boundary" in callers:
            raise AssertionError("final snapshot read the live clock")
        return next(clock_values)

    def snapshot_writer(
        *,
        result_dir: Path,
        global_step: int,
        epoch: str,
        resolved_toml_sha256: str,
        cumulative_training_wall_time_seconds: float,
    ) -> dict[str, object]:
        """Write the final snapshot files used by completion evidence."""

        assert global_step == 1
        assert epoch == "final"
        assert cumulative_training_wall_time_seconds == 0.123
        snapshot_entry = _snapshot_entry(
            result_dir,
            "epoch_final.pt",
            payload,
            snapshot_epoch=1,
            completed_optimizer_steps=global_step,
        )
        assert snapshot_entry["resolved_toml_sha256"] == resolved_toml_sha256
        return snapshot_entry

    workload.snapshot_writer = snapshot_writer
    monkeypatch.setattr(measurements_module, "perf_counter_ns", fake_perf_counter_ns)

    run_training(
        workload=workload,
        batches=[10],
        recorder=_recorder(root, event_capacity=1),
        terminal_metadata=_terminal_metadata(),
        planned_steps=1,
        snapshot_after_steps=workload.snapshot_after_steps,
        snapshot_writer=workload.snapshot_writer,
    )

    rows = _json(root / "snapshots" / "index.json")["snapshots"]

    assert len(rows) == 1
    assert rows[0]["checkpoint_id"] == "final"
    assert rows[0]["completed_global_step"] == 1
    assert rows[0]["path"] == "snapshots/epoch_final.pt"
    assert rows[0]["sha256"] == snapshot_sha
    assert rows[0]["cumulative_training_wall_time_seconds_at_checkpoint"] == 0.123


def test_scientific_snapshot_completion_rows_feed_same_prefix_checkpoint_metrics(
    repository_root: Path,
) -> None:
    """Scheduled checkpoint metrics share snapshot identity and prefix resources."""

    root = _work_dir(repository_root, "training_sections_scheduled_snapshot_metrics")
    _OrderedEvent.counter = 0
    recorder = UnifiedMeasurements(
        root,
        event_capacity=2,
        workload=_flop_provider((11, 17)),
        event_factory=_OrderedEvent,
        synchronizer=lambda: None,
        elapsed_ms=lambda start, end: float(end.index - start.index),
    )
    snapshot_entry = _snapshot_entry(
        root,
        "epoch_001.pt",
        b"scheduled-snapshot-state",
        snapshot_epoch=1,
        completed_optimizer_steps=2,
    )
    snapshot_index_path = root / "snapshots" / "index.json"
    snapshot_index = _json(snapshot_index_path)
    snapshot_index["snapshots"][0].update(
        {
            "checkpoint_id": "epoch_1",
            "completed_global_step": 2,
            "path": snapshot_entry["path"],
            "sha256": snapshot_entry["sha256"],
            "cumulative_training_wall_time_seconds_at_checkpoint": 0.125,
        }
    )
    snapshot_index_path.write_text(
        json.dumps(snapshot_index, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step, record_work=False)
        recorder.record_completed_work(step=step, examples=1)
        recorder.record_calculated_step_flops(
            step=step,
            examples=1,
            runtime=None,
        )
    recorder.end_trajectory(outcome="completed")
    terminal_metrics = _record_checkpoint_metric_rows(
        recorder,
        {
            "validation_accuracy": 0.80,
            "_checkpoint_metric_rows": (
                {
                    "completed_global_step": 2,
                    "checkpoint_id": "epoch_1",
                    "path": snapshot_entry["path"],
                    "sha256": snapshot_entry["sha256"],
                    "cumulative_training_wall_time_seconds_at_checkpoint": 0.125,
                    "validation_accuracy": 0.72,
                },
            ),
        },
    )
    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics=terminal_metrics,
    )

    metrics = _jsonl(root / "metrics.jsonl")
    checkpoint_metric = metrics[0]
    terminal_metric = metrics[1]
    snapshot_path = root / snapshot_entry["path"]
    step_rows = _jsonl(root / "steps.jsonl")

    assert checkpoint_metric["checkpoint_id"] == "epoch_1"
    assert checkpoint_metric["completed_global_step"] == 2
    assert checkpoint_metric["cumulative_training_wall_time_seconds_at_checkpoint"] == 0.125
    assert checkpoint_metric["cumulative_training_gpu_time_ms_at_checkpoint"] == sum(
        row["step_gpu_ms"] for row in step_rows[:2]
    )
    assert checkpoint_metric["cumulative_training_flops_at_checkpoint"] == 28
    assert checkpoint_metric["cumulative_functional_a_t_at_checkpoint"] == 1.0
    assert "checkpoint_id" not in terminal_metric
    assert snapshot_path.is_file()
    assert snapshot_entry["sha256"] == hashlib.sha256(snapshot_path.read_bytes()).hexdigest()


def test_post_range_evaluation_runs_after_training_range_without_resume() -> None:
    """Final evaluation runs after the completed range and receives its step count."""

    import experiments.training as training

    training_source = inspect.getsource(training.run_training)
    end_index = training_source.index('recorder.end_trajectory(outcome="completed")')
    evaluate_index = training_source.index("workload.evaluate_after_training_range(")

    assert end_index < evaluate_index
    assert "completed_steps=completed_steps" in training_source[evaluate_index:]
    assert "load_state_dict" not in training_source[evaluate_index:]


@pytest.mark.parametrize("damage", ("valid", "snapshot_bytes", "index", "list_index", "bad_epoch"))
def test_heldout_producer_validates_before_completed_status(
    repository_root: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Producer finalisation validates every snapshot before completed status."""

    from experiments import outputs
    from experiments.workloads.mnist import MNISTLinear, _heldout_snapshot_writer

    root = _work_dir(repository_root, "producer_completion")
    resolved = b'[use_case]\nprotocol_id = "heldout_linear_mnist"\n'
    (root / "resolved.toml").write_bytes(resolved)
    metadata = _terminal_metadata()
    metadata = OrdinaryTerminalMetadata(status=metadata.status, seed=metadata.seed, device=metadata.device,
                                        provenance={**metadata.provenance, "seed": 0,
                                                    "resolved_toml_sha256": hashlib.sha256(resolved).hexdigest()})
    config = SimpleNamespace(source_config=Path(metadata.provenance["source_config"]),
                             use_case=SimpleNamespace(protocol_id="heldout_linear_mnist"),
                             training=SimpleNamespace(snapshot_role="heldout_gradient_producer", snapshot_epochs=(1,),
                                                      epochs=1, max_steps=0),
                             experiment=SimpleNamespace(seed=0),
                             data=SimpleNamespace(subset=SimpleNamespace(train_examples=1), batch_size=1))
    recorder = _recorder(root, event_capacity=1, config=config)
    writer = _heldout_snapshot_writer(config, MNISTLinear())
    entry = writer(result_dir=root, global_step=1, epoch=1,
                   resolved_toml_sha256=metadata.provenance["resolved_toml_sha256"],
                   cumulative_training_wall_time_seconds=None)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0, record_work=False)
    recorder.record_completed_work(step=0, examples=1)
    recorder.record_snapshot_completion(entry, completed_global_step=1, checkpoint_id="1",
                                        cumulative_training_wall_time_seconds=0.25,
                                        checkpoint_artifact_completion_elapsed_seconds=0.05, runtime=None)
    recorder.end_trajectory(outcome="completed")
    if damage == "snapshot_bytes":
        (root / entry["path"]).write_bytes(b"changed")
    elif damage == "index":
        (root / "snapshots/index.json").write_text("{}", encoding="utf-8")
    elif damage == "list_index":
        (root / "snapshots/index.json").write_text("[]", encoding="utf-8")
    elif damage == "bad_epoch":
        (root / "snapshots/index.json").write_text('{"snapshots":[{"snapshot_epoch":null}]}', encoding="utf-8")
    writes: list[str] = []
    original = outputs.write_ordinary_status
    def capture_status(path: Path, status: Any) -> Path:
        writes.append(status.state)
        return original(path, status)
    monkeypatch.setattr(outputs, "write_ordinary_status", capture_status)
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.75})
    if damage == "valid":
        assert writes == ["completed"]
    else:
        assert "completed" not in writes
        assert _json(root / "status.json")["state"] == "failed"
        assert _json(root / "status.json")["failure_stage"] == "output"


@pytest.mark.parametrize("damage", ("valid", "snapshot_bytes", "empty_index", "non_object_index",
                                    "malformed_index", "wrong_seed", "missing_epoch",
                                    "duplicate_epoch", "reordered_epochs", "wrong_step",
                                    "wrong_length", "wrong_source", "wrong_resolved",
                                    "wrong_digest", "missing_snapshot", "missing_index",
                                    "absolute_path", "drive_relative", "rooted_path", "path_escape",
                                    "extra_epoch", "unreadable_index", "unreadable_snapshot",
                                    "malformed_snapshot", "wrong_state", "link_escape",
                                    "wrong_payload_identity", "truncated_snapshot", "wrong_index_digest",
                                    "index_replace", "snapshot_replace"))
def test_heldout_fresh_run_experiment_validates_before_completion(
    repository_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """A fresh producer passes through the runner and the real recorder finaliser."""

    from experiments import outputs, runner
    from experiments.workloads.mnist import MNISTLinear, _heldout_snapshot_writer

    source = Path("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
    resolved = b'[use_case]\nprotocol_id = "heldout_linear_mnist"\n'
    digest = hashlib.sha256(resolved).hexdigest()
    result = tmp_path / "producer"
    identity = {"test": "heldout"}
    config = SimpleNamespace(raw={}, source_config=source,
                             use_case=SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist"),
                             training=SimpleNamespace(snapshot_role="heldout_gradient_producer", snapshot_epochs=(1, 2),
                                                      epochs=2, max_steps=0),
                             experiment=SimpleNamespace(seed=0, device="cuda"), diagnostic=None,
                             data=SimpleNamespace(subset=SimpleNamespace(train_examples=1), batch_size=1))
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda _path: Path("outputs/notebooks/test"))
    monkeypatch.setattr(runner, "resolve_extends", lambda _path, document: document)
    monkeypatch.setattr(runner, "load_toml", lambda _path: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "serialize_resolved_toml_utf8", lambda _raw: resolved)
    monkeypatch.setattr(runner, "_run_result_path", lambda *_args, **_kwargs: result.relative_to(repository_root))
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **_kwargs: identity)
    statuses: list[str] = []
    original_status_writer = outputs.write_ordinary_status
    def capture_status(path: Path, status: Any) -> Path:
        statuses.append(status.state)
        return original_status_writer(path, status)
    monkeypatch.setattr(outputs, "write_ordinary_status", capture_status)

    def host_worker(**_kwargs: Any) -> None:
        metadata = OrdinaryTerminalMetadata(status=initial_ordinary_status(), seed=0, device="cuda",
            provenance={"source_config": source.as_posix(), "resolved_toml_sha256": digest, "seed": 0,
                        "execution_identity": identity, "result_path": result.relative_to(repository_root).as_posix()})
        recorder = _recorder(result, event_capacity=2, config=config)
        writer = _heldout_snapshot_writer(config, MNISTLinear())
        recorder.begin_trajectory()
        for epoch in (1, 2):
            entry = writer(result_dir=result, global_step=epoch, epoch=epoch, resolved_toml_sha256=digest,
                           cumulative_training_wall_time_seconds=None)
            _record_completed_step(recorder, epoch - 1, record_work=False)
            recorder.record_completed_work(step=epoch - 1, examples=1)
            recorder.record_snapshot_completion(entry, completed_global_step=epoch, checkpoint_id=str(epoch),
                                                cumulative_training_wall_time_seconds=0.25 * epoch,
                                                checkpoint_artifact_completion_elapsed_seconds=0.05, runtime=None)
        recorder.end_trajectory(outcome="completed")
        if damage == "snapshot_bytes":
            (result / entry["path"]).write_bytes(b"changed")
        elif damage == "missing_snapshot":
            (result / entry["path"]).unlink()
        elif damage == "missing_index":
            (result / "snapshots/index.json").unlink()
        elif damage == "malformed_index":
            (result / "snapshots/index.json").write_text("[", encoding="utf-8")
        elif damage not in {"valid", "unreadable_index", "unreadable_snapshot", "link_escape",
                            "index_replace", "snapshot_replace", "wrong_index_digest"}:
            index_path = result / "snapshots/index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            if damage == "empty_index":
                index = {}
            elif damage == "non_object_index":
                index = []
            elif damage == "wrong_seed":
                index["producer_seed"] = 7
            elif damage == "wrong_source":
                index["source_config"] = "configs/other.toml"
            elif damage == "wrong_resolved":
                index["resolved_toml_sha256"] = "0" * 64
            elif damage == "missing_epoch":
                index["snapshots"].pop()
            elif damage == "duplicate_epoch":
                index["snapshots"].append(index["snapshots"][0])
            elif damage == "extra_epoch":
                extra = dict(index["snapshots"][-1])
                extra["epoch"] = 3
                index["snapshots"].append(extra)
            elif damage == "reordered_epochs":
                index["snapshots"].reverse()
            elif damage == "wrong_step":
                index["snapshots"][1]["completed_optimizer_steps"] += 1
            elif damage.startswith("completion_"):
                _, action, field = damage.split("_", 2)
                if action == "missing":
                    del index["snapshots"][1][field]
                else:
                    index["snapshots"][1][field] = -1 if field == "completed_global_step" else "wrong"
            elif damage == "wrong_length":
                index["snapshots"][1]["byte_length"] += 1
            elif damage == "wrong_digest":
                index["snapshots"][1]["sha256"] = "0" * 64
            elif damage in {"malformed_snapshot", "wrong_state", "wrong_payload_identity", "truncated_snapshot"}:
                import io
                import torch
                path = result / entry["path"]
                if damage == "malformed_snapshot":
                    data = b"invalid snapshot"
                elif damage == "truncated_snapshot":
                    data = path.read_bytes()[:128]
                else:
                    payload = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
                    if damage == "wrong_state":
                        payload["model_state_dict"]["linear.bias"][0] += 1
                    else:
                        payload["producer_seed"] = 7
                    buffer = io.BytesIO()
                    torch.save(payload, buffer)
                    data = buffer.getvalue()
                path.write_bytes(data)
                index["snapshots"][1]["byte_length"] = len(data)
                index["snapshots"][1]["sha256"] = hashlib.sha256(data).hexdigest()
            elif damage in {"path_escape", "absolute_path", "drive_relative", "rooted_path"}:
                index["snapshots"][1]["path"] = {
                    "path_escape": "../outside.pt", "absolute_path": "C:/outside.pt",
                    "drive_relative": "C:outside.pt", "rooted_path": "\\outside.pt",
                }[damage]
            index_path.write_text(json.dumps(index), encoding="utf-8")
        if damage == "wrong_index_digest":
            original_updates = recorder._snapshot_provenance_updates
            def wrong_updates() -> dict[str, Any]:
                updates = original_updates()
                updates["heldout_snapshot_index"]["sha256"] = "0" * 64
                return updates
            monkeypatch.setattr(recorder, "_snapshot_provenance_updates", wrong_updates)
        if damage in {"unreadable_index", "unreadable_snapshot", "link_escape"}:
            import builtins
            from experiments import measurements
            original_open = builtins.open
            original_path_open = Path.open
            original_resolve = Path.resolve
            target = result / ("snapshots/index.json" if damage == "unreadable_index" else entry["path"])
            outside = tmp_path / "outside.pt"
            def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
                normal = Path(outputs._normal_path_text(str(path)))
                if damage == "link_escape" and normal in {target, outside}:
                    pytest.fail("escaped snapshot was opened")
                if damage != "link_escape" and normal == target:
                    raise PermissionError("evidence unreadable")
                return original_open(path, *args, **kwargs)
            monkeypatch.setattr(builtins, "open", guarded_open)
            if damage == "link_escape":
                original_hash = outputs.sha256_file
                def guarded_path_open(path: Path, *args: Any, **kwargs: Any) -> Any:
                    if path in {target, outside}:
                        pytest.fail("escaped snapshot was opened")
                    return original_path_open(path, *args, **kwargs)
                def guarded_hash(path: Any) -> str:
                    if Path(outputs._normal_path_text(str(path))) in {target, outside}:
                        pytest.fail("escaped snapshot was hashed")
                    return original_hash(path)
                monkeypatch.setattr(Path, "open", guarded_path_open)
                monkeypatch.setattr(outputs, "sha256_file", guarded_hash)
                monkeypatch.setattr(runner, "sha256_file", guarded_hash)
                monkeypatch.setattr(measurements, "sha256_file", guarded_hash)
                monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs:
                                    outside if self == target else original_resolve(self, *args, **kwargs))
        if damage in {"index_replace", "snapshot_replace"}:
            target = result / ("snapshots/index.json" if damage == "index_replace" else entry["path"])
            original_bytes = target.read_bytes()
            original_sha256 = hashlib.sha256
            def replace_after_read(data: bytes = b"", **kwargs: Any) -> Any:
                hasher = original_sha256(data, **kwargs)
                if data == original_bytes and not swapped:
                    swapped.append(True)
                    target.write_bytes(b"replacement")
                return hasher
            monkeypatch.setattr(hashlib, "sha256", replace_after_read)
        recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.75})

    swapped: list[bool] = []
    monkeypatch.setattr(runner, "launch_fresh_worker", host_worker)
    if damage == "valid":
        assert runner.run_experiment(source, "outputs/notebooks/test") == result
        assert statuses == ["completed"]
    elif damage in {"index_replace", "snapshot_replace"}:
        from experiments.errors import EvidenceIntegrityError
        try:
            assert runner.run_experiment(source, "outputs/notebooks/test") == result
        except (outputs.ExistingResultError, EvidenceIntegrityError):
            pass
        assert swapped == [True]
    else:
        with pytest.raises(outputs.ExistingResultError):
            runner.run_experiment(source, "outputs/notebooks/test")
        assert "completed" not in statuses
        assert _json(result / "status.json")["failure_stage"] == "output"


@pytest.mark.parametrize("damage", [f"completion_{action}_{field}"
                                    for action in ("missing", "wrong")
                                    for field in ("completed_optimizer_steps", "path", "sha256")])
def test_heldout_index_completion_identity_finalisation(
        repository_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Fresh completion rejects invalid recorder completion identity."""
    test_heldout_fresh_run_experiment_validates_before_completion(repository_root, tmp_path, monkeypatch, damage)


def test_heldout_snapshot_index_provenance_and_hashes_are_finalised(
    repository_root: Path,
) -> None:
    """Held-out producer finalisation records snapshot index provenance."""

    root = _work_dir(repository_root, "training_sections_snapshot_provenance")
    (root / "snapshots").mkdir()
    snapshot_payload = b"snapshotdata"
    (root / "snapshots" / "epoch_001.pt").write_bytes(snapshot_payload)
    snapshot_sha = __import__("hashlib").sha256(snapshot_payload).hexdigest()
    (root / "snapshots" / "index.json").write_text(
        json.dumps(
            {
                    "format": "cat_snapshot_index",
                "producer_seed": 0,
                "resolved_toml_sha256": "a" * 64,
                "snapshots": [
                    {
                            "epoch": 1,
                            "step": 1,
                            "completed_global_step": 1,
                        "path": "snapshots/epoch_001.pt",
                        "byte_length": len(snapshot_payload),
                        "sha256": snapshot_sha,
                        "model_state_sha256": "b" * 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    recorder = _recorder(root, event_capacity=1)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=1)
    recorder.record_snapshot_completion(
        {
                "producer_result": root.as_posix(),
            "resolved_toml_sha256": "a" * 64,
                "epoch": 1,
                "step": 1,
            "path": "snapshots/epoch_001.pt",
            "byte_length": len(snapshot_payload),
            "sha256": snapshot_sha,
            "model_state_sha256": "b" * 64,
        },
        completed_global_step=1,
        checkpoint_id="1",
        cumulative_training_wall_time_seconds=0.25,
        checkpoint_artifact_completion_elapsed_seconds=0.05,
        runtime=None,
    )
    recorder.end_trajectory(outcome="completed")

    recorder.finalize(
        terminal_metadata=_terminal_metadata(),
        terminal_metrics={"validation_accuracy": 0.75},
    )

    provenance = _json(root / "provenance.json")
    assert provenance["heldout_snapshot_index"]["path"] == "snapshots/index.json"
    assert provenance["heldout_snapshot_index"]["snapshot_epochs"] == [1]
    assert provenance["heldout_snapshot_index"]["sha256"] == __import__("hashlib").sha256(
        (root / "snapshots" / "index.json").read_bytes()).hexdigest()
    assert "artifact_hashes" not in provenance


def test_timing_finalization_includes_explicit_resource_summary(
    repository_root: Path,
) -> None:
    root = _work_dir(repository_root, "training_sections_quantum")
    workload = _Workload(planned_steps=1)
    workload.evaluator = lambda: {
        "validation_accuracy": 0.5,
        "_quantum_shots_summary": {
            "format_version": "cat_quantum_shots_summary_v1",
            "quantum_total_shots": 64,
            "shot_reconciliation_passed": True,
        },
    }

    run_training(
        workload=workload,
        batches=[10],
        recorder=_recorder(root, event_capacity=1),
        terminal_metadata=_terminal_metadata(),
    )

    assert _json(root / "shots" / "summary.json")["quantum_total_shots"] == 64
    assert "artifact_hashes" not in _json(root / "provenance.json")


def test_failed_section_closes_transaction_and_does_not_finalize_success(
    repository_root: Path,
) -> None:
    root = _work_dir(repository_root, "training_sections_failed")
    recorder = _recorder(root, event_capacity=1)

    with pytest.raises(RuntimeError, match="intentional loss failure"):
        run_training(
            workload=_Workload(planned_steps=1, fail_step=0),
            batches=[10],
            recorder=recorder,
            terminal_metadata=_terminal_metadata(),
        )

    assert recorder._step_outcomes[0] == "failed"
    assert recorder._section_outcomes[(0, "loss")] == "failed"
    assert recorder._training_flops == 0
    assert recorder._flushed_step_rows == {}
    assert recorder._last_flushed_completed_step == 0
    assert not recorder._active_sections
    assert not recorder._active_steps
    assert not (root / "status.json").exists()


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("missing", ["selection", "diagnostics"])
def test_failed_selection_activity_timing_and_no_rollback(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    """Keep the confirmed timing and partial mutation when a later CAT step fails."""
    from experiments.config import load_and_validate_config

    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml"
    )
    workload = _Workload(planned_steps=2)
    parameter = torch.nn.Parameter(torch.zeros(1))
    workload.model = SimpleNamespace(parameters=lambda: iter((parameter,)))
    workload.completed_work_counts = lambda _batch: (1, 0)
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload, config=config)
    primary = RuntimeError("injected second-step failure")
    bindings: list[object] = []
    captures: list[int] = []
    aborted: list[bool] = []
    original_capture = recorder.capture_cat_step
    original_abort = recorder.abort_active_ranges

    def bind(capacity: int, *, energy_applicable: bool = False, **_kwargs: object) -> None:
        """Observe the setup-only scalar boundary without allocating CUDA storage."""
        assert energy_applicable is False
        bindings.append(capacity)

    def capture(*, step: int, runtime: object, selection: object) -> None:
        """Forward the actual CAT activity capture within the observed section."""
        assert (step, "observe_active") in recorder._active_sections
        captures.append(step)
        original_capture(step=step, runtime=runtime, selection=selection)

    def abort() -> None:
        """Observe and delegate the training-owned failed-range cleanup."""
        assert recorder._step_outcomes[1] == "failed"
        assert (1, "apply_update") in recorder._active_sections
        assert (1, "apply_update") not in recorder._section_outcomes
        original_abort()
        assert not recorder._active_steps and not recorder._active_sections
        aborted.append(True)

    monkeypatch.setattr(recorder, "bind_cat_capacity", bind)
    monkeypatch.setattr(recorder, "capture_cat_step", capture)
    monkeypatch.setattr(recorder, "abort_active_ranges", abort)

    class HostCAT:
        """Represent the public device boundary while using real recorder sections."""

        def __init__(self) -> None:
            self.recorder = recorder
            self._recorder = recorder
            self.last_selection = None if missing == "selection" else SimpleNamespace(diagnostics=None)
            self.last_estimate = None
            self.last_flop_facts = None
            self.completed_global_step = -1
            self.first_failed_step = -1

        def step(self, batch: object, *, global_step: int) -> SimpleNamespace:
            del batch
            recorder.begin_step(global_step)
            try:
                for section in CANONICAL_SECTION_IDS:
                    recorder.begin_section(section, global_step)
                    if section == "apply_update":
                        with torch.no_grad():
                            parameter.add_(1)
                        if global_step == 1:
                            raise primary
                    if section == "observe_active":
                        recorder.capture_cat_step(step=global_step, runtime=self, selection=self.last_selection)
                    recorder.end_section(section, global_step, outcome="completed")
                recorder.end_step(global_step, outcome="completed")
                self.completed_global_step = global_step
            except BaseException:
                recorder.end_step(global_step, outcome="failed")
                self.first_failed_step = global_step
                raise
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)

        def selected_index_capacity(self) -> int:
            """Provide the CAT-owned scalar staging capacity."""
            return 0

        def _selected_energy_telemetry(self) -> tuple[object, object, object, object, object]:
            return (None, None, None, None, None)

        def report(self) -> dict[str, object]:
            return {"completed_global_step": self.completed_global_step + 1,
                    "first_failed_step": self.first_failed_step,
                    "runtime_error": None, "estimator_error": None,
                    "selection": {"selected_index_capacity": 0, "energy_applicable": False}}

    runtime = HostCAT()
    with pytest.raises(RuntimeError) as caught:
        run_training(workload=workload, batches=[0, 1], recorder=recorder,
                     cat_step=runtime, planned_steps=2)
    assert caught.value is primary
    assert bindings == [0] and captures == [0] and aborted == [True]
    assert parameter.item() == 2
    assert recorder._step_outcomes[0] == "completed"
    assert recorder._step_outcomes[1] == "failed"
    assert 0 not in recorder._flushed_step_rows
    assert 1 not in recorder._flushed_step_rows
    assert recorder._step_activity[0]["realised_active_coordinate_count"] is None


def test_event_ring_exhaustion_fails_loudly(repository_root: Path) -> None:
    root = _work_dir(repository_root, "training_sections_capacity")

    with pytest.raises(RuntimeError, match="ordinary event ring.*unflushed"):
        run_training(
            workload=_Workload(planned_steps=2),
            batches=[10, 20],
            recorder=_recorder(root, event_capacity=1),
            terminal_metadata=_terminal_metadata(),
        )


@pytest.mark.parametrize("fail_second", [False, True])
def test_host_lre_prefix_consumer_checkpoint_and_finalize(tmp_path: Path, fail_second: bool) -> None:
    from cat.flops import LowRankFlopFactError

    def provider(*, step: int, **kwargs: object) -> StepFlops:
        if step == 1 and fail_second:
            raise LowRankFlopFactError("step one facts invalid")
        return _step_flops(3 + step)

    workload = SimpleNamespace(model=_public_model(1), step_flops=provider)
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder._step_activity[0] = {"realised_active_coordinate_count": 1,
        "realised_dormant_coordinate_count": 0, "realised_forced_coordinate_count": 0}
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()))
    recorder.record_diagnostic_metric_row({"completed_global_step": 1, "validation_accuracy": 0.7})
    _record_completed_step(recorder, 1)
    recorder.record_calculated_step_flops(step=1, examples=1, runtime=None)
    recorder.record_diagnostic_metric_row({"completed_global_step": 2, "validation_accuracy": 0.75})
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    metrics = _jsonl(tmp_path / "metrics.jsonl")
    steps = _jsonl(tmp_path / "steps.jsonl")
    summary = _json(tmp_path / "summary.json")
    assert [row["global_step"] for row in steps] == [0, 1]
    assert metrics[0]["cumulative_training_flops_at_checkpoint"] == 3
    assert metrics[1]["cumulative_training_flops_at_checkpoint"] == (None if fail_second else 7)
    assert summary["checks"]["flops"]["state"] == ("error" if fail_second else "ok")
    assert summary["checks"]["quality"]["state"] == "ok"


@pytest.mark.parametrize("bad_value", [-1, 2**63])
@pytest.mark.parametrize("deferred", [False, True])
def test_numeric_flop_error_preserves_completed_trajectory(
        tmp_path: Path, bad_value: int, deferred: bool,
) -> None:
    """Invalid FLOP counts do not invalidate completed scientific steps."""

    from cat.flops import checked_int64

    def provider(*, step: int, **kwargs: object) -> StepFlops:
        if step == 1:
            checked_int64(bad_value, "example_flops")
        return _step_flops(3)

    workload = SimpleNamespace(model=_public_model(1), step_flops=provider)
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        selection = None
        if step == 1 and deferred:
            recorder._step_activity[step] = {
                "realised_active_coordinate_count": 1,
                "realised_dormant_coordinate_count": 0,
                "realised_forced_coordinate_count": 0,
            }
            selection = SimpleNamespace(diagnostics=SimpleNamespace())
        recorder.record_calculated_step_flops(
            step=step, examples=1, runtime=None, selection=selection,
        )
        recorder.record_diagnostic_metric_row(
            {"completed_global_step": step + 1, "validation_accuracy": 0.7},
        )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    summary = _json(tmp_path / "summary.json")
    rows = _jsonl(tmp_path / "steps.jsonl")
    metrics = _jsonl(tmp_path / "metrics.jsonl")
    assert summary["completed_training_steps"] == 2
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["flops"]["state"] == "error"
    assert summary["flops"]["training_flops"] is None
    assert rows[1]["step_flops"] is None
    assert set(rows[1]["section_flops"]) == set(CANONICAL_SECTION_IDS)
    assert all(value is None for value in rows[1]["section_flops"].values())
    assert metrics[0]["cumulative_training_flops_at_checkpoint"] == 3
    assert metrics[1]["cumulative_training_flops_at_checkpoint"] is None
    error = summary["checks"]["flops"]["errors"][0]
    assert error["global_step"] == 1
    assert error["field"] == "example_flops"
    assert error["observed"] == bad_value


@pytest.mark.parametrize("legacy_kind", ["lowrank", "temporal"])
@pytest.mark.parametrize("partial_first", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_mixed_flop_errors_preserve_confirmed_evidence(
        tmp_path: Path, legacy_kind: str, partial_first: bool, deferred: bool,
) -> None:
    """Every confirmed error and independently valid step survives finalisation."""

    from cat.flops import LowRankFlopFactError, TemporalFlopFactError, build_partial_step_flops

    partial_step, legacy_step = (1, 2) if partial_first else (2, 1)

    def provider(*, step: int, **kwargs: object) -> Any:
        if step == partial_step:
            return build_partial_step_flops(
                operation_flops={"update": 7}, operation_sections={"update": "apply_update"},
                complete_sections=tuple(section for section in CANONICAL_SECTION_IDS if section != "exact_values"),
                missing_components=(("backward", "exact_values", "missing facts"),),
                physical_norm_flops=0,
            )
        if step == legacy_step:
            error = LowRankFlopFactError if legacy_kind == "lowrank" else TemporalFlopFactError
            raise error("missing legacy facts")
        return _step_flops(3)

    recorder = _recorder(tmp_path, event_capacity=4,
                         workload=SimpleNamespace(model=_public_model(1), step_flops=provider))
    recorder.begin_trajectory()
    for step in range(4):
        _record_completed_step(recorder, step)
        selection = None
        if deferred and step in (partial_step, legacy_step):
            recorder._step_activity[step] = {
                "realised_active_coordinate_count": 1,
                "realised_dormant_coordinate_count": 0,
                "realised_forced_coordinate_count": 0,
            }
            selection = SimpleNamespace(diagnostics=SimpleNamespace())
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None, selection=selection)
        recorder.record_diagnostic_metric_row(
            {"completed_global_step": step + 1, "validation_accuracy": 0.7},
        )
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    summary = _json(tmp_path / "summary.json")
    steps = _jsonl(tmp_path / "steps.jsonl")
    metrics = _jsonl(tmp_path / "metrics.jsonl")
    assert summary["completed_training_steps"] == 4
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["flops"]["training_flops"] is None
    assert summary["flops"]["optimizer_flops"] is None
    assert steps[partial_step]["optimizer_flops"] == 7
    assert steps[legacy_step]["optimizer_flops"] is None
    assert steps[3]["step_flops"] == 3
    assert metrics[0]["cumulative_training_flops_at_checkpoint"] == 3
    assert all(row["cumulative_training_flops_at_checkpoint"] is None for row in metrics[1:])
    assert {error["global_step"] for error in summary["checks"]["flops"]["errors"]} == {
        partial_step, legacy_step,
    }


def test_missing_flop_row_does_not_produce_complete_total(tmp_path: Path) -> None:
    """A confirmed step without provider evidence cannot be omitted from totals."""
    def provider(*, step: int, **kwargs: object) -> Any:
        return _step_flops(3) if step == 0 else None

    recorder = _recorder(tmp_path, event_capacity=2,
                         workload=SimpleNamespace(model=_public_model(1), step_flops=provider))
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None)
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    summary = _json(tmp_path / "summary.json")
    steps = _jsonl(tmp_path / "steps.jsonl")
    assert [row["step_flops"] for row in steps] == [3, None]
    assert summary["flops"]["training_flops"] is None
    assert summary["checks"]["flops"]["state"] == "error"


def test_cumulative_flop_overflow_preserves_completed_steps(tmp_path: Path) -> None:
    """A cumulative overflow is measurement evidence, not a training failure."""
    maximum = (1 << 63) - 1
    recorder = _recorder(tmp_path, event_capacity=2, workload=_flop_provider((maximum, 1)))
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None)
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    summary = _json(tmp_path / "summary.json")
    steps = _jsonl(tmp_path / "steps.jsonl")
    assert [row["step_flops"] for row in steps] == [maximum, 1]
    assert summary["completed_training_steps"] == 2
    assert summary["flops"]["training_flops"] is None
    assert summary["checks"]["flops"]["state"] == "error"
    assert summary["checks"]["quality"]["state"] == "ok"


def test_lre_observation_error_preserves_later_confirmed_flops(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An observation error affects its own step without suppressing the next one."""
    from cat.flops import LowRankFlopFactError

    recorder = _recorder(tmp_path, event_capacity=2, workload=_flop_provider((3, 4)))
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None)
    visited: list[int] = []

    def materialise(steps: list[int]) -> None:
        visited.extend(steps)
        if steps == [0]:
            raise LowRankFlopFactError("missing observation")

    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", materialise)
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    steps = _jsonl(tmp_path / "steps.jsonl")
    summary = _json(tmp_path / "summary.json")
    assert visited == [0, 1]
    assert [row["global_step"] for row in steps] == [0, 1]
    assert steps[0]["step_flops"] == 3
    assert steps[1]["step_flops"] == 4
    assert summary["flops"]["training_flops"] is None
    assert summary["checks"]["flops"]["errors"][0]["global_step"] == 0


def test_host_lre_prefix_consumer_failed_unconfirmed_completed_suffix(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=2, workload=_flop_provider((3, 4)))
    recorder.bind_execution_report(lambda: {"completed_global_step": 1})
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None)
    recorder.end_trajectory(outcome="failed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    steps = _jsonl(tmp_path / "steps.jsonl")
    summary = _json(tmp_path / "summary.json")
    assert [row["global_step"] for row in steps] == [0]
    assert summary["completed_training_steps"] == 1
    assert not recorder._step_slots
    assert not recorder._deferred_calculated_step_flops


def test_host_lre_prefix_confirmed_work_excludes_suffix(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=2, workload=_flop_provider((3, 4)))
    recorder.bind_execution_report(lambda: {"completed_global_step": 1})
    recorder.begin_trajectory()
    for step, examples, tokens in ((0, 2, 5), (1, 7, 11)):
        _record_completed_step(recorder, step, record_work=False)
        recorder.record_completed_work(step=step, examples=examples, tokens=tokens)
        recorder.record_calculated_step_flops(step=step, examples=examples, runtime=None)
    recorder.end_trajectory(outcome="failed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    summary = _json(tmp_path / "summary.json")
    wall = summary["training_wall_time_seconds"]
    assert summary["throughput_examples_per_second"] == pytest.approx(2 / wall)
    assert summary["throughput_tokens_per_second"] == pytest.approx(5 / wall)
    assert [row["global_step"] for row in _jsonl(tmp_path / "steps.jsonl")] == [0]


@pytest.mark.parametrize("deferred_step", [0, 1])
def test_host_lre_prefix_real_mnist_provider_both_orders(tmp_path: Path, deferred_step: int) -> None:
    from functools import partial
    from cat.flops import complete_linear_step_flops
    from experiments.workloads.mnist import _linear_image_flop_provider

    config = SimpleNamespace(cat=None, optimizer=SimpleNamespace(rule="sgd"),
                             training=SimpleNamespace(precision=SimpleNamespace(policy="fp32")))
    model = SimpleNamespace(linear=SimpleNamespace(in_features=3, out_features=2, bias=None))
    provider = partial(_linear_image_flop_provider, config=config, model=model, coordinate_count=6,
                       unit_ids=("linear:linear_row:0", "linear:linear_row:1"))
    workload = SimpleNamespace(model=_public_model(6), step_flops=provider)
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        recorder._step_activity[step] = {"realised_active_coordinate_count": 6,
            "realised_dormant_coordinate_count": 0, "realised_forced_coordinate_count": 0}
        selection = SimpleNamespace(diagnostics=SimpleNamespace()) if step == deferred_step else None
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None, selection=selection)
    recorder.record_diagnostic_metric_row({"completed_global_step": 2, "validation_accuracy": 0.7})
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    expected = complete_linear_step_flops(batch=1, input_width=3, output_width=2, active_rows=2,
        estimator="zero", dense=True, bias=False, update_rule="sgd", mixed_precision_unscale=False).step_flops
    assert expected == 49
    metrics = _jsonl(tmp_path / "metrics.jsonl")
    assert metrics[0]["cumulative_training_flops_at_checkpoint"] == 2 * expected
    assert [row["global_step"] for row in _jsonl(tmp_path / "steps.jsonl")] == [0, 1]
    assert _json(tmp_path / "summary.json")["checks"]["flops"]["state"] == "ok"


def test_host_lre_prefix_missing_work_fails_before_flush(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=2, workload=_flop_provider((3, 4)))
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step, record_work=False)
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None)
    recorder.record_completed_work(step=0, examples=0, tokens=0)
    with pytest.raises(RuntimeError, match="completed work"):
        recorder._flush_completed_prefix(2, synchronize=False)
    assert recorder._last_flushed_completed_step == 0
    assert recorder._training_flops == 0
    assert recorder._step_slots == {0: 0, 1: 1}


def test_host_lre_prefix_work_rejects_out_of_order(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step, record_work=False)
    with pytest.raises(ValueError, match="order"):
        recorder.record_completed_work(step=1, examples=1)
    assert not recorder._pending_completed_work


@pytest.mark.parametrize(("invalid_step", "deferred_step"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_host_lre_prefix_real_mnist_factual_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  invalid_step: int, deferred_step: int) -> None:
    from functools import partial
    from experiments.workloads import mnist

    config = load_and_validate_config("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    monkeypatch.setattr(mnist, "_cat_rank", lambda config: 1)
    model = SimpleNamespace(linear=SimpleNamespace(in_features=3, out_features=2, bias=None))
    provider = partial(mnist._linear_image_flop_provider, config=config, model=model, coordinate_count=6,
                       unit_ids=("linear:linear_row:0", "linear:linear_row:1"))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=mnist.estimator_options(config)))
    workload = SimpleNamespace(model=_public_model(6), step_flops=provider)
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    recorder.begin_trajectory()
    for step in (0, 1):
        _record_completed_step(recorder, step)
        recorder._step_activity[step] = {"realised_active_coordinate_count": 3,
            "realised_dormant_coordinate_count": 3, "realised_forced_coordinate_count": 0,
            "aggregate_ids_selected": ("linear:linear_row:0",)}
        facts = {"retained_rank": 0, "projection_count": int(step != invalid_step),
                 "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)}
        query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
        estimate = SimpleNamespace(lre_observe_facts=facts, lre_query_facts=query)
        selection = SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=3,
            selected_unit_ids=("linear:linear_row:0",))) if step == deferred_step else None
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime,
                                               selection=selection, estimate=estimate)
        recorder.record_diagnostic_metric_row({"completed_global_step": step + 1, "validation_accuracy": 0.7})
    recorder.end_trajectory(outcome="completed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    rows = _jsonl(tmp_path / "metrics.jsonl")
    summary = _json(tmp_path / "summary.json")
    assert summary["checks"]["flops"]["state"] == "error"
    assert summary["checks"]["quality"]["state"] == "ok"
    assert rows[invalid_step]["cumulative_training_flops_at_checkpoint"] is None
    if invalid_step == 1:
        assert rows[0]["cumulative_training_flops_at_checkpoint"] > 0
    assert [row["global_step"] for row in _jsonl(tmp_path / "steps.jsonl")] == [0, 1]

@pytest.mark.parametrize("examples,tokens", [(-1, 0), (0, -1), (True, 0), (0, False), (1.5, 0), (0, "1")])
def test_host_lre_prefix_invalid_work_is_atomic(tmp_path: Path, examples: object, tokens: object) -> None:
    """Invalid counts cannot alter pending work or prefix state."""
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0, record_work=False)
    with pytest.raises(ValueError, match="nonnegative integers"):
        recorder.record_completed_work(step=0, examples=examples, tokens=tokens)
    assert recorder._pending_completed_work == {}
    assert recorder._completed_examples == recorder._completed_tokens == 0
    assert recorder._last_flushed_completed_step == 0
    assert recorder._step_slots == {0: 0}


def test_host_lre_prefix_duplicate_work_is_atomic(tmp_path: Path) -> None:
    """A duplicate cannot replace valid zero counts or release the slot."""
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0, record_work=False)
    recorder.record_completed_work(step=0, examples=0, tokens=0)
    with pytest.raises(ValueError, match="already recorded"):
        recorder.record_completed_work(step=0, examples=9, tokens=9)
    assert recorder._pending_completed_work == {0: (0, 0)}
    assert recorder._completed_examples == recorder._completed_tokens == 0
    assert recorder._last_flushed_completed_step == 0
    assert recorder._step_slots == {0: 0}


@pytest.mark.parametrize("confirmed", [0, 1, 2])
def test_host_lre_prefix_failed_work_boundaries(tmp_path: Path, confirmed: int) -> None:
    """Failure retains exactly the work in the reported completed prefix."""
    recorder = _recorder(tmp_path, event_capacity=2, workload=_flop_provider((3, 4)))
    recorder.bind_execution_report(lambda: {"completed_global_step": confirmed})
    recorder.begin_trajectory()
    for step, examples, tokens in ((0, 2, 5), (1, 7, 11)):
        _record_completed_step(recorder, step, record_work=False)
        recorder.record_completed_work(step=step, examples=examples, tokens=tokens)
        recorder.record_calculated_step_flops(step=step, examples=examples, runtime=None)
    recorder.end_trajectory(outcome="failed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    summary = _json(tmp_path / "summary.json")
    wall = summary["training_wall_time_seconds"]
    expected_examples = (0, 2, 9)[confirmed]
    expected_tokens = (0, 5, 16)[confirmed]
    assert summary["completed_training_steps"] == confirmed
    assert summary["throughput_examples_per_second"] == (pytest.approx(expected_examples / wall) if confirmed else None)
    assert summary["throughput_tokens_per_second"] == (pytest.approx(expected_tokens / wall) if confirmed else None)
    steps_path = tmp_path / "steps.jsonl"
    if confirmed:
        assert [row["global_step"] for row in _jsonl(steps_path)] == list(range(confirmed))
    else:
        assert not steps_path.exists()
    assert recorder._completed_examples == expected_examples
    assert recorder._completed_tokens == expected_tokens
    assert not recorder._pending_completed_work and not recorder._step_slots


def test_host_lre_prefix_checkpoint_then_failure(tmp_path: Path) -> None:
    """A checkpoint stays fixed while a later failed prefix is reconciled."""
    confirmed = {"step": 1}
    recorder = _recorder(tmp_path, event_capacity=3, workload=_flop_provider((3, 4, 5)))
    recorder.bind_execution_report(lambda: {"completed_global_step": confirmed["step"]})
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0, record_work=False)
    recorder.record_completed_work(step=0, examples=2, tokens=5)
    recorder.record_calculated_step_flops(step=0, examples=2, runtime=None)
    recorder.record_diagnostic_metric_row({"completed_global_step": 1, "validation_accuracy": 0.7})
    for step, examples, tokens in ((1, 7, 11), (2, 13, 17)):
        _record_completed_step(recorder, step, record_work=False)
        recorder.record_completed_work(step=step, examples=examples, tokens=tokens)
        recorder.record_calculated_step_flops(step=step, examples=examples, runtime=None)
    confirmed["step"] = 2
    recorder.end_trajectory(outcome="failed")
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.8})
    metrics = _jsonl(tmp_path / "metrics.jsonl")
    summary = _json(tmp_path / "summary.json")
    wall = summary["training_wall_time_seconds"]
    assert metrics[0]["completed_global_step"] == 1
    assert metrics[0]["cumulative_training_flops_at_checkpoint"] == 3
    assert [row["global_step"] for row in _jsonl(tmp_path / "steps.jsonl")] == [0, 1]
    assert summary["completed_training_steps"] == 2
    assert summary["throughput_examples_per_second"] == pytest.approx(9 / wall)
    assert summary["throughput_tokens_per_second"] == pytest.approx(16 / wall)
    assert recorder._completed_examples == 9 and recorder._completed_tokens == 16
    assert not recorder._pending_completed_work and not recorder._step_slots

@pytest.mark.parametrize("fail", [False, True])
def test_host_lre_prefix_cat_dispatch_records_work(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    """CAT dispatch records work and retains the reported prefix after failure."""
    workload = _flop_provider((3, 4))
    workload.metadata = {}
    workload.record_completed_cat_step = lambda **_kwargs: None
    workload.completed_work_counts = lambda batch: batch
    workload.evaluator = lambda: {"validation_accuracy": 0.8}
    workload.evaluate_after_training_range = lambda **kwargs: {}
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    monkeypatch.setattr(recorder, "_selected_index_capacity", lambda runtime: 0)
    recorded: list[tuple[int, int, int]] = []
    record_work = recorder.record_completed_work
    def record(*, step: int, examples: int, tokens: int) -> None:
        recorded.append((step, examples, tokens))
        record_work(step=step, examples=examples, tokens=tokens)
    monkeypatch.setattr(recorder, "record_completed_work", record)

    class Cat:
        """Provide a host CAT boundary with the real recorder lifecycle."""
        def __init__(self) -> None:
            self.recorder = recorder
            self._recorder = recorder
            self.last_selection = None
            self.last_estimate = None
            self.last_flop_facts = None
            self.completed = -1
        def step(self, batch: object, *, global_step: int) -> SimpleNamespace:
            _record_completed_step(recorder, global_step, record_work=False)
            self.completed = global_step
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)
        def report(self) -> dict[str, object]:
            return {"completed_global_step": (min(self.completed, 0) + 1) if fail else self.completed,
                    "first_failed_step": 1 if fail and self.completed == 1 else -1,
                    "runtime_error": None, "estimator_error": None}

    cat = Cat()
    kwargs = dict(workload=workload, batches=[(2, 5), (7, 11)], recorder=recorder,
                  cat_step=cat, planned_steps=2, terminal_metadata=_terminal_metadata())
    if fail:
        with pytest.raises(RuntimeError, match="CAT trajectory failed at step 1"):
            run_training(**kwargs)
        assert recorder._last_flushed_completed_step == 0
        assert recorder._completed_examples == 0 and recorder._completed_tokens == 0
        assert set(recorder._pending_completed_work) == {0, 1}
        assert not (tmp_path / "summary.json").exists()
    else:
        run_training(**kwargs)
        summary = _json(tmp_path / "summary.json")
        wall = summary["training_wall_time_seconds"]
        assert summary["completed_training_steps"] == 2
        assert summary["throughput_examples_per_second"] == pytest.approx(9 / wall)
        assert summary["throughput_tokens_per_second"] == pytest.approx(16 / wall)
        assert [row["global_step"] for row in _jsonl(tmp_path / "steps.jsonl")] == [0, 1]
    assert recorded == [(0, 2, 5), (1, 7, 11)]


@pytest.mark.parametrize(("failed_step", "checkpoint"), [(0, False), (0, True), (1, False)])
@pytest.mark.parametrize("layer", [0, 1])
def test_host_wikitext_activity_training_route_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_step: int, layer: int, checkpoint: bool
) -> None:
    """The ordinary CAT loop retains only the prefix before a staged route failure."""
    workload = _flop_provider((3, 4))
    workload.metadata = {}
    workload.completed_work_counts = lambda batch: batch
    evaluated: list[bool] = []
    workload.evaluator = lambda: evaluated.append(True) or {}
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload)
    monkeypatch.setattr(recorder, "_selected_index_capacity", lambda runtime: 0)

    def stage(_workload: object, _batch: object, *, selection: object, global_step: int) -> None:
        status = torch.zeros(2, dtype=torch.int32)
        if global_step >= failed_step:
            status[layer] = 105
        recorder._language_activity_rows.append({
            "global_step": global_step, "routing_status": status,
            "materialised_activity": {"global_step": global_step},
        })

    monkeypatch.setattr(recorder, "record_language_activity", stage)

    class Cat:
        def __init__(self) -> None:
            self.recorder = recorder
            self._recorder = recorder
            self.last_selection = None
            self.last_estimate = None
            self.last_flop_facts = None
            self.submitted = -1

        def step(self, batch: object, *, global_step: int) -> SimpleNamespace:
            _record_completed_step(recorder, global_step, record_work=False)
            self.submitted = global_step
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)

        def report(self) -> dict[str, object]:
            failed = self.submitted >= failed_step
            return {"completed_global_step": min(self.submitted, failed_step - 1) + 1,
                    "first_failed_step": failed_step if failed else -1,
                    "runtime_error": 105 if failed else None, "estimator_error": None}

    written: list[bool] = []
    def snapshot_writer(**_kwargs: object) -> dict[str, object]:
        written.append(True)
        return {}

    with pytest.raises(RuntimeError, match=rf"CAT trajectory failed at step {failed_step}.*runtime_error=105"):
        run_training(workload=workload, batches=[(2, 5), (7, 11)], recorder=recorder,
                     cat_step=Cat(), planned_steps=2, terminal_metadata=_terminal_metadata(),
                     snapshot_after_steps={1: "step_1"} if checkpoint else {},
                     snapshot_writer=snapshot_writer if checkpoint else None)
    assert recorder._last_flushed_completed_step == failed_step
    assert failed_step in recorder._step_slots
    activity_steps = [row["global_step"] for row in recorder._language_activity_rows]
    assert activity_steps[: failed_step + 1] == list(range(failed_step + 1))
    assert not written and not evaluated and not (tmp_path / "summary.json").exists()


def _build_with_route_fault(builder: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any],
                            namespace: Any, make_fault: Callable[[Any], Any],
                            monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build first so the real workload registers the operation before wrapping it."""
    workload = builder(*args, **kwargs)
    original = namespace.moe_route_activity_out
    monkeypatch.setattr(namespace, "moe_route_activity_out", make_fault(original))
    return workload


def test_host_wikitext_activity_installs_fault_after_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh namespace is read only after the workload builder registers the operation."""
    namespace = SimpleNamespace()
    events: list[str] = []

    def original() -> str:
        events.append("original")
        return "native"

    def builder() -> str:
        assert not hasattr(namespace, "moe_route_activity_out")
        namespace.moe_route_activity_out = original
        events.append("built")
        return "workload"

    def make_fault(operation: Callable[[], str]) -> Callable[[], str]:
        events.append("wrapped")
        assert operation is original
        return lambda: operation()

    assert _build_with_route_fault(builder, (), {}, namespace, make_fault, monkeypatch) == "workload"
    assert namespace.moe_route_activity_out() == "native"
    assert events == ["built", "wrapped", "original"]


_LOWRANK_COMMITTED_FIELDS = (
    "mu", "D", "U_storage", "factor_width", "observation_count_device",
    "observe_i64", "observe_f64", "rank_projection_block_fidelity", "history_count",
    "history_epoch", "history_sequence_base", "history_sequence", "history_negative_rows",
)


def _lowrank_committed_tensors(estimator: Any) -> tuple[torch.Tensor, ...]:
    """Return the statistical state and successful observation evidence in commit order."""
    return tuple(getattr(estimator, name) for name in _LOWRANK_COMMITTED_FIELDS)


@pytest.mark.parametrize("changed", ["factor_width", "observe_i64", "history_sequence"])
def test_host_wikitext_activity_committed_state_detects_changes(changed: str) -> None:
    """The failure comparison includes rank, observation counters and history."""
    assert set(_LOWRANK_COMMITTED_FIELDS) == {
        "mu", "D", "U_storage", "factor_width", "observation_count_device", "observe_i64",
        "observe_f64", "rank_projection_block_fidelity", "history_count", "history_epoch",
        "history_sequence_base", "history_sequence", "history_negative_rows",
    }
    estimator = SimpleNamespace(**{name: torch.zeros(1) for name in _LOWRANK_COMMITTED_FIELDS})
    before = tuple(value.clone() for value in _lowrank_committed_tensors(estimator))
    getattr(estimator, changed).fill_(1)
    after = _lowrank_committed_tensors(estimator)
    differences = [name for name, previous, current in zip(_LOWRANK_COMMITTED_FIELDS, before, after, strict=True)
                   if not torch.equal(previous, current)]
    assert differences == [changed]


@pytest.mark.cuda
@pytest.mark.parametrize("condition", ["sparse_cat", "baseline_cpp", "baseline_torch"])
@pytest.mark.parametrize("failed_step", [0, 200])
@pytest.mark.parametrize("layer", [0, 1])
def test_wikitext_activity_cuda_ordinary_route_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str, failed_step: int, layer: int
) -> None:
    """The real worker reports route failure and guards native state at its boundary."""
    from experiments import runner
    from experiments.workloads import wikitext2

    original_build = runner._build_workload
    original_owner = wikitext2.build_native_full_control_state
    original_dense = training._run_step_transaction
    original_cat = training.CATTrainingStep.step
    observed: dict[str, object] = {"step": -1, "layer": 0}

    def build(*args: object, **kwargs: object) -> object:
        workload = _build_with_route_fault(original_build, args, kwargs, torch.ops.CAT, make_fault, monkeypatch)
        observed["workload"] = workload
        return workload

    def native_owner(*args: object, **kwargs: object) -> object:
        owner = original_owner(*args, **kwargs)
        observed["owner"] = owner
        return owner

    def tensors() -> list[torch.Tensor]:
        workload = observed["workload"]
        values = list(workload.model.parameters())
        runtime = workload.cat_step
        if runtime is not None:
            estimator = getattr(runtime, "_estimator", getattr(runtime, "estimator", None))
            optimiser = getattr(runtime, "_optimiser", getattr(runtime, "optimiser", None))
            values.extend(_lowrank_committed_tensors(estimator))
            values.append(runtime._completed_step_device)
            values.extend(optimiser.first_moments)
            values.extend(optimiser.second_moments)
        elif condition == "baseline_cpp":
            optimiser = observed["owner"].optimizer_applier
            values.extend(optimiser.first_moments)
            values.extend(optimiser.second_moments)
        return values

    def before(step: int) -> None:
        observed["step"] = step
        observed["layer"] = 0
        if step == failed_step:
            observed["before"] = [value.detach().clone() for value in tensors()]

    def after(step: int) -> None:
        if step == failed_step:
            observed["after"] = [value.detach().clone() for value in tensors()]
            runtime = observed["workload"].cat_step
            if runtime is not None:
                observed["dormant"] = runtime._last_selection.dormant_count.detach().clone()

    def dense(*args: object, **kwargs: object) -> object:
        step = int(kwargs["step"])
        before(step)
        result = original_dense(*args, **kwargs)
        after(step)
        return result

    def cat_step(self: object, batch: object, *, global_step: int, recorder: object = None,
                 federated: bool = False) -> object:
        before(global_step)
        result = original_cat(self, batch, global_step=global_step, recorder=recorder,
                              federated=federated)
        after(global_step)
        return result

    def make_fault(original: Any) -> Callable[..., None]:
        def inject(pre: torch.Tensor, post: torch.Tensor, output: torch.Tensor, status: torch.Tensor) -> None:
            current_layer = int(observed["layer"])
            observed["layer"] = current_layer + 1
            if observed["step"] == failed_step and current_layer == layer:
                pre = pre.clone()
                pre[0, 0] = 4
                observed["injected"] = True
            original(pre, post, output, status)
        return inject

    def launch(*, resolved_toml_path: Path, result_dir: Path, evidence_mode: object,
               source_config_path: Path | None = None, bindings_path: Path | None = None,
               **_kwargs: object) -> None:
        observed["result_dir"] = result_dir
        runner.run_worker(resolved_toml=resolved_toml_path, result_dir=result_dir, evidence_mode=evidence_mode,
                          source_config=source_config_path, bindings_path=bindings_path)

    monkeypatch.setattr(runner, "_build_workload", build)
    monkeypatch.setattr(wikitext2, "build_native_full_control_state", native_owner)
    monkeypatch.setattr(training, "_run_step_transaction", dense)
    monkeypatch.setattr(training.CATTrainingStep, "step", cat_step)
    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    source = Path(f"configs/test-suite/moe_wikitext2/activity_{condition}/experiment.toml")
    with pytest.raises(RuntimeError, match=rf"step {failed_step}.*(?:runtime_error=105|layer {layer}, code 105)"):
        runner.run_experiment(source, tmp_path / "results")
    assert observed.get("injected") is True
    result_dir = observed["result_dir"]
    status = _json(result_dir / "status.json")
    assert status["state"] == "failed"
    assert status["completed_global_step"] == failed_step - 1
    assert f"step {failed_step}" in status["exception_message"]
    assert ("runtime_error=105" in status["exception_message"]
            or f"layer {layer}, code 105" in status["exception_message"])
    if condition != "baseline_torch":
        for previous, current in zip(observed["before"], observed["after"], strict=True):
            assert torch.equal(previous, current)
    if condition == "sparse_cat" and failed_step == 200:
        assert int(observed["dormant"].item()) > 0
    assert (result_dir / "summary.json").exists() is (condition == "sparse_cat")
    index = result_dir / "snapshots/index.json"
    if failed_step == 0:
        assert not index.exists()
    else:
        assert [entry["step"] for entry in _json(index)["snapshots"]] == list(range(3, 201, 3))


@pytest.mark.cuda
@pytest.mark.parametrize("condition", ["sparse_cat", "baseline_cpp", "baseline_torch"])
def test_wikitext_activity_cuda_ordinary_pending_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str
) -> None:
    """The worker retains independent route and selector facts across slot reuse."""
    import math
    from experiments import runner

    captured: list[dict[str, object]] = []
    joins: list[int] = []
    checkpoints: list[tuple[int, object]] = []
    retained: dict[str, object] = {}
    original_build = runner._build_workload
    original_capture = UnifiedMeasurements.record_language_activity
    original_sync = UnifiedMeasurements._synchronize

    def synchronise(self: UnifiedMeasurements) -> None:
        joins.append(len(captured))
        original_sync(self)

    def capture(self: UnifiedMeasurements, owner: object, batch: object, *,
                selection: object, global_step: int) -> None:
        original_capture(self, owner, batch, selection=selection, global_step=global_step)
        if global_step == 3:
            retained["rows"] = [dict(row) for row in self._language_activity_rows[:3]]
            retained["recorder"] = self
        elif global_step > 3:
            assert self._language_activity_rows[:3] == retained["rows"]
        row = self._language_activity_rows[-1]
        mask = row.get("selected_unit_mask")
        stream = torch.cuda.current_stream()
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        captured.append({"slot": self._step_slots[global_step], "joins": len(joins), "event": event,
                         "pending": tuple(sorted(self._step_slots)),
                         "stream": stream,
                         "counts": torch.stack(row["routing_counts"]).clone(),
                         "facts": torch.stack(row["routing_activity"]).clone(),
                         "mask": mask.clone() if isinstance(mask, torch.Tensor) else mask,
                         "dormant": (selection.dormant_count.detach().clone()
                                     if selection is not None else None),
                         "unit_ids": row["unit_ids"], "token_count": row["token_count"],
                         "expert_total": row["eligible_expert_count"]})
        for value in owner.model.routing_counts + owner.model.routing_activity:
            value.fill_(-99)
        if selection is not None and selection.diagnostics.selected_unit_mask_device is not None:
            selection.diagnostics.selected_unit_mask_device.zero_()

    def build(*args: object, **kwargs: object) -> object:
        workload = original_build(*args, **kwargs)
        assert len(workload.train_loader) == 3
        assert set(workload.snapshot_after_steps) == set(range(3, 202, 3))
        original_writer = workload.snapshot_writer

        def writer(**arguments: object) -> object:
            stream = torch.cuda.current_stream()
            assert all(row["stream"] == stream for row in captured)
            event = torch.cuda.Event(enable_timing=True)
            event.record(stream)
            checkpoints.append((int(arguments["global_step"]), event))
            return original_writer(**arguments)

        workload.snapshot_writer = writer
        return workload

    def launch(*, resolved_toml_path: Path, result_dir: Path, evidence_mode: object,
               source_config_path: Path | None = None, bindings_path: Path | None = None,
               **_kwargs: object) -> None:
        runner.run_worker(resolved_toml=resolved_toml_path, result_dir=result_dir, evidence_mode=evidence_mode,
                          source_config=source_config_path, bindings_path=bindings_path)

    monkeypatch.setattr(UnifiedMeasurements, "record_language_activity", capture)
    monkeypatch.setattr(UnifiedMeasurements, "_synchronize", synchronise)
    monkeypatch.setattr(runner, "_build_workload", build)
    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    source = Path(f"configs/test-suite/moe_wikitext2/activity_{condition}/experiment.toml")
    result = runner.run_experiment(source, tmp_path / "results")
    assert _json(result / "status.json")["state"] == "completed"
    assert [step for step, _event in checkpoints] == list(range(3, 202, 3))
    assert all(event.query() for _step, event in checkpoints)
    assert all(row["event"].query() for row in captured)
    for step, event in checkpoints:
        assert all(row["event"].elapsed_time(event) >= 0 for row in captured[:step])
    assert captured[0]["slot"] != captured[1]["slot"]
    assert captured[2]["pending"] == (0, 1, 2)
    if condition == "sparse_cat":
        assert [row["slot"] for row in captured[:3]] == [row["slot"] for row in captured[3:6]]
        assert captured[5]["pending"] == (3, 4, 5)
        assert captured[0]["joins"] == captured[2]["joins"]
        assert captured[3]["joins"] == captured[5]["joins"]
        assert captured[2]["joins"] < captured[3]["joins"]
    else:
        assert [row["slot"] for row in captured[:6]] == list(range(6))
        assert captured[5]["pending"] == (3, 4, 5)
        assert captured[0]["joins"] == captured[2]["joins"]
        assert captured[2]["joins"] < captured[3]["joins"]
    language = _jsonl(result / "language_activity/step_activity.jsonl")
    metrics = [row for row in _jsonl(result / "metrics.jsonl")
               if row.get("row_type") == "step_diagnostic" and "active_expert_block_fraction" in row]
    steps = _jsonl(result / "steps.jsonl")
    assert [row["global_step"] for row in language] == list(range(201))
    assert [row["global_step"] for row in metrics] == list(range(201))
    assert [row["global_step"] for row in steps] == list(range(201))
    assert retained["recorder"]._language_activity_rows[:3] == retained["rows"]

    def mean_cv(rows: list[list[int]]) -> float:
        values = []
        for counts in rows:
            mean = sum(counts) / len(counts)
            values.append(math.sqrt(sum((value - mean) ** 2 for value in counts) / len(counts)) / mean
                          if mean else 0.0)
        return sum(values) / len(values)

    for index, (observed, activity, metric) in enumerate(zip(captured, language, metrics, strict=True)):
        counts = observed["counts"].cpu().tolist()
        facts = observed["facts"].cpu().tolist()
        mask = observed["mask"]
        selected = [] if mask is None else mask.cpu().tolist()
        ids = observed["unit_ids"]
        experts = sum(value for name, value in zip(ids, selected, strict=True) if ":expert:" in name)
        if condition != "sparse_cat":
            experts = sum(value > 0 for layer in counts for value in layer)
        expected = {
            "active_expert_block_fraction": experts / observed["expert_total"],
            "active_expert_route_fraction": sum(map(sum, counts)) / (observed["token_count"] * observed["expert_total"]),
            "moe_reroute_fraction": sum(row[4] for row in facts) / sum(row[5] for row in facts),
            "moe_load_cv_pre_reroute": mean_cv([row[:4] for row in facts]),
            "moe_load_cv_post_reroute": mean_cv(counts),
        }
        for key, value in expected.items():
            assert activity[key] == pytest.approx(value)
            assert metric[key] == pytest.approx(value)
        if condition == "sparse_cat":
            selected_ids = [name for name, value in zip(ids, selected, strict=True) if value]
            assert steps[index]["aggregate_ids_selected"] == selected_ids
            if index < 200:
                assert observed["dormant"] is None
            elif observed["dormant"] is not None:
                assert int(observed["dormant"].item()) > 0
            assert (steps[index]["realised_dormant_coordinate_count"] > 0) == (index >= 200)


def test_vine_rejection_evidence_persists_after_later_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runpy

    import numpy as np
    import cat.estimators.vine_copula as module

    namespace = runpy.run_path(str(Path(__file__).parents[1] / "cat" / "test_vine_copula_conformance.py"))
    estimator = namespace["_host_vine_estimator"]()
    estimator._next_row = 0
    estimator._retained_rows = 256
    estimator.step_id = np.arange(256, dtype=np.int64)
    estimator.mean_out = torch.zeros(4)
    monkeypatch.setattr(module, "_family_bic_scores", lambda *_args: {})
    monkeypatch.setattr(module, "_select_family", lambda *_args: ("gaussian", 0.2))
    estimator._refit()
    prior = estimator.fit_state
    monkeypatch.setattr(module, "_fit_parameter", lambda *_args: None)
    indices = torch.arange(4)
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    estimator.observe(indices, torch.tensor(4), values, step=0)
    assert estimator.fit_state is prior
    monkeypatch.setattr(module, "_fit_parameter", lambda *_args: (0.1, 0.0))
    estimator.observe(indices, torch.tensor(4), values + 1, step=1)

    recorder = _recorder(tmp_path, event_capacity=2, config=SimpleNamespace(
        cat={"estimator": {"name": "vine_copula"}}
    ))
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)
    recorder.end_trajectory(outcome="completed")
    recorder.record_final_runtime_evidence(_runtime("vine_copula", estimator), completed_global_step=2)
    recorder.finalize(terminal_metadata=_terminal_metadata(), terminal_metrics={"validation_accuracy": 0.75})
    health = next(row for row in _jsonl(tmp_path / "metrics.jsonl") if row["row_type"] == "estimator_health")
    assert health["fit_evidence_invalid_steps"] == [0]
    assert health["fit_evidence_step"] == 1
    assert health["fit_evidence_valid"] is True
    assert health["fit_commit_rejected_nonfinite"] == 1


@pytest.mark.parametrize("protocol", ["student_mnist49", "synthetic_heavy_tail"])
@pytest.mark.parametrize("ready", [False, True])
def test_student_warmup_guard_precedes_snapshot_and_next_step(protocol: str, ready: bool) -> None:
    import runpy

    namespace = runpy.run_path(str(Path(__file__).parents[1] / "cat" / "test_student_t_copula_conformance.py"))
    values, mask = namespace["_host_data"]()
    estimator = namespace["_host_fit"](values, mask)
    if ready:
        estimator._refit()
        assert estimator.fit_state is not None
    estimator.observation_count = 256
    steps = []
    work = []
    snapshots = []
    joins = []

    class Recorder:
        result_dir = Path("temp")
        def bind_execution_report(self, reader):
            self.reader = reader
        def begin_trajectory(self):
            pass
        def record_completed_work(self, *, step, examples, tokens):
            work.append(step)
        def record_completed_cat_step(self, **kwargs):
            del kwargs
        def record_language_activity(self, *args, **kwargs):
            del args, kwargs
        def record_calculated_step_flops(self, **kwargs):
            del kwargs
        def abort_active_ranges(self):
            pass
        def end_trajectory(self, *, outcome):
            pass
        def snapshot_boundary(self):
            joins.append("boundary")
            return 0.1
        def record_snapshot_completion(self, *args, **kwargs):
            pass

    recorder = Recorder()

    class Cat:
        options = SimpleNamespace(warmup_steps=256)
        last_selection = None
        last_estimate = None
        last_flop_facts = None
        def __init__(self):
            self.recorder = recorder
            self._recorder = recorder
            self.estimator = estimator
        def step(self, batch, *, global_step):
            steps.append(global_step)
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)
        def report(self):
            return {"completed_global_step": 256, "first_failed_step": -1,
                    "runtime_error": None, "estimator_error": None,
                    "estimator": {"estimator_name": "student_t_copula",
                                  "warmup_steps": 256,
                                  "fit_ready": estimator.fit_state is not None}}

    workload = _Workload(planned_steps=257)
    workload.metadata = {"protocol_id": protocol}
    if ready:
        run_training(workload=workload, batches=range(257), recorder=recorder,
                     cat_step=Cat(), planned_steps=257, terminal_metadata=_terminal_metadata(),
                     snapshot_after_steps={256: "warmup"}, snapshot_writer=lambda **kwargs: snapshots.append(kwargs))
        assert steps == list(range(257))
        assert work == list(range(257))
        assert len(snapshots) == 1
    else:
        with pytest.raises(RuntimeError, match="Student.*warmup"):
            run_training(workload=workload, batches=range(257), recorder=recorder,
                         cat_step=Cat(), planned_steps=257, terminal_metadata=_terminal_metadata(),
                         snapshot_after_steps={256: "warmup"}, snapshot_writer=lambda **kwargs: snapshots.append(kwargs))
        assert steps == list(range(256))
        assert work == list(range(256))
        assert snapshots == []
    assert joins == ["boundary"]


@pytest.mark.parametrize("protocol", ["student_mnist49", "synthetic_heavy_tail"])
def test_student_warmup_guard_precedes_snapshot_and_next_step_connected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    """A retained host fit reaches a real snapshot and the next simulated CAT step."""
    import runpy

    namespace = runpy.run_path(str(Path(__file__).parents[1] / "cat" / "test_student_t_copula_conformance.py"))
    values, mask = namespace["_host_data"]()
    estimator = namespace["_host_fit"](values, mask)
    estimator._refit()
    assert estimator.fit_state is not None
    estimator.observation_count = 256
    estimator.options = SimpleNamespace(name="student_t_copula")
    estimator.runtime = SimpleNamespace(expected_warmup_observations=256)
    estimator.host_telemetry = []
    estimator.conditional_samples = 64
    estimator.refit_interval_steps = 1
    estimator.uniform_clip_count = 0
    estimator.last_conditional_pair_mean_variance = None
    estimator.last_conditional_sample_standard_error = None
    estimator.last_conditional_sample_standard_error_max = None
    recorder = _recorder(tmp_path, event_capacity=257)
    monkeypatch.setattr(recorder, "record_completed_cat_step", lambda **_kwargs: None)
    monkeypatch.setattr(recorder, "record_language_activity", lambda *_args, **_kwargs: None)
    steps = []

    class Cat:
        options = SimpleNamespace(warmup_steps=256)
        last_selection = None
        last_estimate = None
        last_flop_facts = None

        def __init__(self):
            self.recorder = recorder
            self._recorder = recorder
            self.estimator = estimator

        def step(self, batch, *, global_step):
            steps.append(global_step)
            _record_completed_step(recorder, global_step, record_work=False)
            return SimpleNamespace(prediction=None, loss=None, selection=None, estimate=None, flop_facts=None)

        def report(self):
            return {"completed_global_step": min(len(steps) - 1, 256), "first_failed_step": -1,
                    "runtime_error": None, "estimator_error": None,
                    "estimator": {"estimator_name": "student_t_copula",
                                  "warmup_steps": 256,
                                  "fit_ready": estimator.fit_state is not None}}

    workload = _Workload(planned_steps=257)
    workload.metadata = {"protocol_id": protocol}
    workload.model = torch.nn.Linear(1, 1)
    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    writer = scientific_snapshot_writer(config=config, model=workload.model, planned_optimizer_steps=257)
    run_training(workload=workload, batches=range(257), recorder=recorder,
                 cat_step=Cat(), planned_steps=257, terminal_metadata=_terminal_metadata(),
                 snapshot_after_steps={256: "warmup"}, snapshot_writer=writer)
    rows = json.loads((tmp_path / "snapshots/index.json").read_text(encoding="utf-8"))["snapshots"]
    assert [row["step"] for row in rows] == [256]
    assert steps == list(range(257))
    assert len(recorder._flushed_step_rows) == 257


@pytest.mark.cuda
def test_cuda_student_warmup_guard_ready_fit_real_cat_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the real CAT step and recorder through a ready Student snapshot boundary."""
    from experiments.runner import _ordinary_recorder_factory
    from experiments.workloads import mnist

    path = ("configs/paper-suite/student_mnist49/"
            "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp/"
            "seed0/experiment.toml")
    config = load_and_validate_config(path)
    generator = torch.Generator().manual_seed(17)
    images = torch.rand((256, 1, 28, 28), generator=generator)
    batches = [(images, (torch.arange(256) + step) % 10) for step in range(257)]
    from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader
    train = VerifiedTestLoader(batches)
    monkeypatch.setattr(mnist, "build_student_mnist49_data", lambda _config: (train, batches[:1]))
    workload = mnist.build_student_mnist49_workload(
        config, recorder_factory=_ordinary_recorder_factory(config, tmp_path)
    )
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    cat = workload.cat_step
    recorder = workload.cat_recorder
    events = []
    original_select = cat._select
    original_update = cat._apply_update
    original_observe = cat._estimator.observe

    def select(step):
        events.append(("select", step))
        return original_select(step)

    def update(*args, **kwargs):
        events.append(("update", args[5]))
        return original_update(*args, **kwargs)

    def observe(*args, **kwargs):
        events.append(("observe", kwargs["step"]))
        return original_observe(*args, **kwargs)

    monkeypatch.setattr(cat, "_select", select)
    monkeypatch.setattr(cat, "_apply_update", update)
    monkeypatch.setattr(cat._estimator, "observe", observe)
    writer = scientific_snapshot_writer(config=config, model=workload.model, planned_optimizer_steps=257)

    def snapshot(**kwargs):
        result = writer(**kwargs)
        events.append(("snapshot", kwargs["global_step"]))
        return result

    run_training(workload=workload, batches=batches, recorder=recorder, cat_step=cat,
                 planned_steps=257, terminal_metadata=_terminal_metadata(),
                 snapshot_after_steps={256: "warmup"}, snapshot_writer=snapshot)
    assert cat._estimator.fit_state is not None
    assert events.index(("snapshot", 256)) < events.index(("select", 256))
    assert events.index(("select", 256)) < events.index(("update", 256))
    assert events.index(("update", 256)) < events.index(("observe", 256))
    assert cat.report()["completed_global_step"] == 256


def test_student_boundary_recorder_retains_committed_warmup_prefix(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=256)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 256, "first_failed_step": -1,
        "runtime_error": 8, "estimator_error": None,
    })
    recorder.begin_trajectory()
    for step in range(256):
        _record_completed_step(recorder, step)
    with pytest.raises(RuntimeError, match="runtime_error=8") as error:
        recorder.student_warmup_boundary(256, torch.tensor(0), torch.tensor(0))
    recorder.end_trajectory(outcome="failed")
    assert "runtime_error=8" in str(error.value)
    assert recorder._last_flushed_completed_step == 256
    assert set(recorder._flushed_step_rows) == set(range(256))
    assert not recorder._pending_completed_work
    assert not recorder._step_slots


@pytest.mark.parametrize("runtime_receipt,estimator_receipt,reported_prefix,failed_step,estimator_error", [
    (8, 0, 256, -1, None), (0, 35, 256, -1, None),
    (0, 0, 255, -1, None), (0, 0, 256, 254, None),
    (0, 0, 256, -1, 35),
])
def test_student_boundary_recorder_rejects_unproven_prefix(
    tmp_path: Path, runtime_receipt: int, estimator_receipt: int, reported_prefix: int,
    failed_step: int, estimator_error: int | None,
) -> None:
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": reported_prefix, "first_failed_step": failed_step,
        "runtime_error": 8, "estimator_error": estimator_error,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    with pytest.raises(RuntimeError):
        recorder.student_warmup_boundary(256, torch.tensor(runtime_receipt), torch.tensor(estimator_receipt))
    assert recorder._last_flushed_completed_step == 0


def test_student_boundary_recorder_rejects_nonzero_receipt_with_clear_report(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 1, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    with pytest.raises(RuntimeError):
        recorder.student_warmup_boundary(1, torch.tensor(8), torch.tensor(0))


@pytest.mark.parametrize("selector_error,estimator_error", [(8, None), (9, None), (None, 35), (8, 35)])
def test_student_boundary_recorder_keeps_prior_matching_error(
    tmp_path: Path, selector_error: int | None, estimator_error: int | None,
) -> None:
    """A matching prior latch remains the reported route failure."""
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 1, "first_failed_step": -1,
        "runtime_error": selector_error, "estimator_error": estimator_error,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    with pytest.raises(RuntimeError, match="Student warmup native status failed") as error:
        recorder.student_warmup_boundary(
            1, torch.tensor(selector_error or 0), torch.tensor(estimator_error or 0)
        )
    assert f"runtime_error={selector_error or 0}" in str(error.value)
    assert f"estimator_error={estimator_error or 0}" in str(error.value)
    assert recorder._last_flushed_completed_step == 0


def test_student_boundary_recorder_accepts_clear_receipts_and_report(tmp_path: Path) -> None:
    """A complete clear boundary remains eligible for the next step."""
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 1, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    assert recorder.student_warmup_boundary(1, torch.tensor(0), torch.tensor(0)) >= 0


@pytest.mark.parametrize("selector_before,estimator_before,runtime_error,estimator_error", [
    (8, 0, None, None), (0, 35, None, None), (8, 0, 9, None),
    (0, 35, None, 36), (8, 35, None, None),
])
def test_student_boundary_recorder_rejects_inconsistent_receipts(
    tmp_path: Path, selector_before: int, estimator_before: int,
    runtime_error: int | None, estimator_error: int | None,
) -> None:
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 1, "first_failed_step": -1,
        "runtime_error": runtime_error, "estimator_error": estimator_error,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    with pytest.raises(RuntimeError):
        recorder.student_warmup_boundary(1, torch.tensor(selector_before), torch.tensor(estimator_before))
    assert recorder._last_flushed_completed_step == 0


def test_student_boundary_recorder_preserves_guard_error_when_flush_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 1, "first_failed_step": -1,
        "runtime_error": 8, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    def fail_flush(*_args, **_kwargs):
        raise OSError("event materialisation failed")
    monkeypatch.setattr(recorder, "_flush_completed_prefix", fail_flush)
    with pytest.raises(RuntimeError, match="runtime_error=8") as caught:
        recorder.student_warmup_boundary(1, torch.tensor(0), torch.tensor(0))
    assert any("event materialisation failed" in note for note in caught.value.__notes__)
    assert recorder._last_flushed_completed_step == 0


def test_student_boundary_recorder_partial_flush_cleanup_releases_remaining_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.bind_execution_report(lambda: {
        "completed_global_step": 2, "first_failed_step": -1,
        "runtime_error": 8, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)
    original = recorder._store_flushed_step
    calls = []
    def store(step):
        calls.append(step)
        if step == 1:
            raise OSError("event read failed")
        original(step)
    monkeypatch.setattr(recorder, "_store_flushed_step", store)
    with pytest.raises(RuntimeError, match="runtime_error=8") as caught:
        recorder.student_warmup_boundary(2, torch.tensor(0), torch.tensor(0))
    recorder.end_trajectory(outcome="failed")
    assert any("event read failed" in note for note in caught.value.__notes__)
    assert calls == [0, 1]
    assert set(recorder._flushed_step_rows) == {0}
    assert not recorder._step_slots
    assert not recorder._slot_steps
