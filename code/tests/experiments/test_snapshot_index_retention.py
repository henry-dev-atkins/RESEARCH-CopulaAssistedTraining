"""Snapshot index retention across the writer and measurement recorder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest

from experiments.config import load_and_validate_config
from experiments.measurements import UnifiedMeasurements
from experiments.training import CANONICAL_SECTION_IDS
from experiments.workloads import scientific_snapshot_writer
from experiments.workloads import cifar10, mnist


class _Event:
    """Provide a non-CUDA event for recorder bookkeeping."""

    def record(self) -> None:
        """Record an event without device timing."""


@pytest.mark.parametrize("label_prefix", ["epoch", "round", "completed_step"])
def test_writer_retains_recorder_completion_rows(tmp_path: Path, label_prefix: str) -> None:
    """Three successive snapshots keep their completed prefix and schedule facts."""

    config = load_and_validate_config(
        "configs/test-suite/linear_mnist/reference_condition/experiment.toml"
    )
    model = torch.nn.Linear(2, 1)
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=3)
    recorder = UnifiedMeasurements(
        tmp_path, event_capacity=1, event_factory=_Event, synchronizer=lambda: None,
        elapsed_ms=lambda _start, _end: 1.0, workload=SimpleNamespace(model=model),
    )
    recorder.begin_trajectory()
    for step in range(1, 4):
        with torch.no_grad():
            model.weight.fill_(float(step))
        recorder.begin_step(step - 1)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step - 1)
            recorder.end_section(section, step - 1, outcome="completed")
        recorder.end_step(step - 1, outcome="completed")
        recorder.record_completed_work(step=step - 1, examples=2)
        entry = writer(result_dir=tmp_path, global_step=step, epoch=f"{label_prefix}_{step}",
                       resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=float(step))
        recorder.record_snapshot_completion(
            entry, completed_global_step=step, checkpoint_id=f"{label_prefix}_{step}",
            cumulative_training_wall_time_seconds=float(step),
            checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None,
        )
        if step == 1:
            index_path = tmp_path / "snapshots" / "index.json"
            saved = json.loads(index_path.read_text(encoding="utf-8"))
            saved["extra_metadata"] = {"preserved": True}
            saved["snapshots"][0]["extra_fact"] = "retained"
            index_path.write_text(json.dumps(saved), encoding="utf-8")
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text(encoding="utf-8"))
    assert index["extra_metadata"] == {"preserved": True}
    assert index["snapshots"][0]["extra_fact"] == "retained"
    assert [row["checkpoint_id"] for row in index["snapshots"]] == [f"{label_prefix}_{step}" for step in range(1, 4)]
    for step, row in enumerate(index["snapshots"], 1):
        assert row["completed_global_step"] == step
        assert row["cumulative_training_wall_time_seconds_at_checkpoint"] == float(step)
        assert row["learning_rate_current"] == 1.0
        assert row["learning_rate_next"] == (None if step == 3 else 1.0)
        assert row["sha256"] == hashlib.sha256((tmp_path / row["path"]).read_bytes()).hexdigest()

    workload = SimpleNamespace(model=model, evaluation_loader=[])
    evaluators = [(mnist, mnist._mnist_checkpoint_evaluator)]
    if label_prefix == "epoch":
        evaluators.append((cifar10, cifar10._cifar10_checkpoint_evaluator))
    for module, factory in evaluators:
        original_evaluate = module._evaluate
        try:
            module._evaluate = lambda model, loader, max_batches: {
                "validation_cross_entropy": float(model.weight[0, 0].detach()),
                "validation_accuracy": float(model.weight[0, 0].detach()) / 10,
            }
            evaluate = factory(config=config, workload=workload,
                               schedule={step: f"{label_prefix}_{step}" for step in range(1, 4)})
            rows = evaluate(result_dir=tmp_path, terminal_metadata=SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=3)[
                "_checkpoint_metric_rows"
            ]
        finally:
            module._evaluate = original_evaluate
        assert [row["checkpoint_validation_cross_entropy"] for row in rows] == [1.0, 2.0, 3.0]
        assert [row["checkpoint_validation_accuracy"] for row in rows] == [0.1, 0.2, 0.3]
        assert [row["completed_global_step"] for row in rows] == [1, 2, 3]
        assert [row["checkpoint_id"] for row in rows] == [f"{label_prefix}_{step}" for step in range(1, 4)]
        assert [row["sha256"] for row in rows] == [row["sha256"] for row in index["snapshots"]]
        assert [row["cumulative_training_wall_time_seconds_at_checkpoint"] for row in rows] == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("damage", ["malformed", "missing", "duplicate", "unexpected", "changed", "completion", "directory"])
def test_writer_rejects_inconsistent_prior_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  damage: str) -> None:
    """A bad prior index cannot replace evidence or write the next snapshot."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    writer = scientific_snapshot_writer(config=config, model=torch.nn.Linear(2, 1), planned_optimizer_steps=3)
    kwargs = {"result_dir": tmp_path, "global_step": 1, "epoch": "epoch_1",
              "resolved_toml_sha256": "a" * 64, "cumulative_training_wall_time_seconds": 1.0}
    first = writer(**kwargs)
    index_path = tmp_path / "snapshots" / "index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if damage == "malformed":
        index_path.write_text("{", encoding="utf-8")
    elif damage == "duplicate":
        payload["snapshots"].append(payload["snapshots"][0])
        index_path.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "unexpected":
        payload["format"] = "unexpected"
        index_path.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "changed":
        payload["snapshots"][0]["sha256"] = "incorrect"
        index_path.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "completion":
        payload["snapshots"][0]["snapshot_sha256"] = "incorrect"
        index_path.write_text(json.dumps(payload), encoding="utf-8")
    elif damage == "missing":
        original_read = Path.read_text
        def read_text(path: Path, *args: object, **kwargs: object) -> str:
            """Simulate a missing prior index without deleting evidence."""
            if path == index_path.resolve():
                raise FileNotFoundError(path)
            return original_read(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", read_text)
    before = index_path.read_bytes()
    first_bytes = (tmp_path / first["path"]).read_bytes()
    kwargs.update(global_step=2, epoch="epoch_2")
    if damage == "directory":
        kwargs["result_dir"] = tmp_path / "other"
    with pytest.raises((ValueError, FileNotFoundError)):
        writer(**kwargs)
    assert index_path.read_bytes() == before
    assert (tmp_path / first["path"]).read_bytes() == first_bytes
    assert not (tmp_path / "snapshots" / "epoch_epoch_2_step_000000000002.pt").exists()


@pytest.mark.parametrize("label", ["epoch_1", "round_1", "completed_step_1"])
@pytest.mark.parametrize("field,value", [
    ("checkpoint_id", None), ("checkpoint_id", ""), ("checkpoint_id", "changed"),
    ("completed_global_step", 2),
    ("cumulative_training_wall_time_seconds_at_checkpoint", None),
    ("cumulative_training_wall_time_seconds_at_checkpoint", -1.0),
    ("cumulative_training_wall_time_seconds_at_checkpoint", "invalid"),
    ("checkpoint_artifact_completion_elapsed_seconds", None),
    ("checkpoint_artifact_completion_elapsed_seconds", -1.0),
    ("checkpoint_artifact_completion_elapsed_seconds", float("inf")),
    ("runtime_state_sha256", None),
    ("learning_rate_current", None), ("learning_rate_current", 0.5),
    ("learning_rate_next", None), ("learning_rate_next", 0.5),
])
def test_writer_rejects_damaged_completion_identity(
        tmp_path: Path, label: str, field: str, value: object) -> None:
    """A completed snapshot must retain its exact recorder identity before another save."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    model = torch.nn.Linear(2, 1)
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=3)
    recorder = UnifiedMeasurements(
        tmp_path, event_capacity=1, event_factory=_Event, synchronizer=lambda: None,
        elapsed_ms=lambda _start, _end: 1.0, workload=SimpleNamespace(model=model),
    )
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=2)
    entry = writer(result_dir=tmp_path, global_step=1, epoch=label,
                   resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=1.0)
    recorder.record_snapshot_completion(
        entry, completed_global_step=1, checkpoint_id=label,
        cumulative_training_wall_time_seconds=1.0,
        checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None,
    )
    index_path = tmp_path / "snapshots" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if value is None:
        del index["snapshots"][0][field]
    else:
        index["snapshots"][0][field] = value
    index_path.write_text(json.dumps(index), encoding="utf-8")
    before = index_path.read_bytes()
    snapshot_before = (tmp_path / entry["path"]).read_bytes()
    with pytest.raises(ValueError, match="snapshot completion"):
        writer(result_dir=tmp_path, global_step=2, epoch="epoch_2",
               resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=2.0)
    assert index_path.read_bytes() == before
    assert (tmp_path / entry["path"]).read_bytes() == snapshot_before
    assert not (tmp_path / "snapshots" / "epoch_epoch_2_step_000000000002.pt").exists()


@pytest.mark.parametrize("step,epoch", [(1, "epoch_1"), (1, "epoch_2"), (2, "epoch_1")])
def test_writer_rejects_duplicate_name_or_step_before_writing(tmp_path: Path, step: int, epoch: str) -> None:
    """Repeated names or steps cannot overwrite existing snapshots."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    writer = scientific_snapshot_writer(config=config, model=torch.nn.Linear(2, 1), planned_optimizer_steps=3)
    kwargs = {"result_dir": tmp_path, "global_step": 1, "epoch": "epoch_1",
              "resolved_toml_sha256": "a" * 64, "cumulative_training_wall_time_seconds": 1.0}
    entry = writer(**kwargs)
    index_path = tmp_path / "snapshots" / "index.json"
    before = index_path.read_bytes(), (tmp_path / entry["path"]).read_bytes()
    kwargs.update(global_step=step, epoch=epoch)
    with pytest.raises(ValueError, match="duplicate snapshot identity"):
        writer(**kwargs)
    assert (index_path.read_bytes(), (tmp_path / entry["path"]).read_bytes()) == before


@pytest.mark.parametrize("existing", ["index", "snapshot"])
def test_first_save_preserves_existing_evidence(tmp_path: Path, existing: str) -> None:
    """A first save refuses an occupied index or snapshot path."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    writer = scientific_snapshot_writer(config=config, model=torch.nn.Linear(2, 1), planned_optimizer_steps=3)
    snapshot_dir = tmp_path / "snapshots"
    snapshot_dir.mkdir()
    path = snapshot_dir / ("index.json" if existing == "index" else "epoch_epoch_1_step_000000000001.pt")
    path.write_bytes(b"existing evidence")
    with pytest.raises(FileExistsError):
        writer(result_dir=tmp_path, global_step=1, epoch="epoch_1", resolved_toml_sha256="a" * 64,
               cumulative_training_wall_time_seconds=1.0)
    assert path.read_bytes() == b"existing evidence"
