"""Fashion checkpoint evaluation requires complete and intact snapshot evidence."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import stat
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.workloads import fashion_mnist
from experiments.outputs import OrdinaryTerminalMetadata, _normal_path_text, write_scientific_snapshot
from experiments.config import load_and_validate_config
from experiments.measurements import UnifiedMeasurements
from experiments.training import CANONICAL_SECTION_IDS
from experiments.workloads import scientific_snapshot_writer


SCHEDULE = {2: "epoch_1", 4: "epoch_2", 5: "epoch_3"}
TERMINAL_METADATA = OrdinaryTerminalMetadata(status=None, seed=1, device="cuda",
                                             provenance={"resolved_toml_sha256": "a" * 64})


@pytest.mark.parametrize("field,value", [
    ("producer_result", "another/result"),
    ("producer_config", "another/config.toml"),
    ("producer_resolved_toml_sha256", "b" * 64),
])
@pytest.mark.parametrize("index", [0, 1])
def test_scheduled_checkpoint_rejects_other_producer_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str, index: int,
) -> None:
    """Reject any scheduled producer mismatch before loading the first snapshot."""

    config, model, rows = _writer_fixture(tmp_path, 2)
    rows[index][field] = value
    _write_index(tmp_path, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1", 2: "epoch_2"})
    with pytest.raises(ValueError, match="producer"):
        evaluator(result_dir=tmp_path, terminal_metadata=SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64}),
                  completed_steps=2)


@pytest.mark.parametrize("metadata", [None, SimpleNamespace(provenance={}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": "bad"})])
def test_scheduled_checkpoint_requires_terminal_producer_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: Any,
) -> None:
    """Reject missing or invalid terminal digests before loading a snapshot."""

    config, model, _ = _writer_fixture(tmp_path, 1)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None), schedule={1: "epoch_1"})
    with pytest.raises(ValueError, match="producer"):
        evaluator(result_dir=tmp_path, terminal_metadata=metadata, completed_steps=1)


@pytest.mark.parametrize("source", [None, "", 7])
def test_scheduled_checkpoint_requires_source_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: Any,
) -> None:
    """Reject an absent or invalid source configuration before loading."""

    config, model, _ = _writer_fixture(tmp_path, 1)
    config = SimpleNamespace(source_config=source, training=config.training, use_case=config.use_case)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None), schedule={1: "epoch_1"})
    with pytest.raises(ValueError, match="producer"):
        evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


class _CPUEvent:
    """Provide recorder events without device operations."""

    def record(self) -> None:
        """Record a CPU-only boundary."""


def _writer_fixture(root: Path, count: int) -> tuple[Any, torch.nn.Module, list[dict[str, Any]]]:
    """Build writer and recorder evidence with CPU boundary substitutes."""

    config = load_and_validate_config("configs/test-suite/fashion_linear/reference_condition/experiment.toml")
    model = torch.nn.Linear(1, 1, bias=False)
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=3,
                                        name_prefix="fashion_linear",
                                        evaluation_role_prefix="fashion_linear_checkpoint")
    recorder = UnifiedMeasurements(root, event_capacity=3, event_factory=_CPUEvent,
                                   synchronizer=lambda: None, elapsed_ms=lambda _start, _end: 1.0,
                                   workload=SimpleNamespace(model=model))
    recorder.begin_trajectory()
    for step in range(1, count + 1):
        with torch.no_grad():
            model.weight.fill_(float(step))
        recorder.begin_step(step - 1)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step - 1)
            recorder.end_section(section, step - 1, outcome="completed")
        recorder.end_step(step - 1, outcome="completed")
        recorder.record_completed_work(step=step - 1, examples=1)
        boundary = recorder.snapshot_boundary()
        entry = writer(result_dir=root, global_step=step, epoch=f"epoch_{step}",
                       resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=boundary)
        recorder.record_snapshot_completion(entry, completed_global_step=step, checkpoint_id=f"epoch_{step}",
                                            cumulative_training_wall_time_seconds=boundary,
                                            checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None)
    rows = json.loads((root / "snapshots" / "index.json").read_text(encoding="utf-8"))["snapshots"] if count else []
    return config, model, rows


@pytest.mark.parametrize("count", [1, 2, 3])
def test_fashion_identity_contract_writer_fixture(tmp_path: Path, count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real writer and recorder rows evaluate in completed order on the CPU."""

    config, model, rows = _writer_fixture(tmp_path, count)
    for step, row in enumerate(rows, 1):
        assert row["completed_global_step"] == row["completed_optimizer_steps"] == step
        assert row["producer_resolved_toml_sha256"] == "a" * 64
        assert row["sha256"] == hashlib.sha256((tmp_path / row["path"]).read_bytes()).hexdigest()
    seen: list[float] = []
    def evaluate(model: torch.nn.Module, *args: Any) -> dict[str, float]:
        seen.append(float(model.weight.detach().item()))
        return {"validation_cross_entropy": 0.5, "validation_accuracy": 0.75}
    monkeypatch.setattr(fashion_mnist, "_evaluate", evaluate)
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={step: f"epoch_{step}" for step in range(1, count + 1)})
    result = evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=count)
    assert [row["checkpoint_id"] for row in result["_checkpoint_metric_rows"]] == [f"epoch_{step}" for step in range(1, count + 1)]
    assert seen == [float(step) for step in range(1, count + 1)]


def _writer_unrelated(root: Path) -> dict[str, Any]:
    """Produce a complete unrelated row with an intentionally absent target."""

    entry = write_scientific_snapshot(root / "source", name="unrelated", step=1, epoch=1,
                                      producer_result="result", producer_config="config.toml",
                                      producer_resolved_toml_sha256="a" * 64,
                                      scientific_state={"model_state": {"weight": torch.ones(1)}},
                                      evaluation_role="unrelated")
    row = asdict(entry)
    row["path"] = "snapshots/nested/absent.pt"
    return row


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("field", ["step", "epoch", "name", "evaluation_role", "producer_result",
                                    "producer_config", "producer_resolved_toml_sha256", "path", "sha256"])
@pytest.mark.parametrize("invalid", [False, True])
def test_fashion_identity_contract_invalid_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool, field: str, invalid: bool,
) -> None:
    """Every required indexed identity is validated before any checkpoint load."""

    root = tmp_path / "result"
    root.mkdir()
    config, model, rows = _writer_fixture(root, 1 if partial else 0)
    if not partial:
        (root / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    if invalid:
        row[field] = {"step": True, "epoch": True, "name": "", "evaluation_role": "",
                      "producer_result": "", "producer_config": "", "producer_resolved_toml_sha256": "g" * 64,
                      "path": "", "sha256": "bad"}[field]
    else:
        del row[field]
    rows.append(row)
    _write_index(root, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1"} if partial else {})
    with pytest.raises(ValueError):
        evaluator(result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("path", ["snapshots", "snapshots/."])
def test_fashion_identity_contract_directory_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool, path: str,
) -> None:
    """An indexed artefact must be strictly below the snapshots directory."""

    root = tmp_path / "result"
    root.mkdir()
    config, model, rows = _writer_fixture(root, 1 if partial else 0)
    if not partial:
        (root / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    row["path"] = path
    rows.append(row)
    _write_index(root, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1"} if partial else {})
    with pytest.raises(ValueError):
        evaluator(result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


@pytest.mark.parametrize("partial", [False, True])
def test_fashion_identity_contract_minimal_row_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool,
) -> None:
    """A step and path alone do not identify an indexed snapshot."""

    root = tmp_path / "result"
    root.mkdir()
    config, model, rows = _writer_fixture(root, 1 if partial else 0)
    if not partial:
        (root / "snapshots").mkdir()
    rows.append({"step": 1, "path": "snapshots/other.pt"})
    _write_index(root, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1"} if partial else {})
    with pytest.raises(ValueError):
        evaluator(result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("epoch", [1, "other_epoch"])
def test_fashion_identity_contract_writer_unrelated_no_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool, epoch: int | str,
) -> None:
    """A writer-shaped unrelated row needs no file or checkpoint evaluation."""

    root = tmp_path / "result"
    root.mkdir()
    config, model, rows = _writer_fixture(root, 1 if partial else 0)
    if not partial:
        (root / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    row["epoch"] = epoch
    rows.append(row)
    _write_index(root, rows)
    target = root / row["path"]
    assert not target.exists()
    original_open = builtins.open
    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, Path)) and Path(_normal_path_text(os.fspath(path))) == target:
            pytest.fail("unrelated file opened")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args: {
        "validation_cross_entropy": 0.5, "validation_accuracy": 0.75})
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1"} if partial else {})
    result = evaluator(result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=1)
    assert bool(result) == partial


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("field,value", [
    ("step", 0), ("step", 2), ("step", "1"), ("epoch", 0), ("epoch", ""), ("epoch", 1.0),
    ("name", None), ("evaluation_role", 1), ("producer_result", 1), ("producer_config", None),
    ("producer_resolved_toml_sha256", "0" * 63), ("producer_resolved_toml_sha256", None),
    ("sha256", "z" * 64), ("sha256", None), ("path", 1),
])
def test_fashion_identity_contract_invalid_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool, field: str, value: Any,
) -> None:
    """Reject malformed row identity independently of a scheduled checkpoint."""

    root = tmp_path / "result"
    root.mkdir()
    config, model, rows = _writer_fixture(root, 1 if partial else 0)
    if not partial:
        (root / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    row[field] = value
    rows.append(row)
    _write_index(root, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1"} if partial else {})
    with pytest.raises(ValueError):
        evaluator(result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


@pytest.mark.parametrize("required", [False, True])
def test_fashion_identity_contract_index_directory(
    tmp_path: Path, model: torch.nn.Module, required: bool,
) -> None:
    """A directory at the index path is invalid even without checkpoints."""

    (tmp_path / "snapshots" / "index.json").mkdir(parents=True)
    with pytest.raises(OSError):
        _evaluator(model, {1: "epoch_1"} if required else {})(
            result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1 if required else 0)


@pytest.mark.parametrize("required", [False, True])
def test_fashion_identity_contract_simulated_escaped_index(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, required: bool,
) -> None:
    """A labelled resolution double rejects an index outside snapshots."""

    (tmp_path / "snapshots").mkdir()
    _write_index(tmp_path, [])
    index = tmp_path / "snapshots" / "index.json"
    original = Path.resolve
    original_lstat = os.lstat
    hits: list[str] = []
    raw: list[str] = []
    def lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(_normal_path_text(os.fspath(path))) == index:
            hits.append("lstat")
            raw.append(os.fspath(path))
        return original_lstat(path, *args, **kwargs)
    def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        if path == index:
            hits.append("resolve")
            return tmp_path / "outside.json"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(fashion_mnist.os, "lstat", lstat)
    monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(ValueError, match="outside"):
        _evaluator(model, {1: "epoch_1"} if required else {})(
            result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1 if required else 0)
    assert hits == ["lstat", "resolve"]
    assert len(raw) == 1 and Path(_normal_path_text(raw[0])) == index
    if os.name == "nt":
        assert raw[0].startswith("\\\\?\\")


def test_fashion_identity_contract_restores_model_after_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure during a later load restores state and training mode."""

    config, model, rows = _writer_fixture(tmp_path, 2)
    model.eval()
    original_weight = model.weight.detach().clone()
    original_load = torch.load
    hits: list[int] = []
    def fail_second(*args: Any, **kwargs: Any) -> Any:
        hits.append(len(hits) + 1)
        if len(hits) == 2:
            raise RuntimeError("load failure")
        return original_load(*args, **kwargs)
    monkeypatch.setattr(fashion_mnist.torch, "load", fail_second)
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args: {
        "validation_cross_entropy": 0.5, "validation_accuracy": 0.75})
    evaluator = fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=None),
        schedule={1: "epoch_1", 2: "epoch_2"})
    with pytest.raises(RuntimeError, match="load failure"):
        evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=2)
    assert len(rows) == 2 and hits == [1, 2]
    assert not model.training and torch.equal(model.weight, original_weight)


def _evaluator(model: torch.nn.Module, schedule: dict[int, str] = SCHEDULE) -> Any:
    """Build an evaluator with an in-memory model and no data loading."""

    config = SimpleNamespace(source_config="configs/test-suite/fashion_linear/reference_condition/experiment.toml",
                             training=SimpleNamespace(validation_max_batches=1, epochs=4),
                             use_case=SimpleNamespace(name="fashion_linear"))
    workload = SimpleNamespace(model=model, evaluation_loader=None)
    return fashion_mnist._fashion_mnist_checkpoint_evaluator(
        config=config, workload=workload, schedule=schedule
    )


def _write_evidence(root: Path) -> list[dict[str, Any]]:
    """Write three small CPU snapshots and their completion index."""

    directory = root / "snapshots"
    directory.mkdir()
    rows = []
    for step, checkpoint_id in SCHEDULE.items():
        name = f"fashion_linear_{checkpoint_id}"
        role = f"fashion_linear_checkpoint_{checkpoint_id}"
        entry = write_scientific_snapshot(
            root, name=name, step=step, epoch=int(checkpoint_id[-1]),
            producer_result=root.as_posix(),
            producer_config="configs/test-suite/fashion_linear/reference_condition/experiment.toml",
            producer_resolved_toml_sha256="a" * 64,
            scientific_state={"model_state": {"weight": torch.tensor([[float(step)]])}},
            evaluation_role=role,
        )
        rows.append({**asdict(entry),
                     "checkpoint_id": checkpoint_id, "completed_global_step": step,
                     "completed_optimizer_steps": step, "snapshot_epoch": int(checkpoint_id[-1]),
                     "cumulative_training_wall_time_seconds_at_checkpoint": float(step)})
    _write_index(root, rows)
    return rows


def _write_index(root: Path, rows: list[Any]) -> None:
    """Write the supplied index rows to an existing snapshots directory."""

    (root / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8"
    )


def _evaluate(root: Path, model: torch.nn.Module, completed_steps: int = 5) -> Any:
    """Evaluate the selected confirmed prefix."""

    return _evaluator(model)(result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=completed_steps)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> torch.nn.Module:
    """Provide a CPU model and deterministic evaluation metrics."""

    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args: {
        "validation_cross_entropy": 0.5, "validation_accuracy": 0.75
    })
    return torch.nn.Linear(1, 1, bias=False)


@pytest.mark.parametrize("damage", ["missing", "missing_id", "duplicate", "wrong_step", "order",
                                    "bad_path", "escape", "absolute", "size", "digest",
                                    "missing_file", "malformed_row", "index_path"])
def test_invalid_checkpoint_evidence_fails(
    tmp_path: Path, model: torch.nn.Module, damage: str
) -> None:
    """Reject incomplete identities, malformed paths and changed snapshot bytes."""

    rows = _write_evidence(tmp_path)
    if damage == "missing":
        rows.pop(1)
    elif damage == "missing_id":
        del rows[1]["checkpoint_id"]
    elif damage == "duplicate":
        rows[1]["checkpoint_id"] = rows[0]["checkpoint_id"]
    elif damage == "wrong_step":
        rows[1]["completed_global_step"] = 3
    elif damage == "order":
        rows.reverse()
    elif damage in {"bad_path", "escape", "absolute", "index_path"}:
        value = {"bad_path": "", "escape": "../outside.pt", "absolute": str(tmp_path / "outside.pt"),
                 "index_path": "snapshots/other.pt"}[damage]
        rows[1]["path"] = value
    elif damage == "size":
        rows[1]["byte_length"] += 1
    elif damage == "digest":
        rows[1]["sha256"] = "0" * 64
    elif damage == "missing_file":
        rows[1]["path"] = "snapshots/missing.pt"
    elif damage == "malformed_row":
        rows[1] = None
    _write_index(tmp_path, rows)
    with pytest.raises((ValueError, OSError)):
        _evaluate(tmp_path, model)


def test_missing_index_fails_for_required_checkpoint(tmp_path: Path, model: torch.nn.Module) -> None:
    """A confirmed checkpoint cannot be evaluated without an index."""

    with pytest.raises((ValueError, OSError)):
        _evaluate(tmp_path, model)


def test_complete_schedule_and_partial_horizon(tmp_path: Path, model: torch.nn.Module) -> None:
    """Return ordered quality rows only for the confirmed schedule prefix."""

    rows = _write_evidence(tmp_path)
    full = _evaluate(tmp_path, model)["_checkpoint_metric_rows"]
    assert [(row["completed_global_step"], row["checkpoint_id"]) for row in full] == list(SCHEDULE.items())
    _write_index(tmp_path, rows[:2])
    partial = _evaluate(tmp_path, model, completed_steps=4)["_checkpoint_metric_rows"]
    assert [row["checkpoint_id"] for row in partial] == ["epoch_1", "epoch_2"]


def test_fashion_checkpoint_evaluates_authenticated_bytes(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replaced file cannot change the evaluated weights after authentication."""

    rows = _write_evidence(tmp_path)
    path = tmp_path / rows[0]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state"]["weight"] = torch.tensor([[99.0]])
    replacement = io.BytesIO()
    torch.save(payload, replacement)
    original_load = torch.load
    evaluated: list[float] = []
    model.train()
    original_weight = model.weight.detach().clone()

    def replace_before_load(source: Any, *args: Any, **kwargs: Any) -> Any:
        """Replace the first snapshot at the deserialisation boundary."""
        if not evaluated:
            path.write_bytes(replacement.getvalue())
        return original_load(source, *args, **kwargs)

    def record_quality(*args: Any) -> dict[str, float]:
        """Record the model state used for each quality result."""
        evaluated.append(float(model.weight.detach().item()))
        return {"validation_cross_entropy": 0.5, "validation_accuracy": 0.75}

    monkeypatch.setattr(fashion_mnist.torch, "load", replace_before_load)
    monkeypatch.setattr(fashion_mnist, "_evaluate", record_quality)
    _evaluate(tmp_path, model)
    assert evaluated == [2.0, 4.0, 5.0]
    assert model.training
    assert torch.equal(model.weight, original_weight)


def test_fashion_changed_snapshot_is_rejected_before_loading(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed file cannot reach snapshot deserialisation."""

    rows = _write_evidence(tmp_path)
    (tmp_path / rows[0]["path"]).write_bytes(b"changed")
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("loaded changed snapshot"))
    with pytest.raises(ValueError, match="file evidence"):
        _evaluate(tmp_path, model)


def test_fashion_static_escaped_link_is_never_read(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot link outside its directory is rejected before reading its target."""

    rows = _write_evidence(tmp_path)
    outside = tmp_path / "outside.pt"
    outside.write_bytes((tmp_path / rows[0]["path"]).read_bytes())
    link = tmp_path / "snapshots" / "escape.pt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("file link creation is unavailable")
    rows[0]["path"] = rows[0]["path"] = "snapshots/escape.pt"
    _write_index(tmp_path, rows)
    original_open = builtins.open
    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        """Fail if either the link or its target is opened."""
        if isinstance(file, (str, Path)) and Path(file) in {link, outside}:
            pytest.fail("escaped snapshot was read")
        return original_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", guarded_open)
    with pytest.raises(ValueError, match="outside snapshots"):
        _evaluate(tmp_path, model)


def test_empty_expected_schedule_needs_no_index(tmp_path: Path, model: torch.nn.Module) -> None:
    """A prefix before the first checkpoint does not require snapshot evidence."""

    assert _evaluate(tmp_path, model, completed_steps=1) == {}
    assert _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0) == {}


def test_unrelated_index_entry_is_ignored(tmp_path: Path, model: torch.nn.Module) -> None:
    """Only unrelated snapshots within the confirmed prefix can be ignored."""

    rows = _write_evidence(tmp_path)
    unrelated = _writer_unrelated(tmp_path)
    unrelated["step"] = 2
    unrelated["completed_global_step"] = 2
    unrelated["completed_optimizer_steps"] = 2
    rows.append(unrelated)
    _write_index(tmp_path, rows)
    assert len(_evaluate(tmp_path, model)["_checkpoint_metric_rows"]) == 3
    rows[-1]["step"] = 6
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError, match="prefix"):
        _evaluate(tmp_path, model)


@pytest.mark.parametrize("step", [2, 6])
def test_fashion_unrelated_completed_snapshot(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, step: int
) -> None:
    """Ignore fully indexed unrelated snapshots at scheduled and other steps."""

    rows = _write_evidence(tmp_path)
    path = tmp_path / "snapshots" / "unrelated.pt"
    name = "unrelated_snapshot"
    role = "unrelated_evaluation"
    torch.save({"format_version": "cat_scientific_snapshot_v1", "name": name,
                "step": step, "evaluation_role": role,
                "model_state": {"weight": torch.tensor([[99.0]])}}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    relative = path.relative_to(tmp_path).as_posix()
    unrelated = _writer_unrelated(tmp_path)
    rows.insert(1, {**unrelated, "name": name, "step": step, "epoch": 1, "evaluation_role": role,
                    "path": relative, "byte_length": path.stat().st_size, "sha256": digest,
                    "completed_global_step": step, "completed_optimizer_steps": step,
                    "snapshot_epoch": 1,
                    "cumulative_training_wall_time_seconds_at_checkpoint": float(step)})
    _write_index(tmp_path, rows)
    loaded: list[str] = []
    evaluated: list[float] = []
    original_load = torch.load

    def record_load(source: Any, *args: Any, **kwargs: Any) -> Any:
        """Record the digest of each deserialised snapshot."""

        loaded.append(hashlib.sha256(source.getvalue()).hexdigest())
        return original_load(source, *args, **kwargs)

    def record_evaluation(*args: Any) -> dict[str, float]:
        """Record the weight loaded for each evaluation."""

        evaluated.append(float(model.weight.detach().item()))
        return {"validation_cross_entropy": 0.5, "validation_accuracy": 0.75}

    monkeypatch.setattr(fashion_mnist.torch, "load", record_load)
    monkeypatch.setattr(fashion_mnist, "_evaluate", record_evaluation)
    if step == 6:
        with pytest.raises(ValueError, match="prefix"):
            _evaluate(tmp_path, model)
        assert loaded == []
        assert evaluated == []
        return
    result = _evaluate(tmp_path, model)["_checkpoint_metric_rows"]
    assert [(row["completed_global_step"], row["checkpoint_id"]) for row in result] == list(SCHEDULE.items())
    assert loaded == [rows[index]["sha256"] for index in (0, 2, 3)]
    assert evaluated == [2.0, 4.0, 5.0]


@pytest.mark.parametrize("schedule", [{}, {2: "epoch_1"}])
def test_fashion_prefix_absent_and_empty_index(tmp_path: Path, model: torch.nn.Module, schedule: dict[int, str]) -> None:
    """An empty prefix accepts an absent or valid empty index."""

    evaluator = _evaluator(model, schedule)
    assert evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0) == {}
    (tmp_path / "snapshots").mkdir()
    _write_index(tmp_path, [])
    assert evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0) == {}


@pytest.mark.parametrize("payload", ["not json", "{}", '{"format":"cat_snapshot_index","snapshots":[null]}'])
@pytest.mark.parametrize("schedule", [{}, {2: "epoch_1"}])
def test_fashion_prefix_malformed_present_index(tmp_path: Path, model: torch.nn.Module, payload: str, schedule: dict[int, str]) -> None:
    """A present malformed index fails even when no checkpoint is expected."""

    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "index.json").write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        _evaluator(model, schedule)(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0)


@pytest.mark.parametrize("step", [None, 0, -1, True, 2.0, "2", 6])
@pytest.mark.parametrize("scheduled", [False, True])
def test_fashion_prefix_invalid_index_step_precedes_loading(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, step: Any, scheduled: bool,
) -> None:
    """Invalid and future rows fail before any snapshot load or evaluation."""

    rows = _write_evidence(tmp_path)
    row = _writer_unrelated(tmp_path)
    row["step"] = step
    if scheduled:
        row["checkpoint_id"] = "epoch_4"
    rows.append(row)
    _write_index(tmp_path, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    with pytest.raises(ValueError, match="step|prefix|invalid fields"):
        _evaluate(tmp_path, model)


@pytest.mark.parametrize("step", [1, 2])
def test_fashion_prefix_future_row_without_expected_checkpoint(tmp_path: Path, model: torch.nn.Module, step: int) -> None:
    """An empty schedule cannot hide future scheduled or unrelated entries."""

    (tmp_path / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    row["step"] = step
    _write_index(tmp_path, [row])
    with pytest.raises(ValueError, match="prefix"):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0)


@pytest.mark.parametrize("completed_steps", [-1, True, 1.0, "1", None])
def test_fashion_prefix_invalid_completed_count(tmp_path: Path, model: torch.nn.Module, completed_steps: Any) -> None:
    """Confirmed step counts are nonnegative integers, excluding booleans."""

    with pytest.raises(ValueError, match="completed"):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=completed_steps)


@pytest.mark.parametrize("damage", ["missing", "empty", "duplicate", "checkpoint"])
def test_fashion_index_structure_empty_schedule_rejects_bad_rows(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Reject malformed in-prefix entries before loading or quality evaluation."""

    (tmp_path / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    rows = [row]
    if damage == "missing":
        del row["path"]
    elif damage == "empty":
        row["path"] = ""
    elif damage == "duplicate":
        rows.append(dict(row))
    else:
        row["checkpoint_id"] = "epoch_1"
    _write_index(tmp_path, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    with pytest.raises(ValueError):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


def test_fashion_index_structure_empty_schedule_accepts_valid_unrelated(
    tmp_path: Path, model: torch.nn.Module,
) -> None:
    """A valid unrelated in-prefix row is not a checkpoint."""

    (tmp_path / "snapshots").mkdir()
    _write_index(tmp_path, [_writer_unrelated(tmp_path)])
    assert _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1) == {}


@pytest.mark.parametrize("parent", ["absent", "directory", "file"])
def test_fashion_index_structure_parent_presence(tmp_path: Path, model: torch.nn.Module, parent: str) -> None:
    """Only a missing directory or index in a valid directory counts as absence."""

    path = tmp_path / "snapshots"
    if parent == "directory":
        path.mkdir()
    elif parent == "file":
        path.write_text("not a directory", encoding="utf-8")
    evaluator = _evaluator(model, {})
    if parent == "file":
        with pytest.raises((ValueError, OSError)):
            evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0)
    else:
        assert evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0) == {}
    with pytest.raises((ValueError, OSError)):
        _evaluator(model, {1: "epoch_1"})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1)


def test_fashion_index_structure_inaccessible_directory(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A directory permission error is not treated as an absent index."""

    path = tmp_path / "snapshots"
    path.mkdir()
    original = fashion_mnist.os.lstat
    hit: list[str] = []

    def denied(value: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(_normal_path_text(os.fspath(value))) == path:
            hit.append(os.fspath(value))
            raise PermissionError("denied")
        return original(value, *args, **kwargs)

    monkeypatch.setattr(fashion_mnist.os, "lstat", denied)
    with pytest.raises(PermissionError):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0)
    assert hit
    assert Path(_normal_path_text(hit[0])) == path
    if os.name == "nt":
        assert hit[0].startswith("\\\\?\\")


def test_fashion_index_structure_simulated_dangling_directory(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A labelled filesystem double models a present link with a missing target."""

    path = tmp_path / "snapshots"
    path.mkdir()
    original_lstat, original_stat = os.lstat, os.stat
    hits: list[str] = []
    raw_entries: list[str] = []

    def fake_lstat(value: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(_normal_path_text(os.fspath(value))) == path:
            hits.append("lstat")
            raw_entries.append(os.fspath(value))
            return os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        return original_lstat(value, *args, **kwargs)

    def fake_stat(value: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(_normal_path_text(os.fspath(value))) == path:
            hits.append("stat")
            raw_entries.append(os.fspath(value))
            raise FileNotFoundError("missing link target")
        return original_stat(value, *args, **kwargs)

    monkeypatch.setattr(fashion_mnist.os, "lstat", fake_lstat)
    monkeypatch.setattr(fashion_mnist.os, "stat", fake_stat)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    error = None
    try:
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0)
    except (ValueError, OSError) as exc:
        error = exc
    assert "lstat" in hits
    assert "stat" in hits
    assert hits.index("lstat") < hits.index("stat")
    assert all(Path(_normal_path_text(value)) == path for value in raw_entries)
    if os.name == "nt":
        assert all(value.startswith("\\\\?\\") for value in raw_entries)
    assert error is not None


@pytest.mark.parametrize("field", ["name", "evaluation_role"])
@pytest.mark.parametrize("partial", [False, True])
def test_fashion_lexical_index_scheduled_identity_without_id(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, field: str, partial: bool,
) -> None:
    """A filtered-out epoch identity cannot masquerade as an unrelated snapshot."""

    if partial:
        rows = _write_evidence(tmp_path)
        rows = rows[:1]
        schedule, completed = {2: "epoch_1"}, 2
    else:
        (tmp_path / "snapshots").mkdir()
        rows = []
        schedule, completed = {}, 1
    value = "fashion_linear_epoch_3" if field == "name" else "fashion_linear_checkpoint_epoch_3"
    unrelated = _writer_unrelated(tmp_path)
    unrelated[field] = value
    rows.append(unrelated)
    _write_index(tmp_path, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    with pytest.raises(ValueError):
        _evaluator(model, schedule)(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=completed)


@pytest.mark.parametrize("kind", ["dangling_directory", "dangling_index", "escaped_directory"])
def test_fashion_index_structure_real_invalid_links(tmp_path: Path, model: torch.nn.Module, kind: str) -> None:
    """Real dangling and escaped links are rejected when link creation is available."""

    snapshots = tmp_path / "snapshots"
    if kind == "dangling_index":
        snapshots.mkdir()
        link, target = snapshots / "index.json", snapshots / "missing.json"
    else:
        link = snapshots
        target = tmp_path / "missing" if kind == "dangling_directory" else tmp_path.parent
    try:
        link.symlink_to(target, target_is_directory=kind != "dangling_index")
    except OSError:
        pytest.skip("link creation is unavailable")
    with pytest.raises((ValueError, OSError)):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0)


@pytest.mark.parametrize("present", [False, True])
@pytest.mark.parametrize("required", [False, True])
def test_fashion_full_index_simulated_escaped_directory(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, present: bool, required: bool,
) -> None:
    """Simulate an existing escaped directory and check the host containment decision."""

    root = tmp_path / "result"
    root.mkdir()
    entry = root / "snapshots"
    entry.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if present:
        _write_index(root, [])
    original_resolve, original_lstat, original_stat = Path.resolve, os.lstat, os.stat
    hits: list[str] = []
    raw: list[str] = []

    def resolve(value: Path, *args: Any, **kwargs: Any) -> Path:
        if value == entry:
            hits.append("resolve")
            return outside
        return original_resolve(value, *args, **kwargs)

    def lstat(value: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(_normal_path_text(os.fspath(value))) == entry:
            hits.append("lstat")
            raw.append(os.fspath(value))
        return original_lstat(value, *args, **kwargs)

    def target_stat(value: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(_normal_path_text(os.fspath(value))) == entry:
            hits.append("stat")
            raw.append(os.fspath(value))
        return original_stat(value, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(fashion_mnist.os, "lstat", lstat)
    monkeypatch.setattr(fashion_mnist.os, "stat", target_stat)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    error = None
    try:
        _evaluator(model, {1: "epoch_1"} if required else {})(
            result_dir=root, terminal_metadata=TERMINAL_METADATA, completed_steps=1 if required else 0
        )
    except (ValueError, OSError) as exc:
        error = exc
    assert "lstat" in hits and "stat" in hits
    assert hits.index("lstat") < hits.index("stat")
    assert all(Path(_normal_path_text(value)) == entry for value in raw)
    if os.name == "nt":
        assert all(value.startswith("\\\\?\\") for value in raw)
    assert isinstance(error, ValueError) and "outside" in str(error)
    assert "resolve" in hits


@pytest.mark.parametrize("required", [False, True])
def test_fashion_full_index_absent_index_control(tmp_path: Path, model: torch.nn.Module, required: bool) -> None:
    """Only an empty expected schedule permits a genuinely missing index."""

    (tmp_path / "snapshots").mkdir()
    evaluator = _evaluator(model, {1: "epoch_1"} if required else {})
    if required:
        with pytest.raises(FileNotFoundError):
            evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1)
    else:
        assert evaluator(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=0) == {}


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("damage", ["absolute", "drive", "parent", "optional_empty", "optional_null", "optional_different",
                                     "optional_escape", "duplicate", "alias", "global_bool", "global_string",
                                     "global_conflict", "global_future", "optimizer_bool", "optimizer_string",
                                     "optimizer_conflict", "optimizer_future"])
def test_fashion_full_index_rejects_unrelated_invalid_rows(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, partial: bool, damage: str,
) -> None:
    """Unrelated rows cannot contradict path or confirmed-step evidence."""

    if partial:
        rows = _write_evidence(tmp_path)[:1]
    else:
        (tmp_path / "snapshots").mkdir()
        rows = []
    row = _writer_unrelated(tmp_path)
    if damage == "absolute":
        row["path"] = str(tmp_path / "outside.pt")
    elif damage == "drive":
        row["path"] = "C:outside.pt"
    elif damage == "parent":
        row["path"] = "../outside.pt"
    elif damage.startswith("optional_"):
        row["path"] = {"optional_empty": "", "optional_null": None, "optional_different": "snapshots/different.pt",
                                "optional_escape": "../outside.pt"}[damage]
    elif damage in {"duplicate", "alias"}:
        target = rows[0]["path"] if rows else row["path"]
        if not rows:
            rows.append(dict(row))
        row["path"] = target if damage == "duplicate" else target.replace("snapshots/", "snapshots/./")
    else:
        field, kind = damage.split("_")
        row["completed_global_step" if field == "global" else "completed_optimizer_steps"] = {
            "bool": True, "string": "1", "conflict": 2, "future": 9,
        }[kind]
    rows.append(row)
    _write_index(tmp_path, rows)
    monkeypatch.setattr(fashion_mnist.torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    monkeypatch.setattr(fashion_mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("quality evaluated"))
    with pytest.raises(ValueError):
        _evaluator(model, {2: "epoch_1"} if partial else {})(
            result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=2
        )


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_fashion_full_index_accepts_valid_unrelated_row(
    tmp_path: Path, model: torch.nn.Module, partial: bool, optional: bool,
) -> None:
    """An unrelated row needs neither a file nor optional completion fields."""

    if partial:
        rows = _write_evidence(tmp_path)[:1]
    else:
        (tmp_path / "snapshots").mkdir()
        rows = []
    row = _writer_unrelated(tmp_path)
    if optional:
        row.update(path=row["path"], completed_global_step=1, completed_optimizer_steps=1)
    rows.append(row)
    _write_index(tmp_path, rows)
    result = _evaluator(model, {2: "epoch_1"} if partial else {})(
        result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=2
    )
    assert bool(result) == partial


def test_fashion_full_index_rejects_simulated_resolved_escape(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A labelled resolution double models an unrelated target outside snapshots."""

    (tmp_path / "snapshots").mkdir()
    row = _writer_unrelated(tmp_path)
    _write_index(tmp_path, [row])
    target = tmp_path / row["path"]
    original = Path.resolve
    hits: list[Path] = []

    def resolve(value: Path, *args: Any, **kwargs: Any) -> Path:
        if value == target:
            hits.append(value)
            return tmp_path / "outside.pt"
        return original(value, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    error = None
    try:
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA, completed_steps=1)
    except ValueError as exc:
        error = exc
    assert error is not None
    assert hits == [target]


@pytest.mark.parametrize("placement", ["appended", "substituted"])
def test_fashion_unknown_checkpoint_id(
    tmp_path: Path, model: torch.nn.Module, placement: str
) -> None:
    """Reject unknown checkpoint IDs added to or substituted into the schedule."""

    rows = _write_evidence(tmp_path)
    if placement == "appended":
        row = rows[-1].copy()
        row["checkpoint_id"] = "unknown"
        row["path"] = row["path"] = "snapshots/unknown.pt"
        rows.append(row)
    else:
        rows[1]["checkpoint_id"] = "unknown"
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError) as exc_info:
        _evaluate(tmp_path, model)
    assert str(exc_info.value) == "Fashion-MNIST checkpoint completions do not match the confirmed schedule"


@pytest.mark.parametrize("retained", ["name", "role", "both", "neither"])
def test_missing_checkpoint_id_and_changed_identities_fail(
    tmp_path: Path, model: torch.nn.Module, retained: str
) -> None:
    """Reject missing IDs with scheduled identities or a replaced checkpoint."""

    rows = _write_evidence(tmp_path)
    del rows[1]["checkpoint_id"]
    if retained not in {"name", "both"}:
        rows[1]["name"] = "unrelated_snapshot"
    if retained not in {"role", "both"}:
        rows[1]["evaluation_role"] = "unrelated_evaluation"
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)


def test_model_and_training_mode_are_restored_after_evaluation_error(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluation errors restore the original parameters and training mode."""

    _write_evidence(tmp_path)
    model.train()
    original = model.weight.detach().clone()

    def fail(*args: Any) -> Any:
        """Change mode after loading a checkpoint and raise an evaluation error."""

        model.eval()
        raise ValueError("evaluation failed")

    monkeypatch.setattr(fashion_mnist, "_evaluate", fail)
    with pytest.raises(ValueError, match="evaluation failed"):
        _evaluate(tmp_path, model)
    assert model.training
    assert torch.equal(model.weight, original)


@pytest.mark.parametrize("field,value", [
    ("name", None), ("name", "fashion_linear_epoch_3"),
    ("step", None), ("step", "4"), ("step", 5),
    ("evaluation_role", None), ("evaluation_role", "fashion_linear_checkpoint_epoch_3"),
])
def test_snapshot_payload_identity_must_match_index(
    tmp_path: Path, model: torch.nn.Module, field: str, value: Any
) -> None:
    """Reject altered or absent payload identity even when file evidence matches."""

    rows = _write_evidence(tmp_path)
    path = tmp_path / rows[1]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if value is None:
        del payload[field]
    else:
        payload[field] = value
    torch.save(payload, path)
    rows[1]["byte_length"] = path.stat().st_size
    rows[1]["sha256"] = rows[1]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)


@pytest.mark.parametrize("field", ["name", "evaluation_role"])
def test_index_identity_must_match_checkpoint(
    tmp_path: Path, model: torch.nn.Module, field: str
) -> None:
    """Reject an index identity that names another scheduled checkpoint."""

    rows = _write_evidence(tmp_path)
    rows[1][field] = rows[2][field]
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)


def test_swapped_checkpoint_files_fail_with_matching_index_digests(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    """A checkpoint cannot consume another checkpoint's fully indexed file."""

    rows = _write_evidence(tmp_path)
    for field in ("name", "evaluation_role", "path", "path", "byte_length",
                  "sha256", "sha256"):
        rows[0][field], rows[1][field] = rows[1][field], rows[0][field]
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)


def test_same_step_unrelated_snapshot_cannot_replace_checkpoint(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    """Matching file bytes and step do not make another snapshot a checkpoint."""

    rows = _write_evidence(tmp_path)
    path = tmp_path / rows[1]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["name"] = rows[1]["name"] = "unrelated_snapshot"
    payload["evaluation_role"] = rows[1]["evaluation_role"] = "unrelated_evaluation"
    torch.save(payload, path)
    rows[1]["byte_length"] = path.stat().st_size
    rows[1]["sha256"] = rows[1]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_index(tmp_path, rows)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)


def test_unrelated_snapshot_at_scheduled_step_is_ignored(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    """A separate snapshot at the same step does not replace a completion."""

    rows = _write_evidence(tmp_path)
    unrelated = _writer_unrelated(tmp_path)
    unrelated["step"] = 2
    unrelated["completed_global_step"] = 2
    unrelated["completed_optimizer_steps"] = 2
    rows.insert(1, unrelated)
    _write_index(tmp_path, rows)
    assert len(_evaluate(tmp_path, model)["_checkpoint_metric_rows"]) == 3


def test_model_and_mode_are_restored_after_payload_identity_failure(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later bad payload cannot leave an earlier checkpoint loaded."""

    rows = _write_evidence(tmp_path)
    path = tmp_path / rows[1]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["step"] = 5
    torch.save(payload, path)
    rows[1]["byte_length"] = path.stat().st_size
    rows[1]["sha256"] = rows[1]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_index(tmp_path, rows)
    model.train()
    original = model.weight.detach().clone()

    def evaluate_and_change_mode(*args: Any) -> dict[str, float]:
        """Change model mode during the first checkpoint evaluation."""

        model.eval()
        return {"validation_cross_entropy": 0.5, "validation_accuracy": 0.75}

    monkeypatch.setattr(fashion_mnist, "_evaluate", evaluate_and_change_mode)
    with pytest.raises(ValueError):
        _evaluate(tmp_path, model)
    assert model.training
    assert torch.equal(model.weight, original)


@pytest.mark.parametrize("field,value", [
    ("both", 99),
    ("epoch", 99), ("snapshot_epoch", 99),
    ("epoch", None), ("snapshot_epoch", None),
    ("epoch", "2"), ("snapshot_epoch", "2"),
    ("epoch", 2.0), ("snapshot_epoch", 2.0),
    ("epoch", True), ("snapshot_epoch", True),
])
def test_index_epochs_match_scheduled_checkpoint_before_load(
    tmp_path: Path, model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch,
    field: str, value: Any,
) -> None:
    """Reject incorrect epoch evidence before loading the affected snapshot."""

    rows = _write_evidence(tmp_path)
    if field == "both":
        rows[1]["epoch"] = rows[1]["snapshot_epoch"] = value
    elif value is None:
        del rows[1][field]
    else:
        rows[1][field] = value
    _write_index(tmp_path, rows)
    loaded: list[str] = []
    original_load = torch.load

    def record_load(source: Any, *args: Any, **kwargs: Any) -> Any:
        """Record the digest of each deserialised snapshot."""

        loaded.append(hashlib.sha256(source.getvalue()).hexdigest())
        return original_load(source, *args, **kwargs)

    monkeypatch.setattr(fashion_mnist.torch, "load", record_load)
    with pytest.raises(ValueError, match="epoch|invalid fields"):
        _evaluate(tmp_path, model)
    assert rows[1]["sha256"] not in loaded


def test_regular_and_bounded_final_epoch_identities(
    tmp_path: Path, model: torch.nn.Module
) -> None:
    """A bounded final partial epoch does not create a checkpoint."""

    config = SimpleNamespace(training=SimpleNamespace(epochs=4, max_steps=5))
    workload = SimpleNamespace(train_loader=range(2))
    schedule = fashion_mnist._fashion_mnist_checkpoint_schedule(config, workload)
    assert schedule == {2: "epoch_1", 4: "epoch_2"}
    rows = _write_evidence(tmp_path)
    _write_index(tmp_path, rows[:2])
    rows = _evaluator(model, schedule)(result_dir=tmp_path, terminal_metadata=TERMINAL_METADATA,
                                       completed_steps=5)["_checkpoint_metric_rows"]
    assert [row["checkpoint_id"] for row in rows] == ["epoch_1", "epoch_2"]
