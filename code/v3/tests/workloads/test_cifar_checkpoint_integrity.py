"""Host checks for CIFAR checkpoint identity and evaluation order."""

from __future__ import annotations

import builtins
import json
import hashlib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from experiments.outputs import write_scientific_snapshot
from experiments.workloads import cifar10


def _row(root: Path, model: torch.nn.Module, step: int, epoch: int) -> dict[str, Any]:
    """Write a real snapshot and return its completion record."""
    entry = asdict(write_scientific_snapshot(
        root, name=f"cifar_epoch_{epoch}", step=step, epoch=epoch,
        producer_result=root.as_posix(), producer_config="config.toml",
        producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="evaluation",
    ))
    entry.update(checkpoint_id=f"epoch_{epoch}", snapshot_epoch=epoch,
                 completed_global_step=step, completed_optimizer_steps=step,
                 snapshot_path=entry["path"], snapshot_sha256=entry["sha256"],
                 cumulative_training_wall_time_seconds_at_checkpoint=float(step))
    return entry


def _index(root: Path, rows: list[dict[str, Any]]) -> None:
    """Write the snapshot index consumed by the checkpoint evaluator."""
    (root / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")


def _run(root: Path, model: torch.nn.Module, completed: int = 5, *,
         metadata: Any = ..., source: Any = "config.toml", schedule: Any = ...) -> Any:
    """Evaluate a two-epoch schedule ending at a bounded partial step."""
    workload = SimpleNamespace(model=model, evaluation_loader=(), train_loader=[0, 1])
    config = SimpleNamespace(source_config=source, training=SimpleNamespace(validation_max_batches=0))
    if metadata is ...:
        metadata = SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64})
    if schedule is ...:
        schedule = {2: "epoch_1", 4: "epoch_2", 5: "epoch_3"}
    evaluator = cifar10._cifar10_checkpoint_evaluator(
        config=config, workload=workload, schedule=schedule)
    return evaluator(result_dir=root, terminal_metadata=metadata, completed_steps=completed)


@pytest.mark.parametrize("position", [0, 2])
@pytest.mark.parametrize("field", ["producer_result", "producer_config", "producer_resolved_toml_sha256"])
@pytest.mark.parametrize("damage", ["different", "missing", "invalid"])
def test_checkpoint_rejects_bad_producer_before_any_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, position: int, field: str, damage: str) -> None:
    """Reject each bad producer field, including on a later completion."""
    model = torch.nn.Linear(1, 1)
    rows = [_row(tmp_path, model, step, epoch) for step, epoch in ((2, 1), (4, 2), (5, 3))]
    if damage == "missing":
        del rows[position][field]
    elif damage == "invalid":
        rows[position][field] = None
    else:
        rows[position][field] = {"producer_result": (tmp_path / "other").as_posix(),
                                 "producer_config": "other.toml",
                                 "producer_resolved_toml_sha256": "b" * 64}[field]
    _index(tmp_path, rows)
    loads: list[Any] = []
    evaluations: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args, **kwargs: evaluations.append(args))
    with pytest.raises(CATConfigurationError):
        _run(tmp_path, model)
    assert not loads and not evaluations


@pytest.mark.parametrize("metadata", [None, SimpleNamespace(), SimpleNamespace(provenance=None),
                                      SimpleNamespace(provenance={}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": None}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": "g" * 64}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 63}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": "A" * 64}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": "b" * 64})])
def test_checkpoint_rejects_bad_terminal_metadata_before_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: Any) -> None:
    """Require a valid terminal digest that matches the snapshot producer."""
    model = torch.nn.Linear(1, 1)
    _index(tmp_path, [_row(tmp_path, model, 2, 1)])
    loads: list[Any] = []
    evaluations: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args, **kwargs: evaluations.append(args))
    with pytest.raises(CATConfigurationError, match="producer"):
        _run(tmp_path, model, completed=2, metadata=metadata)
    assert not loads and not evaluations


@pytest.mark.parametrize("source", [None, "", 42, "other.toml"])
def test_checkpoint_rejects_bad_source_config_before_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: Any) -> None:
    """Require a valid source path that matches the snapshot producer."""
    model = torch.nn.Linear(1, 1)
    _index(tmp_path, [_row(tmp_path, model, 2, 1)])
    loads: list[Any] = []
    evaluations: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args, **kwargs: evaluations.append(args))
    with pytest.raises(CATConfigurationError, match="producer"):
        _run(tmp_path, model, completed=2, source=source)
    assert not loads and not evaluations


def test_empty_schedule_and_prefix_need_no_producer_metadata(tmp_path: Path) -> None:
    """Empty schedules and unreached prefixes require no producer metadata."""
    model = torch.nn.Linear(1, 1)
    assert _run(tmp_path, model, metadata=None, source=None, schedule={}) == {}
    assert _run(tmp_path, model, completed=0, metadata=None, source=None) == {}


def test_unrelated_index_row_does_not_require_checkpoint_producer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignore unrelated index rows when checking the scheduled producer."""
    model = torch.nn.Linear(1, 1)
    unrelated = _row(tmp_path, model, 9, 9)
    del unrelated["checkpoint_id"]
    unrelated["producer_resolved_toml_sha256"] = "b" * 64
    scheduled = _row(tmp_path, model, 2, 1)
    assert unrelated["path"] != scheduled["path"]
    _index(tmp_path, [unrelated, scheduled])
    monkeypatch.setattr(cifar10, "_evaluate", lambda *args: {
        "validation_cross_entropy": 1.0, "validation_accuracy": 0.5})
    rows = _run(tmp_path, model, completed=2)["_checkpoint_metric_rows"]
    assert len(rows) == 1
    assert rows[0]["checkpoint_id"] == "epoch_1"
    assert rows[0]["checkpoint_validation_cross_entropy"] == 1.0


def test_checkpoint_orders_epochs_and_preserves_valid_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Evaluate shuffled records in order and retain the scheduled partial snapshot."""
    model = torch.nn.Linear(1, 1, bias=False)
    rows = []
    for step, epoch in ((2, 1), (4, 2), (5, 3)):
        with torch.no_grad():
            model.weight.fill_(epoch)
        rows.append(_row(tmp_path, model, step, epoch))
    with torch.no_grad():
        model.weight.fill_(9)
    model.eval()
    _index(tmp_path, [rows[2], rows[0], rows[1]])
    seen: list[float] = []

    def evaluate(current: Any, *_args: Any) -> dict[str, float]:
        seen.append(float(current.weight.item()))
        return {"validation_cross_entropy": seen[-1], "validation_accuracy": 0.5}

    monkeypatch.setattr(cifar10, "_evaluate", evaluate)
    result = _run(tmp_path, model)
    assert seen == [1.0, 2.0, 3.0]
    assert [row["completed_global_step"] for row in result["_checkpoint_metric_rows"]] == [2, 4, 5]
    assert model.weight.item() == 9 and not model.training


def test_checkpoint_evaluates_authenticated_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file replacement at deserialisation cannot change the indexed model."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    with torch.no_grad():
        model.weight.fill_(1)
    row = _row(tmp_path, model, 2, 1)
    path = tmp_path / row["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state"]["weight"].fill_(7)
    replacement = tmp_path / "replacement.pt"
    torch.save(payload, replacement)
    replacement_bytes = replacement.read_bytes()
    _index(tmp_path, [row])
    with torch.no_grad():
        model.weight.fill_(9)
    seen: list[float] = []
    original_load = torch.load

    def replace_then_load(source: Any, *args: Any, **kwargs: Any) -> Any:
        path.write_bytes(replacement_bytes)
        return original_load(source, *args, **kwargs)

    def evaluate(current: Any, *_args: Any) -> dict[str, float]:
        seen.append(float(current.weight.item()))
        return {"validation_cross_entropy": seen[-1], "validation_accuracy": 0.5}

    monkeypatch.setattr(torch, "load", replace_then_load)
    monkeypatch.setattr(cifar10, "_evaluate", evaluate)
    result = _run(tmp_path, model, completed=2)
    assert seen == [1.0]
    assert result["_checkpoint_metric_rows"][0]["sha256"] == row["sha256"]
    assert model.weight.item() == 9 and not model.training


def test_checkpoint_rejects_change_after_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a snapshot changed after preflight and before its evaluation read."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    row = _row(tmp_path, model, 2, 1)
    path = tmp_path / row["path"]
    _index(tmp_path, [row])
    original_hash = cifar10.sha256_file
    loads: list[Any] = []

    def hash_then_change(source: Path) -> str:
        digest = original_hash(source)
        path.write_bytes(b"changed snapshot")
        return digest

    monkeypatch.setattr(cifar10, "sha256_file", hash_then_change)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    with pytest.raises(CATConfigurationError, match="invalid file evidence"):
        _run(tmp_path, model, completed=2)
    assert not loads and not model.training


def test_checkpoint_does_not_read_escaped_file_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a static escaping file link before opening its target."""
    root = tmp_path / "result"
    model = torch.nn.Linear(1, 1)
    row = _row(root, model, 2, 1)
    outside = tmp_path / "outside.pt"
    outside.write_bytes((root / row["path"]).read_bytes())
    link = root / "snapshots" / "escape.pt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("file link creation is unavailable")
    row["path"] = row["snapshot_path"] = "snapshots/escape.pt"
    _index(root, [row])
    original_hash = cifar10.sha256_file
    original_open = builtins.open
    reads: list[Path] = []

    def track_hash(source: Path) -> str:
        reads.append(Path(source).resolve())
        return original_hash(source)

    def track_open(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (str, Path)):
            reads.append(Path(source).resolve())
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(cifar10, "sha256_file", track_hash)
    monkeypatch.setattr(builtins, "open", track_open)
    with pytest.raises(CATConfigurationError, match="invalid or duplicate path"):
        _run(root, model, completed=2)
    assert outside.resolve() not in reads


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected", "epoch", "step", "digest",
                                      "bytes", "escape", "missing_file", "partial_digest", "partial_epoch"])
def test_checkpoint_rejects_invalid_records_before_loading(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """Reject incomplete, inconsistent or corrupted checkpoint evidence before loading."""
    model = torch.nn.Linear(1, 1)
    rows = [_row(tmp_path, model, step, epoch) for step, epoch in ((2, 1), (4, 2), (5, 3))]
    if mutation == "missing":
        rows.pop(1)
    elif mutation == "duplicate":
        rows.append(dict(rows[0]))
    elif mutation == "unexpected":
        rows[1]["checkpoint_id"] = "epoch_9"
    elif mutation == "epoch":
        rows[1]["snapshot_epoch"] = 9
    elif mutation == "step":
        rows[1]["completed_optimizer_steps"] = 3
    elif mutation == "digest":
        rows[1]["sha256"] = "0" * 64
    elif mutation == "bytes":
        path = tmp_path / rows[1]["path"]
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
    elif mutation == "escape":
        rows[1]["path"] = rows[1]["snapshot_path"] = "snapshots/../outside.pt"
    elif mutation == "missing_file":
        rows[1]["path"] = rows[1]["snapshot_path"] = "snapshots/missing.pt"
    elif mutation == "partial_digest":
        rows[2]["sha256"] = "0" * 64
    else:
        rows[2]["snapshot_epoch"] = 9
    _index(tmp_path, rows)
    calls: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    with pytest.raises((CATConfigurationError, ValueError, FileNotFoundError)):
        _run(tmp_path, model)
    assert not calls


def test_zero_prefix_without_index_returns_no_checkpoints(tmp_path: Path) -> None:
    """A prefix with no snapshots does not need an index."""
    assert _run(tmp_path, torch.nn.Linear(1, 1), completed=0) == {}


@pytest.mark.parametrize("completed", [0, 2, 4])
def test_checkpoint_rejects_completion_beyond_confirmed_prefix(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: int) -> None:
    """A scheduled completion cannot claim a step beyond the confirmed prefix."""
    model = torch.nn.Linear(1, 1)
    rows = [_row(tmp_path, model, step, epoch) for step, epoch in ((2, 1), (4, 2), (5, 3))]
    _index(tmp_path, rows)
    loads: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    with pytest.raises(CATConfigurationError, match="checkpoint"):
        _run(tmp_path, model, completed=completed)
    assert not loads


def test_checkpoint_rejects_escaping_snapshot_directory_resolution(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a snapshots directory resolved outside the result root before index access."""
    root = tmp_path / "result"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    model = torch.nn.Linear(1, 1)
    _index(outside, [_row(outside, model, 2, 1)])
    (root / "snapshots").mkdir()
    _index(root, [_row(root, model, 2, 1)])
    original_resolve = Path.resolve

    def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        if path == root / "snapshots":
            return original_resolve(outside / "snapshots", *args, **kwargs)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    loads: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    with pytest.raises(CATConfigurationError, match="checkpoint snapshot directory"):
        _run(root, model, completed=2)
    assert not loads


def test_checkpoint_rejects_real_escaping_snapshot_directory(tmp_path: Path) -> None:
    """Reject a real directory link when Windows permits link creation."""
    root = tmp_path / "result"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    model = torch.nn.Linear(1, 1)
    _index(outside, [_row(outside, model, 2, 1)])
    try:
        (root / "snapshots").symlink_to(outside / "snapshots", target_is_directory=True)
    except OSError:
        pytest.skip("directory link creation is unavailable")
    with pytest.raises(CATConfigurationError, match="checkpoint"):
        _run(root, model, completed=2)


@pytest.mark.parametrize("step,epoch", [(2, 1), (5, 3)])
@pytest.mark.parametrize("invalid", ["wrong", "missing", "string", "boolean"])
def test_checkpoint_rejects_payload_step_mismatch(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: int, epoch: int, invalid: str) -> None:
    """Reject a correctly hashed snapshot whose payload step does not match its schedule."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    rows = []
    for row_step, row_epoch in ((2, 1), (4, 2), (5, 3)):
        with torch.no_grad():
            model.weight.fill_(row_epoch)
        rows.append(_row(tmp_path, model, row_step, row_epoch))
    row = rows[epoch - 1]
    path = tmp_path / row["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if invalid == "missing":
        del payload["step"]
    else:
        payload["step"] = {"wrong": step + 1, "string": str(step), "boolean": True}[invalid]
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    row["sha256"] = row["snapshot_sha256"] = digest
    row["byte_length"] = path.stat().st_size
    _index(tmp_path, rows)
    with torch.no_grad():
        model.weight.fill_(9)
    seen: list[float] = []

    def evaluate(current: Any, *_args: Any) -> dict[str, float]:
        seen.append(float(current.weight.item()))
        return {"validation_cross_entropy": 1.0, "validation_accuracy": 0.5}

    monkeypatch.setattr(cifar10, "_evaluate", evaluate)
    with pytest.raises(CATConfigurationError, match="checkpoint.*step"):
        _run(tmp_path, model)
    assert seen == list(map(float, range(1, epoch)))
    assert model.weight.item() == 9 and not model.training
