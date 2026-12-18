"""CPU checks for WikiText checkpoint identity and confirmed evaluation."""

from __future__ import annotations

import builtins
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from experiments.outputs import write_scientific_snapshot
from experiments.workloads import wikitext2


def _entry(root: Path, model: torch.nn.Module, step: int, name: str = "transformer_wikitext2") -> dict[str, Any]:
    """Write a scientific snapshot and return its completed index row."""
    epoch = step // 2
    entry = asdict(write_scientific_snapshot(
        root, name=f"{name}_epoch_{epoch}", step=step, epoch=epoch,
        producer_result=root.as_posix(), producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role=f"{name}_checkpoint_epoch_{epoch}",
    ))
    entry.update(checkpoint_id=f"epoch_{epoch}", snapshot_epoch=epoch, completed_global_step=step,
                 completed_optimizer_steps=step,
                 cumulative_training_wall_time_seconds_at_checkpoint=float(step))
    return entry


def _index(root: Path, rows: list[dict[str, Any]]) -> None:
    """Write the ordinary snapshot index."""
    (root / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")


def _run(root: Path, model: torch.nn.Module, completed: int = 2, name: str = "transformer_wikitext2") -> Any:
    """Run the real evaluator with host-owned model and terminal provenance."""
    config = SimpleNamespace(training=SimpleNamespace(validation_max_batches=1), source_config=Path("config.toml"),
                             use_case=SimpleNamespace(name=name))
    evaluator = wikitext2._wikitext_checkpoint_evaluator(
        config=config, model=model, evaluation_loader=(), schedule={2: "epoch_1", 4: "epoch_2"})
    metadata = SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64})
    return evaluator(result_dir=root, terminal_metadata=metadata, completed_steps=completed)


def _metrics(model: torch.nn.Module, *_args: Any) -> dict[str, float]:
    """Return measurable quality for a host checkpoint weight."""
    value = float(model.weight[0, 0].detach())
    return {"validation_nll": value, "validation_perplexity": value + 1, "validation_next_token_accuracy": 0.5}


def test_checkpoint_rejects_replaced_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid replacement with a different file digest cannot be evaluated."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    entry = _entry(tmp_path, model, 2)
    path = tmp_path / entry["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state"]["weight"].fill_(7)
    torch.save(payload, path)
    _index(tmp_path, [entry])
    calls: list[Any] = []
    def metrics(*args: Any) -> dict[str, float]:
        calls.append(args)
        return _metrics(*args)

    monkeypatch.setattr(wikitext2, "_evaluate_language_model", metrics)
    with pytest.raises((CATConfigurationError, ValueError), match="checkpoint|snapshot"):
        _run(tmp_path, model)
    assert not calls and not model.training


def test_checkpoint_evaluates_authenticated_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replacement at deserialisation cannot alter the model named by the digest."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    with torch.no_grad():
        model.weight.fill_(1)
    entry = _entry(tmp_path, model, 2)
    path = tmp_path / entry["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state"]["weight"].fill_(7)
    replacement = tmp_path / "replacement.pt"
    torch.save(payload, replacement)
    replacement_bytes = replacement.read_bytes()
    _index(tmp_path, [entry])
    with torch.no_grad():
        model.weight.fill_(9)
    original_load = torch.load

    def replace_then_load(source: Any, *args: Any, **kwargs: Any) -> Any:
        path.write_bytes(replacement_bytes)
        return original_load(source, *args, **kwargs)

    monkeypatch.setattr(torch, "load", replace_then_load)
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", _metrics)
    result = _run(tmp_path, model)
    row = result["_checkpoint_metric_rows"][0]
    assert row["validation_nll"] == 1
    assert row["sha256"] == entry["sha256"]
    assert model.weight.item() == 9 and not model.training


@pytest.mark.parametrize("name", ["transformer_wikitext2", "moe_wikitext2"])
def test_checkpoint_order_prefix_and_restoration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Evaluate shuffled confirmed rows in order and restore original state."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    rows = []
    for step in (2, 4):
        with torch.no_grad():
            model.weight.fill_(step / 2)
        rows.append(_entry(tmp_path, model, step, name))
    with torch.no_grad():
        model.weight.fill_(9)
    extra = _entry(tmp_path, model, 1, name)
    for key in ("checkpoint_id", "snapshot_epoch", "completed_global_step", "completed_optimizer_steps",
                "cumulative_training_wall_time_seconds_at_checkpoint"):
        del extra[key]
    _index(tmp_path, [extra, rows[1], rows[0]])
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", _metrics)
    result = _run(tmp_path, model, completed=4, name=name)
    assert [row["validation_nll"] for row in result["_checkpoint_metric_rows"]] == [1, 2]
    assert model.weight.item() == 9 and not model.training


@pytest.mark.parametrize("name", ["transformer_wikitext2", "moe_wikitext2"])
@pytest.mark.parametrize("extra_step", [1, 2])
@pytest.mark.parametrize("extra_first", [False, True])
def test_checkpoint_allows_unrelated_confirmed_snapshots(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, extra_step: int, extra_first: bool) -> None:
    """Unrelated snapshots may share checkpoint steps or use other confirmed steps."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    rows = []
    for step in (2, 4):
        with torch.no_grad():
            model.weight.fill_(step / 2)
        rows.append(_entry(tmp_path, model, step, name))
    extra = asdict(write_scientific_snapshot(
        tmp_path, name="other_evaluation", step=extra_step, epoch=1,
        producer_result=tmp_path.as_posix(), producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="other_evaluation",
    ))
    _index(tmp_path, [extra, *reversed(rows)] if extra_first else [*reversed(rows), extra])
    with torch.no_grad():
        model.weight.fill_(9)
    seen: list[float] = []

    def metrics(current: torch.nn.Module, *_args: Any) -> dict[str, float]:
        seen.append(float(current.weight.item()))
        current.train()
        return _metrics(current)

    monkeypatch.setattr(wikitext2, "_evaluate_language_model", metrics)
    result = _run(tmp_path, model, completed=4, name=name)
    assert seen == [1, 2]
    assert [row["checkpoint_id"] for row in result["_checkpoint_metric_rows"]] == ["epoch_1", "epoch_2"]
    assert model.weight.item() == 9 and not model.training


@pytest.mark.parametrize("mutation", ["step", "id", "unexpected_step", "unexpected_id", "missing",
                                      "invalid_id", "path_collision"])
def test_checkpoint_rejects_checkpoint_identity_collisions(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """Unrelated entries cannot hide invalid or missing checkpoint identities."""
    model = torch.nn.Linear(1, 1)
    first = _entry(tmp_path, model, 2)
    second = _entry(tmp_path, model, 4)
    extra = asdict(write_scientific_snapshot(
        tmp_path, name="other_evaluation", step=4, epoch=2,
        producer_result=tmp_path.as_posix(), producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="other_evaluation",
    ))
    rows = [first, second, extra]
    if mutation == "step":
        second["step"] = 2
    elif mutation == "id":
        second["checkpoint_id"] = "epoch_1"
    elif mutation == "unexpected_step":
        second["step"] = 3
    elif mutation == "unexpected_id":
        second["checkpoint_id"] = "epoch_9"
    elif mutation == "missing":
        rows.remove(second)
    elif mutation == "invalid_id":
        extra["checkpoint_id"] = None
    else:
        extra["path"] = first["path"]
    _index(tmp_path, rows)
    calls: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", lambda *args: calls.append(args))
    with pytest.raises(CATConfigurationError, match="checkpoint|snapshot"):
        _run(tmp_path, model, completed=4)
    assert not calls


@pytest.mark.parametrize("mutation", [
    "missing_name", "bad_name", "missing_step", "bad_step", "missing_epoch", "bad_epoch",
    "missing_result", "bad_result", "missing_config", "bad_config", "missing_resolved_digest",
    "bad_resolved_digest", "missing_path", "bad_path", "missing_length", "bad_length",
    "missing_digest", "bad_digest", "missing_model_digest", "bad_model_digest",
    "missing_estimator_digest", "bad_estimator_digest", "missing_role", "bad_role",
    "missing_file", "unreadable_file", "file_size", "file_digest", "producer_mismatch",
])
def test_checkpoint_rejects_invalid_unrelated_snapshot(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """Invalid unrelated snapshot evidence fails before any checkpoint is loaded."""
    model = torch.nn.Linear(1, 1)
    checkpoint = _entry(tmp_path, model, 2)
    extra = asdict(write_scientific_snapshot(
        tmp_path, name="other_evaluation", step=1, epoch="diagnostic",
        producer_result=tmp_path.as_posix(), producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="other_evaluation",
    ))
    fields = {"name": "name", "step": "step", "epoch": "epoch", "result": "producer_result",
              "config": "producer_config", "resolved_digest": "producer_resolved_toml_sha256", "path": "path",
              "length": "byte_length", "digest": "sha256", "model_digest": "model_state_sha256",
              "estimator_digest": "estimator_state_sha256", "role": "evaluation_role"}
    if mutation.startswith("missing_") and mutation != "missing_file":
        del extra[fields[mutation.removeprefix("missing_")]]
    elif mutation.startswith("bad_"):
        field = fields[mutation.removeprefix("bad_")]
        extra[field] = True if field in ("step", "epoch") else 3
    elif mutation == "missing_file":
        extra["path"] = "snapshots/missing.pt"
    elif mutation == "file_size":
        extra["byte_length"] += 1
    elif mutation == "file_digest":
        extra["sha256"] = "0" * 64
    elif mutation == "producer_mismatch":
        extra["producer_config"] = "other.toml"
    _index(tmp_path, [extra, checkpoint])
    original_open = builtins.open
    target = (tmp_path / str(extra.get("path", ""))).resolve()
    injected: list[bool] = []

    def open_with_failure(source: Any, *args: Any, **kwargs: Any) -> Any:
        if mutation == "unreadable_file" and source == wikitext2.os_path(target):
            injected.append(True)
            raise PermissionError("snapshot unreadable")
        return original_open(source, *args, **kwargs)

    calls: list[Any] = []
    monkeypatch.setattr(builtins, "open", open_with_failure)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", lambda *args: calls.append(args))
    with pytest.raises((CATConfigurationError, ValueError, OSError)):
        _run(tmp_path, model)
    assert not calls
    if mutation == "unreadable_file":
        assert injected


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected", "producer", "size", "digest",
                                      "path", "missing_file", "epoch", "name", "role"])
def test_checkpoint_rejects_invalid_evidence_before_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """Invalid confirmed index evidence cannot reach checkpoint deserialisation."""
    model = torch.nn.Linear(1, 1)
    rows = [_entry(tmp_path, model, step) for step in (2, 4)]
    row = rows[1]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        row["checkpoint_id"] = rows[0]["checkpoint_id"]
    elif mutation == "unexpected":
        row["step"] = 3
    elif mutation == "producer":
        row["producer_config"] = "other.toml"
    elif mutation == "size":
        row["byte_length"] += 1
    elif mutation == "digest":
        row["sha256"] = "0" * 64
    elif mutation == "path":
        row["path"] = "snapshots/../outside.pt"
    elif mutation == "missing_file":
        row["path"] = "snapshots/missing.pt"
    elif mutation == "epoch":
        row["epoch"] = 9
    elif mutation == "name":
        row["name"] = "wrong"
    else:
        row["evaluation_role"] = "wrong"
    _index(tmp_path, rows)
    loads: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: loads.append(args))
    with pytest.raises((CATConfigurationError, ValueError, FileNotFoundError)):
        _run(tmp_path, model, completed=4)
    assert not loads


@pytest.mark.parametrize("epoch", [1, "diagnostic"])
@pytest.mark.parametrize("has_estimator", [False, True])
def test_checkpoint_accepts_unrelated_writer_domains(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoch: int | str, has_estimator: bool) -> None:
    """Unrelated rows accept the snapshot writer's epoch and estimator digest domains."""
    model = torch.nn.Linear(1, 1)
    checkpoint = _entry(tmp_path, model, 2)
    state: dict[str, Any] = {"model_state": model.state_dict()}
    if has_estimator:
        state["estimator_state"] = {"value": torch.tensor([1.0])}
    extra = asdict(write_scientific_snapshot(
        tmp_path, name="other", step=1, epoch=epoch, producer_result=tmp_path.as_posix(),
        producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state=state, evaluation_role="other"))
    assert (extra["estimator_state_sha256"] is not None) == has_estimator
    _index(tmp_path, [extra, checkpoint])
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", _metrics)
    assert len(_run(tmp_path, model)["_checkpoint_metric_rows"]) == 1


@pytest.mark.parametrize("field", ["sha256", "model_state_sha256", "estimator_state_sha256",
                                   "producer_resolved_toml_sha256"])
@pytest.mark.parametrize("digest", ["", "a" * 63, "A" * 64, "g" * 64])
def test_checkpoint_rejects_malformed_unrelated_digests(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, digest: str) -> None:
    """Malformed digest strings cannot authenticate unrelated index evidence."""
    model = torch.nn.Linear(1, 1)
    checkpoint = _entry(tmp_path, model, 2)
    extra = asdict(write_scientific_snapshot(
        tmp_path, name="other", step=1, epoch="diagnostic", producer_result=tmp_path.as_posix(),
        producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="other"))
    extra[field] = digest
    _index(tmp_path, [extra, checkpoint])
    calls: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", lambda *args: calls.append(args))
    with pytest.raises(CATConfigurationError, match="snapshot|checkpoint"):
        _run(tmp_path, model)
    assert not calls


def test_checkpoint_zero_prefix_needs_no_index(tmp_path: Path) -> None:
    """No scheduled checkpoint is read for an empty confirmed prefix."""
    assert _run(tmp_path, torch.nn.Linear(1, 1), completed=0) == {}


@pytest.mark.parametrize("name", ["transformer_wikitext2", "moe_wikitext2"])
@pytest.mark.parametrize("completed", [0, 1, 2])
@pytest.mark.parametrize("unrelated", [False, True])
@pytest.mark.parametrize("suffix_first", [False, True])
def test_checkpoint_rejects_snapshot_beyond_confirmed_prefix(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, completed: int,
        unrelated: bool, suffix_first: bool) -> None:
    """A suffix snapshot is rejected before any snapshot read or evaluation."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    original_weight = model.weight.detach().clone()
    confirmed = [_entry(tmp_path, model, 2, name)] if completed == 2 else []
    row = _entry(tmp_path, model, 4 if completed == 2 else 2, name)
    if unrelated:
        del row["checkpoint_id"]
    rows = [row, *confirmed] if suffix_first else [*confirmed, row]
    _index(tmp_path, rows)
    snapshot_paths = {wikitext2.os_path(tmp_path / item["path"]) for item in rows}
    original_open = builtins.open
    reads: list[Any] = []
    calls: list[Any] = []

    def track_open(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (str, Path)) and str(source) in snapshot_paths:
            reads.append(source)
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", track_open)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", lambda *args: calls.append(args))
    with pytest.raises(CATConfigurationError, match="snapshot|checkpoint"):
        _run(tmp_path, model, completed=completed, name=name)
    assert not reads and not calls
    assert torch.equal(model.weight, original_weight) and not model.training


def test_checkpoint_open_spy_observes_confirmed_snapshot(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The snapshot-open instrumentation detects a valid checkpoint read."""
    model = torch.nn.Linear(1, 1, bias=False)
    row = _entry(tmp_path, model, 2)
    _index(tmp_path, [row])
    target = wikitext2.os_path(tmp_path / row["path"])
    original_open = builtins.open
    reads: list[Any] = []

    def track_open(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (str, Path)) and str(source) == target:
            reads.append(source)
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", track_open)
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", _metrics)
    assert len(_run(tmp_path, model)["_checkpoint_metric_rows"]) == 1
    assert reads


def test_checkpoint_rejects_escaping_index_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An index resolved outside the snapshot directory is never opened."""
    model = torch.nn.Linear(1, 1)
    row = _entry(tmp_path, model, 2)
    _index(tmp_path, [row])
    index = tmp_path / "snapshots" / "index.json"
    original_resolve = Path.resolve
    original_open = builtins.open
    outside = tmp_path / "outside.json"
    reads: list[Path] = []

    def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        if path == index:
            return original_resolve(outside, *args, **kwargs)
        return original_resolve(path, *args, **kwargs)

    def track_open(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (str, Path)):
            reads.append(Path(source))
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(builtins, "open", track_open)
    with pytest.raises(CATConfigurationError, match="index escapes"):
        _run(tmp_path, model)
    assert index not in reads and outside not in reads


def test_checkpoint_does_not_read_escaped_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A snapshot link outside the result is rejected before its target is read."""
    root = tmp_path / "result"
    model = torch.nn.Linear(1, 1)
    row = _entry(root, model, 2)
    outside = tmp_path / "outside.pt"
    outside.write_bytes((root / row["path"]).read_bytes())
    link = root / "snapshots" / "escape.pt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("file link creation is unavailable")
    row["path"] = "snapshots/escape.pt"
    _index(root, [row])
    original_open = builtins.open
    reads: list[Path] = []

    def track_open(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (str, Path)):
            reads.append(Path(source).resolve())
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", track_open)
    with pytest.raises(CATConfigurationError, match="snapshot path"):
        _run(root, model)
    assert outside.resolve() not in reads


@pytest.mark.parametrize("kind", ["missing", "malformed"])
def test_checkpoint_rejects_bad_index(tmp_path: Path, kind: str) -> None:
    """A missing or malformed index cannot supply confirmed checkpoints."""
    model = torch.nn.Linear(1, 1)
    _entry(tmp_path, model, 2)
    if kind == "malformed":
        (tmp_path / "snapshots" / "index.json").write_text("{}", encoding="utf-8")
    with pytest.raises((CATConfigurationError, ValueError, FileNotFoundError)):
        _run(tmp_path, model)


def test_checkpoint_rejects_payload_identity_and_restores_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An authenticated payload with the wrong step is not evaluated."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    row = _entry(tmp_path, model, 2)
    path = tmp_path / row["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["step"] = 3
    torch.save(payload, path)
    row["byte_length"] = path.stat().st_size
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _index(tmp_path, [row])
    with torch.no_grad():
        model.weight.fill_(9)
    calls: list[Any] = []
    monkeypatch.setattr(wikitext2, "_evaluate_language_model", lambda *args: calls.append(args))
    with pytest.raises((CATConfigurationError, ValueError), match="snapshot|checkpoint"):
        _run(tmp_path, model)
    assert not calls and model.weight.item() == 9 and not model.training


def test_checkpoint_restores_model_after_evaluation_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed quality evaluation restores the original weights and mode."""
    model = torch.nn.Linear(1, 1, bias=False).eval()
    row = _entry(tmp_path, model, 2)
    _index(tmp_path, [row])
    with torch.no_grad():
        model.weight.fill_(9)

    def fail(current: torch.nn.Module, *_args: Any) -> Any:
        current.train()
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(wikitext2, "_evaluate_language_model", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        _run(tmp_path, model)
    assert model.weight.item() == 9 and not model.training
