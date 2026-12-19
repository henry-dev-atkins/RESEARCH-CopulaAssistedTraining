"""Host checks for confirmed GLUE checkpoint evaluation."""

from __future__ import annotations

import builtins
import json
import hashlib
import math
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from experiments.outputs import ExistingResultError, write_scientific_snapshot
from experiments.training import _record_checkpoint_metric_rows
from experiments.workloads import glue


def _snapshot(root: Path, model: torch.nn.Module, step: int, epoch: int) -> dict[str, Any]:
    """Write a real scientific snapshot and form its confirmed index entry."""

    entry = asdict(write_scientific_snapshot(
        root, name=f"bert_epoch_{epoch}", step=step, epoch=epoch,
        producer_result=root.as_posix(), producer_config="config.toml", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role=f"bert_checkpoint_epoch_{epoch}",
    ))
    entry.update(checkpoint_id=f"epoch_{epoch}", snapshot_epoch=epoch, completed_global_step=step,
                 completed_optimizer_steps=step,
                 cumulative_training_wall_time_seconds_at_checkpoint=float(step),
                 checkpoint_artifact_completion_elapsed_seconds=0.01)
    return entry


def _index(root: Path, rows: list[dict[str, Any]]) -> None:
    """Write the same index structure used by the scientific snapshot owner."""

    path = root / "snapshots" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")


def _evaluator(model: torch.nn.Module, task: str = "sst2", *, source_config: Any = Path("config.toml"),
               model_name: Any = "bert") -> Any:
    """Build the real evaluator around a small host-owned model."""

    config = SimpleNamespace(training=SimpleNamespace(validation_max_batches=1),
                             protocol=SimpleNamespace(values={"task": task}), source_config=source_config,
                             use_case=SimpleNamespace(name=model_name))
    return glue._glue_checkpoint_evaluator(config=config, model=model, evaluation_loader=(),
                                           schedule={2: "epoch_1", 4: "epoch_2", 6: "epoch_3"})


def _metadata() -> Any:
    """Return the resolved configuration identity supplied by the runner."""

    return SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64})


def test_checkpoint_evaluates_authenticated_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replacement at loading cannot change the model identified by the index."""
    model = torch.nn.Linear(2, 1).eval()
    with torch.no_grad():
        model.weight.fill_(1)
    entry = _snapshot(tmp_path, model, 2, 1)
    path = tmp_path / entry["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["model_state"]["weight"].fill_(7)
    replacement = tmp_path / "replacement.pt"
    torch.save(payload, replacement)
    replacement_bytes = replacement.read_bytes()
    _index(tmp_path, [entry])
    with torch.no_grad():
        model.weight.fill_(9)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    seen: list[float] = []
    original_load = torch.load

    def replace_then_load(source: Any, *args: Any, **kwargs: Any) -> Any:
        path.write_bytes(replacement_bytes)
        return original_load(source, *args, **kwargs)

    def metrics(current: torch.nn.Module, *_args: Any, **_kwargs: Any) -> dict[str, float]:
        seen.append(float(current.weight[0, 0].detach()))
        return {"validation_cross_entropy": seen[-1], "validation_exp_cross_entropy": math.exp(seen[-1]),
                "validation_accuracy": 0.75}

    monkeypatch.setattr(torch, "load", replace_then_load)
    monkeypatch.setattr(glue, "_evaluate", metrics)
    result = _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)
    assert seen == [1.0]
    assert result["_checkpoint_metric_rows"][0]["sha256"] == entry["sha256"]
    assert not model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


def test_checkpoint_rejects_change_after_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changed bytes after index preflight fail before deserialisation."""
    model = torch.nn.Linear(2, 1).eval()
    entry = _snapshot(tmp_path, model, 2, 1)
    path = tmp_path / entry["path"]
    _index(tmp_path, [entry])
    original_read = glue._read_snapshot_completion_rows
    calls: list[Any] = []

    def change_after_preflight(*args: Any, **kwargs: Any) -> Any:
        rows = original_read(*args, **kwargs)
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(payload)
        return rows

    monkeypatch.setattr(glue, "_read_snapshot_completion_rows", change_after_preflight)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ExistingResultError, match="digest mismatch"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)
    assert not calls and not model.training


def test_checkpoint_rejects_missing_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing indexed checkpoint evidence fails before deserialisation."""
    model = torch.nn.Linear(2, 1)
    entry = _snapshot(tmp_path, model, 2, 1)
    entry["path"] = "snapshots/missing.pt"
    _index(tmp_path, [entry])
    calls: list[Any] = []
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(FileNotFoundError):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)
    assert not calls


def test_checkpoint_does_not_read_escaped_file_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a static escaping file link before reading its target."""
    root = tmp_path / "result"
    model = torch.nn.Linear(2, 1)
    entry = _snapshot(root, model, 2, 1)
    outside = tmp_path / "outside.pt"
    outside.write_bytes((root / entry["path"]).read_bytes())
    link = root / "snapshots" / "escape.pt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("file link creation is unavailable")
    entry["path"] = "snapshots/escape.pt"
    _index(root, [entry])
    reads: list[Path] = []
    original_open = builtins.open

    def track_open(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, (str, Path)):
            reads.append(Path(source).resolve())
        return original_open(source, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", track_open)
    with pytest.raises(CATConfigurationError, match="snapshot path"):
        _evaluator(model)(result_dir=root, terminal_metadata=_metadata(), completed_steps=2)
    assert outside.resolve() not in reads


def test_checkpoint_rejects_missing_confirmed_schedule_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing confirmed checkpoint must not become a shorter quality curve."""

    model = torch.nn.Linear(2, 1)
    _index(tmp_path, [_snapshot(tmp_path, model, 2, 1)])
    monkeypatch.setattr(glue, "_evaluate", lambda *_args, **_kwargs: {
        "validation_cross_entropy": 0.5, "validation_exp_cross_entropy": 1.6487212707001282,
        "validation_accuracy": 0.75})
    with pytest.raises((CATConfigurationError, ExistingResultError), match="checkpoint|digest"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=4)


def test_checkpoint_rejects_wrong_producer_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A self-consistent snapshot cannot claim a different producer result."""

    model = torch.nn.Linear(2, 1)
    entry = _snapshot(tmp_path, model, 2, 1)
    entry["producer_result"] = "another-result"
    _index(tmp_path, [entry])
    monkeypatch.setattr(glue, "_evaluate", lambda *_args, **_kwargs: {
        "validation_cross_entropy": 1.0, "validation_exp_cross_entropy": math.e, "validation_accuracy": 0.5})
    with pytest.raises(CATConfigurationError, match="checkpoint"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)


@pytest.mark.parametrize("mutation", [
    "missing_result", "wrong_result", "malformed_result", "missing_config", "wrong_config", "malformed_config",
    "missing_digest", "wrong_digest", "malformed_digest", "wrong_epoch", "wrong_name", "wrong_role",
])
def test_checkpoint_rejects_independent_producer_mismatches_before_any_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """Every confirmed identity is checked against the run before loading any snapshot."""

    model = torch.nn.Linear(2, 1).eval()
    original = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    first = _snapshot(tmp_path, model, 2, 1)
    path = tmp_path / first["path"]
    second = _snapshot(tmp_path, model, 4, 2)
    fields = {"result": "producer_result", "config": "producer_config",
              "digest": "producer_resolved_toml_sha256"}
    if mutation.startswith(("missing_", "wrong_", "malformed_")) and mutation.split("_", 1)[1] in fields:
        action, subject = mutation.split("_", 1)
        field = fields[subject]
        if action == "missing":
            del second[field]
        elif action == "malformed":
            second[field] = 3
        else:
            second[field] = "b" * 64 if subject == "digest" else "different/path"
    elif mutation == "wrong_epoch":
        second["epoch"] = second["snapshot_epoch"] = 9
    else:
        field = "name" if mutation == "wrong_name" else "evaluation_role"
        path = tmp_path / second["path"]
        payload = torch.load(path, map_location="cpu", weights_only=False)
        second[field] = payload[field] = "self_consistent_wrong_value"
        torch.save(payload, path)
        second["byte_length"] = path.stat().st_size
        second["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _index(tmp_path, [first, second])
    loads: list[Path] = []
    monkeypatch.setattr(torch, "load", lambda path, **_kwargs: loads.append(path))
    with pytest.raises((CATConfigurationError, ExistingResultError), match="checkpoint|digest"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=4)
    assert not loads
    assert not model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


@pytest.mark.parametrize("metadata", [None, SimpleNamespace(provenance=None),
                                      SimpleNamespace(provenance={}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": "bad"}),
                                      SimpleNamespace(provenance={"resolved_toml_sha256": 3})])
def test_checkpoint_requires_terminal_provenance_before_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: Any) -> None:
    """A confirmed prefix requires the runner's valid resolved config digest."""

    model = torch.nn.Linear(2, 1)
    _index(tmp_path, [_snapshot(tmp_path, model, 2, 1)])
    loads: list[Path] = []
    monkeypatch.setattr(torch, "load", lambda path, **_kwargs: loads.append(path))
    with pytest.raises(CATConfigurationError, match="producer metadata"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=metadata, completed_steps=2)
    assert not loads


def test_checkpoint_preserves_relative_result_path_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Producer result path follows the writer's relative spelling exactly."""

    root = Path(os.path.relpath(tmp_path, Path.cwd()))
    model = torch.nn.Linear(2, 1)
    _index(root, [_snapshot(root, model, 2, 1)])
    monkeypatch.setattr(glue, "_evaluate", lambda *_args, **_kwargs: {
        "validation_cross_entropy": 1.0, "validation_exp_cross_entropy": math.e, "validation_accuracy": 0.5})
    result = _evaluator(model)(result_dir=root, terminal_metadata=_metadata(), completed_steps=2)
    assert result["_checkpoint_metric_rows"][0]["checkpoint_id"] == "epoch_1"
    with pytest.raises(CATConfigurationError, match="checkpoint"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)


@pytest.mark.parametrize("source_config,model_name", [(None, "bert"), ("", "bert"), (3, "bert"),
                                                       ("config.toml", None), ("config.toml", "")])
def test_checkpoint_requires_valid_producer_config(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_config: Any, model_name: Any) -> None:
    """Missing run-owned producer metadata fails before any snapshot load."""

    model = torch.nn.Linear(2, 1)
    _index(tmp_path, [_snapshot(tmp_path, model, 2, 1)])
    loads: list[Path] = []
    monkeypatch.setattr(torch, "load", lambda path, **_kwargs: loads.append(path))
    with pytest.raises(CATConfigurationError, match="producer metadata"):
        _evaluator(model, source_config=source_config, model_name=model_name)(
            result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)
    assert not loads


@pytest.mark.parametrize("task,primary", [("sst2", None), ("rte", None), ("mrpc", "mrpc_f1"),
                                          ("cola", "matthews_correlation")])
@pytest.mark.parametrize("peft", [False, True])
def test_checkpoint_quality_order_prefix_and_restoration(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str, primary: str | None, peft: bool) -> None:
    """Evaluate confirmed snapshots in schedule order and restore both model shapes."""

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    if peft:
        for parameter in model[0].parameters():
            parameter.requires_grad_(False)
    entries = []
    for epoch in range(1, 4):
        with torch.no_grad():
            model[0].weight.fill_(epoch)
        entries.append(_snapshot(tmp_path, model, 2 * epoch, epoch))
    model.eval()
    with torch.no_grad():
        model[0].weight.fill_(9)
    original = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    _index(tmp_path, [entries[1], entries[0]])
    seen = []

    def metrics(current: torch.nn.Module, *_args: Any, **_kwargs: Any) -> dict[str, float]:
        seen.append(float(current[0].weight[0, 0].detach()))
        current.train()
        values = {"validation_cross_entropy": seen[-1], "validation_exp_cross_entropy": math.exp(seen[-1]),
                  "validation_accuracy": 0.75}
        if primary is not None:
            values[primary] = 0.6
        return values

    monkeypatch.setattr(glue, "_evaluate", metrics)
    result = _evaluator(model, task)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=4)
    rows = result["_checkpoint_metric_rows"]
    assert seen == [1.0, 2.0]
    assert [row["checkpoint_id"] for row in rows] == ["epoch_1", "epoch_2"]
    assert [row["checkpoint_validation_exp_cross_entropy"] for row in rows] == [math.exp(1), math.exp(2)]
    assert all(row["checkpoint_validation_accuracy"] == 0.75 for row in rows)
    if primary is not None:
        assert all(row[f"checkpoint_{primary}"] == 0.6 for row in rows)
    assert not model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])
    recorded: list[dict[str, Any]] = []
    recorder = SimpleNamespace(result_dir=tmp_path, record_diagnostic_metric_row=recorded.append)
    assert _record_checkpoint_metric_rows(recorder, result) == {}
    assert recorded == list(rows)
    seen.clear()
    _index(tmp_path, [entries[2], entries[1], entries[0]])
    full = _evaluator(model, task)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=6)
    assert seen == [1.0, 2.0, 3.0]
    assert len(full["_checkpoint_metric_rows"]) == 3
    assert not model.training


@pytest.mark.parametrize("completed_steps", [0, 1, 4])
@pytest.mark.parametrize("suffix_is_checkpoint", [False, True])
@pytest.mark.parametrize("suffix_first", [False, True])
def test_confirmed_prefix_rejects_suffix_before_snapshot_access(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed_steps: int,
        suffix_is_checkpoint: bool, suffix_first: bool) -> None:
    """Reject any later indexed snapshot before consuming earlier checkpoint evidence."""

    model = torch.nn.Linear(2, 1)
    earlier = [_snapshot(tmp_path, model, step, epoch) for epoch, step in ((1, 2), (2, 4))]
    suffix = _snapshot(tmp_path, model, 6, 3)
    if not suffix_is_checkpoint:
        for field in ("checkpoint_id", "snapshot_epoch", "completed_global_step", "completed_optimizer_steps",
                      "path", "sha256", "cumulative_training_wall_time_seconds_at_checkpoint",
                      "checkpoint_artifact_completion_elapsed_seconds"):
            suffix.pop(field)
    prefix_rows = earlier if completed_steps == 4 else []
    _index(tmp_path, [suffix, *prefix_rows] if suffix_first else [*prefix_rows, suffix])
    earlier_paths = {os.path.normcase(os.path.abspath(tmp_path / row["path"])) for row in earlier}
    accesses: list[str] = []
    original_stat = Path.stat
    original_open = builtins.open
    original_load = torch.load

    def tracked_stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        if os.path.normcase(os.path.abspath(path)) in earlier_paths:
            accesses.append("stat")
        return original_stat(path, *args, **kwargs)

    def tracked_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, os.PathLike)) and os.path.normcase(os.path.abspath(path)) in earlier_paths:
            accesses.append("open")
        return original_open(path, *args, **kwargs)

    def tracked_load(*args: Any, **kwargs: Any) -> Any:
        accesses.append("load")
        return original_load(*args, **kwargs)

    monkeypatch.setattr(Path, "stat", tracked_stat)
    monkeypatch.setattr(builtins, "open", tracked_open)
    monkeypatch.setattr(torch, "load", tracked_load)

    def metrics(*_args: Any, **_kwargs: Any) -> dict[str, float]:
        accesses.append("evaluate")
        return {"validation_cross_entropy": 1.0, "validation_exp_cross_entropy": math.e,
                "validation_accuracy": 0.5}

    monkeypatch.setattr(glue, "_evaluate", metrics)
    with pytest.raises(CATConfigurationError, match="prefix"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=completed_steps)
    assert accesses == []


def test_zero_confirmed_prefix_never_reads_or_reports_suffix(tmp_path: Path) -> None:
    """No checkpoint is emitted when no scheduled step is confirmed."""

    model = torch.nn.Linear(2, 1)
    assert _evaluator(model)(result_dir=tmp_path, terminal_metadata=None, completed_steps=0) == {}


@pytest.mark.parametrize("index", [
    {}, {"format": "cat_snapshot_index", "snapshots": {}},
    {"format": "cat_snapshot_index", "snapshots": [None]},
    {"format": "cat_snapshot_index", "snapshots": [{"step": True}]},
    {"format": "cat_snapshot_index", "snapshots": [{"step": 0}]},
])
def test_empty_schedule_rejects_invalid_index(tmp_path: Path, index: dict[str, Any]) -> None:
    """An existing index cannot bypass validation when no checkpoint is scheduled."""

    path = tmp_path / "snapshots" / "index.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(CATConfigurationError, match="index"):
        _evaluator(torch.nn.Linear(2, 1))(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


@pytest.mark.parametrize("mutation", ["duplicate_step", "duplicate_id", "path_escape", "digest_identity",
                                      "step_identity", "missing_completion", "unexpected_step"])
def test_checkpoint_rejects_invalid_index_identity(tmp_path: Path, mutation: str) -> None:
    """Malformed or repeated checkpoint identities fail before quality evaluation."""

    model = torch.nn.Linear(2, 1)
    first = _snapshot(tmp_path, model, 2, 1)
    second = _snapshot(tmp_path, model, 4, 2)
    if mutation == "duplicate_step":
        second["step"] = first["step"]
    elif mutation == "duplicate_id":
        second["checkpoint_id"] = first["checkpoint_id"]
    elif mutation == "path_escape":
        first["path"] = "snapshots/../escape.pt"
    elif mutation == "digest_identity":
        first["sha256"] = "0" * 64
    elif mutation == "step_identity":
        first["completed_optimizer_steps"] = 1
    elif mutation == "missing_completion":
        del first["checkpoint_id"]
    else:
        first["step"] = 3
    _index(tmp_path, [first, second])
    with pytest.raises((CATConfigurationError, ExistingResultError), match="checkpoint|digest"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=4)


def test_checkpoint_verifies_digest_before_load_and_restores_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A modified snapshot never reaches torch.load or changes model state."""

    model = torch.nn.Linear(2, 1).train()
    first = _snapshot(tmp_path, model, 2, 1)
    path = tmp_path / first["path"]
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    _index(tmp_path, [first])
    original = {name: value.clone() for name, value in model.state_dict().items()}
    calls: list[Path] = []
    monkeypatch.setattr(torch, "load", lambda path, **_kwargs: calls.append(path))
    with pytest.raises(ExistingResultError, match="digest mismatch"):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)
    assert not calls
    assert model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


@pytest.mark.parametrize("failure", ["missing_metric", "nonfinite_metric", "payload_identity", "payload_version",
                                      "payload_mapping", "evaluation"])
def test_checkpoint_failures_restore_original_state(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Bad quality or payload identity leaves model weights and mode unchanged."""

    model = torch.nn.Linear(2, 1).eval()
    first = _snapshot(tmp_path, model, 2, 1)
    path = tmp_path / first["path"]
    with torch.no_grad():
        model.weight.fill_(9)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    if failure.startswith("payload_"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if failure == "payload_identity":
            payload["step"] = 1
        elif failure == "payload_version":
            payload["format_version"] = "unsupported"
        else:
            payload = ["invalid"]
        torch.save(payload, path)
        first["byte_length"] = path.stat().st_size
    first["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _index(tmp_path, [first])

    def metrics(current: torch.nn.Module, *_args: Any, **_kwargs: Any) -> dict[str, float]:
        current.train()
        if failure == "evaluation":
            raise RuntimeError("evaluation failure")
        result = {"validation_cross_entropy": 1.0, "validation_exp_cross_entropy": math.e,
                  "validation_accuracy": 0.5}
        if failure == "missing_metric":
            del result["validation_exp_cross_entropy"]
        if failure == "nonfinite_metric":
            result["validation_accuracy"] = float("nan")
        return result

    monkeypatch.setattr(glue, "_evaluate", metrics)
    with pytest.raises((CATConfigurationError, RuntimeError)):
        _evaluator(model)(result_dir=tmp_path, terminal_metadata=_metadata(), completed_steps=2)
    assert not model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])
