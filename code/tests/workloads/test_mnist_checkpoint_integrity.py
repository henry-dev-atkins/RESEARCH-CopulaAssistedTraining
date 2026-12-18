"""CPU checks for the bytes consumed by ordinary MNIST checkpoint evaluation."""

import builtins
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import _normal_path_text
from experiments.training import CANONICAL_SECTION_IDS
from experiments.workloads import mnist, scientific_snapshot_writer


class _Event:
    """Provide a CPU-only recorder event."""

    def record(self) -> None:
        """Record no device timing."""


def _fixture(root: Path) -> tuple[Any, torch.nn.Module, list[dict[str, Any]]]:
    """Write two real indexed checkpoints and build the MNIST evaluator."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    model = torch.nn.Linear(2, 2)
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=2)
    recorder = UnifiedMeasurements(root, event_capacity=2, event_factory=_Event, synchronizer=lambda: None,
                                   elapsed_ms=lambda _start, _end: 1.0,
                                   workload=SimpleNamespace(model=model))
    recorder.begin_trajectory()
    for step in (1, 2):
        with torch.no_grad():
            model.weight.fill_(float(step))
        recorder.begin_step(step - 1)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step - 1)
            recorder.end_section(section, step - 1, outcome="completed")
        recorder.end_step(step - 1, outcome="completed")
        recorder.record_completed_work(step=step - 1, examples=2)
        boundary = recorder.snapshot_boundary()
        entry = writer(result_dir=root, global_step=step, epoch=f"epoch_{step}",
                       resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=boundary)
        recorder.record_snapshot_completion(entry, completed_global_step=step, checkpoint_id=f"epoch_{step}",
                                            cumulative_training_wall_time_seconds=boundary,
                                            checkpoint_artifact_completion_elapsed_seconds=0.1, runtime=None)
    rows = json.loads((root / "snapshots" / "index.json").read_text(encoding="utf-8"))["snapshots"]
    batches = [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))]
    evaluator = mnist._mnist_checkpoint_evaluator(
        config=config,
        workload=SimpleNamespace(model=model, evaluation_loader=batches),
        schedule={1: "epoch_1", 2: "epoch_2"})
    return evaluator, model, rows


def _key(path: Any) -> str:
    """Normalise ordinary and Windows extended file paths for the spy."""

    return os.path.normcase(os.path.abspath(_normal_path_text(os.fspath(path))))


def _run(evaluator: Any, root: Path) -> Any:
    """Run the ordinary post-range evaluator through both checkpoints."""

    return evaluator(result_dir=root, terminal_metadata=SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=2)


@pytest.mark.parametrize("field", ["producer_result", "producer_config", "producer_resolved_toml_sha256"])
@pytest.mark.parametrize("position", [0, 1])
def test_producer_mismatch_rejected_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   field: str, position: int) -> None:
    """Reject either scheduled row before loading or evaluating any snapshot."""

    evaluator, _, rows = _fixture(tmp_path)
    rows[position][field] = "b" * 64 if field == "producer_resolved_toml_sha256" else "different"
    index = tmp_path / "snapshots" / "index.json"
    index.write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("snapshot was loaded or evaluated")
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(mnist, "_evaluate", forbidden)
    with pytest.raises(ValueError, match="producer"):
        _run(evaluator, tmp_path)


@pytest.mark.parametrize("field", ["producer_result", "producer_config", "producer_resolved_toml_sha256"])
@pytest.mark.parametrize("value", [None, "", 42])
def test_invalid_row_producer_rejected_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     field: str, value: Any) -> None:
    """Missing and malformed producer fields cannot identify a checkpoint."""

    evaluator, _, rows = _fixture(tmp_path)
    if value is None:
        del rows[1][field]
    else:
        rows[1][field] = value
    (tmp_path / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("loaded snapshot"))
    monkeypatch.setattr(mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("evaluated snapshot"))
    with pytest.raises(ValueError, match="producer"):
        _run(evaluator, tmp_path)


@pytest.mark.parametrize("metadata", [None, SimpleNamespace(), SimpleNamespace(provenance=None),
    SimpleNamespace(provenance=[]), SimpleNamespace(provenance={}),
    SimpleNamespace(provenance={"resolved_toml_sha256": None}),
    SimpleNamespace(provenance={"resolved_toml_sha256": 42}),
    SimpleNamespace(provenance={"resolved_toml_sha256": ""}),
    SimpleNamespace(provenance={"resolved_toml_sha256": "g" * 64}),
    SimpleNamespace(provenance={"resolved_toml_sha256": "A" * 64}),
    SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 63}),
    SimpleNamespace(provenance={"resolved_toml_sha256": "b" * 64})])
def test_invalid_terminal_metadata_rejected_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          metadata: Any) -> None:
    """The terminal digest must identify the writer's resolved config."""

    evaluator, _, _ = _fixture(tmp_path)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("loaded snapshot"))
    monkeypatch.setattr(mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("evaluated snapshot"))
    with pytest.raises(ValueError, match="producer"):
        evaluator(result_dir=tmp_path, terminal_metadata=metadata, completed_steps=2)


@pytest.mark.parametrize("source", [None, "", 42, "different.toml", "missing"])
def test_invalid_source_config_rejected_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       source: Any) -> None:
    """The evaluator must identify the config used by the real writer."""

    _, model, _ = _fixture(tmp_path)
    config = SimpleNamespace(source_config=source, training=SimpleNamespace(validation_max_batches=1))
    if source == "missing":
        del config.source_config
    evaluator = mnist._mnist_checkpoint_evaluator(config=config,
        workload=SimpleNamespace(model=model, evaluation_loader=[]), schedule={1: "epoch_1", 2: "epoch_2"})
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("loaded snapshot"))
    monkeypatch.setattr(mnist, "_evaluate", lambda *args, **kwargs: pytest.fail("evaluated snapshot"))
    with pytest.raises(ValueError, match="producer"):
        _run(evaluator, tmp_path)


@pytest.mark.parametrize("replacement_read", [1, 2])
def test_replacement_after_first_read_cannot_change_evaluated_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement_read: int,
) -> None:
    """Replace indexed bytes after a closed read and observe the loaded model."""

    evaluator, model, rows = _fixture(tmp_path)
    path = tmp_path / rows[0]["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    original = payload["model_state"]["weight"].clone()
    payload["model_state"]["weight"] = torch.full_like(original, 99.0)
    replacement = io.BytesIO()
    torch.save(payload, replacement)
    replacement_bytes = replacement.getvalue()
    original_open = builtins.open
    events: list[str] = []
    observed: list[torch.Tensor] = []
    reads: list[int] = []

    class _ReplaceOnClose:
        """Close the first real read before replacing its path."""

        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def __enter__(self) -> Any:
            return self.stream

        def __exit__(self, *args: Any) -> None:
            self.stream.close()
            with original_open(path, "wb") as destination:
                destination.write(replacement_bytes)
            events.append("replaced")

    def checked_open(name: Any, *args: Any, **kwargs: Any) -> Any:
        """Intercept only the first read of the intended snapshot."""

        stream = original_open(name, *args, **kwargs)
        if isinstance(name, (str, os.PathLike)) and _key(name) == _key(path) and args and args[0] == "rb":
            reads.append(1)
            if len(reads) == replacement_read:
                events.append("opened")
                return _ReplaceOnClose(stream)
        return stream

    def record_quality(*args: Any) -> dict[str, float]:
        """Record the actual loaded weights at the evaluation boundary."""

        observed.append(model.weight.detach().clone())
        return {"validation_accuracy": 0.5, "validation_cross_entropy": 0.5}

    monkeypatch.setattr(builtins, "open", checked_open)
    monkeypatch.setattr(mnist, "_evaluate", record_quality)
    with open(tmp_path / "snapshots" / "index.json", encoding="utf-8") as stream:
        assert json.load(stream)["format"] == "cat_snapshot_index"
    assert events == []
    try:
        _run(evaluator, tmp_path)
    except ValueError as exc:
        assert "digest" in str(exc) or "file evidence" in str(exc)
    assert events == ["opened", "replaced"]
    assert len(reads) >= replacement_read
    assert path.read_bytes() == replacement_bytes
    assert not torch.equal(original, payload["model_state"]["weight"])
    if observed:
        torch.testing.assert_close(observed[0], original)
    if replacement_read == 2:
        assert observed


def test_changed_bytes_fail_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed checkpoint cannot be deserialised or evaluated."""

    evaluator, _, rows = _fixture(tmp_path)
    (tmp_path / rows[0]["path"]).write_bytes(b"changed")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("loaded changed bytes"))
    monkeypatch.setattr(mnist, "_evaluate", lambda *args: pytest.fail("evaluated changed bytes"))
    with pytest.raises(ValueError, match="file evidence|digest"):
        _run(evaluator, tmp_path)


def test_original_checkpoints_evaluate_and_restore(tmp_path: Path) -> None:
    """Evaluate valid checkpoints in order and restore the real model."""

    evaluator, model, _ = _fixture(tmp_path)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    model.train()
    result = _run(evaluator, tmp_path)
    assert [row["checkpoint_id"] for row in result["_checkpoint_metric_rows"]] == ["epoch_1", "epoch_2"]
    assert model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


def test_later_payload_identity_failure_restores_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure after the first evaluation restores state and training mode."""

    evaluator, model, _ = _fixture(tmp_path)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    model.train()
    real_load = torch.load
    loaded: list[int] = []

    def invalid_second_payload(*args: Any, **kwargs: Any) -> Any:
        """Change only the second deserialised identity."""

        payload = real_load(*args, **kwargs)
        loaded.append(1)
        if len(loaded) == 2:
            payload["name"] = "incorrect"
        return payload

    monkeypatch.setattr(torch, "load", invalid_second_payload)
    with pytest.raises(ValueError, match="payload identity"):
        _run(evaluator, tmp_path)
    assert len(loaded) == 2
    assert model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


def test_later_invalid_epoch_is_rejected_before_any_snapshot_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate every scheduled index row before opening an earlier checkpoint."""

    evaluator, _, rows = _fixture(tmp_path)
    rows[1]["snapshot_epoch"] = 99
    index_path = tmp_path / "snapshots" / "index.json"
    index_path.write_text(json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")
    paths = {_key(tmp_path / row["path"]) for row in rows}
    original_open = builtins.open

    def reject_snapshot_open(name: Any, *args: Any, **kwargs: Any) -> Any:
        """Permit index access and reject any checkpoint access."""

        if isinstance(name, (str, os.PathLike)) and _key(name) in paths:
            pytest.fail("snapshot opened before all rows validated")
        return original_open(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", reject_snapshot_open)
    with pytest.raises(ValueError, match="epoch"):
        _run(evaluator, tmp_path)
