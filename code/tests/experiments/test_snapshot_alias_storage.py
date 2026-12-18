"""Host checks for exact model-state aliases in scientific snapshots."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest
import torch

from experiments import outputs
from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8
from experiments.outputs import _cpu_model_state, scientific_snapshot_writer
from tests.experiments.test_training_sections import _recorder, _record_completed_step


class StateViews:
    """Expose named views for the real snapshot state helper."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        """Keep the source tensors alive for each snapshot."""
        self.state = state

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return the named source views."""
        return self.state


class TiedModel(torch.nn.Module):
    """Provide two names for one trainable tensor."""

    def __init__(self) -> None:
        """Create a tied FP32 matrix with deterministic values."""
        super().__init__()
        self.embedding = torch.nn.Embedding(256, 256)
        self.head = torch.nn.Linear(256, 256, bias=False)
        self.head.weight = self.embedding.weight
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(65536, dtype=torch.float32).reshape(256, 256))


def _storage(tensor: torch.Tensor) -> int:
    """Return the underlying storage identity for a CPU tensor."""
    return tensor.untyped_storage()._cdata


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64, torch.complex64])
def test_exact_views_share_owned_snapshot_storage(dtype: torch.dtype) -> None:
    """Share exact aliases while preserving separate, overlapping and empty views."""
    base = torch.arange(24).to(dtype).reshape(4, 6)
    view = base[:, ::2]
    empty = base[:0]
    source = {"view": view, "exact": view.detach(), "equal": view.clone(),
              "offset": base[:, 1::2], "overlap": base[:, :3], "transpose": base.t(),
              "shape": base.reshape(2, 12), "empty": empty, "empty_alias": empty.detach()}
    if dtype == torch.complex64:
        source["conjugate"] = view.conj()
    expected = {name: value.clone() for name, value in source.items()}
    model = StateViews(source)
    first = _cpu_model_state(model)
    assert list(first) == list(source)
    for name, value in first.items():
        assert value.device.type == "cpu" and value.dtype == source[name].dtype
        assert value.shape == source[name].shape and torch.equal(value, expected[name])
        assert _storage(value) != _storage(source[name])
    assert _storage(first["view"]) == _storage(first["exact"])
    for name in ("equal", "offset", "overlap", "transpose", "shape"):
        assert _storage(first[name]) != _storage(first["view"])
    assert _storage(first["empty"]) != _storage(first["empty_alias"])
    if dtype == torch.complex64:
        assert _storage(first["conjugate"]) != _storage(first["view"])
    base.fill_(3)
    assert torch.equal(first["view"], expected["view"])
    later = _cpu_model_state(model)
    assert _storage(later["view"]) == _storage(later["exact"])
    assert _storage(later["view"]) != _storage(first["view"])
    first["view"].fill_(7)
    assert torch.all(first["exact"] == 7)
    assert torch.all(later["view"] == 3) and torch.all(base == 3)
    later["view"].fill_(9)
    assert torch.all(first["view"] == 7) and torch.all(base == 3)


def test_writer_retains_two_tied_snapshots_and_completed_reuse(tmp_path: Path) -> None:
    """Write, authenticate, load and reuse a fresh two-epoch tied result."""
    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    root = tmp_path / "result"
    root.mkdir()
    model = TiedModel()
    initial = model.embedding.weight.detach().clone()
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=2)
    recorder = _recorder(root, event_capacity=1, config=config, workload=SimpleNamespace(model=model))
    resolved = serialize_resolved_toml_utf8(config.raw)
    digest = hashlib.sha256(resolved).hexdigest()
    identity = {"source": "test"}
    metadata = outputs.OrdinaryTerminalMetadata(
        status=outputs.initial_ordinary_status(), seed=config.experiment.seed, device="cuda",
        provenance={"format_version": "cat_provenance_v1", "resolved_toml_sha256": digest,
                    "source_config": config.source_config.as_posix(), "execution_identity": identity},
    )
    outputs.write_atomic(root / "resolved.toml", resolved)
    recorder.begin_trajectory()
    entries = []
    for step in (1, 2):
        with torch.no_grad():
            model.embedding.weight.copy_(initial + step)
        _record_completed_step(recorder, step - 1)
        entry = writer(result_dir=root, global_step=step, epoch=f"epoch_{step}",
                       resolved_toml_sha256=digest, cumulative_training_wall_time_seconds=float(step))
        recorder.record_snapshot_completion(entry, completed_global_step=step, checkpoint_id=f"epoch_{step}",
            cumulative_training_wall_time_seconds=float(step), checkpoint_artifact_completion_elapsed_seconds=0.1,
            runtime=None)
        entries.append(entry)
    recorder.end_trajectory(outcome="completed")
    final_digest = outputs._state_digest(model.state_dict())
    index = json.loads((root / "snapshots" / "index.json").read_text())
    assert len(index["snapshots"]) == 2
    assert index["snapshots"][1]["model_state_sha256"] == final_digest
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"model_state_sha256": final_digest})
    status = json.loads((root / "status.json").read_text())
    assert status["state"] == "completed" and status["completed_global_step"] == 1
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    checkpoints = [row for row in metrics if row["row_type"] == "checkpoint"]
    assert len(checkpoints) == 2 and checkpoints[-1]["completed_global_step"] == 2
    assert json.loads((root / "snapshots" / "index.json").read_text()) == index
    with torch.no_grad():
        model.embedding.weight.fill_(-1)
    for step, (row, entry) in enumerate(zip(index["snapshots"], entries), 1):
        path = root / row["path"]
        assert row["epoch"] == step and row["byte_length"] == path.stat().st_size
        assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        assert outputs.verify_scientific_snapshot(path, expected_sha256=row["sha256"]) == path
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["model_state"]
        assert list(state) == ["embedding.weight", "head.weight"]
        assert _storage(state["embedding.weight"]) == _storage(state["head.weight"])
        assert torch.equal(state["embedding.weight"], initial + step)
        assert outputs._state_digest(state) == row["model_state_sha256"]
        loaded = TiedModel()
        loaded.load_state_dict(state, strict=True)
        assert loaded.embedding.weight is loaded.head.weight
        assert torch.equal(loaded.embedding.weight, initial + step)
    state = torch.load(root / entries[0]["path"], map_location="cpu", weights_only=False)
    baseline = dict(state)
    baseline["model_state"] = {name: value.clone() for name, value in state["model_state"].items()}
    assert outputs._state_digest(baseline["model_state"]) == outputs._state_digest(state["model_state"])
    buffer = io.BytesIO()
    torch.save(baseline, buffer)
    original_bytes = (root / entries[0]["path"]).read_bytes()
    def storage_sizes(data: bytes) -> list[int]:
        """Read actual tensor-storage record sizes from the serialised archive."""
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return [item.file_size for item in archive.infolist() if "/data/" in item.filename]
    assert sorted(storage_sizes(original_bytes)) == [initial.numel() * initial.element_size()]
    assert sorted(storage_sizes(buffer.getvalue())) == [initial.numel() * initial.element_size()] * 2
    assert len(buffer.getvalue()) - len(original_bytes) > initial.numel() * initial.element_size() // 2
    print(f"snapshot_bytes={len(original_bytes)} baseline_bytes={len(buffer.getvalue())} "
          f"snapshot_storage={storage_sizes(original_bytes)} baseline_storage={storage_sizes(buffer.getvalue())}")
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=outputs.ordinary_required_artifacts(snapshots=True)) == root
    after = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert after == before
    path = root / entries[0]["path"]
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(outputs.ExistingResultError, match="digest mismatch"):
        outputs.verify_scientific_snapshot(path, expected_sha256=entries[0]["sha256"])
