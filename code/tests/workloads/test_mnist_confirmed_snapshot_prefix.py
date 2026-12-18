"""CPU checks for the MNIST snapshot evaluator's confirmed prefix."""

import builtins
import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import _normal_path_text, _os_path, sha256_file, write_scientific_snapshot
from experiments.training import CANONICAL_SECTION_IDS
from experiments.workloads import mnist, scientific_snapshot_writer


class _Event:
    """Provide recorder events without CUDA."""

    def record(self) -> None:
        """Record no device timing in the host fixture."""


def _writer_evidence(root: Path) -> tuple[torch.nn.Module, list[dict]]:
    """Write two recorded checkpoints and one independent snapshot on CPU."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    model = torch.nn.Linear(2, 2)
    writer = scientific_snapshot_writer(config=config, model=model, planned_optimizer_steps=3)
    recorder = UnifiedMeasurements(root, event_capacity=3, event_factory=_Event, synchronizer=lambda: None,
                                   elapsed_ms=lambda _start, _end: 1.0,
                                   workload=SimpleNamespace(model=model))
    recorder.begin_trajectory()
    for step in range(1, 3):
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
    index = json.loads((root / "snapshots" / "index.json").read_text(encoding="utf-8"))
    # This independent row is synthetic index evidence, not a training-route emission.
    unrelated = write_scientific_snapshot(
        root, name="independent", step=3, epoch=3, producer_result=str(root),
        producer_config="fixture", producer_resolved_toml_sha256="a" * 64,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="independent")
    index["snapshots"].append(asdict(unrelated))
    _index(root, index["snapshots"])
    return model, index["snapshots"]


def _index(root: Path, rows: list[object]) -> None:
    """Write the test index using real producer rows."""

    (root / "snapshots" / "index.json").write_text(
        json.dumps({"format": "cat_snapshot_index", "snapshots": rows}), encoding="utf-8")


def _evaluator(model: torch.nn.Module, schedule: dict[int, str]) -> object:
    """Build the real evaluator with deterministic CPU evaluation batches."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    batches = [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))]
    return mnist._mnist_checkpoint_evaluator(
        config=config, workload=SimpleNamespace(model=model, evaluation_loader=batches), schedule=schedule)


def _path_key(path: str | os.PathLike) -> str:
    """Compare Windows extended paths with ordinary paths without file access."""

    return os.path.normcase(os.path.abspath(_normal_path_text(os.fspath(path))))


def _block_snapshot_access(monkeypatch: pytest.MonkeyPatch, root: Path, rows: list[dict]) -> None:
    """Fail if an invalid index reaches a snapshot or quality evaluation."""

    paths = {_path_key(root / row["path"]) for row in rows}
    original_open, original_stat = builtins.open, os.stat

    def checked_open(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, os.PathLike)) and _path_key(path) in paths:
            raise AssertionError("snapshot opened before validation")
        return original_open(path, *args, **kwargs)

    def checked_stat(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, os.PathLike)) and _path_key(path) in paths:
            raise AssertionError("snapshot inspected before validation")
        return original_stat(path, *args, **kwargs)

    def fail_access(*args: object, **kwargs: object) -> None:
        raise AssertionError("snapshot loaded or evaluated before validation")

    monkeypatch.setattr(builtins, "open", checked_open)
    monkeypatch.setattr(os, "stat", checked_stat)
    monkeypatch.setattr(torch, "load", fail_access)
    monkeypatch.setattr(mnist, "_evaluate", fail_access)


def _track_snapshot_access(monkeypatch: pytest.MonkeyPatch, root: Path, rows: list[dict]) -> list[str]:
    """Record access to snapshots and their evaluation."""

    paths = {_path_key(root / row["path"]) for row in rows}
    accessed = []
    original_open, original_stat, original_load = builtins.open, os.stat, torch.load

    def track_open(path: object, *args: object, **kwargs: object) -> object:
        """Track access to actual snapshot files."""
        if isinstance(path, (str, os.PathLike)) and _path_key(path) in paths:
            accessed.append("open")
        return original_open(path, *args, **kwargs)

    def track_stat(path: object, *args: object, **kwargs: object) -> object:
        """Track size checks of actual snapshot files."""
        if isinstance(path, (str, os.PathLike)) and _path_key(path) in paths:
            accessed.append("stat")
        return original_stat(path, *args, **kwargs)

    def track_load(*args: object, **kwargs: object) -> object:
        """Track snapshot deserialisation."""
        accessed.append("load")
        return original_load(*args, **kwargs)

    def track_evaluate(*args: object) -> dict[str, float]:
        """Track evaluation while returning the metrics expected by the evaluator."""
        accessed.append("evaluate")
        return {"validation_accuracy": 0.5, "validation_cross_entropy": 0.5}

    monkeypatch.setattr(builtins, "open", track_open)
    monkeypatch.setattr(os, "stat", track_stat)
    monkeypatch.setattr(torch, "load", track_load)
    monkeypatch.setattr(mnist, "_evaluate", track_evaluate)
    return accessed


@pytest.mark.parametrize("operation", ["open", "stat", "hash"])
@pytest.mark.parametrize("spelling", ["ordinary", "extended"])
def test_blocking_spy_intercepts_real_snapshot_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, spelling: str,
) -> None:
    """The blocker detects real extended-path operations but permits index access."""

    _, rows = _writer_evidence(tmp_path)
    snapshot = tmp_path / rows[0]["path"]
    extended = _os_path(snapshot)
    path = snapshot if spelling == "ordinary" else extended
    other = tmp_path / "unrelated.txt"
    other.write_text("unrelated", encoding="utf-8")
    _block_snapshot_access(monkeypatch, tmp_path, rows)
    with open(tmp_path / "snapshots" / "index.json", encoding="utf-8") as stream:
        assert json.load(stream)["format"] == "cat_snapshot_index"
    os.stat(tmp_path / "snapshots")
    with open(other, encoding="utf-8") as stream:
        assert stream.read() == "unrelated"
    os.stat(other)
    with pytest.raises(AssertionError, match="snapshot (opened|inspected) before validation"):
        if operation == "open":
            with open(path, "rb"):
                pass
        elif operation == "stat":
            os.stat(path)
        else:
            sha256_file(path)


def test_tracking_spy_observes_real_snapshot_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tracker sees the real hash and extended stat, not index or parent access."""

    _, rows = _writer_evidence(tmp_path)
    snapshot = tmp_path / rows[0]["path"]
    extended = _os_path(snapshot)
    other = tmp_path / "unrelated.txt"
    other.write_text("unrelated", encoding="utf-8")
    accessed = _track_snapshot_access(monkeypatch, tmp_path, rows)
    with open(tmp_path / "snapshots" / "index.json", encoding="utf-8") as stream:
        assert json.load(stream)["format"] == "cat_snapshot_index"
    os.stat(tmp_path / "snapshots")
    with open(other, encoding="utf-8") as stream:
        assert stream.read() == "unrelated"
    os.stat(other)
    assert accessed == []
    with open(snapshot, "rb"):
        pass
    os.stat(snapshot)
    assert "open" in accessed and "stat" in accessed
    accessed.clear()
    sha256_file(snapshot)
    os.stat(extended)
    assert "open" in accessed and "stat" in accessed


@pytest.mark.skipif(os.name != "nt", reason="Windows path spelling")
@pytest.mark.parametrize("normal,extended", [
    (r"C:\Data\snapshots\EPOCH.pt", r"\\?\c:\data\SNAPSHOTS\epoch.pt"),
    (r"\\server\share\snapshots\EPOCH.pt", r"\\?\UNC\SERVER\SHARE\snapshots\epoch.pt"),
])
def test_spy_windows_path_spellings_match(normal: str, extended: str) -> None:
    """Extended local and UNC strings match only their own ordinary target."""

    assert _path_key(normal) == _path_key(extended)
    assert _path_key(normal) != _path_key(normal + ".other")


@pytest.mark.parametrize("completed,schedule,unrelated", [
    (0, {1: "epoch_1"}, False), (1, {1: "epoch_1", 2: "epoch_2"}, False),
    (0, {}, False), (1, {}, False), (0, {1: "epoch_1"}, True),
    (1, {1: "epoch_1", 2: "epoch_2"}, True), (2, {1: "epoch_1", 2: "epoch_2"}, True),
    (1, {}, True),
])
@pytest.mark.parametrize("suffix_first", [False, True])
def test_suffix_rejected_before_snapshot_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                completed: int, schedule: dict[int, str],
                                                unrelated: bool, suffix_first: bool) -> None:
    """Reject every later entry before reading or evaluating earlier snapshots."""

    model, rows = _writer_evidence(tmp_path)
    suffix = rows[2] if unrelated else rows[completed]
    prefix = rows[:completed]
    _index(tmp_path, [suffix, *prefix] if suffix_first else [*prefix, suffix])
    accessed = _track_snapshot_access(monkeypatch, tmp_path, rows)
    with pytest.raises(ValueError, match="prefix"):
        _evaluator(model, schedule)(result_dir=tmp_path, terminal_metadata=None, completed_steps=completed)
    assert accessed == []


@pytest.mark.parametrize("step", [None, True, 0, -1, "1"])
def test_invalid_step_rejected_with_empty_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: object,
) -> None:
    """An existing index needs valid positive integer snapshot steps."""

    model, rows = _writer_evidence(tmp_path)
    rows[0]["step"] = step
    _index(tmp_path, [rows[0]])
    _block_snapshot_access(monkeypatch, tmp_path, rows)
    with pytest.raises(ValueError, match="invalid (step|fields)"):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=3)


@pytest.mark.parametrize("completed", [-1, True])
def test_invalid_completed_count_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: object,
) -> None:
    """Completed step counts are nonnegative integers, excluding booleans."""

    model, rows = _writer_evidence(tmp_path)
    _block_snapshot_access(monkeypatch, tmp_path, rows)
    with pytest.raises(ValueError, match="completed"):
        _evaluator(model, {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=completed)


def test_real_cpu_evaluation_preserves_model_and_unrelated_snapshot(tmp_path: Path) -> None:
    """Evaluate real written checkpoints and retain a valid independent snapshot."""

    model, rows = _writer_evidence(tmp_path)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    model.train()
    result = _evaluator(model, {1: "epoch_1", 2: "epoch_2"})(
        result_dir=tmp_path, terminal_metadata=SimpleNamespace(provenance={"resolved_toml_sha256": "a" * 64}), completed_steps=3)
    quality = result["_checkpoint_metric_rows"]
    assert [row["checkpoint_id"] for row in quality] == ["epoch_1", "epoch_2"]
    assert all(0.0 <= row["checkpoint_validation_accuracy"] <= 1.0 for row in quality)
    assert rows[2]["step"] == 3 and "checkpoint_id" not in rows[2]
    assert model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name])


def test_missing_index_with_empty_schedule(tmp_path: Path) -> None:
    """No snapshots are required before the first scheduled checkpoint."""

    assert _evaluator(torch.nn.Linear(2, 2), {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=0) == {}


@pytest.mark.parametrize("schedule", [{}, {1: "epoch_1"}])
def test_index_presence_directory_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule: dict[int, str],
) -> None:
    """A directory at the index path is not absent evidence."""

    (tmp_path / "snapshots" / "index.json").mkdir(parents=True)
    _block_snapshot_access(monkeypatch, tmp_path, [])
    with pytest.raises((ValueError, OSError)):
        _evaluator(torch.nn.Linear(2, 2), schedule)(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


@pytest.mark.parametrize("schedule", [{}, {1: "epoch_1"}])
def test_index_presence_dangling_link_double(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule: dict[int, str],
) -> None:
    """A link-aware presence check detects a simulated dangling index link."""

    parent = tmp_path / "snapshots"
    parent.mkdir()
    index = parent / "index.json"
    index_name = os.path.join(mnist.os_path(parent), index.name)
    original_lstat = os.lstat
    def link_lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(index_name)):
            return os.stat_result((0o120777, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        return original_lstat(path, *args, **kwargs)
    monkeypatch.setattr(os, "lstat", link_lstat)
    _block_snapshot_access(monkeypatch, tmp_path, [])
    with pytest.raises((ValueError, OSError)):
        _evaluator(torch.nn.Linear(2, 2), schedule)(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


@pytest.mark.parametrize("schedule", [{}, {1: "epoch_1"}])
def test_index_presence_real_dangling_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule: dict[int, str],
) -> None:
    """A real dangling index link cannot be treated as an absent index."""

    parent = tmp_path / "snapshots"
    parent.mkdir()
    try:
        (parent / "index.json").symlink_to(parent / "missing.json")
    except OSError as exc:
        pytest.skip(f"symbolic link creation unavailable: {exc}")
    _block_snapshot_access(monkeypatch, tmp_path, [])
    with pytest.raises((ValueError, OSError)):
        _evaluator(torch.nn.Linear(2, 2), schedule)(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


@pytest.mark.parametrize("schedule", [{}, {1: "epoch_1"}])
@pytest.mark.parametrize("parent_exists", [False, True])
def test_index_presence_absent_is_allowed(
    tmp_path: Path, schedule: dict[int, str], parent_exists: bool,
) -> None:
    """A genuinely absent index is allowed before any scheduled checkpoint."""

    if parent_exists:
        (tmp_path / "snapshots").mkdir()
    assert _evaluator(torch.nn.Linear(2, 2), schedule)(
        result_dir=tmp_path, terminal_metadata=None, completed_steps=0) == {}


@pytest.mark.parametrize("parent_exists", [False, True])
def test_index_presence_missing_required_index_fails(tmp_path: Path, parent_exists: bool) -> None:
    """A checkpoint that is due requires index evidence."""

    if parent_exists:
        (tmp_path / "snapshots").mkdir()
    with pytest.raises((ValueError, OSError)):
        _evaluator(torch.nn.Linear(2, 2), {1: "epoch_1"})(
            result_dir=tmp_path, terminal_metadata=None, completed_steps=1)


def test_index_presence_malformed_json_fails(tmp_path: Path) -> None:
    """An existing unreadable index is not treated as absent."""

    parent = tmp_path / "snapshots"
    parent.mkdir()
    (parent / "index.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        _evaluator(torch.nn.Linear(2, 2), {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


def test_index_presence_permission_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An index read permission error is not treated as absent."""

    parent = tmp_path / "snapshots"
    parent.mkdir()
    (parent / "index.json").write_text("{}", encoding="utf-8")
    def fail_read(_root: Path) -> object:
        raise PermissionError("index denied")
    monkeypatch.setattr(mnist, "_read_snapshot_index", fail_read)
    with pytest.raises(PermissionError, match="index denied"):
        _evaluator(torch.nn.Linear(2, 2), {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


def test_index_presence_stat_permission_failure_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A permission error checking the index cannot become an absent result."""

    parent = tmp_path / "snapshots"
    parent.mkdir()
    index_name = os.path.join(mnist.os_path(parent), "index.json")
    original_lstat = os.lstat
    def denied_lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(index_name)):
            raise PermissionError("index stat denied")
        return original_lstat(path, *args, **kwargs)
    monkeypatch.setattr(os, "lstat", denied_lstat)
    with pytest.raises(PermissionError, match="index stat denied"):
        _evaluator(torch.nn.Linear(2, 2), {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)


def test_index_presence_parent_file_fails(tmp_path: Path) -> None:
    """A non-directory snapshots parent is not an absent index."""

    (tmp_path / "snapshots").write_text("not a directory", encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        _evaluator(torch.nn.Linear(2, 2), {})(result_dir=tmp_path, terminal_metadata=None, completed_steps=0)
