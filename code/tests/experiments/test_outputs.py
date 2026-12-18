"""Digest-addressed ordinary result paths, status, snapshots, and strict reuse."""

from __future__ import annotations

import hashlib
import ast
import inspect
import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Mapping, Sequence

import pytest
import torch

from cat.flops import StepFlops
from cat.step import StepOutputs
from experiments import outputs
from experiments.measurements import UnifiedMeasurements
from cat.recording import StepRecorder
from experiments.outputs import (
    ExistingResultError,
    OrdinaryTerminalMetadata,
    SnapshotEntry,
    initial_diagnostic_status,
    initial_ordinary_status,
    load_diagnostic_status,
    load_ordinary_status,
    ordinary_required_artifacts,
    reserve_result_directory,
    result_path,
    sha256_file,
    validate_notebook_output_root,
    validate_snapshot_evidence,
    verify_ordinary_reusable_or_block,
    verify_scientific_snapshot,
    write_artifact_hashes,
    write_atomic,
    write_json_atomic,
    write_diagnostic_status,
    write_ordinary_status,
    write_provenance,
    write_snapshot_index,
)


def test_protocol_summary_rejects_incomplete_evidence(tmp_path: Path) -> None:
    """Reject a checkpoint metric row that has no matching snapshot completion."""

    result_dir = tmp_path
    (result_dir / "snapshots").mkdir()
    write_json_atomic(result_dir / "snapshots" / "index.json", {
        "format": "cat_snapshot_index",
        "snapshots": [{
            "checkpoint_id": "epoch_1",
            "completed_global_step": 1,
            "path": "snapshots/epoch_1.pt",
            "sha256": DIGEST,
            "cumulative_training_wall_time_seconds_at_checkpoint": 1.0,
        }],
    })

    with pytest.raises(ValueError, match="no matching snapshot index row"):
        validate_snapshot_evidence(result_dir, [{
            "completed_global_step": 2,
            "checkpoint_id": "epoch_2",
            "path": "snapshots/epoch_2.pt",
            "sha256": DIGEST,
            "cumulative_training_wall_time_seconds_at_checkpoint": 2.0,
        }])
from experiments.training import CANONICAL_SECTION_IDS

DIGEST = "a" * 64


@pytest.fixture
def host_only_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject process, network and native loading during selected host tests."""
    def denied(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("unsafe host fixture operation")

    monkeypatch.setattr(subprocess, "Popen", denied)
    monkeypatch.setattr(subprocess, "run", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(torch.ops, "load_library", denied)
    extension = sys.modules.get("torch.utils.cpp_extension")
    if extension is not None:
        monkeypatch.setattr(extension, "load", denied)
        monkeypatch.setattr(extension, "load_inline", denied)


def _replace_access_denied() -> PermissionError:
    """Return the Windows replacement error without depending on the host OS."""

    error = PermissionError(13, "Access is denied")
    error.winerror = 5
    return error


class _AtomicOS:
    """Override only the platform for the atomic writer's filesystem calls."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)


@pytest.mark.parametrize("writer", ["json", "jsonl"])
def test_json_writers_reject_nonfinite_numbers(tmp_path: Path, writer: str) -> None:
    """Reject non-standard JSON numbers before an output reaches its final path."""

    path = tmp_path / ("value.json" if writer == "json" else "rows.jsonl")
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        if writer == "json":
            write_json_atomic(path, {"value": float("nan")})
        else:
            outputs.append_jsonl(path, {"value": float("inf")})
    assert not path.exists()


def test_terminal_metadata_copies_provenance() -> None:
    """Terminal metadata retains the values checked at construction."""

    provenance = {"source_config": "config.toml", "nested": {"value": 1}}
    metadata = OrdinaryTerminalMetadata(
        status=initial_ordinary_status(),
        seed=0,
        device="cuda",
        provenance=provenance,
    )
    provenance["source_config"] = "changed.toml"
    provenance["nested"]["value"] = 2
    assert metadata.provenance == {
        "source_config": "config.toml",
        "nested": {"value": 1},
    }


@pytest.mark.parametrize(
    "row",
    [
        {"path": 1, "byte_length": 0, "sha256": "a" * 64},
        {"path": "x", "byte_length": True, "sha256": "a" * 64},
        {"path": "x", "byte_length": -1, "sha256": "a" * 64},
        {"path": "x", "byte_length": 0, "sha256": "A" * 64},
        {"path": "../x", "byte_length": 0, "sha256": "a" * 64},
        {"path": "C:\\x", "byte_length": 0, "sha256": "a" * 64},
    ],
)
def test_artifact_hash_loader_rejects_invalid_scalar_fields(tmp_path: Path, row: dict[str, Any]) -> None:
    """Artifact inventories reject malformed scalar fields before path use."""

    write_json_atomic(tmp_path / "artifact_hashes.json", [row])
    with pytest.raises(ExistingResultError, match="invalid artifact hash"):
        outputs.load_artifact_hashes(tmp_path)


def test_atomic_replace_retries_windows_sharing_violation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two access denials leave one atomic replacement and one payload."""

    destination = tmp_path / "status.json"
    destination.write_bytes(b"old")
    real_replace = os.replace
    attempts: list[tuple[str, str]] = []
    waits: list[float] = []
    fsyncs: list[int] = []
    writes: list[bytes] = []
    real_fsync = os.fsync
    real_open = open

    class TrackedFile:
        def __init__(self, stream: Any) -> None:
            self.stream = stream

        def __enter__(self) -> Any:
            self.stream.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self.stream.__exit__(*args)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.stream, name)

        def write(self, payload: bytes) -> int:
            writes.append(payload)
            return self.stream.write(payload)

    def tracked_open(*args: Any, **kwargs: Any) -> TrackedFile:
        return TrackedFile(real_open(*args, **kwargs))

    def replace(source: str, target: str) -> None:
        attempts.append((source, target))
        if len(attempts) < 3:
            raise _replace_access_denied()
        real_replace(source, target)

    def fsync(descriptor: int) -> None:
        fsyncs.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(outputs.os, "replace", replace)
    monkeypatch.setattr(outputs.os, "fsync", fsync)
    monkeypatch.setattr(outputs, "os", _AtomicOS("nt"))
    monkeypatch.setattr(outputs, "time", SimpleNamespace(sleep=waits.append))
    monkeypatch.setattr(outputs, "_fsync_directory", lambda _directory: None)
    monkeypatch.setattr(outputs, "open", tracked_open, raising=False)
    outputs.write_atomic(destination, b"new")
    assert destination.read_bytes() == b"new"
    assert len(attempts) == 3 and len(set(attempts)) == 1
    assert waits == [0.01, 0.05]
    assert len(fsyncs) == 1
    assert writes == [b"new"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["status.json"]


@pytest.mark.skipif(os.name != "nt", reason="requires Windows file sharing semantics")
def test_atomic_replace_after_ordinary_reader_closes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace a status after an ordinary Windows reader closes during the retry wait."""

    destination = tmp_path / "status.json"
    destination.write_bytes(b"old")
    opened = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    errors: list[BaseException] = []
    replace_errors: list[int | None] = []
    waits: list[float] = []
    real_replace = os.replace

    def reader() -> None:
        try:
            with destination.open("rb") as stream:
                assert stream.read() == b"old"
                opened.set()
                if not release.wait(2):
                    raise TimeoutError("reader release was not requested")
        except BaseException as exc:
            errors.append(exc)
        finally:
            closed.set()

    def replace(source: str, target: str) -> None:
        try:
            real_replace(source, target)
        except OSError as exc:
            replace_errors.append(getattr(exc, "winerror", None))
            raise

    def wait_for_reader(delay: float) -> None:
        waits.append(delay)
        release.set()
        if not closed.wait(2):
            raise TimeoutError("reader did not close")

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        assert opened.wait(2), "reader did not open the status"
        monkeypatch.setattr(outputs.os, "replace", replace)
        monkeypatch.setattr(outputs, "time", SimpleNamespace(sleep=wait_for_reader))
        write_atomic(destination, b"new")
    finally:
        release.set()
        thread.join(2)
        assert not thread.is_alive(), "reader thread did not finish"
    assert not errors
    assert replace_errors == [5]
    assert waits == [0.01]
    assert destination.read_bytes() == b"new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["status.json"]


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_atomic_replace_persistent_sharing_violation_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          cleanup_fails: bool) -> None:
    """Persistent denial retains the old destination and the final error."""

    destination = tmp_path / "status.json"
    destination.write_bytes(b"old")
    failures = [_replace_access_denied() for _ in range(3)]
    attempts: list[tuple[str, str]] = []
    waits: list[float] = []

    def replace(source: str, target: str) -> None:
        attempts.append((source, target))
        raise failures[len(attempts) - 1]

    def fail_cleanup(_path: str) -> None:
        raise OSError("temporary cleanup failed")

    monkeypatch.setattr(outputs.os, "replace", replace)
    if cleanup_fails:
        monkeypatch.setattr(outputs.os, "unlink", fail_cleanup)
    monkeypatch.setattr(outputs, "os", _AtomicOS("nt"))
    monkeypatch.setattr(outputs, "time", SimpleNamespace(sleep=waits.append))
    with pytest.raises(PermissionError) as caught:
        outputs.write_atomic(destination, b"new")
    assert caught.value is failures[-1]
    assert len(attempts) == 3 and len(set(attempts)) == 1
    assert waits == [0.01, 0.05]
    assert destination.read_bytes() == b"old"
    if cleanup_fails:
        assert "temporary cleanup failed" in " ".join(caught.value.__notes__)


@pytest.mark.parametrize("platform,winerror", [("nt", None), ("nt", 32), ("nt", 87), ("posix", 5)])
def test_atomic_replace_does_not_retry_other_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    platform: str, winerror: int | None) -> None:
    """Errors outside the specified Windows access denial propagate once."""

    destination = tmp_path / "status.json"
    destination.write_bytes(b"old")
    failure = PermissionError(13, "denied")
    failure.winerror = winerror
    attempts: list[int] = []
    waits: list[float] = []

    def replace(_source: str, _target: str) -> None:
        attempts.append(1)
        raise failure

    monkeypatch.setattr(outputs.os, "replace", replace)
    monkeypatch.setattr(outputs, "os", _AtomicOS(platform))
    monkeypatch.setattr(outputs, "time", SimpleNamespace(sleep=waits.append))
    with pytest.raises(PermissionError) as caught:
        outputs.write_atomic(destination, b"new")
    assert caught.value is failure and attempts == [1] and waits == []
    assert destination.read_bytes() == b"old"


@pytest.mark.parametrize("failure_at", ["directory_sync", "cleanup"])
def test_atomic_post_replace_failure_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    failure_at: str) -> None:
    """An error after replacement does not repeat or conceal publication."""

    destination = tmp_path / "status.json"
    destination.write_bytes(b"old")
    real_replace = os.replace
    attempts: list[int] = []
    failure = OSError("post-replacement failure")

    def replace(source: str, target: str) -> None:
        attempts.append(1)
        real_replace(source, target)

    def fail(*_args: object) -> None:
        raise failure

    monkeypatch.setattr(outputs.os, "replace", replace)
    if failure_at == "directory_sync":
        monkeypatch.setattr(outputs, "_fsync_directory", fail)
    else:
        monkeypatch.setattr(outputs.os, "unlink", fail)
    with pytest.raises(OSError) as caught:
        outputs.write_atomic(destination, b"new")
    assert caught.value is failure and attempts == [1]
    assert destination.read_bytes() == b"new"


def test_diagnostic_completion_has_no_unused_validity_overrides() -> None:
    parameters = inspect.signature(outputs.finalize_diagnostic_completed_result).parameters

    assert "diagnostic_valid" not in parameters
    assert "structurally_valid" not in parameters


def test_learned_estimator_evidence_reads_typed_cat_record() -> None:
    """Require learned evidence when the resolved CAT record is typed."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder.config = SimpleNamespace(
        cat=SimpleNamespace(estimator={"name": "history_svd_ridge"})
    )
    assert recorder._learned_estimator_required() is True


class _HostEvent:
    """Deterministic event backend for ordinary recorder output tests.

    Inputs are no external state. The object records monotonically increasing
    host ticks and returns a positive finite elapsed time. This lets tests
    exercise finalization without CUDA.
    """

    counter = 0

    def __init__(self) -> None:
        """Create an unrecorded fake event."""

        self.tick: int | None = None

    def record(self) -> None:
        """Record one deterministic event tick."""

        self.tick = _HostEvent.counter
        _HostEvent.counter += 1


def _elapsed_ms(start: _HostEvent, end: _HostEvent) -> float:
    """Return a positive finite elapsed value for fake events."""

    if start.tick is None or end.tick is None:
        return 0.0
    return float(end.tick - start.tick)


def _terminal_metadata(digest: str = DIGEST) -> OrdinaryTerminalMetadata:
    """Return minimal ordinary terminal metadata for output tests."""

    return OrdinaryTerminalMetadata(
        status=initial_ordinary_status(
        ),
        seed=0,
        device="cuda",
        provenance={
            "format_version": "cat_provenance_v1p8",
            "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
            "resolved_toml_sha256": digest,
            "execution_identity": {"test": "ordinary_outputs"},
        },
    )


def _one_step_flops(
    *,
    step: int,
    examples: int,
    runtime: Any | None,
    selection: Any | None,
    estimate: Any | None,
) -> StepFlops:
    """Return one small reconciled FLOP row for recorder output tests."""

    operations = {f"test_{section}": 1 for section in CANONICAL_SECTION_IDS}
    return StepFlops(
        operation_flops=operations,
        operation_sections={operation: section for operation, section in zip(operations, CANONICAL_SECTION_IDS)},
        section_flops={section: 1 for section in CANONICAL_SECTION_IDS},
        step_flops=len(CANONICAL_SECTION_IDS),
        physical_norm_flops=0,
    )


def _section_mismatch_flops(
    *,
    step: int,
    examples: int,
    runtime: Any | None,
    selection: Any | None,
    estimate: Any | None,
) -> StepFlops:
    """Return one FLOP row whose section total does not match the step total."""

    operations = {f"test_{section}": 1 for section in CANONICAL_SECTION_IDS}
    malformed = object.__new__(StepFlops)
    object.__setattr__(malformed, "operation_flops", operations)
    object.__setattr__(malformed, "operation_sections",
                       {operation: section for operation, section in zip(operations, CANONICAL_SECTION_IDS)})
    object.__setattr__(malformed, "section_flops", {section: 1 for section in CANONICAL_SECTION_IDS})
    object.__setattr__(malformed, "step_flops", len(CANONICAL_SECTION_IDS) + 1)
    object.__setattr__(malformed, "physical_norm_flops", 0)
    return malformed


def _two_step_summary_flop_rows() -> tuple[list[dict[str, Any]], int]:
    """Return two reconciled rows with non-uniform decomposition totals."""

    first_sections = {
        "data_to_device": 0,
        "select_active": 0,
        "forward": 10,
        "loss": 1,
        "exact_values": 20,
        "prepare_exact_values": 2,
        "optimizer_state": 3,
        "apply_update": 4,
        "estimate_dormant": 5,
        "observe_active": 6,
    }
    second_sections = {
        "data_to_device": 0,
        "select_active": 0,
        "forward": 7,
        "loss": 2,
        "exact_values": 9,
        "prepare_exact_values": 1,
        "optimizer_state": 8,
        "apply_update": 6,
        "estimate_dormant": 4,
        "observe_active": 3,
    }
    rows: list[dict[str, Any]] = []
    for step, sections in enumerate((first_sections, second_sections)):
        operations = {
            f"{section}_{step}": value for section, value in sections.items()
        }
        rows.append(
            {
                "global_step": step,
                "operation_flops": operations,
                "operation_sections": {
                    operation: section
                    for operation, section in zip(operations, sections)
                },
                "section_flops": sections,
                "step_flops": sum(sections.values()),
                "physical_norm_flops": 0,
            }
        )
    return rows, sum(row["step_flops"] for row in rows)


def _finalized_recorder(
    root: Path,
    terminal_metrics: Mapping[str, Any],
    *,
    workload: Any | None = None,
    record_flops: bool = False,
    embedding_bytes_required: bool = False,
    federated_bytes_required: bool = False,
    steps: int = 1,
    protocol_id: str | None = None,
    language_rows: Sequence[Mapping[str, Any]] = (),
    checkpoint_steps: Sequence[int] = (),
    config: Any | None = None,
    record_flop_steps: Sequence[int] | None = None,
    resolved_override: bytes | None = None,
    activity_rows: Sequence[Mapping[str, Any]] = (),
    include_model_digest: bool = True,
    recorder_setup: Any | None = None,
    capture_step: Any | None = None,
    examples_per_step: int = 1,
    moe_discriminator: str = '[control]\nkind = "baseline_torch"\n[optimizer]\nrule = "adamw"\n',
    real_checkpoints: bool = False,
) -> UnifiedMeasurements:
    """Finalize one ordinary recorder with caller-supplied terminal metrics."""

    _HostEvent.counter = 0
    resolved = (f'[use_case]\nprotocol_id = "{protocol_id}"\n'.encode()
                if protocol_id is not None else b"resolved = true\n")
    if config is not None:
        from experiments.config import serialize_resolved_toml_utf8
        resolved = serialize_resolved_toml_utf8(config.raw)
    elif protocol_id in {"mnist_linear", "mnist_mlp", "mnist_convnet"}:
        resolved += f'name = "{ {"mnist_linear": "linear_mnist", "mnist_mlp": "mnist_mlp", "mnist_convnet": "mnist_convnet"}[protocol_id] }"\n'.encode()
        resolved += b'[control]\nkind = "baseline_torch"\n'
    if resolved_override is not None:
        resolved = resolved_override
    elif protocol_id == "transformer_wikitext2" and config is None:
        resolved += b'[CAT]\nenabled = false\n[control]\nkind = "baseline_torch"\n'
    if protocol_id == "moe_wikitext2" and config is None and resolved_override is None:
        resolved += moe_discriminator.encode()
    write_atomic(root / "resolved.toml", resolved)
    if workload is None:
        workload = _public_workload(1)
    terminal_metrics = dict(terminal_metrics)
    recorder = UnifiedMeasurements(
        root,
        event_capacity=steps,
        config=config if config is not None else SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol_id)),
        workload=workload,
        event_factory=_HostEvent,
        synchronizer=lambda: None,
        elapsed_ms=_elapsed_ms,
        hardware_name="test CUDA",
        embedding_bytes_required=embedding_bytes_required,
        federated_bytes_required=federated_bytes_required,
        language_activity_required=bool(language_rows),
    )
    if protocol_id in {"mnist_linear", "mnist_mlp", "mnist_convnet"} and include_model_digest:
        digest = outputs._state_digest(workload.model.state_dict())
        terminal_metrics.setdefault("model_state_sha256", digest)
    recorder._language_activity_rows.extend(language_rows)
    if recorder_setup is not None:
        recorder_setup(recorder)
    snapshot_rows: list[dict[str, Any]] = []
    snapshot_writer = None
    if real_checkpoints:
        from experiments.config import load_and_validate_config
        from experiments.workloads import scientific_snapshot_writer

        snapshot_config = load_and_validate_config(
            "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"
        )
        snapshot_writer = scientific_snapshot_writer(
            config=snapshot_config, model=workload.model, planned_optimizer_steps=steps,
            name_prefix="test", evaluation_role_prefix="test_checkpoint",
        )
    recorder.begin_trajectory()
    for step in range(steps):
        recorder.begin_step(step)
        if capture_step is not None:
            capture_step(recorder, step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=examples_per_step)
        if activity_rows:
            recorder._step_activity[step] = dict(activity_rows[step])
        if record_flops and (record_flop_steps is None or step in record_flop_steps):
            recorder.record_calculated_step_flops(
                step=step,
                examples=examples_per_step,
                runtime=None,
                allow_missing_provider=True,
            )
        if step + 1 in checkpoint_steps:
            if snapshot_writer is not None:
                checkpoint_id = f"epoch_{step + 1}"
                wall_time = recorder.snapshot_boundary()
                started = time.perf_counter()
                entry = snapshot_writer(result_dir=root, global_step=step + 1, epoch=checkpoint_id,
                                        resolved_toml_sha256=hashlib.sha256(resolved).hexdigest(),
                                        cumulative_training_wall_time_seconds=wall_time)
                recorder.record_snapshot_completion(
                    entry, completed_global_step=step + 1, checkpoint_id=checkpoint_id,
                    cumulative_training_wall_time_seconds=wall_time,
                    checkpoint_artifact_completion_elapsed_seconds=time.perf_counter() - started, runtime=None,
                )
                continue
            relative = f"snapshots/epoch_{step + 1}.pt"
            payload = f"snapshot {step + 1}".encode()
            write_atomic(root / relative, payload)
            digest = hashlib.sha256(payload).hexdigest()
            snapshot_rows.append({"checkpoint_id": f"epoch_{step + 1}", "epoch": step + 1, "step": step + 1,
                "completed_global_step": step + 1, "path": relative, "sha256": digest,
                "byte_length": len(payload), "cumulative_training_wall_time_seconds_at_checkpoint": 0.1 * (step + 1)})
            recorder._snapshot_artifact_paths.add(relative)
            recorder.record_diagnostic_metric_row({
                "completed_global_step": step + 1,
                "checkpoint_id": f"epoch_{step + 1}",
                "path": relative,
                "sha256": digest,
                "cumulative_training_wall_time_seconds_at_checkpoint": 0.1 * (step + 1),
            })
    if snapshot_rows:
        write_json_atomic(root / "snapshots/index.json", {"format": "cat_snapshot_index", "snapshots": snapshot_rows})
        recorder._snapshot_artifact_paths.add("snapshots/index.json")
    recorder.end_trajectory(outcome="completed")
    if snapshot_writer is not None and checkpoint_steps:
        from experiments.training import _record_checkpoint_metric_rows

        index = json.loads((root / "snapshots/index.json").read_text(encoding="utf-8"))
        evaluated = []
        for row in index["snapshots"]:
            snapshot = torch.load(root / row["path"], map_location="cpu", weights_only=True)
            model = torch.nn.Linear(1, 1, bias=False)
            model.load_state_dict(snapshot["model_state"])
            with torch.no_grad():
                prediction = model(torch.ones(1, 1))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(prediction, torch.ones_like(prediction))
            evaluated.append({"completed_global_step": row["completed_global_step"],
                              "checkpoint_id": row["checkpoint_id"], "path": row["path"],
                              "sha256": row["sha256"],
                              "cumulative_training_wall_time_seconds_at_checkpoint":
                                  row["cumulative_training_wall_time_seconds_at_checkpoint"],
                              "checkpoint_validation_accuracy": float(prediction.item() >= 0),
                              "checkpoint_validation_cross_entropy": float(loss.item())})
        terminal_metrics = _record_checkpoint_metric_rows(
            recorder, {**terminal_metrics, "_checkpoint_metric_rows": evaluated}
        )
    recorder.finalize(
        terminal_metadata=_terminal_metadata(hashlib.sha256(resolved).hexdigest() if protocol_id else DIGEST),
        terminal_metrics=terminal_metrics,
    )
    return recorder


@pytest.mark.parametrize("case", ["negative_section", "negative_step"])
def test_completed_negative_gpu_observation_is_measurement_error(tmp_path: Path, case: str) -> None:
    """The real completed writer retains signed rows and nulls invalid totals."""
    sections = list(CANONICAL_SECTION_IDS)

    def setup(recorder: UnifiedMeasurements) -> None:
        original = recorder._store_flushed_step

        def store(step: int) -> None:
            original(step)
            values = {section: 0.0 for section in sections}
            if step == 0:
                values[sections[0]] = 11.0
                duration = 11.0
            elif case == "negative_section":
                values[sections[0]], values[sections[1]] = -1.0, 11.0
                duration = 10.0
            else:
                values[sections[0]] = -1.0
                duration = -1.0
            row = recorder._flushed_step_rows[step]
            row.update(step_gpu_ms=duration, section_gpu_ms=values,
                       section_sum_gpu_ms=sum(values.values()), section_sum_reconciles=True)
            for section_row in recorder._flushed_section_rows[step]:
                section_row["section_gpu_ms"] = values[section_row["section_id"]]

        recorder._store_flushed_step = store

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=2,
                        protocol_id="mnist_linear", recorder_setup=setup, checkpoint_steps=(1, 2))
    summary = json.loads((tmp_path / "summary.json").read_text())
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert rows[1]["section_gpu_ms"][sections[0]] == -1.0
    assert rows[1]["step_gpu_ms"] == (10.0 if case == "negative_section" else -1.0)
    assert summary["checks"]["gpu_time"]["state"] == "error"
    assert all(set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for error in summary["checks"]["gpu_time"]["errors"])
    assert summary["training_gpu_time_ms"] is None
    assert set(summary["by_section_ms"]) == set(sections)
    assert summary["by_section_ms"][sections[0]] is None
    assert summary["checks"]["quality"]["state"] == "ok"
    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    checkpoints = [row for row in metrics if row["row_type"] == "checkpoint"]
    assert [row["cumulative_training_gpu_time_ms_at_checkpoint"] for row in checkpoints] == [11.0, None]
    identity = {"test": "negative_gpu_observation"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    assert verify_ordinary_reusable_or_block(
        tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
        expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(snapshots=True)) == tmp_path


@pytest.mark.parametrize("kind", ["estimate", "observe"])
def test_invalid_estimator_timing_is_independent_measurement_error(tmp_path: Path, kind: str) -> None:
    """Invalid estimator event times preserve call counts and unaffected events."""
    def setup(recorder: UnifiedMeasurements) -> None:
        original = recorder._store_flushed_step

        def store(step: int) -> None:
            original(step)
            recorder._successful_estimate_steps.add(step)
            recorder._successful_observe_steps.add(step)
            recorder._estimate_outcomes[step] = "completed"
            recorder._observe_outcomes[step] = "completed"
            recorder._flushed_estimate_gpu_ms[step] = -1.0 if kind == "estimate" else 2.0
            recorder._flushed_observe_gpu_ms[step] = -1.0 if kind == "observe" else 3.0

        recorder._store_flushed_step = store

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=1,
                        protocol_id="mnist_linear", recorder_setup=setup)
    summary = json.loads((tmp_path / "summary.json").read_text())
    timing = summary["timing_diagnostics"]["estimator"]
    assert summary["checks"]["gpu_time"]["state"] == "error"
    assert timing[f"{kind}_gpu_ms_count"] == 1
    assert timing[f"{kind}_gpu_ms_total"] is None
    other = "observe" if kind == "estimate" else "estimate"
    assert timing[f"{other}_gpu_ms_total"] == (3.0 if other == "observe" else 2.0)


def test_estimator_timing_ignores_successful_call_beyond_confirmed_prefix(tmp_path: Path) -> None:
    """A failed step cannot contribute timing until its rows are materialised."""
    def setup(recorder: UnifiedMeasurements) -> None:
        recorder._successful_estimate_steps.add(1)
        recorder._estimate_outcomes[1] = "completed"
        original = recorder.end_section

        def end_section(section: str, step: int, *, outcome: str) -> None:
            if step == 0 and section == "estimate_dormant":
                outcome = "failed"
            original(section, step, outcome=outcome)

        recorder.end_section = end_section

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=1,
                        protocol_id="mnist_linear", recorder_setup=setup)
    summary = json.loads((tmp_path / "summary.json").read_text())
    timing = summary["timing_diagnostics"]["estimator"]
    assert timing["estimate_gpu_ms_count"] == 0
    assert timing["estimate_gpu_ms_total"] == 0.0


@pytest.mark.parametrize("field", ["step", "section"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_timing_events_publish_json_safe_evidence(tmp_path: Path, field: str, value: float) -> None:
    def setup(recorder: UnifiedMeasurements) -> None:
        elapsed = recorder._elapsed

        def injected(start: Any, end: Any) -> float:
            boundaries = recorder._boundary_events[1]
            if start is boundaries[0] and end is boundaries[-1 if field == "step" else 1]:
                return value
            return elapsed(start, end)

        recorder._elapsed = injected

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id="mnist_linear",
                        recorder_setup=setup, steps=2, checkpoint_steps=(1, 2))
    def reject(value: str) -> None:
        raise ValueError(value)
    rows = [json.loads(line, parse_constant=reject) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=reject)
    observed = rows[1]["step_gpu_ms"] if field == "step" else rows[1]["section_gpu_ms"][CANONICAL_SECTION_IDS[0]]
    assert observed is None
    assert summary["training_gpu_time_ms"] is None
    assert any(error["global_step"] == 1 and error["observed"] == str(value)
               for error in summary["checks"]["gpu_time"]["errors"])
    metrics = [json.loads(line, parse_constant=reject) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    prefixes = [row["cumulative_training_gpu_time_ms_at_checkpoint"] for row in metrics
                if row["row_type"] == "checkpoint"]
    assert prefixes[0] is not None and prefixes[1:] == [None]
    identity = {"test": "nonfinite_gpu_observation"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    kwargs = {"expected_digest": sha256_file(tmp_path / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": ordinary_required_artifacts(snapshots=True)}
    assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    summary["checks"]["gpu_time"] = {"state": "ok", "errors": []}
    write_atomic(tmp_path / "summary.json", json.dumps(summary).encode())
    with pytest.raises(ExistingResultError, match="human review"):
        verify_ordinary_reusable_or_block(tmp_path, **kwargs)


def test_heldout_snapshot_index_format_is_accepted_by_reuse(tmp_path: Path) -> None:
    """Accept the specification-defined held-out index format during reuse."""
    _finalized_recorder(
        tmp_path,
        {"validation_accuracy": 0.5},
        steps=1,
        protocol_id="mnist_linear",
        checkpoint_steps=(1,),
    )
    index_path = tmp_path / "snapshots" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["format_version"] = "cat_heldout_snapshot_index_v1"
    del index["format"]
    write_json_atomic(index_path, index)
    identity = {"test": "heldout_snapshot_index_format"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    assert verify_ordinary_reusable_or_block(
        tmp_path,
        expected_digest=sha256_file(tmp_path / "resolved.toml"),
        expected_execution_identity=identity,
        required_artifacts=ordinary_required_artifacts(snapshots=True),
    ) == tmp_path


def test_positive_protocol_error_nulls_completed_totals(tmp_path: Path) -> None:
    from experiments.metrics.federated_bytes import FederatedByteCounter

    counter = FederatedByteCounter()
    phases = {name: 1.0 for name in ("replay_models", "aggregate_models", "observe_server", "serialize_transfer")}
    counter.record_protocol_work(round_id=0, completed_steps=1, record_ordinal=1,
                                 payload_bytes=8, replay_message_count=1, wall_time_ms=4.0,
                                 gpu_time_ms=4.0, gpu_time_error="event failed",
                                 phase_wall_time_ms=phases, phase_gpu_ms=phases)
    row = counter.protocol_work[0]
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5,
                                  "_federated_protocol_work_rows": (row,),
                                  "_federated_training_step_rows": ({"physical_step": 0, "record_ordinal": 0},)},
                        protocol_id="mnist_linear")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert row["gpu_time_ms"] == 4.0 and row["gpu_time_error"] == "event failed"
    assert summary["local_training_gpu_time_ms"] is not None
    assert summary["protocol_gpu_time_ms"] is None
    assert summary["training_gpu_time_ms"] is None


@pytest.mark.parametrize("kind", ["estimate", "observe"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_estimator_event_completed_publication(tmp_path: Path, kind: str, value: float) -> None:
    def setup(recorder: UnifiedMeasurements) -> None:
        elapsed = recorder._elapsed
        end_section = recorder.end_section

        def injected(start: Any, end: Any) -> float:
            slot = recorder._step_slots[0]
            events = recorder._estimate_events if kind == "estimate" else recorder._observe_events
            target = events[slot]
            return value if start is target[0] and end is target[1] else elapsed(start, end)

        def finish(section: str, step: int, *, outcome: str) -> None:
            if section == "estimate_dormant":
                recorder.record_estimate_operation_succeeded(step)
            if section == "observe_active":
                recorder.record_observe_operation_succeeded(step)
            end_section(section, step, outcome=outcome)

        recorder._elapsed = injected
        recorder.end_section = finish

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id="mnist_linear", recorder_setup=setup)
    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    timing = summary["timing_diagnostics"]["estimator"]
    assert timing[f"{kind}_gpu_ms_count"] == 1 and timing[f"{kind}_gpu_ms_total"] is None
    other = "observe" if kind == "estimate" else "estimate"
    assert timing[f"{other}_gpu_ms_count"] == 1 and timing[f"{other}_gpu_ms_total"] is not None
    assert any(error["field"] == f"{kind}_gpu_ms" and error["observed"] == str(value)
               for error in summary["checks"]["gpu_time"]["errors"])


def _public_workload(total_coordinates: int) -> SimpleNamespace:
    """Return the public trainable-parameter surface used by measurements."""

    model = torch.nn.Linear(total_coordinates, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    return SimpleNamespace(model=model)


@pytest.mark.parametrize("boundary", ("completion", "reuse"))
@pytest.mark.parametrize("configuration", ("cat", "ordinary", "all_four"))
@pytest.mark.parametrize("damage", ("valid", "count", "fraction", "zero", "swapped"))
def test_moe_route_assignment_fraction_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, configuration: str, damage: str,
) -> None:
    """Both publication boundaries check route facts from two real writer layers."""
    from experiments import measurements

    config = {
        "cat": '[CAT]\nenabled = true\n[optimizer]\nrule = "conditional_adam"\n',
        "ordinary": '[CAT]\nenabled = false\n[control]\nkind = "baseline_torch"\n[optimizer]\nrule = "adamw"\n',
        "all_four": '[control]\nkind = "baseline_torch"\n[optimizer]\nrule = "conditional_adam"\n',
    }[configuration]
    counts = [3, 3, 3, 3] if configuration == "all_four" else [2, 2, 1, 1]
    row = {"row_id": 0, "global_step": 0, "protocol_id": "moe_wikitext2", "token_count": 3,
           "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True,
           "eligible_expert_count": 8, "routing_counts": (torch.tensor(counts), torch.tensor(counts)),
           "routing_activity": (torch.tensor([2, 2, 1, 1, 0, 3]), torch.tensor([2, 2, 1, 1, 0, 3]))}

    def corrupt(root: Path) -> None:
        path = root / "language_activity/step_activity.jsonl"
        activity = json.loads(path.read_text(encoding="utf-8"))
        summary_path = root / "language_activity/summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metric_path = root / "metrics.jsonl"
        metrics = [json.loads(line) for line in metric_path.read_text(encoding="utf-8").splitlines()]
        assert activity["expert_token_assignments"] == (24 if configuration == "all_four" else 12)
        if damage == "count":
            activity["expert_token_assignments"] += 1
        if damage in {"fraction", "zero", "swapped"}:
            fraction = {"fraction": 0.25, "zero": 0, "swapped": 0.5 if configuration == "all_four" else 1.0}[damage]
            if damage == "zero":
                activity["expert_token_assignments"] = 0
            if damage == "swapped":
                activity["expert_token_assignments"] = 12 if configuration == "all_four" else 24
            activity["active_expert_route_fraction"] = summary["active_expert_route_fraction"] = fraction
            for metric in metrics:
                if "active_expert_route_fraction" in metric:
                    metric["active_expert_route_fraction"] = fraction
        write_atomic(path, (json.dumps(activity) + "\n").encode())
        write_json_atomic(summary_path, summary)
        write_atomic(metric_path, "".join(json.dumps(item) + "\n" for item in metrics).encode())

    if boundary == "completion":
        original = measurements.write_language_activity
        def writer(root: Path, rows: Any, artifacts: Any) -> None:
            original(root, rows, artifacts)
            corrupt(root)
        monkeypatch.setattr(measurements, "write_language_activity", writer)
    _finalized_recorder(tmp_path, {}, protocol_id="moe_wikitext2", language_rows=(row,),
                        moe_discriminator=config)
    if boundary == "completion":
        status = load_ordinary_status(tmp_path)
        assert status.state == ("completed" if damage == "valid" else "failed")
        if damage != "valid":
            assert status.failure_stage == "output"
        return
    corrupt(tmp_path)
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    def verify() -> Path:
        return verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(language_activity=True))
    if damage == "valid":
        assert verify() == tmp_path
    else:
        with pytest.raises(ExistingResultError, match="human review"):
            verify()
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("boundary", ("completion", "reuse"))
@pytest.mark.parametrize("field,value", [
    ("token_count", 0), ("token_count", -1), ("token_count", True),
    ("token_count", 1.5), ("token_count", "missing"), ("token_count", 10**400),
    ("expert_token_assignments", 0), ("expert_token_assignments", -1),
    ("expert_token_assignments", True), ("expert_token_assignments", 1.5),
    ("expert_token_assignments", "missing"), ("expert_token_assignments", 10**400),
])
def test_moe_route_malformed_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, field: str, value: Any,
) -> None:
    """Invalid physical counts cannot complete or be reused."""
    from experiments import measurements

    row = {"row_id": 0, "global_step": 0, "protocol_id": "moe_wikitext2", "token_count": 3,
           "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True,
           "eligible_expert_count": 8, "routing_counts": (torch.tensor([2, 2, 1, 1]),) * 2,
           "routing_activity": (torch.tensor([2, 2, 1, 1, 0, 3]),) * 2}
    def corrupt(root: Path) -> None:
        path = root / "language_activity/step_activity.jsonl"
        activity = json.loads(path.read_text(encoding="utf-8"))
        if value == "missing":
            del activity[field]
        else:
            activity[field] = value
        write_atomic(path, (json.dumps(activity) + "\n").encode())
        if field == "token_count" and value != "missing":
            summary_path = root / "language_activity/summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary[field] = value
            write_atomic(summary_path, (json.dumps(summary) + "\n").encode())
    if boundary == "completion":
        original = measurements.write_language_activity
        def writer(root: Path, rows: Any, artifacts: Any) -> None:
            original(root, rows, artifacts)
            corrupt(root)
        monkeypatch.setattr(measurements, "write_language_activity", writer)
    _finalized_recorder(tmp_path, {}, protocol_id="moe_wikitext2", language_rows=(row,))
    if boundary == "completion":
        status = load_ordinary_status(tmp_path)
        assert status.state == "failed"
        assert status.failure_stage == "output"
        return
    corrupt(tmp_path)
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ExistingResultError, match="human review"):
        verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(language_activity=True))
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("resolved", [
    {}, {"optimizer": {"rule": "adamw"}},
    {"optimizer": {"rule": []}, "control": {"kind": "baseline_torch"}},
    {"optimizer": {"rule": "bad"}, "control": {"kind": "baseline_torch"}},
    {"optimizer": {"rule": "adamw"}, "CAT": {"enabled": "false"}},
    {"optimizer": {"rule": "adamw"}, "CAT": {"enabled": False, "extra": 1},
     "control": {"kind": "baseline_torch"}},
    {"optimizer": {"rule": "adamw"}, "CAT": {"enabled": True},
     "control": {"kind": "baseline_torch"}},
    {"optimizer": {"rule": "adamw"}, "control": {"kind": []}},
    {"optimizer": {"rule": "adamw"}, "control": {"kind": "baseline_cpp"}},
])
def test_moe_route_malformed_discriminators(tmp_path: Path, resolved: dict[str, Any]) -> None:
    """Malformed route discriminators cannot be inferred from otherwise valid evidence."""
    row = {"row_id": 0, "global_step": 0, "protocol_id": "moe_wikitext2", "token_count": 3,
           "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True,
           "eligible_expert_count": 8, "routing_counts": (torch.tensor([2, 2, 1, 1]),) * 2,
           "routing_activity": (torch.tensor([2, 2, 1, 1, 0, 3]),) * 2}
    _finalized_recorder(tmp_path, {}, protocol_id="moe_wikitext2", language_rows=(row,))
    documents = {"resolved.toml": resolved,
                 "language_activity/summary.json": json.loads((tmp_path / "language_activity/summary.json").read_text()),
                 "language_activity/step_activity.jsonl": [json.loads((tmp_path / "language_activity/step_activity.jsonl").read_text())],
                 "metrics.jsonl": [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]}
    assert outputs._language_evidence_errors(documents, "moe_wikitext2", 0) == [
        "resolved.toml has invalid MoE route identity"]


def test_final_status_uses_zero_based_confirmed_prefix(tmp_path: Path) -> None:
    """One completed step is persisted as confirmed global step zero."""

    _finalized_recorder(tmp_path, {})

    assert load_ordinary_status(tmp_path).completed_global_step == 0


@pytest.mark.parametrize("name", ["summary.json", "steps.jsonl", "metrics.jsonl"])
@pytest.mark.parametrize("route", ["completion", "reuse"])
def test_root_evidence_rejects_placeholder_records(tmp_path: Path, name: str, route: str) -> None:
    """Reject a placeholder root record on completion and existing-result reuse."""

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id="mnist_linear",
                        checkpoint_steps=(1,), real_checkpoints=True)
    write_atomic(tmp_path / name, b"{}\n")
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(sha256_file(tmp_path / "resolved.toml")),
            required_artifacts=ordinary_required_artifacts(snapshots=True), completed_global_step=0,
        )
        assert status.state == "failed"
        assert status.failure_stage == "output"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        with pytest.raises(ExistingResultError, match="human review"):
            verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity,
                required_artifacts=ordinary_required_artifacts(snapshots=True),
            )


@pytest.mark.parametrize("route", ["completion", "reuse"])
@pytest.mark.parametrize(
    "damage",
    ["summary_count", "missing_checks", "bad_check", "incomplete_error",
     "missing_step_field", "wrong_step", "duplicate_step", "wrong_metric_type",
     "missing_checkpoint", "wrong_checkpoint_prefix", "bad_summary_timing", "bad_summary_flops",
     "bad_step_sections", "bad_activity", "wrong_metric_digest", "wrong_metric_source",
     "missing_checkpoint_fact"],
)
def test_root_evidence_rejects_incomplete_confirmed_prefix(
    tmp_path: Path, route: str, damage: str,
) -> None:
    """Reject inconsistent recorder evidence on both ordinary result routes."""

    _finalized_recorder(
        tmp_path,
        {"validation_accuracy": 0.5},
        protocol_id="mnist_linear",
        checkpoint_steps=(1,),
        real_checkpoints=True,
    )
    summary_path = tmp_path / "summary.json"
    steps_path = tmp_path / "steps.jsonl"
    metrics_path = tmp_path / "metrics.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    if damage == "summary_count":
        summary["completed_training_steps"] = 2
    elif damage == "missing_checks":
        del summary["checks"]["gpu_time"]
    elif damage == "bad_check":
        summary["checks"]["gpu_time"]["state"] = "unknown"
    elif damage == "incomplete_error":
        summary["checks"]["gpu_time"] = {"state": "error", "errors": [{}]}
    elif damage == "missing_step_field":
        del steps[0]["cat_warmup_step"]
    elif damage == "wrong_step":
        steps[0]["global_step"] = 1
    elif damage == "duplicate_step":
        steps.append(dict(steps[0]))
    elif damage == "wrong_metric_type":
        next(row for row in metrics if row.get("row_type") == "checkpoint")["row_type"] = "unknown"
    elif damage == "missing_checkpoint":
        metrics = [row for row in metrics if row.get("row_type") != "checkpoint"]
    elif damage == "wrong_checkpoint_prefix":
        next(row for row in metrics if row.get("row_type") == "checkpoint")["completed_global_step"] = 2
    elif damage == "bad_summary_timing":
        summary["training_wall_time_seconds"] = "unknown"
    elif damage == "bad_summary_flops":
        summary["flops"] = {}
    elif damage == "bad_step_sections":
        steps[0]["section_gpu_ms"] = {}
    elif damage == "bad_activity":
        steps[0]["realised_active_coordinate_count"] = "unknown"
    elif damage == "wrong_metric_digest":
        next(row for row in metrics if row.get("row_type") == "checkpoint")["resolved_toml_sha256"] = "0" * 64
    elif damage == "wrong_metric_source":
        next(row for row in metrics if row.get("row_type") == "checkpoint")["source_config"] = "configs/other.toml"
    elif damage == "missing_checkpoint_fact":
        del next(row for row in metrics if row.get("row_type") == "checkpoint")[
            "cumulative_training_wall_time_seconds_at_checkpoint"
        ]
    write_json_atomic(summary_path, summary)
    write_atomic(steps_path, "".join(json.dumps(row) + "\n" for row in steps).encode())
    write_atomic(metrics_path, "".join(json.dumps(row) + "\n" for row in metrics).encode())
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(sha256_file(tmp_path / "resolved.toml")),
            required_artifacts=ordinary_required_artifacts(snapshots=True), completed_global_step=0,
        )
        assert status.state == "failed"
        assert status.failure_stage == "output"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        with pytest.raises(ExistingResultError, match="human review"):
            verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity,
                required_artifacts=ordinary_required_artifacts(snapshots=True),
            )


@pytest.mark.usefixtures("host_only_gate")
def test_terminal_quality_without_snapshot_is_not_a_checkpoint(tmp_path: Path) -> None:
    """Keep terminal live quality separate when no snapshot was saved."""

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=3, protocol_id="mnist_linear")
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]

    assert summary["final_quality"]["completed_global_step"] == 3
    assert summary["final_quality"]["validation_accuracy"] == 0.5
    assert not any(row["row_type"] == "checkpoint" for row in rows)
    assert load_ordinary_status(tmp_path).state == "completed"
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    assert verify_ordinary_reusable_or_block(
        tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
        expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(),
    ) == tmp_path


@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("damage", ("missing", "reordered", "extra"))
def test_root_evidence_rejects_changed_two_step_coverage(
        tmp_path: Path, route: str, damage: str,
        ) -> None:
    """A two-step confirmed prefix must contain exactly its ordered rows."""

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=2, protocol_id="mnist_linear")
    steps_path = tmp_path / "steps.jsonl"
    rows = [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines()]
    if damage == "missing":
        rows.pop(0)
    elif damage == "reordered":
        rows.reverse()
    else:
        rows.append({**rows[-1], "global_step": 2})
    write_atomic(steps_path, "".join(json.dumps(row) + "\n" for row in rows).encode())
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(sha256_file(tmp_path / "resolved.toml")),
            required_artifacts=ordinary_required_artifacts(),
            completed_global_step=1,
        )
        assert status.state == "failed"
        assert status.failure_stage == "output"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        with pytest.raises(ExistingResultError, match="human review"):
            verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(),
            )


def test_fresh_root_placeholder_never_writes_completed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh finalisation validates evidence before writing completed status."""

    from experiments import measurements

    original_summary_writer = measurements.write_json_atomic
    original_status_writer = outputs.write_ordinary_status
    statuses: list[str] = []

    def damage_summary(path: Path, value: Any) -> None:
        if path.name == "summary.json":
            value = {}
        original_summary_writer(path, value)

    def record_status(path: Path, status: Any) -> Any:
        statuses.append(status.state)
        return original_status_writer(path, status)

    monkeypatch.setattr(measurements, "write_json_atomic", damage_summary)
    monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id="mnist_linear")
    assert "completed" not in statuses
    assert load_ordinary_status(tmp_path).failure_stage == "output"


@pytest.mark.parametrize("route", ("completion", "reuse"))
def test_root_evidence_requires_protocol_identity(tmp_path: Path, route: str) -> None:
    """An unidentified result cannot skip protocol-specific validation."""

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5})
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(), required_artifacts=ordinary_required_artifacts(),
            completed_global_step=0,
        )
        assert status.state == "failed"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        with pytest.raises(ExistingResultError, match="human review"):
            verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(),
            )


def _federated_output_fixture(root: Path, damage: str | None = None) -> None:
    """Publish one host recorder round with two client updates and replay evidence."""
    from experiments.metrics.federated_bytes import FederatedByteCounter

    counter = FederatedByteCounter()
    for client in range(4):
        counter.record_payload(barrier=f"round0/server/client{client}", kind="server_model", payload=b"model")
    for client in range(2):
        counter.record_payload(barrier=f"round0/client{client}/step0", kind="client_metadata", payload=b"message")
    counter.record_protocol_work(round_id=0, completed_steps=2, record_ordinal=2, payload_bytes=34,
                                 replay_message_count=2, wall_time_ms=1.0, gpu_time_ms=1.0,
                                 gpu_time_error=None, phase_wall_time_ms={
                                     "replay_models": 0.25, "aggregate_models": 0.25,
                                     "observe_server": 0.25, "serialize_transfer": 0.25,
                                 }, phase_gpu_ms={})
    summary = counter.finalise()
    rows = [{"round_id": 0, "client_id": client,
             "local_step": 0 if client < 2 else None,
             "client_local_prefix": 1 if client < 2 else 0,
             "client_parameter_sha256": DIGEST, "replay_parameter_sha256": DIGEST,
             "equal": True} for client in range(4)]
    if damage != "missing":
        summary["replay_parameter_digests"] = rows[:-1] if damage == "incomplete" else rows
    workload = _public_workload(1)
    workload.federated_evidence = lambda: {
        "completed_global_step": 2, "completed_round": 0,
        "client_local_prefix": {"0": 1, "1": 1, "2": 0, "3": 0},
    }
    _finalized_recorder(root, {
        "validation_accuracy": 0.5,
        "_federated_bytes_summary": summary,
        "_federated_protocol_work_rows": summary["protocol_work"],
        "_federated_training_step_rows": [
            {"physical_step": client, "record_ordinal": client, "row_type": "training_step",
             "client_id": client, "round_id": 0, "local_step": 0, "global_step": 0}
            for client in range(2)
        ],
    }, workload=workload, steps=2, federated_bytes_required=True,
       protocol_id="federated_cifar10_resnet18")


def test_federated_rows_keep_existing_order_validation(tmp_path: Path) -> None:
    """Repeated local steps retain physical order through ordinary finalisation."""
    _federated_output_fixture(tmp_path)
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "completed"
    assert status.completed_round == 0
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["client_id"], row["local_step"]) for row in rows[:2]] == [(0, 0), (1, 0)]
    assert [row["row_type"] for row in rows[:3]] == ["training_step", "training_step", "protocol_work"]
    assert [row["row_type"] for row in rows[3:]] == ["training_step", "training_step"]


def test_federated_completion_rejects_missing_replay_digests(tmp_path: Path) -> None:
    """Missing replay evidence prevents ordinary completion."""
    _federated_output_fixture(tmp_path, "missing")
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "failed"
    assert "federated replay digest rows are missing or incomplete" in status.exception_message


def test_federated_completion_rejects_incomplete_replay_digests(tmp_path: Path) -> None:
    """A missing client replay digest prevents ordinary completion."""
    _federated_output_fixture(tmp_path, "incomplete")
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "failed"
    assert "federated replay digest rows are missing or incomplete" in status.exception_message


def test_result_path_is_notebook_owned_and_digest_addressed() -> None:
    """Result paths stay under the notebook-owned digest address."""

    path = result_path(
        "outputs/notebooks/use_cases/mnist/linear",
        source_config="configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        resolved_toml_sha256=DIGEST,
    )
    assert path.parts[:3] == ("outputs", "notebooks", "use_cases")
    assert path.name == "experiment__aaaaaaaaaaaaaaaa"


def test_result_path_distinguishes_same_stem_by_digest() -> None:
    """Same-stem TOMLs remain distinct through resolved digest prefixes."""

    first = result_path(
        "outputs/notebooks/use_cases/mnist/linear",
        source_config="configs/a/experiment.toml",
        resolved_toml_sha256="a" * 64,
    )
    second = result_path(
        "outputs/notebooks/use_cases/mnist/linear",
        source_config="configs/b/experiment.toml",
        resolved_toml_sha256="b" * 64,
    )

    assert first != second
    assert first.name.startswith("experiment__")
    assert second.name.startswith("experiment__")


def test_independent_runs_reserve_and_write_distinct_result_directories(tmp_path: Path) -> None:
    """Independent conditions cannot reserve or overwrite one result directory."""

    first = result_path(
        tmp_path / "outputs",
        source_config="configs/baseline/experiment.toml",
        resolved_toml_sha256="a" * 64,
    )
    second = result_path(
        tmp_path / "outputs",
        source_config="configs/cat/experiment.toml",
        resolved_toml_sha256="b" * 64,
    )
    reserve_result_directory(first)
    reserve_result_directory(second)
    write_atomic(first / "summary.json", b'{"condition":"baseline"}')
    write_atomic(second / "summary.json", b'{"condition":"cat"}')

    assert first != second
    assert (first / "summary.json").read_bytes() != (second / "summary.json").read_bytes()


def test_result_outputs_have_no_cross_condition_reference_fields(tmp_path: Path) -> None:
    """Ordinary result payloads contain facts for the current run only."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5}, checkpoint_steps=(1,), real_checkpoints=True)
    payloads = [
        json.loads((root / "summary.json").read_text(encoding="utf-8")),
        json.loads((root / "provenance.json").read_text(encoding="utf-8")),
    ]
    forbidden_keys = {
        "baseline_result",
        "control_result",
        "performance_denominator_result",
        "reference_result",
    }

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value))
        return set()

    assert not forbidden_keys.intersection(*(keys(payload) for payload in payloads))


def test_quality_outputs_have_no_winner_or_cross_run_comparison_gate(tmp_path: Path) -> None:
    """Quality remains a per-condition outcome without a winner decision."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5}, checkpoint_steps=(1,), real_checkpoints=True)
    payloads = [
        json.loads((root / "summary.json").read_text(encoding="utf-8")),
        json.loads((root / "provenance.json").read_text(encoding="utf-8")),
    ]

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value))
        return set()

    forbidden = {
        "winner",
        "winner_flag",
        "beats",
        "better_estimator",
        "comparison_gate",
    }
    assert not forbidden.intersection(*(keys(payload) for payload in payloads))


def test_result_outputs_have_no_question_table_plot_or_method_relationship_ids(
    tmp_path: Path,
) -> None:
    """Result payloads contain measurements without presentation or relationship IDs."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5}, protocol_id="mnist_linear")
    payloads = [
        json.loads((root / "summary.json").read_text(encoding="utf-8")),
        json.loads((root / "provenance.json").read_text(encoding="utf-8")),
    ]

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value))
        return set()

    forbidden = {
        "question_id",
        "table_id",
        "plot_id",
        "method_relationship_id",
    }
    assert not forbidden.intersection(*(keys(payload) for payload in payloads))


def test_source_identity_has_no_recursive_comparison_or_baseline_controls(
    repository_root: Path,
) -> None:
    """Production source cannot add recursive scientific comparison controls."""

    paths = [
        *(repository_root / "src" / "experiments").rglob("*.py"),
        *(repository_root / "src" / "diagnostics").rglob("*.py"),
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    forbidden = (
        "comparison_axis",
        "relation_manifest",
        "baseline_result",
        "recursive_config",
    )
    assert not [term for term in forbidden if term in source]


def test_repository_has_no_post_run_comparison_plotting_ranking_or_tuning_surface(
    repository_root: Path,
) -> None:
    """The repository exposes run facts without post-run scientific decision machinery."""

    source_root = repository_root / "src"
    source_paths = tuple(source_root.rglob("*.py"))
    package_names = {
        path.relative_to(source_root).parts[0]
        for path in source_paths
        if path.relative_to(source_root).parts
    }
    forbidden_packages = {
        "analysis",
        "comparison",
        "plotting",
        "ranking",
        "hyperparameter_search",
    }
    assert not package_names.intersection(forbidden_packages)

    source = "\n".join(path.read_text(encoding="utf-8") for path in source_paths)
    forbidden_surfaces = (
        "figure_id",
        "plot_id",
        "method_ranking",
        "across_seed",
        "hyperparameter_search",
        "automatic_hyperparameter_selection",
        "post_run_analysis",
    )
    assert not [term for term in forbidden_surfaces if term in source]


def test_repository_has_no_active_generated_python_metadata(repository_root: Path) -> None:
    """Generated bytecode and package metadata stay outside the active source tree."""

    assert not tuple((repository_root / "outputs").rglob("*.pyc"))
    assert not tuple((repository_root / "outputs").rglob("*.egg-info"))


def test_status_keeps_identity_in_provenance_and_contains_no_permission_policy(tmp_path: Path) -> None:
    """Status remains execution-only while provenance owns run identity."""
    root = tmp_path / "ordinary"
    root.mkdir()
    status = initial_ordinary_status()
    write_ordinary_status(root, status)
    write_provenance(root, _terminal_metadata().provenance)

    status_payload = json.loads((root / "status.json").read_text(encoding="utf-8"))
    provenance_payload = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert set(status_payload) == {
        "format", "state", "completed_global_step", "failure_stage",
        "failed_section", "exception_type", "exception_message",
    }
    assert status_payload["state"] == "running"
    assert provenance_payload["source_config"]
    assert provenance_payload["resolved_toml_sha256"] == DIGEST
    assert provenance_payload["execution_identity"]
    assert not any(
        key in status_payload
        for key in ("source_config", "resolved_toml_sha256", "execution_identity", "claim_permitted")
    )


def test_ordinary_resource_rows_share_one_trajectory_identity(tmp_path: Path) -> None:
    """Ordinary resource rows carry one source and resolved configuration identity."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5}, checkpoint_steps=(1,), real_checkpoints=True)
    rows = [
        json.loads(line)
        for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert rows
    assert {(row["source_config"], row["resolved_toml_sha256"]) for row in rows} == {
        (_terminal_metadata().provenance["source_config"], DIGEST)
    }
    assert {row["trajectory_kind"] for row in rows} == {"ordinary_training"}


def test_recorder_public_api_has_no_unapproved_optional_sinks() -> None:
    """Recorder extensions remain scalar or counted telemetry without extra result sinks."""

    public_methods = {
        name
        for name, method in inspect.getmembers(StepRecorder, predicate=inspect.isfunction)
        if not name.startswith("_")
    }
    forbidden_fragments = ("score", "vector_sink", "query_request", "raw_result")
    assert not any(
        fragment in name
        for name in public_methods
        for fragment in forbidden_fragments
    )


def test_direct_resource_products_keep_separate_output_namespaces(tmp_path: Path) -> None:
    """Embedding, federated and shot products remain separate from generic traffic metrics."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    paths = recorder._write_optional_resource_summaries(
        {
            "_quantum_shots_summary": {"quantum_total_shots": 8},
            "_embedding_bytes_summary": {"embedding_total_traffic_bytes": 16},
            "_federated_bytes_summary": {"federated_total_bytes": 32},
        }
    )

    assert paths == [
        "shots/summary.json",
        "embedding_bytes/summary.json",
        "federated_bytes/summary.json",
    ]
    assert (tmp_path / "shots/summary.json").is_file()
    assert (tmp_path / "embedding_bytes/summary.json").is_file()
    assert (tmp_path / "federated_bytes/summary.json").is_file()


def test_nonfederated_outputs_have_no_protocol_work_fields(tmp_path: Path) -> None:
    """Non-federated ordinary output does not gain federated protocol fields."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5})
    payloads = [
        json.loads((root / "summary.json").read_text(encoding="utf-8")),
        *(
            json.loads(line)
            for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()
        ),
        *(
            json.loads(line)
            for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ),
    ]

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value))
        return set()

    forbidden = {
        "protocol_work",
        "protocol_gpu_time_ms",
        "protocol_gpu_time_errors",
        "federated_total_bytes",
        "federated_protocol_bytes",
    }
    assert not forbidden.intersection(*(keys(payload) for payload in payloads))


@pytest.mark.parametrize("source_config", [None, "", 17])
def test_ordinary_validation_requires_provenance_source_config(tmp_path: Path, source_config: Any) -> None:
    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5}, protocol_id="mnist_linear")
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    if source_config is None:
        provenance.pop("source_config", None)
    else:
        provenance["source_config"] = source_config
    (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")

    errors = outputs._ordinary_evidence_errors(root, (), terminal=True, provenance=provenance)

    assert any("source/config identity" in error for error in errors)


def test_saved_observations_keep_units_prefix_identity_and_errors(tmp_path: Path) -> None:
    """Saved ordinary observations retain units, prefix identity, and error evidence."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5}, checkpoint_steps=(1,), real_checkpoints=True)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    metric = json.loads((root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])

    assert summary["completed_training_steps"] == 1
    assert summary["training_wall_time_seconds"] >= 0.0
    assert summary["training_gpu_time_ms"] >= 0.0
    assert summary["checks"]["quality"]["errors"] == []
    assert summary["checks"]["wall_time"]["errors"] == []
    assert metric["completed_global_step"] == 1
    assert metric["trajectory_kind"] == "ordinary_training"
    assert metric["source_config"] == _terminal_metadata().provenance["source_config"]
    assert metric["resolved_toml_sha256"] == DIGEST
    assert metric["cumulative_training_wall_time_seconds_at_checkpoint"] >= 0.0
    assert metric["cumulative_training_gpu_time_ms_at_checkpoint"] >= 0.0


def test_result_path_uses_each_toml_stem() -> None:
    """Result path names use the TOML file stem."""

    experiment = result_path(
        "outputs/notebooks/use_cases/mnist/linear",
        source_config="configs/a/experiment.toml",
        resolved_toml_sha256="a" * 64,
    )
    control = result_path(
        "outputs/notebooks/use_cases/mnist/linear",
        source_config="configs/a/control.toml",
        resolved_toml_sha256="a" * 64,
    )

    assert experiment.name == "experiment__aaaaaaaaaaaaaaaa"
    assert control.name == "control__aaaaaaaaaaaaaaaa"


def test_output_root_rejects_global_run_store(tmp_path: Path) -> None:
    """Global run stores are not notebook-owned output roots."""

    with pytest.raises(ValueError):
        validate_notebook_output_root("outputs/runs", repo_root=tmp_path)


def test_output_root_accepts_real_notebook_owner(repository_root: Path) -> None:
    """A real notebook path maps to its output root."""

    assert validate_notebook_output_root(
        "outputs/notebooks/use_cases/mnist/linear",
        repo_root=repository_root,
    ) == Path("outputs/notebooks/use_cases/mnist/linear")


def test_output_root_rejects_suffixed_paper_figures_owner(repository_root: Path) -> None:
    """Suffixed paper figure evidence roots are not notebook owners."""

    with pytest.raises(ValueError, match="existing notebook"):
        validate_notebook_output_root(
            "outputs/notebooks/analysis/paper_figures_measurement_evidence_p013_input_binding_contract_p002",
            repo_root=repository_root,
        )


def test_output_root_rejects_cli_owner(repository_root: Path) -> None:
    """CLI output roots do not silently become notebook roots."""

    with pytest.raises(ValueError, match="existing notebook"):
        validate_notebook_output_root("outputs/notebooks/cli", repo_root=repository_root)


def test_output_root_rejects_ipynb_suffix(repository_root: Path) -> None:
    """Notebook output roots omit the notebook suffix."""

    with pytest.raises(ValueError, match="omit the .ipynb"):
        validate_notebook_output_root(
            "outputs/notebooks/use_cases/mnist/linear.ipynb",
            repo_root=repository_root,
        )


def test_existing_directory_blocks_for_human_review(tmp_path: Path) -> None:
    """Existing output directories are never overwritten."""

    destination = tmp_path / "result"
    reserve_result_directory(destination)
    with pytest.raises(ExistingResultError, match="human review"):
        reserve_result_directory(destination)


def test_atomic_temporary_path_stays_short_for_long_destinations() -> None:
    """Atomic temporary paths stay short on Windows."""

    destination = Path("a" * 180) / "very_long_artifact_name_for_windows_summary.json"

    temporary = outputs._temporary_path(destination)

    assert temporary.parent == destination.parent
    assert len(temporary.name) < len(destination.name)
    assert destination.name not in temporary.name


def test_scientific_snapshot_verification_supports_long_windows_paths(tmp_path: Path) -> None:
    """Scientific snapshot verification reads files beyond the ordinary Windows limit."""

    if os.name != "nt":
        pytest.skip("Windows path semantics are required for this regression.")
    root = tmp_path / ("result_" + "x" * 150)
    snapshot = root / "snapshots" / "final_snapshot.pt"
    payload = b"snapshot"
    write_atomic(snapshot, payload)

    assert len(str(snapshot.resolve())) > 260
    assert verify_scientific_snapshot(
        snapshot,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    ) == snapshot


def test_artifact_inventory_excludes_status_and_itself(tmp_path: Path) -> None:
    """The artifact hash file does not hash itself or status."""

    root = tmp_path / "result"
    root.mkdir()
    write_json_atomic(root / "status.json", {"ignored": True})
    write_atomic(root / "resolved.toml", b"x=1\n")
    write_artifact_hashes(root, ["resolved.toml"])
    payload = json.loads((root / "artifact_hashes.json").read_text(encoding="utf-8"))
    assert [row["path"] for row in payload] == ["resolved.toml"]


def test_artifact_inventory_rejects_external_symlink(tmp_path: Path) -> None:
    """Artifact inventory must not hash bytes outside the result root."""

    root = tmp_path / "result"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = root / "linked.txt"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(outputs.ExistingResultError, match="symlink"):
        write_artifact_hashes(root, ["linked.txt"])


def test_finalized_result_has_no_retired_measurement_roots(tmp_path: Path) -> None:
    """Final output keeps measurement facts in the declared root files only."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5})

    relative_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    retired_roots = {
        "event_ring",
        "training_step_summary",
        "final_psd",
        "measurement_checks",
    }
    assert not any(Path(path).parts[0] in retired_roots for path in relative_files)
    assert not any(Path(path).stem in retired_roots for path in relative_files)


def test_finalized_provenance_has_no_derived_hash_inventory(
    tmp_path: Path,
) -> None:
    """Final provenance does not hash the derived ordinary files."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5})

    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert "artifact_hashes" not in provenance


def test_additional_artifacts_are_checked_without_ordinary_hash_inventory(tmp_path: Path) -> None:
    """Workload-supplied ordinary artifacts remain required without derived hashes."""

    root = tmp_path / "result"
    root.mkdir()
    write_atomic(root / "shots" / "resource.json", b'{"value": 1}\n')

    _finalized_recorder(
        root,
        {
            "validation_accuracy": 1.0,
            "_quantum_shots_summary": {"format_version": "cat_quantum_shots_summary_v1", "quantum_total_shots": 1},
            "_additional_artifacts": (
                "shots/resource.json",
            ),
        },
        protocol_id="quantum_vqc",
    )

    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    assert "artifact_hashes" not in provenance
    assert load_ordinary_status(root).state == "completed"
    assert not (root / "artifact_hashes.json").exists()


def test_missing_additional_artifact_fails_before_completed_status(tmp_path: Path) -> None:
    """Missing workload-supplied ordinary artifacts stop terminal completion."""

    root = tmp_path / "result"
    root.mkdir()

    with pytest.raises(FileNotFoundError, match="missing.csv"):
        _finalized_recorder(
            root,
            {
                "validation_accuracy": 1.0,
                "_additional_artifacts": ("missing.csv",),
            },
        )

    assert not (root / "status.json").exists()
    assert not (root / "artifact_hashes.json").exists()


@pytest.mark.parametrize(
    "artifact",
        (
            "",
            "../outside.csv",
            "C:/absolute.csv",
            "status.json",
            "artifact_hashes.json",
            "logs",
        "duplicate.csv",
    ),
)
def test_invalid_additional_artifact_path_fails_before_completed_status(
    tmp_path: Path,
    artifact: str,
) -> None:
    """Invalid workload-supplied ordinary artifact paths stop completion."""

    root = tmp_path / "result"
    root.mkdir()
    (root / "logs").mkdir()
    write_atomic(root / "duplicate.csv", b"first")
    terminal_metrics: dict[str, Any] = {
        "validation_accuracy": 1.0,
        "_additional_artifacts": (artifact,),
    }
    if artifact == "duplicate.csv":
        terminal_metrics["_additional_artifacts"] = ("duplicate.csv", "duplicate.csv")

    with pytest.raises((FileNotFoundError, ValueError)):
        _finalized_recorder(root, terminal_metrics)

    assert not (root / "status.json").exists()
    assert not (root / "artifact_hashes.json").exists()


def test_ordinary_required_artifacts_include_v1p8_root_contract() -> None:
    """Ordinary results use the v1.8 root file contract."""

    artifacts = ordinary_required_artifacts()

    assert artifacts == (
        "resolved.toml",
        "status.json",
        "provenance.json",
        "summary.json",
        "steps.jsonl",
        "metrics.jsonl",
    )
    assert not any(
        path.startswith(("timing/", "gpu_time/", "flop_counting/", "profiler/"))
        for path in artifacts
    )


def test_ordinary_required_artifacts_add_optional_roots_only_when_requested() -> None:
    """Optional ordinary roots appear only when requested."""

    assert "snapshot_completion.jsonl" not in ordinary_required_artifacts()
    assert "estimator_health.jsonl" not in ordinary_required_artifacts()
    assert "language_activity/" not in ordinary_required_artifacts()
    assert "snapshots/" not in ordinary_required_artifacts()
    assert "embedding_bytes/" not in ordinary_required_artifacts()
    assert "embedding_bytes/summary.json" not in ordinary_required_artifacts()
    assert "federated_bytes/" not in ordinary_required_artifacts()
    assert "federated_bytes/summary.json" not in ordinary_required_artifacts()

    artifacts = ordinary_required_artifacts(
        snapshots=True,
        language_activity=True,
        shots=True,
        embedding_bytes=True,
        federated_bytes=True,
    )

    assert "snapshots/index.json" in artifacts
    assert "language_activity/" in artifacts
    assert "snapshots/" in artifacts
    assert "shots/" in artifacts
    assert "embedding_bytes/" in artifacts
    assert "embedding_bytes/summary.json" in artifacts
    assert "federated_bytes/" in artifacts
    assert "federated_bytes/summary.json" in artifacts
    assert "verification/" not in artifacts


def test_ordinary_required_artifacts_include_protocol_byte_summary_files() -> None:
    """Protocol byte roots require their exact summary files."""

    base = ordinary_required_artifacts()
    embedding = ordinary_required_artifacts(embedding_bytes=True)
    federated = ordinary_required_artifacts(federated_bytes=True)

    assert "embedding_bytes/" not in base
    assert "embedding_bytes/summary.json" not in base
    assert "federated_bytes/" not in base
    assert "federated_bytes/summary.json" not in base
    assert "embedding_bytes/" in embedding
    assert "embedding_bytes/summary.json" in embedding
    assert "federated_bytes/" in federated
    assert "federated_bytes/summary.json" in federated


def test_ordinary_required_artifacts_has_no_measurement_product_parameter() -> None:
    """The ordinary artifact contract has no product input."""

    signature = __import__("inspect").signature(ordinary_required_artifacts)

    assert "measurement_" + "runtype" not in signature.parameters
    assert "product" not in signature.parameters


def test_ordinary_execution_identity_excludes_operational_gpu_environment(
    repository_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operational profiler configuration does not determine ordinary reuse."""

    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})
    identity = outputs.collect_ordinary_execution_identity(repo_root=repository_root)

    assert "gpu_env_sha256" not in identity


def test_source_identity_successor_excludes_unrelated_runtime_and_matches_ordinary(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """Source identity uses real tree contents without requiring runtime state."""
    source = tmp_path / "src" / "cat" / "common.py"
    source.parent.mkdir(parents=True)
    source.write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(outputs.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="revision\n"))
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})
    monkeypatch.setattr(outputs, "_prepared_native_identity", lambda root: {
        "native_binary_sha256": "binary", "native_manifest_sha256": "manifest",
        "native_build_identity_digest": "build",
    })
    ordinary = outputs.collect_ordinary_execution_identity(repo_root=tmp_path)
    assert set(ordinary) == {
        "git_commit", "git_dirty_state_digest", "python_sources_sha256", "native_sources_sha256",
        "pyproject_sha256", "uv_lock_sha256", "native_binary_sha256", "native_manifest_sha256",
        "native_build_identity_digest", "prepared_data_manifest_sha256", "gpu_runtime_context",
    }
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("source identity inspected unrelated runtime state")
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", forbidden)
    monkeypatch.setattr(outputs, "_prepared_native_identity", forbidden)
    source_identity = outputs.collect_source_identity(repo_root=tmp_path)
    assert source_identity == {name: ordinary[name] for name in (
        "git_commit", "git_dirty_state_digest", "python_sources_sha256", "native_sources_sha256"
    )}
    relative = b"src/cat/common.py"
    assert source_identity["python_sources_sha256"] == hashlib.sha256(
        len(relative).to_bytes(4, "little") + relative + hashlib.sha256(source.read_bytes()).digest()
    ).hexdigest()
    source.write_text("value = 2\n", encoding="utf-8")
    assert outputs.collect_source_identity(repo_root=tmp_path)["python_sources_sha256"] != source_identity["python_sources_sha256"]


def test_source_identity_failure_is_not_complete_provenance(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        ) -> None:
    """Git failure stays explicit and ordinary native errors remain visible."""
    def missing_git(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("git")
    monkeypatch.setattr(outputs.subprocess, "run", missing_git)
    source_identity = outputs.collect_source_identity(repo_root=tmp_path)
    assert source_identity == {
        "git_commit": None, "git_dirty_state_digest": None,
        "python_sources_sha256": None, "native_sources_sha256": None,
        "git_identity_status": "unavailable",
        "git_identity_reason": "git identity collection failed: git",
    }
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})
    with pytest.raises(outputs.ExistingResultError, match="complete execution identity is unavailable"):
        outputs.collect_ordinary_execution_identity(repo_root=tmp_path)
    def available_git(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        stdout = "commit\n" if args[1:3] == ["rev-parse", "HEAD"] else ""
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")
    monkeypatch.setattr(outputs.subprocess, "run", available_git)
    def invalid_native(root: Path) -> Any:
        raise ValueError("invalid native manifest")
    monkeypatch.setattr(outputs, "_prepared_native_identity", invalid_native)
    with pytest.raises(ValueError, match="invalid native manifest"):
        outputs.collect_ordinary_execution_identity(repo_root=tmp_path)


def test_collect_source_identity_records_git_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Git timeout is explicit evidence rather than an unqualified clean identity."""

    def timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(kwargs.get("args", args[0]), 5)

    monkeypatch.setattr(outputs.subprocess, "run", timeout)
    identity = outputs.collect_source_identity(repo_root=tmp_path)
    assert identity["git_commit"] is None
    assert identity["git_dirty_state_digest"] is None
    assert identity["git_identity_status"] == "unavailable"
    assert "timed out" in identity["git_identity_reason"]


def test_gpu_runtime_context_distinguishes_driver_cuda_from_local_toolkit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provenance keeps driver-reported CUDA separate from the local toolkit."""

    monkeypatch.setattr(
        outputs.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="RTX 5090, GPU-uuid, 580.00, 12.8, 2100, 10000, 80.0, 7\n",
            stderr="",
        ),
    )

    context = outputs._collect_gpu_runtime_context()

    assert context["driver_max_cuda_version"] == "12.8"
    assert "local_toolkit_cuda_version" in context
    assert "driver_max_cuda_version" in context
    assert context["load_status"] == "available"
    assert context["availability"] == "available"
    assert context["sampled_at_utc"].endswith("+00:00")
    assert context["clock_graphics_mhz"] == "2100"


def test_gpu_runtime_context_records_unavailable_optional_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing telemetry is explicit and cannot be mistaken for exclusive load."""

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(outputs.subprocess, "run", unavailable)

    context = outputs._collect_gpu_runtime_context()

    assert context["load_status"] == "unavailable"
    assert context["availability"] == "unavailable"
    assert context["sampled_at_utc"].endswith("+00:00")
    assert context["utilisation_percent"] is None
    assert "telemetry_error" in context


def test_ordinary_execution_identity_records_prepared_native_binary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prepared native binary and identity manifest digests enter ordinary provenance."""

    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})

    output_root = tmp_path / "temp" / "torch_extensions" / "prep_env"
    binary = output_root / "cat" / "cat_native.dll"
    manifest = binary.parent / "cat_lowrank_native.identity.json"
    write_atomic(binary, b"native-binary")
    write_atomic(
        manifest,
        json.dumps(
            {
                "binary_path": str(binary.resolve()),
                "binary_sha256": outputs.sha256_file(binary),
                "build_identity_digest": "d" * 64,
            }
        ).encode("utf-8"),
    )
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(output_root))

    identity = outputs.collect_ordinary_execution_identity(repo_root=tmp_path)

    assert identity["native_binary_sha256"] == outputs.sha256_file(binary)
    assert identity["native_manifest_sha256"] == outputs.sha256_file(manifest)
    assert identity["native_build_identity_digest"] == "d" * 64


@pytest.mark.parametrize(
    ("case", "error_type", "message"),
    [
        ("duplicate", RuntimeError, "exactly one prepared native identity manifest"),
        ("malformed", RuntimeError, "malformed prepared native identity manifest"),
        ("missing_binary", FileNotFoundError, "prepared native binary is missing"),
        ("digest_mismatch", RuntimeError, "prepared native binary digest mismatch"),
    ],
)
def test_native_manifest_identity_rejects_invalid_preparation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str,
        error_type: type[Exception], message: str,
        ) -> None:
    """Ordinary identity rejects damaged native manifests and binaries."""
    extension = tmp_path / "temp" / "torch_extensions" / "prep_env"
    binary = extension / "cat" / "cat_native.dll"
    manifest = binary.parent / "cat_lowrank_native.identity.json"
    write_atomic(binary, b"native-binary")
    payload = {
        "binary_path": str((extension / "missing.dll" if case == "missing_binary" else binary).resolve()),
        "binary_sha256": "0" * 64 if case == "digest_mismatch" else outputs.sha256_file(binary),
        "build_identity_digest": "d" * 64,
    }
    write_atomic(manifest, b"invalid" if case == "malformed" else json.dumps(payload).encode("utf-8"))
    if case == "duplicate":
        write_atomic(extension / "other" / "cat_lowrank_native.identity.json", b"{}")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extension))
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})
    with pytest.raises(error_type, match=message):
        outputs.collect_ordinary_execution_identity(repo_root=tmp_path)


def test_summary_keeps_factual_execution_checks_separate_from_measurement_checks() -> None:
    """Execution guard facts are retained as a separate summary field."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    execution_checks = {"dense_guard": {"passed": True}}

    assert recorder._execution_checks(execution_checks) == execution_checks


def test_measurement_checks_have_no_scientific_claim_permission_field() -> None:
    """Summary checks report measurement facts without authorising scientific claims."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    checks = recorder._measurement_checks(
        public_metrics={"validation_accuracy": 0.5},
        product_reasons={
            "wall_time": [],
            "gpu_time": [],
            "flops": [],
            "protocol_resources": [],
            "sparse_conformance": [],
        },
        details={
            "flops": {"flops_applicable": True},
            "protocol_resources": {"applicable": False},
            "sparse_conformance": {"applicable": False},
        },
    )

    assert set(checks) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    for check in checks.values():
        assert set(check) == {"state", "errors"}
        for error in check["errors"]:
            assert set(error) == {
                "code",
                "global_step",
                "field",
                "expected",
                "observed",
                "message",
            }


def test_measurement_checks_mark_missing_terminal_quality_as_inapplicable() -> None:
    """Generated-update diagnostics have raw truth and estimator evidence, not a quality metric."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    checks = recorder._measurement_checks(
        public_metrics={},
        product_reasons={
            "wall_time": [],
            "gpu_time": [],
            "flops": [],
            "protocol_resources": [],
            "sparse_conformance": [],
        },
        details={
            "flops": {"flops_applicable": False},
            "protocol_resources": {"applicable": False},
            "sparse_conformance": {"applicable": False},
        },
    )

    assert checks["quality"] == {"state": "not_applicable", "errors": []}


def test_output_surface_has_no_cross_result_resource_comparisons() -> None:
    source = inspect.getsource(outputs).lower()
    for token in (
        "speedup",
        "savings",
        "faster",
        "cheaper",
        "uncertainty",
        "peer_result",
        "substitute_resource",
    ):
        assert token not in source


def test_output_surface_has_no_covariance_gate_or_short_selection_history() -> None:
    source = inspect.getsource(outputs).lower()
    forbidden = (
        "covariance_qualification",
        "comparison_gate",
        "cross_method_gate",
        '"winner"',
        "[-64:]",
    )
    assert all(token not in source for token in forbidden)


def test_output_module_does_not_own_an_analysis_pipeline() -> None:
    """Per-run observations remain result data rather than an analysis pipeline."""

    source = Path("src/experiments/outputs.py").read_text(encoding="utf-8")
    assert "analysis_pipeline" not in source
    assert "comparison_gate" not in source
    assert "plot_id" not in source


def test_measurement_module_has_no_global_metric_registration_or_presentation_ids() -> None:
    """Measurement code remains ordinary imports and per-run fields."""

    source = Path("src/experiments/measurements.py").read_text(encoding="utf-8")

    assert "register_metric" not in source
    assert "metric_registry" not in source
    assert "question_id" not in source
    assert "table_id" not in source
    assert "plot_id" not in source


def test_ordinary_output_excludes_dormant_truth_scoring_and_removed_error_fields(
    tmp_path: Path,
) -> None:
    """Ordinary output contains declared quality facts without dormant-truth scores."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_flops_applicable": False,
            "_protocol_resources_applicable": False,
        },
    )

    def mapping_keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(mapping_keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(mapping_keys(item) for item in value))
        return set()

    payloads = [
        json.loads((root / "summary.json").read_text(encoding="utf-8")),
        *(
            json.loads(line)
            for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ),
    ]
    summary = payloads[0]
    assert summary["flops"]["flops_applicable"] is False
    assert summary["flops"]["training_flops"] is None
    assert summary["flops"]["physical_norm_flops"] is None
    assert summary["checks"]["resources"]["state"] == "not_applicable"
    forbidden = {
        "conditional_mse",
        "conditional_mae",
        "conditional_bias",
        "dormant_mse",
        "dormant_mae",
        "dormant_bias",
        "full_update_mse",
        "full_update_mae",
        "full_update_bias",
        "conditional_calibration",
        "conditional_error",
        "dormant_truth",
        "dormant_variance",
        "calibration",
        "held_out_on_s",
    }
    assert not forbidden.intersection(*(mapping_keys(payload) for payload in payloads))


def test_generated_diagnostic_inventory_has_no_dormant_truth_scoring_contract() -> None:
    """Generated and graph diagnostic routes do not declare removed scoring fields."""

    repository = Path(__file__).parents[2]
    source_paths = (
        "src/diagnostics/graph_scaling.py",
        "src/experiments/config.py",
        "src/experiments/workloads/movielens.py",
        "src/experiments/workloads/synthetic.py",
    )
    forbidden = (
        "conditional_mse",
        "conditional_mae",
        "conditional_bias",
        "dormant_mse",
        "dormant_mae",
        "dormant_bias",
        "full_update_mse",
        "full_update_mae",
        "full_update_bias",
    )
    for relative in source_paths:
        source = (repository / relative).read_text(encoding="utf-8")
        assert all(field not in source for field in forbidden), relative


def test_workloads_use_public_output_contract() -> None:
    """Workloads do not import the private output path or state helpers."""

    repository = Path(__file__).parents[2]
    forbidden = {"_os_path", "_path_is_file", "_state_digest"}
    for path in sorted((repository / "src" / "experiments" / "workloads").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module or not node.module.endswith("outputs"):
                continue
            assert forbidden.isdisjoint({alias.name for alias in node.names}), path


def test_heldout_dormant_truth_is_scored_after_active_only_query() -> None:
    """Held-out truth reaches scoring after the estimator receives only active values."""

    from experiments.workloads import mnist

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    tree = ast.parse(source)
    estimate_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "estimate"
    ]

    assert len(estimate_calls) == 1
    assert ast.unparse(estimate_calls[0].args[4]) == "g_D"
    assert source.index("query = truth.index_select(0, active_prefix).contiguous()") < source.index(
        "g_D[: active_prefix.numel()].copy_(query)"
    ) < source.index(
        "estimator.estimate("
    )
    assert source.index("estimator.estimate(") < source.index("truth_s = truth.index_select")
    assert source.index("truth_s = truth.index_select") < source.index("residual = predicted_s - truth_s")


def test_heldout_gamma_alignment_uses_exact_denominator_without_perfect_default() -> None:
    """Held-out gamma alignment uses the observed truth norm and returns zero when unavailable."""

    from experiments.workloads import mnist

    source = inspect.getsource(mnist.evaluate_heldout_linear_mnist)
    assert "gamma_denominator if gamma_denominator else 0.0" in source
    gamma_section = source[source.index("gamma_active ="):source.index("error_summary =")]
    assert "epsilon" not in gamma_section
    assert "= 1.0" not in gamma_section


def test_vqc_vine_uses_selected_parameter_shift_and_public_step_contract() -> None:
    """VQC vine acquisition is selected-only and public steps expose four fields."""

    from experiments.workloads import quantum

    source = inspect.getsource(quantum.vqc252_sampled_bce_and_selected_parameter_shift)
    assert "selected_parameter_shift_gradient(" in source
    assert "full_parameter_shift" not in source
    assert tuple(field.name for field in StepOutputs.__dataclass_fields__.values()) == (
        "global_step",
        "prediction",
        "loss",
        "record_slot",
    )


def test_cat_activity_report_derives_ratio_from_saved_counts_and_keeps_missing_budget_null() -> None:
    """The report boundary derives one ratio from saved integer counts without fabricating a budget."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    activity = SimpleNamespace(
        total_count=10,
        forced_count=2,
        full_active=False,
        candidate_count=8,
        requested_active_count=None,
        warmup_step=None,
        aggregate_ids_selected=None,
        host_selected_unit_count=None,
        selected_unit_mask_slot=None,
    )

    row = recorder._activity_row_from_counts(active=7, dormant=3, activity=activity)

    assert row["requested_active_count"] is None
    assert row["realised_active_coordinate_count"] == 7
    assert row["realised_selected_candidate_coordinate_count"] == 5
    assert row["functional_active_ratio"] == pytest.approx(0.7)


def test_cumulative_functional_ratio_uses_summed_coordinate_totals() -> None:
    """Use one trajectory ratio rather than an unweighted mean of step ratios."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._step_activity = {
        0: {"realised_active_coordinate_count": 1, "realised_dormant_coordinate_count": 1},
        1: {"realised_active_coordinate_count": 9, "realised_dormant_coordinate_count": 1},
    }
    recorder._step_outcomes = {0: "completed", 1: "completed"}

    assert recorder._cumulative_functional_ratio() == pytest.approx(10.0 / 12.0)


def test_cat_activity_report_keeps_condition_level_aggregate_accounting_separate() -> None:
    """Aggregate selector reductions remain explicit alongside coordinate accounting."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    activity = SimpleNamespace(
        total_count=10,
        forced_count=2,
        full_active=False,
        candidate_count=8,
        requested_active_count=5,
        warmup_step=None,
        aggregate_ids_selected=("unit_0", "unit_1"),
        host_selected_unit_count=2,
        selected_unit_mask_slot=None,
        host_whole_unit_overshoot=1,
        whole_unit_overshoot_slot=None,
        aggregate_selector_kind="random_sparse_architectural",
        unit_count=4,
        aggregate_budget_overshoot_reason="whole_final_unit",
        aggregate_minimum_constraint_applied=False,
    )

    row = recorder._activity_row_from_counts(active=7, dormant=3, activity=activity)

    assert row["realised_selected_candidate_coordinate_count"] == 5
    assert row["aggregate_count_available"] == 4
    assert row["aggregate_count_selected"] == 2
    assert row["aggregate_coordinate_cost_selected"] == 5
    assert row["aggregate_whole_unit_overshoot_count"] == 1
    assert row["aggregate_budget_overshoot_reason"] == "whole_final_unit"


def test_ordinary_cat_activity_accepts_embedding_candidate_total_with_forced_coordinates() -> None:
    """Embedding candidate totals already include forced coordinates."""

    row = {
        "realised_active_coordinate_count": 192833,
        "realised_dormant_coordinate_count": 0,
        "realised_candidate_coordinate_count": 192833,
        "realised_forced_coordinate_count": 24833,
        "realised_selected_candidate_coordinate_count": 168000,
        "functional_active_ratio": 1.0,
    }

    assert outputs._ordinary_cat_activity_errors(row) == []

    row["realised_candidate_coordinate_count"] = 217666
    assert outputs._ordinary_cat_activity_errors(row) == [
        "steps.jsonl has inconsistent CAT activity counts",
        "steps.jsonl has an inconsistent CAT activity ratio",
    ]


def test_trajectory_summary_has_no_aggregate_coordinate_denominator() -> None:
    """Aggregate protocol reductions do not create a second selected-coordinate denominator."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._step_activity = {
        0: {
            "realised_active_coordinate_count": 7,
            "realised_dormant_coordinate_count": 3,
            "realised_selected_candidate_coordinate_count": 5,
            "realised_candidate_coordinate_count": 8,
            "realised_forced_coordinate_count": 2,
            "requested_active_count": 5,
            "aggregate_count_available": 4,
            "aggregate_count_selected": 2,
            "aggregate_coordinate_cost_selected": 5,
        }
    }

    summary = recorder._trajectory_activity_summary((0,))

    assert summary["trajectory_functional_a_t"] == pytest.approx(0.7)
    assert summary["trajectory_actual_candidate_a_t"] == pytest.approx(0.625)
    assert summary["trajectory_aggregate_count_selected_mean"] == pytest.approx(2.0)
    assert summary["trajectory_aggregate_coordinate_cost_selected_mean"] == pytest.approx(5.0)
    assert "trajectory_aggregate_selected_coordinate_denominator" not in summary


def test_measurements_report_nonfinite_and_reconciliation_errors() -> None:
    """GPU row checks produce explicit errors for invalid timing facts."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._flop_measurement_errors = []
    recorder._flushed_step_rows = {
        0: {
            "global_step": 0,
            "event_slot": 0,
            "step_gpu_ms": 1.0,
            "section_gpu_ms": {
                section: (float("nan") if section == "loss" else 0.0)
                for section in CANONICAL_SECTION_IDS
            },
            "section_sum_gpu_ms": 0.0,
            "section_sum_reconciles": False,
        }
    }
    recorder._flushed_section_rows = {0: []}
    recorder._estimate_outcomes = {}
    recorder._observe_outcomes = {}

    _step_rows, _section_rows, _totals, reasons = recorder._gpu_rows((0,))

    assert reasons == ["gpu_time_not_finite", "section_sum_reconciliation_failed"]
    checks = recorder._measurement_checks(
        public_metrics={"accuracy": 1.0},
        product_reasons={
            "wall_time": ["wall_time_invalid"],
            "gpu_time": reasons,
            "flops": [],
            "protocol_resources": [],
            "sparse_conformance": [],
        },
        details={},
    )
    assert [error["code"] for error in checks["gpu_time"]["errors"]] == reasons
    assert checks["gpu_time"]["state"] == "error"
    assert checks["wall_time"]["errors"][0]["code"] == "wall_time_invalid"


def test_flop_measurement_details_are_factual_without_claim_permission_status() -> None:
    """FLOP detail fields describe measurements without granting a scientific claim."""

    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._step_outcomes = {}
    details = recorder._measurement_details(
        flops_summary={"flops_applicable": True, "training_flops": 12},
        extra_artifacts=(),
        sparse_conformance={"applicable": False},
        sparse_conformance_applicable=False,
        protocol_resources_applicable=False,
    )

    assert details["flops"] == {
        "flops_applicable": True,
        "calculated_training_flops": 12,
    }


def test_calculated_flops_use_declared_provider_not_hardware_counter_totals() -> None:
    """Keep algorithmic FLOP rows separate from hardware-counter measurements."""

    import inspect

    source = inspect.getsource(UnifiedMeasurements.record_calculated_step_flops)
    assert "step_flops_provider" in source
    assert "step_flops_provider" in source
    for forbidden in ("nvml", "ncu", "nsys", "perf_counter_ns"):
        assert forbidden not in source.lower()


def test_ncu_arithmetic_is_validation_only_and_never_a_training_multiplier() -> None:
    """Keep NCU arithmetic comparison outside ordinary training accounting."""

    from validation import ncu_launcher
    from validation import ncu_postprocess

    ordinary_source = inspect.getsource(UnifiedMeasurements._flop_summary)
    ncu_source = inspect.getsource(ncu_launcher.profile_flop_validation)
    postprocess_source = inspect.getsource(ncu_postprocess.update_case_summary_from_ncu)

    assert "reduce_calculated_flops" in ordinary_source
    assert "observed_arithmetic_repeated" not in ordinary_source
    assert "observed_to_calculated_ratio" not in ordinary_source
    assert "correction" not in ordinary_source.lower()
    assert "update_case_summary_from_ncu" in ncu_source
    assert "training_flops" not in ncu_source
    assert "training_flops" not in postprocess_source
    assert "observed_to_calculated_ratio" in postprocess_source


def test_ordinary_execution_identity_does_not_require_ncu_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary identity excludes NCU-only qualification files."""

    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})
    for relative in (
        "GPU_env/env.toml",
        "GPU_env/build_kernels.toml",
        "GPU_env/timing_machine.toml",
        "GPU_env/nsys/qualify.toml",
    ):
        write_atomic(tmp_path / relative, f"{relative}\n".encode("utf-8"))
    write_atomic(tmp_path / "pyproject.toml", b"[project]\nname='test'\n")
    write_atomic(tmp_path / "uv.lock", b"version = 1\n")

    identity = outputs.collect_ordinary_execution_identity(repo_root=tmp_path)
    assert "gpu_env_sha256" not in identity


def test_active_gpu_env_file_discovery_matches_ordinary_provenance_list(
    repository_root: Path,
) -> None:
    """Every current SPEC-active GPU_env file is discovered."""

    expected_active = set()
    assert set(outputs.discover_active_gpu_env_files(repository_root)) == expected_active


def test_ordinary_execution_identity_survives_missing_gpu_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary identity remains available without profiler configuration files."""

    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {})
    identity = outputs.collect_ordinary_execution_identity(repo_root=tmp_path)

    assert "gpu_env_sha256" not in identity


def test_initial_ordinary_status_is_execution_only() -> None:
    """Running ordinary status contains only execution state."""

    status = initial_ordinary_status(
    )

    assert status.format == "cat_status"
    assert status.state == "running"
    assert status.completed_global_step == -1


def test_generic_ordinary_status_finaliser_is_private() -> None:
    """Ordinary completion uses the complete-result contract, not a status-only API."""

    assert not hasattr(outputs, "finalize_ordinary_status")


def test_ordinary_completed_status_has_no_product_validity_fields(tmp_path: Path) -> None:
    """Terminal ordinary status stores execution completion only."""

    status = outputs._finalize_ordinary_status(
        tmp_path,
        initial_ordinary_status(),
        state="completed",
        completed_global_step=4,
    )

    assert status.completed_global_step == 4
    assert set(json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))) == {
        "format",
        "state",
        "completed_global_step",
        "failure_stage",
        "failed_section",
        "exception_type",
        "exception_message",
    }


def test_incomplete_ordinary_completed_root_fails_execution_status(tmp_path: Path) -> None:
    """Missing artefacts fail the execution status without product validity fields."""

    root = tmp_path / "result"
    root.mkdir()
    for relative in ordinary_required_artifacts():
        if relative in {"status.json", "provenance.json", "summary.json"}:
            continue
        write_atomic(root / relative, b"{}\n")
    status = outputs.finalize_ordinary_completed_result(
        root,
        metadata=_terminal_metadata(),
        required_artifacts=ordinary_required_artifacts(),
        completed_global_step=0,
    )
    payload = json.loads((root / "status.json").read_text(encoding="utf-8"))

    assert status.state == "failed"
    assert payload["state"] == "failed"


@pytest.mark.parametrize(
    ("recorder_kwargs", "byte_root"),
    (
        ({"embedding_bytes_required": True}, "embedding_bytes"),
        ({"federated_bytes_required": True}, "federated_bytes"),
    ),
)
def test_timing_recorder_marks_missing_protocol_byte_summary_incomplete(
    tmp_path: Path,
    recorder_kwargs: Mapping[str, bool],
    byte_root: str,
) -> None:
    """Fresh finalisation fails structure when protocol byte summary is absent."""

    root = tmp_path / "ordinary"
    root.mkdir()
    (root / byte_root).mkdir()
    _finalized_recorder(
        root,
        {"validation_accuracy": 0.5},
        **recorder_kwargs,
    )
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))

    assert set(status) == {
        "format",
        "state",
        "completed_global_step",
        "failure_stage",
        "failed_section",
        "exception_type",
        "exception_message",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("failure_stage", "training"),
        ("failed_section", "forward"),
        ("exception_type", "RuntimeError"),
        ("exception_message", "boom"),
    ),
)
def test_ordinary_completed_status_rejects_non_null_failure_fields(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    """Completed ordinary status has no failure detail fields."""

    status = outputs._finalize_ordinary_status(
        tmp_path,
        initial_ordinary_status(),
        state="completed",
        completed_global_step=0,
    )
    payload = outputs._ordinary_status_json(status) | {field: value}
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="completed status failure fields"):
        load_ordinary_status(tmp_path)


@pytest.mark.parametrize("state", ("failed", "interrupted"))
def test_ordinary_failed_and_interrupted_status_require_valid_failure_stage(
    tmp_path: Path,
    state: str,
) -> None:
    """Failed and interrupted ordinary status require a closed failure stage."""

    status = initial_ordinary_status(
    )
    write_ordinary_status(tmp_path, status)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    payload["state"] = state
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="failed and interrupted status require failure_stage"):
        load_ordinary_status(tmp_path)

    payload["failure_stage"] = "unknown"
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="invalid failure_stage in status.json"):
        load_ordinary_status(tmp_path)


def test_ordinary_status_rejects_invalid_failed_section(tmp_path: Path) -> None:
    """Ordinary status accepts only canonical failed sections."""

    status = initial_ordinary_status(
    )
    write_ordinary_status(tmp_path, status)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    payload["state"] = "failed"
    payload["failure_stage"] = "training"
    payload["failed_section"] = "not_a_section"
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="invalid failed_section in status.json"):
        load_ordinary_status(tmp_path)


@pytest.mark.parametrize("legacy_key", ("measurement_runtype", "measurement_valid", "reasons"))
def test_ordinary_status_rejects_legacy_root_status_fields(
    tmp_path: Path,
    legacy_key: str,
) -> None:
    """Ordinary status rejects stale root status fields."""

    status = initial_ordinary_status(
    )
    write_ordinary_status(tmp_path, status)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    payload[legacy_key] = [] if legacy_key == "reasons" else "timing"
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match=legacy_key):
        load_ordinary_status(tmp_path)


def test_ordinary_status_rejects_stale_cat_status_v1p8(tmp_path: Path) -> None:
    """Ordinary status rejects the old root status format."""

    status = initial_ordinary_status(
    )
    write_ordinary_status(tmp_path, status)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    payload["format_version"] = "cat_status_v1p8"
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="invalid status.json schema keys"):
        load_ordinary_status(tmp_path)


def test_diagnostic_status_rejects_stale_cat_diagnostic_status_v1p8(
    tmp_path: Path,
) -> None:
    """Diagnostic status rejects the old diagnostic root status format."""

    status = initial_diagnostic_status()
    write_diagnostic_status(tmp_path, status)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    payload["format_version"] = "cat_diagnostic_status_v1p8"
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="invalid status.json schema keys"):
        load_diagnostic_status(tmp_path)


def test_ordinary_status_rejects_completed_without_confirmed_step(tmp_path: Path) -> None:
    """Completed ordinary status requires a confirmed step."""

    status = initial_ordinary_status(
    )
    write_ordinary_status(tmp_path, status)
    payload = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    payload["state"] = "completed"
    (tmp_path / "status.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ExistingResultError, match="completed status requires a confirmed step"):
        load_ordinary_status(tmp_path)


def test_completed_status_validation_rejects_pending_step_state() -> None:
    """The status loader requires a confirmed non-negative step for successful output."""

    source = inspect.getsource(outputs._validate_ordinary_status_payload)
    assert 'payload["completed_global_step"] < 0' in source
    assert "completed status requires a confirmed step" in source


def test_ordinary_status_validation_fails_when_recording_schema_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status validation must not omit canonical sections after an import failure."""

    payload = outputs._ordinary_status_json(initial_ordinary_status())
    monkeypatch.setitem(sys.modules, "cat.recording", None)

    with pytest.raises(ExistingResultError, match="canonical recording sections"):
        outputs._validate_ordinary_status_payload(payload)


def test_state_digest_fails_when_tensor_dependency_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State identity must fail loudly when tensor support cannot be imported."""

    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(ExistingResultError, match="state digest requires tensor support"):
        outputs._state_digest({"value": object()})


def _write_completed_ordinary_existing_result(
    root: Path,
    *,
    digest: str,
    identity: Mapping[str, Any],
    extra_artifacts: tuple[str, ...] = (),
    state: Literal["running", "completed", "failed", "interrupted"] = "completed",
    resolved: bytes = b"resolved = true\n",
) -> None:
    """Write one ordinary result root for strict reuse tests."""

    root.mkdir()
    write_atomic(root / "resolved.toml", resolved)
    assert hashlib.sha256(resolved).hexdigest() == digest
    for relative in (*ordinary_required_artifacts(), *extra_artifacts):
        if relative in {"resolved.toml", "status.json"}:
            continue
        if relative.endswith("/"):
            (root / relative).mkdir(parents=True)
            continue
        if relative.endswith(".json"):
            write_json_atomic(root / relative, {"format_version": "test"})
        else:
            write_atomic(root / relative, b"{}\n")
    _write_ordinary_test_provenance(root, identity=identity)
    if state == "running":
        write_ordinary_status(
            root,
            initial_ordinary_status(
            ),
        )
    else:
        outputs._finalize_ordinary_status(
            root,
            initial_ordinary_status(),
            state=state,
            completed_global_step=0 if state in {"completed", "failed", "interrupted"} else None,
            failure_stage=None if state == "completed" else "training",
        )


def test_ordinary_reuse_accepts_readable_evidence_without_derived_hashes(tmp_path: Path) -> None:
    """Reuse complete ordinary evidence without hashing derived output files."""
    from experiments.config import load_and_validate_config

    root = tmp_path / "result"
    root.mkdir()
    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    _finalized_recorder(root, {}, config=config, protocol_id="mnist_linear")
    assert load_ordinary_status(root).state == "completed"
    digest = sha256_file(root / "resolved.toml")
    identity = json.loads((root / "provenance.json").read_text())["execution_identity"]
    assert not (root / "snapshots").exists()
    assert not (root / "artifact_hashes.json").exists()

    assert verify_ordinary_reusable_or_block(
                                            root,
                                            expected_digest=digest,
                                            expected_execution_identity=identity,
                                            required_artifacts=ordinary_required_artifacts(),
                                            ) == root


def test_ordinary_completion_rejects_malformed_required_json(tmp_path: Path) -> None:
    """A malformed summary cannot produce a completed ordinary result."""

    write_atomic(tmp_path / "resolved.toml", b"seed = 1\n")
    write_atomic(tmp_path / "summary.json", b"not json\n")
    write_atomic(tmp_path / "steps.jsonl", b'{"global_step": 0}\n')
    write_atomic(tmp_path / "metrics.jsonl", b'{"global_step": 0}\n')

    status = outputs.finalize_ordinary_completed_result(
                                                        tmp_path,
                                                        metadata=_terminal_metadata(),
                                                        required_artifacts=ordinary_required_artifacts(),
                                                        completed_global_step=0,
                                                        )
    assert status.state == "failed"


def test_ordinary_completion_rejects_forbidden_product_directory(tmp_path: Path) -> None:
    """An unlisted product directory prevents ordinary completion."""

    write_atomic(tmp_path / "resolved.toml", b"seed = 1\n")
    write_json_atomic(tmp_path / "summary.json", {})
    write_atomic(tmp_path / "steps.jsonl", b'{"global_step": 0}\n')
    write_atomic(tmp_path / "metrics.jsonl", b'{"global_step": 0}\n')
    (tmp_path / "profiler").mkdir()
    status = outputs.finalize_ordinary_completed_result(
                                                        tmp_path,
                                                        metadata=_terminal_metadata(),
                                                        required_artifacts=ordinary_required_artifacts(),
                                                        completed_global_step=0,
                                                        )
    assert status.state == "failed"


def test_ordinary_completion_rejects_legacy_trace_even_if_required(tmp_path: Path) -> None:
    """An explicit extra path cannot authorise the retired section trace."""

    write_atomic(tmp_path / "resolved.toml", b"seed = 1\n")
    write_json_atomic(tmp_path / "summary.json", {})
    write_atomic(tmp_path / "steps.jsonl", b'{}\n')
    write_atomic(tmp_path / "metrics.jsonl", b'{}\n')
    write_atomic(tmp_path / "section_trace.jsonl", b'{}\n')
    status = outputs.finalize_ordinary_completed_result(
        tmp_path, metadata=_terminal_metadata(),
        required_artifacts=(*ordinary_required_artifacts(), "section_trace.jsonl"), completed_global_step=0)
    assert status.state == "failed"


def test_ordinary_completion_rejects_extra_root_file_even_if_required(tmp_path: Path) -> None:
    """Explicit required paths cannot add a seventh ordinary root file."""

    write_atomic(tmp_path / "resolved.toml", b"seed = 1\n")
    write_json_atomic(tmp_path / "summary.json", {})
    write_atomic(tmp_path / "steps.jsonl", b'{}\n')
    write_atomic(tmp_path / "metrics.jsonl", b'{}\n')
    write_json_atomic(tmp_path / "extra.json", {})
    status = outputs.finalize_ordinary_completed_result(
        tmp_path, metadata=_terminal_metadata(),
        required_artifacts=(*ordinary_required_artifacts(), "extra.json"), completed_global_step=0)
    assert status.state == "failed"


@pytest.mark.parametrize("name", ["resolved.toml", "status.json", "provenance.json", "summary.json", "steps.jsonl", "metrics.jsonl"])
def test_ordinary_reuse_rejects_each_missing_root_file(tmp_path: Path, name: str) -> None:
    """Every mandatory root file is needed for completed-result reuse."""

    root = tmp_path / "result"
    root.mkdir()
    resolved = b"seed = 1\n"
    write_atomic(root / "resolved.toml", resolved)
    write_json_atomic(root / "summary.json", {})
    write_atomic(root / "steps.jsonl", b'{}\n')
    write_atomic(root / "metrics.jsonl", b'{}\n')
    write_provenance(root, {"execution_identity": {}, "resolved_toml_sha256": hashlib.sha256(resolved).hexdigest()})
    outputs._finalize_ordinary_status(root, initial_ordinary_status(), state="completed", completed_global_step=0)
    (root / name).unlink()
    with pytest.raises(ExistingResultError, match=name.replace(".", r"\.")):
        verify_ordinary_reusable_or_block(
                                            root,
                                            expected_digest=hashlib.sha256(resolved).hexdigest(),
                                            expected_execution_identity={},
                                            required_artifacts=ordinary_required_artifacts(),
                                            )


def test_ordinary_reuse_rejects_changed_provenance_resolved_digest(tmp_path: Path) -> None:
    """A changed recorded input digest blocks reuse even when resolved bytes match."""

    root = tmp_path / "result"
    _finalized_recorder(tmp_path, {}, protocol_id="quantum_vqc")
    resolved = (tmp_path / "resolved.toml").read_bytes()
    provenance = json.loads((tmp_path / "provenance.json").read_text())
    provenance["resolved_toml_sha256"] = "0" * 64
    write_json_atomic(tmp_path / "provenance.json", provenance)
    with pytest.raises(ExistingResultError, match="resolved.*digest"):
        verify_ordinary_reusable_or_block(
                                            tmp_path,
                                            expected_digest=hashlib.sha256(resolved).hexdigest(),
                                            expected_execution_identity={},
                                            required_artifacts=ordinary_required_artifacts(),
                                            )


def test_ordinary_reuse_rejects_non_object_provenance(tmp_path: Path) -> None:
    """Malformed provenance shape raises the ordinary reuse blocker."""

    root = tmp_path / "result"
    root.mkdir()
    resolved = b"seed = 1\n"
    write_atomic(root / "resolved.toml", resolved)
    write_json_atomic(root / "summary.json", {})
    write_atomic(root / "steps.jsonl", b'{}\n')
    write_atomic(root / "metrics.jsonl", b'{}\n')
    write_json_atomic(root / "provenance.json", [])
    outputs._finalize_ordinary_status(root, initial_ordinary_status(), state="completed", completed_global_step=0)
    with pytest.raises(ExistingResultError, match="provenance"):
        verify_ordinary_reusable_or_block(
                                            root,
                                            expected_digest=hashlib.sha256(resolved).hexdigest(),
                                            expected_execution_identity={},
                                            required_artifacts=ordinary_required_artifacts(),
                                            )


@pytest.mark.parametrize("path", ["../outside.json", "C:/outside.json", "\\\\server\\share\\outside.json"])
def test_ordinary_reuse_rejects_escaped_required_paths_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str,
) -> None:
    """Invalid required paths are rejected before an outside target can be opened."""

    import builtins
    root = tmp_path / "result"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    original = builtins.open

    def guarded_open(target: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(target) == outside:
            pytest.fail("outside target was read")
        return original(target, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    with pytest.raises(ExistingResultError, match="artifact"):
        verify_ordinary_reusable_or_block(root, expected_digest="0" * 64,
                                          expected_execution_identity={}, required_artifacts=(path,))


@pytest.mark.parametrize(("name", "payload"), [
    ("summary.json", b"[]\n"),
    ("steps.jsonl", b"null\n"),
    ("steps.jsonl", b""),
    ("metrics.jsonl", b"not-json\n"),
    ("metrics.jsonl", b'{"value": NaN}\n'),
])
def test_ordinary_reuse_rejects_invalid_structured_content(tmp_path: Path, name: str, payload: bytes) -> None:
    """Required structured files contain JSON objects and finite JSON values."""

    root = tmp_path / "result"
    _finalized_recorder(tmp_path, {}, protocol_id="quantum_vqc")
    resolved = (tmp_path / "resolved.toml").read_bytes()
    write_atomic(tmp_path / name, payload)
    identity = json.loads((tmp_path / "provenance.json").read_text())["execution_identity"]
    with pytest.raises(ExistingResultError, match=name.replace(".", r"\.")):
        verify_ordinary_reusable_or_block(tmp_path, expected_digest=hashlib.sha256(resolved).hexdigest(),
                                          expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts())


@pytest.mark.parametrize("mode", ["not_recorded", "not_callable", "returns_none"])
def test_absent_flop_provider_publishes_confirmed_unknown_steps(tmp_path: Path, mode: str) -> None:
    """Missing provider facts preserve completed updates with explicit unknown rows."""
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    if mode == "returns_none":
        workload.step_flops = lambda **kwargs: None
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=mode != "not_recorded", steps=2, protocol_id="mnist_linear")
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["global_step"] for row in rows] == [0, 1]
    for row in rows:
        assert row["operation_flops"] == row["operation_sections"] == {}
        assert row["section_flops"] == {name: None for name in CANONICAL_SECTION_IDS}
        assert row["step_flops"] is None
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["flops"]["state"] == "error"
    assert [error["global_step"] for error in summary["checks"]["flops"]["errors"]] == [0, 1]
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    assert verify_ordinary_reusable_or_block(root, expected_digest=sha256_file(root / "resolved.toml"),
        expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts()) == root


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_flop_evidence_reuse_checks_rows(tmp_path: Path, corrupt: bool) -> None:
    """Reuse accepts real missing evidence and rejects a contradictory step row."""
    from cat.flops import checked_int64

    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    def provider(**kwargs: Any) -> Any:
        checked_int64(-1, "example_flops")

    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=True, protocol_id="mnist_linear",
                        checkpoint_steps=(1,), real_checkpoints=True)
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    digest = sha256_file(root / "resolved.toml")
    assert outputs.load_ordinary_status(root).state == "completed"
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(snapshots=True)) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    path = root / "steps.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["step_flops"] is None
    if corrupt:
        row["step_flops"] = 0
        write_atomic(path, (json.dumps(row) + "\n").encode())
        with pytest.raises(ExistingResultError, match="FLOP"):
            verify_ordinary_reusable_or_block(root, expected_digest=digest,
                expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(snapshots=True))
    else:
        assert verify_ordinary_reusable_or_block(root, expected_digest=digest,
            expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(snapshots=True)) == root


@pytest.mark.parametrize("damage", ["missing_section", "missing_step", "owner", "negative", "summary", "checkpoint", "error_step", "missing_error"])
def test_missing_flop_reuse_rejects_contradictions(tmp_path: Path, damage: str) -> None:
    """Actual completed error evidence rejects corrupt facts at the reuse boundary."""
    from cat.flops import checked_int64

    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    def provider(**kwargs: Any) -> Any:
        checked_int64(-1, "example_flops")

    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=True, protocol_id="mnist_linear",
                        checkpoint_steps=(1,), real_checkpoints=True)
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": ordinary_required_artifacts(snapshots=True)}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    if damage in {"missing_section", "missing_step", "owner", "negative"}:
        path = root / "steps.jsonl"
        row = json.loads(path.read_text(encoding="utf-8"))
        if damage == "missing_section":
            del row["section_flops"]["forward"]
        elif damage == "missing_step":
            del row["step_flops"]
        elif damage == "owner":
            row["operation_sections"]["invented"] = "forward"
        else:
            row["section_flops"]["forward"] = -1
    elif damage == "checkpoint":
        path = root / "metrics.jsonl"
        row = json.loads(path.read_text(encoding="utf-8"))
        row["cumulative_training_flops_at_checkpoint"] = 0
    else:
        path = root / "summary.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        if damage == "summary":
            row["flops"]["training_flops"] = 0
        elif damage == "error_step":
            row["checks"]["flops"]["errors"][0]["global_step"] = 2
        else:
            row["checks"]["flops"] = {"state": "ok", "errors": []}
    payload = json.dumps(row) + ("\n" if path.suffix == ".jsonl" else "")
    write_atomic(path, payload.encode())
    with pytest.raises(ExistingResultError, match="FLOP"):
        verify_ordinary_reusable_or_block(root, **kwargs)


@pytest.mark.parametrize("field", ["training_flops", "model_training_flops", "optimizer_flops",
                                  "cat_estimator_flops", "physical_norm_flops"])
def test_reuse_rejects_inapplicable_numeric_flop_total(tmp_path: Path, field: str) -> None:
    """An inapplicable FLOP measurement cannot declare a numeric total."""
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    workload.step_flops = lambda **kwargs: None
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=True, protocol_id="mnist_linear")
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity, "required_artifacts": ordinary_required_artifacts()}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    path = root / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["flops"]["flops_applicable"] = False
    summary["flops"][field] = 123
    summary["checks"]["flops"] = {"state": "not_applicable", "errors": []}
    write_json_atomic(path, summary)
    with pytest.raises(ExistingResultError, match="FLOP"):
        verify_ordinary_reusable_or_block(root, **kwargs)


def test_existing_result_reuse_accepts_exact_completed_ordinary_flop_evidence(tmp_path: Path) -> None:
    """Completed ordinary evidence can be reused only when exact."""

    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    workload.step_flops = _one_step_flops
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                        record_flops=True, protocol_id="mnist_linear")
    digest = sha256_file(root / "resolved.toml")
    _write_ordinary_test_provenance(root, identity=identity)
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    assert verify_ordinary_reusable_or_block(
        root,
        expected_digest=digest,
        expected_execution_identity=identity,
        required_artifacts=ordinary_required_artifacts(),
    ) == root
    after = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert after == before


@pytest.mark.parametrize("protocol", ("mnist_linear", "moe_wikitext2"))
def test_existing_completed_result_with_accounting_error_is_reused_unchanged(
    tmp_path: Path, protocol: str,
) -> None:
    """Completed evidence with a factual accounting error remains reusable."""

    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    root.mkdir()
    language_rows = ()
    if protocol == "moe_wikitext2":
        language_rows = ({"row_id": 0, "global_step": 0, "protocol_id": protocol, "token_count": 3,
                          "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2,
                          "baseline": True, "eligible_expert_count": 8,
                          "routing_counts": (torch.tensor([2, 2, 1, 1]), torch.tensor([2, 2, 1, 1])),
                          "routing_activity": (torch.tensor([2, 2, 1, 1, 0, 3]),
                                               torch.tensor([2, 2, 1, 1, 0, 3]))},)
    _finalized_recorder(root, {"validation_accuracy": 0.5}, protocol_id=protocol, language_rows=language_rows)
    digest = sha256_file(root / "resolved.toml")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    summary["checks"]["gpu_time"] = {"state": "error", "errors": [{
        "code": "section_sum_reconciliation_failed", "global_step": None,
        "field": "gpu_time", "expected": None, "observed": None,
        "message": "section_sum_reconciliation_failed",
    }]}
    summary["training_gpu_time_ms"] = None
    unaffected = summary["completed_training_steps"]
    write_json_atomic(root / "summary.json", summary)
    _write_ordinary_test_provenance(root, identity=identity)
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    assert verify_ordinary_reusable_or_block(
        root,
        expected_digest=digest,
        expected_execution_identity=identity,
        required_artifacts=ordinary_required_artifacts(language_activity=bool(language_rows)),
    ) == root
    after = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert json.loads((root / "summary.json").read_text(encoding="utf-8"))["completed_training_steps"] == unaffected


def test_existing_result_with_changed_identity_blocks_without_overwrite(
    tmp_path: Path,
) -> None:
    """Changed execution identity blocks reuse and preserves the exact directory."""

    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    root.mkdir()
    from experiments.config import load_and_validate_config
    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    _finalized_recorder(root, {"validation_accuracy": 0.5}, config=config, protocol_id="mnist_linear")
    digest = sha256_file(root / "resolved.toml")
    _write_ordinary_test_provenance(root, identity=identity)
    assert verify_ordinary_reusable_or_block(root, expected_digest=digest,
        expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts()) == root
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ExistingResultError, match="execution identity mismatch fields: python_sources_sha256"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity={"python_sources_sha256": "b" * 64},
            required_artifacts=ordinary_required_artifacts(),
        )

    after = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_existing_result_reuse_rejects_stale_root_artifact_hashes_json(tmp_path: Path) -> None:
    """Ordinary reuse rejects stale root hash files."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
    )
    write_artifact_hashes(root, ["resolved.toml"])

    with pytest.raises(ExistingResultError, match="artifact_hashes.json"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )


def test_existing_result_reuse_rejects_language_activity_for_non_language_contract(
    tmp_path: Path,
) -> None:
    """Non-language ordinary reuse rejects language activity artefacts."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=("language_activity/summary.json",),
    )

    with pytest.raises(ExistingResultError, match="language_activity/summary.json"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )


def test_existing_result_reuse_accepts_language_activity_when_required(tmp_path: Path) -> None:
    """Language ordinary reuse accepts files under the required root."""

    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    root.mkdir()
    row = {"row_id": 0, "global_step": 0, "protocol_id": "transformer_wikitext2", "token_count": 3,
           "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True}
    _finalized_recorder(root, {"validation_accuracy": 0.5}, protocol_id="transformer_wikitext2",
                        language_rows=(row,))
    digest = sha256_file(root / "resolved.toml")
    _write_ordinary_test_provenance(root, identity=identity)

    assert verify_ordinary_reusable_or_block(
        root,
        expected_digest=digest,
        expected_execution_identity=identity,
        required_artifacts=ordinary_required_artifacts(language_activity=True),
    ) == root


@pytest.mark.parametrize("missing", ("summary.json", "step_activity.jsonl"))
@pytest.mark.parametrize("mode", ("completion", "reuse"))
@pytest.mark.parametrize("damage", ("missing", "malformed", "empty_or_wrong_type", "unreadable"))
def test_language_evidence_requires_both_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str, mode: str, damage: str,
) -> None:
    """Missing or malformed language evidence blocks both terminal paths."""

    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    root.mkdir()
    row = {"row_id": 0, "global_step": 0, "protocol_id": "transformer_wikitext2", "token_count": 3,
           "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True}
    _finalized_recorder(root, {"validation_accuracy": 0.5}, protocol_id="transformer_wikitext2",
                        language_rows=(row,))
    digest = sha256_file(root / "resolved.toml")
    _write_ordinary_test_provenance(root, identity=identity)
    if damage == "missing":
        (root / "language_activity" / missing).unlink()
    if damage == "malformed":
        write_atomic(root / "language_activity" / missing, b"not json\n")
    elif damage == "empty_or_wrong_type":
        write_atomic(root / "language_activity" / missing, b"[]\n" if missing.endswith(".json") else b"")
    elif damage == "unreadable":
        import builtins
        target = root / "language_activity" / missing
        write_atomic(target, b"{}\n")
        original_open = builtins.open
        def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(outputs._normal_path_text(str(path))) == target:
                raise PermissionError("language evidence unreadable")
            return original_open(path, *args, **kwargs)
        monkeypatch.setattr(builtins, "open", guarded_open)
    required = ordinary_required_artifacts(language_activity=True)
    if mode == "reuse":
        with pytest.raises(ExistingResultError, match=missing):
            verify_ordinary_reusable_or_block(root, expected_digest=digest,
                                              expected_execution_identity=identity, required_artifacts=required)
    else:
        status = outputs.finalize_ordinary_completed_result(root, metadata=_terminal_metadata(digest),
                                                           required_artifacts=required, completed_global_step=0)
        assert status.state == "failed"
        assert missing in status.exception_message


@pytest.mark.parametrize("protocol", ("transformer_wikitext2", "moe_wikitext2"))
@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("damage", ("valid", "empty_summary", "empty_row", "missing_field", "wrong_step",
                                    "duplicate_row", "wrong_count", "wrong_mean", "missing_mean"))
def test_language_evidence_rejects_incomplete_writer_records(
        tmp_path: Path, protocol: str, route: str, damage: str,
        ) -> None:
    """Both output boundaries reject incomplete language activity evidence."""

    row = {"row_id": 0, "global_step": 0, "token_count": 3,
           "protocol_id": protocol, "eligible_attention_head_count": 2,
           "eligible_ffn_block_count": 2, "baseline": True}
    if protocol == "moe_wikitext2":
        row.update(eligible_expert_count=8, routing_counts=(torch.tensor([2, 2, 1, 1]),) * 2,
                   routing_activity=(torch.tensor([2, 2, 1, 1, 0, 3]),) * 2)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id=protocol, language_rows=(row,))
    summary_path = tmp_path / "language_activity/summary.json"
    rows_path = tmp_path / "language_activity/step_activity.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    if damage == "empty_summary":
        summary = {}
    elif damage == "empty_row":
        rows[0] = {}
    elif damage == "missing_field":
        del rows[0]["token_count"]
    elif damage == "wrong_step":
        rows[0]["global_step"] = 1
    elif damage == "duplicate_row":
        rows.append(dict(rows[0]))
    elif damage == "wrong_count":
        summary["token_count"] += 1
    elif damage == "wrong_mean":
        summary["active_attention_head_fraction"] = 0.5
    elif damage == "missing_mean":
        del summary["active_attention_head_fraction"]
    write_json_atomic(summary_path, summary)
    write_atomic(rows_path, "".join(json.dumps(row) + "\n" for row in rows).encode())
    required = ordinary_required_artifacts(language_activity=True)
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(sha256_file(tmp_path / "resolved.toml")),
            required_artifacts=required,
            completed_global_step=0,
        )
        assert status.state == ("completed" if damage == "valid" else "failed")
        if damage != "valid":
            assert status.failure_stage == "output"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        if damage == "valid":
            assert verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity, required_artifacts=required,
            ) == tmp_path
        else:
            with pytest.raises(ExistingResultError, match="human review"):
                verify_ordinary_reusable_or_block(
                    tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                    expected_execution_identity=identity, required_artifacts=required,
                )


@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("damage", (
    "valid", "valid_generic", "null_block", "null_route", "null_reroute", "null_pre", "null_post",
    "missing_block", "missing_route", "missing_reroute", "missing_pre", "missing_post",
    "missing_row", "duplicate_row", "reordered_rows", "missing_field", "changed_field", "empty_fields",
))
def test_moe_activity_cross_file_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, damage: str,
) -> None:
    """Require every confirmed MoE activity fact at both publication boundaries."""
    from experiments import measurements

    fields = ("active_expert_block_fraction", "active_expert_route_fraction", "moe_reroute_fraction",
              "moe_load_cv_pre_reroute", "moe_load_cv_post_reroute")
    rows = [{"row_id": step, "global_step": step, "protocol_id": "moe_wikitext2",
             "token_count": 3, "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2,
             "baseline": False, "eligible_expert_count": 8,
             "unit_ids": tuple(f"layer:{layer}:expert:{expert}" for layer in (2, 5) for expert in range(4)),
             "selected_unit_mask": torch.tensor([1, 1, 0, 0, 1, 1, 1, 1]),
             "routing_counts": (torch.tensor([3, 3, 0, 0]), torch.tensor([2, 2, 1, 1])),
             "routing_activity": (torch.tensor([2, 2, 1, 1, 1, 3]),
                                  torch.tensor([2, 2, 1, 1, 0, 3]))} for step in range(2)]

    def corrupt(root: Path) -> None:
        activity_path = root / "language_activity/step_activity.jsonl"
        summary_path = root / "language_activity/summary.json"
        metric_path = root / "metrics.jsonl"
        activity = [json.loads(line) for line in activity_path.read_text(encoding="utf-8").splitlines()]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = [json.loads(line) for line in metric_path.read_text(encoding="utf-8").splitlines()]
        expected = (6 / 8, 12 / 24, 1 / 6, 1 / 3, 2 / 3)
        for index, (activity_row, metric_row) in enumerate(zip(activity, metrics[:2], strict=True)):
            assert activity_row["global_step"] == metric_row["global_step"] == index
            for field, value in zip(fields, expected, strict=True):
                assert activity_row[field] == pytest.approx(value)
                assert metric_row[field] == pytest.approx(value)
        field_by_damage = dict(zip(("null_block", "null_route", "null_reroute", "null_pre", "null_post"), fields))
        if damage in field_by_damage:
            field = field_by_damage[damage]
            for row in activity:
                row[field] = None
            summary[field] = None
            for row in metrics[:2]:
                row[field] = None
        elif damage.startswith("missing_") and damage in {
                "missing_block", "missing_route", "missing_reroute", "missing_pre", "missing_post"}:
            field = fields[("missing_block", "missing_route", "missing_reroute", "missing_pre", "missing_post").index(damage)]
            del activity[0][field]
            del summary[field]
        elif damage == "valid_generic":
            generic = dict(metrics[0])
            for field in fields:
                del generic[field]
            metrics.insert(1, generic)
        elif damage == "missing_row":
            metrics.pop(0)
        elif damage == "duplicate_row":
            metrics.insert(1, dict(metrics[0]))
        elif damage == "reordered_rows":
            metrics[0], metrics[1] = metrics[1], metrics[0]
        elif damage == "missing_field":
            del metrics[0][fields[0]]
        elif damage == "changed_field":
            metrics[0][fields[0]] = 0.5
        elif damage == "empty_fields":
            for field in fields:
                del metrics[0][field]
        for index, row in enumerate(metrics):
            row["metric_row_id"] = index
        write_atomic(activity_path, "".join(json.dumps(row) + "\n" for row in activity).encode())
        write_json_atomic(summary_path, summary)
        write_atomic(metric_path, "".join(json.dumps(row) + "\n" for row in metrics).encode())

    statuses: list[str] = []
    if route == "completion":
        original = measurements.write_language_activity
        original_status = outputs.write_ordinary_status
        def write_damaged(root: Path, staged: Any, artifacts: Any) -> None:
            original(root, staged, artifacts)
            corrupt(root)
        def record_status(path: Path, status: Any) -> Any:
            statuses.append(status.state)
            return original_status(path, status)
        monkeypatch.setattr(measurements, "write_language_activity", write_damaged)
        monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    _finalized_recorder(tmp_path, {}, steps=2, protocol_id="moe_wikitext2", language_rows=rows)
    if route == "completion":
        status = load_ordinary_status(tmp_path)
        assert status.state == ("completed" if damage.startswith("valid") else "failed")
        assert ("completed" in statuses) == damage.startswith("valid")
        if not damage.startswith("valid"):
            assert status.failure_stage == "output"
        return
    corrupt(tmp_path)
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    before = {path.relative_to(tmp_path).as_posix(): path.read_bytes()
              for path in tmp_path.rglob("*") if path.is_file()}
    def verify() -> Path:
        return verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(language_activity=True),
        )
    if damage.startswith("valid"):
        assert verify() == tmp_path
    else:
        with pytest.raises(ExistingResultError, match="human review"):
            verify()
    assert before == {path.relative_to(tmp_path).as_posix(): path.read_bytes()
                      for path in tmp_path.rglob("*") if path.is_file()}


@pytest.mark.parametrize("protocol", ("transformer_wikitext2", "moe_wikitext2"))
@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("damage", ("missing", "reordered", "extra"))
def test_language_evidence_requires_ordered_two_step_prefix(
    tmp_path: Path, protocol: str, route: str, damage: str,
) -> None:
    """Language rows cover the confirmed prefix in order."""

    rows = [{"row_id": step, "global_step": step, "protocol_id": protocol, "token_count": 3,
             "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2,
             "baseline": True} for step in range(2)]
    if protocol == "moe_wikitext2":
        for row in rows:
            row.update(eligible_expert_count=8, routing_counts=(torch.tensor([2, 2, 1, 1]),) * 2,
                       routing_activity=(torch.tensor([2, 2, 1, 1, 0, 3]),) * 2)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=2,
                        protocol_id=protocol, language_rows=rows)
    path = tmp_path / "language_activity/step_activity.jsonl"
    written = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if damage == "missing":
        written.pop(0)
    elif damage == "reordered":
        written.reverse()
    else:
        written.append({**written[-1], "row_id": 2, "global_step": 2})
    write_atomic(path, "".join(json.dumps(row) + "\n" for row in written).encode())
    required = ordinary_required_artifacts(language_activity=True)
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(sha256_file(tmp_path / "resolved.toml")),
            required_artifacts=required, completed_global_step=1,
        )
        assert status.state == "failed"
        assert status.failure_stage == "output"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        with pytest.raises(ExistingResultError, match="human review"):
            verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity, required_artifacts=required,
            )


@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("protocol,field,value,valid", [
    (protocol, field, value, valid)
    for protocol in ("transformer_wikitext2", "moe_wikitext2")
    for field in ("active_attention_head_fraction", "active_ffn_block_fraction")
    for value, valid in ((-0.1, False), (1.1, False), (True, False), ("bad", False), (0, True), (1, True))
] + [
    ("moe_wikitext2", field, value, valid)
    for field in ("active_expert_block_fraction", "active_expert_route_fraction", "moe_reroute_fraction")
    for value, valid in ((-0.1, False), (1.1, False), (True, False), ("bad", False),
                         (0, field != "active_expert_route_fraction"),
                         (1, field != "active_expert_route_fraction"))
] + [
    ("moe_wikitext2", field, value, valid)
    for field in ("moe_load_cv_pre_reroute", "moe_load_cv_post_reroute")
    for value, valid in ((-0.1, False), (True, False), ("bad", False), (1.5, True),
                         ("huge_row", False), ("huge_summary", False), ("huge_both", False),
                         ("nonfinite", False), ("large_mean", True))
] + [
    ("moe_wikitext2", "expert_token_assignments", value, valid)
    for value, valid in ((-1, False), (1.5, False), (True, False), ("bad", False),
                         ("missing", False), (None, False), (0, False))
] + [("transformer_wikitext2", "expert_token_assignments", 1, False),
     ("transformer_wikitext2", "expert_token_assignments", None, True)])
def test_language_activity_value_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, protocol: str,
    field: str, value: Any, valid: bool,
) -> None:
    """Both boundaries enforce factual value domains without limiting load CV to one."""
    from experiments import measurements
    from experiments.config import load_and_validate_config, serialize_resolved_toml_utf8

    steps = 2 if value == "large_mean" else 1
    rows = [{"row_id": step, "global_step": step, "protocol_id": protocol, "token_count": 3,
             "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True}
            for step in range(steps)]
    if protocol == "moe_wikitext2":
        for row in rows:
            row.update(eligible_expert_count=8, routing_counts=(torch.tensor([2, 2, 1, 1]),) * 2,
                       routing_activity=(torch.tensor([2, 2, 1, 1, 0, 3]),) * 2)

    def damage(root: Path) -> None:
        path = root / "language_activity/step_activity.jsonl"
        written = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        row_value = {"huge_row": 10**400, "huge_summary": 1.5, "huge_both": 10**400,
                     "nonfinite": float("inf"), "large_mean": 1e308}.get(value, value)
        summary_value = {"huge_row": 1.5, "huge_summary": 10**400, "huge_both": 10**400,
                         "nonfinite": float("inf"), "large_mean": 1e308}.get(value, value)
        if value == "missing":
            del written[0][field]
        else:
            for item in written:
                item[field] = row_value
        write_atomic(path, "".join(json.dumps(item) + "\n" for item in written).encode())
        if field != "expert_token_assignments":
            summary_path = root / "language_activity/summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary[field] = summary_value
            write_atomic(summary_path, (json.dumps(summary) + "\n").encode())
        if protocol == "moe_wikitext2" and field in (
                "active_expert_block_fraction", "active_expert_route_fraction", "moe_reroute_fraction",
                "moe_load_cv_pre_reroute", "moe_load_cv_post_reroute"):
            metric_path = root / "metrics.jsonl"
            metrics = [json.loads(line) for line in metric_path.read_text(encoding="utf-8").splitlines()]
            for item in metrics[:steps]:
                item[field] = row_value
            write_atomic(metric_path, "".join(json.dumps(item) + "\n" for item in metrics).encode())

    statuses: list[str] = []
    original_status = outputs.write_ordinary_status
    def record_status(path: Path, status: Any) -> Any:
        statuses.append(status.state)
        return original_status(path, status)

    if route == "completion":
        original_writer = measurements.write_language_activity
        def write_damaged(root: Path, rows: Any, artifacts: Any) -> None:
            original_writer(root, rows, artifacts)
            damage(root)
        monkeypatch.setattr(measurements, "write_language_activity", write_damaged)
        monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    resolved = (serialize_resolved_toml_utf8(load_and_validate_config(
        "configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml").raw)
        if protocol == "transformer_wikitext2" else None)
    _finalized_recorder(tmp_path, {}, steps=steps, protocol_id=protocol, language_rows=rows,
                        resolved_override=resolved)
    if route == "completion":
        assert load_ordinary_status(tmp_path).state == ("completed" if valid else "failed")
        assert ("completed" in statuses) == valid
        return
    damage(tmp_path)
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    def verify() -> Path:
        return verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(language_activity=True),
        )
    if valid:
        assert verify() == tmp_path
    else:
        with pytest.raises(ExistingResultError, match="human review"):
            verify()
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("contradiction", (False, True))
def test_checkpoint_true_reconciliation_flag_matches_recorded_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, contradiction: bool,
) -> None:
    """Reject a true reconciliation flag when the saved timings disagree."""
    from experiments import measurements

    def setup(recorder: UnifiedMeasurements) -> None:
        original = recorder._store_flushed_step

        def store(step: int) -> None:
            original(step)
            if step == 2:
                row = recorder._flushed_step_rows[step]
                row["step_gpu_ms"] = float("nan")
                row["section_sum_reconciles"] = False

        recorder._store_flushed_step = store

    def damage(root: Path) -> None:
        path = root / "steps.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        row = rows[1]
        assert row["section_sum_reconciles"] is True
        row["section_gpu_ms"][CANONICAL_SECTION_IDS[0]] += 10.0
        row["section_sum_gpu_ms"] = sum(row["section_gpu_ms"].values())
        write_atomic(path, "".join(json.dumps(item) + "\n" for item in rows).encode())
        path = root / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        checkpoint = next(item for item in rows if item["row_type"] == "checkpoint"
                          and item["completed_global_step"] == 2)
        checkpoint["cumulative_training_gpu_time_ms_at_checkpoint"] = None
        write_atomic(path, "".join(json.dumps(item) + "\n" for item in rows).encode())

    if route == "completion" and contradiction:
        original_write = measurements.UnifiedMeasurements._write_metrics

        def write_damaged(self: Any, *args: Any, **kwargs: Any) -> None:
            original_write(self, *args, **kwargs)
            damage(self.result_dir)

        monkeypatch.setattr(measurements.UnifiedMeasurements, "_write_metrics", write_damaged)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=3,
                        protocol_id="mnist_linear", checkpoint_steps=(1, 2, 3),
                        real_checkpoints=True, recorder_setup=setup)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert any(item.get("code") == "gpu_time_not_finite" and item.get("global_step") == 2
               for item in summary["checks"]["gpu_time"]["errors"])
    if route == "completion":
        assert load_ordinary_status(tmp_path).state == ("failed" if contradiction else "completed")
        return
    assert load_ordinary_status(tmp_path).state == "completed"
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    kwargs = {"expected_digest": sha256_file(tmp_path / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": ordinary_required_artifacts(snapshots=True)}
    assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    if contradiction:
        damage(tmp_path)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if contradiction:
        with pytest.raises(ExistingResultError):
            verify_ordinary_reusable_or_block(tmp_path, **kwargs)
    else:
        assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes()
                      for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("kind", ("negative_step", "negative_section", "reconciliation"))
@pytest.mark.parametrize("damage", ("valid", "missing", "step", "field", "code", "observed"))
def test_checkpoint_gpu_prefix_factual_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, kind: str, damage: str,
) -> None:
    """Require each invalid GPU prefix fact at completion and unchanged reuse."""
    from experiments import measurements

    section = CANONICAL_SECTION_IDS[0]
    code = "section_sum_reconciliation_failed" if kind == "reconciliation" else "gpu_time_negative"
    field = ("section_sum_gpu_ms" if kind == "reconciliation" else "step_gpu_ms"
             if kind == "negative_step" else f"section_gpu_ms.{section}")

    def setup(recorder: UnifiedMeasurements) -> None:
        original = recorder._store_flushed_step

        def store(step: int) -> None:
            original(step)
            row = recorder._flushed_step_rows[step]
            if step == 1:
                if kind == "negative_step":
                    row["step_gpu_ms"] = -1.0
                elif kind == "negative_section":
                    row["section_gpu_ms"][section] = -1.0
                else:
                    row["step_gpu_ms"] += 10.0
                row["section_sum_gpu_ms"] = sum(row["section_gpu_ms"].values())
                row["section_sum_reconciles"] = False
            elif step == 2:
                row["step_gpu_ms"] = float("nan")
                row["section_sum_reconciles"] = False

        recorder._store_flushed_step = store

    def corrupt(summary: dict[str, Any]) -> None:
        errors = summary["checks"]["gpu_time"]["errors"]
        matches = [item for item in errors if item.get("code") == code
                   and item.get("global_step") == 1 and item.get("field") == field]
        if damage == "valid":
            return
        if matches:
            error = matches[0]
            if damage == "missing":
                errors.remove(error)
            elif damage == "step":
                error["global_step"] = 2
            elif damage == "field":
                error["field"] = "unrelated_gpu_ms"
            elif damage == "code":
                error["code"] = "unrelated_gpu_error"
            else:
                error["observed"] = "incorrect"

    if route == "completion" and damage != "valid":
        original_write = measurements.write_json_atomic

        def write_damaged(path: Path, value: Any) -> None:
            if path.name == "summary.json":
                corrupt(value)
            original_write(path, value)

        monkeypatch.setattr(measurements, "write_json_atomic", write_damaged)

    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=3,
                        protocol_id="mnist_linear", checkpoint_steps=(1, 2, 3),
                        real_checkpoints=True, recorder_setup=setup)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    errors = summary["checks"]["gpu_time"]["errors"]
    assert any(item.get("code") == "gpu_time_not_finite" and item.get("global_step") == 2
               for item in errors)
    checkpoints = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints = [row for row in checkpoints if row["row_type"] == "checkpoint"]
    assert checkpoints[0]["cumulative_training_gpu_time_ms_at_checkpoint"] is not None
    assert all(row["cumulative_training_gpu_time_ms_at_checkpoint"] is None for row in checkpoints[1:])
    if damage == "valid":
        assert any(item.get("code") == code and item.get("global_step") == 1
                   and item.get("field") == field for item in errors)
    if route == "completion":
        assert load_ordinary_status(tmp_path).state == ("completed" if damage == "valid" else "failed")
        return
    assert load_ordinary_status(tmp_path).state == "completed"
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    kwargs = {"expected_digest": sha256_file(tmp_path / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": ordinary_required_artifacts(snapshots=True)}
    assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    corrupt(summary)
    write_json_atomic(tmp_path / "summary.json", summary)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if damage == "valid":
        assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    else:
        with pytest.raises(ExistingResultError):
            verify_ordinary_reusable_or_block(tmp_path, **kwargs)
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes()
                      for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("field", ("cumulative_training_gpu_time_ms_at_checkpoint",
                                   "cumulative_functional_a_t_at_checkpoint"))
@pytest.mark.parametrize("position", (0, 1))
@pytest.mark.parametrize("damage_kind", ("wrong", "null", "nonfinite", "invalid_late"))
def test_checkpoint_prefix_gpu_activity_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, field: str, position: int,
    damage_kind: str,
) -> None:
    """Reject a forged checkpoint resource while preserving real snapshot evidence."""
    from experiments import measurements

    def damage(root: Path) -> None:
        """Change one checkpoint while retaining the earlier prefix."""
        path = root / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        checkpoint = [row for row in rows if row["row_type"] == "checkpoint"][position]
        checkpoint[field] = (None if damage_kind == "null" else float("nan") if damage_kind == "nonfinite"
                             else 0.5 if field == "cumulative_functional_a_t_at_checkpoint" else 999.0)
        write_atomic(path, "".join(json.dumps(row) + "\n" for row in rows).encode())

    def setup(recorder: UnifiedMeasurements) -> None:
        if damage_kind != "invalid_late":
            return
        original = recorder._store_flushed_step

        def store(step: int) -> None:
            original(step)
            if step == 1:
                recorder._flushed_step_rows[step]["step_gpu_ms"] = float("nan")
                recorder._flushed_step_rows[step]["section_sum_reconciles"] = False

        recorder._store_flushed_step = store

    if route == "completion" and damage_kind != "invalid_late":
        original = measurements.UnifiedMeasurements._write_metrics

        def write_damaged(self: Any, *args: Any, **kwargs: Any) -> None:
            """Change the saved row before the actual completion verifier runs."""
            original(self, *args, **kwargs)
            damage(self.result_dir)

        monkeypatch.setattr(measurements.UnifiedMeasurements, "_write_metrics", write_damaged)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, steps=3,
                        protocol_id="mnist_linear", checkpoint_steps=(1, 2, 3), real_checkpoints=True,
                        recorder_setup=setup)
    probe = UnifiedMeasurements(tmp_path, event_capacity=3, workload=_public_workload(1),
                                event_factory=_HostEvent, synchronizer=lambda: None, elapsed_ms=_elapsed_ms)
    probe._step_activity = {
        0: {"realised_active_coordinate_count": 1, "realised_dormant_coordinate_count": 0},
        1: {"realised_active_coordinate_count": 0, "realised_dormant_coordinate_count": 3},
        2: {"realised_active_coordinate_count": None, "realised_dormant_coordinate_count": None},
    }
    assert probe._cumulative_functional_ratio([0, 1]) == 0.25
    assert probe._cumulative_functional_ratio([0, 1, 2]) is None
    probe._step_activity[0] = {"realised_active_coordinate_count": 0, "realised_dormant_coordinate_count": 0}
    assert probe._cumulative_functional_ratio([0]) is None
    if damage_kind == "invalid_late":
        checkpoints = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        checkpoints = [row for row in checkpoints if row["row_type"] == "checkpoint"]
        assert checkpoints[0]["cumulative_training_gpu_time_ms_at_checkpoint"] is not None
        assert all(row["cumulative_training_gpu_time_ms_at_checkpoint"] is None for row in checkpoints[1:])
        summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        error = {"code": "gpu_time_not_finite", "global_step": 1, "field": "step_gpu_ms",
                 "expected": "finite nonnegative duration", "observed": "nan",
                 "message": "nonfinite GPU duration"}
        assert error in summary["checks"]["gpu_time"]["errors"]
        assert load_ordinary_status(tmp_path).state == "completed"
        if route == "completion":
            return
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        kwargs = {"expected_digest": sha256_file(tmp_path / "resolved.toml"),
                  "expected_execution_identity": identity,
                  "required_artifacts": ordinary_required_artifacts(snapshots=True)}
        assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
        errors = summary["checks"]["gpu_time"]["errors"]
        if field == "cumulative_training_gpu_time_ms_at_checkpoint":
            errors.remove(error)
        else:
            errors[errors.index(error)] = {**error, "global_step": 2 if position == 0 else 0}
        write_json_atomic(tmp_path / "summary.json", summary)
        before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        with pytest.raises(ExistingResultError):
            verify_ordinary_reusable_or_block(tmp_path, **kwargs)
        assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes()
                          for p in tmp_path.rglob("*") if p.is_file()}
        return
    if route == "completion":
        assert load_ordinary_status(tmp_path).state == "failed"
        return
    assert load_ordinary_status(tmp_path).state == "completed"
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    kwargs = {"expected_digest": sha256_file(tmp_path / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": ordinary_required_artifacts(snapshots=True)}
    assert verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    damage(tmp_path)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ExistingResultError, match="human review"):
        verify_ordinary_reusable_or_block(tmp_path, **kwargs)
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes()
                      for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.usefixtures("host_only_gate")
@pytest.mark.parametrize("route", ("completion", "reuse"))
@pytest.mark.parametrize("damage", ("valid", "valid_no_saved", "swapped", "duplicate", "missing_id",
                                    "duplicate_id", "wrong_step", "wrong_path", "wrong_digest", "missing_file",
                                    "missing_metric", "missing_all_metrics", "duplicate_index"))
def test_checkpoint_evidence_order_and_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, damage: str,
) -> None:
    """Saved checkpoints stay ordered and distinct, including a saved final prefix."""
    from experiments import measurements

    def alter(root: Path) -> None:
        path = root / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        checkpoints = [i for i, row in enumerate(rows) if row["row_type"] == "checkpoint"]
        if damage == "swapped":
            first, second = checkpoints[:2]
            rows[first], rows[second] = rows[second], rows[first]
        elif damage == "duplicate":
            rows.insert(checkpoints[1], dict(rows[checkpoints[0]]))
        elif damage == "missing_metric":
            del rows[checkpoints[0]]
        elif damage == "missing_all_metrics":
            rows = [row for row in rows if row["row_type"] != "checkpoint"]
        elif damage == "duplicate_index":
            index_path = root / "snapshots/index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            index["snapshots"].append(dict(index["snapshots"][0]))
            write_json_atomic(index_path, index)
        elif damage == "missing_id":
            del rows[checkpoints[0]]["checkpoint_id"]
        elif damage == "duplicate_id":
            rows[checkpoints[1]]["checkpoint_id"] = rows[checkpoints[0]]["checkpoint_id"]
        elif damage == "wrong_step":
            rows[checkpoints[0]]["completed_global_step"] = 2
        elif damage == "wrong_path":
            rows[checkpoints[0]]["path"] = "snapshots/other.pt"
        elif damage == "wrong_digest":
            rows[checkpoints[0]]["sha256"] = "0" * 64
        elif damage == "missing_file":
            index_path = root / "snapshots/index.json"
            index = json.loads(index_path.read_text(encoding="utf-8"))
            index["snapshots"][0]["path"] = "snapshots/missing.pt"
            rows[checkpoints[0]]["path"] = "snapshots/missing.pt"
            write_json_atomic(index_path, index)
        for index, row in enumerate(rows):
            row["metric_row_id"] = index
        write_atomic(path, "".join(json.dumps(row) + "\n" for row in rows).encode())

    statuses: list[str] = []
    if route == "completion":
        original_writer = measurements.UnifiedMeasurements._write_metrics
        original_status = outputs.write_ordinary_status
        def write_damaged(self: Any, *args: Any, **kwargs: Any) -> None:
            original_writer(self, *args, **kwargs)
            alter(self.result_dir)
        def record_status(path: Path, status: Any) -> Any:
            statuses.append(status.state)
            return original_status(path, status)
        monkeypatch.setattr(measurements.UnifiedMeasurements, "_write_metrics", write_damaged)
        monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    checkpoint_steps = () if damage == "valid_no_saved" else (1, 2, 3)
    _finalized_recorder(tmp_path, {}, steps=3, protocol_id="mnist_linear", checkpoint_steps=checkpoint_steps,
                        real_checkpoints=True)
    valid = damage in {"valid", "valid_no_saved"}
    if route == "completion":
        assert load_ordinary_status(tmp_path).state == ("completed" if valid else "failed")
        assert ("completed" in statuses) == valid
        return
    identity = {"test": "ordinary_outputs"}
    _write_ordinary_test_provenance(tmp_path, identity=identity)
    def verify() -> Path:
        return verify_ordinary_reusable_or_block(
            tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
            expected_execution_identity=identity, required_artifacts=ordinary_required_artifacts(snapshots=bool(checkpoint_steps)),
        )
    assert verify() == tmp_path
    alter(tmp_path)
    before = {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if valid:
        assert verify() == tmp_path
    else:
        with pytest.raises(ExistingResultError, match="human review"):
            verify()
    assert before == {p.relative_to(tmp_path).as_posix(): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("protocol", ("transformer_wikitext2", "moe_wikitext2"))
def test_fresh_language_placeholder_never_writes_completed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protocol: str,
) -> None:
    """Reject a damaged language summary before the terminal status is written."""

    from experiments import measurements

    original_writer = measurements.write_language_activity
    original_status_writer = outputs.write_ordinary_status
    statuses: list[str] = []

    def damage_summary(root: Path, rows: Any, artifacts: Any) -> None:
        original_writer(root, rows, artifacts)
        write_json_atomic(root / "language_activity/summary.json", {})

    def record_status(path: Path, status: Any) -> Any:
        statuses.append(status.state)
        return original_status_writer(path, status)

    row = {"row_id": 0, "global_step": 0, "protocol_id": protocol, "token_count": 3,
           "eligible_attention_head_count": 2, "eligible_ffn_block_count": 2, "baseline": True}
    if protocol == "moe_wikitext2":
        row.update(eligible_expert_count=8, routing_counts=(torch.tensor([2, 2, 1, 1]),) * 2,
                   routing_activity=(torch.tensor([2, 2, 1, 1, 0, 3]),) * 2)
    monkeypatch.setattr(measurements, "write_language_activity", damage_summary)
    monkeypatch.setattr(outputs, "write_ordinary_status", record_status)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id=protocol, language_rows=(row,))
    assert "completed" not in statuses
    assert load_ordinary_status(tmp_path).failure_stage == "output"


@pytest.mark.parametrize("protocol", ("transformer_wikitext2", "moe_wikitext2"))
@pytest.mark.parametrize("route", ("completion", "reuse"))
def test_language_evidence_rejects_wrong_protocol_applicability(
    tmp_path: Path, protocol: str, route: str,
) -> None:
    """MoE routing facts are applicable only to the MoE protocol."""

    row = {"row_id": 0, "global_step": 0, "token_count": 3,
           "protocol_id": protocol, "eligible_attention_head_count": 2,
           "eligible_ffn_block_count": 2, "baseline": True}
    if protocol == "moe_wikitext2":
        row.update(eligible_expert_count=8, routing_counts=(torch.tensor([2, 2, 1, 1]),) * 2,
                   routing_activity=(torch.tensor([2, 2, 1, 1, 0, 3]),) * 2)
    _finalized_recorder(tmp_path, {"validation_accuracy": 0.5}, protocol_id=protocol, language_rows=(row,))
    rows_path = tmp_path / "language_activity/step_activity.jsonl"
    summary_path = tmp_path / "language_activity/summary.json"
    activity = json.loads(rows_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    wrong = None if protocol == "moe_wikitext2" else 0.5
    activity["active_expert_route_fraction"] = wrong
    summary["active_expert_route_fraction"] = wrong
    write_atomic(rows_path, (json.dumps(activity) + "\n").encode())
    write_json_atomic(summary_path, summary)
    required = ordinary_required_artifacts(language_activity=True)
    if route == "completion":
        status = outputs.finalize_ordinary_completed_result(
            tmp_path, metadata=_terminal_metadata(sha256_file(tmp_path / "resolved.toml")),
            required_artifacts=required, completed_global_step=0,
        )
        assert status.state == "failed"
    else:
        identity = {"test": "ordinary_outputs"}
        _write_ordinary_test_provenance(tmp_path, identity=identity)
        with pytest.raises(ExistingResultError, match="human review"):
            verify_ordinary_reusable_or_block(
                tmp_path, expected_digest=sha256_file(tmp_path / "resolved.toml"),
                expected_execution_identity=identity, required_artifacts=required,
            )


def test_existing_result_reuse_accepts_quantum_shots_when_required(tmp_path: Path) -> None:
    """Quantum ordinary reuse accepts files under the required shot root."""

    _finalized_recorder(tmp_path, {}, protocol_id="quantum_vqc")
    resolved = (tmp_path / "resolved.toml").read_bytes()
    digest = hashlib.sha256(resolved).hexdigest()
    identity = {"test": "ordinary_outputs"}
    root = tmp_path
    shot_files = ("shots/summary.json",)
    write_json_atomic(root / shot_files[0], {"format_version": "test"})
    provenance = json.loads((root / "provenance.json").read_text())
    provenance["execution_identity"] = identity
    write_json_atomic(root / "provenance.json", provenance)

    assert verify_ordinary_reusable_or_block(
        root,
        expected_digest=digest,
        expected_execution_identity=identity,
        required_artifacts=(*ordinary_required_artifacts(shots=True), *shot_files),
    ) == root


@pytest.mark.parametrize(
    ("required_artifacts", "byte_root", "summary"),
    (
        (
            ordinary_required_artifacts(embedding_bytes=True),
            "embedding_bytes",
            "embedding_bytes/summary.json",
        ),
        (
            ordinary_required_artifacts(federated_bytes=True),
            "federated_bytes",
            "federated_bytes/summary.json",
        ),
    ),
)
def test_existing_result_reuse_rejects_missing_protocol_byte_summary(
    tmp_path: Path,
    required_artifacts: tuple[str, ...],
    byte_root: str,
    summary: str,
) -> None:
    """Reuse rejects protocol byte roots without summary evidence."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=(f"{byte_root}/",),
    )

    with pytest.raises(ExistingResultError, match=summary):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=required_artifacts,
        )


def test_existing_result_reuse_rejects_shots_for_non_quantum_contract(
    tmp_path: Path,
) -> None:
    """Non-quantum ordinary reuse rejects shot artefacts."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=("shots/summary.json",),
    )

    with pytest.raises(ExistingResultError, match="shots/summary.json"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )


def test_snapshot_directory_required_artifacts_are_readable(tmp_path: Path) -> None:
    """Required snapshot roots remain readable without a derived hash inventory."""
    from experiments.config import load_and_validate_config

    root = tmp_path / "result"
    root.mkdir()
    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    _finalized_recorder(root, {}, config=config, protocol_id="mnist_linear")
    assert load_ordinary_status(root).state == "completed"
    digest = sha256_file(root / "resolved.toml")
    identity = json.loads((root / "provenance.json").read_text())["execution_identity"]
    (root / "snapshots").mkdir()
    write_atomic(root / "snapshots" / "epoch_001.pt", b"weights")
    write_json_atomic(root / "snapshots" / "index.json", {"format_version": "test"})
    assert not (root / "artifact_hashes.json").exists()

    assert verify_ordinary_reusable_or_block(
        root,
        expected_digest=digest,
        expected_execution_identity=identity,
        required_artifacts=ordinary_required_artifacts(snapshots=True),
    ) == root


def test_snapshot_required_artifacts_are_verified(tmp_path: Path) -> None:
    """Snapshot reuse requires completion rows, snapshot root, and index."""
    from experiments.config import load_and_validate_config

    root = tmp_path / "result"
    root.mkdir()
    config = load_and_validate_config("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    _finalized_recorder(root, {}, config=config, protocol_id="mnist_linear")
    assert load_ordinary_status(root).state == "completed"
    digest = sha256_file(root / "resolved.toml")
    identity = json.loads((root / "provenance.json").read_text())["execution_identity"]
    (root / "snapshots").mkdir()
    write_atomic(root / "snapshots" / "epoch_001.pt", b"weights")

    assert "snapshots/index.json" in ordinary_required_artifacts(snapshots=True)
    with pytest.raises(ExistingResultError, match="snapshots/index.json"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(snapshots=True),
        )

    write_json_atomic(root / "snapshots" / "index.json", {"format_version": "test"})

    assert verify_ordinary_reusable_or_block(
        root,
        expected_digest=digest,
        expected_execution_identity=identity,
        required_artifacts=ordinary_required_artifacts(snapshots=True),
    ) == root


def test_snapshot_required_directory_cannot_be_a_file(tmp_path: Path) -> None:
    """Required snapshot roots must be directories."""

    root = tmp_path / "result"
    root.mkdir()
    write_atomic(root / "snapshots", b"not a directory")

    with pytest.raises(FileNotFoundError, match="snapshots/"):
        write_artifact_hashes(root, ["snapshots/"])


def test_existing_result_reuse_rejects_unlisted_root_file(tmp_path: Path) -> None:
    """Generic ordinary reuse rejects root files outside its explicit contract."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=("surprise.csv",),
    )

    with pytest.raises(ExistingResultError, match="out-of-contract ordinary artifact"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )


def test_existing_result_reuse_rejects_root_input_bindings(tmp_path: Path) -> None:
    """Ordinary reuse rejects the old root input binding ledger."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=("input_bindings.json",),
    )

    with pytest.raises(ExistingResultError, match="input_bindings.json"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )


def test_existing_result_reuse_rejects_root_kernel_coverage(tmp_path: Path) -> None:
    """Ordinary reuse rejects root kernel coverage evidence."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=("kernel_coverage.json",),
    )

    with pytest.raises(ExistingResultError, match="kernel_coverage.json"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )


def test_existing_result_reuse_rejects_verification_root_even_when_required(
    tmp_path: Path,
) -> None:
    """Ordinary reuse rejects a verification directory outside the protocol contract."""

    digest = hashlib.sha256(b"resolved = true\n").hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    kernel_path = "verification/kernel_coverage.json"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        extra_artifacts=(kernel_path,),
    )

    with pytest.raises(ExistingResultError, match="verification"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=(*ordinary_required_artifacts(), kernel_path),
        )


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("digest", "human review"),
        ("corrupt_json", "malformed"),
        ("failed", "human review"),
        ("running", "human review"),
    ],
)
def test_stale_existing_result_is_rejected_without_overwrite(
    tmp_path: Path,
    mutation: str,
    match: str,
) -> None:
    """Stale ordinary evidence is rejected without changing files."""

    resolved = b'[use_case]\nprotocol_id = "quantum_vqc"\n'
    digest = hashlib.sha256(resolved).hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    root = tmp_path / "result"
    state = "completed"
    if mutation == "failed":
        state = "failed"
    elif mutation == "running":
        state = "running"
    _write_completed_ordinary_existing_result(
        root,
        digest=digest,
        identity=identity,
        state=state,
        resolved=resolved,
    )
    expected_digest = "0" * 64 if mutation == "digest" else digest
    if mutation == "corrupt_json":
        (root / "provenance.json").write_text("{", encoding="utf-8")
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(ExistingResultError, match=match):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=expected_digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
        )
    after = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_recorder_writes_non_applicable_flops_without_numeric_claim(tmp_path: Path) -> None:
    """Non-FLOP protocols mark FLOPs not applicable and emit no numeric total."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_flops_applicable": False,
        },
    )
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]
    steps = [
        json.loads(line)
        for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert summary["flops"]["flops_applicable"] is False
    assert summary["flops"]["training_flops"] is None
    assert summary["flops"]["model_training_flops"] is None
    assert summary["flops"]["optimizer_flops"] is None
    assert summary["flops"]["cat_estimator_flops"] is None
    assert "valid" not in summary["flops"]
    assert "step_flops" not in steps[0]
    assert checks["flops"]["state"] == "not_applicable"
    assert checks["flops"]["errors"] == []


def test_non_applicable_flops_do_not_borrow_other_resource_totals(tmp_path: Path) -> None:
    """An inapplicable FLOP product keeps every numeric FLOP field null."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5, "_flops_applicable": False})
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))

    flops = summary["flops"]
    assert flops["flops_applicable"] is False
    assert all(flops[field] is None for field in (
        "training_flops",
        "model_training_flops",
        "optimizer_flops",
        "cat_estimator_flops",
    ))
    assert "valid" not in flops


def test_recorder_omits_reduced_flop_steps_from_summary(tmp_path: Path) -> None:
    """Summary keeps terminal FLOP facts and leaves step rows in steps.jsonl."""

    root = tmp_path / "ordinary"
    root.mkdir()
    workload = SimpleNamespace(
        **_public_workload(1).__dict__,
        step_flops=_one_step_flops,
    )
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
        },
        workload=workload,
        record_flops=True,
    )
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    steps = [
        json.loads(line)
        for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert summary["flops"]["training_flops"] == len(CANONICAL_SECTION_IDS)
    assert "valid" not in summary["flops"]
    assert "steps" not in summary["flops"]
    assert sum(steps[0]["operation_flops"].values()) == len(CANONICAL_SECTION_IDS)
    assert set(steps[0]["operation_sections"].values()) == set(CANONICAL_SECTION_IDS)
    assert steps[0]["step_flops"] == len(CANONICAL_SECTION_IDS)
    assert steps[0]["model_training_flops"] == 4
    assert steps[0]["optimizer_flops"] == 2
    assert steps[0]["cat_estimator_flops"] == 2


def test_recorder_writes_summary_trajectory_flop_decomposition_totals(
    tmp_path: Path,
) -> None:
    """Summary writes checked trajectory totals for the FLOP decomposition."""

    root = tmp_path / "ordinary"
    root.mkdir()
    rows, total = _two_step_summary_flop_rows()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_calculated_flop_rows": rows,
            "_applicable_flop_sections": CANONICAL_SECTION_IDS,
            "_training_flops": total,
        },
        steps=2,
    )
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))

    assert summary["flops"]["training_flops"] == 91
    assert summary["flops"]["model_training_flops"] == 52
    assert summary["flops"]["optimizer_flops"] == 21
    assert summary["flops"]["cat_estimator_flops"] == 18


def test_finalised_applicable_flops_summary_has_no_product_validity(tmp_path: Path) -> None:
    """Applicable FLOP summaries omit retired product validity fields."""

    root = tmp_path / "ordinary"
    root.mkdir()
    workload = SimpleNamespace(
        **_public_workload(1).__dict__,
        step_flops=_one_step_flops,
    )
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
        },
        workload=workload,
        record_flops=True,
    )
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert summary["flops"]["flops_applicable"] is True
    assert summary["flops"]["training_flops"] == len(CANONICAL_SECTION_IDS)
    assert summary["flops"]["model_training_flops"] == 4
    assert summary["flops"]["optimizer_flops"] == 2
    assert summary["flops"]["cat_estimator_flops"] == 2
    assert "valid" not in summary["flops"]
    assert "gpu_measurement_penalty" not in summary
    assert set(checks) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    assert checks["flops"]["state"] == "ok"
    assert checks["flops"]["errors"] == []


@pytest.mark.parametrize(
    ("case", "field", "observed"),
    [
        ("section_missing_forward", "section_flops.forward", "missing"),
        ("section_missing_apply", "section_flops.apply_update", "missing"),
        ("section_negative", "section_flops.forward", -1),
        ("section_bool", "section_flops.forward", True),
        ("section_overflow", "section_flops.forward", 2**63),
        ("section_nonfinite", "section_flops.forward", "nan"),
        ("section_mismatch", "section_flops.forward", 2),
        ("step_string", "step_flops", "bad"),
        ("step_negative", "step_flops", -1),
        ("step_bool", "step_flops", True),
        ("step_overflow", "step_flops", 2**63),
        ("step_nonfinite", "step_flops", "inf"),
        ("step_mismatch", "step_flops", 11),
        ("provider_none", "step_flops", None),
    ],
)
def test_provider_ingestion_partial_flop_evidence(
    tmp_path: Path, case: str, field: str, observed: Any,
) -> None:
    """Publish and reuse independent facts across a malformed provider step."""
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = (*_ordinary_required_artifacts_for_config(config), "snapshots/", "snapshots/index.json")
    assert set(required) == {"resolved.toml", "status.json", "provenance.json", "summary.json", "steps.jsonl", "metrics.jsonl",
                             "snapshots/", "snapshots/index.json"}
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)

    def provider(**kwargs: Any) -> StepFlops | None:
        """Return complete rows around one malformed real provider result."""
        row = _one_step_flops(**kwargs)
        if kwargs["step"] != 1:
            return row
        if case == "provider_none":
            return None
        sections = dict(row.section_flops)
        step_total: Any = row.step_flops
        if case == "section_missing_forward":
            del sections["forward"]
        elif case == "section_missing_apply":
            del sections["apply_update"]
        elif case.startswith("section_"):
            sections["forward"] = float("nan") if case == "section_nonfinite" else observed
        else:
            step_total = float("inf") if case == "step_nonfinite" else observed
        malformed = object.__new__(StepFlops)
        object.__setattr__(malformed, "operation_flops", row.operation_flops)
        object.__setattr__(malformed, "operation_sections", row.operation_sections)
        object.__setattr__(malformed, "section_flops", sections)
        object.__setattr__(malformed, "step_flops", step_total)
        object.__setattr__(malformed, "physical_norm_flops", 0)
        return malformed

    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5},
                        workload=workload, record_flops=True, config=config,
                        steps=3, protocol_id="mnist_linear", checkpoint_steps=(1, 2))
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["global_step"] for row in rows] == [0, 1, 2]
    assert [row["step_flops"] for row in rows] == [10, None, 10]
    assert rows[0]["section_flops"] == rows[2]["section_flops"] == {section: 1 for section in CANONICAL_SECTION_IDS}
    if case != "provider_none":
        assert rows[1]["operation_flops"] == {f"test_{section}": 1 for section in CANONICAL_SECTION_IDS}
        assert rows[1]["operation_sections"] == {f"test_{section}": section for section in CANONICAL_SECTION_IDS}
        expected_categories = {"model_training_flops": 4, "optimizer_flops": 2, "cat_estimator_flops": 2}
        if field == "section_flops.forward":
            expected_categories["model_training_flops"] = None
        elif field == "section_flops.apply_update":
            expected_categories["optimizer_flops"] = None
        for name, value in expected_categories.items():
            assert rows[1][name] == value
            assert summary["flops"][name] == (None if value is None else value * 3)
        assert summary["flops"]["physical_norm_flops"] == 0
    assert rows[1]["physical_norm_flops"] == (None if case == "provider_none" else 0)
    assert summary["flops"]["training_flops"] is None
    assert [row["cumulative_training_flops_at_checkpoint"] for row in metrics
            if row["row_type"] == "checkpoint"] == [10, None]
    assert summary["final_quality"]["validation_accuracy"] == 0.5
    assert summary["final_quality"]["completed_global_step"] == 3
    for name in ("quality", "wall_time", "gpu_time", "memory"):
        assert summary["checks"][name]["state"] == "ok"
    assert summary["checks"]["resources"] == {"state": "not_applicable", "errors": []}
    assert not (root / "embedding_bytes").exists()
    errors = summary["checks"]["flops"]["errors"]
    assert any(error["field"] == field and error["global_step"] == 1 and error["observed"] == observed
               for error in errors)
    if case.startswith("section_"):
        affected = field.split(".")[1]
        assert rows[1]["section_flops"][affected] is None
        for section in CANONICAL_SECTION_IDS:
            if section != affected:
                assert rows[1]["section_flops"][section] == 1
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(
        root, expected_digest=sha256_file(root / "resolved.toml"),
        expected_execution_identity=identity, required_artifacts=required,
    ) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    if case == "section_missing_forward":
        for damage in ("code", "field", "step", "delete", "duplicate", "section", "category",
                       "step_total", "summary", "prefix"):
            damaged = tmp_path / damage
            import shutil
            shutil.copytree(root, damaged)
            if damage in {"code", "field", "step", "delete", "duplicate", "summary"}:
                path = damaged / "summary.json"
                document = json.loads(path.read_text(encoding="utf-8"))
                recorded = document["checks"]["flops"]["errors"]
                target = next(error for error in recorded if error["field"] == field)
                if damage == "code":
                    target["code"] = "invented"
                elif damage == "field":
                    target["field"] = "section_flops.loss"
                elif damage == "step":
                    target["global_step"] = 0
                elif damage == "delete":
                    recorded.remove(target)
                elif damage == "duplicate":
                    recorded.append(dict(target))
                else:
                    document["flops"]["training_flops"] = 30
                write_json_atomic(path, document)
            else:
                path = damaged / ("metrics.jsonl" if damage == "prefix" else "steps.jsonl")
                documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                if damage == "prefix":
                    next(row for row in documents if row.get("completed_global_step") == 2)[
                        "cumulative_training_flops_at_checkpoint"] = 20
                elif damage == "section":
                    documents[1]["section_flops"]["forward"] = 1
                elif damage == "category":
                    documents[1]["model_training_flops"] = 4
                else:
                    documents[1]["step_flops"] = 10
                write_atomic(path, ("\n".join(json.dumps(row) for row in documents) + "\n").encode())
            with pytest.raises(ExistingResultError, match="FLOP"):
                verify_ordinary_reusable_or_block(
                    damaged, expected_digest=sha256_file(damaged / "resolved.toml"),
                    expected_execution_identity=identity, required_artifacts=required,
                )
        assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_flop_reduction_failure_invalidates_only_flops(tmp_path: Path) -> None:
    """Invalid calculated FLOP reduction completes with only FLOPs invalid."""
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = _ordinary_required_artifacts_for_config(config)
    assert set(required) == {"resolved.toml", "status.json", "provenance.json", "summary.json", "steps.jsonl", "metrics.jsonl"}

    root = tmp_path / "ordinary"
    root.mkdir()
    workload = SimpleNamespace(
        **_public_workload(1).__dict__,
        step_flops=_section_mismatch_flops,
    )
    _finalized_recorder(
        root,
        {"validation_accuracy": 0.5},
        workload=workload,
        record_flops=True,
        protocol_id="mnist_linear",
        config=config,
    )
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    metrics = [
        json.loads(line)
        for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert status["state"] == "completed"
    assert checks["quality"]["state"] == "ok"
    assert checks["wall_time"]["state"] == "ok"
    assert checks["gpu_time"]["state"] == "ok"
    assert checks["memory"]["state"] == "ok"
    assert checks["resources"] == {"state": "not_applicable", "errors": []}
    assert not (root / "embedding_bytes").exists()
    assert checks["flops"]["state"] == "error"
    assert len(checks["flops"]["errors"]) == 1
    error = checks["flops"]["errors"][0]
    assert set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
    assert (error["code"], error["global_step"], error["field"], error["expected"], error["observed"]) == (
        "declared_step_flops_mismatch", 0, "step_flops", 10, 11,
    )
    assert error["message"]
    assert summary["flops"]["flops_applicable"] is True
    assert summary["flops"]["training_flops"] is None
    row = json.loads((root / "steps.jsonl").read_text(encoding="utf-8"))
    assert row["section_flops"] == {section: 1 for section in CANONICAL_SECTION_IDS}
    assert row["operation_flops"] == {f"test_{section}": 1 for section in CANONICAL_SECTION_IDS}
    assert row["operation_sections"] == {f"test_{section}": section for section in CANONICAL_SECTION_IDS}
    assert row["step_flops"] is None
    for name, value in (("model_training_flops", 4), ("optimizer_flops", 2),
                        ("cat_estimator_flops", 2), ("physical_norm_flops", 0)):
        assert row[name] == value
        assert summary["flops"][name] == value
    assert summary["final_quality"]["validation_accuracy"] == 0.5
    assert summary["final_quality"]["completed_global_step"] == 1


@pytest.mark.parametrize("case", ["valid", "extra_zero", "extra_nonzero", "extra_string", "extra_negative",
                                  "extra_bool", "extra_nonfinite", "extra_overflow", "extra_mismatch",
                                  "extra_missing_invalid", "extra_sum_overflow"])
def test_provider_noncanonical_extra_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Retain independent provider errors and check completed result reuse."""
    import shutil
    from experiments import measurements
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = (*_ordinary_required_artifacts_for_config(config), "snapshots/", "snapshots/index.json")
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    real_reducer = measurements.reduce_calculated_flops
    calls: list[int] = []

    def reducer(*args: Any, **kwargs: Any) -> Any:
        """Observe a real reducer call without replacing its calculation."""
        calls.append(1)
        return real_reducer(*args, **kwargs)

    monkeypatch.setattr(measurements, "reduce_calculated_flops", reducer)

    def provider(**kwargs: Any) -> StepFlops:
        """Supply an extra section in the middle of an otherwise valid trajectory."""
        row = _one_step_flops(**kwargs)
        if kwargs["step"] != 1 or case == "valid":
            return row
        sections = dict(row.section_flops)
        operations = dict(row.operation_flops)
        sections["extra"] = 0 if case == "extra_zero" else 7
        declared: Any = {"extra_string": "bad", "extra_negative": -1, "extra_bool": True,
                         "extra_nonfinite": float("inf"), "extra_overflow": 2**63,
                         "extra_mismatch": 11, "extra_missing_invalid": -1}.get(case, 10)
        if case == "extra_missing_invalid":
            del sections["forward"]
        elif case == "extra_sum_overflow":
            operations["test_forward"] = sections["forward"] = 2**63 - 1
            declared = -1
        malformed = object.__new__(StepFlops)
        object.__setattr__(malformed, "operation_flops", operations)
        object.__setattr__(malformed, "operation_sections", row.operation_sections)
        object.__setattr__(malformed, "section_flops", sections)
        object.__setattr__(malformed, "step_flops", declared)
        object.__setattr__(malformed, "physical_norm_flops", 0)
        return malformed

    workload.step_flops = provider
    recorder = _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload, record_flops=True,
                                   config=config, protocol_id="mnist_linear", steps=3, checkpoint_steps=(1, 2))
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["training_flops"] for row in recorder._calculated_flop_rows] == ([10, 20, 30] if case == "valid" else [10, None, None])
    assert all("training_flops" not in row for row in rows)
    assert rows[2]["step_flops"] == 10
    assert summary["checks"]["resources"] == {"state": "not_applicable", "errors": []}
    for name in ("quality", "wall_time", "gpu_time", "memory"):
        assert summary["checks"][name]["state"] == "ok"
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity, "required_artifacts": required}
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    if case == "valid":
        assert calls and summary["flops"]["training_flops"] == 30
        return
    assert set(rows[1]["section_flops"]) == set(CANONICAL_SECTION_IDS)
    assert rows[1]["step_flops"] is None and summary["flops"]["training_flops"] is None
    assert [row["cumulative_training_flops_at_checkpoint"] for row in metrics
            if row["row_type"] == "checkpoint"] == [10, None]
    errors = summary["checks"]["flops"]["errors"]
    extra = next(error for error in errors if error["code"] == "noncanonical_section_flops")
    assert (extra["global_step"], extra["field"], extra["expected"], extra["observed"]) == (
        1, "section_flops.extra", "canonical section ID", 0 if case == "extra_zero" else 7)
    assert all(set(error) == {"code", "global_step", "field", "expected", "observed", "message"} for error in errors)
    codes = {error["code"] for error in errors}
    if case in {"extra_zero", "extra_nonzero"}:
        assert "noncanonical_section_step_flops" in codes
    elif case == "extra_mismatch":
        assert "declared_step_flops_mismatch" in codes
    elif case == "extra_sum_overflow":
        assert {"section_sum_overflow", "invalid_declared_step_flops"} <= codes
    elif case == "extra_missing_invalid":
        assert {"missing_section_flops", "unknown_section_flops", "invalid_declared_step_flops"} <= codes
    else:
        assert "invalid_declared_step_flops" in codes
    declared_observations = {"extra_string": "bad", "extra_negative": -1, "extra_bool": True,
                             "extra_nonfinite": "inf", "extra_overflow": 2**63,
                             "extra_mismatch": 11, "extra_missing_invalid": -1, "extra_sum_overflow": -1}
    if case in declared_observations:
        code = "declared_step_flops_mismatch" if case == "extra_mismatch" else "invalid_declared_step_flops"
        error = next(error for error in errors if error["code"] == code)
        assert error["observed"] == declared_observations[case]
        assert error["field"] == "step_flops" and error["global_step"] == 1
    if case not in {"extra_missing_invalid", "extra_sum_overflow"}:
        assert rows[1]["model_training_flops"] == 4
        assert summary["flops"]["optimizer_flops"] == 6
    assert rows[1]["physical_norm_flops"] == 0 and summary["flops"]["physical_norm_flops"] == 0
    if case not in {"extra_zero", "extra_missing_invalid"}:
        return
    for damage in ("code", "field", "step", "duplicate", "observation", "section", "step_total", "category",
                   "prefix", "delete_extra", "delete_marker", "rename_extra", "change_extra"):
        if case == "extra_missing_invalid" and damage not in {"delete_extra", "rename_extra", "change_extra"}:
            continue
        damaged = tmp_path / damage
        shutil.copytree(root, damaged)
        if damage in {"section", "step_total", "category", "prefix"}:
            path = damaged / ("metrics.jsonl" if damage == "prefix" else "steps.jsonl")
            documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if damage == "prefix":
                documents[1]["cumulative_training_flops_at_checkpoint"] = 20
            elif damage == "section":
                documents[1]["section_flops"]["extra"] = 0
            elif damage == "step_total":
                documents[1]["step_flops"] = 10
            else:
                documents[1]["optimizer_flops"] = 9
            write_atomic(path, ("\n".join(json.dumps(item) for item in documents) + "\n").encode())
        else:
            path = damaged / "summary.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            recorded = document["checks"]["flops"]["errors"]
            target = next(error for error in recorded if error["code"] == "noncanonical_section_flops")
            if damage == "code": target["code"] = "invented"
            elif damage == "field": target["field"] = "section_flops.forward"
            elif damage == "step": target["global_step"] = 0
            elif damage == "duplicate": recorded.append(dict(target))
            elif damage == "observation": target["observed"] = {"bad": 1}
            elif damage == "delete_extra": recorded.remove(target)
            elif damage == "delete_marker":
                recorded.remove(next(error for error in recorded if error["code"] == "noncanonical_section_step_flops"))
            elif damage == "rename_extra": target["field"] = "section_flops.another"
            elif damage == "change_extra": target["observed"] = 42
            write_json_atomic(path, document)
        reusable = damage in {"rename_extra", "change_extra"} or (case == "extra_missing_invalid" and damage == "delete_extra")
        if reusable:
            assert verify_ordinary_reusable_or_block(damaged, **kwargs) == damaged
        else:
            with pytest.raises(ExistingResultError, match="FLOP"):
                verify_ordinary_reusable_or_block(damaged, **kwargs)


def test_scoped_lowrank_partial_reuse(tmp_path: Path) -> None:
    """Publish section-specific LowRank errors and reject inconsistent reuse evidence."""
    import copy
    import shutil
    from cat.flops import build_partial_step_flops
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    def provider(**kwargs: Any) -> Any:
        """Return independent facts with four unavailable components."""
        return build_partial_step_flops(operation_flops={"known_loss": 41},
            operation_sections={"known_loss": "loss"},
            complete_sections=tuple(section for section in CANONICAL_SECTION_IDS
                                    if section not in {"forward", "exact_values", "estimate_dormant", "observe_active"}),
            missing_components=(("vision_parameter_closure_forward", "forward", "forward unavailable"),
                ("vision_parameter_closure_exact_values", "exact_values", "exact unavailable"),
                ("section_flops.estimate_dormant", "estimate_dormant", "query sentinel"),
                ("section_flops.observe_active", "observe_active", "observe sentinel")), physical_norm_flops=0)
    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload, record_flops=True,
                        config=config, protocol_id="mnist_linear", steps=1, checkpoint_steps=(1,))
    assert outputs.load_ordinary_status(root).state == "completed"
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity,
              "required_artifacts": (*_ordinary_required_artifacts_for_config(config),
                                     "snapshots/", "snapshots/index.json")}
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    errors = summary["checks"]["flops"]["errors"]
    expected = [{"code": "missing_lowrank_flop_facts", "global_step": 0,
        "field": f"section_flops.{section}", "expected": "complete LowRank FLOP facts",
        "observed": None, "message": reason} for section, reason in
        (("estimate_dormant", "query sentinel"), ("observe_active", "observe sentinel"))]
    assert all(error in errors for error in expected)
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    distinct = tmp_path / "distinct"
    shutil.copytree(root, distinct)
    document = copy.deepcopy(summary)
    document["checks"]["flops"]["errors"].append({
        "code": "missing_flop_component", "global_step": 0, "field": "independent_component",
        "expected": "complete FLOP component", "observed": None,
        "message": "estimate_dormant: independent reason"})
    write_json_atomic(distinct / "summary.json", document)
    assert verify_ordinary_reusable_or_block(distinct, **kwargs) == distinct
    one_error = tmp_path / "one_error"
    shutil.copytree(root, one_error)
    document = copy.deepcopy(summary)
    document["checks"]["flops"]["errors"].remove(expected[1])
    write_json_atomic(one_error / "summary.json", document)
    path = one_error / "steps.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["section_flops"]["observe_active"] = 0
    write_atomic(path, ("\n".join(json.dumps(row) for row in rows) + "\n").encode())
    assert verify_ordinary_reusable_or_block(one_error, **kwargs) == one_error
    item = next(error for error in document["checks"]["flops"]["errors"] if error == expected[0])
    item["field"] = "section_flops.observe_active"
    write_json_atomic(one_error / "summary.json", document)
    with pytest.raises(ExistingResultError, match="FLOP"):
        verify_ordinary_reusable_or_block(one_error, **kwargs)
    for damage in ("remove", "duplicate", "field", "step", "expected", "observed", "message",
                   "absent_message", "duplicate_cause_first", "duplicate_cause_last", "section",
                   "owner", "step_total", "checkpoint", "summary", "whole_provider"):
        damaged = tmp_path / damage
        shutil.copytree(root, damaged)
        document = copy.deepcopy(summary)
        saved = document["checks"]["flops"]["errors"]
        item = next(error for error in saved if error == expected[0])
        if damage == "remove": saved.remove(item)
        elif damage == "duplicate": saved.append(dict(item))
        elif damage == "field": item["field"] = "section_flops.forward"
        elif damage == "step": item["global_step"] = 99
        elif damage == "expected": item["expected"] = "wrong"
        elif damage == "observed": item["observed"] = 1
        elif damage == "message": item["message"] = ""
        elif damage == "absent_message": del item["message"]
        elif damage in {"duplicate_cause_first", "duplicate_cause_last"}:
            duplicate = {"code": "missing_flop_component", "global_step": 0,
                         "field": item["field"], "expected": "complete FLOP component",
                         "observed": None, "message": "estimate_dormant: query sentinel"}
            if damage == "duplicate_cause_first": saved.insert(0, duplicate)
            else: saved.append(duplicate)
        elif damage == "summary": document["flops"]["training_flops"] = 1
        elif damage == "whole_provider":
            saved.append({"code": "missing_lowrank_flop_facts", "global_step": 0,
                          "field": "step_flops", "expected": "complete FLOP facts",
                          "observed": None, "message": "whole provider sentinel"})
        else:
            path = damaged / ("metrics.jsonl" if damage == "checkpoint" else "steps.jsonl")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            if damage == "section": rows[0]["section_flops"]["estimate_dormant"] = 1
            elif damage == "owner": rows[0]["operation_sections"]["known_loss"] = "forward"
            elif damage == "step_total": rows[0]["step_flops"] = 1
            else:
                checkpoint = next(row for row in rows if row["row_type"] == "checkpoint")
                checkpoint["cumulative_training_flops_at_checkpoint"] = 1
            write_atomic(path, ("\n".join(json.dumps(row) for row in rows) + "\n").encode())
        write_json_atomic(damaged / "summary.json", document)
        with pytest.raises(ExistingResultError, match="FLOP"):
            verify_ordinary_reusable_or_block(damaged, **kwargs)


@pytest.mark.parametrize("case", ["missing", "lowrank", "temporal", "numeric", "partial", "section",
                                  "declared", "mixed_extra", "category_overflow", "prefix_overflow", "generic_reduction"])
def test_provider_error_family_reuse_consistency(tmp_path: Path, case: str) -> None:
    """Reuse accepts actual error families and rejects contradictions in saved facts."""
    import shutil
    from cat.flops import LowRankFlopFactError, TemporalFlopFactError, build_partial_step_flops, checked_int64
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = (*_ordinary_required_artifacts_for_config(config), "snapshots/", "snapshots/index.json")
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)
    if case == "generic_reduction":
        row = _one_step_flops(step=0, examples=1, runtime=None, selection=None, estimate=None)
        private_row = {"global_step": 0, "operation_flops": row.operation_flops,
                       "operation_sections": row.operation_sections,
                       "section_flops": {**row.section_flops, "forward": 2},
                       "step_flops": row.step_flops, "physical_norm_flops": 0}
        _finalized_recorder(root, {"validation_accuracy": 0.5, "_calculated_flop_rows": [private_row],
                                  "_applicable_flop_sections": CANONICAL_SECTION_IDS, "_training_flops": 10},
                            workload=workload, config=config, protocol_id="mnist_linear")
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        assert outputs.load_ordinary_status(root).state == "failed"
        assert summary["checks"]["flops"]["errors"] == [{"code": "calculated_flop_reduction_failed",
            "global_step": None, "field": "flops", "expected": None, "observed": None,
            "message": "calculated_flop_reduction_failed"}]
        return

    def provider(**kwargs: Any) -> Any:
        """Produce actual checked or incomplete facts for one confirmed step."""
        row = _one_step_flops(**kwargs)
        step = kwargs["step"]
        if case == "prefix_overflow" and step == 0:
            operations = {f"test_{name}": 0 for name in CANONICAL_SECTION_IDS}
            sections = {name: 0 for name in CANONICAL_SECTION_IDS}
            operations["test_forward"] = sections["forward"] = 2**63 - 1
            return StepFlops(operations, row.operation_sections, sections, 2**63 - 1, 0)
        if step != 1:
            return row
        if case == "missing":
            return None
        if case == "lowrank":
            raise LowRankFlopFactError("missing lowrank")
        if case == "temporal":
            raise TemporalFlopFactError("missing temporal")
        if case == "numeric":
            checked_int64(-1, "section_flops.forward")
        if case == "partial":
            return build_partial_step_flops(operation_flops={"known": 1}, operation_sections={"known": "loss"},
                complete_sections=tuple(name for name in CANONICAL_SECTION_IDS if name != "forward"),
                missing_components=(("component", "forward", "unavailable"),), physical_norm_flops=0)
        sections = dict(row.section_flops)
        operations = dict(row.operation_flops)
        declared = row.step_flops
        if case in {"section", "mixed_extra"}:
            del sections["forward"]
        if case == "mixed_extra":
            sections["extra"] = 7
            declared = -1
        elif case == "declared":
            declared = 11
        elif case == "category_overflow":
            operations["test_forward"] = sections["forward"] = 2**63 - 1
        if case in {"section", "mixed_extra", "declared", "category_overflow"}:
            malformed = object.__new__(StepFlops)
            object.__setattr__(malformed, "operation_flops", operations)
            object.__setattr__(malformed, "operation_sections", row.operation_sections)
            object.__setattr__(malformed, "section_flops", sections)
            object.__setattr__(malformed, "step_flops", declared)
            object.__setattr__(malformed, "physical_norm_flops", 0)
            return malformed
        return StepFlops(operations, row.operation_sections, sections, declared, 0)

    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload, record_flops=True,
                        config=config, protocol_id="mnist_linear", steps=3, checkpoint_steps=(1, 2))
    assert outputs.load_ordinary_status(root).state == "completed"
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity, "required_artifacts": required}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    errors = summary["checks"]["flops"]["errors"]
    target_code = {"missing": "missing_flop_evidence", "lowrank": "missing_lowrank_flop_facts",
                   "temporal": "missing_temporal_flop_facts", "numeric": "invalid_provider_flop_count",
                   "partial": "missing_flop_component", "section": "missing_section_flops",
                   "declared": "declared_step_flops_mismatch", "mixed_extra": "noncanonical_section_flops",
                   "category_overflow": "invalid_flop_count", "prefix_overflow": "invalid_flop_count"}[case]
    target = next(error for error in errors if error["code"] == target_code)
    if case == "numeric":
        assert target["field"] == "section_flops.forward" and target["observed"] == -1
    for damage in ("code", "recognised_code", "step", "field", "expected", "observed", "duplicate"):
        damaged = tmp_path / damage
        shutil.copytree(root, damaged)
        path = damaged / "summary.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        recorded = document["checks"]["flops"]["errors"]
        item = next(error for error in recorded if error == target)
        if damage == "code": item["code"] = "invented"
        elif damage == "recognised_code": item["code"] = "missing_flop_evidence"
        elif damage == "step": item["global_step"] = 8
        elif damage == "field": item["field"] = ""
        elif damage == "expected": item["expected"] = "wrong"
        elif damage == "observed": item["observed"] = {"bad": 1}
        else: recorded.append(dict(item))
        if damage == "recognised_code" and target_code == "missing_flop_evidence":
            continue
        write_json_atomic(path, document)
        with pytest.raises(ExistingResultError, match="FLOP"):
            verify_ordinary_reusable_or_block(damaged, **kwargs)


@pytest.mark.parametrize("case", ["valid", "inapplicable", "code_list", "code_object", "code_null", "code_bool", "code_number",
                                  "owner_list", "owner_object", "incomplete_flop_evidence",
                                  "missing_lowrank_flop_facts", "missing_temporal_flop_facts",
                                  "missing_calculated_flop_provider_boundary", "calculated_flop_reduction_failed"])
def test_flop_malformed_and_summary_evidence(tmp_path: Path, case: str) -> None:
    """Reject malformed saved facts and unsupported generic reasons at both output boundaries."""
    import shutil
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = _ordinary_required_artifacts_for_config(config)
    root = tmp_path / "original"
    root.mkdir()
    workload = _public_workload(1)
    workload.step_flops = _section_mismatch_flops if case.startswith("code_") else _one_step_flops
    metrics = {"validation_accuracy": 0.5}
    if case == "inapplicable":
        metrics["_flops_applicable"] = False
    _finalized_recorder(root, metrics, workload=workload, record_flops=case != "inapplicable",
                        config=config, protocol_id="mnist_linear")
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    kwargs = {"expected_digest": sha256_file(root / "resolved.toml"),
              "expected_execution_identity": identity, "required_artifacts": required}
    assert verify_ordinary_reusable_or_block(root, **kwargs) == root
    if case == "inapplicable":
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        assert summary["checks"]["flops"] == {"state": "not_applicable", "errors": []}
        assert summary["flops"]["reason"] == "not_applicable"
        assert summary["flops"]["training_flops"] is None
        return
    if case == "valid":
        return
    damaged = tmp_path / "damaged"
    shutil.copytree(root, damaged)
    summary_path = damaged / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if case.startswith("code_"):
        summary["checks"]["flops"]["errors"][0]["code"] = {
            "code_list": [], "code_object": {}, "code_null": None, "code_bool": True, "code_number": 1,
        }[case]
    elif case.startswith("owner_"):
        steps_path = damaged / "steps.jsonl"
        row = json.loads(steps_path.read_text(encoding="utf-8"))
        row["operation_sections"]["test_forward"] = [] if case == "owner_list" else {}
        write_atomic(steps_path, (json.dumps(row) + "\n").encode())
    else:
        summary["checks"]["flops"] = {"state": "error", "errors": [{"code": case, "global_step": None,
            "field": "flops", "expected": None, "observed": None, "message": case}]}
    write_json_atomic(summary_path, summary)
    with pytest.raises(ExistingResultError, match="FLOP"):
        verify_ordinary_reusable_or_block(damaged, **kwargs)
    status = outputs.finalize_ordinary_completed_result(damaged, metadata=_terminal_metadata(kwargs["expected_digest"]),
                                                       required_artifacts=required, completed_global_step=0)
    assert status.state == "failed" and status.failure_stage == "output"
    assert "FLOP" in status.exception_message


def test_provider_ingestion_propagates_unrelated_exception(tmp_path: Path) -> None:
    """An unrelated provider exception remains visible to the caller."""
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)

    def provider(**kwargs: Any) -> StepFlops:
        """Raise an unrelated error from the provider."""
        raise RuntimeError("provider bug")

    workload.step_flops = provider
    with pytest.raises(RuntimeError, match="provider bug"):
        _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload,
                            record_flops=True, protocol_id="mnist_linear")


@pytest.mark.parametrize("case", ["empty_operations", "category_overflow", "prefix_overflow"])
def test_provider_ingestion_boundary_publication(tmp_path: Path, case: str) -> None:
    """Publish and reuse zero-operation and overflowing confirmed FLOP facts."""
    from experiments.config import load_and_validate_config
    from experiments.runner import _ordinary_required_artifacts_for_config

    config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
    required = (*_ordinary_required_artifacts_for_config(config), "snapshots/", "snapshots/index.json")
    root = tmp_path / "result"
    root.mkdir()
    workload = _public_workload(1)

    def provider(**kwargs: Any) -> StepFlops:
        """Return checked operations that expose one publication boundary."""
        step = kwargs["step"]
        row = _one_step_flops(**kwargs)
        if case == "empty_operations" and step == 1:
            sections = {name: 0 for name in CANONICAL_SECTION_IDS}
            del sections["forward"]
            malformed = object.__new__(StepFlops)
            object.__setattr__(malformed, "operation_flops", {})
            object.__setattr__(malformed, "operation_sections", {})
            object.__setattr__(malformed, "section_flops", sections)
            object.__setattr__(malformed, "step_flops", 0)
            object.__setattr__(malformed, "physical_norm_flops", 0)
            return malformed
        if case == "category_overflow" and step == 1:
            operations = dict(row.operation_flops)
            sections = dict(row.section_flops)
            operations["test_forward"] = sections["forward"] = 2**63 - 1
            malformed = object.__new__(StepFlops)
            object.__setattr__(malformed, "operation_flops", operations)
            object.__setattr__(malformed, "operation_sections", row.operation_sections)
            object.__setattr__(malformed, "section_flops", sections)
            object.__setattr__(malformed, "step_flops", 2**63 - 1)
            object.__setattr__(malformed, "physical_norm_flops", 0)
            return malformed
        if case == "prefix_overflow" and step == 0:
            operations = {f"test_{name}": 0 for name in CANONICAL_SECTION_IDS}
            sections = {name: 0 for name in CANONICAL_SECTION_IDS}
            operations["test_forward"] = sections["forward"] = 2**63 - 6
            return StepFlops(operations, row.operation_sections, sections, 2**63 - 6, 0)
        return row

    workload.step_flops = provider
    _finalized_recorder(root, {"validation_accuracy": 0.5}, workload=workload, record_flops=True,
                        config=config, protocol_id="mnist_linear", steps=3, checkpoint_steps=(1, 2))
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[2]["step_flops"] == 10
    assert summary["flops"]["training_flops"] is None
    assert summary["flops"]["physical_norm_flops"] == 0
    if case == "empty_operations":
        assert rows[1]["section_flops"]["forward"] is None
        assert rows[1]["operation_flops"] == {}
    elif case == "category_overflow":
        assert rows[1]["step_flops"] is None
        assert rows[1]["model_training_flops"] is None
        assert rows[1]["optimizer_flops"] == 2
        assert summary["flops"]["optimizer_flops"] == 6
        error = next(error for error in summary["checks"]["flops"]["errors"]
                     if error["code"] == "section_sum_overflow")
        assert error["observed"] == 2**63 - 1
        assert error["expected"] == 2**63 + 8
    else:
        assert rows[1]["step_flops"] == 10
        assert [row["cumulative_training_flops_at_checkpoint"] for row in metrics
                if row["row_type"] == "checkpoint"] == [2**63 - 6, None]
    identity = {"python_sources_sha256": "a" * 64}
    _write_ordinary_test_provenance(root, identity=identity)
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert verify_ordinary_reusable_or_block(root, expected_digest=sha256_file(root / "resolved.toml"),
        expected_execution_identity=identity, required_artifacts=required) == root
    assert before == {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_deferred_flop_provider_receives_lre_facts_after_final_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Deferred FLOP providers receive realised LRE facts after final sync."""

    import torch

    assert torch.cuda.is_available(), "CUDA required for deferred optimiser fact snapshots"

    root = tmp_path / "ordinary"
    root.mkdir()
    write_atomic(root / "resolved.toml", b"resolved")
    calls: list[str] = []
    captured: dict[str, Any] = {}
    route_lookup_steps: list[int] = []

    class RouteModel:
        route_facts = {
            0: ((3, 2, 1, 0), (2, 2, 1, 1)),
            1: ((0, 1, 2, 3), (1, 1, 2, 2)),
        }

        def moe_route_count_device_facts_for_step(self, step: int) -> tuple[Any, ...]:
            route_lookup_steps.append(int(step))
            return tuple(torch.tensor(row, dtype=torch.int64, device="cuda") for row in self.route_facts[int(step)])

    class DeferredProvider:
        def __init__(self) -> None:
            self.keywords = {"model": RouteModel()}

        def __call__(self, **kwargs: Any) -> StepFlops:
            calls.append("provider")
            captured.update(kwargs)
            kwargs.pop("flop_facts", None)
            return _one_step_flops(**kwargs)

    step_flops_provider = DeferredProvider()

    selection = SimpleNamespace(
        active_indices=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device="cuda"),
        dormant_indices=(3, 4),
        diagnostics=SimpleNamespace(
            active_count_device=torch.tensor(3, dtype=torch.int64, device="cuda"),
            dormant_count_device=torch.tensor(2, dtype=torch.int64, device="cuda"),
            forced_active_count=0,
        ),
    )
    workload = SimpleNamespace(
        **_public_workload(5).__dict__,
        step_flops=step_flops_provider,
    )
    recorder = UnifiedMeasurements(
        root,
        event_capacity=1,
        workload=workload,
        event_factory=_HostEvent,
        synchronizer=lambda: calls.append("sync"),
        elapsed_ms=_elapsed_ms,
        hardware_name="test CUDA",
    )
    recorder._moe_route_fact_snapshots = torch.empty((1, 2, 4), dtype=torch.int64, device="cuda")
    recorder._selected_index_snapshots = torch.empty((1, 5), dtype=torch.int64, device="cuda")

    def snapshot_lre_observe_facts(
        *, step: int, runtime: Any | None, allow_completed_step: bool = False
    ) -> None:
        """Mark the step as needing final-boundary LRE fact materialisation."""

        assert allow_completed_step
        calls.append("snapshot")
        recorder._lre_observe_fact_steps.add(int(step))

    def materialize_lre_observe_facts(steps: Any | None = None) -> None:
        """Materialise realised LRE facts only after the final sync."""

        assert calls == ["snapshot", "sync"]
        calls.append("lre")
        recorder._lre_observe_facts_by_step[0] = {
            "retained_rank": 4,
            "signed_core_input_width": 7,
            "projection_count": 2,
            "rank_truncation_step_count": 1,
            "rescue_eigendecomposition_count": 3,
            "rescue_retry_count": 5,
        }
        recorder._lre_observe_fact_steps.clear()

    monkeypatch.setattr(
        recorder,
        "_snapshot_lre_observe_facts",
        snapshot_lre_observe_facts,
    )
    monkeypatch.setattr(
        recorder,
        "_materialize_lre_observe_facts",
        materialize_lre_observe_facts,
    )

    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_calculated_step_flops(
        step=0,
        examples=1,
        runtime=SimpleNamespace(),
        selection=selection,
        allow_completed_step=True,
        flop_facts={
            "coupled_active_coordinates": torch.tensor(17, dtype=torch.int64, device="cuda"),
            "coupled_dormant_coordinates": torch.tensor(29, dtype=torch.int64, device="cuda"),
            "decoupled_coordinates": torch.tensor(41, dtype=torch.int64, device="cuda"),
            "dormant_clip_scale_non_unit": torch.tensor(True, dtype=torch.bool, device="cuda"),
        },
    )
    assert calls == ["snapshot"]
    assert route_lookup_steps == [0]
    assert RouteModel.route_facts[0] != RouteModel.route_facts[1]

    recorder.end_trajectory(outcome="completed")

    assert calls == ["snapshot", "sync", "lre", "provider"]
    assert route_lookup_steps == [0]
    assert captured["selection"].diagnostics.lre_observe_facts == {
        "retained_rank": 4,
        "signed_core_input_width": 7,
        "projection_count": 2,
        "rank_truncation_step_count": 1,
        "rescue_eigendecomposition_count": 3,
        "rescue_retry_count": 5,
    }
    assert captured["selection"].diagnostics.retained_rank == 4
    assert captured["selection"].diagnostics.signed_core_input_width == 7
    assert captured["selection"].diagnostics.projection_count == 2
    assert captured["selection"].diagnostics.rank_truncation_step_count == 1
    assert captured["selection"].diagnostics.rescue_eigendecomposition_count == 3
    assert captured["selection"].diagnostics.rescue_retry_count == 5
    assert captured["flop_facts"]["moe_route_facts"] == (
        ((3, 2, 1, 0), (2, 2, 1, 1))
    )
    assert captured["flop_facts"]["coupled_active_coordinates"] == 17
    assert captured["flop_facts"]["coupled_dormant_coordinates"] == 29
    assert captured["flop_facts"]["decoupled_coordinates"] == 41
    assert captured["flop_facts"]["dormant_clip_scale_non_unit"] is True


def test_recorder_marks_missing_applicable_protocol_resources_invalid(tmp_path: Path) -> None:
    """Applicable direct resources need direct artifacts."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_protocol_resources_applicable": True,
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "error"
    assert [error["code"] for error in checks["resources"]["errors"]] == [
        "missing_applicable_direct_resource_evidence",
    ]


def test_recorder_marks_non_applicable_protocol_resources_not_applicable(tmp_path: Path) -> None:
    """Non-applicable direct resources are marked not applicable."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_protocol_resources_applicable": False,
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "not_applicable"
    assert checks["resources"]["errors"] == []


def test_recorder_marks_non_claim_sparse_conformance_not_applicable(tmp_path: Path) -> None:
    """Routes without sparse checks are marked not applicable."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "not_applicable"
    assert checks["resources"]["errors"] == []


def test_sparse_conformance_passes_with_required_direct_evidence(tmp_path: Path) -> None:
    """Sparse routes pass when every direct check passes."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_dense_guard": {
                "passed": True,
                "applicability": "claim_bearing_native_route",
            },
            "_selected_gradient_parity_passed": True,
            "_all_active_parity_passed": True,
            "_route_fixture_passed": True,
            "_operation_site_counts": {"selected_linear_rows": 1},
            "_forbidden_dense_operation_site_counts": {},
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "ok"
    assert checks["resources"]["errors"] == []


def test_sparse_conformance_is_keyed_to_complete_route_evidence_not_protocol_labels() -> None:
    """Sparse instrumentation is selected by direct route evidence rather than protocol labels."""

    source = inspect.getsource(UnifiedMeasurements._sparse_conformance_applicable)
    assert "protocol_id" not in source
    for key in (
        "_dense_guard",
        "_operation_site_counts",
        "_forbidden_dense_operation_site_counts",
    ):
        assert key in source


def test_sparse_conformance_fails_when_dense_guard_is_missing(tmp_path: Path) -> None:
    """Sparse routes need retained dense guard evidence."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_selected_gradient_parity_passed": True,
            "_all_active_parity_passed": True,
            "_route_fixture_passed": True,
            "_operation_site_counts": {"selected_linear_rows": 1},
            "_forbidden_dense_operation_site_counts": {},
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "error"
    assert checks["resources"]["errors"] != []


def test_sparse_conformance_fails_when_direct_evidence_is_missing(tmp_path: Path) -> None:
    """Sparse routes fail with a concrete evidence reason."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_dense_guard": {
                "passed": True,
                "applicability": "claim_bearing_native_route",
            },
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "error"
    assert checks["resources"]["errors"] != []


def test_sparse_conformance_fails_when_route_fixture_evidence_is_missing(
    tmp_path: Path,
) -> None:
    """Sparse routes need retained route fixture evidence."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_dense_guard": {
                "passed": True,
                "applicability": "claim_bearing_native_route",
            },
            "_selected_gradient_parity_passed": True,
            "_all_active_parity_passed": True,
            "_operation_site_counts": {"selected_linear_rows": 1},
            "_forbidden_dense_operation_site_counts": {},
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "error"
    assert checks["resources"]["errors"] != []


def test_sparse_conformance_fails_when_required_operation_site_count_is_missing(
    tmp_path: Path,
) -> None:
    """Sparse routes need required operation-site counts."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_dense_guard": {
                "passed": True,
                "applicability": "claim_bearing_native_route",
            },
            "_selected_gradient_parity_passed": True,
            "_all_active_parity_passed": True,
            "_route_fixture_passed": True,
            "_operation_site_counts": {},
            "_forbidden_dense_operation_site_counts": {},
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "error"
    assert checks["resources"]["errors"] != []


def test_sparse_conformance_fails_when_forbidden_dense_site_count_is_positive(
    tmp_path: Path,
) -> None:
    """Sparse routes reject positive forbidden dense counts."""

    root = tmp_path / "ordinary"
    root.mkdir()
    _finalized_recorder(
        root,
        {
            "validation_accuracy": 0.5,
            "_dense_guard": {
                "passed": True,
                "applicability": "claim_bearing_native_route",
            },
            "_selected_gradient_parity_passed": True,
            "_all_active_parity_passed": True,
            "_route_fixture_passed": True,
            "_operation_site_counts": {"selected_linear_rows": 1},
            "_forbidden_dense_operation_site_counts": {"dense_linear_rows": 1},
        },
    )
    checks = json.loads((root / "summary.json").read_text(encoding="utf-8"))["checks"]

    assert checks["resources"]["state"] == "error"
    assert checks["resources"]["errors"] != []


def test_ordinary_reuse_rejects_root_section_trace_even_if_required(tmp_path: Path) -> None:
    """Ordinary reuse never accepts legacy root section_trace.jsonl."""

    root = tmp_path / "result"
    root.mkdir()
    for name in ordinary_required_artifacts():
        if name in {"status.json", "artifact_hashes.json"}:
            continue
        write_atomic(root / name, b"{}\n")
    write_atomic(root / "resolved.toml", b"resolved = true\n")
    write_atomic(root / "section_trace.jsonl", b"{}\n")
    _write_ordinary_test_provenance(root, identity={"test": "identity"})
    outputs._finalize_ordinary_status(
        root,
        initial_ordinary_status(),
        state="completed",
        completed_global_step=0,
    )

    with pytest.raises(ExistingResultError, match="section_trace.jsonl"):
        verify_ordinary_reusable_or_block(
            root,
            expected_digest=sha256_file(root / "resolved.toml"),
            expected_execution_identity={"test": "identity"},
            required_artifacts=(*ordinary_required_artifacts(), "section_trace.jsonl"),
        )


def _write_ordinary_test_provenance(
    root: Path,
    *,
    identity: Mapping[str, Any],
) -> None:
    """Write the input identity for an ordinary reuse fixture."""

    write_provenance(
        root,
        {
            "format_version": "cat_provenance_v1p8",
            "execution_identity": dict(identity),
            "resolved_toml_sha256": sha256_file(root / "resolved.toml"),
            "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        },
    )


def test_snapshot_index_is_non_resumable_scientific_evidence(tmp_path: Path) -> None:
    """Snapshot index output does not contain resume state."""

    root = tmp_path / "result"
    root.mkdir()
    entry = SnapshotEntry(
        name="epoch_1",
        step=10,
        epoch=1,
        producer_result="outputs/result",
        producer_config="configs/example.toml",
        producer_resolved_toml_sha256=DIGEST,
        path="snapshots/epoch_1.pt",
        byte_length=12,
        sha256="b" * 64,
        model_state_sha256="c" * 64,
        estimator_state_sha256=None,
        evaluation_role="validation",
    )
    path = write_snapshot_index(root, [entry])
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == "cat_snapshot_index"
    assert "optimizer" not in json.dumps(payload).lower()


def test_snapshot_index_rejects_duplicate_paths(tmp_path: Path) -> None:
    """Snapshot rows cannot assign one immutable file to multiple identities."""

    root = tmp_path / "result"
    root.mkdir()
    entry = SnapshotEntry(
        name="epoch_1", step=10, epoch=1, producer_result="outputs/result",
        producer_config="configs/example.toml", producer_resolved_toml_sha256=DIGEST,
        path="snapshots/shared.pt", byte_length=12, sha256="b" * 64,
        model_state_sha256="c" * 64, estimator_state_sha256=None, evaluation_role="validation",
    )
    duplicate = replace(entry, name="epoch_2", step=11)
    with pytest.raises(ValueError, match="snapshot paths must be unique"):
        write_snapshot_index(root, [entry, duplicate])


def test_strict_json_reader_rejects_nonfinite_constants(tmp_path: Path) -> None:
    """Snapshot consumers cannot accept non-standard JSON numbers."""

    path = tmp_path / "index.json"
    path.write_text('{"value": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        outputs.read_json_strict(path)


def test_snapshot_index_reader_verifies_containment_and_digest(tmp_path: Path) -> None:
    """Snapshot consumers must verify indexed files before loading them."""

    root = tmp_path / "result"
    snapshot = root / "snapshots" / "epoch_1.pt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"snapshot")
    payload = {
        "format": "cat_snapshot_index",
        "snapshots": [{
            "name": "epoch_1",
            "step": 1,
            "epoch": 1,
            "producer_result": "result",
            "producer_config": "config",
            "producer_resolved_toml_sha256": "1" * 64,
            "path": "snapshots/epoch_1.pt",
            "byte_length": len(b"snapshot"),
            "sha256": hashlib.sha256(b"snapshot").hexdigest(),
            "model_state_sha256": "2" * 64,
            "estimator_state_sha256": None,
            "evaluation_role": "test",
        }],
    }
    (snapshot.parent / "index.json").write_text(json.dumps(payload), encoding="utf-8")
    assert outputs.read_snapshot_index(root)["format"] == "cat_snapshot_index"

    payload["snapshots"][0]["sha256"] = "0" * 64
    (snapshot.parent / "index.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ExistingResultError, match="digest mismatch"):
        outputs.read_snapshot_index(root)


@pytest.mark.parametrize("rates", [
    {"learning_rate_current": 0.5, "learning_rate_next": 0.25},
    {"learning_rate_current": 0.25, "learning_rate_next": None},
    None,
])
def test_scientific_snapshot_retains_supplied_schedule_metadata(tmp_path: Path, rates: Any) -> None:
    """A snapshot retains supplied schedule facts without changing its flat state."""

    model_state = {"weight": torch.tensor([1.0])}
    entry = outputs.write_scientific_snapshot(
        tmp_path, name="rate", step=1, epoch=1, producer_result="result",
        producer_config="config.toml", producer_resolved_toml_sha256=DIGEST,
        scientific_state={"model_state": model_state, "schedule_metadata": rates},
        evaluation_role="checkpoint",
    )
    payload = torch.load(tmp_path / entry.path, map_location="cpu", weights_only=False)
    assert payload["schedule_metadata"] == rates
    assert torch.equal(payload["model_state"]["weight"], model_state["weight"])
    assert sha256_file(tmp_path / entry.path) == entry.sha256
    assert not {"optimizer", "scheduler", "rng", "dataloader"} & set(payload)


@pytest.mark.parametrize("name", ["", ".", "..", "nested/name", "nested\\name"])
def test_scientific_snapshot_rejects_unsafe_name(tmp_path: Path, name: str) -> None:
    """Snapshot names cannot alter the declared snapshots directory."""

    with pytest.raises(ValueError, match="safe path component"):
        outputs.write_scientific_snapshot(
            tmp_path,
            name=name,
            step=1,
            epoch=1,
            producer_result="result",
            producer_config="config.toml",
            producer_resolved_toml_sha256=DIGEST,
            scientific_state={"model_state": {"weight": torch.tensor([1.0])}},
            evaluation_role="checkpoint",
        )


def test_scientific_snapshot_stores_lre_state_and_active_selection_history(tmp_path: Path) -> None:
    """Scientific snapshots keep estimator state and sparse selection history."""

    import torch

    root = tmp_path / "result"
    row = outputs.write_scientific_snapshot(
        root,
        name="epoch_1",
        step=1,
        epoch=1,
        producer_result="outputs/result",
        producer_config="configs/example.toml",
        producer_resolved_toml_sha256=DIGEST,
        evaluation_role="checkpoint",
        scientific_state={
            "model_state": {"weight": torch.tensor([1.0])},
            "estimator_state": {"format_version": "cat_lowrank_diagonal_state_v1", "mu": torch.tensor([0.0])},
            "active_selection_history": (
                {"step": 0, "active_indices": (0,), "active_set_digest": "a" * 64},
            ),
        },
    )
    payload = torch.load(root / row.path, map_location="cpu", weights_only=False)

    assert row.epoch == 1
    assert row.producer_result == "outputs/result"
    assert row.producer_config == "configs/example.toml"
    assert row.producer_resolved_toml_sha256 == DIGEST
    assert payload["estimator_state"]["format_version"] == "cat_lowrank_diagonal_state_v1"
    assert "schedule_metadata" not in payload
    assert payload["active_selection_history"][0]["active_indices"] == (0,)
    assert len(payload["active_selection_history_sha256"]) == 64


def test_scientific_snapshot_rejects_nonfinite_nested_evidence(tmp_path: Path) -> None:
    """Nested snapshot evidence cannot bypass finite JSON validation."""

    import torch

    with pytest.raises(ValueError, match="must be finite"):
        outputs.write_scientific_snapshot(
            tmp_path,
            name="epoch_1",
            step=1,
            epoch=1,
            producer_result="outputs/result",
            producer_config="configs/example.toml",
            producer_resolved_toml_sha256=DIGEST,
            evaluation_role="checkpoint",
            scientific_state={
                "model_state": {"weight": torch.tensor([1.0])},
                "active_selection_history": ({"active_ratio": float("nan")},),
            },
        )


def test_scientific_snapshot_model_state_is_tensor_only(tmp_path: Path) -> None:
    """Model state cannot carry scalar metadata outside the estimator state."""

    import torch

    with pytest.raises(ValueError, match="model_state contains an unsupported value"):
        outputs.write_scientific_snapshot(
            tmp_path,
            name="epoch_1",
            step=1,
            epoch=1,
            producer_result="outputs/result",
            producer_config="configs/example.toml",
            producer_resolved_toml_sha256=DIGEST,
            evaluation_role="checkpoint",
            scientific_state={"model_state": {"weight": torch.tensor([1.0]), "metadata": 1}},
        )


@pytest.mark.parametrize("resume_key", ("optimizer", "scheduler", "scaler", "dataloader", "rng"))
def test_scientific_snapshot_rejects_all_resume_state_categories(
    tmp_path: Path,
    resume_key: str,
) -> None:
    """Scientific snapshots reject every training-resume state category."""

    import torch

    with pytest.raises(ValueError, match="resume state"):
        outputs.write_scientific_snapshot(
            tmp_path,
            name="epoch_1",
            step=1,
            epoch=1,
            producer_result="outputs/result",
            producer_config="configs/example.toml",
            producer_resolved_toml_sha256=DIGEST,
            evaluation_role="validation",
            scientific_state={"model_state": {"weight": torch.tensor([1.0])}, resume_key: {}},
        )


def test_cat_runtime_does_not_retain_capacity_sized_selection_history() -> None:
    """CAT runtime state keeps setup buffers without a per-step index history ring."""

    from cat.step import CATStep

    source = inspect.getsource(CATStep)
    assert "_active_selection_history" not in source
    assert "active_indices.clone()" not in source
    assert "dormant_indices.clone()" not in source


def test_artifact_enumeration_accepts_prefixed_windows_root(tmp_path: Path) -> None:
    """Enumerate relative artefacts when the result root has a Windows long-path prefix."""

    if os.name != "nt":
        pytest.skip("Windows extended paths require Windows")
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "index.json").write_text("{}", encoding="utf-8")
    root = Path(outputs._os_path(tmp_path))
    assert outputs._actual_relative_files(root) == {"snapshots/index.json"}
    assert outputs._expanded_artifact_paths(root, ("snapshots/",)) == ("snapshots/index.json",)


def test_scientific_snapshot_reports_size_for_long_windows_paths(tmp_path: Path) -> None:
    """Scientific snapshot metadata supports the long paths used by worker outputs."""

    import torch

    root = tmp_path / ("a" * 80) / ("b" * 80) / ("c" * 80) / "result"
    row = outputs.write_scientific_snapshot(
        root,
        name="epoch_1",
        step=1,
        epoch=1,
        producer_result="outputs/result",
        producer_config="configs/example.toml",
        producer_resolved_toml_sha256=DIGEST,
        evaluation_role="checkpoint",
        scientific_state={"model_state": {"weight": torch.tensor([1.0])}},
    )

    assert row.byte_length == os.stat(outputs._os_path(root / row.path)).st_size


def test_ordinary_completed_result_contains_only_mandatory_root_files(tmp_path: Path) -> None:
    """Ordinary completion keeps the six mandatory root files only."""

    root = tmp_path / "result"
    root.mkdir()
    _finalized_recorder(root, {"validation_accuracy": 0.5})

    assert {
        path.name
        for path in root.iterdir()
        if path.is_file()
    } == {
        "resolved.toml",
        "status.json",
        "provenance.json",
        "summary.json",
        "steps.jsonl",
        "metrics.jsonl",
    }


def test_failed_result_retains_partial_files_without_completed_artifacts(tmp_path: Path) -> None:
    """Failed finalisation preserves produced files and writes only failure status."""

    root = tmp_path / "result"
    root.mkdir()
    partial = root / "steps.jsonl"
    partial.write_text('{"global_step": 0}\n', encoding="utf-8")

    status = outputs.finalize_ordinary_failed_result(
        root,
        status=initial_ordinary_status(),
        exception=RuntimeError("training failed"),
        failure_stage="training",
        failed_section="forward",
    )

    payload = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status.state == "failed"
    assert payload["failure_stage"] == "training"
    assert payload["failed_section"] == "forward"
    assert payload["exception_message"] == "training failed"
    assert partial.read_text(encoding="utf-8") == '{"global_step": 0}\n'
    assert not (root / "summary.json").exists()
    assert not (root / "artifact_hashes.json").exists()
    assert not (root / ("covariance_" + "qualification.jsonl")).exists()
    assert not (root / "artifact_hashes.json").exists()


def test_ordinary_required_artifacts_keep_runtime_rows_bounded() -> None:
    artifacts = outputs.ordinary_required_artifacts(snapshots=True)

    assert artifacts[:6] == (
        "resolved.toml",
        "status.json",
        "provenance.json",
        "summary.json",
        "steps.jsonl",
        "metrics.jsonl",
    )
    assert artifacts[-2:] == ("snapshots/", "snapshots/index.json")
    assert all("active_indices" not in path for path in artifacts)
    assert all("selection_history" not in path for path in artifacts)
