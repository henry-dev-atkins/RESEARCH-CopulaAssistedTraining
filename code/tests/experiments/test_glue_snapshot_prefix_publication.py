"""GLUE snapshot prefix checks at ordinary publication and reuse."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.recording import CANONICAL_SECTION_IDS
from experiments import outputs
from experiments.measurements import UnifiedMeasurements


class HostEvent:
    """Provide deterministic recorder event ticks without CUDA."""

    counter = 0

    def __init__(self) -> None:
        self.tick = 0

    def record(self) -> None:
        self.tick = HostEvent.counter
        HostEvent.counter += 1


def elapsed(start: HostEvent, end: HostEvent) -> float:
    """Return elapsed host event ticks as milliseconds."""

    return float(end.tick - start.tick)


def prepare(root: Path, protocol: str, mutation: str) -> tuple[UnifiedMeasurements, Any]:
    """Build one real recorder and indexed CPU snapshot before terminal publication."""

    resolved = f'[use_case]\nprotocol_id = "{protocol}"\n'.encode()
    outputs.write_atomic(root / "resolved.toml", resolved)
    digest = outputs.sha256_file(root / "resolved.toml")
    metadata = outputs.OrdinaryTerminalMetadata(
        status=outputs.initial_ordinary_status(), seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1p8", "source_config": "config.toml",
                    "resolved_toml_sha256": digest, "execution_identity": {"test": "glue_prefix"}},
    )
    model = torch.nn.Linear(1, 1)
    recorder = UnifiedMeasurements(
        root, event_capacity=2, config=SimpleNamespace(use_case=SimpleNamespace(protocol_id=protocol)),
        workload=SimpleNamespace(model=model), event_factory=HostEvent, synchronizer=lambda: None,
        elapsed_ms=elapsed, hardware_name="test CUDA",
    )
    recorder.begin_trajectory()
    for step in range(2):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=1)
    snapshot = outputs.write_scientific_snapshot(
        root, name="epoch_1", step=1, epoch=1, producer_result=root.as_posix(),
        producer_config="config.toml", producer_resolved_toml_sha256=digest,
        scientific_state={"model_state": model.state_dict()}, evaluation_role="checkpoint_epoch_1",
    )
    outputs.write_snapshot_index(root, [snapshot])
    entry = {**asdict(snapshot), "source_result": root.as_posix(), "resolved_toml_sha256": digest,
             "snapshot_epoch": 1, "completed_optimizer_steps": 1}
    recorder.record_snapshot_completion(entry, completed_global_step=1, checkpoint_id="epoch_1",
                                        cumulative_training_wall_time_seconds=0.1,
                                        checkpoint_artifact_completion_elapsed_seconds=0.01, runtime=None)
    recorder.end_trajectory(outcome="completed")
    mutate(root, mutation)
    return recorder, metadata


def mutate(root: Path, mutation: str) -> None:
    """Alter only the snapshot index in a prepared result."""

    path = root / "snapshots/index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    row = index["snapshots"][0]
    if mutation == "boundary":
        for key in ("step", "completed_global_step", "completed_optimizer_steps"):
            row[key] = 2
    elif mutation == "empty":
        index["snapshots"] = []
    elif mutation == "suffix":
        extra = dict(row)
        for key in ("step", "completed_global_step", "completed_optimizer_steps"):
            extra[key] = 3
        index["snapshots"].append(extra)
    elif mutation == "missing":
        del row["completed_optimizer_steps"]
    elif mutation == "mismatch":
        row["completed_global_step"] = 2
    elif mutation == "zero":
        row["step"] = 0
    elif mutation == "boolean":
        row["step"] = True
    elif mutation == "nonobject":
        index["snapshots"].append(4)
    elif mutation == "format":
        index["format"] = "wrong"
    outputs.write_json_atomic(path, index)


@pytest.mark.parametrize("protocol", ["bert_glue_full", "bert_glue_houlsby_peft"])
@pytest.mark.parametrize("mutation", ["valid", "boundary", "empty", "suffix", "missing", "mismatch",
                                      "zero", "boolean", "nonobject", "format"])
def test_glue_publication_checks_snapshot_prefix(tmp_path: Path, protocol: str, mutation: str) -> None:
    """The ordinary writer checks the current BERT snapshot prefix contract."""

    recorder, metadata = prepare(tmp_path, protocol, mutation)
    outputs.write_ordinary_status(tmp_path, metadata.status)
    try:
        recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.5})
    except outputs.ExistingResultError:
        assert mutation not in {"valid", "boundary", "empty", "missing"}
        return
    status = outputs.load_ordinary_status(tmp_path)
    valid = mutation in {"valid", "boundary", "empty", "missing"}
    assert status.state == ("completed" if valid else "failed")
    assert status.completed_global_step == 1
    if not valid:
        assert status.failure_stage == "output"
        assert "snapshot" in status.exception_message


@pytest.mark.parametrize("protocol", ["bert_glue_full", "bert_glue_houlsby_peft"])
@pytest.mark.parametrize("mutation", ["valid", "boundary", "empty", "suffix", "missing", "mismatch",
                                      "zero", "boolean", "nonobject", "format"])
def test_glue_reuse_checks_snapshot_prefix(tmp_path: Path, protocol: str, mutation: str) -> None:
    """Reuse rejects an invalid index without changing the completed result."""

    recorder, metadata = prepare(tmp_path, protocol, "valid")
    outputs.write_ordinary_status(tmp_path, metadata.status)
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.5})
    assert outputs.load_ordinary_status(tmp_path).state == "completed"
    mutate(tmp_path, mutation)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    kwargs = {"expected_digest": outputs.sha256_file(tmp_path / "resolved.toml"),
              "expected_execution_identity": {"test": "glue_prefix"},
              "required_artifacts": outputs.ordinary_required_artifacts(snapshots=True)}
    if mutation in {"valid", "boundary", "empty", "missing"}:
        assert outputs.verify_ordinary_reusable_or_block(tmp_path, **kwargs) == tmp_path
    else:
        with pytest.raises(outputs.ExistingResultError, match="snapshot"):
            outputs.verify_ordinary_reusable_or_block(tmp_path, **kwargs)
    assert before == {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}


@pytest.mark.parametrize("protocol", ["bert_glue_full", "bert_glue_houlsby_peft"])
def test_glue_completed_result_with_accounting_error_is_reused(tmp_path: Path, protocol: str) -> None:
    """Reuse preserves completed GLUE evidence with a recorded measurement error."""

    recorder, metadata = prepare(tmp_path, protocol, "valid")
    outputs.write_ordinary_status(tmp_path, metadata.status)
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.5})
    status = outputs.load_ordinary_status(tmp_path)
    assert status.state == "completed"
    assert status.completed_global_step == 1
    summary_path = tmp_path / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    error = {"code": "section_sum_reconciliation_failed", "global_step": None,
             "field": "gpu_time", "expected": None, "observed": None,
             "message": "section_sum_reconciliation_failed"}
    summary["checks"]["gpu_time"] = {"state": "error", "errors": [error]}
    summary["training_gpu_time_ms"] = None
    outputs.write_json_atomic(summary_path, summary)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    assert outputs.verify_ordinary_reusable_or_block(
        tmp_path, expected_digest=outputs.sha256_file(tmp_path / "resolved.toml"),
        expected_execution_identity={"test": "glue_prefix"},
        required_artifacts=outputs.ordinary_required_artifacts(snapshots=True),
    ) == tmp_path
    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    assert stored["checks"]["gpu_time"] == {"state": "error", "errors": [error]}
    assert stored["training_gpu_time_ms"] is None
    assert before == {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}


def test_other_protocol_is_not_subject_to_glue_index_check(tmp_path: Path) -> None:
    """The GLUE-specific index check does not change other protocol acceptance."""

    recorder, metadata = prepare(tmp_path, "other_protocol", "suffix")
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.5})
    assert outputs.load_ordinary_status(tmp_path).state == "completed"
