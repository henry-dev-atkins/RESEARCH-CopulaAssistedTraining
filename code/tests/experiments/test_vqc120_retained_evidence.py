"""VQC120 data and shot facts at ordinary result boundaries."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cat.common import derive_seed
from experiments import config as config_schema, measurements, runner, training
from experiments.metrics.quantum_shots import QuantumShotCounter
from experiments.outputs import (
    OrdinaryTerminalMetadata,
    finalize_ordinary_completed_result,
    initial_ordinary_status,
    write_ordinary_status,
)
from experiments.workloads import _reference, quantum, quantum_vqc_120


SOURCE = Path("configs/diagnostics/synthetic_binary_vqc120_baseline_1_current/experiment.toml")


def _expected_data(seed: int) -> dict[str, Any]:
    """Rebuild the generated split and its pre-cast byte digests independently."""
    data_rng = np.random.Generator(np.random.PCG64(derive_seed(seed, "vqc_data", 120, 0)))
    first = data_rng.standard_normal((500, 2)) + np.array([-1.0, -1.0])
    second = data_rng.standard_normal((500, 2)) + np.array([1.0, 1.0])
    values = np.concatenate((first, second))
    order_rng = np.random.Generator(np.random.PCG64(derive_seed(seed, "vqc_data", 120, 1)))
    order = order_rng.permutation(1000)
    train = values[order[:800]]
    validation = values[order[800:]]
    minimum = train.min(axis=0)
    maximum = train.max(axis=0)
    train_scaled = 2.0 * math.pi * (train - minimum) / (maximum - minimum) - math.pi
    validation_scaled = 2.0 * math.pi * (validation - minimum) / (maximum - minimum) - math.pi
    digest = lambda value, dtype: hashlib.sha256(np.asarray(value, dtype=dtype, order="C").tobytes()).hexdigest()
    return {
            "train_min": minimum.tolist(),
            "train_max": maximum.tolist(),
            "permutation_sha256": digest(order, "<u4"),
            "train_transformed_sha256": digest(train_scaled, "<f8"),
            "validation_transformed_sha256": digest(validation_scaled, "<f8"),
            }


def _host_workload(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, list[tuple[int, np.ndarray]], Any]:
    """Build the production VQC evaluator with finite host-only boundaries."""
    def forbidden(*args: Any, **kwargs: Any) -> None:
        """Reject process, thread and CUDA entry points in host tests."""
        raise AssertionError("host test reached a forbidden boundary")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(os, "kill", forbidden)
    monkeypatch.setattr(threading.Thread, "start", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(_reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(quantum, "VQC120Model", lambda **_kwargs: torch.nn.Linear(2, 1))
    monkeypatch.setattr(quantum, "_baseline_geometry", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(quantum, "scientific_snapshot_writer", lambda **_kwargs: None)
    monkeypatch.setattr(quantum, "ReferenceOptimiser", lambda *_args, **_kwargs: SimpleNamespace(apply_full=lambda *_args, **_kwargs: None))
    monkeypatch.setattr(quantum, "_model_reference_provenance", lambda model, _owner: {
        "class": type(model).__qualname__, "parameters": [{"name": "weight"}], "groups": [{"members": ["weight"]}],
    })
    counter = QuantumShotCounter(shots_per_expectation=1000)
    records: list[tuple[int, np.ndarray]] = []

    class HostBackend:
        """Collect deterministic real host samples without constructing a CUDA circuit."""

        def sample(self, seed: int, purpose: str) -> None:
            """Record one sampled count vector and its resource charge."""
            _, counts = quantum_vqc_120.sample_vqc120_outcomes(np.full(64, 1 / 64), seed128=seed, shots=1000)
            records.append((seed, counts.copy()))
            counter.record(purpose=purpose, example_count=1)

        def evidence(self) -> dict[str, Any]:
            """Return the ordered backend evidence in its production shape."""
            return {
                    "format_version": "cat_vqc120_shot_evidence_v1",
                    "evaluation_count": len(records),
                    "seed_digest_sha256": hashlib.sha256(b"".join(seed.to_bytes(16, "little") for seed, _ in records)).hexdigest(),
                    "outcome_count_digest_sha256": hashlib.sha256(b"".join(np.asarray(counts, dtype="<u4").tobytes() for _, counts in records)).hexdigest(),
                    }

    backend = HostBackend()
    backend.sample(101, "base_loss")
    monkeypatch.setattr(quantum, "_QuantumShotAccountant", lambda **_kwargs: counter)
    monkeypatch.setattr(quantum, "VQC120StatevectorShotBackend", lambda **_kwargs: backend)

    def evaluate(*_args: Any, **_kwargs: Any) -> dict[str, float]:
        """Include a distinct terminal validation draw."""
        backend.sample(202, "validation")
        return {"validation_accuracy": 0.5, "validation_bce": 0.7}

    monkeypatch.setattr(quantum, "_evaluate_vqc120", evaluate)
    config = config_schema.load_and_validate_config(SOURCE)
    workload = quantum.build_quantum_workload(config)
    return config, workload, records, backend


def _host_run(monkeypatch: pytest.MonkeyPatch, result: Path, config: Any, workload: Any) -> None:
    """Run the real worker publication boundary using host-only training inputs."""
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    metadata = OrdinaryTerminalMetadata(status=status, seed=0, device="cuda", provenance={"resolved_toml_sha256": "0" * 64})
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *_args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: metadata)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *_args: None)
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 1)
    monkeypatch.setattr(runner, "_training_batches", lambda *_args: ())
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *_args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 1)

    write_resources = measurements.UnifiedMeasurements._write_optional_resource_summaries

    class Recorder:
        """Use the actual optional-resource writer without CUDA instrumentation."""
        def __init__(self, result_dir: Path, **_kwargs: Any) -> None:
            self.result_dir = result_dir

    def publish(**kwargs: Any) -> None:
        """Evaluate then publish through the real resource and terminal writers."""
        private = workload.evaluator()
        write_resources(kwargs["recorder"], private)
        (result / "summary.json").write_text(
            json.dumps({"checks": {"quality": {"state": "ok", "errors": []}}}),
            encoding="utf-8",
        )
        (result / "steps.jsonl").write_text('{"global_step": 0}\n', encoding="utf-8")
        (result / "metrics.jsonl").write_text('{"global_step": 0}\n', encoding="utf-8")
        finalize_ordinary_completed_result(result, metadata=kwargs["terminal_metadata"], required_artifacts=("resolved.toml", "shots/", "shots/summary.json"), completed_global_step=0)

    monkeypatch.setattr(training, "run_training", publish)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    runner.run_worker(
        resolved_toml=resolved,
        result_dir=result,
        evidence_mode="canonical",
        source_config=SOURCE,
    )


@pytest.mark.parametrize("fault", ["none", "missing", "malformed", "other"])
def test_vqc120_data_provenance_reaches_completed_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    """Publish full split evidence once and reject missing or invalid VQC facts."""
    config, workload, _, _ = _host_workload(monkeypatch)
    assert config.use_case.protocol_id == "synthetic_binary_vqc120"
    if fault == "missing":
        workload.metadata.pop("permutation_sha256", None)
        workload.metadata.get("data_provenance", {}).get("vqc120_data", {}).pop("permutation_sha256", None)
    elif fault == "malformed":
        workload.metadata["permutation_sha256"] = "invalid"
        data = workload.metadata.get("data_provenance", {}).get("vqc120_data", {})
        if data:
            data["permutation_sha256"] = "invalid"
    elif fault == "other":
        config = replace(config, use_case=replace(config.use_case, protocol_id="other_protocol"))
        workload.metadata = {}
    result = tmp_path / fault
    if fault in {"missing", "malformed"}:
        with pytest.raises(Exception, match="(?i)(vqc120|provenance|digest)"):
            _host_run(monkeypatch, result, config, workload)
        assert not (result / "provenance.json").exists()
        return
    _host_run(monkeypatch, result, config, workload)
    provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    if fault == "other":
        assert "vqc120_data" not in provenance
        return
    assert provenance["vqc120_data"] == _expected_data(config.experiment.seed)
    assert "vqc120_data" not in json.loads((result / "shots/summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("fault", ["none", "missing", "malformed", "count"])
def test_vqc120_shot_digests_reach_summary_after_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str) -> None:
    """Publish ordered shot hashes after the terminal validation sample."""
    config, workload, records, backend = _host_workload(monkeypatch)
    result = tmp_path / "result"
    if fault != "none":
        original_evidence = backend.evidence

        def bad_evidence() -> dict[str, Any]:
            """Corrupt one required backend fact before publication."""
            evidence = original_evidence()
            if fault == "missing":
                del evidence["seed_digest_sha256"]
            elif fault == "malformed":
                evidence["outcome_count_digest_sha256"] = "invalid"
            else:
                evidence["evaluation_count"] += 1
            return evidence

        monkeypatch.setattr(backend, "evidence", bad_evidence)
        with pytest.raises(Exception, match="(?i)(vqc120|shot|digest|evidence|count)"):
            _host_run(monkeypatch, result, config, workload)
        assert not (result / "shots/summary.json").exists()
        return
    _host_run(monkeypatch, result, config, workload)
    summary = json.loads((result / "shots/summary.json").read_text(encoding="utf-8"))
    expected_counts = [np.bincount(np.random.Generator(np.random.PCG64(seed)).choice(64, size=1000, p=np.full(64, 1 / 64)), minlength=64).astype("<u4") for seed in (101, 202)]
    assert len(records) == 2
    assert summary["vqc120_shot_evidence"] == {
        "format_version": "cat_vqc120_shot_evidence_v1",
        "evaluation_count": 2,
        "seed_digest_sha256": hashlib.sha256(b"".join(seed.to_bytes(16, "little") for seed in (101, 202))).hexdigest(),
        "outcome_count_digest_sha256": hashlib.sha256(b"".join(value.tobytes() for value in expected_counts)).hexdigest(),
    }
    assert summary["quantum_total_circuit_evaluations"] == 2
    assert "vqc120_shot_evidence" not in json.loads((result / "provenance.json").read_text(encoding="utf-8"))


@pytest.mark.cuda
def test_vqc120_real_ordinary_retains_evidence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check the real one-step worker retains its actual data and sample evidence."""
    config = config_schema.load_and_validate_config(SOURCE)
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_bytes(runner.serialize_resolved_toml_utf8(config.raw))
    write_ordinary_status(result, initial_ordinary_status())
    seeds = hashlib.sha256()
    counts = hashlib.sha256()
    samples: list[int] = []
    original = quantum_vqc_120.sample_vqc120_outcomes

    def capture(probabilities: Any, *, seed128: int, shots: int) -> tuple[np.ndarray, np.ndarray]:
        """Record real sampler inputs and outputs without changing either."""
        outcomes, observed = original(probabilities, seed128=seed128, shots=shots)
        seeds.update(seed128.to_bytes(16, "little"))
        counts.update(np.asarray(observed, dtype="<u4").tobytes())
        samples.append(shots)
        return outcomes, observed

    monkeypatch.setattr(quantum_vqc_120, "sample_vqc120_outcomes", capture)
    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=SOURCE)
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    summary = json.loads((result / "shots/summary.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert provenance["vqc120_data"] == _expected_data(config.experiment.seed)
    assert summary["vqc120_shot_evidence"] == {
        "format_version": "cat_vqc120_shot_evidence_v1",
        "evaluation_count": len(samples),
        "seed_digest_sha256": seeds.hexdigest(),
        "outcome_count_digest_sha256": counts.hexdigest(),
    }
    assert len(samples) == summary["quantum_total_circuit_evaluations"]
    assert sum(samples) == summary["quantum_total_shots"]
    assert summary["quantum_validation_circuit_evaluations"] == 32
