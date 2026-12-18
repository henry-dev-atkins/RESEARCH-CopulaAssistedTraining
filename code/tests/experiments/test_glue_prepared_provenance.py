"""CPU checks for GLUE prepared-file provenance at the ordinary worker boundary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experiments import measurements, outputs, runner, training
from experiments.workloads import _reference, glue


def _manifest(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Create an isolated GLUE manifest with actual hashes of small local files."""
    hashes: dict[str, str] = {}
    for relative in glue.GLUE_PREPARED_REQUIRED_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "glue/dataset_info.json":
            content = json.dumps({"dataset": glue.GLUE_DATASET, "dataset_revision": glue.GLUE_REVISION,
                                  "tasks": list(glue.GLUE_TASKS), "split_counts": {
                                      task: {"train": 1, "validation": 1} for task in glue.GLUE_TASKS
                                  }}).encode("utf-8")
        elif relative == "glue/bert-base-uncased-tokenizer.json":
            content = json.dumps({"checkpoint": glue.GLUE_BERT_CHECKPOINT,
                                  "tokenizer": glue.GLUE_BERT_CHECKPOINT,
                                  "checkpoint_revision": glue.GLUE_BERT_REVISION,
                                  "vocab_size": glue.BERT_VOCABULARY_SIZE}).encode("utf-8")
        else:
            content = relative.encode("utf-8")
        path.write_bytes(content)
        hashes[relative] = hashlib.sha256(content).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [
        {"name": "glue", "sha256": hashes}
    ]}), encoding="utf-8")
    return manifest, hashes


def _worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, protocol: str, manifest: Path,
            identity: Any, after_build: Any = None) -> tuple[Path, list[Any]]:
    """Run the real worker with CPU-only setup and training doubles."""
    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = outputs.initial_ordinary_status()
    config = SimpleNamespace(
        raw={}, source_config=Path("config.toml"), data=SimpleNamespace(prepared_manifest=manifest),
        experiment=SimpleNamespace(seed=0, device="cuda"),
        use_case=SimpleNamespace(protocol_id=protocol),
        training=SimpleNamespace(max_steps=1, epochs=1), cat=None,
    )
    metadata = outputs.OrdinaryTerminalMetadata(status=status, seed=0, device="cuda",
                                                 provenance={"execution_identity": identity})
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_, **__: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_, **__: metadata)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(_reference, "seed_process", lambda *_: None)
    workload = SimpleNamespace(metadata={}, train_loader=[object()], model=SimpleNamespace(),
                               _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]})

    def build(*args: Any, **kwargs: Any) -> Any:
        """Stand in for CUDA model setup and optionally change the manifest."""
        if after_build is not None:
            after_build()
        return workload

    monkeypatch.setattr(runner, "_build_workload", build)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_: 1)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", lambda *_, **__: SimpleNamespace())
    seen: list[Any] = []

    def train(**kwargs: Any) -> None:
        """Write the passed metadata with the actual ordinary provenance writer."""
        seen.append(kwargs["terminal_metadata"])
        outputs.write_provenance(result, kwargs["terminal_metadata"].provenance)

    monkeypatch.setattr(training, "run_training", train)
    runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical", source_config=resolved)
    return result, seen


@pytest.mark.parametrize("protocol", ["bert_glue_full", "bert_glue_houlsby_peft"])
def test_worker_writes_glue_prepared_file_digests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                  protocol: str) -> None:
    """Both routes place exact prepared file digests in written provenance."""
    manifest, hashes = _manifest(tmp_path)
    glue._verify_prepared_glue(tmp_path, manifest, task="sst2")
    identity = {"prepared_data_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    result, seen = _worker(monkeypatch, tmp_path, protocol, manifest, identity)
    provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    assert len(seen) == 1
    assert provenance["execution_identity"] == identity
    assert provenance["glue_prepared_file_sha256"] == hashes


@pytest.mark.parametrize("defect", ["missing_identity", "bad_identity", "missing_manifest", "changed_manifest",
                                    "malformed_json", "duplicate_entry", "missing_entry", "missing_digest",
                                    "invalid_digest"])
def test_worker_rejects_invalid_glue_digest_evidence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                     defect: str) -> None:
    """Malformed or changed prepared evidence fails before training."""
    manifest, _ = _manifest(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if defect == "duplicate_entry":
        payload["datasets"].append(payload["datasets"][0])
    elif defect == "missing_entry":
        payload["datasets"] = []
    elif defect == "missing_digest":
        del payload["datasets"][0]["sha256"][glue.GLUE_PREPARED_REQUIRED_FILES[0]]
    elif defect == "invalid_digest":
        payload["datasets"][0]["sha256"][glue.GLUE_PREPARED_REQUIRED_FILES[0]] = "not-a-sha256"
    manifest.write_text("{" if defect == "malformed_json" else json.dumps(payload), encoding="utf-8")
    identity: Any = {"prepared_data_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    if defect == "missing_identity":
        identity = {}
    elif defect == "bad_identity":
        identity = {"prepared_data_manifest_sha256": "bad"}

    def after_build() -> None:
        """Change or remove the manifest after identity collection."""
        if defect == "missing_manifest":
            manifest.rename(tmp_path / "moved-manifest.json")
        elif defect == "changed_manifest":
            manifest.write_text("{}", encoding="utf-8")

    with pytest.raises(runner.ConfigError):
        _worker(monkeypatch, tmp_path, "bert_glue_full", manifest, identity, after_build)
    assert not (tmp_path / "result" / "provenance.json").exists()
    assert outputs.load_ordinary_status(tmp_path / "result").state == "failed"


def test_unrelated_worker_does_not_require_glue_manifest(monkeypatch: pytest.MonkeyPatch,
                                                          tmp_path: Path) -> None:
    """A different protocol retains its existing provenance behaviour."""
    result, _ = _worker(monkeypatch, tmp_path, "movielens_dlrm", tmp_path / "absent.json", {})
    provenance = json.loads((result / "provenance.json").read_text(encoding="utf-8"))
    assert "glue_prepared_file_sha256" not in provenance
