"""Check explicit held-out producer bindings before result reuse."""

import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments import runner
from experiments.config import ConfigError
from experiments.outputs import ExistingResultError
from experiments.errors import DataError, EvidenceIntegrityError
from experiments.outputs import _finalize_ordinary_status, initial_ordinary_status, sha256_file
from experiments.workloads.mnist import _model_state_sha256


@pytest.fixture
def producer(tmp_path: Path) -> tuple[Path, dict[str, dict[str, str]]]:
    """Create a completed producer with a nested indexed snapshot and prepared data."""
    root = tmp_path / "producer"
    snapshot = root / "snapshots/nested/epoch_001.pt"
    snapshot.parent.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[2]
    source = "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
    paths = [f"MNIST/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.encode())
    digests = {path: sha256_file(tmp_path / path) for path in paths}
    prepared = tmp_path / "MNIST/provenance.json"
    prepared.write_text(json.dumps({"dataset": "mnist", "downloaded_file_digests": digests}), encoding="utf-8")
    paths.append("MNIST/provenance.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{
        "name": "mnist", "revision": "torchvision-mnist-test", "relative_paths": paths,
        "sha256": {path: sha256_file(tmp_path / path) for path in paths}}]}), encoding="utf-8")
    text = (repo / source).read_text(encoding="utf-8")
    text = text.replace('prepared_manifest = "data/manifest.json"',
                        f'prepared_manifest = "{manifest.relative_to(repo).as_posix()}"')
    text = text.replace('root = "data"', f'root = "{tmp_path.relative_to(repo).as_posix()}"')
    resolved = root / "resolved.toml"
    resolved.write_text(text, encoding="utf-8")
    digest = sha256_file(resolved)
    state = {"linear.weight": torch.zeros((10, 784)), "linear.bias": torch.zeros(10)}
    model_digest = _model_state_sha256(state)
    torch.save({"format": "cat_heldout_model_snapshot", "producer_seed": 0, "snapshot_epoch": 1,
                "completed_optimizer_steps": 235, "producer_resolved_toml_sha256": digest,
                "model_state_sha256": model_digest, "model_state_dict": state}, snapshot)
    provenance = {"seed": 0, "source_config": source, "resolved_toml_sha256": digest,
                  "execution_identity": {"prepared_data_manifest_sha256": sha256_file(manifest)},
                  "downloaded_file_digests": digests,
                  "vision_raw_data_identity": {"dataset": "MNIST", "manifest_sha256": sha256_file(manifest),
                                               "raw_sha256": dict(digests)}}
    (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    index = root / "snapshots/index.json"
    index.write_text(json.dumps({"format_version": "cat_heldout_snapshot_index_v1", "producer_seed": 0,
        "source_config": source, "resolved_toml_sha256": digest, "snapshots": [{"snapshot_epoch": 1,
        "completed_optimizer_steps": 235, "path": "snapshots/nested/epoch_001.pt", "byte_length": snapshot.stat().st_size,
        "sha256": sha256_file(snapshot), "model_state_sha256": model_digest}]}), encoding="utf-8")
    provenance["heldout_snapshot_index"] = {"path": "snapshots/index.json", "sha256": sha256_file(index)}
    (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    _finalize_ordinary_status(root, initial_ordinary_status(), state="completed", completed_global_step=2349)
    return root, {"producer_snapshot_index": {"path": index.relative_to(repo).as_posix(),
                  "sha256": sha256_file(index), "producer_resolved_toml_sha256": digest}}


@pytest.mark.parametrize("damage", ["missing_status", "missing_index", "missing_provenance", "missing_resolved",
    "status_json", "status_object", "provenance_json", "provenance_object", "resolved_toml",
    "index_record_missing", "index_record_path", "index_record_digest"])
def test_producer_evidence_errors_at_both_boundaries(
        producer: tuple[Path, dict[str, dict[str, str]]], damage: str,
        ) -> None:
    """Both boundaries classify absent and invalid producer evidence consistently."""
    from experiments.workloads import mnist
    root, binding = producer
    index = root / "snapshots/index.json"
    snapshot = root / "snapshots/nested/epoch_001.pt"
    config = SimpleNamespace(experiment=SimpleNamespace(seed=0),
                             diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(snapshot_epoch=1)))
    paths = {"missing_status": root / "status.json", "missing_index": index,
             "missing_provenance": root / "provenance.json", "missing_resolved": root / "resolved.toml"}
    if damage in paths:
        paths[damage].unlink()
    elif damage.startswith("status_"):
        (root / "status.json").write_text("{" if damage == "status_json" else "[]", encoding="utf-8")
    elif damage.startswith("provenance_"):
        (root / "provenance.json").write_text("{" if damage == "provenance_json" else "[]", encoding="utf-8")
    elif damage == "resolved_toml":
        (root / "resolved.toml").write_text("[", encoding="utf-8")
    else:
        path = root / "provenance.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        if damage == "index_record_missing":
            del value["heldout_snapshot_index"]
        elif damage == "index_record_path":
            value["heldout_snapshot_index"]["path"] = "snapshots/other.json"
        else:
            value["heldout_snapshot_index"]["sha256"] = "0" * 64
        path.write_text(json.dumps(value), encoding="utf-8")
    error = DataError if damage.startswith("missing_") else EvidenceIntegrityError
    message = "^heldout snapshot missing$" if damage.startswith("missing_") else "^heldout snapshot mismatch$"
    with pytest.raises(error, match=message):
        runner._heldout_snapshot_binding(config, binding)
    with pytest.raises(error, match=message):
        mnist._load_and_verify_producer(config, snapshot, index, binding["producer_snapshot_index"]["sha256"])


def test_existing_heldout_result_requires_producer_binding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A reusable result cannot bypass the explicit producer binding."""

    result = tmp_path / "existing"
    result.mkdir()
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    calls: list[Path] = []

    def reuse(path: Path, **kwargs: Any) -> Path:
        """Record an attempt to reuse the existing result."""
        calls.append(path)
        return path

    monkeypatch.setattr(runner, "verify_diagnostic_reusable_or_block", reuse)
    with pytest.raises(ConfigError, match="producer_snapshot_index"):
        runner.run_experiment(
            "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml",
            "outputs/notebooks/use_cases/heldout_linear_mnist",
        )
    assert calls == []


@pytest.mark.parametrize("changed", [None, "path", "sha256", "producer_resolved_toml_sha256"])
def test_existing_heldout_result_matches_supplied_binding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str | None,
        producer: tuple[Path, dict[str, dict[str, str]]],
        ) -> None:
    """Reuse only when the supplied producer identity equals the stored identity."""

    result = tmp_path / "existing"
    result.mkdir()
    _, binding = producer
    row = binding["producer_snapshot_index"]
    stored = {"producer_snapshot_index": row.copy()}
    (result / runner.INPUT_BINDINGS_FILENAME).write_text(json.dumps(stored), encoding="utf-8")
    supplied = {"producer_snapshot_index": row.copy()}
    if changed == "path":
        supplied["producer_snapshot_index"][changed] = "outputs/other/snapshots/index.json"
    elif changed is not None:
        supplied["producer_snapshot_index"][changed] = "c" * 64
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    monkeypatch.setattr(runner, "verify_diagnostic_reusable_or_block", lambda path, **kwargs: path)

    def run() -> Path:
        """Run the held-out config with its explicit producer binding."""
        return runner.run_experiment(
            "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml",
            "outputs/notebooks/use_cases/heldout_linear_mnist",
            artifact_bindings=supplied,
        )

    if changed is None:
        assert run() == result
    else:
        with pytest.raises(ExistingResultError, match="binding"):
            run()


def test_missing_producer_index_reports_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing bound index is missing evidence, not a digest mismatch."""
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    binding = {"producer_snapshot_index": {"path": "producer/snapshots/index.json", "sha256": "a" * 64}}
    with pytest.raises(DataError, match="^heldout snapshot missing$"):
        runner._heldout_snapshot_binding(SimpleNamespace(), binding)


def test_reuse_rechecks_missing_producer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching binding strings do not replace verification of the producer."""
    result = tmp_path / "existing"
    result.mkdir()
    binding = {"producer_snapshot_index": {"path": "outputs/producer/snapshots/index.json",
               "sha256": "a" * 64, "producer_resolved_toml_sha256": "b" * 64}}
    (result / runner.INPUT_BINDINGS_FILENAME).write_text(json.dumps(binding), encoding="utf-8")
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    monkeypatch.setattr(runner, "verify_diagnostic_reusable_or_block", lambda path, **kwargs: path)
    with pytest.raises(DataError, match="^heldout snapshot missing$"):
        runner.run_experiment("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml",
                              "outputs/notebooks/use_cases/heldout_linear_mnist", artifact_bindings=binding)


def test_index_entry_authenticates_the_parsed_bytes(tmp_path: Path) -> None:
    """Reject index content that differs from the supplied digest."""
    index = tmp_path / "index.json"
    index.write_text('{"snapshots": []}', encoding="utf-8")
    digest = hashlib.sha256(b"different index").hexdigest()
    with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$"):
        runner.heldout_index_entry(index, seed=0, epoch=1, resolved_digest="a" * 64,
                                   source_config="config", index_sha256=digest)


def test_resolved_replacement_after_validation_keeps_authenticated_config(
        producer: tuple[Path, dict[str, dict[str, str]]], monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A replacement after parsing cannot alter the digest of the parsed config."""
    root, binding = producer
    resolved = root / "resolved.toml"
    original = runner.validate_resolved_config
    def replace_after_validation(document: Any, **kwargs: Any) -> Any:
        config = original(document, **kwargs)
        resolved.write_text("[experiment]\nseed = 9\n", encoding="utf-8")
        return config
    monkeypatch.setattr(runner, "validate_resolved_config", replace_after_validation)
    _, _, config, digest = runner.heldout_producer_evidence(
        root / "snapshots/index.json", binding["producer_snapshot_index"]["sha256"]
    )
    assert config.experiment.seed == 0
    assert digest == binding["producer_snapshot_index"]["producer_resolved_toml_sha256"]


@pytest.mark.parametrize("metadata", ["manifest", "prepared"])
def test_prepared_metadata_replacement_uses_authenticated_bytes(
        producer: tuple[Path, dict[str, dict[str, str]]], monkeypatch: pytest.MonkeyPatch,
        metadata: str,
        ) -> None:
    """Replacement after a read cannot change the metadata being validated."""
    from experiments.workloads import mnist
    root, binding = producer
    _, provenance, config, _ = runner.heldout_producer_evidence(
        root / "snapshots/index.json", binding["producer_snapshot_index"]["sha256"]
    )
    repo = Path(__file__).resolve().parents[2]
    target = (repo / config.data.prepared_manifest if metadata == "manifest" else
              repo / config.data.root / "MNIST/provenance.json")
    original_hash = mnist.sha256_file
    original_read = Path.read_bytes
    replaced = False

    def replace_after_hash(path: Path) -> str:
        nonlocal replaced
        digest = original_hash(path)
        if Path(path).resolve() == target.resolve():
            target.write_bytes(b'{}')
            replaced = True
        return digest

    def replace_after_read(path: Path) -> bytes:
        nonlocal replaced
        data = original_read(path)
        if Path(path).resolve() == target.resolve():
            target.write_bytes(b'{}')
            replaced = True
        return data

    monkeypatch.setattr(mnist, "sha256_file", replace_after_hash)
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        mnist._verify_heldout_data(config, provenance)
    assert replaced


def test_reuse_rejects_replaced_resolved_and_provenance_after_binding_check(
        producer: tuple[Path, dict[str, dict[str, str]]], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Recheck the supplied producer digest after reuse validates the binding."""
    root, binding = producer
    result = tmp_path / "existing"
    result.mkdir()
    (result / runner.INPUT_BINDINGS_FILENAME).write_text(json.dumps(binding), encoding="utf-8")
    original = runner._heldout_snapshot_binding
    def replace_after_binding(config: Any, bindings: Any) -> Path:
        snapshot = original(config, bindings)
        resolved = root / "resolved.toml"
        resolved.write_text(resolved.read_text(encoding="utf-8").replace("batch_size = 256", "batch_size = 128"), encoding="utf-8")
        path = root / "provenance.json"
        provenance = json.loads(path.read_text(encoding="utf-8"))
        provenance["resolved_toml_sha256"] = sha256_file(resolved)
        path.write_text(json.dumps(provenance), encoding="utf-8")
        return snapshot
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    monkeypatch.setattr(runner, "verify_diagnostic_reusable_or_block", lambda path, **kwargs: path)
    monkeypatch.setattr(runner, "_heldout_snapshot_binding", replace_after_binding)
    with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$"):
        runner.run_experiment("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml",
                              "outputs/notebooks/use_cases/heldout_linear_mnist", artifact_bindings=binding)


@pytest.mark.parametrize("changed", ["index", "snapshot", "data"])
def test_reuse_rejects_replaced_producer_evidence(
        producer: tuple[Path, dict[str, dict[str, str]]], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, changed: str,
        ) -> None:
    """Reject changed consumed evidence even when the supplied binding is unchanged."""
    root, binding = producer
    result = tmp_path / "existing"
    result.mkdir()
    (result / runner.INPUT_BINDINGS_FILENAME).write_text(json.dumps(binding), encoding="utf-8")
    targets = {"index": root / "snapshots/index.json", "snapshot": root / "snapshots/nested/epoch_001.pt",
               "data": tmp_path / "MNIST/raw/train-labels-idx1-ubyte"}
    targets[changed].write_bytes(b"replacement")
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(runner, "collect_ordinary_execution_identity", lambda **kwargs: {})
    monkeypatch.setattr(runner, "verify_diagnostic_reusable_or_block", lambda path, **kwargs: path)
    with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$"):
        runner.run_experiment("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml",
                              "outputs/notebooks/use_cases/heldout_linear_mnist", artifact_bindings=binding)
