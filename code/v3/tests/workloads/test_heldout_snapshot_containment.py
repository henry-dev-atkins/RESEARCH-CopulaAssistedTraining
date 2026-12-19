"""Host-only checks for the bound held-out snapshot path."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments import runner
from experiments.errors import DataError, EvidenceIntegrityError
from experiments.outputs import _finalize_ordinary_status, initial_ordinary_status, sha256_file
from experiments.workloads import mnist


@pytest.fixture
def evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Path, Path, dict[str, Any]]:
    """Create a completed producer inside the isolated pytest directory."""
    root = tmp_path / "producer"
    index_path = root / "snapshots" / "index.json"
    index_path.parent.mkdir(parents=True)
    snapshot = index_path.parent / "epoch_001.pt"
    snapshot.write_bytes(b"snapshot")
    source = "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
    resolved = root / "resolved.toml"
    raw_paths = [f"MNIST/raw/{name}" for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                 "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")]
    for relative in raw_paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    raw_digests = {path: sha256_file(tmp_path / path) for path in raw_paths}
    (tmp_path / "MNIST/provenance.json").write_text(json.dumps({"dataset": "mnist", "downloaded_file_digests": raw_digests}), encoding="utf-8")
    paths = raw_paths + ["MNIST/provenance.json"]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{"name": "mnist", "revision": "torchvision-mnist-test", "relative_paths": paths, "sha256": {path: sha256_file(tmp_path / path) for path in paths}}]}), encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    text = (runner.REPO_ROOT / source).read_text(encoding="utf-8")
    text = text.replace('prepared_manifest = "data/manifest.json"', f'prepared_manifest = "{manifest.relative_to(repo).as_posix()}"')
    text = text.replace('root = "data"', f'root = "{tmp_path.relative_to(repo).as_posix()}"')
    resolved.write_text(text, encoding="utf-8")
    digest = sha256_file(resolved)
    state = {"linear.weight": torch.zeros((10, 784)), "linear.bias": torch.zeros(10)}
    model_digest = mnist._model_state_sha256(state)
    payload = {"format": "cat_heldout_model_snapshot", "producer_seed": 0, "snapshot_epoch": 1,
               "completed_optimizer_steps": 235, "producer_resolved_toml_sha256": digest,
               "model_state_sha256": model_digest, "model_state_dict": state}
    (root / "provenance.json").write_text(json.dumps({"seed": 0, "source_config": source,
                                                       "resolved_toml_sha256": digest,
                                                       "execution_identity": {"prepared_data_manifest_sha256": sha256_file(manifest)},
                                                       "downloaded_file_digests": raw_digests,
                                                       "vision_raw_data_identity": {"dataset": "MNIST", "manifest_sha256": sha256_file(manifest), "raw_sha256": dict(raw_digests)}}), encoding="utf-8")
    index = {"format": "cat_snapshot_index", "producer_seed": 0,
             "source_config": source, "resolved_toml_sha256": digest,
             "snapshots": [{"epoch": 1, "step": 235, "completed_global_step": 235,
                            "path": "snapshots/epoch_001.pt", "byte_length": 8,
                            "sha256": sha256_file(snapshot), "model_state_sha256": model_digest}]}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["heldout_snapshot_index"] = {"path": "snapshots/index.json", "sha256": sha256_file(index_path)}
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    _finalize_ordinary_status(root, initial_ordinary_status(), state="completed", completed_global_step=2349)
    config = SimpleNamespace(experiment=SimpleNamespace(seed=0),
                             diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(snapshot_epoch=1)))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    return config, index_path, snapshot, payload


def set_path(index_path: Path, path: str) -> dict[str, dict[str, str]]:
    """Set the indexed path and return its explicit binding."""
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["path"] = path
    index_path.write_text(json.dumps(index), encoding="utf-8")
    provenance_path = index_path.parent.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["heldout_snapshot_index"]["sha256"] = sha256_file(index_path)
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    return {"producer_snapshot_index": {"path": index_path.relative_to(index_path.parent.parent.parent).as_posix(),
            "sha256": sha256_file(index_path), "producer_resolved_toml_sha256": index["resolved_toml_sha256"]}}


def watch_hashes(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Path], list[Path]]:
    """Record runner and workload hashes while preserving real metadata hashing."""
    runner_paths: list[Path] = []
    workload_paths: list[Path] = []
    original = sha256_file

    def record_runner(path: Path) -> str:
        """Record one runner hash and calculate the real digest."""
        runner_paths.append(Path(path))
        return original(path)

    def record_workload(path: Path) -> str:
        """Record one workload hash and calculate the real digest."""
        workload_paths.append(Path(path))
        return original(path)

    monkeypatch.setattr(runner, "sha256_file", record_runner)
    monkeypatch.setattr(mnist, "sha256_file", record_workload)
    return runner_paths, workload_paths


def watch_escape_reads(monkeypatch: pytest.MonkeyPatch, forbidden: set[Path]) -> list[Path]:
    """Record attempts to open either the escaping link or its target."""

    import builtins

    attempted: list[Path] = []
    builtin_open = builtins.open
    path_open = Path.open

    def record_builtin(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, Path)) and Path(path) in forbidden:
            attempted.append(Path(path))
        return builtin_open(path, *args, **kwargs)

    def record_path(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path in forbidden:
            attempted.append(path)
        return path_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", record_builtin)
    monkeypatch.setattr(Path, "open", record_path)
    return attempted


def test_runner_rejects_escaping_snapshot_before_hash(evidence: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a resolved escape before the runner hashes the snapshot."""
    config, index, snapshot, _ = evidence
    binding = set_path(index, "snapshots/escape.pt")
    original = Path.resolve
    escape = index.parent / "escape.pt"
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **kw: snapshot.parent.parent.parent / "outside.pt"
                        if self == escape else original(self, *a, **kw))
    runner_hashes, _ = watch_hashes(monkeypatch)
    reads = watch_escape_reads(monkeypatch, {escape, snapshot.parent.parent.parent / "outside.pt"})
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        runner._heldout_snapshot_binding(config, binding)
    assert runner_hashes == []
    assert reads == []


def test_workload_rejects_escaping_snapshot_before_load(evidence: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a resolved escape before loading the snapshot."""
    config, index, snapshot, _ = evidence
    set_path(index, "snapshots/escape.pt")
    original = Path.resolve
    escape = index.parent / "escape.pt"
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **kw: snapshot.parent.parent.parent / "outside.pt"
                        if self == escape else original(self, *a, **kw))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("snapshot loaded"))
    _, workload_hashes = watch_hashes(monkeypatch)
    reads = watch_escape_reads(monkeypatch, {escape, snapshot.parent.parent.parent / "outside.pt"})
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        mnist._load_and_verify_producer(config, escape, index, sha256_file(index))
    assert workload_hashes == []
    assert reads == []


@pytest.mark.parametrize("path", ["", "../escape.pt", "snapshots/../escape.pt", "/escape.pt",
                                   "C:escape.pt", "C:/escape.pt", "\\escape.pt", "\\\\server\\share\\x.pt"])
def test_rejects_nonrelative_paths(evidence: Any, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Reject each invalid path form at both producer boundaries."""
    config, index, snapshot, _ = evidence
    binding = set_path(index, path)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("snapshot loaded"))
    runner_hashes, workload_hashes = watch_hashes(monkeypatch)
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        runner._heldout_snapshot_binding(config, binding)
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        mnist._load_and_verify_producer(config, snapshot, index, sha256_file(index))
    assert runner_hashes == []
    assert workload_hashes == []


@pytest.mark.parametrize("nested", [False, True])
def test_nested_contained_snapshot_uses_bound_index(evidence: Any, monkeypatch: pytest.MonkeyPatch, nested: bool) -> None:
    """Verify ordinary and nested snapshots using the same explicit index."""
    config, index, snapshot, payload = evidence
    if nested:
        target = snapshot.parent / "nested" / snapshot.name
        target.parent.mkdir()
        target.write_bytes(snapshot.read_bytes())
    else:
        target = snapshot
    binding = set_path(index, target.relative_to(index.parent.parent).as_posix())
    bound = runner._heldout_snapshot_binding(config, binding)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: payload)
    assert mnist._load_and_verify_producer(config, bound, index, sha256_file(index))["snapshot"] is payload


def test_index_replacement_after_read_keeps_authenticated_bytes(evidence: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A replacement after the read cannot change the selected index record."""
    config, index, snapshot, _ = evidence
    binding = set_path(index, "snapshots/epoch_001.pt")
    original = Path.read_bytes
    def replace_after_read(path: Path) -> bytes:
        data = original(path)
        if path == index:
            path.write_text('{"snapshots": []}', encoding="utf-8")
        return data
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    assert runner._heldout_snapshot_binding(config, binding) == snapshot


def test_snapshot_replacement_after_read_loads_authenticated_bytes(evidence: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the original authenticated bytes when the path changes after reading."""
    config, index, snapshot, payload = evidence
    digest = sha256_file(index)
    original = Path.read_bytes
    def replace_after_read(path: Path) -> bytes:
        data = original(path)
        if path == snapshot:
            path.write_bytes(b"replacement")
        return data
    def load(stream: Any, **kwargs: Any) -> dict[str, Any]:
        assert stream.getvalue() == b"snapshot"
        return payload
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    monkeypatch.setattr(torch, "load", load)
    assert mnist._load_and_verify_producer(config, snapshot, index, digest)["snapshot"] is payload


def test_bound_index_reaches_verifier_through_runner_and_evaluator(
        evidence: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Pass a nested snapshot and its bound index through both real entry points."""
    config, index, snapshot, payload = evidence
    config.use_case = SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist")
    target = snapshot.parent / "nested" / snapshot.name
    target.parent.mkdir()
    target.write_bytes(snapshot.read_bytes())
    binding = set_path(index, target.relative_to(index.parent.parent).as_posix())
    bound = runner._heldout_snapshot_binding(config, binding)
    verifier = mnist._load_and_verify_producer
    verified_indices: list[Path] = []
    sentinel = RuntimeError("verified before model setup")

    def verify(config: Any, path: Path, index_path: Path, digest: str) -> dict[str, Any]:
        """Record the actual index after real producer verification succeeds."""
        result = verifier(config, path, index_path, digest)
        verified_indices.append(index_path)
        return result

    def stop_after_verification(config: Any) -> None:
        """Stop before model setup and any CUDA allocation."""
        raise sentinel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: payload)
    monkeypatch.setattr(mnist, "_load_and_verify_producer", verify)
    monkeypatch.setattr(mnist, "_seed_process", stop_after_verification)
    with pytest.raises(RuntimeError) as caught:
        runner._run_heldout_gradient_diagnostic(config=config, result_dir=tmp_path, metadata=None,
                                               path=bound, index_path=index,
                                               index_sha256=binding["producer_snapshot_index"]["sha256"],
                                               include_bindings=False)
    assert caught.value is sentinel
    assert verified_indices == [index]


def test_runner_missing_contained_snapshot_raises_data_error(evidence: Any) -> None:
    """Preserve the runner's missing-snapshot error."""
    config, index, _, _ = evidence
    binding = set_path(index, "snapshots/missing.pt")
    with pytest.raises(DataError, match="heldout snapshot missing"):
        runner._heldout_snapshot_binding(config, binding)


def test_workload_missing_contained_snapshot_raises_data_error(evidence: Any) -> None:
    """Report the workload's missing-snapshot error."""
    config, index, _, _ = evidence
    set_path(index, "snapshots/missing.pt")
    with pytest.raises(DataError, match="heldout snapshot missing"):
        mnist._load_and_verify_producer(config, index.parent / "missing.pt", index, sha256_file(index))


def test_real_escaping_link_is_rejected(evidence: Any, tmp_path: Path) -> None:
    """Reject a real link when link creation is permitted."""
    config, index, _, _ = evidence
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"snapshot")
    link = index.parent / "escape.pt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("file link creation is unavailable")
    binding = set_path(index, "snapshots/escape.pt")
    with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
        runner._heldout_snapshot_binding(config, binding)


@pytest.mark.parametrize("damage", [
    "json", "object", "missing_rows", "null_rows", "nonlist_rows", "nonmapping_row",
    "missing_epoch", "string_epoch", "bool_epoch", "float_epoch", "other_bad_row", "duplicate",
    "missing_seed", "bool_seed", "float_seed", "string_seed", "missing_length", "string_length",
    "bool_length", "float_length", "zero_length", "missing_path", "bad_path", "missing_file_hash",
    "bad_file_hash", "missing_state_hash", "bad_state_hash", "missing_steps", "bool_steps",
    "string_steps", "zero_steps", "bad_resolved_hash", "bad_source", "bad_format",
])
def test_malformed_index_rejected_at_both_boundaries(
        evidence: Any, monkeypatch: pytest.MonkeyPatch, damage: str,
        ) -> None:
    """Reject malformed indexed evidence before snapshot deserialisation."""
    config, index_path, snapshot, _ = evidence
    index = json.loads(index_path.read_text(encoding="utf-8"))
    row = index["snapshots"][0]
    if damage == "json":
        index_path.write_text("{", encoding="utf-8")
    else:
        if damage == "object": index = []
        elif damage == "missing_rows": index.pop("snapshots")
        elif damage == "null_rows": index["snapshots"] = None
        elif damage == "nonlist_rows": index["snapshots"] = {}
        elif damage == "nonmapping_row": index["snapshots"] = [None]
        elif damage == "missing_epoch": row.pop("epoch")
        elif damage in {"string_epoch", "bool_epoch", "float_epoch"}:
            row["epoch"] = {"string_epoch": "1", "bool_epoch": True, "float_epoch": 1.0}[damage]
        elif damage == "other_bad_row": index["snapshots"].append({"epoch": "bad"})
        elif damage == "duplicate": index["snapshots"].append(dict(row))
        elif damage == "missing_seed": index.pop("producer_seed")
        elif damage in {"bool_seed", "float_seed", "string_seed"}:
            index["producer_seed"] = {"bool_seed": False, "float_seed": 0.0, "string_seed": "0"}[damage]
        elif damage.startswith("missing_"):
            row.pop({"missing_length": "byte_length", "missing_path": "path", "missing_file_hash": "sha256",
                     "missing_state_hash": "model_state_sha256", "missing_steps": "step"}[damage])
        elif damage in {"string_length", "bool_length", "float_length", "zero_length"}:
            row["byte_length"] = {"string_length": "8", "bool_length": True, "float_length": 8.0, "zero_length": 0}[damage]
        elif damage == "bad_path": row["path"] = []
        elif damage == "bad_file_hash": row["sha256"] = []
        elif damage == "bad_state_hash": row["model_state_sha256"] = "x" * 64
        elif damage in {"bool_steps", "string_steps", "zero_steps"}:
            row["step"] = {"bool_steps": True, "string_steps": "235", "zero_steps": 0}[damage]
        elif damage == "bad_resolved_hash": index["resolved_toml_sha256"] = []
        elif damage == "bad_source": index["source_config"] = []
        elif damage == "bad_format": index["format"] = []
        index_path.write_text(json.dumps(index), encoding="utf-8")
    binding = {"producer_snapshot_index": {"path": index_path.relative_to(index_path.parent.parent.parent).as_posix(),
               "sha256": sha256_file(index_path), "producer_resolved_toml_sha256": sha256_file(index_path.parent.parent / "resolved.toml")}}
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("snapshot loaded"))
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        runner._heldout_snapshot_binding(config, binding)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist._load_and_verify_producer(config, snapshot, index_path, sha256_file(index_path))


@pytest.mark.parametrize("malformed", [True, False])
def test_worker_dispatch_records_invalid_index_failure(
        evidence: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malformed: bool,
        ) -> None:
    """Exercise real worker dispatch and failure status with a bound producer index."""
    from experiments.outputs import initial_diagnostic_status, load_diagnostic_status

    config, index, snapshot, _ = evidence
    config.diagnostic.kind = "heldout_gradient"
    if malformed:
        document = json.loads(index.read_text(encoding="utf-8"))
        document["snapshots"][0]["epoch"] = "bad"
        index.write_text(json.dumps(document), encoding="utf-8")
    binding = {"producer_snapshot_index": {"path": index.relative_to(tmp_path).as_posix(),
               "sha256": sha256_file(index), "producer_resolved_toml_sha256": sha256_file(index.parent.parent / "resolved.toml")}}
    result = tmp_path / "consumer"
    result.mkdir()
    sentinel = RuntimeError("dispatch reached")
    calls: list[str] = []
    def dispatch(**kwargs: Any) -> None:
        calls.append("dispatch")
        assert kwargs["path"] == snapshot
        raise sentinel
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *args: initial_diagnostic_status())
    monkeypatch.setattr(runner, "load_toml", lambda *args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(runner, "_load_bindings", lambda *args: binding)
    monkeypatch.setattr(runner, "_diagnostic_terminal_metadata", lambda *args: None)
    monkeypatch.setattr(runner, "_run_heldout_gradient_diagnostic", dispatch)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("snapshot loaded"))
    if malformed:
        with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
            runner.run_worker(resolved_toml=tmp_path / "consumer.toml", result_dir=result, evidence_mode="canonical")
        status = load_diagnostic_status(result)
        assert status.state == "failed"
        assert status.failure_stage == "data"
        assert status.exception_type in {"EvidenceIntegrityError", "ValueError"}
        assert status.exception_message == "heldout snapshot mismatch"
        assert calls == []
    else:
        with pytest.raises(RuntimeError, match=r"^dispatch reached$"):
            runner.run_worker(resolved_toml=tmp_path / "consumer.toml", result_dir=result, evidence_mode="canonical")
        assert calls == ["dispatch"]


@pytest.mark.parametrize("missing", [False, True])
def test_valid_multi_epoch_index_selection(evidence: Any, monkeypatch: pytest.MonkeyPatch, missing: bool) -> None:
    """Accept a valid index and preserve missing-selected-epoch classification."""
    config, index_path, snapshot, payload = evidence
    index = json.loads(index_path.read_text(encoding="utf-8"))
    second = dict(index["snapshots"][0], epoch=2, step=470, completed_global_step=470)
    index["snapshots"].append(second)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    provenance_path = index_path.parent.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["heldout_snapshot_index"]["sha256"] = sha256_file(index_path)
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    binding = {"producer_snapshot_index": {"path": index_path.relative_to(index_path.parent.parent.parent).as_posix(),
               "sha256": sha256_file(index_path), "producer_resolved_toml_sha256": index["resolved_toml_sha256"]}}
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    if missing:
        config.diagnostic.heldout_gradient.snapshot_epoch = 3
        with pytest.raises(DataError, match=r"^heldout snapshot missing$"):
            runner._heldout_snapshot_binding(config, binding)
        with pytest.raises(DataError, match=r"^heldout snapshot missing$"):
            mnist._load_and_verify_producer(config, snapshot, index_path, sha256_file(index_path))
    else:
        assert runner._heldout_snapshot_binding(config, binding) == snapshot
        assert mnist._load_and_verify_producer(config, snapshot, index_path, sha256_file(index_path))["snapshot"] is payload
