"""Host checks for held-out producer identity before snapshot loading."""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import load_toml, validate_resolved_config
from experiments.errors import EvidenceIntegrityError
from experiments.outputs import _finalize_ordinary_status, initial_ordinary_status, sha256_file
from experiments.workloads import mnist


ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"


def _write_bound_index(path: Path, index: Any) -> None:
    """Write an index and its matching producer provenance digest."""
    path.write_text(json.dumps(index), encoding="utf-8")
    provenance_path = path.parent.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["heldout_snapshot_index"] = {"path": "snapshots/index.json", "sha256": sha256_file(path)}
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")


def _producer_evidence(
    tmp_path: Path, mutation: tuple[str, str] | None = None, *, subset: bool = False,
) -> tuple[Any, Path, dict[str, Any]]:
    """Write a self-consistent producer package under the test directory."""
    producer = tmp_path / "producer"
    snapshot = producer / "snapshots" / "epoch_001.pt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"host-only-snapshot")
    manifest = tmp_path / "manifest.json"
    raw_names = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                 "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")
    raw_paths = [f"MNIST/raw/{name}" for name in raw_names]
    for relative in raw_paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    raw_digests = {relative: sha256_file(tmp_path / relative) for relative in raw_paths}
    prepared = tmp_path / "MNIST/provenance.json"
    prepared.write_text(json.dumps({"dataset": "mnist", "downloaded_file_digests": raw_digests,
                                    "train_examples": 60000, "test_examples": 10000,
                                    "torchvision_version": "test"}), encoding="utf-8")
    paths = raw_paths + ["MNIST/provenance.json"]
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{
        "name": "mnist", "revision": "torchvision-mnist-test", "relative_paths": paths,
        "sha256": {path: sha256_file(tmp_path / path) for path in paths},
    }]}), encoding="utf-8")
    text = (ROOT / SOURCE_CONFIG).read_text(encoding="utf-8")
    manifest_relative = manifest.resolve().relative_to(ROOT).as_posix()
    root_relative = tmp_path.resolve().relative_to(ROOT).as_posix()
    text = text.replace('prepared_manifest = "data/manifest.json"', f'prepared_manifest = "{manifest_relative}"')
    text = text.replace('root = "data"', f'root = "{root_relative}"')
    text = text.replace("num_workers = 4", "num_workers = 0").replace("pin_memory = true", "pin_memory = false")
    if mutation is not None:
        old, new = mutation
        assert text.count(old) == 1
        text = text.replace(old, new)
    if subset:
        text += '\n[data.subset]\ntrain_examples = 257\nval_examples = 257\nselection = "first_after_seeded_shuffle"\n'
    resolved = producer / "resolved.toml"
    resolved.write_text(text, encoding="utf-8")
    parsed = validate_resolved_config(load_toml(resolved), source_config=resolved)
    if subset:
        assert parsed.data.subset is not None
        assert parsed.data.subset.train_examples == 257
    digest = sha256_file(resolved)
    state = {
        "linear.weight": torch.zeros((10, 784), device="cpu"),
        "linear.bias": torch.zeros((10,), device="cpu"),
    }
    model_digest = mnist._model_state_sha256(state)
    steps_per_epoch = 2 if subset else 235
    payload = {
        "format": "cat_heldout_model_snapshot",
        "producer_seed": 0,
        "snapshot_epoch": 1,
        "completed_optimizer_steps": steps_per_epoch,
        "producer_resolved_toml_sha256": digest,
        "model_state_sha256": model_digest,
        "model_state_dict": state,
    }
    provenance = {"source_config": SOURCE_CONFIG, "resolved_toml_sha256": digest, "seed": 0,
                  "execution_identity": {"prepared_data_manifest_sha256": sha256_file(manifest)},
                  "downloaded_file_digests": raw_digests,
                  "vision_raw_data_identity": {"dataset": "MNIST", "manifest_sha256": sha256_file(manifest),
                                               "raw_sha256": dict(raw_digests)}}
    (producer / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    index = {
        "format_version": "cat_heldout_snapshot_index_v1",
        "producer_seed": 0,
        "source_config": SOURCE_CONFIG,
        "resolved_toml_sha256": digest,
        "snapshots": [{
            "snapshot_epoch": 1,
            "completed_optimizer_steps": steps_per_epoch,
            "path": "snapshots/epoch_001.pt",
            "byte_length": snapshot.stat().st_size,
            "sha256": sha256_file(snapshot),
            "model_state_sha256": model_digest,
        }],
    }
    (snapshot.parent / "index.json").write_text(json.dumps(index), encoding="utf-8")
    provenance["heldout_snapshot_index"] = {"path": "snapshots/index.json", "sha256": sha256_file(snapshot.parent / "index.json")}
    (producer / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    _finalize_ordinary_status(producer, initial_ordinary_status(), state="completed",
                              completed_global_step=10 * steps_per_epoch - 1)
    consumer = SimpleNamespace(
        experiment=SimpleNamespace(seed=0),
        diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(snapshot_epoch=1)),
    )
    return consumer, snapshot, payload


@pytest.mark.parametrize("mutation", [
    ('name = "linear_classifier"', 'name = "mlp"'),
    ("input_dim = 784", "input_dim = 785"),
    ("output_dim = 10", "output_dim = 11"),
    ("hidden_dims = []", "hidden_dims = [32]"),
    ('activation = "none"', 'activation = "relu"'),
    ("bias = true", "bias = false"),
    ('dataset = "MNIST"', 'dataset = "FashionMNIST"'),
    ('loss = "cross_entropy"', 'loss = "mse"'),
], ids=["name", "input_dim", "output_dim", "hidden_dims", "activation", "bias", "dataset", "loss"])
def test_rejects_wrong_producer_model_or_dataset_before_snapshot_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: tuple[str, str],
) -> None:
    """Reject validly parsed wrong identities before deserialising the snapshot."""
    consumer, snapshot, _ = _producer_evidence(tmp_path, mutation)
    calls: list[tuple[Any, ...]] = []

    def forbidden_load(*args: Any, **kwargs: Any) -> None:
        """Record an unexpected deserialisation attempt."""
        calls.append(args)
        raise AssertionError("snapshot load reached for wrong producer identity")

    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json", sha256_file(snapshot.parent / "index.json"))
    assert calls == []


@pytest.mark.parametrize("subset", [False, True], ids=["full_dataset", "bounded_subset"])
def test_valid_producer_reaches_snapshot_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subset: bool,
) -> None:
    """Accept a valid producer and verify its controlled snapshot payload."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=subset)
    calls: list[tuple[Path, dict[str, Any]]] = []

    def fake_load(path: Path, **kwargs: Any) -> dict[str, Any]:
        """Return the matching CPU state without accessing CUDA."""
        calls.append((path, kwargs))
        return payload

    monkeypatch.setattr(torch, "load", fake_load)
    result = mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json", sha256_file(snapshot.parent / "index.json"))
    assert len(calls) == 1
    assert calls[0][0].getvalue() == snapshot.read_bytes()
    assert calls[0][1] == {"map_location": "cuda", "weights_only": True}
    assert result["snapshot"] is payload
    assert result["config"].model.input_dim == 784
    assert result["config"].data.dataset == "MNIST"
    if subset:
        assert result["config"].data.subset.train_examples == 257
        assert result["config"].data.subset.val_examples == 257
        assert result["config"].data.subset.selection == "first_after_seeded_shuffle"
    else:
        assert result["config"].data.subset is None


@pytest.mark.parametrize("damage", ["manifest_bytes", "manifest_shape", "raw_bytes", "prepared_bytes",
                                    "producer_manifest_digest", "producer_raw_digest", "missing_manifest", "missing_raw"])
def test_rejects_changed_data_evidence_before_snapshot_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
        ) -> None:
    """Reject data evidence that no longer identifies the prepared MNIST files."""
    consumer, snapshot, _ = _producer_evidence(tmp_path)
    manifest = tmp_path / "manifest.json"
    producer_provenance = snapshot.parent.parent / "provenance.json"
    provenance = json.loads(producer_provenance.read_text(encoding="utf-8"))
    if damage == "manifest_bytes":
        manifest.write_text("{}", encoding="utf-8")
    elif damage == "manifest_shape":
        manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": []}),
                            encoding="utf-8")
        provenance["execution_identity"]["prepared_data_manifest_sha256"] = sha256_file(manifest)
    elif damage == "raw_bytes":
        (tmp_path / "MNIST/raw/train-images-idx3-ubyte").write_bytes(b"changed")
    elif damage == "prepared_bytes":
        (tmp_path / "MNIST/provenance.json").write_text("{}", encoding="utf-8")
    elif damage == "producer_manifest_digest":
        provenance["execution_identity"]["prepared_data_manifest_sha256"] = "0" * 64
    elif damage == "producer_raw_digest":
        provenance["downloaded_file_digests"]["MNIST/raw/train-images-idx3-ubyte"] = "0" * 64
    elif damage == "missing_manifest":
        original_read = Path.read_bytes

        def missing_manifest(path: Path) -> bytes:
            if path.resolve() == manifest.resolve():
                raise FileNotFoundError(str(path))
            return original_read(path)

        monkeypatch.setattr(Path, "read_bytes", missing_manifest)
    else:
        original = mnist.sha256_file
        missing = tmp_path / "MNIST/raw/train-images-idx3-ubyte"
        def missing_file(path: Path) -> str:
            if Path(path).resolve() == missing.resolve():
                raise FileNotFoundError(str(path))
            return original(path)
        monkeypatch.setattr(mnist, "sha256_file", missing_file)
    producer_provenance.write_text(json.dumps(provenance), encoding="utf-8")
    def forbidden_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("snapshot deserialised before rejecting data evidence")
    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json", sha256_file(snapshot.parent / "index.json"))


@pytest.mark.parametrize("damage", ["wrong_in_prefix", "beyond_prefix", "zero", "non_integer",
                                    "early_terminal", "excess_terminal", "undeclared_epoch", "max_steps"])
def test_rejects_invalid_step_evidence_before_snapshot_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
        ) -> None:
    """Require the declared epoch step and the completed trajectory's full prefix."""
    consumer, snapshot, _ = _producer_evidence(tmp_path, subset=True)
    root = snapshot.parent.parent
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if damage in {"wrong_in_prefix", "beyond_prefix", "zero", "non_integer"}:
        index["snapshots"][0]["completed_optimizer_steps"] = {
            "wrong_in_prefix": 3, "beyond_prefix": 21, "zero": 0, "non_integer": "2",
        }[damage]
        _write_bound_index(index_path, index)
    elif damage in {"early_terminal", "excess_terminal"}:
        _finalize_ordinary_status(root, initial_ordinary_status(), state="completed",
                                  completed_global_step=18 if damage == "early_terminal" else 20)
    elif damage == "undeclared_epoch":
        consumer.diagnostic.heldout_gradient.snapshot_epoch = 3
        index["snapshots"][0]["snapshot_epoch"] = 3
        _write_bound_index(index_path, index)
    else:
        resolved = root / "resolved.toml"
        resolved.write_text(resolved.read_text(encoding="utf-8").replace("max_steps = 0", "max_steps = 1"),
                            encoding="utf-8")
        digest = sha256_file(resolved)
        provenance_path = root / "provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance["resolved_toml_sha256"] = digest
        provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
        index["resolved_toml_sha256"] = digest
        _write_bound_index(index_path, index)
    def forbidden_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("snapshot deserialised before rejecting step evidence")
    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist._load_and_verify_producer(consumer, snapshot, index_path, sha256_file(index_path))


@pytest.mark.parametrize("damage", ["missing", "extra", "renamed", "shape", "dtype", "non_tensor", "digest", "sparse"])
def test_rejects_invalid_snapshot_state(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
        ) -> None:
    """Reject an invalid state even when its outer snapshot evidence is consistent."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    state = payload["model_state_dict"]
    if damage == "missing":
        state.pop("linear.bias")
    elif damage == "extra":
        state["extra"] = torch.zeros(1)
    elif damage == "renamed":
        state["bias"] = state.pop("linear.bias")
    elif damage == "shape":
        state["linear.weight"] = torch.zeros((784, 10))
    elif damage == "dtype":
        state["linear.weight"] = torch.zeros((10, 784), dtype=torch.float64)
    elif damage == "non_tensor":
        state["linear.bias"] = [0] * 10
    elif damage == "sparse":
        state["linear.weight"] = state["linear.weight"].to_sparse()
    if damage not in {"non_tensor", "digest", "sparse"}:
        payload["model_state_sha256"] = mnist._model_state_sha256(state)
        index_path = snapshot.parent / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["snapshots"][0]["model_state_sha256"] = payload["model_state_sha256"]
        _write_bound_index(index_path, index)
    elif damage == "digest":
        state["linear.bias"][0] = 1
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"), sha256_file(snapshot.parent / "index.json"))
    assert calls == []


def _watch_evaluator(monkeypatch: pytest.MonkeyPatch, consumer: Any, payload: Any) -> list[str]:
    """Record evaluator side effects while keeping all test operations on the host."""
    calls: list[str] = []
    consumer.use_case = SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist")

    class HostModel:
        """Observe state application without allocating a device model."""
        def cuda(self) -> Any:
            return self

        def load_state_dict(self, state: Any) -> None:
            calls.append("apply")
            raise RuntimeError("model application boundary reached")

        def eval(self) -> None:
            return None

    def dataset(config: Any, *, vision_raw_data_identity: Any) -> object:
        calls.append("dataset")
        assert vision_raw_data_identity["dataset"] == "MNIST"
        return object()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "MNISTLinear", HostModel)
    monkeypatch.setattr(mnist, "_mnist_train_dataset", dataset)
    return calls


@pytest.mark.parametrize("payload", [None, [], 7, torch.tensor(1)], ids=["none", "list", "scalar", "tensor"])
def test_evaluator_rejects_non_mapping_snapshot_payload(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: Any,
        ) -> None:
    """Reject malformed snapshot payloads before applying state or constructing data."""
    consumer, snapshot, _ = _producer_evidence(tmp_path, subset=True)
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"), sha256_file(snapshot.parent / "index.json"))
    assert calls == []


def test_evaluator_valid_snapshot_reaches_application_and_dataset(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Show that the evaluator side-effect sentinels are reachable for valid evidence."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    torch.save(payload, snapshot)
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    load = torch.load
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    loaded_states: list[dict[str, Any]] = []
    def load_snapshot(path: Path, **kwargs: Any) -> dict[str, Any]:
        """Load the actual archive on the host and record its state."""
        result = load(path, map_location="cpu", weights_only=False)
        loaded_states.append(result["model_state_dict"])
        return result
    def isolate_allocations(config: Any) -> None:
        """Stub evaluator allocations after real snapshot deserialisation."""
        assert len(loaded_states) == 1
        assert all(tensor.device.type == "cpu" for tensor in loaded_states[0].values())
        monkeypatch.setattr(torch, "arange", lambda *args, **kwargs: None)
        monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: None)
        monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch, "load", load_snapshot)
    monkeypatch.setattr(mnist, "_seed_process", isolate_allocations)
    monkeypatch.setattr(mnist, "_build_linear_geometry", lambda *args: SimpleNamespace(total_coordinates=7850))
    monkeypatch.setattr(mnist, "_heldout_active_set", lambda geometry: {})
    monkeypatch.setattr(mnist, "_heldout_estimator", lambda *args: None)
    monkeypatch.setattr(mnist, "_heldout_capacity_index_buffers", lambda *args, **kwargs: (None,) * 6)
    with pytest.raises(RuntimeError, match=r"^model application boundary reached$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"), sha256_file(snapshot.parent / "index.json"))
    assert calls == ["dataset", "apply"]


@pytest.mark.parametrize("field,value", [
    ("format", None), ("format", ["cat_heldout_model_snapshot"]),
    ("producer_resolved_toml_sha256", None), ("producer_resolved_toml_sha256", torch.tensor([1, 2])),
    ("producer_seed", None), ("producer_seed", False), ("producer_seed", torch.tensor([0, 0])),
    ("snapshot_epoch", None), ("snapshot_epoch", "bad"), ("snapshot_epoch", "1"),
    ("snapshot_epoch", True), ("snapshot_epoch", 1.0), ("snapshot_epoch", torch.tensor([1, 1])),
    ("completed_optimizer_steps", None), ("completed_optimizer_steps", True),
    ("completed_optimizer_steps", "2"), ("completed_optimizer_steps", torch.tensor([2, 2])),
    ("model_state_sha256", None), ("model_state_sha256", torch.tensor([1, 2])),
    ("model_state_dict", None),
])
@pytest.mark.parametrize("missing", [False, True])
def test_evaluator_rejects_malformed_snapshot_fields(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: Any, missing: bool,
        ) -> None:
    """Reject each malformed payload field before applying state or opening data."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    if missing:
        payload.pop(field)
    else:
        payload[field] = value
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"), sha256_file(snapshot.parent / "index.json"))
    assert calls == []


def test_evaluator_rejects_extra_snapshot_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a payload that is not the non-resumable snapshot format."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    payload["optimizer"] = {}
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"), sha256_file(snapshot.parent / "index.json"))
    assert calls == []


def test_evaluator_rejects_corrupt_snapshot_with_matching_file_hash(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Translate a real corrupt snapshot error after its outer file hash matches."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    snapshot.write_bytes(bytes([1, 2, 3]))
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    load = torch.load
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    monkeypatch.setattr(torch, "load", lambda path, **kwargs: load(path, map_location="cpu", weights_only=False))
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(index_path), sha256_file(index_path))
    assert calls == []


def test_evaluator_preserves_snapshot_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep runtime failures distinct from the demonstrated corrupt-pickle failure."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    def fail_load(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("device unavailable")
    monkeypatch.setattr(torch, "load", fail_load)
    with pytest.raises(RuntimeError, match=r"^device unavailable$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"), sha256_file(snapshot.parent / "index.json"))
    assert calls == []


def test_evaluator_rejects_truncated_archive_with_matching_file_hash(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Reject a truncated real torch archive before applying state or opening data."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    torch.save(payload, snapshot)
    archive = snapshot.read_bytes()
    assert archive[:4] == b"PK\x03\x04"
    snapshot.write_bytes(archive[:len(archive) // 2])
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    load = torch.load
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    monkeypatch.setattr(torch, "load", lambda path, **kwargs: load(path, map_location="cpu", weights_only=False))
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(index_path), sha256_file(index_path))
    assert calls == []


@pytest.mark.parametrize("message", ["device unavailable", "failed reading zip archive"])
def test_evaluator_preserves_runtime_error_for_valid_archive(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str,
        ) -> None:
    """Preserve unrelated runtime errors even when their wording mentions archives."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    torch.save(payload, snapshot)
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    failure = RuntimeError(message)
    def fail_load(*args: Any, **kwargs: Any) -> None:
        """Raise the original runtime failure at the snapshot boundary."""
        raise failure
    monkeypatch.setattr(torch, "load", fail_load)
    with pytest.raises(RuntimeError) as caught:
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(index_path), sha256_file(index_path))
    assert caught.value is failure
    assert calls == []


@pytest.mark.parametrize("failure", [OSError(22, "invalid argument"), RuntimeError("device unavailable")])
def test_evaluator_rejects_truncated_archive_before_load_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception,
        ) -> None:
    """Reject structural damage before an unrelated load failure can occur."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    torch.save(payload, snapshot)
    archive = snapshot.read_bytes()
    snapshot.write_bytes(archive[:len(archive) // 2])
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    def fail_load(*args: Any, **kwargs: Any) -> None:
        """Record an unexpected load and raise its unrelated failure."""
        calls.append("load")
        raise failure
    monkeypatch.setattr(torch, "load", fail_load)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(index_path), sha256_file(index_path))
    assert calls == []


@pytest.mark.parametrize("failure", [OSError(22, "failed reading zip archive"), RuntimeError("device unavailable")])
def test_evaluator_preserves_load_error_for_valid_archive(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception,
        ) -> None:
    """Propagate unrelated load errors for a valid archive without changing them."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    torch.save(payload, snapshot)
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    def fail_load(*args: Any, **kwargs: Any) -> None:
        """Raise the original load error."""
        raise failure
    monkeypatch.setattr(torch, "load", fail_load)
    with pytest.raises(type(failure)) as caught:
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(index_path), sha256_file(index_path))
    assert caught.value is failure
    assert calls == []


@pytest.mark.parametrize("stage", ["header", "zip"])
def test_evaluator_preserves_archive_inspection_filesystem_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
        ) -> None:
    """Propagate filesystem errors from header and archive inspection unchanged."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    torch.save(payload, snapshot)
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["snapshots"][0]["byte_length"] = snapshot.stat().st_size
    index["snapshots"][0]["sha256"] = sha256_file(snapshot)
    _write_bound_index(index_path, index)
    calls = _watch_evaluator(monkeypatch, consumer, payload)
    failure = PermissionError("inspection unavailable")
    if stage == "header":
        original_open = Path.open
        original_hash = mnist.sha256_file
        snapshot_hash = sha256_file(snapshot)
        monkeypatch.setattr(mnist, "sha256_file", lambda path: snapshot_hash if Path(path) == snapshot else original_hash(path))
        def fail_header(path: Path, *args: Any, **kwargs: Any) -> Any:
            """Fail only when the verifier opens the snapshot header."""
            if path == snapshot:
                raise failure
            return original_open(path, *args, **kwargs)
        monkeypatch.setattr(Path, "open", fail_header)
    else:
        def fail_zip(*args: Any, **kwargs: Any) -> Any:
            """Fail when the ZIP directory is inspected."""
            raise failure
        monkeypatch.setattr(zipfile, "ZipFile", fail_zip)
    with pytest.raises(PermissionError) as caught:
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(index_path), sha256_file(index_path))
    assert caught.value is failure
    assert calls == []


@pytest.mark.parametrize("examples,epoch,steps", [(256, 2, 2), (257, 2, 4), (512, 10, 20)])
def test_accepts_exact_epoch_steps_for_bounded_producer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, examples: int, epoch: int, steps: int,
        ) -> None:
    """Accept exact steps for short and complete final batches at declared epochs."""
    consumer, snapshot, payload = _producer_evidence(tmp_path, subset=True)
    root = snapshot.parent.parent
    resolved = root / "resolved.toml"
    resolved.write_text(resolved.read_text(encoding="utf-8").replace("train_examples = 257", f"train_examples = {examples}"), encoding="utf-8")
    digest = sha256_file(resolved)
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["resolved_toml_sha256"] = digest
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["resolved_toml_sha256"] = digest
    index["snapshots"][0]["snapshot_epoch"] = epoch
    index["snapshots"][0]["completed_optimizer_steps"] = steps
    _write_bound_index(index_path, index)
    payload.update(producer_resolved_toml_sha256=digest, snapshot_epoch=epoch, completed_optimizer_steps=steps)
    consumer.diagnostic.heldout_gradient.snapshot_epoch = epoch
    _finalize_ordinary_status(root, initial_ordinary_status(), state="completed",
                              completed_global_step=10 * ((examples + 255) // 256) - 1)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    assert mnist._load_and_verify_producer(consumer, snapshot, index_path, sha256_file(index_path))["snapshot"] is payload


@pytest.mark.parametrize("old,new", [("train_examples = 257", "train_examples = 60001"),
                                     ("batch_size = 256", "batch_size = 0")])
def test_rejects_invalid_step_config_before_snapshot_load(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str,
        ) -> None:
    """Reject invalid loader dimensions as producer evidence mismatches."""
    consumer, snapshot, _ = _producer_evidence(tmp_path, subset=True)
    root = snapshot.parent.parent
    resolved = root / "resolved.toml"
    resolved.write_text(resolved.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    digest = sha256_file(resolved)
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["resolved_toml_sha256"] = digest
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    index_path = snapshot.parent / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["resolved_toml_sha256"] = digest
    _write_bound_index(index_path, index)
    def forbidden_load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("invalid configuration reached snapshot load")
    monkeypatch.setattr(torch, "load", forbidden_load)
    with pytest.raises(EvidenceIntegrityError, match=r"^heldout snapshot mismatch$"):
        mnist._load_and_verify_producer(consumer, snapshot, index_path, sha256_file(index_path))
