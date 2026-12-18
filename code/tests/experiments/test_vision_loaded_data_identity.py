"""Host checks for identity of the loaded MNIST and Fashion tensors."""

from __future__ import annotations

import dataclasses
import copy
import builtins
import hashlib
import inspect
import json
import os
import shutil
import struct
import subprocess
from uuid import uuid4
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import DataConfig
from experiments.workloads import mnist
from tests.workloads.test_heldout_producer_identity import _producer_evidence


class VerifiedTestLoader(list):
    """Represent the verified loader boundary in isolated builder tests."""

    def __init__(self, batches: Any) -> None:
        super().__init__(batches)
        self.vision_raw_data_identity = object()


@pytest.mark.parametrize("damage", ["none", "missing", "dataset", "missing_raw", "extra_raw",
                                   "raw_digest", "manifest_digest", "malformed", "downloaded"])
def test_heldout_producer_loaded_identity_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   damage: str) -> None:
    """Bind the producer's recorded loaded identity before snapshot deserialisation."""
    from experiments.config import load_toml, validate_resolved_config
    from experiments.errors import EvidenceIntegrityError

    consumer, snapshot, payload = _producer_evidence(tmp_path)
    provenance_path = snapshot.parent.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    identity = copy.deepcopy(provenance["vision_raw_data_identity"])
    raw_path = next(iter(identity["raw_sha256"]))
    if damage == "missing":
        provenance.pop("vision_raw_data_identity")
    elif damage == "dataset":
        identity["dataset"] = "FashionMNIST"
    elif damage == "missing_raw":
        identity["raw_sha256"].pop(raw_path)
    elif damage == "extra_raw":
        identity["raw_sha256"]["MNIST/raw/extra"] = "0" * 64
    elif damage == "raw_digest":
        identity["raw_sha256"][raw_path] = "0" * 64
    elif damage == "manifest_digest":
        identity["manifest_sha256"] = "0" * 64
    elif damage == "malformed":
        identity = []
    elif damage == "downloaded":
        provenance["downloaded_file_digests"][raw_path] = "0" * 64
    if damage != "missing":
        provenance["vision_raw_data_identity"] = identity
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    resolved = snapshot.parent.parent / "resolved.toml"
    config = validate_resolved_config(load_toml(resolved), source_config=resolved)
    calls: list[str] = []
    expected_snapshot = snapshot.read_bytes()
    def load(stream: Any, **kwargs: Any) -> Any:
        calls.append("snapshot")
        assert stream.getvalue() == expected_snapshot
        assert kwargs == {"map_location": "cuda", "weights_only": True}
        return payload
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(mnist, "MNISTLinear", lambda: pytest.fail("model constructed"))
    monkeypatch.setattr(torch.autograd, "grad", lambda *args, **kwargs: pytest.fail("gradient computed"))
    if damage == "none":
        assert mnist._verify_heldout_data(config, provenance) == identity
        result = mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json",
                                                 _digest(snapshot.parent / "index.json"))
        assert result["vision_raw_data_identity"] == identity
        assert calls == ["snapshot"]
    else:
        with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$"):
            mnist._verify_heldout_data(config, provenance)
        with pytest.raises(EvidenceIntegrityError, match="^heldout snapshot mismatch$"):
            mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json",
                                            _digest(snapshot.parent / "index.json"))
        assert calls == []


@pytest.mark.parametrize("name", ["MNIST", "FashionMNIST"])
def test_relative_vision_paths_use_repo_root(monkeypatch: pytest.MonkeyPatch,
                                             name: str) -> None:
    """Resolve relative data and separate manifest paths independently of caller cwd."""
    from torchvision import datasets

    repo = Path(__file__).resolve().parents[2]
    gate = os.environ.get("CAT_TEST_TMP_ROOT")
    gate_root = repo / "temp/tests/pytest_tmp_path" / gate if gate else repo / "temp"
    short = gate_root / ("mi_" + uuid4().hex[:12])
    root = short / "d"
    manifest_dir = short / "m"
    cwd = short / "c"
    root_relative = root.relative_to(repo)
    manifest = manifest_dir / "manifest.json"
    manifest_relative = manifest.relative_to(repo)
    decoy_manifest = cwd / manifest_relative
    decoy_root = cwd / root_relative
    longest = decoy_root / name / "raw" / "train-images-idx3-ubyte"
    assert gate_root.resolve().is_relative_to((repo / "temp").resolve())
    assert short.resolve().is_relative_to(gate_root.resolve())
    assert not short.exists() and len(str(longest)) < 240
    short.mkdir(parents=True)
    root.mkdir()
    expected = _prepared(root, name)
    manifest_dir.mkdir()
    shutil.copyfile(root / "manifest.json", manifest)
    cwd.mkdir()
    decoy_manifest.parent.mkdir(parents=True)
    decoy_manifest.write_bytes(b"{}")
    decoy_root.mkdir(parents=True)
    (decoy_root / "decoy").write_bytes(b"different")
    config = _config(root, name)
    config.data = dataclasses.replace(config.data, root=str(root_relative),
                                      prepared_manifest=str(manifest_relative))
    original = getattr(datasets, name).__init__
    seen: list[Path] = []
    def capture(self: Any, *args: Any, **kwargs: Any) -> None:
        seen.append(Path(kwargs["root"]).resolve())
        original(self, *args, **kwargs)
    monkeypatch.setattr(getattr(datasets, name), "__init__", capture)
    monkeypatch.chdir(cwd)
    original_read_bytes = Path.read_bytes
    original_open = builtins.open
    def guard(path: Any) -> None:
        if isinstance(path, (str, Path)) and Path(path).resolve().is_relative_to(cwd):
            raise AssertionError("decoy read forbidden")
    def guarded_read_bytes(path: Path) -> bytes:
        guard(path)
        return original_read_bytes(path)
    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        guard(path)
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    monkeypatch.setattr(builtins, "open", guarded_open)
    train, test = mnist.build_linear_image_data(config, dataset_name=name)
    assert train.vision_raw_data_identity == expected
    assert seen == [root, root]
    assert train.dataset.data[0, 0, 0].item() == 0 and test.dataset.targets[0].item() == 0
    if name == "MNIST":
        heldout = mnist._mnist_train_dataset(config, vision_raw_data_identity=expected)
        assert seen[-1] == root and heldout.data[0, 0, 0].item() == 0
    absolute = _config(root, name)
    assert mnist.build_linear_image_data(absolute, dataset_name=name)[0].vision_raw_data_identity == expected
    missing = dataclasses.replace(config.data, root=str(root_relative / "missing"))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        mnist.build_linear_image_data(SimpleNamespace(experiment=config.experiment, data=missing), dataset_name=name)


@pytest.mark.parametrize("split,field,mode", [
    (split, field, mode) for split in ("train", "test") for field in ("data", "targets")
    for mode in ("different", "inside")
] + [("train", "data", mode) for mode in ("raw", "single", "identical")])
def test_processed_pair_loaded_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        prepared_dataset: tuple[Path, str, dict[str, Any]],
                                        split: str, field: str, mode: str) -> None:
    """Accept matching eager tensors and reject changed torchvision processed tensors."""
    from torchvision import datasets

    source, name, identity = prepared_dataset
    root = tmp_path / "data"
    root.mkdir()
    for relative in (*identity["raw_sha256"], f"{name}/provenance.json", "manifest.json"):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source / relative, target)
    cls = getattr(datasets, name)
    processed = root / name / "processed"
    paths = [processed / "training.pt", processed / "test.pt"]
    loaded: list[bool] = []
    original_init = cls.__init__
    original_load = cls._load_legacy_data

    def make_pair() -> None:
        processed.mkdir(exist_ok=True)
        for index, (path, count) in enumerate(zip(paths, (60000, 10000))):
            changed = mode in ("different", "inside") and (index == 0) == (split == "train")
            cache = source / "processed_cache"
            cache.mkdir(exist_ok=True)
            saved = cache / f"{index}_{field if changed else 'same'}.pt"
            if not saved.exists():
                images = torch.zeros((count, 28, 28), dtype=torch.uint8, device="cpu")
                labels = torch.zeros((count,), dtype=torch.int64, device="cpu")
                if changed:
                    (images if field == "data" else labels).reshape(-1)[0] = 1
                torch.save((images, labels), saved)
            os.link(saved, path)
            if mode == "single":
                break

    def load(self: Any) -> Any:
        loaded.append(bool(self.train))
        return original_load(self)

    def construct(self: Any, *args: Any, **kwargs: Any) -> None:
        selected = bool(kwargs["train"]) == (split == "train")
        if mode == "inside" and selected:
            make_pair()
        original_init(self, *args, **kwargs)
        if mode == "inside" and selected:
            for path in paths:
                target = path.with_suffix(".retained")
                assert not target.exists()
                path.rename(target)

    monkeypatch.setattr(cls, "_load_legacy_data", load)
    monkeypatch.setattr(cls, "__init__", construct)
    if mode not in ("raw", "inside"):
        make_pair()
    if mode in ("different", "inside"):
        with pytest.raises((ValueError, RuntimeError), match="loaded tensors do not match"):
            mnist.build_linear_image_data(_config(root, name), dataset_name=name)
        assert (split == "train") in loaded
    else:
        train, _ = mnist.build_linear_image_data(_config(root, name), dataset_name=name)
        assert train.vision_raw_data_identity == identity
        assert loaded == ([True, False] if mode == "identical" else [])


def _digest(path: Path) -> str:
    """Hash a local fixture file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepared(root: Path, name: str, *, train_count: int = 60000, test_count: int = 10000) -> dict[str, Any]:
    """Create valid zero-filled IDX files and their authenticated metadata."""
    names = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")
    paths = [f"{name}/raw/{part}" for part in names]
    for index, relative in enumerate(paths):
        count = train_count if index < 2 else test_count
        image = index % 2 == 0
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            header = struct.pack(">IIII", 2051, count, 28, 28) if image else struct.pack(">II", 2049, count)
            stream.write(header)
            stream.truncate(len(header) + count * (784 if image else 1))
    raw = {path: _digest(root / path) for path in paths}
    dataset = "mnist" if name == "MNIST" else "fashion_mnist"
    prepared = root / name / "provenance.json"
    prepared.write_text(json.dumps({"dataset": dataset, "torchvision_version": "fixture",
                                    "downloaded_file_digests": raw}), encoding="utf-8")
    relative = f"{name}/provenance.json"
    manifest = root / "manifest.json"
    revision = "torchvision-mnist-fixture" if name == "MNIST" else "torchvision-fashion-mnist-fixture"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [{
        "name": dataset, "revision": revision, "relative_paths": [*paths, relative],
        "sha256": {**raw, relative: _digest(prepared)},
    }]}), encoding="utf-8")
    return {"dataset": name, "manifest_sha256": _digest(manifest), "raw_sha256": raw}


def _config(root: Path, name: str) -> Any:
    """Build the actual loader's configuration for a local fixture."""
    return SimpleNamespace(experiment=SimpleNamespace(seed=3),
        data=DataConfig(dataset=name, root=str(root), prepared_manifest=str(root / "manifest.json"),
                        batch_size=256, eval_batch_size=256, num_workers=0, pin_memory=False, subset=None))


@pytest.fixture(scope="module", params=["MNIST", "FashionMNIST"])
def prepared_dataset(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> tuple[Path, str, dict[str, Any]]:
    """Share unchanged canonical files within one test invocation."""
    root = tmp_path_factory.mktemp(f"prepared_{request.param}")
    return root, request.param, _prepared(root, request.param)


def test_constructed_split_identity(prepared_dataset: tuple[Path, str, dict[str, Any]]) -> None:
    """Both real torchvision splits must produce the captured raw identity."""
    root, name, expected = prepared_dataset
    train, evaluation = mnist.build_linear_image_data(_config(root, name), dataset_name=name)
    assert len(train.dataset) == 60000 and len(evaluation.dataset) == 10000
    assert train.vision_raw_data_identity == expected


@pytest.mark.parametrize("split,field,method", [(split, field, method) for split in ("train", "test")
                         for field in ("data", "targets") for method in ("tensor", "raw")])
def test_constructed_split_replacement(prepared_dataset: tuple[Path, str, dict[str, Any]],
                                       monkeypatch: pytest.MonkeyPatch, split: str, field: str, method: str) -> None:
    """Reject changed tensors even when replaced raw bytes are restored."""
    from torchvision import datasets
    root, name, _ = prepared_dataset
    cls = getattr(datasets, name)
    original = cls.__init__
    def changed(self: Any, *args: Any, **kwargs: Any) -> None:
        selected = bool(kwargs["train"]) == (split == "train")
        if selected and method == "raw":
            filename = ("train" if split == "train" else "t10k") + ("-images-idx3-ubyte" if field == "data" else "-labels-idx1-ubyte")
            with (root / name / "raw" / filename).open("r+b") as stream:
                stream.seek(16 if field == "data" else 8)
                saved = stream.read(1)
                stream.seek(-1, 1)
                stream.write(b"\x01")
                stream.flush()
                try:
                    original(self, *args, **kwargs)
                finally:
                    stream.seek(16 if field == "data" else 8)
                    stream.write(saved)
            return
        original(self, *args, **kwargs)
        if selected:
            getattr(self, field).reshape(-1)[0] = 1
    monkeypatch.setattr(cls, "__init__", changed)
    with pytest.raises((ValueError, RuntimeError)):
        mnist.build_linear_image_data(_config(root, name), dataset_name=name)


@pytest.mark.parametrize("damage", ["image_shape", "image_dtype", "image_stride", "image_device",
                                    "label_shape", "label_dtype", "label_range"])
def test_rejects_invalid_loaded_tensors(prepared_dataset: tuple[Path, str, dict[str, Any]],
                                        monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Validate tensor layout and values before using either split."""
    from torchvision import datasets

    root, name, _ = prepared_dataset
    cls = getattr(datasets, name)
    original = cls.__init__

    def changed(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        if not kwargs["train"]:
            return
        if damage == "image_shape":
            self.data = self.data[:, :27, :]
        elif damage == "image_dtype":
            self.data = self.data.to(torch.int16)
        elif damage == "image_stride":
            self.data = self.data.transpose(1, 2)
        elif damage == "image_device":
            self.data = torch.empty(self.data.shape, dtype=torch.uint8, device="meta")
        elif damage == "label_shape":
            self.targets = self.targets.reshape(-1, 1)
        elif damage == "label_dtype":
            self.targets = self.targets.to(torch.uint8)
        else:
            self.targets[0] = 10

    monkeypatch.setattr(cls, "__init__", changed)
    with pytest.raises((ValueError, RuntimeError)):
        mnist.build_linear_image_data(_config(root, name), dataset_name=name)


@pytest.mark.parametrize("damage", ["duplicate", "missing_path", "bad_digest"])
def test_rejects_invalid_manifest(prepared_dataset: tuple[Path, str, dict[str, Any]], tmp_path: Path,
                                   damage: str) -> None:
    """Reject malformed evidence from a manifest outside the data root."""
    root, name, _ = prepared_dataset
    manifest = json.loads((root / "manifest.json").read_bytes())
    entry = manifest["datasets"][0]
    if damage == "duplicate":
        manifest["datasets"].append(entry.copy())
    elif damage == "missing_path":
        entry["relative_paths"].pop(0)
    else:
        entry["sha256"][entry["relative_paths"][0]] = "not-a-digest"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = _config(root, name)
    config.data = dataclasses.replace(config.data, prepared_manifest=str(manifest_path))
    with pytest.raises((ValueError, RuntimeError)):
        mnist.build_linear_image_data(config, dataset_name=name)


def test_data_validation_precedes_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid loader stops before model creation in the linear builder."""
    events: list[str] = []
    monkeypatch.setattr(mnist, "_require_linear_image_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist, "_seed_process", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    def model(*args: Any, **kwargs: Any) -> Any:
        events.append("model")
        return SimpleNamespace(train=lambda: None)
    def data(*args: Any, **kwargs: Any) -> None:
        events.append("data")
        raise ValueError("invalid data")
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", model)
    config = SimpleNamespace(experiment=SimpleNamespace(seed=0, device="cuda"))
    with pytest.raises(ValueError, match="invalid data"):
        mnist.build_linear_image_workload(config, dataset_name="MNIST", model_factory=object,
                                          data_builder=data, allowed_use_cases={"linear_mnist"})
    assert events == ["data"]


@pytest.mark.parametrize("damage", ["none", "raw", "manifest", "missing_identity"])
def test_ordinary_reuse_identity(prepared_dataset: tuple[Path, str, dict[str, Any]], tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Verify reuse without loading datasets or changing a completed result."""
    from experiments import runner
    from experiments.outputs import ExistingResultError
    from torchvision import datasets

    root, name, expected = prepared_dataset
    config = _config(root, name)
    train, _ = mnist.build_linear_image_data(config, dataset_name=name)
    assert train.vision_raw_data_identity == expected
    result = tmp_path / "result"
    result.mkdir()
    provenance = result / "provenance.json"
    provenance.write_text(json.dumps({"vision_raw_data_identity": expected} if damage != "missing_identity" else {}),
                          encoding="utf-8")
    saved_result = provenance.read_bytes()
    monkeypatch.setattr(getattr(datasets, name), "__init__", lambda *args, **kwargs: pytest.fail("dataset reopened"))
    execution = {"prepared_data_manifest_sha256": expected["manifest_sha256"]}
    target = root / (next(iter(expected["raw_sha256"])) if damage == "raw" else "manifest.json")
    if damage in {"raw", "manifest"}:
        with target.open("r+b") as stream:
            offset = 16 if damage == "raw" else 0
            stream.seek(offset)
            saved = stream.read(1)
            stream.seek(offset)
            stream.write(b"\x01")
            stream.flush()
            try:
                with pytest.raises(ExistingResultError):
                    runner._verify_ordinary_vision_loaded_identity(result, config, execution)
            finally:
                stream.seek(offset)
                stream.write(saved)
    elif damage == "missing_identity":
        with pytest.raises(ExistingResultError):
            runner._verify_ordinary_vision_loaded_identity(result, config, execution)
    else:
        runner._verify_ordinary_vision_loaded_identity(result, config, execution)
    assert provenance.read_bytes() == saved_result


def test_nonvision_unchanged() -> None:
    """The existing provenance helper ignores a non-vision dataset."""
    from experiments import runner
    assert runner._ordinary_vision_data_provenance(SimpleNamespace(data=SimpleNamespace(dataset="other"))) == {}


def _publish_host_vision_result(
    prepared_dataset: tuple[Path, str, dict[str, Any]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, *, failure: str | None = None,
) -> tuple[str, Path, dict[str, Any], list[list[str]]]:
    """Publish verified data through the real worker using host-only boundaries."""
    from experiments import measurements, outputs, runner, training
    from experiments.config import load_toml
    from experiments.workloads import _reference, fashion_mnist
    from tests.experiments.test_training_sections import _Event

    root, name, expected = prepared_dataset
    repo = runner.REPO_ROOT
    config_name = "linear_mnist" if name == "MNIST" else "fashion_linear"
    source = f"configs/test-suite/{config_name}/baseline_torch/experiment.toml"
    document = load_toml(repo / source)
    document["data"].update(root=root.relative_to(repo).as_posix(),
                            prepared_manifest=(root / "manifest.json").relative_to(repo).as_posix(),
                            pin_memory=False, num_workers=0)
    document["training"].update(epochs=1, max_steps=1, validation_max_batches=1)
    result = tmp_path / "result"
    native_root = tmp_path / "native"
    assert not native_root.exists()
    native_root.mkdir()
    assert not tuple(native_root.iterdir())
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(native_root.resolve()))
    git_calls: list[list[str]] = []
    porcelain = "1 controlled-fixture\n"

    def git(command: list[str], **kwargs: Any) -> Any:
        assert command in (["git", "rev-parse", "HEAD"],
                           ["git", "status", "--porcelain=v2", "--untracked-files=no"])
        assert kwargs == {
            "cwd": repo.resolve(),
            "check": True,
            "capture_output": True,
            "text": True,
            "timeout": 5,
        }
        git_calls.append(command)
        return SimpleNamespace(stdout="a" * 40 + "\n" if command[1] == "rev-parse" else porcelain)

    monkeypatch.setattr(subprocess, "run", git)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: pytest.fail("process launch forbidden"))
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {"availability": "unavailable"})
    monkeypatch.setattr(runner, "resolve_extends", lambda *args: document)
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    monkeypatch.setattr(_reference, "seed_process", lambda *args: None)
    monkeypatch.setattr(mnist, "_seed_process", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *args: None)
    original_data_builder = mnist.build_linear_image_data
    data_calls: list[bool] = []
    def checked_data_builder(config: Any, *args: Any, **kwargs: Any) -> Any:
        """Verify loader workers before returning the real constructed loaders."""
        assert config.data.num_workers == 0
        train_loader, eval_loader = original_data_builder(config, *args, **kwargs)
        assert train_loader.loader.num_workers == 0 and eval_loader.num_workers == 0
        data_calls.append(True)
        return train_loader, eval_loader
    monkeypatch.setattr(mnist, "build_linear_image_data", checked_data_builder)
    monkeypatch.setattr(fashion_mnist, "build_linear_image_data", checked_data_builder)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, **kwargs: factory())
    for name_of_factory in ("empty", "zeros"):
        original = getattr(torch, name_of_factory)
        def host_factory(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)
        monkeypatch.setattr(torch, name_of_factory, host_factory)
    original_to = torch.Tensor.to
    def host_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", host_to)
    original_recorder_init = measurements.UnifiedMeasurements.__init__
    def host_recorder_init(recorder: Any, *args: Any, **kwargs: Any) -> None:
        """Construct the real recorder with host-only timing boundaries."""
        with monkeypatch.context() as context:
            context.setattr(torch.cuda, "is_available", lambda: False)
            original_recorder_init(recorder, *args, **kwargs, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    monkeypatch.setattr(measurements.UnifiedMeasurements, "__init__", host_recorder_init)
    training_calls: list[bool] = []
    original_training = training.run_training
    def tracked_training(*args: Any, **kwargs: Any) -> Any:
        """Record entry to measured work and retain the real trajectory."""
        training_calls.append(True)
        return original_training(*args, **kwargs)
    monkeypatch.setattr(training, "run_training", tracked_training)
    if failure in {"missing", "malformed"}:
        build = runner._build_workload
        def altered_workload(*args: Any, **kwargs: Any) -> Any:
            """Damage only the hand-off after the actual data builder returns."""
            workload = build(*args, **kwargs)
            if failure == "missing":
                del workload.metadata["vision_raw_data_identity"]
            else:
                workload.metadata["vision_raw_data_identity"] = []
            return workload
        monkeypatch.setattr(runner, "_build_workload", altered_workload)
    elif failure == "tensor":
        from torchvision import datasets
        dataset_class = getattr(datasets, name)
        constructor = dataset_class.__init__
        def altered_tensor(dataset: Any, *args: Any, **kwargs: Any) -> None:
            """Change constructed pixels before the real loaded-tensor verifier."""
            constructor(dataset, *args, **kwargs)
            dataset.data[0, 0, 0] ^= 1
        monkeypatch.setattr(dataset_class, "__init__", altered_tensor)
    publication_error = OSError("fixture provenance publication failed")
    status_error = OSError("fixture failed-status publication failed")
    writer_calls: list[bool] = []
    if failure in {"publication", "publication_status"}:
        def fail_provenance(*args: Any, **kwargs: Any) -> None:
            """Fail the real finaliser at its provenance write boundary."""
            writer_calls.append(True)
            raise publication_error
        monkeypatch.setattr(outputs, "write_provenance", fail_provenance)
        if failure == "publication_status":
            def fail_status(*args: Any, **kwargs: Any) -> None:
                """Keep the failure publication error visible as the cause."""
                raise status_error
            monkeypatch.setattr(runner, "finalize_ordinary_failed_result", fail_status)
    resolved_before: list[bytes] = []
    def launch(**kwargs: Any) -> None:
        resolved_before.append(kwargs["resolved_toml_path"].read_bytes())
        runner.run_worker(resolved_toml=kwargs["resolved_toml_path"], result_dir=kwargs["result_dir"],
                          evidence_mode=kwargs["evidence_mode"], source_config=source,
                          bindings_path=kwargs["bindings_path"])
    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    if failure is not None:
        with pytest.raises(Exception) as caught:
            runner.run_experiment(source, tmp_path)
        status = json.loads((result / "status.json").read_bytes())
        if failure in {"missing", "malformed", "tensor"}:
            assert not training_calls
            if failure == "tensor":
                from cat.common import CATConfigurationError
                assert isinstance(caught.value, CATConfigurationError)
                assert str(caught.value) == f"{name} train loaded tensors do not match prepared data."
            else:
                assert "identity" in str(caught.value).lower()
            assert status["state"] == "failed" and status["failure_stage"] == "data"
        else:
            assert training_calls and writer_calls == [True] and caught.value is publication_error
            if failure == "publication_status":
                assert caught.value.__cause__ is status_error
                assert status["state"] != "completed"
            else:
                assert status["state"] == "failed"
        assert not (result / "provenance.json").exists()
        assert len(resolved_before) == 1 and (result / "resolved.toml").read_bytes() == resolved_before[0]
        assert not tuple(native_root.iterdir())
        return source, result, {}, git_calls
    assert runner.run_experiment(source, tmp_path) == result
    assert data_calls == [True]
    provenance = json.loads((result / "provenance.json").read_bytes())
    assert provenance["vision_raw_data_identity"] == expected
    execution = provenance["execution_identity"]
    assert execution["prepared_data_manifest_sha256"] == _digest(root / "manifest.json")
    assert execution["git_commit"] == "a" * 40
    assert execution["git_dirty_state_digest"] == hashlib.sha256(porcelain.encode()).hexdigest()
    assert execution == outputs.collect_ordinary_execution_identity(repo_root=repo, config=document)
    assert all(key in execution for key in
               ("native_binary_sha256", "native_manifest_sha256", "native_build_identity_digest"))
    assert not tuple(native_root.iterdir())
    assert git_calls == [["git", "rev-parse", "HEAD"],
                         ["git", "status", "--porcelain=v2", "--untracked-files=no"]] * 3
    return source, result, execution, git_calls


def test_vision_identity_worker_publication(
    prepared_dataset: tuple[Path, str, dict[str, Any]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish the identity of both verified tensors through the real worker."""
    _publish_host_vision_result(prepared_dataset, tmp_path, monkeypatch)


@pytest.mark.parametrize("failure", ["missing", "malformed", "tensor", "publication", "publication_status"])
def test_vision_identity_worker_publication_failure(
    prepared_dataset: tuple[Path, str, dict[str, Any]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Publish a failed status without replacing the first identity or writer error."""
    _publish_host_vision_result(prepared_dataset, tmp_path, monkeypatch, failure=failure)


@pytest.mark.parametrize("damage", ["none", "missing", "malformed", "mismatch", "manifest",
                                   "raw0", "raw1", "raw2", "raw3", "failed", "incomplete"])
def test_vision_identity_run_experiment_reuse(
    prepared_dataset: tuple[Path, str, dict[str, Any]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Check public reuse against actual published bytes and current prepared data."""
    from experiments import outputs, runner
    from torchvision import datasets

    root, dataset_name, expected = prepared_dataset
    source, result, execution, git_calls = _publish_host_vision_result(prepared_dataset, tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "launch_fresh_worker", lambda **kwargs: pytest.fail("worker relaunched"))
    monkeypatch.setattr(getattr(datasets, dataset_name), "__init__",
                        lambda *args, **kwargs: pytest.fail("dataset reopened"))
    provenance_path = result / "provenance.json"
    protected = [provenance_path, result / "status.json"]
    assert all(path.is_file() and path.resolve().is_relative_to(result.resolve()) for path in protected)
    originals = {path: path.read_bytes() for path in protected}
    assert not (result / "artifact_hashes.json").exists()
    events: list[tuple[str, str]] = []
    for boundary in ("verify_ordinary_reusable_or_block", "_verify_ordinary_vision_loaded_identity"):
        original_boundary = getattr(runner, boundary)
        def observe(*args: Any, _name: str = boundary, _original: Any = original_boundary, **kwargs: Any) -> Any:
            """Record the outcome without changing the real validation boundary."""
            events.append((_name, "entry"))
            try:
                value = _original(*args, **kwargs)
            except BaseException:
                events.append((_name, "failure"))
                raise
            events.append((_name, "return"))
            return value
        monkeypatch.setattr(runner, boundary, observe)
    changed_path = None
    original = None
    try:
        if damage in {"missing", "malformed", "mismatch"}:
            provenance = json.loads(provenance_path.read_bytes())
            if damage == "missing":
                del provenance["vision_raw_data_identity"]
            elif damage == "malformed":
                provenance["vision_raw_data_identity"] = []
            else:
                provenance["vision_raw_data_identity"]["raw_sha256"][next(iter(expected["raw_sha256"]))] = "0" * 64
            provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
        elif damage in {"failed", "incomplete"}:
            status_path = result / "status.json"
            status = json.loads(status_path.read_bytes())
            status["state"] = "failed" if damage == "failed" else "running"
            status_path.write_text(json.dumps(status), encoding="utf-8")
        files = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        if damage == "manifest" or damage.startswith("raw"):
            changed_path = (root / "manifest.json" if damage == "manifest"
                            else root / list(expected["raw_sha256"])[int(damage[-1])])
            with changed_path.open("r+b") as stream:
                offset = 0 if damage == "manifest" else (16 if "images" in changed_path.name else 8)
                stream.seek(offset)
                original = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([original[0] ^ 1]))
        if damage == "none":
            assert runner.run_experiment(source, tmp_path) == result
            assert outputs.collect_ordinary_execution_identity(repo_root=runner.REPO_ROOT,
                                                                config=runner.load_toml(result / "resolved.toml")) == execution
        else:
            with pytest.raises(outputs.ExistingResultError) as caught:
                runner.run_experiment(source, tmp_path)
            if damage in {"missing", "malformed", "mismatch"}:
                assert "ordinary vision loaded-data identity is invalid" in str(caught.value)
                assert str(caught.value.__cause__) == "loaded-data identity mismatch"
            elif damage.startswith("raw"):
                assert "ordinary vision loaded-data identity is invalid" in str(caught.value)
                assert "prepared data digest mismatch" in str(caught.value.__cause__.__cause__)
            elif damage == "manifest":
                assert (
                    "code/lock/native/data/GPU identity mismatch" in str(caught.value)
                    or "execution identity mismatch fields: prepared_data_manifest_sha256"
                    in str(caught.value)
                )
        if damage in {"failed", "incomplete", "manifest"}:
            assert events == [("verify_ordinary_reusable_or_block", "entry"),
                              ("verify_ordinary_reusable_or_block", "failure")]
        else:
            assert events == [("verify_ordinary_reusable_or_block", "entry"),
                              ("verify_ordinary_reusable_or_block", "return"),
                              ("_verify_ordinary_vision_loaded_identity", "entry"),
                              ("_verify_ordinary_vision_loaded_identity", "return" if damage == "none" else "failure")]
        assert files == {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
    finally:
        if changed_path is not None and original is not None:
            with changed_path.open("r+b") as stream:
                stream.seek(offset)
                stream.write(original)
            with changed_path.open("rb") as stream:
                stream.seek(offset)
                assert stream.read(1) == original
        for path, content in originals.items():
            path.write_bytes(content)
            assert path.read_bytes() == content
    assert all(call in (["git", "rev-parse", "HEAD"],
                        ["git", "status", "--porcelain=v2", "--untracked-files=no"]) for call in git_calls)


@pytest.mark.parametrize("damage", ["none", "missing", "malformed", "mismatch", "manifest",
                                   "raw0", "raw1", "raw2", "raw3", "execution", "binding",
                                   "failed", "incomplete"])
def test_heldout_identity_public_reuse(
    heldout_fixture: tuple[Path, dict[str, Any]], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Exercise the real diagnostic publisher and public producer-bound reuse checks."""
    from experiments import outputs, runner
    from experiments.config import load_toml
    from experiments.errors import EvidenceIntegrityError
    from torchvision import datasets

    data_root, identity = heldout_fixture
    repo = runner.REPO_ROOT
    producer = tmp_path / "producer"
    snapshot = producer / "snapshots" / "epoch_001.pt"
    snapshot.parent.mkdir(parents=True)
    producer_source = "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
    producer_text = (repo / producer_source).read_text(encoding="utf-8")
    producer_text = producer_text.replace('root = "data"', f'root = "{data_root.relative_to(repo).as_posix()}"')
    producer_text = producer_text.replace('prepared_manifest = "data/manifest.json"',
        f'prepared_manifest = "{(data_root / "manifest.json").relative_to(repo).as_posix()}"')
    resolved = producer / "resolved.toml"
    resolved.write_text(producer_text, encoding="utf-8")
    producer_digest = _digest(resolved)
    state = {"linear.weight": torch.zeros((10, 784)), "linear.bias": torch.zeros(10)}
    model_digest = mnist._model_state_sha256(state)
    torch.save({"format": "cat_heldout_model_snapshot", "producer_seed": 0, "snapshot_epoch": 1,
                "completed_optimizer_steps": 235, "producer_resolved_toml_sha256": producer_digest,
                "model_state_sha256": model_digest, "model_state_dict": state}, snapshot)
    index_path = snapshot.parent / "index.json"
    index = {"format_version": "cat_heldout_snapshot_index_v1", "producer_seed": 0,
             "source_config": producer_source, "resolved_toml_sha256": producer_digest,
             "snapshots": [{"snapshot_epoch": 1, "completed_optimizer_steps": 235,
                            "path": "snapshots/epoch_001.pt", "byte_length": snapshot.stat().st_size,
                            "sha256": _digest(snapshot), "model_state_sha256": model_digest}]}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    producer_provenance_path = producer / "provenance.json"
    producer_provenance = {"seed": 0, "source_config": producer_source,
        "resolved_toml_sha256": producer_digest, "execution_identity": {
            "prepared_data_manifest_sha256": identity["manifest_sha256"]},
        "downloaded_file_digests": identity["raw_sha256"], "vision_raw_data_identity": identity,
        "heldout_snapshot_index": {"path": "snapshots/index.json", "sha256": _digest(index_path)}}
    producer_provenance_path.write_text(json.dumps(producer_provenance), encoding="utf-8")
    outputs._finalize_ordinary_status(producer, outputs.initial_ordinary_status(), state="completed",
                                      completed_global_step=2349)
    binding = {"producer_snapshot_index": {"path": index_path.relative_to(repo).as_posix(),
               "sha256": _digest(index_path), "producer_resolved_toml_sha256": producer_digest}}
    source = "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml"
    document = load_toml(repo / source)
    assert "data" not in document
    assert load_toml(resolved)["data"]["prepared_manifest"] == (data_root / "manifest.json").relative_to(repo).as_posix()
    result = tmp_path / "diagnostic"
    native_root = tmp_path / "native"
    native_root.mkdir()
    assert not tuple(native_root.iterdir())
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(native_root.resolve()))
    git_calls: list[list[str]] = []

    def git(command: list[str], **kwargs: Any) -> Any:
        """Return fixed Git facts only for the two approved identity queries."""
        assert command in (["git", "rev-parse", "HEAD"],
                           ["git", "status", "--porcelain=v2", "--untracked-files=no"])
        assert kwargs == {
            "cwd": repo.resolve(),
            "check": True,
            "capture_output": True,
            "text": True,
            "timeout": 5,
        }
        git_calls.append(command)
        return SimpleNamespace(stdout="a" * 40 + "\n" if command[1] == "rev-parse" else "1 controlled-fixture\n")

    monkeypatch.setattr(subprocess, "run", git)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: pytest.fail("process launch forbidden"))
    monkeypatch.setattr(outputs, "_collect_gpu_runtime_context", lambda: {"availability": "unavailable"})
    monkeypatch.setattr(runner, "_validate_run_output_root", lambda *args: tmp_path)
    monkeypatch.setattr(runner, "_run_result_path", lambda *args, **kwargs: result)
    events: list[tuple[str, str, Any]] = []

    def observe(owner: Any, name: str) -> None:
        """Record entry, return and failure while retaining the real boundary."""
        original = getattr(owner, name)
        def forward(*args: Any, **kwargs: Any) -> Any:
            events.append((name, "entry", None))
            try:
                value = original(*args, **kwargs)
            except BaseException as error:
                events.append((name, "failure", error))
                raise
            events.append((name, "return", value))
            return value
        monkeypatch.setattr(owner, name, forward)

    for owner, name in ((runner, "verify_diagnostic_reusable_or_block"),
                        (runner, "collect_ordinary_execution_identity"),
                        (runner, "_heldout_snapshot_binding"), (runner, "heldout_producer_evidence"),
                        (mnist, "verify_heldout_data"), (mnist, "verify_vision_raw_data")):
        observe(owner, name)
    evaluations: list[tuple[Any, ...]] = []

    def evaluate(config: Any, path: str, index_name: str, index_digest: str) -> dict[str, Any]:
        """Supply deterministic test products to the real diagnostic writer."""
        evaluations.append((config, path, index_name, index_digest))
        assert Path(path) == snapshot and Path(index_name) == index_path and index_digest == _digest(index_path)
        return {"draw_plan": {"format_version": "cat_heldout_draw_plan_v1", "rows": []},
                "active_set": {"active_indices": [0], "dormant_indices": [1]},
                "truth_rows": [{"truth_row_id": 0, "draw_id": 1, "truth_digest": "a" * 64,
                                "prediction_digest": "b" * 64, "sse": 0.0, "sst": 0.0,
                                "mse": 0.0, "mae": 0.0, "bias": 0.0}],
                "summary": {"snapshot_epoch": 1, "estimator": "zero", "conditional_mse": None,
                            "conditional_rmse": None, "conditional_mae": None, "conditional_bias": None,
                            "zero_fill_mse": None, "zero_fill_rmse": None, "zero_fill_mae": None,
                            "zero_fill_bias": None, "mean_fill_mse": None, "mean_fill_rmse": None,
                            "mean_fill_mae": None, "mean_fill_bias": None, "r2_hold": None,
                            "r2_applicability": "not_applicable", "r2_reason": "empty_dormant_set",
                            "gamma_active_contribution": 0.0, "gamma_dormant_contribution": 0.0,
                            "gamma_alignment": 0.0}}

    monkeypatch.setattr(mnist, "evaluate_heldout_linear_mnist", evaluate)
    launches: list[dict[str, Any]] = []
    def launch(**kwargs: Any) -> None:
        """Enter the actual worker without starting a process."""
        launches.append(kwargs)
        runner.run_worker(resolved_toml=kwargs["resolved_toml_path"], result_dir=kwargs["result_dir"],
                          evidence_mode=kwargs["evidence_mode"], source_config=source,
                          bindings_path=kwargs["bindings_path"])
    monkeypatch.setattr(runner, "launch_fresh_worker", launch)
    assert runner.run_experiment(source, tmp_path, artifact_bindings=binding) == result
    assert len(launches) == len(evaluations) == 1
    provenance_path = result / "provenance.json"
    diagnostic_provenance = json.loads(provenance_path.read_bytes())
    execution = outputs.collect_ordinary_execution_identity(repo_root=repo, config=document)
    assert execution["prepared_data_manifest_sha256"] is None
    assert diagnostic_provenance["execution_identity"] == execution
    identities = [value for name, action, value in events
                  if name == "collect_ordinary_execution_identity" and action == "return"]
    assert len(identities) == 2 and all(value == execution for value in identities)
    assert diagnostic_provenance["artifact_bindings"] == binding
    assert json.loads((result / runner.INPUT_BINDINGS_FILENAME).read_bytes()) == binding
    assert all(key in execution for key in ("native_binary_sha256", "native_manifest_sha256",
                                            "native_build_identity_digest"))
    assert not tuple(native_root.iterdir()) and git_calls
    events.clear()
    monkeypatch.setattr(runner, "launch_fresh_worker", lambda **kwargs: pytest.fail("worker relaunched"))
    monkeypatch.setattr(mnist, "evaluate_heldout_linear_mnist", lambda *args: pytest.fail("evaluator rerun"))
    monkeypatch.setattr(datasets.MNIST, "__init__", lambda *args, **kwargs: pytest.fail("dataset reopened"))

    restore: dict[Path, bytes] = {}
    changed_path = None
    original_byte = None
    try:
        if damage in {"missing", "malformed", "mismatch"}:
            restore[producer_provenance_path] = producer_provenance_path.read_bytes()
            altered = copy.deepcopy(producer_provenance)
            if damage == "missing":
                del altered["vision_raw_data_identity"]
            elif damage == "malformed":
                altered["vision_raw_data_identity"] = []
            else:
                altered["vision_raw_data_identity"]["manifest_sha256"] = "0" * 64
            producer_provenance_path.write_text(json.dumps(altered), encoding="utf-8")
        elif damage == "execution":
            restore[provenance_path] = provenance_path.read_bytes()
            inventory_path = result / "artifact_hashes.json"
            restore[inventory_path] = inventory_path.read_bytes()
            changed = copy.deepcopy(diagnostic_provenance)
            changed["execution_identity"]["git_commit"] = "b" * 40
            provenance_path.write_text(json.dumps(changed), encoding="utf-8")
            rows = outputs.load_artifact_hashes(result)
            outputs.write_artifact_hashes(result, [row.path for row in rows])
        elif damage in {"failed", "incomplete"}:
            status_path = result / "status.json"
            restore[status_path] = status_path.read_bytes()
            status = json.loads(restore[status_path])
            status["state"] = "failed" if damage == "failed" else "running"
            status_path.write_text(json.dumps(status), encoding="utf-8")
        if damage == "manifest" or damage.startswith("raw") or damage == "binding":
            changed_path = (data_root / "manifest.json" if damage == "manifest" else snapshot if damage == "binding"
                            else data_root / list(identity["raw_sha256"])[int(damage[-1])])
            offset = 0 if damage in {"manifest", "binding"} else (16 if "images" in changed_path.name else 8)
            with changed_path.open("r+b") as stream:
                stream.seek(offset)
                original_byte = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([original_byte[0] ^ 1]))
        result_bytes = {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        producer_bytes = {path.relative_to(producer): path.read_bytes() for path in producer.rglob("*") if path.is_file()}
        if damage == "none":
            assert runner.run_experiment(source, tmp_path, artifact_bindings=binding) == result
        else:
            expected_error = outputs.ExistingResultError if damage in {"execution", "failed", "incomplete"} else EvidenceIntegrityError
            with pytest.raises(expected_error) as caught:
                runner.run_experiment(source, tmp_path, artifact_bindings=binding)
            if expected_error is EvidenceIntegrityError:
                assert str(caught.value) == "heldout snapshot mismatch"
                if damage in {"missing", "malformed", "mismatch"}:
                    assert "producer loaded identity mismatch" in str(caught.value.__cause__)
                if damage == "manifest":
                    assert "manifest digest mismatch" in str(caught.value.__cause__.__cause__)
                if damage.startswith("raw"):
                    assert "prepared data digest mismatch" in str(caught.value.__cause__.__cause__)
        observed = [(name, action) for name, action, _ in events]
        if damage in {"execution", "failed", "incomplete"}:
            assert ("verify_diagnostic_reusable_or_block", "failure") in observed
            assert ("_heldout_snapshot_binding", "entry") not in observed
        else:
            assert ("verify_diagnostic_reusable_or_block", "return") in observed
            assert any(name == "collect_ordinary_execution_identity" and action == "return" and value == execution
                       for name, action, value in events)
            assert ("_heldout_snapshot_binding", "entry") in observed
            if damage == "binding":
                assert ("_heldout_snapshot_binding", "failure") in observed
                assert ("verify_heldout_data", "entry") not in observed
            else:
                assert ("_heldout_snapshot_binding", "return") in observed
                assert ("verify_heldout_data", "entry") in observed
                if damage == "none":
                    assert any(name == "verify_heldout_data" and action == "return" and value == identity
                               for name, action, value in events)
                else:
                    assert ("verify_heldout_data", "failure") in observed
        assert result_bytes == {path.relative_to(result): path.read_bytes() for path in result.rglob("*") if path.is_file()}
        assert producer_bytes == {path.relative_to(producer): path.read_bytes() for path in producer.rglob("*") if path.is_file()}
        assert outputs.collect_ordinary_execution_identity(repo_root=repo, config=document) == execution
        assert len(launches) == len(evaluations) == 1
    finally:
        if changed_path is not None and original_byte is not None:
            with changed_path.open("r+b") as stream:
                stream.seek(offset)
                stream.write(original_byte)
        for path, contents in restore.items():
            path.write_bytes(contents)
    assert _digest(data_root / "manifest.json") == identity["manifest_sha256"]
    assert {name: _digest(data_root / name) for name in identity["raw_sha256"]} == identity["raw_sha256"]


def test_heldout_data_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The producer returns the exact verified identity with authenticated bytes."""
    consumer, snapshot, payload = _producer_evidence(tmp_path)
    expected = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["datasets"][0]["sha256"]
    original = snapshot.read_bytes()
    def load(stream: Any, **kwargs: Any) -> Any:
        assert stream.getvalue() == original
        assert kwargs == {"map_location": "cuda", "weights_only": True}
        return payload
    monkeypatch.setattr(torch, "load", load)
    result = mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json",
                                             _digest(snapshot.parent / "index.json"))
    identity = result.get("vision_raw_data_identity")
    assert identity is not None
    assert identity["dataset"] == "MNIST"
    assert identity["manifest_sha256"] == _digest(tmp_path / "manifest.json")
    assert identity["raw_sha256"] == {key: value for key, value in expected.items() if "/raw/" in key}


@pytest.fixture(scope="module")
def heldout_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Share the canonical source files across isolated producer packages."""
    root = tmp_path_factory.mktemp("heldout_canonical")
    return root, _prepared(root, "MNIST")


@pytest.mark.parametrize("case", ["order", "data", "targets", "raw_data", "raw_targets"])
def test_heldout_replacement_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
                                       heldout_fixture: tuple[Path, dict[str, Any]]) -> None:
    """Reject changed train tensors and verify data before model construction."""
    consumer, snapshot, payload = _producer_evidence(tmp_path)
    if case != "order":
        from torchvision import datasets
        from experiments.errors import EvidenceIntegrityError

        fixture_root, identity = heldout_fixture
        for relative in (*identity["raw_sha256"], "MNIST/provenance.json", "manifest.json"):
            shutil.copyfile(fixture_root / relative, tmp_path / relative)
        provenance_path = snapshot.parent.parent / "provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provenance["execution_identity"]["prepared_data_manifest_sha256"] = identity["manifest_sha256"]
        provenance["downloaded_file_digests"] = identity["raw_sha256"]
        provenance["vision_raw_data_identity"] = identity
        provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
        snapshot_bytes = snapshot.read_bytes()
        def load(stream: Any, **kwargs: Any) -> Any:
            assert stream.getvalue() == snapshot_bytes
            assert kwargs == {"map_location": "cuda", "weights_only": True}
            return payload
        monkeypatch.setattr(torch, "load", load)
        producer = mnist._load_and_verify_producer(consumer, snapshot, snapshot.parent / "index.json",
                                                   _digest(snapshot.parent / "index.json"))
        original = datasets.MNIST.__init__
        def changed(self: Any, *args: Any, **kwargs: Any) -> None:
            if case.startswith("raw_"):
                field = case[4:]
                filename = "train-images-idx3-ubyte" if field == "data" else "train-labels-idx1-ubyte"
                offset = 16 if field == "data" else 8
                with (tmp_path / "MNIST" / "raw" / filename).open("r+b") as stream:
                    stream.seek(offset)
                    saved = stream.read(1)
                    stream.seek(offset)
                    stream.write(b"\x01")
                    stream.flush()
                    try:
                        original(self, *args, **kwargs)
                    finally:
                        stream.seek(offset)
                        stream.write(saved)
                return
            original(self, *args, **kwargs)
            getattr(self, case).reshape(-1)[0] = 1
        monkeypatch.setattr(datasets.MNIST, "__init__", changed)
        kwargs = ({"vision_raw_data_identity": producer["vision_raw_data_identity"]}
                  if "vision_raw_data_identity" in inspect.signature(mnist._mnist_train_dataset).parameters else {})
        with pytest.raises(EvidenceIntegrityError, match="heldout snapshot mismatch"):
            mnist._mnist_train_dataset(producer["config"], **kwargs)
        return
    consumer.use_case = SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist")
    events: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: events.append("seed"))
    def model() -> None:
        events.append("model")
        raise ValueError("model reached before data")
    def dataset(*args: Any, **kwargs: Any) -> None:
        events.append("dataset")
        raise ValueError("invalid dataset")
    monkeypatch.setattr(mnist, "MNISTLinear", model)
    monkeypatch.setattr(mnist, "_mnist_train_dataset", dataset)
    with pytest.raises(ValueError):
        mnist.evaluate_heldout_linear_mnist(consumer, str(snapshot), str(snapshot.parent / "index.json"),
                                            _digest(snapshot.parent / "index.json"))
    assert events == ["seed", "dataset"]
