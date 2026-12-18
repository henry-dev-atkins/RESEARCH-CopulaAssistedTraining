"""Prepared-dataset command and manifest tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import prep_data


def _vision_identity_fixture(root: Path, name: str, split: str, damage: str,
                             raw_source: Path | None = None) -> None:
    """Create canonical-size local IDX and processed tensors without downloads."""
    import torch

    dataset = "MNIST" if name == "mnist" else "FashionMNIST"
    raw = root / dataset / "raw"
    processed = root / dataset / "processed"
    raw.mkdir(parents=True)
    if damage != "raw_only":
        processed.mkdir(parents=True)
    for prefix, count, filename in (("train", 60_000, "training.pt"), ("t10k", 10_000, "test.pt")):
        images = torch.zeros((count, 28, 28), dtype=torch.uint8)
        labels = torch.zeros(count, dtype=torch.int64)
        if damage != "missing_raw":
            image_path = raw / f"{prefix}-images-idx3-ubyte"
            label_path = raw / f"{prefix}-labels-idx1-ubyte"
            if damage == "malformed" and prefix == split:
                image_path.write_bytes(b"invalid")
            elif raw_source is not None:
                os.link(raw_source / image_path.name, image_path)
            else:
                image_path.write_bytes(struct.pack(">IIII", 2051, count, 28, 28) + images.numpy().tobytes())
            if raw_source is not None:
                os.link(raw_source / label_path.name, label_path)
            else:
                label_path.write_bytes(struct.pack(">II", 2049, count) + bytes(count))
        if damage == "raw_only":
            continue
        if prefix == split:
            if damage == "image_dtype":
                images = images.to(torch.int16)
            elif damage == "label_dtype":
                labels = labels.to(torch.int32)
            elif damage == "image_layout":
                images = images.transpose(1, 2)
            elif damage == "label_layout":
                labels = torch.zeros(count * 2, dtype=torch.int64)[::2]
            elif damage == "image_shape":
                images = images.reshape(count, 784)
            elif damage == "label_shape":
                labels = labels.reshape(count, 1)
            elif damage == "image_nontensor":
                images = [0] * count
            elif damage == "label_nontensor":
                labels = [0] * count
            elif damage == "label_negative":
                labels[0] = -1
            elif damage == "label_high":
                labels[0] = 10
            elif damage == "image_value":
                images[0, 0, 0] = 1
            elif damage == "label_value":
                labels[0] = 1
            if damage in {"image_dtype", "image_layout"}:
                assert torch.equal(images, torch.zeros((count, 28, 28), dtype=torch.uint8))
                if damage == "image_layout":
                    assert not images.is_contiguous()
            if damage in {"label_dtype", "label_layout"}:
                assert torch.equal(labels, torch.zeros(count, dtype=torch.int64))
                if damage == "label_layout":
                    assert not labels.is_contiguous()
        torch.save((images, labels), processed / filename)


_VISION_DAMAGE = ("valid", "raw_only", "malformed", "image_dtype", "label_dtype", "image_layout",
                  "label_layout", "image_shape", "label_shape", "image_nontensor", "label_nontensor",
                  "label_negative", "label_high", "image_value", "label_value")


@pytest.mark.parametrize("name", ["mnist", "fashion_mnist"])
@pytest.mark.parametrize("processed", [False, True])
@pytest.mark.parametrize("case", ["missing", "directory", "archive", "download_incomplete", "download_directory"])
@pytest.mark.parametrize("position", range(4))
def test_vision_preparation_unsafe_raw_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             name: str, processed: bool, case: str, position: int) -> None:
    """Reject unsafe raw states before download or a second constructor."""
    import torch
    from torchvision import datasets

    dataset = "MNIST" if name == "mnist" else "FashionMNIST"
    raw = tmp_path / dataset / "raw"
    raw.mkdir(parents=True)
    files = [raw / filename for filename in prep_data.VISION_RAW_FILES]
    if case in {"missing", "directory"}:
        for index, path in enumerate(files):
            if index != position:
                path.write_bytes(b"existing raw data")
        if case == "directory":
            files[position].mkdir()
    elif case == "archive":
        (raw / (files[position].name + ".gz")).write_bytes(b"existing archive")
    if processed:
        processed_dir = raw.parent / "processed"
        processed_dir.mkdir()
        for filename in ("training.pt", "test.pt"):
            torch.save((torch.zeros(1), torch.zeros(1)), processed_dir / filename)

    before = {path: (path.is_symlink(), os.readlink(path) if path.is_symlink() else
                     path.read_bytes() if path.is_file() else None)
              for path in tmp_path.rglob("*")}
    downloads: list[str] = []
    constructors: list[bool] = []
    original_init = datasets.MNIST.__init__

    def count_init(self: Any, *args: Any, **kwargs: Any) -> None:
        """Record real torchvision constructor calls."""
        constructors.append(bool(kwargs["train"]))
        original_init(self, *args, **kwargs)

    def controlled_download(self: Any) -> None:
        """Trap downloads and create only the specified incomplete result."""
        downloads.append(self.__class__.__name__)
        if case not in {"download_incomplete", "download_directory"}:
            pytest.fail("unsafe download attempted")
        for index, path in enumerate(files):
            if index != position:
                path.write_bytes(b"downloaded fixture data")
        if case == "download_directory":
            files[position].mkdir()

    monkeypatch.setattr(datasets.MNIST, "__init__", count_init)
    monkeypatch.setattr(datasets.MNIST, "download", controlled_download)
    with pytest.raises(prep_data.DatasetPreparationError):
        prep_data.main([name, "--root", str(tmp_path)])
    if case.startswith("download_"):
        assert downloads == [dataset]
        assert constructors == [True]
        assert all(files[index].read_bytes() == b"downloaded fixture data"
                   for index in range(4) if index != position)
        assert files[position].is_dir() if case == "download_directory" else not files[position].exists()
    else:
        assert not downloads
        assert not constructors
    assert not (tmp_path / "manifest.json").exists()
    for path, (is_link, value) in before.items():
        assert path.is_symlink() == is_link
        if is_link:
            assert os.readlink(path) == value
        elif value is not None:
            assert path.read_bytes() == value
        else:
            assert path.is_dir()


@pytest.mark.parametrize("name", ["mnist", "fashion_mnist"])
@pytest.mark.parametrize("processed", [False, True])
@pytest.mark.parametrize("other_files", [False, True])
@pytest.mark.parametrize("position", range(4))
def test_vision_preparation_real_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         name: str, processed: bool, other_files: bool, position: int) -> None:
    """Check real dangling-link preservation on a host with link privileges."""
    import torch
    from torchvision import datasets

    raw = tmp_path / ("MNIST" if name == "mnist" else "FashionMNIST") / "raw"
    raw.mkdir(parents=True)
    files = [raw / filename for filename in prep_data.VISION_RAW_FILES]
    if other_files:
        for index, path in enumerate(files):
            if index != position:
                path.write_bytes(b"existing raw data")
    target = raw / "missing-target"
    try:
        files[position].symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable; real-link proof deferred")
        raise
    if processed:
        directory = raw.parent / "processed"
        directory.mkdir()
        for filename in ("training.pt", "test.pt"):
            torch.save((torch.zeros(1), torch.zeros(1)), directory / filename)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(datasets.MNIST, "__init__", lambda *args, **kwargs: pytest.fail("constructor called"))
    monkeypatch.setattr(datasets.MNIST, "download", lambda *args, **kwargs: pytest.fail("download called"))
    with pytest.raises(prep_data.DatasetPreparationError):
        prep_data.main([name, "--root", str(tmp_path)])
    assert files[position].is_symlink()
    assert os.readlink(files[position]) == str(target)
    assert not target.exists()
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / prep_data.DATASET_MANIFEST_SPECS[name].relative_paths[-1]).exists()


@pytest.mark.parametrize("name", ["mnist", "fashion_mnist"])
@pytest.mark.parametrize("processed", [False, True])
@pytest.mark.parametrize("other_files", [False, True])
@pytest.mark.parametrize("position", range(4))
def test_vision_preparation_simulated_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              vision_raw_source: Path, name: str, processed: bool,
                                              other_files: bool, position: int) -> None:
    """Check a single simulated link observation at the real entry point."""
    import torch
    from torchvision import datasets

    raw = tmp_path / ("MNIST" if name == "mnist" else "FashionMNIST") / "raw"
    raw.mkdir(parents=True)
    files = [raw / filename for filename in prep_data.VISION_RAW_FILES]
    if other_files:
        for index, path in enumerate(files):
            if index != position:
                path.write_bytes(b"existing raw data")
    if processed:
        directory = raw.parent / "processed"
        directory.mkdir()
        for filename in ("training.pt", "test.pt"):
            torch.save((torch.zeros(1), torch.zeros(1)), directory / filename)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    observed: list[Path] = []
    original = Path.is_symlink

    def observed_link(path: Path) -> bool:
        """Simulate the selected absent path and delegate all others."""
        if path == files[position]:
            observed.append(path)
            return True
        return original(path)

    assert not files[position].exists() and not files[position].is_file()
    monkeypatch.setattr(Path, "is_symlink", observed_link)
    monkeypatch.setattr(datasets.MNIST, "__init__", lambda *args, **kwargs: pytest.fail("constructor called"))
    monkeypatch.setattr(datasets.MNIST, "download", lambda *args, **kwargs: pytest.fail("download called"))
    with pytest.raises(prep_data.DatasetPreparationError):
        prep_data.main([name, "--root", str(tmp_path)])
    assert observed
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / prep_data.DATASET_MANIFEST_SPECS[name].relative_paths[-1]).exists()
    if position == 0 and not other_files:
        monkeypatch.undo()
        class DownloadReached(Exception):
            """Signal the controlled download boundary without network access."""

        sentinel = DownloadReached()
        download_calls: list[str] = []
        def stop_download(self: Any) -> None:
            """Stop at the download boundary before any mutation."""
            download_calls.append(self.__class__.__name__)
            raise sentinel

        monkeypatch.setattr(datasets.MNIST, "download", stop_download)
        with pytest.raises(prep_data.DatasetPreparationError) as failure:
            prep_data.main([name, "--root", str(tmp_path / "empty-control")])
        assert failure.value.__cause__ is sentinel
        assert download_calls == [raw.parent.name]
        monkeypatch.undo()
        for simulate_link in (False, True):
            root = tmp_path / ("regular-link" if simulate_link else "regular-control")
            _vision_identity_fixture(root, name, "train", "raw_only", vision_raw_source)
            selected = root / raw.parent.name / "raw" / prep_data.VISION_RAW_FILES[0]
            assert selected.exists() and selected.is_file()
            if simulate_link:
                def regular_link(path: Path) -> bool:
                    """Simulate a link to a regular file for one exact path."""
                    return path == selected or original(path)
                monkeypatch.setattr(Path, "is_symlink", regular_link)
            def safe_download(self: Any) -> None:
                """Allow torchvision's complete local raw set only."""
                if not self._check_exists():
                    pytest.fail("network download forbidden")
            monkeypatch.setattr(datasets.MNIST, "download", safe_download)
            assert prep_data.main([name, "--root", str(root)]) == 0
            monkeypatch.undo()


@pytest.fixture(scope="session")
def vision_raw_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Share immutable test-owned IDX bytes within the fresh pytest base."""
    root = tmp_path_factory.mktemp("vision_raw")
    _vision_identity_fixture(root, "mnist", "train", "raw_only")
    return root / "MNIST" / "raw"


@pytest.mark.parametrize("name", ["mnist", "fashion_mnist"])
@pytest.mark.parametrize("split", ["train", "t10k"])
@pytest.mark.parametrize("damage", (*_VISION_DAMAGE, "missing_raw"))
def test_vision_preparation_raw_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         vision_raw_source: Path, name: str, split: str, damage: str) -> None:
    """Fresh preparation checks the real loaded tensors against local IDX files."""
    from torchvision import datasets

    _vision_identity_fixture(tmp_path, name, split, damage, vision_raw_source)
    original_files = {path: prep_data.sha256_file(path) for path in tmp_path.rglob("*") if path.is_file()}
    def local_download(self: Any) -> None:
        """Write only missing fixture data and forbid network access."""
        raw = Path(self.raw_folder)
        if damage == "missing_raw" and not any((raw / filename).exists() for filename in prep_data.VISION_RAW_FILES):
            for prefix, count in (("train", 60_000), ("t10k", 10_000)):
                (raw / f"{prefix}-images-idx3-ubyte").write_bytes(
                    struct.pack(">IIII", 2051, count, 28, 28) + bytes(count * 28 * 28))
                (raw / f"{prefix}-labels-idx1-ubyte").write_bytes(
                    struct.pack(">II", 2049, count) + bytes(count))
        elif not all((raw / filename).is_file() for filename in prep_data.VISION_RAW_FILES):
            pytest.fail("network download forbidden")

    monkeypatch.setattr(datasets.MNIST, "download", local_download)
    if damage in {"valid", "raw_only", "missing_raw"}:
        assert prep_data.main([name, "--root", str(tmp_path)]) == 0
    else:
        with pytest.raises(prep_data.DatasetPreparationError):
            prep_data.main([name, "--root", str(tmp_path)])
        assert not (tmp_path / "manifest.json").exists()
        assert {path: prep_data.sha256_file(path) for path in original_files} == original_files


@pytest.mark.parametrize("name", ["mnist", "fashion_mnist"])
@pytest.mark.parametrize("split", ["train", "t10k"])
@pytest.mark.parametrize("damage", _VISION_DAMAGE)
def test_vision_preparation_reuse_raw_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               vision_raw_source: Path, name: str, split: str, damage: str) -> None:
    """Reuse checks the real loaded tensors and preserves the manifest."""
    from torchvision import datasets

    _vision_identity_fixture(tmp_path, name, split, damage, vision_raw_source)
    paths = prep_data.DATASET_MANIFEST_SPECS[name].relative_paths
    provenance = tmp_path / paths[-1]
    prep_data.write_json(provenance, {"dataset": name, "torchvision_version": "test",
                                    "downloaded_file_digests": prep_data._hash_relative_paths(tmp_path, paths[:-1])})
    entry = prep_data.PreparedDataset(name, prep_data.DATASET_MANIFEST_SPECS[name].revision_prefix + "test",
                                      paths, prep_data._hash_relative_paths(tmp_path, paths))
    manifest = tmp_path / "manifest.json"
    prep_data.write_manifest([entry], manifest)
    before = manifest.read_bytes()
    original_files = {path: prep_data.sha256_file(path) for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(datasets.MNIST, "download", lambda self: pytest.fail("network download forbidden"))
    if damage in {"valid", "raw_only"}:
        assert prep_data.main([name, "--root", str(tmp_path)]) == 0
    else:
        with pytest.raises(prep_data.DatasetPreparationError):
            prep_data.main([name, "--root", str(tmp_path)])
    assert manifest.read_bytes() == before
    assert {path: prep_data.sha256_file(path) for path in original_files} == original_files


def _write_required_files(root: Path, dataset_name: str) -> dict[str, str]:
    spec = prep_data.DATASET_MANIFEST_SPECS[dataset_name]
    digests: dict[str, str] = {}
    for index, relative_path in enumerate(spec.relative_paths):
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"{dataset_name}-required-file-{index}".encode("utf-8")
        path.write_bytes(payload)
        digests[relative_path] = hashlib.sha256(payload).hexdigest()
    return digests


def _valid_entry(root: Path, dataset_name: str) -> dict[str, object]:
    spec = prep_data.DATASET_MANIFEST_SPECS[dataset_name]
    return {
        "name": dataset_name,
        "revision": f"{spec.revision_prefix}test",
        "relative_paths": list(spec.relative_paths),
        "sha256": _write_required_files(root, dataset_name),
    }


def _valid_payload(root: Path, *dataset_names: str) -> dict[str, object]:
    return {
        "format_version": prep_data.MANIFEST_FORMAT_VERSION,
        "datasets": [_valid_entry(root, dataset_name) for dataset_name in dataset_names],
    }


def _prepared_from_raw(raw_entry: dict[str, object]) -> prep_data.PreparedDataset:
    return prep_data.PreparedDataset(
        name=str(raw_entry["name"]),
        revision=str(raw_entry["revision"]),
        relative_paths=tuple(raw_entry["relative_paths"]),
        sha256=dict(raw_entry["sha256"]),
    )


def _valid_vision_entry(root: Path, name: str) -> dict[str, object]:
    """Create an offline vision entry with matching provenance."""
    if name in {"mnist", "fashion_mnist"}:
        _vision_identity_fixture(root, name, "train", "raw_only")
        spec = prep_data.DATASET_MANIFEST_SPECS[name]
        entry = {"name": name, "revision": f"{spec.revision_prefix}test",
                 "relative_paths": list(spec.relative_paths),
                 "sha256": prep_data._hash_relative_paths(root, spec.relative_paths[:-1])}
    else:
        entry = _valid_entry(root, name)
    paths = prep_data.DATASET_MANIFEST_SPECS[name].relative_paths
    provenance = root / paths[-1]
    prep_data.write_json(provenance, {
        "dataset": name,
        "torchvision_version": "test",
        "downloaded_file_digests": {path: entry["sha256"][path] for path in paths[:-1]},
    })
    entry["sha256"][paths[-1]] = prep_data.sha256_file(provenance)
    return entry


def _movielens_reuse_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Create a verified synthetic API-backed MovieLens root for tests."""
    entry = _valid_entry(root, "movielens100k")
    entry["revision"] = "huggingface-includeno-movielens-100k-4f9df57-u1-base-u1-test"
    provenance = root / "movielens100k/provenance.json"
    prep_data.write_json(provenance, {
        "dataset": "MovieLens-100K",
        "dataset_repository": prep_data.MOVIELENS100K_REPOSITORY,
        "dataset_revision": prep_data.MOVIELENS100K_REVISION,
        "protocol": "api-u1-base-u1-test",
        "base_interactions": 80000,
        "test_interactions": 20000,
        "file_sha256": prep_data._hash_relative_paths(
            root,
            tuple(f"ml-100k/{filename}" for filename in prep_data.MOVIELENS100K_SOURCE_FILES),
        ),
    })
    entry["sha256"]["movielens100k/provenance.json"] = prep_data.sha256_file(provenance)
    prep_data.write_manifest([_prepared_from_raw(entry)], root / "manifest.json")
    return entry


def _repin_movielens_files(root: Path, entry: dict[str, object]) -> None:
    """Update the manifest after changing a synthetic API source file."""
    provenance = root / "movielens100k/provenance.json"
    info = json.loads(provenance.read_text(encoding="utf-8"))
    info["file_sha256"] = prep_data._hash_relative_paths(
        root,
        tuple(f"ml-100k/{filename}" for filename in prep_data.MOVIELENS100K_SOURCE_FILES),
    )
    prep_data.write_json(provenance, info)
    entry["sha256"]["movielens100k/provenance.json"] = prep_data.sha256_file(provenance)
    prep_data.write_manifest([_prepared_from_raw(entry)], root / "manifest.json")


def test_movielens_reuse_file_error_is_specific(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed API source file is reported before any new preparation."""
    from experiments.workloads import movielens

    entry = _movielens_reuse_fixture(tmp_path, monkeypatch)
    manifest = tmp_path / "manifest.json"
    movielens._verify_manifest(tmp_path, manifest)
    assert prep_data.main(["movielens100k", "--root", str(tmp_path)]) == 0
    (tmp_path / "ml-100k/u1.base").write_bytes(b"changed")
    before = manifest.read_bytes()
    calls: list[str] = []

    def unexpected(name: str, *args: Any) -> None:
        calls.append(name)
        raise AssertionError("preparer ran before API file validation")

    monkeypatch.setattr(prep_data, "prepare_dataset", unexpected)
    with pytest.raises(prep_data.DatasetPreparationError) as error:
        prep_data.main(["cifar10", "movielens100k", "--root", str(tmp_path)])
    assert "Prepared-data SHA-256 mismatch: ml-100k/u1.base" in str(error.value), (
        f"outer={error.value!s}, cause={error.value.__cause__!s}"
    )
    assert calls == []
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("mode", ("missing", "mismatch", "provenance", "corrupt"))
def test_movielens_reuse_api_file_failure_causes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """Both boundaries preserve API file and provenance errors."""
    from experiments.workloads import movielens

    entry = _movielens_reuse_fixture(tmp_path, monkeypatch)
    manifest = tmp_path / "manifest.json"
    movielens._verify_manifest(tmp_path, manifest)
    assert prep_data.main(["movielens100k", "--root", str(tmp_path)]) == 0
    member = "ml-100k/u1.base"
    if mode == "missing":
        (tmp_path / member).unlink()
    elif mode == "mismatch":
        (tmp_path / member).write_bytes(b"changed")
    elif mode == "provenance":
        provenance = tmp_path / "movielens100k/provenance.json"
        info = json.loads(provenance.read_text(encoding="utf-8"))
        info["dataset_revision"] = "wrong"
        prep_data.write_json(provenance, info)
    else:
        (tmp_path / member).write_bytes(b"invalid source")
    before = manifest.read_bytes()
    calls: list[str] = []

    def unexpected(name: str, *args: Any) -> None:
        calls.append(name)
        raise AssertionError("preparer ran before archive validation")

    monkeypatch.setattr(prep_data, "prepare_dataset", unexpected)
    consumer_error_type = FileNotFoundError if mode == "missing" else movielens.CATConfigurationError
    with pytest.raises(consumer_error_type) as consumer_error:
        movielens._verify_manifest(tmp_path, manifest)
    with pytest.raises(prep_data.DatasetPreparationError) as producer_error:
        prep_data.main(["cifar10", "movielens100k", "--root", str(tmp_path)])
    if mode == "provenance":
        assert "provenance is invalid" in str(consumer_error.value)
        assert "provenance is invalid" in str(producer_error.value) or "SHA-256 mismatch" in str(producer_error.value)
    else:
        assert "file" in str(consumer_error.value).lower() or "sha-256" in str(consumer_error.value).lower()
        assert member in str(consumer_error.value)
        assert "Prepared-data" in str(producer_error.value) or "MovieLens" in str(producer_error.value)
    assert calls == []
    assert manifest.read_bytes() == before


def test_existing_prepared_dataset_survives_later_failure_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later failure cannot alter an already published dataset."""
    entry = _valid_vision_entry(tmp_path, "mnist")
    prep_data.write_manifest([_prepared_from_raw(entry)], tmp_path / "manifest.json")
    manifest = (tmp_path / "manifest.json").read_bytes()
    raw = tmp_path / prep_data.MNIST_REQUIRED_RAW_FILES[0]
    original = raw.read_bytes()
    calls: list[str] = []
    fail = True

    def fake_prepare(name: str, root: Path, options: prep_data.DownloadOptions) -> prep_data.PreparedDataset:
        calls.append(name)
        if name == "mnist":
            raw.write_bytes(b"rewritten")
            return _prepared_from_raw(entry)
        if fail:
            raise prep_data.DatasetPreparationError("cifar source failed")
        return _prepared_from_raw(_valid_entry(root, name))

    monkeypatch.setattr(prep_data, "prepare_dataset", fake_prepare)
    with pytest.raises(prep_data.DatasetPreparationError, match="cifar source failed"):
        prep_data.main(["mnist", "cifar10", "--root", str(tmp_path)])
    assert calls == ["cifar10"]
    assert raw.read_bytes() == original
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    fail = False
    assert prep_data.main(["mnist", "cifar10", "--root", str(tmp_path)]) == 0
    assert calls == ["cifar10", "cifar10"]
    assert raw.read_bytes() == original


@pytest.mark.parametrize("damage", ("missing", "altered"))
def test_corrupt_published_dataset_blocks_before_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """Missing or changed published files prevent every preparer call."""
    paths = prep_data.MNIST_REQUIRED_RAW_FILES
    hashes: dict[str, str] = {}
    for index, relative in enumerate(paths):
        path = tmp_path / relative
        payload = f"original-{index}".encode()
        hashes[relative] = hashlib.sha256(payload).hexdigest()
        if index or damage == "altered":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"changed" if index == 0 else payload)
    payload = {"format_version": prep_data.MANIFEST_FORMAT_VERSION, "datasets": [{
        "name": "mnist", "revision": "torchvision-mnist-test",
        "relative_paths": list(paths), "sha256": hashes,
    }]}
    (tmp_path / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(prep_data, "prepare_dataset", lambda name, *args: calls.append(name))
    with pytest.raises(prep_data.DatasetPreparationError):
        prep_data.main(["cifar10", "mnist", "--root", str(tmp_path)])
    assert calls == []


@pytest.mark.parametrize("name,damage", [
    ("mnist", "identity"), ("mnist", "raw"),
    ("fashion_mnist", "identity"), ("fashion_mnist", "raw"),
    ("cifar10", "identity"), ("cifar10", "raw"),
    ("wikitext2", "config"), ("wikitext2", "counts"),
    ("wikitext2", "parquet"), ("wikitext2", "revision"),
    ("glue", "task"), ("glue", "counts_sst2"), ("glue", "counts_mrpc"),
    ("glue", "counts_cola"), ("glue", "counts_rte"),
    ("glue", "vocab"), ("glue", "revision"),
    ("movielens100k", "missing_file"), ("movielens100k", "file_digest"),
    ("movielens100k", "revision"), ("movielens100k", "provenance"),
])
def test_existing_requested_reuse_contracts_checked_before_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, damage: str,
) -> None:
    """Reject self-consistent invalid metadata before any preparation."""
    from experiments import runner
    from experiments.workloads import glue, movielens, wikitext2

    entry = _valid_vision_entry(tmp_path, name) if name in {"mnist", "fashion_mnist", "cifar10"} else _valid_entry(tmp_path, name)
    manifest = tmp_path / "manifest.json"
    info_path: Path | None = None
    info: dict[str, Any] = {}
    if name == "wikitext2":
        entry["revision"] = f"huggingface-wikitext2-{prep_data.WIKITEXT_REVISION}-test"
        info_path = tmp_path / "wikitext2/dataset_info.json"
        info = {"dataset": prep_data.WIKITEXT_DATASET, "config": prep_data.WIKITEXT_CONFIG,
                "dataset_revision": prep_data.WIKITEXT_REVISION, "split_counts": dict(prep_data.WIKITEXT_SPLIT_COUNTS),
                "parquet_sha256": {split: "a" * 64 for split in prep_data.WIKITEXT_SPLIT_COUNTS}}
    elif name == "glue":
        entry["revision"] = f"huggingface-glue-bert-base-uncased-{prep_data.GLUE_REVISION}-{prep_data.GLUE_BERT_REVISION}-data-tokenizer"
        info_path = tmp_path / "glue/dataset_info.json"
        info = {"dataset": prep_data.GLUE_DATASET, "dataset_revision": prep_data.GLUE_REVISION,
                "tasks": list(prep_data.GLUE_TASKS),
                "split_counts": {task: {"train": 1, "validation": 1} for task in prep_data.GLUE_TASKS}}
        tokenizer_path = tmp_path / "glue/bert-base-uncased-tokenizer.json"
        prep_data.write_json(tokenizer_path, {"tokenizer": prep_data.GLUE_BERT_CHECKPOINT,
            "checkpoint": prep_data.GLUE_BERT_CHECKPOINT, "checkpoint_revision": prep_data.GLUE_BERT_REVISION,
            "vocab_size": 30522})
        entry["sha256"][tokenizer_path.relative_to(tmp_path).as_posix()] = prep_data.sha256_file(tokenizer_path)
    elif name == "movielens100k":
        entry["revision"] = "huggingface-includeno-movielens-100k-4f9df57-u1-base-u1-test"
        info_path = tmp_path / "movielens100k/provenance.json"
        info = {
            "dataset": "MovieLens-100K",
            "dataset_repository": prep_data.MOVIELENS100K_REPOSITORY,
            "dataset_revision": prep_data.MOVIELENS100K_REVISION,
            "protocol": "api-u1-base-u1-test",
            "base_interactions": 80000,
            "test_interactions": 20000,
            "file_sha256": prep_data._hash_relative_paths(
                tmp_path,
                tuple(f"ml-100k/{filename}" for filename in prep_data.MOVIELENS100K_SOURCE_FILES),
            ),
        }
    if info_path is not None:
        prep_data.write_json(info_path, info)
        entry["sha256"][info_path.relative_to(tmp_path).as_posix()] = prep_data.sha256_file(info_path)
    if name == "movielens100k":
        if damage in {"revision", "provenance"}:
            entry["sha256"]["movielens100k/provenance.json"] = prep_data.sha256_file(
                tmp_path / "movielens100k/provenance.json"
            )
        manifest.write_text(json.dumps({
            "format_version": prep_data.MANIFEST_FORMAT_VERSION,
            "datasets": [prep_data.asdict(_prepared_from_raw(entry))],
        }), encoding="utf-8")
    else:
        prep_data.write_manifest([_prepared_from_raw(entry)], manifest)

    def consumer() -> None:
        if name == "wikitext2":
            wikitext2._verify_prepared_wikitext(tmp_path, manifest)
        elif name == "glue":
            for task in prep_data.GLUE_TASKS:
                glue._verify_prepared_glue(tmp_path, manifest, task=task)
        elif name == "movielens100k":
            movielens._verify_manifest(tmp_path, manifest)
        else:
            dataset = {"mnist": "MNIST", "fashion_mnist": "FashionMNIST", "cifar10": "CIFAR10"}[name]
            runner._ordinary_vision_data_provenance(SimpleNamespace(data=SimpleNamespace(dataset=dataset, root=str(tmp_path), prepared_manifest=str(manifest))))

    consumer()
    original_manifest = manifest.read_bytes()
    with monkeypatch.context() as guard:
        def reject_prepare(*args: Any) -> None:
            raise AssertionError("verified dataset was prepared again")
        guard.setattr(prep_data, "prepare_dataset", reject_prepare)
        assert prep_data.main([name, "--root", str(tmp_path)]) == 0
    assert manifest.read_bytes() == original_manifest
    if name in {"mnist", "fashion_mnist", "cifar10"}:
        info_path = tmp_path / prep_data.DATASET_MANIFEST_SPECS[name].relative_paths[-1]
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if damage == "identity":
            info["dataset"] = "wrong"
        else:
            info["downloaded_file_digests"][prep_data.DATASET_MANIFEST_SPECS[name].relative_paths[0]] = "0" * 64
    elif damage == "config":
        info["config"] = "wrong"
    elif damage == "counts":
        info["split_counts"]["train"] = 1
    elif damage == "parquet":
        info["parquet_sha256"]["train"] = "invalid"
    elif damage == "task":
        info["tasks"].remove("rte")
    elif damage.startswith("counts_"):
        info["split_counts"][damage.removeprefix("counts_")]["train"] = 0
    elif damage == "vocab":
        info_path = tmp_path / "glue/bert-base-uncased-tokenizer.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["vocab_size"] = 1
    elif damage == "revision":
        if name == "movielens100k":
            info["dataset_revision"] = "wrong"
        else:
            entry["revision"] = entry["revision"].replace(prep_data.WIKITEXT_REVISION if name == "wikitext2" else prep_data.GLUE_REVISION, "wrong")
    elif damage == "missing_file":
        (tmp_path / "ml-100k/u1.base").unlink()
    elif damage == "file_digest":
        (tmp_path / "ml-100k/u1.base").write_bytes(b"bad source")
    elif damage == "provenance":
        info["dataset"] = "wrong"
    if info_path is not None:
        prep_data.write_json(info_path, info)
        entry["sha256"][info_path.relative_to(tmp_path).as_posix()] = prep_data.sha256_file(info_path)
    if name == "movielens100k":
        if damage in {"revision", "provenance"}:
            entry["sha256"]["movielens100k/provenance.json"] = prep_data.sha256_file(
                tmp_path / "movielens100k/provenance.json"
            )
        manifest.write_text(json.dumps({
            "format_version": prep_data.MANIFEST_FORMAT_VERSION,
            "datasets": [prep_data.asdict(_prepared_from_raw(entry))],
        }), encoding="utf-8")
    else:
        prep_data.write_manifest([_prepared_from_raw(entry)], manifest)
    if name in {"mnist", "fashion_mnist", "cifar10"}:
        consumer_error, consumer_message = runner.ConfigError, "digests or dataset identity are invalid"
        preparer_message = f"{name} prepared-data provenance is invalid"
    elif name == "wikitext2":
        consumer_error = wikitext2.CATConfigurationError
        consumer_message = {"config": "pinned revision", "counts": "split counts",
                            "parquet": "Parquet digests", "revision": ""}[damage]
        preparer_message = "WikiText-2 prepared-data metadata or revision is invalid"
    elif name == "glue":
        consumer_error = glue.CATConfigurationError
        consumer_message = ("does not contain task 'rte'" if damage == "task" else
                            f"invalid split counts for {damage.removeprefix('counts_')}" if damage.startswith("counts_") else
                            "invalid vocab_size" if damage == "vocab" else "")
        preparer_message = "GLUE prepared-data metadata or revision is invalid"
    else:
        consumer_error = FileNotFoundError if damage == "missing_file" else movielens.CATConfigurationError
        consumer_message = {"missing_file": "required file is missing", "file_digest": "Prepared MovieLens SHA-256 mismatch",
                            "revision": "dataset revision", "provenance": ""}[damage]
        preparer_message = {"missing_file": "Prepared-data file is missing: ml-100k/u1.base", "file_digest": "Prepared-data SHA-256 mismatch: ml-100k/u1.base",
                            "revision": "MovieLens provenance is invalid", "provenance": "MovieLens provenance is invalid"}[damage]
    if damage not in {"revision", "provenance"}:
        with pytest.raises(consumer_error) as error:
            consumer()
        assert consumer_message in str(error.value), f"outer={error.value!s}, cause={error.value.__cause__!s}"
    before = manifest.read_bytes()
    calls: list[str] = []
    def unexpected(name: str, *args: Any) -> None:
        calls.append(name)
        raise AssertionError("preparer ran before reuse validation")
    monkeypatch.setattr(prep_data, "prepare_dataset", unexpected)
    missing = "wikitext2" if name == "cifar10" else "cifar10"
    with pytest.raises(prep_data.DatasetPreparationError, match=re.escape(preparer_message)):
        prep_data.main([missing, name, "--root", str(tmp_path)])
    assert calls == []
    assert manifest.read_bytes() == before


def test_non_file_manifest_blocks_before_preparation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A manifest directory must fail before any dataset preparation."""
    manifest = tmp_path / "manifest.json"
    manifest.mkdir()
    calls: list[str] = []

    def unexpected(name: str, *args: Any) -> None:
        calls.append(name)
        raise AssertionError("preparer called for a manifest directory")

    monkeypatch.setattr(prep_data, "prepare_dataset", unexpected)
    with pytest.raises(prep_data.DatasetPreparationError, match=re.escape(str(manifest))):
        prep_data.main(["mnist", "--root", str(tmp_path)])
    assert calls == []
    assert manifest.is_dir()
    assert list(manifest.iterdir()) == []


def test_dangling_manifest_blocks_before_preparation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dangling manifest link must not be treated as an absent manifest."""
    manifest = tmp_path / "manifest.json"
    try:
        manifest.symlink_to(tmp_path / "missing-target")
    except OSError as exc:
        pytest.skip(f"Cannot create a symbolic link: {exc}")
    calls: list[str] = []
    monkeypatch.setattr(prep_data, "prepare_dataset", lambda name, *args: calls.append(name))
    with pytest.raises(prep_data.DatasetPreparationError, match=re.escape(str(manifest))):
        prep_data.main(["mnist", "--root", str(tmp_path)])
    assert calls == []
    assert manifest.is_symlink()


def test_parser_keeps_dataset_root_jobs_and_deadline_contract() -> None:
    parser = prep_data.build_parser()

    args = parser.parse_args(["all", "--root", "temp/data", "--jobs", "4", "--max-minutes", "10"])

    assert args.datasets == ["all"]
    assert args.root == Path("temp/data")
    assert args.jobs == 4
    assert args.max_minutes == 10


@pytest.mark.parametrize("flag", ("--mirror-root", "--use-env-proxy"))
def test_parser_rejects_removed_downloader_controls(flag: str) -> None:
    parser = prep_data.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["mnist", flag, "value"])


def test_parser_rejects_unknown_dataset_name() -> None:
    parser = prep_data.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["unknown_dataset"])


@pytest.mark.parametrize("dataset_name", prep_data.SUPPORTED_DATASETS)
def test_verify_manifest_accepts_supported_dataset_entries(
    tmp_path: Path,
    dataset_name: str,
) -> None:
    payload = _valid_payload(tmp_path, dataset_name)

    entries = prep_data.verify_manifest_payload(payload, tmp_path)

    assert len(entries) == 1
    assert entries[0].name == dataset_name
    assert entries[0].relative_paths == prep_data.DATASET_MANIFEST_SPECS[dataset_name].relative_paths


def test_verify_manifest_accepts_all_supported_datasets(tmp_path: Path) -> None:
    payload = _valid_payload(tmp_path, *prep_data.SUPPORTED_DATASETS)

    entries = prep_data.verify_manifest_payload(payload, tmp_path)

    assert [entry.name for entry in entries] == list(prep_data.SUPPORTED_DATASETS)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda payload: payload.update(format_version="bad"), "format_version"),
        (lambda payload: payload["datasets"][0].update(name="synthetic_mnist"), "Unsupported"),
        (lambda payload: payload["datasets"][0].update(revision="manual-template"), "revision"),
        (lambda payload: payload["datasets"][0].update(relative_paths=["MNIST/raw/fake"]), "relative_paths"),
    ],
)
def test_verify_manifest_rejects_invalid_manifest_fields(
    tmp_path: Path,
    mutation: Any,
    match: str,
) -> None:
    payload = _valid_payload(tmp_path, "mnist")
    mutation(payload)

    with pytest.raises(prep_data.DatasetPreparationError, match=match):
        prep_data.verify_manifest_payload(payload, tmp_path)


def test_verify_manifest_rejects_duplicate_dataset(tmp_path: Path) -> None:
    payload = _valid_payload(tmp_path, "mnist", "mnist")

    with pytest.raises(prep_data.DatasetPreparationError, match="Duplicate"):
        prep_data.verify_manifest_payload(payload, tmp_path)


def test_verify_manifest_rejects_missing_file(tmp_path: Path) -> None:
    paths = prep_data.MNIST_REQUIRED_RAW_FILES
    hashes = {path: hashlib.sha256(b"fixture").hexdigest() for path in paths}
    for relative in paths[1:]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    payload = {"format_version": prep_data.MANIFEST_FORMAT_VERSION, "datasets": [{
        "name": "mnist", "revision": "torchvision-mnist-test",
        "relative_paths": list(paths), "sha256": hashes,
    }]}

    with pytest.raises(prep_data.DatasetPreparationError, match="missing"):
        prep_data.verify_manifest_payload(payload, tmp_path)


def test_verify_manifest_rejects_digest_mismatch(tmp_path: Path) -> None:
    payload = _valid_payload(tmp_path, "mnist")
    sha256 = payload["datasets"][0]["sha256"]
    sha256[prep_data.MNIST_REQUIRED_RAW_FILES[0]] = "0" * 64

    with pytest.raises(prep_data.DatasetPreparationError, match="SHA-256 mismatch"):
        prep_data.verify_manifest_payload(payload, tmp_path)


def test_write_manifest_verifies_before_writing(tmp_path: Path) -> None:
    entry = prep_data.PreparedDataset(
        name="mnist",
        revision="torchvision-mnist-test",
        relative_paths=prep_data.MNIST_REQUIRED_RAW_FILES,
        sha256={relative_path: "0" * 64 for relative_path in prep_data.MNIST_REQUIRED_RAW_FILES},
    )
    destination = tmp_path / "manifest.json"

    with pytest.raises(prep_data.DatasetPreparationError, match="missing"):
        prep_data.write_manifest([entry], destination)

    assert not destination.exists()


def test_write_manifest_outputs_stable_ordered_json_after_verification(tmp_path: Path) -> None:
    payload = _valid_payload(tmp_path, "cifar10", "mnist")
    entries = [_prepared_from_raw(raw_entry) for raw_entry in payload["datasets"]]
    destination = tmp_path / "manifest.json"

    prep_data.write_manifest(entries, destination)

    written = json.loads(destination.read_text(encoding="utf-8"))
    assert [entry["name"] for entry in written["datasets"]] == ["mnist", "cifar10"]


def test_main_writes_manifest_only_after_all_requested_datasets_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = {
        name: _prepared_from_raw(_valid_entry(tmp_path, name))
        for name in ("mnist", "fashion_mnist")
    }
    calls: list[str] = []

    def fake_prepare(
        name: str,
        root: Path,
        options: prep_data.DownloadOptions,
    ) -> prep_data.PreparedDataset:
        calls.append(name)
        return entries[name]

    monkeypatch.setattr(prep_data, "prepare_dataset", fake_prepare)

    assert prep_data.main(["mnist", "fashion_mnist", "--root", str(tmp_path)]) == 0

    payload = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert calls == ["mnist", "fashion_mnist"]
    assert [entry["name"] for entry in payload["datasets"]] == ["mnist", "fashion_mnist"]


def test_main_does_not_write_manifest_when_requested_dataset_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_prepare(
        name: str,
        root: Path,
        options: prep_data.DownloadOptions,
    ) -> prep_data.PreparedDataset:
        if name == "mnist":
            return _prepared_from_raw(_valid_entry(root, name))
        raise prep_data.DatasetPreparationError("cifar source failed")

    monkeypatch.setattr(prep_data, "prepare_dataset", fake_prepare)

    with pytest.raises(prep_data.DatasetPreparationError, match="cifar source failed"):
        prep_data.main(["mnist", "cifar10", "--root", str(tmp_path)])

    assert not (tmp_path / "manifest.json").exists()


def test_main_passes_one_shared_deadline_to_all_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deadlines: list[float | None] = []

    def fake_prepare(
        name: str,
        root: Path,
        options: prep_data.DownloadOptions,
    ) -> prep_data.PreparedDataset:
        deadlines.append(options.deadline_monotonic)
        return _prepared_from_raw(_valid_entry(root, name))

    monkeypatch.setattr(prep_data, "prepare_dataset", fake_prepare)

    assert prep_data.main(["mnist", "cifar10", "--root", str(tmp_path)]) == 0
    assert len(deadlines) == 2
    assert deadlines[0] is not None
    assert deadlines[0] == deadlines[1]


def test_mnist_preparer_uses_torchvision_download_true_for_train_and_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeDataset:
        def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
            calls.append({"root": root, "train": train, "download": download})
            count = 60_000 if train else 10_000
            for relative_path in prep_data.MNIST_REQUIRED_RAW_FILES:
                path = Path(root) / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"mnist")
            self._count = count

        def __len__(self) -> int:
            return self._count

    fake_torchvision = SimpleNamespace(__version__="test-tv")
    fake_datasets = SimpleNamespace(MNIST=FakeDataset)
    fake_transforms = SimpleNamespace(ToTensor=lambda: object())
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    monkeypatch.setitem(sys.modules, "torchvision.datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "torchvision.transforms", fake_transforms)
    fake_torchvision.datasets = fake_datasets
    fake_torchvision.transforms = fake_transforms
    monkeypatch.setattr(prep_data, "_verify_image_tensors", lambda *args: None)

    entry = prep_data.prepare_mnist(tmp_path)

    assert entry.name == "mnist"
    assert calls == [
        {"root": str(tmp_path), "train": True, "download": True},
        {"root": str(tmp_path), "train": False, "download": True},
    ]


def test_prepare_cifar10_uses_torchvision_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_calls: list[dict[str, Any]] = []

    class FakeDataset:
        def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
            dataset_calls.append({"root": root, "train": train, "download": download})
            self._count = 50_000 if train else 10_000
            for relative in prep_data.CIFAR10_REQUIRED_FILES[:-1]:
                path = Path(root) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"cifar")

        def __len__(self) -> int:
            return self._count

    fake_torchvision = SimpleNamespace(__version__="test-tv")
    fake_datasets = SimpleNamespace(CIFAR10=FakeDataset)
    fake_transforms = SimpleNamespace(ToTensor=lambda: object())
    monkeypatch.setitem(sys.modules, "torchvision", fake_torchvision)
    monkeypatch.setitem(sys.modules, "torchvision.datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "torchvision.transforms", fake_transforms)
    fake_torchvision.datasets = fake_datasets
    fake_torchvision.transforms = fake_transforms

    entry = prep_data.prepare_cifar10(tmp_path)

    assert entry.name == "cifar10"
    assert dataset_calls == [
        {"root": str(tmp_path), "train": True, "download": True},
        {"root": str(tmp_path), "train": False, "download": True},
    ]


def test_prepare_wikitext2_uses_huggingface_dataset_and_pinned_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    calls: list[tuple[str, str, str]] = []

    def fake_download(*, repo_id: str, repo_type: str, revision: str, filename: str, cache_dir: str) -> str:
        calls.append((repo_id, revision, filename))
        assert repo_type == "dataset"
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        split = path.name.split("-", 1)[0]
        parquet.write_table(pa.table({"text": [f"{split} text"] * prep_data.WIKITEXT_SPLIT_COUNTS[split]}), path)
        return str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fake_download))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(__version__="test-datasets"))

    entry = prep_data.prepare_wikitext2(tmp_path)

    assert entry.name == "wikitext2"
    assert calls == [
        (prep_data.WIKITEXT_DATASET, prep_data.WIKITEXT_REVISION,
         f"{prep_data.WIKITEXT_CONFIG}/{split}-00000-of-00001.parquet")
        for split in ("train", "validation", "test")
    ]
    assert json.loads((tmp_path / "wikitext2/train.jsonl").read_text(encoding="utf-8").splitlines()[0]) == {"text": "train text"}
    info = json.loads((tmp_path / "wikitext2/dataset_info.json").read_text(encoding="utf-8"))
    assert info["split_counts"] == prep_data.WIKITEXT_SPLIT_COUNTS
    assert info["parquet_sha256"] == {
        split: hashlib.sha256((tmp_path / prep_data.WIKITEXT_CONFIG / f"{split}-00000-of-00001.parquet").read_bytes()).hexdigest()
        for split in prep_data.WIKITEXT_SPLIT_COUNTS
    }


def test_prepare_movielens_uses_huggingface_api_and_materialises_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str, str]] = []
    source_root = tmp_path / "hub"

    def fake_download(*, repo_id: str, repo_type: str, filename: str, revision: str, cache_dir: str) -> str:
        calls.append((repo_id, repo_type, filename, revision))
        source = source_root / filename
        source.parent.mkdir(parents=True, exist_ok=True)
        body = ("1\t1\t5\t1\n" * (80_000 if filename == "u1.base" else 20_000)) if filename in {"u1.base", "u1.test"} else "fixture\n"
        source.write_text(body, encoding="ascii")
        return str(source)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fake_download))

    entry = prep_data.prepare_movielens100k(tmp_path)

    assert entry.name == "movielens100k"
    assert calls == [
        (prep_data.MOVIELENS100K_REPOSITORY, "dataset", filename, prep_data.MOVIELENS100K_REVISION)
        for filename in prep_data.MOVIELENS100K_SOURCE_FILES
    ]
    assert (tmp_path / "ml-100k/u1.base").is_file()
    assert (tmp_path / "ml-100k/u1.test").is_file()
    assert json.loads((tmp_path / "movielens100k/provenance.json").read_text())[
        "protocol"
    ] == "api-u1-base-u1-test"


def test_prepare_movielens_rejects_missing_api_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(*, repo_id: str, repo_type: str, filename: str, revision: str, cache_dir: str) -> str:
        if filename == "u1.test":
            raise FileNotFoundError(filename)
        source = tmp_path / filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("fixture\n", encoding="ascii")
        return str(source)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fake_download))

    with pytest.raises(prep_data.DatasetPreparationError, match="MovieLens source file download failed"):
        prep_data.prepare_movielens100k(tmp_path)


def test_prepare_glue_uses_huggingface_dataset_pinned_revisions_and_transformers_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str, str]] = []

    class FakeTokenizer:
        vocab_size = 30_522
        model_max_length = 512

        def __call__(
            self,
            *sentences: str,
            truncation: bool,
            padding: str,
            max_length: int,
        ) -> dict[str, list[int]]:
            assert sentences
            assert truncation is True
            assert padding == "max_length"
            assert max_length == 128
            return {
                "input_ids": [101, 102, *([0] * 126)],
                "token_type_ids": [0] * 128,
                "attention_mask": [1, 1, *([0] * 126)],
            }

        def save_pretrained(self, destination: Path | str) -> tuple[str, ...]:
            destination = Path(destination)
            destination.mkdir(parents=True, exist_ok=True)
            paths = []
            for name, payload in {
                "tokenizer.json": "{}\n",
                "tokenizer_config.json": "{}\n",
                "special_tokens_map.json": "{}\n",
                "vocab.txt": "[PAD]\n[UNK]\n",
            }.items():
                path = destination / name
                path.write_text(payload, encoding="utf-8")
                paths.append(str(path))
            return tuple(paths)

    def fake_load_dataset(
        dataset_id: str,
        *,
        data_dir: str,
        cache_dir: str,
        split: str,
        revision: str,
    ) -> list[dict[str, Any]]:
        task = data_dir
        calls.append((dataset_id, task, split, revision))
        if task in {"mrpc", "rte"}:
            return [{"idx": 0, "label": 1, "sentence1": "a", "sentence2": "b"}]
        return [{"idx": 0, "label": 1, "sentence": "a"}]

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(__version__="test-datasets", load_dataset=fake_load_dataset),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __version__="test-transformers",
            AutoConfig=SimpleNamespace(
                from_pretrained=lambda name, *, revision, cache_dir: SimpleNamespace(
                    save_pretrained=lambda destination: (Path(destination) / "config.json").write_text(
                        "{}\n",
                        encoding="utf-8",
                    )
                )
            ),
            AutoModel=SimpleNamespace(
                from_pretrained=lambda name, *, revision, cache_dir: SimpleNamespace(
                    save_pretrained=lambda destination, safe_serialization=True: (
                        Path(destination) / "model.safetensors"
                    ).write_bytes(b"weights")
                )
            ),
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda name, *, revision, cache_dir: FakeTokenizer()
            ),
        ),
    )

    entry = prep_data.prepare_glue(tmp_path)

    assert entry.name == "glue"
    assert entry.relative_paths == prep_data.GLUE_REQUIRED_FILES
    assert calls == [
        (prep_data.GLUE_DATASET, task, split, prep_data.GLUE_REVISION)
        for task in prep_data.GLUE_TASKS
        for split in ("train", "validation")
    ]
    dataset_info = json.loads((tmp_path / "glue/dataset_info.json").read_text(encoding="utf-8"))
    assert dataset_info["dataset"] == prep_data.GLUE_DATASET


def test_glue_preparation_uses_only_official_train_and_validation_splits() -> None:
    source = inspect.getsource(prep_data.prepare_glue)

    assert 'for split in ("train", "validation")' in source
    assert 'split="test"' not in source
    assert 'GLUE_REVISION' in source


def test_glue_tokenisation_delegates_text_to_pinned_tokenizer() -> None:
    calls: list[tuple[str, ...]] = []

    class Tokenizer:
        def __call__(self, *sentences: str, **kwargs: Any) -> dict[str, list[int]]:
            calls.append(tuple(sentences))
            assert kwargs == {
                "truncation": True,
                "padding": "max_length",
                "max_length": 128,
            }
            return {
                "input_ids": [1] * 128,
                "token_type_ids": [0] * 128,
                "attention_mask": [1] * 128,
            }

    row = {
        "idx": 4,
        "label": 1,
        "sentence1": "A Mixed-Case sentence.",
        "sentence2": "Second sentence!",
    }
    encoded = prep_data._tokenized_glue_row("mrpc", row, Tokenizer())

    assert calls == [(row["sentence1"], row["sentence2"])]
    assert set(encoded) == {
        "idx",
        "label",
        "input_ids",
        "token_type_ids",
        "attention_mask",
    }
    assert len(encoded["input_ids"]) == 128


@pytest.mark.parametrize("field,value", [
    ("input_ids", [1] * 127), ("input_ids", [1] * 129), ("input_ids", [True] + [1] * 127),
    ("input_ids", [1.0] + [1] * 127), ("input_ids", ["1"] + [1] * 127),
    ("input_ids", [-1] + [1] * 127), ("input_ids", [30522] + [1] * 127),
    ("token_type_ids", None), ("token_type_ids", [2] + [0] * 127),
    ("attention_mask", [True] + [1] * 127), ("attention_mask", [2] + [1] * 127),
])
def test_glue_preparation_rejects_invalid_tokenizer_output(field: str, value: Any) -> None:
    """Missing, malformed and out-of-range tokenizer outputs fail without repair."""

    encoded = {"input_ids": [1] * 128, "token_type_ids": [0] * 128, "attention_mask": [1] * 128}
    if value is None:
        del encoded[field]
    else:
        encoded[field] = value
    def tokenizer(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return encoded
    with pytest.raises(prep_data.DatasetPreparationError, match=field):
        prep_data._tokenized_glue_row("sst2", {"idx": 0, "label": 1, "sentence": "text"}, tokenizer)


@pytest.mark.parametrize("field,value", [("idx", -1), ("idx", True), ("idx", "1"),
                                       ("label", -1), ("label", 2), ("label", 1.0), ("label", None)])
def test_glue_preparation_rejects_invalid_source_id_and_label(field: str, value: Any) -> None:
    """Source IDs and labels must be factual binary-task integers."""

    row = {"idx": 0, "label": 1, "sentence": "text"}
    row[field] = value
    with pytest.raises(prep_data.DatasetPreparationError, match=field):
        prep_data._tokenized_glue_row("sst2", row, lambda *_args, **_kwargs: {})


def test_glue_preparation_uses_real_local_pinned_tokenizer() -> None:
    """The locally prepared BERT tokenizer supplies all three fixed-length fields."""

    from transformers import AutoTokenizer

    checkpoint = Path("data/glue/bert-base-uncased")
    if not (checkpoint / "tokenizer.json").is_file():
        pytest.skip("Local prepared BERT tokenizer assets are unavailable.")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    row = {"idx": 7, "label": 1, "sentence1": "First sentence.", "sentence2": "Second sentence."}
    expected = tokenizer(row["sentence1"], row["sentence2"], truncation=True, padding="max_length", max_length=128)
    actual = prep_data._tokenized_glue_row("mrpc", row, tokenizer)
    assert tokenizer.vocab_size == 30522
    assert all(actual[field] == expected[field] and len(actual[field]) == 128
               for field in ("input_ids", "attention_mask", "token_type_ids"))
    assert actual["idx"] == 7 and actual["label"] == 1
    assert 1 in actual["token_type_ids"]
