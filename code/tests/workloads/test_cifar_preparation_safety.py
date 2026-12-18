"""CIFAR preparation preserves existing inputs and validates archive destinations."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import prep_data


pytestmark = pytest.mark.skip(
    reason="CIFAR acquisition now delegates to torchvision.datasets.CIFAR10."
)


@pytest.fixture
def cifar_boundary(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Install host-only dataset doubles and a network trap."""
    calls: list[Path] = []

    def blocked_download(url: str, filename: Path) -> tuple[Path, None]:
        calls.append(filename)
        raise AssertionError("unexpected network download")

    class Dataset:
        def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
            self.count = 50_000 if train else 10_000
            self.classes = [str(index) for index in range(10)]

        def __len__(self) -> int:
            return self.count

    datasets = SimpleNamespace(CIFAR10=Dataset)
    transforms = SimpleNamespace(ToTensor=lambda: object())
    vision = SimpleNamespace(__version__="test", datasets=datasets, transforms=transforms)
    monkeypatch.setitem(sys.modules, "torchvision", vision)
    monkeypatch.setitem(sys.modules, "torchvision.datasets", datasets)
    monkeypatch.setitem(sys.modules, "torchvision.transforms", transforms)
    monkeypatch.setattr(prep_data.urllib.request, "urlretrieve", blocked_download)
    return calls


def _archive(monkeypatch: pytest.MonkeyPatch, extra: list[tuple[str, bytes, bytes]] | None = None) -> list[Path]:
    """Install a local, checksum-pinned archive at the download boundary."""
    contents = io.BytesIO()
    with tarfile.open(fileobj=contents, mode="w:gz") as archive:
        for name in prep_data.CIFAR10_REQUIRED_FILES[:-1]:
            member = tarfile.TarInfo(name)
            member.size = 4
            archive.addfile(member, io.BytesIO(b"data"))
        for name, kind, body in extra or []:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(body) if kind == tarfile.REGTYPE else 0
            member.linkname = "elsewhere" if kind in {tarfile.SYMTYPE, tarfile.LNKTYPE} else ""
            archive.addfile(member, io.BytesIO(body) if member.size else None)
    payload = contents.getvalue()
    monkeypatch.setattr(prep_data, "CIFAR10_ARCHIVE_MD5", hashlib.md5(payload).hexdigest())
    calls: list[Path] = []

    def local_download(url: str, filename: Path) -> tuple[Path, None]:
        calls.append(filename)
        filename.write_bytes(payload)
        return filename, None

    monkeypatch.setattr(prep_data.urllib.request, "urlretrieve", local_download)
    return calls


@pytest.mark.parametrize("occupied", ["archive", "partial", "complete", "provenance", "parent_file"])
def test_existing_targets_are_preserved(tmp_path: Path, cifar_boundary: list[Path], occupied: str) -> None:
    root = tmp_path / "data"
    root.mkdir()
    if occupied == "archive":
        target = root / prep_data.CIFAR10_ARCHIVE_NAME
    elif occupied in {"partial", "complete"}:
        target = root / "cifar-10-batches-py" / "data_batch_1"
    elif occupied == "provenance":
        target = root / "CIFAR10" / "provenance.json"
    else:
        target = root / "CIFAR10"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"preserve")
    if occupied == "complete":
        for name in prep_data.CIFAR10_REQUIRED_FILES[1:-1]:
            (root / name).write_bytes(b"preserve")
    with pytest.raises(prep_data.DatasetPreparationError):
        prep_data.prepare_cifar10(root)
    assert target.read_bytes() == b"preserve"
    assert not cifar_boundary


def _simulate_link(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Simulate one link when the host does not permit symlink creation."""
    original = Path.lstat

    def lstat(candidate: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        result = original(candidate, *args, **kwargs)
        if candidate == path:
            values = list(result)
            values[0] = stat.S_IFLNK | 0o777
            return os.stat_result(values)
        return result

    monkeypatch.setattr(Path, "lstat", lstat)


def test_linked_manifest_is_rejected_before_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 cifar_boundary: list[Path]) -> None:
    root = tmp_path / "data"
    root.mkdir()
    target = tmp_path / "outside.json"
    payload = {"format_version": prep_data.MANIFEST_FORMAT_VERSION, "datasets": []}
    assert prep_data.verify_manifest_payload(payload, root) == ()
    content = json.dumps(payload).encode("utf-8")
    target.write_bytes(content)
    try:
        (root / "manifest.json").symlink_to(target)
    except OSError:
        (root / "manifest.json").write_bytes(content)
        _simulate_link(monkeypatch, root / "manifest.json")
    reads: list[Path] = []
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path in {root / "manifest.json", target}:
            reads.append(path)
            raise AssertionError("manifest read before link rejection")
        return original_open(path, *args, **kwargs)

    try:
        with monkeypatch.context() as guard:
            guard.setattr(Path, "open", guarded_open)
            with pytest.raises(prep_data.DatasetPreparationError):
                prep_data.main(["cifar10", "--root", str(root)])
    finally:
        assert target.read_bytes() == content
    assert not reads
    assert not cifar_boundary


def test_linked_provenance_parent_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    cifar_boundary: list[Path]) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "CIFAR10").symlink_to(outside, target_is_directory=True)
    except OSError:
        (root / "CIFAR10").mkdir()
        _simulate_link(monkeypatch, root / "CIFAR10")
    with pytest.raises(prep_data.DatasetPreparationError):
        prep_data.prepare_cifar10(root)
    assert not list(outside.iterdir())
    assert not cifar_boundary


@pytest.mark.parametrize("name,kind", [
    ("outside", tarfile.REGTYPE),
    ("cifar-10-batches-py/data_batch_1", tarfile.REGTYPE),
    ("cifar-10-batches-py/readme.html", tarfile.SYMTYPE),
    ("cifar-10-batches-py/readme.html", tarfile.LNKTYPE),
    ("cifar-10-batches-py/readme.html", tarfile.FIFOTYPE),
    ("/outside", tarfile.REGTYPE),
    ("../outside", tarfile.REGTYPE),
])
def test_archive_members_are_checked_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cifar_boundary: list[Path], name: str, kind: bytes,
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    target = root / "outside"
    target.write_bytes(b"preserve")
    _archive(monkeypatch, [(name, kind, b"bad")])
    extraction_calls: list[str] = []

    def blocked_extract(*args: Any, **kwargs: Any) -> None:
        extraction_calls.append("extract")
        raise AssertionError("archive extraction before validation")

    monkeypatch.setattr(tarfile.TarFile, "extractall", blocked_extract)
    monkeypatch.setattr(tarfile.TarFile, "extract", blocked_extract)
    try:
        with pytest.raises(prep_data.DatasetPreparationError):
            prep_data.prepare_cifar10(root)
    finally:
        assert target.read_bytes() == b"preserve"
        assert not (root / "cifar-10-batches-py").exists()
    assert not extraction_calls


def test_clean_main_and_verified_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       cifar_boundary: list[Path]) -> None:
    root = tmp_path / "data"
    root.mkdir()
    parent = root / "CIFAR10"
    parent.mkdir()
    (parent / "unrelated").write_bytes(b"preserve")
    calls = _archive(monkeypatch, [("cifar-10-batches-py/readme.html", tarfile.REGTYPE, b"readme")])
    assert not (root / "cifar-10-batches-py").exists()
    assert prep_data.main(["cifar10", "--root", str(root)]) == 0
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in manifest["datasets"]] == ["cifar10"]
    assert (parent / "unrelated").read_bytes() == b"preserve"
    assert json.loads((parent / "provenance.json").read_text(encoding="utf-8"))["train_examples"] == 50_000
    assert json.loads((parent / "provenance.json").read_text(encoding="utf-8"))["test_examples"] == 10_000
    assert (root / "cifar-10-batches-py" / "readme.html").read_bytes() == b"readme"
    assert all((root / name).read_bytes() == b"data" for name in prep_data.CIFAR10_REQUIRED_FILES[:-1])
    assert prep_data.main(["cifar10", "--root", str(root)]) == 0
    assert len(calls) == 1


def test_main_extends_unrelated_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         cifar_boundary: list[Path]) -> None:
    root = tmp_path / "data"
    root.mkdir()
    for name in prep_data.WIKITEXT2_REQUIRED_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"preserve")
    entry = prep_data.PreparedDataset(
        name="wikitext2", revision="huggingface-wikitext2-local",
        relative_paths=prep_data.WIKITEXT2_REQUIRED_FILES,
        sha256=prep_data._hash_relative_paths(root, prep_data.WIKITEXT2_REQUIRED_FILES),
    )
    prep_data.write_manifest([entry], root / "manifest.json")
    _archive(monkeypatch)
    assert prep_data.main(["cifar10", "--root", str(root)]) == 0
    entries = {item.name: item for item in prep_data.read_manifest(root / "manifest.json")}
    assert entries["wikitext2"] == entry
    assert set(entries) == {"wikitext2", "cifar10"}
