"""Native build locks must not trigger Windows process inspection or deletion."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cat.common import CATSetupError
from cat.kernels import build


@pytest.fixture
def process_boundaries(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    """Replace process, signal and unlink boundaries with finite mocks."""
    calls = {
            "live": Mock(return_value=False),
            "processes": Mock(return_value=()),
            "kill": Mock(),
            "run": Mock(),
            "popen": Mock(),
            "unlink": Mock(),
            }
    monkeypatch.setattr(build, "_process_is_live", calls["live"], raising=False)
    monkeypatch.setattr(build, "_native_build_processes", calls["processes"])
    monkeypatch.setattr(build._process_os, "kill", calls["kill"])
    monkeypatch.setattr(subprocess, "run", calls["run"])
    monkeypatch.setattr(subprocess, "Popen", calls["popen"])
    monkeypatch.setattr(Path, "unlink", calls["unlink"])
    return calls


@pytest.mark.parametrize("names", [("lock",), (".ninja_lock",), ("lock", ".ninja_lock")])
@pytest.mark.parametrize("marker_present", [False, True])
def test_windows_existing_locks_fail_closed_without_process_calls(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_boundaries: dict[str, Mock],
        names: tuple[str, ...],
        marker_present: bool,
        ) -> None:
    """Existing selected locks remain intact regardless of stale-looking evidence."""
    selected = (tmp_path / "build").resolve()
    selected.mkdir()
    for name in names:
        (selected / name).write_bytes(("bytes-" + name).encode())
    marker = selected / build._NINJA_STALE_MARKER_NAME
    if marker_present:
        marker.write_text(json.dumps({
                "build_dir": str(selected),
                "process_id": os.getpid() + 100000,
                "command_intent": build._NINJA_COMMAND_INTENT,
                "start_time": "2000-01-01T00:00:00Z",
                }), encoding="utf-8")
    before = {path.name: path.read_bytes() for path in selected.iterdir()}
    monkeypatch.setattr(build, "os", SimpleNamespace(name="nt", path=os.path))
    with pytest.raises(CATSetupError) as caught:
        build._clear_abandoned_build_locks(selected)
    message = str(caught.value)
    assert str(selected) in message
    for name in names:
        assert str(selected / name) in message
    assert {path.name: path.read_bytes() for path in selected.iterdir()} == before
    for call in process_boundaries.values():
        call.assert_not_called()


def test_windows_no_lock_returns_without_process_calls(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_boundaries: dict[str, Mock],
        ) -> None:
    """An empty build directory needs no process or deletion operations."""
    monkeypatch.setattr(build, "os", SimpleNamespace(name="nt", path=os.path))
    assert build._clear_abandoned_build_locks(tmp_path) is None
    for call in process_boundaries.values():
        call.assert_not_called()


def test_windows_dangling_lock_fails_closed(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_boundaries: dict[str, Mock],
        ) -> None:
    """A dangling lock entry blocks without resolving or removing its target."""
    selected = tmp_path.resolve()
    lock = selected / "lock"
    original_lstat = os.lstat
    def fake_lstat(path: object, *args: object, **kwargs: object) -> object:
        if Path(path) == lock:
            return SimpleNamespace(st_mode=stat.S_IFLNK)
        return original_lstat(path, *args, **kwargs)
    monkeypatch.setattr(build._process_os, "lstat", fake_lstat)
    monkeypatch.setattr(build, "os", SimpleNamespace(name="nt", path=os.path))
    with pytest.raises(CATSetupError) as caught:
        build._clear_abandoned_build_locks(selected)
    assert str(lock) in str(caught.value)
    for call in process_boundaries.values():
        call.assert_not_called()


@pytest.mark.parametrize("name", ["lock", ".ninja_lock"])
@pytest.mark.parametrize("kind", ["file", "live_symlink", "dangling_symlink", "junction"])
def test_windows_lock_discovery_never_follows_targets(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_boundaries: dict[str, Mock],
        name: str,
        kind: str,
        ) -> None:
    """Every kind of lock entry blocks without target-following metadata calls."""
    selected = tmp_path.resolve()
    locks = {selected / "lock", selected / ".ninja_lock"}
    target = selected / name
    original_exists, original_resolve = Path.exists, Path.resolve
    original_stat, original_lstat = os.stat, os.lstat
    observed: list[Path] = []

    def guarded_exists(path: Path) -> bool:
        if path in locks:
            raise AssertionError("lock target was followed by exists")
        return original_exists(path)

    def guarded_resolve(path: Path, *args: object, **kwargs: object) -> Path:
        if path in locks:
            raise AssertionError("lock target was followed by resolve")
        return original_resolve(path, *args, **kwargs)

    def guarded_stat(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, bytes, os.PathLike)) and Path(path) in locks:
            raise AssertionError("lock target was followed by stat")
        return original_stat(path, *args, **kwargs)

    def fake_lstat(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, bytes, os.PathLike)) and Path(path) in locks:
            lexical = Path(path)
            observed.append(lexical)
            if lexical != target:
                raise FileNotFoundError(errno.ENOENT, "missing", str(lexical))
            mode = stat.S_IFREG if kind == "file" else stat.S_IFLNK
            return SimpleNamespace(st_mode=mode, st_file_attributes=0x400 if kind == "junction" else 0)
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", guarded_exists)
    monkeypatch.setattr(Path, "resolve", guarded_resolve)
    monkeypatch.setattr(build._process_os, "stat", guarded_stat)
    monkeypatch.setattr(build._process_os, "lstat", fake_lstat)
    monkeypatch.setattr(build, "os", SimpleNamespace(name="nt", path=os.path))
    with pytest.raises(CATSetupError) as caught:
        build._clear_abandoned_build_locks(selected)
    assert str(target) in str(caught.value)
    assert observed.count(target) == 1
    assert len(observed) == len(set(observed))
    for call in process_boundaries.values():
        call.assert_not_called()


@pytest.mark.parametrize("name", ["lock", ".ninja_lock"])
@pytest.mark.parametrize("failure", ["permission", "io", "unsupported", "missing"])
def test_windows_lock_lstat_errors_fail_closed(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_boundaries: dict[str, Mock],
        name: str,
        failure: str,
        ) -> None:
    """Only ENOENT means absent. Other metadata errors retain their cause."""
    selected = tmp_path.resolve()
    locks = {selected / "lock", selected / ".ninja_lock"}
    target = selected / name
    errors = {"permission": PermissionError(errno.EACCES, "denied"),
              "io": OSError(errno.EIO, "I/O failure"),
              "unsupported": OSError(errno.ENOTSUP, "no-follow unavailable")}
    original_lstat, original_stat = os.lstat, os.stat
    original_exists, original_resolve = Path.exists, Path.resolve

    def guarded_exists(path: Path) -> bool:
        if path in locks:
            raise AssertionError("lock target was followed by exists")
        return original_exists(path)

    def guarded_resolve(path: Path, *args: object, **kwargs: object) -> Path:
        if path in locks:
            raise AssertionError("lock target was followed by resolve")
        return original_resolve(path, *args, **kwargs)

    def guarded_stat(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, os.PathLike)) and Path(path) in locks:
            raise AssertionError("lock target was followed by stat")
        return original_stat(path, *args, **kwargs)

    def fake_lstat(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, bytes, os.PathLike)) and Path(path) in locks:
            if Path(path) == target and failure != "missing":
                raise errors[failure]
            raise FileNotFoundError(errno.ENOENT, "missing", str(path))
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", guarded_exists)
    monkeypatch.setattr(Path, "resolve", guarded_resolve)
    monkeypatch.setattr(build._process_os, "stat", guarded_stat)
    monkeypatch.setattr(build._process_os, "lstat", fake_lstat)
    monkeypatch.setattr(build, "os", SimpleNamespace(name="nt", path=os.path))
    if failure == "missing":
        assert build._clear_abandoned_build_locks(selected) is None
    else:
        with pytest.raises(CATSetupError) as caught:
            build._clear_abandoned_build_locks(selected)
        assert str(target) in str(caught.value)
        assert caught.value.__cause__ is errors[failure]
    for call in process_boundaries.values():
        call.assert_not_called()


def test_linux_lock_cleanup_contract_unchanged(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_boundaries: dict[str, Mock],
        ) -> None:
    """The POSIX branch still removes selected locks after empty mocked inspection."""
    selected = (tmp_path / "build").resolve()
    selected.mkdir()
    for name in ("lock", ".ninja_lock"):
        (selected / name).write_bytes(name.encode())
    monkeypatch.setattr(build, "os", SimpleNamespace(name="posix", path=os.path))
    build._clear_abandoned_build_locks(selected)
    process_boundaries["processes"].assert_called_once_with()
    assert process_boundaries["unlink"].call_count == 2
    for name in ("live", "kill", "run", "popen"):
        process_boundaries[name].assert_not_called()
    assert (selected / "lock").read_bytes() == b"lock"
    assert (selected / ".ninja_lock").read_bytes() == b".ninja_lock"
