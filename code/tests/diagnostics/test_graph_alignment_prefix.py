"""CPU checks for complete graph step prefixes."""

import json
import hashlib
import os
import socket
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from diagnostics import graph_scaling
from experiments import outputs
from experiments.outputs import result_path, validate_notebook_output_root
from experiments.subprocess_control import BoundedSubprocessTimeout


@pytest.fixture
def graph_host_forbidden_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject external work during selected host-only prefix checks."""
    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject one forbidden boundary."""
        raise AssertionError("graph host test reached a forbidden boundary")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(torch.ops, "load_library", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


def _verify_owned_child_without_descendants(process: subprocess.Popen[bytes]) -> None:
    """Check the retained Windows process handle, parent and process snapshot."""
    if os.name != "nt":
        raise RuntimeError("Safe child inspection requires Windows process snapshots")
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD),
                    ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t),
                    ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", ctypes.c_long),
                    ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetProcessId.argtypes = [wintypes.HANDLE]
    kernel.GetProcessId.restype = wintypes.DWORD
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    if process.poll() is not None or kernel.GetProcessId(int(process._handle)) != process.pid:
        raise RuntimeError("Owned child handle is not live")
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    entries: dict[int, int] = {}
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        ok = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            entries[int(entry.pid)] = int(entry.parent)
            ok = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(snapshot)
    if entries.get(process.pid) != os.getpid() or process.pid in entries.values():
        raise RuntimeError("Child ownership or absence of descendants is not established")
    if process.poll() is not None or kernel.GetProcessId(int(process._handle)) != process.pid:
        raise RuntimeError("Owned child exited during inspection")


def _stop_owned_child(process: subprocess.Popen[bytes]) -> None:
    """Terminate and reap only an inspected direct child, or fail without signalling."""
    if process.poll() is None:
        _verify_owned_child_without_descendants(process)
        process.terminate()
    process.wait(timeout=10)


def test_real_cpu_prefix_interruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real timed-out direct child leaves its committed prefix and suffix intact."""
    repository = tmp_path / "repo"
    config = repository / "configs" / "graph.toml"
    config.parent.mkdir(parents=True)
    config.write_bytes(Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml").read_bytes())
    notebook = repository / "notebooks" / "g.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(graph_scaling, "REPO_ROOT", repository)
    observed: dict[str, object] = {}
    child_code = """
import json, pathlib, sys, time
from diagnostics.graph_scaling import _persist_graph_step
root = pathlib.Path(sys.argv[1])
row = json.loads(sys.argv[2])
with (root / 'steps.jsonl').open('w', encoding='utf-8') as stream:
    _persist_graph_step(stream, root, row, 'graph_closed')
    row['step'] = 1
    stream.write(json.dumps(row) + '\\n')
    stream.flush()
    pathlib.Path(sys.argv[3]).write_text('ready', encoding='utf-8')
    time.sleep(120)
"""

    def launch(**kwargs: object) -> None:
        """Observe a real timeout and translate it after safe child cleanup."""
        if observed.get("launched"):
            raise AssertionError("Reuse attempted another launch")
        observed["launched"] = True
        result = kwargs["result_dir"]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in sys.path if path)
        ready = tmp_path / "ready"
        timeout_error = None
        process = subprocess.Popen([sys._base_executable, "-c", child_code, str(result), json.dumps(_row(0)), str(ready)],
                                   cwd=Path.cwd(), env=environment, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 45
            while not ready.is_file():
                if process.poll() is not None:
                    raise RuntimeError(f"Child exited before readiness: {process.returncode}")
                if time.monotonic() >= deadline:
                    raise RuntimeError("Child readiness timed out")
                time.sleep(0.05)
            _verify_owned_child_without_descendants(process)
            assert json.loads((result / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == 0
            observed["rows"] = (result / "steps.jsonl").read_bytes()
            assert [json.loads(line) for line in observed["rows"].splitlines()] == [_row(0), _row(1)]
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired as exc:
                timeout_error = exc
            else:
                raise AssertionError("Child exited before the expected timeout")
        finally:
            _stop_owned_child(process)
            observed["exit"] = process.returncode
        observed["pid"] = process.pid
        assert timeout_error is not None
        raise BoundedSubprocessTimeout(role="graph scaling worker", timeout_seconds=0.2) from timeout_error

    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", launch)
    with pytest.raises(BoundedSubprocessTimeout) as error:
        graph_scaling.run_graph_scaling(Path("configs/graph.toml"), Path("outputs/notebooks/g"))
    assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
    result = next((repository / "outputs/notebooks/g").iterdir())
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert set(status) == graph_scaling._GRAPH_STATUS_KEYS
    assert status["state"] == "failed" and status["completed_global_step"] == 0
    assert status["failure_stage"] == "training" and status["failed_section"] is None
    assert status["exception_type"] == "BoundedSubprocessTimeout"
    assert status["exception_message"] == str(error.value)
    assert graph_scaling._committed_graph_prefix(result, "graph_closed") == 0
    assert (result / "steps.jsonl").read_bytes() == observed["rows"]
    assert observed["exit"] is not None
    before = {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()}
    with pytest.raises(graph_scaling.ExistingResultError):
        graph_scaling.run_graph_scaling(Path("configs/graph.toml"), Path("outputs/notebooks/g"))
    assert {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()} == before
    print(f"owned child {observed['pid']} exited {observed['exit']}; timeout observed; boundary 0")


def _row(step: int) -> dict[str, object]:
    """Build one complete, internally consistent graph step."""

    return {
        "step": step, "algorithm": "graph_closed", "selected_experts": [0],
        "selected_expert_count": 1, "loss": 1.0, "cuda_complete_step_ms": 2.0,
        "calculated_flops": 3, "step_flops": 3, "operation_flops": {"op": 3},
        "section_flops": {"forward": 1, "loss": 1, "backward": 1, "apply_update": 0},
        "section_gpu_ms": {"forward": 0.4, "loss": 0.1, "backward": 0.8, "apply_update": 0.7},
        "before_mask_digest": "e" * 64, "parameter_digest": "d" * 64,
        "measurement_facts": {"flops": None, "gpu_time": {"cuda_complete_step_ms": 2.0,
            "section_gpu_ms.forward": 0.4, "section_gpu_ms.loss": 0.1,
            "section_gpu_ms.backward": 0.8, "section_gpu_ms.apply_update": 0.7}},
    }


@pytest.mark.parametrize("stage", ["setup", "training", "output"])
@pytest.mark.parametrize("corruption", ["extra", "failure_field", "missing", "format", "state",
                                         "stage", "section", "message", "boundary", "utf8", "json",
                                         "object", "read", "committed_missing", "committed_corrupt",
                                         "running", "failed"])
def test_failure_status_trust_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     stage: str, corruption: str) -> None:
    """Worker failure preserves an untrusted status and the original exception."""
    source = Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml")
    resolved = tmp_path / "resolved.toml"
    resolved.write_bytes(source.read_bytes())
    status = {"format": "cat_status", "state": "running", "completed_global_step": -1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    if corruption == "extra":
        status["extra"] = 1
    elif corruption == "failure_field":
        status.update(state="failed", failure_stage="training", exception_type=[])
    elif corruption == "missing":
        del status["format"]
    elif corruption == "format":
        status["format"] = "bad"
    elif corruption == "state":
        status["state"] = []
    elif corruption in {"stage", "section", "message"}:
        status.update(state="failed", failure_stage="training")
        status[{"stage": "failure_stage", "section": "failed_section", "message": "exception_message"}[corruption]] = []
    elif corruption == "boundary":
        status["completed_global_step"] = True
    elif corruption.startswith("committed_"):
        status["completed_global_step"] = 0
    elif corruption == "failed":
        status.update(state="failed", failure_stage="training", exception_type="ValueError",
                      exception_message="previous failure")
    status_path = tmp_path / "status.json"
    original_bytes = {"utf8": b"\xff", "json": b"{", "object": b"[]"}.get(corruption, json.dumps(status).encode())
    status_path.write_bytes(original_bytes)
    read_text = Path.read_text
    def read_status(path: Path, *args: object, **kwargs: object) -> str:
        """Inject a status read error without affecting other files."""
        path_text = str(path)
        if path_text.startswith("\\\\?\\"):
            path_text = path_text[4:]
        normal_path = Path(path_text).resolve()
        if corruption == "read" and normal_path == status_path.resolve():
            raise OSError("status read failed")
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_status)
    suffix = b'{"step":0'
    if corruption != "committed_missing":
        (tmp_path / "steps.jsonl").write_bytes(suffix)
    original = RuntimeError("original worker failure")

    def fail(*args: object, **kwargs: object) -> None:
        raise original

    monkeypatch.setattr(graph_scaling, "_require_cuda", fail if stage == "setup" else lambda: None)
    monkeypatch.setattr(graph_scaling, "_run_harness", fail if stage == "training" else lambda *_: {"summary": {}, "checks": {}})
    if stage == "output":
        monkeypatch.setattr(graph_scaling, "_write_json", fail)
    with pytest.raises(RuntimeError) as error:
        graph_scaling._run_graph_scaling_worker(
            resolved_path=resolved.resolve(), result_dir=tmp_path.resolve(),
            expected_resolved_sha256=hashlib.sha256(resolved.read_bytes()).hexdigest(), source_config="config.toml",
        )
    assert error.value is original
    if corruption == "running":
        assert json.loads(status_path.read_bytes())["state"] == "failed"
    elif corruption == "failed":
        assert status_path.read_bytes() == original_bytes
    else:
        assert error.value.__notes__
        assert status_path.read_bytes() == original_bytes
    if corruption == "committed_missing":
        assert not (tmp_path / "steps.jsonl").exists()
    else:
        assert (tmp_path / "steps.jsonl").read_bytes() == suffix


@pytest.mark.parametrize("field", sorted(graph_scaling._GRAPH_STEP_KEYS))
def test_prefix_rejects_each_missing_field(tmp_path: Path, field: str) -> None:
    """A valid suffix cannot restore a prefix after any missing field."""

    incomplete = _row(1)
    del incomplete[field]
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (_row(0), incomplete, _row(2))) + "\n", encoding="utf-8")
    assert graph_scaling._confirmed_graph_step_prefix(path) == 0


@pytest.mark.parametrize("failure", ["write", "flush"])
def test_failed_persistence_does_not_advance_status(tmp_path: Path, failure: str) -> None:
    """Readable failed writes never advance the confirmed running status."""

    path = tmp_path / "steps.jsonl"
    status = {"format": "cat_status", "state": "running", "completed_global_step": -1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with path.open("w", encoding="utf-8") as stream:
        graph_scaling._persist_graph_step(stream, tmp_path, _row(0), "graph_closed")

        class FailingStream:
            """Inject one partial write or one failed flush."""

            def write(self, value: str) -> int:
                """Write the failed row or a partial row."""
                if failure == "write":
                    stream.write(value[:10])
                    stream.flush()
                    raise OSError("write failed")
                return stream.write(value)

            def flush(self) -> None:
                """Make the full line readable before raising a flush error."""
                stream.flush()
                raise OSError("flush failed")

        with pytest.raises(OSError, match=f"{failure} failed"):
            graph_scaling._persist_graph_step(FailingStream(), tmp_path, _row(1), "graph_closed")
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == 0
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0]) == _row(0)


@pytest.mark.parametrize("failure", ["write", "flush", "timeout", "output"])
def test_parent_and_worker_report_only_confirmed_steps(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
        ) -> None:
    """Worker and parent failures keep the last flushed and confirmed row."""

    repository = tmp_path / "repo"
    source = repository / "configs" / "graph.toml"
    source.parent.mkdir(parents=True)
    source.write_text(Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml").read_text(encoding="utf-8"), encoding="utf-8")
    notebook = repository / "notebooks" / "g.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(graph_scaling, "REPO_ROOT", repository)
    monkeypatch.setattr(graph_scaling, "_require_cuda", lambda: None)

    def harness(_config: object, result_dir: Path) -> dict[str, object]:
        """Write one row and fail while handling the next stage."""
        with (result_dir / "steps.jsonl").open("w", encoding="utf-8") as stream:
            graph_scaling._persist_graph_step(stream, result_dir, _row(0), "graph_closed")
            if failure == "timeout":
                raise BoundedSubprocessTimeout(role="graph scaling worker", timeout_seconds=1)
            if failure == "output":
                return {"summary": {}, "checks": {}}

            class FailedStream:
                """Inject a failed write or flush while retaining the file bytes."""

                def write(self, value: str) -> int:
                    """Write either a partial line or the complete line."""
                    if failure == "write":
                        stream.write(value[:10])
                        stream.flush()
                        raise OSError("write failed")
                    return stream.write(value)

                def flush(self) -> None:
                    """Expose the complete line, then report a flush failure."""
                    stream.flush()
                    raise OSError("flush failed")

            graph_scaling._persist_graph_step(FailedStream(), result_dir, _row(1), "graph_closed")
        raise AssertionError("failure was not injected")

    def launch(**kwargs: object) -> None:
        """Run the worker in process without launching or terminating a process."""
        graph_scaling._run_graph_scaling_worker(
            resolved_path=kwargs["resolved_path"], result_dir=kwargs["result_dir"],
            expected_resolved_sha256=kwargs["resolved_sha256"], source_config=kwargs["source_config"],
        )

    monkeypatch.setattr(graph_scaling, "_run_harness", harness)
    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", launch)
    if failure == "output":
        monkeypatch.setattr(graph_scaling, "_graph_identity", lambda **_kwargs: (_ for _ in ()).throw(OSError("output failed")))
    expected = BoundedSubprocessTimeout if failure == "timeout" else OSError
    with pytest.raises(expected):
        graph_scaling.run_graph_scaling(Path("configs/graph.toml"), Path("outputs/notebooks/g"))
    result = next((repository / "outputs/notebooks/g").iterdir())
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["completed_global_step"] == 0
    assert status["failure_stage"] == ("output" if failure == "output" else "training")
    assert json.loads((result / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0]) == _row(0)


def test_prefix_rejects_incomplete_rows(tmp_path: Path) -> None:
    """A step number alone does not confirm a complete graph row."""

    path = tmp_path / "steps.jsonl"
    path.write_text('{"step":0}\n', encoding="utf-8")
    assert graph_scaling._confirmed_graph_step_prefix(path) == -1


@pytest.mark.parametrize("field", ["loss", "cuda_complete_step_ms", "section_gpu_ms"])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_overflowing_values_are_invalid_across_prefix_paths(tmp_path: Path, field: str) -> None:
    """Overflowing numeric fields cannot be accepted as committed or completed rows."""
    invalid = _row(1)
    if field == "section_gpu_ms":
        invalid[field] = {**invalid[field], "forward": 10 ** 400}
    else:
        invalid[field] = 10 ** 400
    with pytest.raises(graph_scaling.ExistingResultError):
        graph_scaling._validate_graph_row(invalid, 1, "graph_closed")
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (_row(0), invalid, _row(2))) + "\n", encoding="utf-8")
    assert graph_scaling._confirmed_graph_step_prefix(path, "graph_closed") == 0
    status = {"format": "cat_status", "state": "running", "completed_global_step": 1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(graph_scaling.ExistingResultError, match="committed prefix"):
        graph_scaling._committed_graph_prefix(tmp_path, "graph_closed")
    with pytest.raises(graph_scaling.ExistingResultError):
        graph_scaling._verify_graph_steps(path, expected_steps=3, expected_algorithm="graph_closed")


@pytest.mark.parametrize("suffix", [b'{"step":1', b'\xff', b'null\n'])
def test_prefix_stops_at_invalid_suffix(tmp_path: Path, suffix: bytes) -> None:
    """Invalid bytes and JSON cannot confirm an incomplete earlier row."""

    path = tmp_path / "steps.jsonl"
    path.write_bytes(json.dumps({"step": 0}).encode() + b'\n' + suffix)
    assert graph_scaling._confirmed_graph_step_prefix(path) == -1


@pytest.mark.parametrize("edit", [
    {"extra": 1}, {"step": True}, {"step": 2}, {"selected_experts": [0, 0]},
    {"selected_expert_count": 2}, {"section_flops": {}}, {"section_gpu_ms": {}},
    {"loss": float("nan")}, {"cuda_complete_step_ms": -1}, {"step_flops": 4},
    {"algorithm": []}, {"algorithm": {}}, {"algorithm": "invalid"},
])
@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_prefix_rejects_invalid_row_and_later_valid_row(tmp_path: Path, edit: dict[str, object]) -> None:
    """A malformed row ends the prefix even if later rows are complete."""

    invalid = {**_row(1), **edit}
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (_row(0), invalid, _row(2))) + "\n", encoding="utf-8")
    assert graph_scaling._confirmed_graph_step_prefix(path) == 0
    with pytest.raises(graph_scaling.ExistingResultError):
        graph_scaling._verify_graph_steps(path, expected_steps=3)


@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_row_contract_wrong_algorithm_across_prefix_paths(tmp_path: Path) -> None:
    """A valid row for another algorithm is invalid in every configured path."""
    invalid = {**_row(1), "algorithm": "full_backward"}
    path = tmp_path / "steps.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (_row(0), invalid, _row(2))) + "\n", encoding="utf-8")
    status = {"format": "cat_status", "state": "running", "completed_global_step": 1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(graph_scaling.ExistingResultError, match="algorithm"):
        graph_scaling._validate_graph_row(invalid, 1, "graph_closed")
    assert graph_scaling._confirmed_graph_step_prefix(path, "graph_closed") == 0
    with pytest.raises(graph_scaling.ExistingResultError, match="algorithm"):
        graph_scaling._committed_graph_prefix(tmp_path, "graph_closed")
    with pytest.raises(graph_scaling.ExistingResultError, match="algorithm"):
        graph_scaling._verify_graph_steps(path, expected_steps=3, expected_algorithm="graph_closed")


def test_persistence_rejects_wrong_configured_algorithm(tmp_path: Path) -> None:
    """A valid row for another algorithm cannot advance the configured run."""
    status = {"format": "cat_status", "state": "running", "completed_global_step": -1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with (tmp_path / "steps.jsonl").open("w", encoding="utf-8") as stream:
        with pytest.raises(graph_scaling.ExistingResultError, match="algorithm"):
            graph_scaling._persist_graph_step(stream, tmp_path, _row(0), "full_backward")
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8")) == status


@pytest.mark.parametrize("edit", [{"extra": 1}, {"state": "failed", "failure_stage": "training"}])
def test_row_contract_persistence_rejects_untrusted_status(tmp_path: Path, edit: dict[str, object]) -> None:
    """Persistence cannot append or replace an invalid or non-running status."""
    status = {"format": "cat_status", "state": "running", "completed_global_step": -1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None, **edit}
    status_path = tmp_path / "status.json"
    original = json.dumps(status).encode()
    status_path.write_bytes(original)
    with (tmp_path / "steps.jsonl").open("w", encoding="utf-8") as stream:
        with pytest.raises(graph_scaling.ExistingResultError):
            graph_scaling._persist_graph_step(stream, tmp_path, _row(0), "graph_closed")
    assert status_path.read_bytes() == original
    assert (tmp_path / "steps.jsonl").read_bytes() == b""


@pytest.mark.parametrize("case", ["missing", "unreadable", "utf8", "json", "nonobject", "boundary",
                                 "completed", "missing_row", "corrupt_row", "running"])
def test_persistence_status_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Persistence preserves bytes on rejection and advances a valid running prefix."""
    status = {"format": "cat_status", "state": "running", "completed_global_step": 0,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    if case == "boundary":
        status["completed_global_step"] = True
    elif case == "completed":
        status["state"] = "completed"
    status_path = tmp_path / "status.json"
    original_status = {"utf8": b"\xff", "json": b"{", "nonobject": b"[]"}.get(case, json.dumps(status).encode())
    if case != "missing":
        status_path.write_bytes(original_status)
    original_rows = b"" if case == "missing_row" else (
        b"corrupt\n" if case == "corrupt_row" else (json.dumps(_row(0)) + "\n").encode())
    row_path = tmp_path / "steps.jsonl"
    row_path.write_bytes(original_rows)
    read_text = Path.read_text

    def read_status(path: Path, *args: object, **kwargs: object) -> str:
        """Inject an unreadable status while retaining its bytes."""
        path_text = str(path)
        if path_text.startswith("\\\\?\\"):
            path_text = path_text[4:]
        if case == "unreadable" and Path(path_text).resolve() == status_path.resolve():
            raise OSError("status read failed")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_status)
    with row_path.open("a", encoding="utf-8") as stream:
        if case == "running":
            graph_scaling._persist_graph_step(stream, tmp_path, _row(1), "graph_closed")
        else:
            with pytest.raises((OSError, UnicodeError, ValueError, graph_scaling.ExistingResultError)):
                graph_scaling._persist_graph_step(stream, tmp_path, _row(1), "graph_closed")
    if case == "running":
        assert json.loads(status_path.read_bytes())["completed_global_step"] == 1
        assert [json.loads(line) for line in row_path.read_bytes().splitlines()] == [_row(0), _row(1)]
    else:
        assert row_path.read_bytes() == original_rows
        if case == "missing":
            assert not status_path.exists()
        else:
            assert status_path.read_bytes() == original_status


@pytest.mark.parametrize("confirmed", [-1, 0])
def test_graph_step_transient_status_share_denial_commits_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed: int,
        ) -> None:
    """A temporary access denial publishes one row and its matching boundary."""

    status = {"format": "cat_status", "state": "running", "completed_global_step": confirmed,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    prior_rows = [] if confirmed == -1 else [_row(0)]
    row_path = tmp_path / "steps.jsonl"
    row_path.write_text("".join(json.dumps(row) + "\n" for row in prior_rows), encoding="utf-8")
    real_replace = os.replace
    attempts: list[tuple[str, str]] = []
    waits: list[float] = []

    def replace(source: str, target: str) -> None:
        attempts.append((source, target))
        if len(attempts) < 3:
            error = PermissionError(13, "Access is denied")
            error.winerror = 5
            raise error
        real_replace(source, target)

    monkeypatch.setattr(outputs.os, "replace", replace)
    monkeypatch.setattr(outputs, "time", SimpleNamespace(sleep=waits.append))
    with row_path.open("a", encoding="utf-8") as stream:
        graph_scaling._persist_graph_step(stream, tmp_path, _row(confirmed + 1), "graph_closed")
    assert len(attempts) == 3 and len(set(attempts)) == 1
    assert waits == [0.01, 0.05]
    assert [json.loads(line) for line in row_path.read_text(encoding="utf-8").splitlines()] == prior_rows + [_row(confirmed + 1)]
    assert graph_scaling._committed_graph_prefix(tmp_path, "graph_closed") == confirmed + 1


@pytest.mark.parametrize("confirmed", [-1, 0])
def test_graph_step_persistent_status_share_denial_keeps_prefix(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed: int,
        ) -> None:
    """Persistent denial keeps the old boundary and the uncommitted row."""

    status = {"format": "cat_status", "state": "running", "completed_global_step": confirmed,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    status_path = tmp_path / "status.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    prior_rows = [] if confirmed == -1 else [_row(0)]
    row_path = tmp_path / "steps.jsonl"
    row_path.write_text("".join(json.dumps(row) + "\n" for row in prior_rows), encoding="utf-8")
    failures = [PermissionError(13, "Access is denied") for _ in range(3)]
    for error in failures:
        error.winerror = 5
    attempts: list[int] = []
    waits: list[float] = []

    def replace(_source: str, _target: str) -> None:
        attempts.append(1)
        raise failures[len(attempts) - 1]

    monkeypatch.setattr(outputs.os, "replace", replace)
    monkeypatch.setattr(outputs, "time", SimpleNamespace(sleep=waits.append))
    with row_path.open("a", encoding="utf-8") as stream:
        with pytest.raises(PermissionError) as caught:
            graph_scaling._persist_graph_step(stream, tmp_path, _row(confirmed + 1), "graph_closed")
    assert caught.value is failures[-1]
    assert attempts == [1, 1, 1] and waits == [0.01, 0.05]
    assert json.loads(status_path.read_text(encoding="utf-8")) == status
    assert [json.loads(line) for line in row_path.read_text(encoding="utf-8").splitlines()] == prior_rows + [_row(confirmed + 1)]
    assert graph_scaling._committed_graph_prefix(tmp_path, "graph_closed") == confirmed


@pytest.mark.parametrize("confirmed", [-1, 0])
def test_graph_step_post_replace_failure_preserves_actual_boundary(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed: int,
        ) -> None:
    """A directory sync error leaves the already published boundary visible."""

    status = {"format": "cat_status", "state": "running", "completed_global_step": confirmed,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    prior_rows = [] if confirmed == -1 else [_row(0)]
    row_path = tmp_path / "steps.jsonl"
    row_path.write_text("".join(json.dumps(row) + "\n" for row in prior_rows), encoding="utf-8")
    failure = OSError("directory sync failed")
    real_replace = os.replace
    attempts: list[int] = []

    def replace(source: str, target: str) -> None:
        attempts.append(1)
        real_replace(source, target)

    def fail_sync(_directory: Path) -> None:
        raise failure

    monkeypatch.setattr(outputs.os, "replace", replace)
    monkeypatch.setattr(outputs, "_fsync_directory", fail_sync)
    with row_path.open("a", encoding="utf-8") as stream:
        with pytest.raises(OSError) as caught:
            graph_scaling._persist_graph_step(stream, tmp_path, _row(confirmed + 1), "graph_closed")
    assert caught.value is failure
    assert attempts == [1]
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == confirmed + 1
    assert [json.loads(line) for line in row_path.read_text(encoding="utf-8").splitlines()] == prior_rows + [_row(confirmed + 1)]
    assert graph_scaling._committed_graph_prefix(tmp_path, "graph_closed") == confirmed + 1


def test_failed_status_rejects_missing_committed_row(tmp_path: Path) -> None:
    """A status cannot silently retreat from a missing committed row."""
    config = graph_scaling.load_graph_scaling_config(
        Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml")
    )
    status = {"format": "cat_status", "state": "running", "completed_global_step": 0,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(graph_scaling.ExistingResultError, match="committed"):
        graph_scaling._status(config, state="failed", result_dir=tmp_path)


@pytest.mark.parametrize("failure", ["sync", "before_replace", "after_replace"])
def test_persistence_failure_keeps_actual_commit_boundary(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
        ) -> None:
    """A failed commit preserves its actual status and all row bytes."""
    status = {"format": "cat_status", "state": "running", "completed_global_step": -1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    atomic_write = graph_scaling.write_json_atomic

    def fail_atomic(path: Path, value: object) -> None:
        """Fail on the selected side of the status replacement."""
        if failure == "after_replace":
            atomic_write(path, value)
        raise OSError("replacement failed")

    def fail_sync(_descriptor: int) -> None:
        """Fail after the row has been flushed."""
        raise OSError("sync failed")

    if failure == "sync":
        monkeypatch.setattr(graph_scaling.os, "fsync", fail_sync)
    else:
        monkeypatch.setattr(graph_scaling, "write_json_atomic", fail_atomic)
    with (tmp_path / "steps.jsonl").open("w", encoding="utf-8") as stream:
        with pytest.raises(OSError, match="failed"):
            graph_scaling._persist_graph_step(stream, tmp_path, _row(0), "graph_closed")
    assert json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8")) == _row(0)
    actual = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert actual["completed_global_step"] == (0 if failure == "after_replace" else -1)


@pytest.mark.usefixtures("graph_host_forbidden_boundaries")
def test_completed_verification_rejects_wrong_algorithm(tmp_path: Path) -> None:
    """Completed rows must match the resolved algorithm."""
    path = tmp_path / "steps.jsonl"
    path.write_text(json.dumps(_row(0)) + "\n", encoding="utf-8")
    with pytest.raises(graph_scaling.ExistingResultError, match="algorithm"):
        graph_scaling._verify_graph_steps(path, expected_steps=1, expected_algorithm="full_backward")


def test_ambiguous_replacement_reports_invalid_committed_prefix(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A replacement error reports an inconsistent status without masking it."""
    status = {"format": "cat_status", "state": "running", "completed_global_step": -1,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")

    def corrupt_commit(path: Path, value: dict[str, object]) -> None:
        """Expose a status that claims a missing row before failing."""
        path.write_text(json.dumps({**value, "completed_global_step": 1}), encoding="utf-8")
        raise OSError("replacement failed")

    monkeypatch.setattr(graph_scaling, "write_json_atomic", corrupt_commit)
    with (tmp_path / "steps.jsonl").open("w", encoding="utf-8") as stream:
        with pytest.raises(OSError, match="replacement failed") as error:
            graph_scaling._persist_graph_step(stream, tmp_path, _row(0), "graph_closed")
    assert "committed prefix" in " ".join(error.value.__notes__)


@pytest.mark.parametrize("suffix", [b'{"step":1', (json.dumps(_row(1)) + "\n").encode()])
def test_failure_preserves_uncommitted_suffix(tmp_path: Path, suffix: bytes) -> None:
    """Failure status retains the committed boundary and all later bytes."""
    config = graph_scaling.load_graph_scaling_config(
        Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml")
    )
    status = {"format": "cat_status", "state": "running", "completed_global_step": 0,
              "failure_stage": None, "failed_section": None, "exception_type": None,
              "exception_message": None}
    (tmp_path / "status.json").write_text(json.dumps(status), encoding="utf-8")
    contents = (json.dumps(_row(0)) + "\n").encode() + suffix
    (tmp_path / "steps.jsonl").write_bytes(contents)
    graph_scaling._write_failed_status(
        config=config, result_dir=tmp_path, exception=RuntimeError("failure"),
        failure_stage="training", failed_section=None,
    )
    assert (tmp_path / "steps.jsonl").read_bytes() == contents
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == 0


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("mode", ["interrupt", "complete"])
def test_real_graph_prefix_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str) -> None:
    """Run or interrupt a real graph worker through a controlled direct child."""

    token = uuid.uuid4().hex
    root = graph_scaling.REPO_ROOT
    config_path = tmp_path / f"graph_{token}.toml"
    source = root / "configs" / "diagnostics" / "graph_scaling" / "graph_closed.toml"
    config = tomllib.loads(source.read_text(encoding="utf-8"))
    config["experiment"]["name"] = f"graph_prefix_{token}"
    config["graph_scaling"]["steps"] = 16
    config["graph_scaling"]["batch_size"] = 256
    with config_path.open("x", encoding="utf-8") as stream:
        stream.write(graph_scaling._serialise_toml(config))
    source_config = config_path.relative_to(root)
    resolved = graph_scaling._serialise_toml(config)
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
    output_root = validate_notebook_output_root(Path("outputs/notebooks/use_cases/graph_closed_16expert"), repo_root=root)
    target = root / result_path(output_root, source_config=source_config, resolved_toml_sha256=digest)
    assert not target.exists()
    reserve = graph_scaling.reserve_result_directory
    verify = graph_scaling._verify_graph_scaling_worker_result
    reserved = False
    launched = False
    marker = tmp_path / "ready"
    child_code = """
import pathlib, sys, time
from diagnostics import graph_scaling as graph
if sys.argv[5] == 'interrupt':
    persist = graph._persist_graph_step
    def barrier(stream, result_dir, row, expected_algorithm):
        persist(stream, result_dir, row, expected_algorithm)
        if row['step'] == 0:
            pathlib.Path(sys.argv[6]).write_text('ready', encoding='utf-8')
            time.sleep(120)
    graph._persist_graph_step = barrier
graph._run_graph_scaling_worker(resolved_path=pathlib.Path(sys.argv[1]), result_dir=pathlib.Path(sys.argv[2]),
    expected_resolved_sha256=sys.argv[3], source_config=sys.argv[4])
"""

    def reserve_owned(path: Path) -> None:
        """Reserve only this test's absent output."""
        nonlocal reserved
        assert path == target and not reserved
        reserve(path)
        reserved = True

    def verify_owned(**kwargs: object) -> None:
        """Reject reuse and verify only the reserved output."""
        assert reserved and kwargs["result_dir"] == target
        verify(**kwargs)

    def launch_controlled(**kwargs: object) -> None:
        """Run one direct worker and safely translate its observed timeout."""
        nonlocal launched
        assert not launched
        launched = True
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in sys.path if path)
        timeout_error = None
        with (tmp_path / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [sys._base_executable, "-c", child_code, str(kwargs["resolved_path"]),
                 str(kwargs["result_dir"]), str(kwargs["resolved_sha256"]), str(kwargs["source_config"]),
                 mode, str(marker)], cwd=root, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                if mode == "interrupt":
                    deadline = time.monotonic() + 90
                    while not marker.is_file():
                        if process.poll() is not None:
                            raise RuntimeError(f"CUDA child exited before readiness: {process.returncode}")
                        if time.monotonic() >= deadline:
                            raise RuntimeError("CUDA child readiness timed out")
                        time.sleep(0.05)
                    _verify_owned_child_without_descendants(process)
                    status = json.loads((target / "status.json").read_text(encoding="utf-8"))
                    assert status["completed_global_step"] == 0
                    assert graph_scaling._committed_graph_prefix(target, "graph_closed") == 0
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired as exc:
                        timeout_error = exc
                    else:
                        raise AssertionError("CUDA child exited before the expected timeout")
                else:
                    if process.wait(timeout=300) != 0:
                        raise RuntimeError(f"CUDA child failed: {process.returncode}; see {log.name}")
            finally:
                _stop_owned_child(process)
            print(f"owned CUDA child {process.pid} exited {process.returncode}; mode {mode}")
        if timeout_error is not None:
            raise BoundedSubprocessTimeout(role="graph scaling worker", timeout_seconds=0.2) from timeout_error

    monkeypatch.setattr(graph_scaling, "reserve_result_directory", reserve_owned)
    monkeypatch.setattr(graph_scaling, "_verify_graph_scaling_worker_result", verify_owned)
    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", launch_controlled)
    started = time.perf_counter()
    if mode == "interrupt":
        with pytest.raises(BoundedSubprocessTimeout) as error:
            graph_scaling.run_graph_scaling(source_config, output_root)
        assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
        result = target
    else:
        result = graph_scaling.run_graph_scaling(source_config, output_root)
    elapsed = time.perf_counter() - started
    assert result == target and reserved
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert set(status) == graph_scaling._GRAPH_STATUS_KEYS
    if mode == "interrupt":
        assert status["state"] == "failed" and status["completed_global_step"] == 0
        assert status["failure_stage"] == "training" and status["failed_section"] is None
        assert status["exception_type"] == "BoundedSubprocessTimeout"
        assert status["exception_message"] == str(error.value)
        assert graph_scaling._committed_graph_prefix(result, "graph_closed") == 0
        before = {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()}
        with pytest.raises(graph_scaling.ExistingResultError):
            graph_scaling.run_graph_scaling(source_config, output_root)
        assert {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()} == before
    else:
        assert status["state"] == "completed" and status["completed_global_step"] == 15
        graph_scaling._verify_graph_steps(result / "steps.jsonl", expected_steps=16, expected_algorithm="graph_closed")
        assert graph_scaling._confirmed_graph_step_prefix(result / "steps.jsonl", "graph_closed") == 15
        assert graph_scaling.run_graph_scaling(source_config, output_root) == result
    print(f"16-step graph result: {result}; wall time: {elapsed:.3f}s")
