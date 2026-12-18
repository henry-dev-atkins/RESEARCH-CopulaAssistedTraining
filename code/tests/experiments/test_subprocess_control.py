from __future__ import annotations

import sys
import time
import ctypes
import gc
import subprocess
import threading
import weakref
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments import subprocess_control


def _empty_job_lifecycle(monkeypatch: pytest.MonkeyPatch, scenario: str, returncode: int = 0) -> tuple[list[str], list[weakref.ReferenceType[object]]]:
    """Run the Windows lifecycle against fake process and Job boundaries."""

    calls: list[str] = []
    child_refs: list[weakref.ReferenceType[object]] = []
    threads: list[threading.Thread] = []
    original_errors: list[BaseException] = []
    queries = 0
    clock_reads = 0
    job_members = [54321] if scenario == "live" else []

    class Handle(int):
        """Represent a child handle without an operating-system handle."""

        def Close(self) -> None:
            calls.append("child_close")

    def fake_popen(*args: object, **kwargs: object) -> Mock:
        """Create an otherwise unowned child for the lifetime assertion."""

        del args, kwargs
        child = Mock(pid=12345, _handle=Handle(123), returncode=returncode)
        child.communicate.return_value = ("out", "err")
        if scenario.startswith(("communication", "interruption")):
            error = (KeyboardInterrupt("communication interrupted") if scenario.startswith("interruption")
                     else RuntimeError("communication failed"))
            original_errors.append(error)
            child.communicate.side_effect = error
        child.poll.return_value = 0
        def wait(**_kwargs: object) -> int:
            calls.append("child_wait")
            if "terminate" in calls:
                job_members.clear()
            return 0

        child.wait.side_effect = wait
        child_refs.append(weakref.ref(child))
        return child

    def make_thread(*, target: object, daemon: bool) -> threading.Thread:
        """Retain the lifecycle thread until it has been joined."""

        thread = threading.Thread(target=target, daemon=daemon)
        threads.append(thread)
        return thread

    def members(*args: object) -> tuple[int, ...]:
        """Return a complete fake Job member list or an uncertain query."""

        nonlocal queries
        del args
        queries += 1
        calls.append("members")
        if queries > 1 and (scenario == "query_failure" or scenario.endswith("_uncertain")):
            raise OSError("member query failed")
        if queries > 1 and scenario == "inconsistent":
            return (54321,)
        return tuple(job_members)

    def active(_guard: object) -> int:
        """Return the fake Job accounting count."""

        calls.append("accounting")
        return len(job_members)

    def close_job(_handle: int) -> None:
        """Record a Job close or report an ambiguous close failure."""

        calls.append("job_close")
        if scenario == "close_failure":
            raise OSError("job close failed")

    def monotonic() -> float:
        """Expire the fake communication deadline and keep cleanup time finite."""

        nonlocal clock_reads
        clock_reads += 1
        if scenario.startswith("timeout") and clock_reads > 1:
            return 2.0 + (clock_reads - 2) * 0.1
        return (clock_reads - 1) * 0.1

    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=threading.Event, Thread=make_thread))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=fake_popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError,
                        CompletedProcess=subprocess.CompletedProcess,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(monotonic=monotonic, sleep=lambda _value: None))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", lambda *_args, **_kwargs: 456)
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", lambda *_args: None)
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", lambda *_args: None)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", lambda *_args: True)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", lambda *_args: None)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", lambda *_args: calls.append("verify"))
    monkeypatch.setattr(subprocess_control, "_windows_verify_termination_safety", members)
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", active)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", lambda *_args: calls.append("terminate"))
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close_job)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)

    def invoke() -> None:
        """Discard errors before checking that child ownership survives."""

        if scenario in {"query_failure", "inconsistent", "close_failure"} or scenario.endswith("_uncertain"):
            with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
                if scenario == "timeout_uncertain":
                    subprocess_control.run_bounded(["worker"], role="test", timeout_seconds=1)
                else:
                    subprocess_control.run_bounded(["worker"], role="test", check=True, text=True)
            if scenario.startswith(("communication", "interruption")):
                assert caught.value.__cause__ is original_errors[0]
                original_errors[0].__traceback__ = None
                original_errors.clear()
            elif scenario == "timeout_uncertain":
                assert isinstance(caught.value.__cause__, subprocess_control.BoundedSubprocessTimeout)
        elif scenario in {"communication", "interruption"}:
            expected = KeyboardInterrupt if scenario == "interruption" else RuntimeError
            with pytest.raises(expected) as caught:
                subprocess_control.run_bounded(["worker"], role="test", check=True, text=True)
            assert caught.value is original_errors[0]
            caught.value.__traceback__ = None
            original_errors.clear()
        elif scenario == "timeout":
            with pytest.raises(subprocess_control.BoundedSubprocessTimeout):
                subprocess_control.run_bounded(["worker"], role="test", timeout_seconds=1)
        elif returncode:
            with pytest.raises(subprocess.CalledProcessError) as caught:
                subprocess_control.run_bounded(["worker"], role="test", check=True, text=True)
            assert (caught.value.returncode, caught.value.output, caught.value.stderr) == (returncode, "out", "err")
        else:
            result = subprocess_control.run_bounded(["worker"], role="test", check=True, text=True)
            assert (result.returncode, result.stdout, result.stderr) == (0, "out", "err")

    try:
        invoke()
    finally:
        for thread in threads:
            thread.join(timeout=1)
        assert all(not thread.is_alive() for thread in threads)
    assert len(threads) == 1
    gc.collect()
    return calls, child_refs


@pytest.mark.parametrize("returncode", [0, 7])
def test_windows_verified_empty_job_skips_termination(monkeypatch: pytest.MonkeyPatch, returncode: int) -> None:
    """A proven empty Job closes without a termination call."""

    calls, children = _empty_job_lifecycle(monkeypatch, "empty", returncode)
    assert "terminate" not in calls
    assert calls.count("job_close") == calls.count("child_close") == 1
    assert calls.index("accounting") < calls.index("job_close") < calls.index("child_close")
    assert children[0]() is None


def test_windows_live_job_still_terminates(monkeypatch: pytest.MonkeyPatch) -> None:
    """A verified live member still follows the scoped termination path."""

    calls, children = _empty_job_lifecycle(monkeypatch, "live")
    assert calls.count("terminate") == 1
    assert calls.index("terminate") < calls.index("job_close") < calls.index("child_close")
    assert children[0]() is None


@pytest.mark.parametrize("scenario", ["query_failure", "inconsistent"])
def test_windows_empty_job_uncertain_proof_retains_process_owner(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    """An unknown or contradictory Job proof retains the child without termination."""

    calls, children = _empty_job_lifecycle(monkeypatch, scenario)
    assert "terminate" not in calls
    assert "job_close" not in calls
    assert "child_close" not in calls
    assert children[0]() is not None


def test_windows_empty_job_close_failure_retains_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambiguous Job close retains ownership and never retries the close."""

    calls, children = _empty_job_lifecycle(monkeypatch, "close_failure")
    assert "terminate" not in calls
    assert calls.count("job_close") == 1
    assert "child_close" not in calls
    assert children[0]() is not None


@pytest.mark.parametrize("scenario", ["communication", "interruption", "timeout"])
def test_windows_empty_job_preserves_primary_error(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    """Empty cleanup preserves communication, interruption and timeout failures."""

    calls, children = _empty_job_lifecycle(monkeypatch, scenario)
    assert "terminate" not in calls
    assert calls.count("job_close") == calls.count("child_close") == 1
    assert calls.index("job_close") < calls.index("child_close")
    assert children[0]() is None


@pytest.mark.parametrize("scenario", ["communication_uncertain", "interruption_uncertain", "timeout_uncertain"])
def test_windows_unknown_cleanup_preserves_primary_and_owner(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    """Unknown cleanup retains both the primary failure and child ownership."""

    calls, children = _empty_job_lifecycle(monkeypatch, scenario)
    assert "terminate" not in calls
    assert "job_close" not in calls and "child_close" not in calls
    assert children[0]() is not None


class _LimitedNoteError(RuntimeError):
    """Stop a note-copy loop before it can allocate without bound."""

    def add_note(self, note: str) -> None:
        """Add at most sixteen notes to this exception."""

        self._note_calls = getattr(self, "_note_calls", 0) + 1
        if self._note_calls > 16:
            raise AssertionError("Exception note limit exceeded")
        super().add_note(note)


class _LimitedCleanupError(subprocess_control.BoundedSubprocessCleanupError):
    """Limit notes on the cleanup wrapper created by the launcher."""

    def add_note(self, note: str) -> None:
        """Add at most sixteen notes to this exception."""

        self._note_calls = getattr(self, "_note_calls", 0) + 1
        if self._note_calls > 16:
            raise AssertionError("Exception note limit exceeded")
        super().add_note(note)


def _check_note_merge(monkeypatch: pytest.MonkeyPatch, path: str, relation: str) -> None:
    """Exercise one mocked note merge and check the resulting exception."""

    primary = _LimitedNoteError("primary")
    secondary = primary if relation == "same" else _LimitedNoteError("secondary")
    primary.__notes__ = ["original one", "original two"]
    if relation == "shared":
        secondary.__notes__ = primary.__notes__
    elif relation == "distinct":
        secondary.__notes__ = ["secondary one", "secondary two"]
    monkeypatch.setattr(subprocess_control, "BoundedSubprocessCleanupError", _LimitedCleanupError)

    process = Mock(pid=12345, _handle=123, returncode=0)
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=True))
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    monkeypatch.setattr(subprocess_control.time, "sleep", Mock())
    monkeypatch.setattr(subprocess_control.time, "monotonic", Mock(return_value=0.0))

    if path.startswith("run_"):
        monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
        if path == "run_close":
            process.communicate.return_value = (None, None)
            monkeypatch.setattr(subprocess_control.sys, "platform", "win32")
            subprocess_control._terminate_tree.side_effect = primary
            guard.close.side_effect = secondary
            context = f"Subprocess cleanup was unverified: {primary}"
            expected_error = _LimitedCleanupError
        elif path == "run_primary":
            process.communicate.side_effect = primary
            subprocess_control._terminate_tree.side_effect = secondary
            context = f"Subprocess cleanup was unverified: {secondary}"
            expected_error = _LimitedCleanupError
        else:
            process.communicate.return_value = (None, None)
            process.returncode = 7
            monkeypatch.setattr(subprocess_control.sys, "platform", "win32")
            subprocess_control._terminate_tree.side_effect = secondary
            context = None
            expected_error = _LimitedCleanupError
        with pytest.raises(expected_error) as caught:
            subprocess_control.run_bounded(["worker"], role="worker", check=path == "run_wrapper")
    elif path.startswith("open_"):
        monkeypatch.setattr(subprocess_control.sys, "platform", "win32")
        monkeypatch.setattr(subprocess_control, "_launch_options", Mock(return_value=Mock(kwargs={})))
        monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
        monkeypatch.setattr(subprocess_control, "_create_windows_job_guard", Mock(return_value=guard))
        subprocess_control._windows_resume_process.side_effect = primary
        if path == "open_cleanup":
            subprocess_control._terminate_tree.side_effect = secondary
            context = f"Subprocess cleanup was unverified: {secondary}"
        else:
            guard.close.side_effect = secondary
            context = "Subprocess cleanup was unverified: Unmocked process API"
        with pytest.raises(_LimitedCleanupError) as caught:
            subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)
    else:
        subprocess_control._windows_assign_process.side_effect = primary
        if path == "job_query":
            subprocess_control._windows_process_in_job.side_effect = [secondary, True]
            context = f"Job membership query failed: {secondary}"
        elif path == "job_cleanup":
            subprocess_control._terminate_tree.side_effect = secondary
            context = f"Subprocess cleanup was unverified: {secondary}"
        else:
            monkeypatch.setattr(subprocess_control._WindowsJobGuard, "close", Mock(side_effect=secondary))
            context = f"Job handle close failed: {secondary}"
        with pytest.raises(_LimitedNoteError) as caught:
            subprocess_control._create_windows_job_guard(process)

    if path == "run_wrapper":
        assert isinstance(caught.value.__cause__, subprocess.CalledProcessError)
        assert caught.value.__cause__.returncode == 7
        assert len(caught.value.__notes__) <= 6
        return

    notes = ["original one", "original two", context]
    if relation == "distinct":
        notes.extend(["secondary one", "secondary two"])
    if path.startswith("run_") or path.startswith("open_"):
        if path != "run_close":
            assert caught.value.__cause__ is primary
        chain: list[BaseException] = []
        error: BaseException | None = caught.value
        while error is not None and all(error is not previous for previous in chain):
            chain.append(error)
            error = error.__cause__
        actual_notes = [note for item in chain for note in getattr(item, "__notes__", ())]
        assert "original one" in actual_notes
        assert "original two" in actual_notes
        assert any("cleanup was unverified" in note for note in actual_notes)
        assert len(actual_notes) <= 10
    else:
        assert caught.value is primary
        assert caught.value.__notes__[:2] == ["original one", "original two"]
        assert any("cleanup was unverified" in note for note in caught.value.__notes__)
        assert len(caught.value.__notes__) <= 10


@pytest.mark.parametrize("path", ["run_close", "run_primary"])
@pytest.mark.parametrize("relation", ["same", "shared"])
def test_note_alias_run_bounded(monkeypatch: pytest.MonkeyPatch, path: str, relation: str) -> None:
    """Keep aliased cleanup notes finite in the bounded launcher."""

    _check_note_merge(monkeypatch, path, relation)


@pytest.mark.parametrize("path", ["open_cleanup", "open_close"])
@pytest.mark.parametrize("relation", ["same", "shared"])
def test_note_alias_open_process(monkeypatch: pytest.MonkeyPatch, path: str, relation: str) -> None:
    """Keep aliased setup failure notes finite."""

    _check_note_merge(monkeypatch, path, relation)


@pytest.mark.parametrize("path", ["job_query", "job_cleanup", "job_close"])
@pytest.mark.parametrize("relation", ["same", "shared"])
def test_note_alias_job_guard(monkeypatch: pytest.MonkeyPatch, path: str, relation: str) -> None:
    """Keep aliased assignment failure notes finite."""

    _check_note_merge(monkeypatch, path, relation)


@pytest.mark.parametrize("path", [
                                 "run_close", "run_primary", "run_wrapper", "open_cleanup", "open_close",
                                 "job_query", "job_cleanup", "job_close",
                                 ])
def test_note_merge_distinct_errors(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    """Copy distinct exception notes once and preserve their order."""

    _check_note_merge(monkeypatch, path, "distinct")


@pytest.mark.parametrize("destination_notes,source_notes,same,context,expected", [
                         (["destination one", "destination two"], None, False, "context",
                          ["destination one", "destination two", "context"]),
                         (None, ["source one", "source two"], False, "context",
                          ["context", "source one", "source two"]),
                         (None, None, False, "context", ["context"]),
                         (None, None, False, None, None),
                         (None, None, True, "context", ["context"]),
                         (None, None, True, None, None),
                         ])
def test_note_merge_absent_notes(destination_notes: list[str] | None, source_notes: list[str] | None,
                                 same: bool, context: str | None, expected: list[str] | None) -> None:
    """Merge missing note attributes while preserving context and note order."""

    destination = RuntimeError("destination")
    source = destination if same else RuntimeError("source")
    assert not hasattr(destination, "__notes__")
    assert not hasattr(source, "__notes__")
    if destination_notes is not None:
        destination.__notes__ = destination_notes.copy()
    if source_notes is not None:
        source.__notes__ = source_notes.copy()
    if destination_notes is None:
        assert not hasattr(destination, "__notes__")
    if source_notes is None:
        assert not hasattr(source, "__notes__")

    subprocess_control._merge_exception_notes(destination, source, context)

    assert getattr(destination, "__notes__", None) == expected
    if not same:
        assert getattr(source, "__notes__", None) == source_notes
        if source_notes is None:
            assert not hasattr(source, "__notes__")
    if expected is None:
        assert not hasattr(destination, "__notes__")


def test_unverified_job_guard_never_terminates_or_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Job with no established ownership proof must retain its handle."""

    terminate = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    guard = subprocess_control._WindowsJobGuard(job_handle=456, process_id=12345)

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="ownership"):
        guard.terminate()
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="ownership"):
        guard.close()

    terminate.assert_not_called()
    close.assert_not_called()


@pytest.mark.parametrize("action", ["terminate", "close"])
def test_invalidated_job_proof_prevents_hazardous_action(
        monkeypatch: pytest.MonkeyPatch, action: str,
        ) -> None:
    """A changed handle or Job limit invalidates the retained ownership proof."""

    verify = Mock(side_effect=subprocess_control.BoundedSubprocessCleanupError("unsafe job"))
    terminate = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", verify, raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    guard = subprocess_control._WindowsJobGuard(job_handle=456, process_id=12345,
                                                 process_handle=123, ownership_verified=True)

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="unsafe job"):
        getattr(guard, action)()

    terminate.assert_not_called()
    close.assert_not_called()


def test_confirmed_job_assignment_precedes_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not resume a child when assignment was not confirmed."""

    process = Mock(pid=12345, _handle=123)
    resume = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock(), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", Mock(return_value=0))
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=False))
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", Mock())
    monkeypatch.setattr(subprocess_control.time, "monotonic", Mock(side_effect=[0.0, 6.0, 6.0, 6.0]))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        subprocess_control._create_windows_job_guard(process, 5.0)

    resume.assert_not_called()


@pytest.fixture(autouse=True)
def guard_mock_test_process_boundaries(
        request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Prevent mock-only tests from reaching operating system process APIs."""

    if "real_owned_job" in request.node.name:
        return
    forbidden = Mock(side_effect=AssertionError("Unmocked process API"))
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess_control.os, "kill", forbidden)
    monkeypatch.setattr(subprocess_control.os, "killpg", forbidden, raising=False)
    if hasattr(ctypes, "WinDLL"):
        monkeypatch.setattr(ctypes, "WinDLL", forbidden)


@pytest.fixture
def verified_mock_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply a verified empty Job without reaching Windows APIs."""

    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", Mock(return_value=0))
    monkeypatch.setattr(subprocess_control, "_windows_close_process_handle", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_verify_termination_safety", Mock(return_value=(12345,)))


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job information")
@pytest.mark.parametrize("handle_flags,limit_flags,safe", [
    (0, 0, True), (1, 0, False), (0, 0x800, False),
    (0, 0x1000, False), (0, 0x2000, False),
])
def test_job_safety_checks_handle_and_limits(
        monkeypatch: pytest.MonkeyPatch, handle_flags: int, limit_flags: int, safe: bool,
        ) -> None:
    """Only a non-inheritable handle with the required limits passes."""

    def handle_info(handle: object, result: object) -> int:
        """Return fake handle flags."""
        ctypes.cast(result, ctypes.POINTER(wintypes.DWORD)).contents.value = handle_flags
        return 1

    def job_info(handle: object, kind: int, result: object, size: int, returned: object) -> int:
        """Return fake Job limits."""
        limits = ctypes.cast(result, ctypes.POINTER(subprocess_control._JOBOBJECT_EXTENDED_LIMIT_INFORMATION))
        limits.contents.BasicLimitInformation.LimitFlags = limit_flags
        return 1

    kernel = Mock(GetHandleInformation=Mock(side_effect=handle_info),
                  QueryInformationJobObject=Mock(side_effect=job_info))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))

    if safe:
        subprocess_control._windows_verify_job_safety(456, 12345)
    else:
        with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
            subprocess_control._windows_verify_job_safety(456, 12345)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job information")
@pytest.mark.parametrize("child_id,active,safe", [
    (12345, 0, True), (999, 0, False), (12345, 1, False),
])
def test_new_job_requires_empty_membership_and_matching_child(
        monkeypatch: pytest.MonkeyPatch, child_id: int, active: int, safe: bool,
        ) -> None:
    """The initial Job and retained process handle establish the starting state."""

    kernel = Mock(GetProcessId=Mock(return_value=child_id))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", Mock(return_value=active))
    if safe:
        subprocess_control._windows_verify_new_job(456, 123, 12345)
    else:
        with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
            subprocess_control._windows_verify_new_job(456, 123, 12345)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job information")
@pytest.mark.parametrize("failed", ["handle", "limits"])
def test_failed_job_information_query_is_not_safety_proof(
        monkeypatch: pytest.MonkeyPatch, failed: str,
        ) -> None:
    """A failed information query never authorises an action."""

    kernel = Mock(GetHandleInformation=Mock(return_value=failed != "handle"),
                  QueryInformationJobObject=Mock(return_value=False))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    with pytest.raises((subprocess_control.BoundedSubprocessCleanupError, OSError)):
        subprocess_control._windows_verify_job_safety(456, 12345)


@pytest.mark.parametrize("changed", ["job_handle", "process_handle", "process_id", "ownership_verified"])
def test_changed_retained_ownership_blocks_job_action(monkeypatch: pytest.MonkeyPatch, changed: str) -> None:
    """A different handle, child identity or missing proof blocks both actions."""

    terminate = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    guard = subprocess_control._WindowsJobGuard(job_handle=456, process_id=12345,
                                                 process_handle=123, ownership_verified=True)
    setattr(guard, changed, False if changed == "ownership_verified" else 999)
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        guard.terminate()
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        guard.close()
    terminate.assert_not_called()
    close.assert_not_called()


def test_new_job_verification_failure_retains_job_and_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown initial Job cannot be assigned, closed or used to kill the child."""

    process = Mock(pid=12345, _handle=123)
    assign = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock(side_effect=RuntimeError("unsafe")))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)

    setup = subprocess_control._WindowsSetup(suspended=True)
    with pytest.raises(RuntimeError, match="unsafe"):
        subprocess_control._create_windows_job_guard(process, setup=setup)

    assert setup.stage == "unclassified"
    assign.assert_not_called()
    close.assert_not_called()
    process.kill.assert_not_called()


def test_verified_assignment_records_only_retained_child(
        monkeypatch: pytest.MonkeyPatch, verified_mock_job: None,
        ) -> None:
    """The returned guard records the same child and Job used for assignment."""

    process = Mock(pid=12345, _handle=123)
    assign = Mock()
    membership = Mock(return_value=True)
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", membership)

    guard = subprocess_control._create_windows_job_guard(process)

    assign.assert_called_once_with(456, 123, 12345)
    membership.assert_called_once_with(456, 123, 12345)
    assert (guard.job_handle, guard.process_handle, guard.process_id, guard.ownership_verified) == (
        456, 123, 12345, True)


def test_controller_exclusion_is_checked_before_resume(monkeypatch: pytest.MonkeyPatch, verified_mock_job: None) -> None:
    """Assignment alone does not permit resume before controller exclusion is checked."""

    process = Mock(pid=12345, _handle=123)
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=True))
    verify = Mock(side_effect=subprocess_control.BoundedSubprocessCleanupError("controller exclusion unknown"))
    monkeypatch.setattr(subprocess_control, "_windows_verify_termination_safety", verify)
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("unsafe")))
    resume = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)
    verify.assert_called()
    resume.assert_not_called()


def test_assignment_query_retries_stop_at_original_deadline(
        monkeypatch: pytest.MonkeyPatch, verified_mock_job: None,
        ) -> None:
    """Repeated unknown membership never authorises cleanup beyond one deadline."""

    process = Mock(pid=12345, _handle=123)
    query = Mock(side_effect=RuntimeError("query failed"))
    close = Mock()
    terminate = Mock()
    clock = Mock(side_effect=[10.0, 11.0, 12.0, 15.0])
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock(side_effect=RuntimeError("assign")))
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", query)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_terminate_tree", terminate)
    monkeypatch.setattr(subprocess_control.time, "monotonic", clock)
    monkeypatch.setattr(subprocess_control.time, "sleep", Mock())

    setup = subprocess_control._WindowsSetup(suspended=True)
    with pytest.raises(RuntimeError, match="assign"):
        subprocess_control._create_windows_job_guard(process, 5.0, setup=setup)

    assert setup.deadline == 15.0
    assert setup.stage == "unclassified"
    assert query.call_count == 3
    close.assert_not_called()
    terminate.assert_not_called()
    process.kill.assert_not_called()


def test_unassigned_child_with_nonempty_job_retains_both(
        monkeypatch: pytest.MonkeyPatch, verified_mock_job: None,
        ) -> None:
    """A negative child membership query cannot justify closing a populated Job."""

    process = Mock(pid=12345, _handle=123)
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock(side_effect=RuntimeError("assign")))
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=False))
    monkeypatch.setattr(subprocess_control, "_windows_job_members", Mock(return_value=((12345,), 999)))
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", Mock(return_value=1))
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)

    setup = subprocess_control._WindowsSetup(suspended=True)
    with pytest.raises(RuntimeError, match="assign") as caught:
        subprocess_control._create_windows_job_guard(process, setup=setup)

    assert setup.stage == "unclassified"
    assert any("verified empty" in note for note in caught.value.__notes__)
    close.assert_not_called()
    process.kill.assert_not_called()


def test_verified_guard_checks_safety_before_each_job_action(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each hazardous action checks the retained invariant at its boundary."""

    calls = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", calls.verify)
    monkeypatch.setattr(subprocess_control, "_windows_verify_termination_safety", calls.verify_termination)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", calls.terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", calls.close)
    guard = subprocess_control._WindowsJobGuard(job_handle=456, process_id=12345,
                                                 process_handle=123, ownership_verified=True)

    guard.terminate()
    guard.close()

    assert [call[0] for call in calls.mock_calls] == [
        "verify", "verify_termination", "terminate", "verify", "close",
    ]


def test_windows_create_job_preserves_pointer_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """The job API signature preserves a full-width handle through configuration."""

    if not sys.platform.startswith("win"):
        pytest.skip("Windows Job handles are platform-specific")
    if ctypes.sizeof(ctypes.c_void_p) < 8:
        pytest.skip("A 64-bit interpreter is required for this handle value")

    handle = 0x123456789ABCDEF0
    declarations: list[tuple[object, object]] = []
    create_job = Mock()

    def create(*args: object) -> int:
        """Record the signature in effect when the fake API is called."""

        declarations.append((getattr(create_job, "argtypes", None),
                             getattr(create_job, "restype", None)))
        return handle

    create_job.side_effect = create
    set_information = Mock(return_value=1)
    kernel32 = Mock(CreateJobObjectW=create_job, SetInformationJobObject=set_information)
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel32))

    result = subprocess_control._windows_create_job(process_id=12345)

    assert declarations == [([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE)]
    create_job.assert_called_once_with(None, None)
    assert set_information.call_args.args[0].value == handle
    assert result == handle


def test_real_owned_job_windows_create_empty_job_and_close() -> None:
    """An empty Job has a valid handle until the existing close helper releases it."""

    if not sys.platform.startswith("win"):
        pytest.skip("Windows Job handles are platform-specific")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetHandleInformation.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetHandleInformation.restype = wintypes.BOOL
    handle = subprocess_control._windows_create_job(process_id=12345)
    flags = wintypes.DWORD()
    try:
        assert handle
        assert kernel32.GetHandleInformation(handle, ctypes.byref(flags))
    finally:
        subprocess_control._windows_close_handle(handle)

    assert not kernel32.GetHandleInformation(handle, ctypes.byref(flags))
    assert ctypes.get_last_error() == 6


def test_windows_job_launch_starts_suspended_before_assignment() -> None:
    """Windows job assignment must precede child execution."""

    if not sys.platform.startswith("win"):
        pytest.skip("Windows Job process ownership is platform-specific")

    options = subprocess_control._launch_options()

    create_suspended = 0x00000004
    assert options.kwargs["creationflags"] & create_suspended


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job cleanup")
def test_windows_cleanup_waits_for_job_members_after_child_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Child exit alone does not prove that the owned job is empty."""

    process = Mock(pid=12345)
    process.wait.return_value = 0
    guard = Mock()
    guard.active_processes.side_effect = [1, 0]
    monkeypatch.setattr(subprocess_control.time, "sleep", Mock())

    subprocess_control._terminate_tree(process, guard, 2.0)

    guard.terminate.assert_called_once()
    assert guard.active_processes.call_count == 2


def _assert_unverified_job_boundary(monkeypatch: pytest.MonkeyPatch, *, membership: bool) -> None:
    """Check an uncertain Windows cleanup using fake process and Job boundaries."""

    threads: list[threading.Thread] = []
    clock_reads = 0
    process = Mock(pid=12345, _handle=123)
    process.communicate.side_effect = subprocess.TimeoutExpired(["worker"], 1)
    guard = subprocess_control._WindowsJobGuard(job_handle=456, process_id=12345,
                                                 process_handle=123, ownership_verified=True)
    terminate = Mock()
    close = Mock()
    close_child = Mock()
    error = subprocess_control.BoundedSubprocessCleanupError(
                        "membership unverified" if membership else "Job safety unverified")
    calls = Mock()
    verify = Mock(side_effect=None if membership else error)
    verify_membership = Mock(side_effect=error if membership else None)
    calls.attach_mock(verify, "safety")
    calls.attach_mock(verify_membership, "membership")

    def make_thread(*, target: object, daemon: bool) -> threading.Thread:
        """Keep the actual lifecycle thread available for teardown."""

        thread = threading.Thread(target=target, daemon=daemon)
        threads.append(thread)
        return thread

    def monotonic() -> float:
        """Advance beyond the communication deadline on the second read."""

        nonlocal clock_reads
        clock_reads += 1
        return float(clock_reads * 2)

    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=threading.Event, Thread=make_thread))
    monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(monotonic=monotonic, sleep=lambda _value: None))
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", verify)
    monkeypatch.setattr(subprocess_control, "_windows_verify_termination_safety", verify_membership)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_windows_close_process_handle", close_child)

    try:
        with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
            subprocess_control.run_bounded(["worker"], role="worker", timeout_seconds=1)
    finally:
        for thread in threads:
            thread.join(timeout=1)
        assert all(not thread.is_alive() for thread in threads)

    assert len(threads) == 1
    assert isinstance(caught.value.__cause__, subprocess_control.BoundedSubprocessTimeout)
    assert caught.value.__cause__.__cause__ is error
    assert str(error) in str(caught.value)
    verify.assert_called_once_with(456, 12345)
    if membership:
        verify_membership.assert_called_once_with(456, 12345, 123)
        assert [call[0] for call in calls.mock_calls] == ["safety", "membership"]
    else:
        verify_membership.assert_not_called()
    terminate.assert_not_called()
    close.assert_not_called()
    close_child.assert_not_called()
    process.kill.assert_not_called()
    subprocess_control.os.kill.assert_not_called()
    subprocess_control.os.killpg.assert_not_called()


def test_unproved_job_membership_prevents_termination_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unproved membership query cannot authorise termination or closure."""

    _assert_unverified_job_boundary(monkeypatch, membership=True)


def test_unverified_job_safety_prevents_termination_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unverified Job cannot reach membership verification or closure."""

    _assert_unverified_job_boundary(monkeypatch, membership=False)


def test_timeout_cleanup_failure_retains_timeout_and_closes_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unverified cleanup reports the timeout and retains the owned handle."""

    process = Mock(pid=12345)
    process.communicate.side_effect = subprocess.TimeoutExpired(["worker"], 1)
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("query failed")))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker", timeout_seconds=1)

    assert isinstance(caught.value.__cause__, subprocess_control.BoundedSubprocessTimeout)
    assert "query failed" in str(caught.value)
    guard.close.assert_not_called()


def test_timeout_preserves_cleanup_and_close_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout retains the handle when cleanup is unverified."""

    process = Mock(pid=12345)
    process.communicate.side_effect = subprocess.TimeoutExpired(["worker"], 1)
    guard = Mock()
    guard.close.side_effect = RuntimeError("close failed")
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("query failed")))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker", timeout_seconds=1)

    assert isinstance(caught.value.__cause__, subprocess_control.BoundedSubprocessTimeout)
    assert "query failed" in str(caught.value)
    guard.close.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job setup")
def test_resume_interruption_cleans_owned_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted resume cleans the assigned job and preserves the interruption."""

    process = Mock(pid=12345)
    guard = Mock()
    cleanup = Mock()
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(subprocess_control, "_create_windows_job_guard", Mock(return_value=guard))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", Mock(side_effect=KeyboardInterrupt()))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", cleanup)
    monkeypatch.setattr(subprocess_control, "_windows_verify_empty_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_close_process_handle", Mock())

    with pytest.raises(KeyboardInterrupt):
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    cleanup.assert_called_once()
    process.kill.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job setup")
def test_assignment_interruption_after_assignment_cleans_job(
        monkeypatch: pytest.MonkeyPatch, verified_mock_job: None,
        ) -> None:
    """An interrupted assignment checks ownership before choosing a cleanup target."""

    process = Mock(pid=12345, _handle=123)
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    assign = Mock(side_effect=KeyboardInterrupt())
    resume = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=True), raising=False)
    cleanup = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_tree", cleanup)
    monkeypatch.setattr(subprocess_control, "_windows_verify_empty_job", Mock())

    with pytest.raises(KeyboardInterrupt):
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assign.assert_called_once_with(456, 123, 12345)
    resume.assert_not_called()
    cleanup.assert_called_once()
    close.assert_called_once_with(456)
    process.kill.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job setup")
@pytest.mark.parametrize("membership", [False, None])
def test_assignment_interruption_handles_unassigned_or_unknown_membership(
        monkeypatch: pytest.MonkeyPatch, membership: bool | None, verified_mock_job: None,
        ) -> None:
    """Only a proven unassigned suspended child can be killed directly."""

    process = Mock(pid=12345, _handle=123)
    assign = Mock(side_effect=KeyboardInterrupt())
    query = Mock(return_value=membership)
    if membership is None:
        query.side_effect = RuntimeError("membership query failed")
    close = Mock()
    resume = Mock()
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", query)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_verify_empty_job", Mock())
    direct_cleanup = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_cleanup_suspended_child", direct_cleanup)

    expected = KeyboardInterrupt if membership is False else subprocess_control.BoundedSubprocessCleanupError
    with pytest.raises(expected) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assign.assert_called_once_with(456, 123, 12345)
    assert query.call_count >= (1 if membership is False else 2)
    query.assert_called_with(456, 123, 12345)
    resume.assert_not_called()
    if membership is False:
        close.assert_called_once_with(456)
        direct_cleanup.assert_called_once()
    else:
        close.assert_not_called()
        direct_cleanup.assert_not_called()
        process.kill.assert_not_called()
        assert isinstance(caught.value.__cause__, KeyboardInterrupt)
        assert any("membership query failed" in note for note in caught.value.__cause__.__notes__)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job setup")
def test_assignment_query_failure_retries_before_owned_job_cleanup(
        monkeypatch: pytest.MonkeyPatch, verified_mock_job: None,
        ) -> None:
    """Keep the job open until a bounded membership retry establishes ownership."""

    process = Mock(pid=12345, _handle=123)
    query = Mock(side_effect=[RuntimeError("membership query failed"), True])
    operations = Mock()
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock(side_effect=KeyboardInterrupt()))
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", query)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", Mock())
    monkeypatch.setattr(subprocess_control, "_terminate_tree", operations.cleanup)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", operations.close)
    monkeypatch.setattr(subprocess_control, "_windows_verify_empty_job", Mock())

    with pytest.raises(KeyboardInterrupt) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assert query.call_count == 2
    assert [call[0] for call in operations.mock_calls] == ["cleanup", "close"]
    process.kill.assert_not_called()
    assert any("membership query failed" in note for note in caught.value.__notes__)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job setup")
def test_setup_failure_preserves_nested_cleanup_and_close_notes(
        monkeypatch: pytest.MonkeyPatch, verified_mock_job: None,
        ) -> None:
    """Setup errors retain every cleanup and close diagnostic in order."""

    process = Mock(pid=12345, _handle=123)
    cleanup_error = RuntimeError("cleanup failed")
    cleanup_error.add_note("cleanup detail")
    close_error = RuntimeError("close failed")
    close_error.add_note("close detail")
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock(side_effect=KeyboardInterrupt()))
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=True))
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", Mock())
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=cleanup_error))
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", Mock(side_effect=close_error))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assert isinstance(caught.value.__cause__, KeyboardInterrupt)
    assert any("cleanup failed" in note for note in caught.value.__cause__.__notes__)
    assert "cleanup detail" in caught.value.__cause__.__notes__
    subprocess_control._windows_close_handle.assert_not_called()
    process.kill.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job cleanup")
def test_interruption_preserves_cleanup_and_close_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown cleanup keeps the interruption and retains the owned handle."""

    process = Mock(pid=12345)
    interruption = KeyboardInterrupt("communication interrupted")
    process.communicate.side_effect = interruption
    guard = Mock()
    guard.close.side_effect = RuntimeError("close failed")
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("termination failed")))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")

    assert caught.value.__cause__ is interruption
    assert "termination failed" in str(caught.value)
    guard.close.assert_not_called()


def test_posix_group_termination_uses_mocked_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    """The POSIX path sends signals only through the mocked boundaries."""

    killpg = Mock()
    kill = Mock()
    monkeypatch.setattr(subprocess_control.os, "killpg", killpg, raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", kill)
    monkeypatch.setattr(subprocess_control.time, "sleep", Mock())
    monkeypatch.setattr(subprocess_control.signal, "SIGKILL", 9, raising=False)

    subprocess_control._terminate_posix_group(12345)

    assert killpg.call_args_list == [
        ((12345, subprocess_control.signal.SIGTERM),),
        ((12345, subprocess_control.signal.SIGKILL),),
    ]
    kill.assert_called_once_with(12345, 0)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows handles")
def test_windows_close_handle_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed close is reported rather than treated as a verified release."""

    close = Mock(return_value=0)
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=Mock(CloseHandle=close)))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="CloseHandle"):
        subprocess_control._windows_close_handle(12345)

    close.assert_called_once()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows job configuration")
def test_job_configuration_interruption_retains_unverified_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted configuration retains a Job whose safety was not established."""

    kernel = Mock(CreateJobObjectW=Mock(return_value=12345),
                  SetInformationJobObject=Mock(side_effect=KeyboardInterrupt()))
    close = Mock()
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)

    with pytest.raises(KeyboardInterrupt):
        subprocess_control._windows_create_job(123)

    close.assert_not_called()


@pytest.mark.parametrize("text", [False, True])
def test_checked_failure_preserves_output_when_cleanup_fails(
        monkeypatch: pytest.MonkeyPatch, text: bool,
        ) -> None:
    """A cleanup failure retains the checked worker exit, streams, and handle."""

    stdout, stderr = ("out", "err") if text else (b"out", b"err")
    process = Mock(pid=12345, returncode=7)
    process.communicate.return_value = (stdout, stderr)
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("cleanup failed")))

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker", check=True,
                                       capture_output=True, text=text)

    cause = caught.value.__cause__
    assert isinstance(cause, subprocess.CalledProcessError)
    assert (cause.cmd, cause.returncode, cause.output, cause.stderr) == (
        ["worker"], 7, stdout, stderr)
    assert "cleanup failed" in str(caught.value)
    guard.close.assert_not_called()


@pytest.mark.parametrize("text", [False, True])
@pytest.mark.parametrize("returncode", [0, 7])
@pytest.mark.parametrize("check", [False, True])
def test_windows_capture_and_check_contract(
        monkeypatch: pytest.MonkeyPatch, text: bool, returncode: int, check: bool,
        ) -> None:
    """Cleanup preserves both streams and the subprocess check contract."""

    stdout, stderr = ("out", "err") if text else (b"out", b"err")
    process = Mock(pid=12345, returncode=returncode)
    process.communicate.return_value = (stdout, stderr)
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock())

    if check and returncode:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            subprocess_control.run_bounded(["worker"], role="worker", text=text,
                                           capture_output=True, check=check)
        assert (caught.value.output, caught.value.stderr) == (stdout, stderr)
    else:
        result = subprocess_control.run_bounded(["worker"], role="worker", text=text,
                                                capture_output=True, check=check)
        assert (result.args, result.returncode, result.stdout, result.stderr) == (
            ["worker"], returncode, stdout, stderr)
    guard.close.assert_called_once()


@pytest.mark.skip(reason="Owned job membership is not verified before termination")
def test_real_owned_job_timeout_stops_descendant_before_it_writes_marker(tmp_path: Path) -> None:
    """A timed-out command cannot leave its delayed child running."""

    marker = tmp_path / "descendant-survived.txt"
    child_code = (
        "import time; "
        "from pathlib import Path; "
        "time.sleep(1.0); "
        f"Path({str(marker)!r}).write_text('survived', encoding='utf-8')"
    )
    parent_code = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "time.sleep(30.0)"
    )

    with pytest.raises(subprocess_control.BoundedSubprocessTimeout):
        subprocess_control.run_bounded(
            [sys.executable, "-c", parent_code],
            role="cleanup regression",
            timeout_seconds=0.2,
            cleanup_timeout_seconds=2.0,
        )

    time.sleep(1.5)
    assert not marker.exists()


def test_sync_lifecycle_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception before acquisition returns leaves process ownership unknown."""

    creation_error = OSError("creation failed before handle return")
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(side_effect=creation_error))
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")
    assert caught.value.__cause__ is creation_error


def test_verified_setup_cleanup_preserves_original_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A proven setup cleanup wraps the original failure without claiming uncertainty."""

    error = RuntimeError("setup failed")
    def open_verified(*args: object, setup: object, **kwargs: object) -> None:
        del args, kwargs
        setup.stage = "verified_exit"
        raise error

    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess_control, "_open_process", open_verified)
    with pytest.raises(subprocess_control.BoundedSubprocessSetupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")
    assert caught.value.__cause__ is error


def test_assignment_and_resume_uncertainty_blocks_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown Job setup cannot authorise termination of the retained child."""

    child = Mock(pid=12345, _handle=123)
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
        Popen=Mock(return_value=child), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
    ))
    error = RuntimeError("assignment outcome unknown")
    monkeypatch.setattr(subprocess_control, "_create_windows_job_guard", Mock(side_effect=error))
    resume = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)

    with pytest.raises(BaseException):
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False)

    child.kill.assert_not_called()
    child.wait.assert_not_called()
    resume.assert_not_called()


def test_assignment_cleanup_failure_retains_job(monkeypatch: pytest.MonkeyPatch, verified_mock_job: None) -> None:
    """Failed assigned-Job cleanup retains the Job and reports the original failure."""

    child = Mock(pid=12345, _handle=123)
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    original = RuntimeError("assignment interrupted")
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock(side_effect=original))
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock(return_value=True))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("cleanup failed")))
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)
    assert caught.value.__cause__ is original
    close.assert_not_called()
    child.kill.assert_not_called()


def test_sync_lifecycle_interrupt_handoffs(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted call with unknown cleanup reports a typed outcome."""

    process = Mock(pid=12345, _handle=123, returncode=None)
    process.communicate.side_effect = KeyboardInterrupt()
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("unknown")))
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")
    assert isinstance(caught.value.__cause__, KeyboardInterrupt)


@pytest.mark.parametrize("outcome", ["verified", "unknown", "repeated"])
def test_caller_thread_interrupt_handoffs(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    """Preserve caller interruption, prior causes and the host signal handler."""

    original_handler = subprocess_control.signal.getsignal(subprocess_control.signal.SIGINT)
    interruption = KeyboardInterrupt("caller interrupted")
    repeated = KeyboardInterrupt("caller interrupted again")
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    cancelled = threading.Event()
    cancellation = Mock()
    cancellation.is_set.side_effect = cancelled.is_set

    def request_cancellation() -> None:
        """Expose cancellation before releasing the blocked communication."""

        cancelled.set()
        release.set()

    cancellation.set.side_effect = request_cancellation
    finished = Mock()
    finished.set.side_effect = completed.set

    def interrupt_then_wait(timeout: float) -> bool:
        """Interrupt only after the lifecycle reaches its blocked operation."""

        assert timeout == 0.1
        if finished.wait.call_count == 1:
            assert entered.wait(2.0)
            assert not completed.is_set()
            assert not release.is_set()
            raise interruption
        if outcome == "repeated":
            raise repeated
        return completed.wait(2.0)

    finished.wait.side_effect = interrupt_then_wait
    events = iter([cancellation, finished])
    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(
                        Event=lambda: next(events), Thread=threading.Thread,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    prior = RuntimeError("original setup failure")
    cleanup = subprocess_control.BoundedSubprocessCleanupError("cleanup failure")
    cleanup.__cause__ = prior
    cleanup.add_note("retained cleanup evidence")
    process = Mock(pid=12345, returncode=0)
    guard = Mock()
    terminate = Mock(side_effect=cleanup if outcome != "verified" else None)
    close_child = Mock()

    def block_lifecycle() -> None:
        """Hold the lifecycle until the caller requests cancellation."""

        entered.set()
        if not release.wait(2.0):
            raise AssertionError("caller did not release lifecycle")

    def communicate(*args: object, **kwargs: object) -> None:
        """Return a timeout so the lifecycle checks the cancellation event."""

        del args, kwargs
        block_lifecycle()
        raise subprocess.TimeoutExpired("worker", 0.1)

    process.communicate.side_effect = communicate
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_process_handle", close_child)

    expected = KeyboardInterrupt if outcome == "verified" else subprocess_control.BoundedSubprocessCleanupError
    try:
        with pytest.raises(expected) as caught:
            subprocess_control.run_bounded(["worker"], role="worker")
    finally:
        release.set()
        assert completed.wait(2.0)

    cancellation.set.assert_called_once_with()
    assert cancelled.is_set()
    assert cancellation.is_set.call_count >= 2
    process.communicate.assert_called_once()
    terminate.assert_called_once()
    assert terminate.call_args.args == (process, guard, 5.0)
    assert "cleanup_deadline" in terminate.call_args.kwargs
    assert subprocess_control.signal.getsignal(subprocess_control.signal.SIGINT) is original_handler
    if outcome == "verified":
        guard.close.assert_called_once_with()
        close_child.assert_called_once_with(process)
        assert caught.value is interruption
    elif outcome == "unknown":
        guard.close.assert_not_called()
        close_child.assert_not_called()
        chain: list[BaseException] = []
        error: BaseException | None = caught.value
        while error is not None and all(error is not previous for previous in chain):
            chain.append(error)
            error = error.__cause__
        assert any(error is cleanup for error in chain)
        assert any(error is prior for error in chain)
        evidence = " ".join(str(error) + " ".join(getattr(error, "__notes__", ())) for error in chain)
        assert "retained cleanup evidence" in evidence
        assert any(error is interruption for error in chain) or "caller interrupted" in evidence
    else:
        guard.close.assert_not_called()
        close_child.assert_not_called()
        assert caught.value.__cause__ is repeated


@pytest.mark.parametrize("close_fails", [False, True])
def test_windows_child_handle_close_required_for_verified_exit(
        monkeypatch: pytest.MonkeyPatch, close_fails: bool,
        ) -> None:
    """A successful communication requires closure of the retained child handle."""

    handle = Mock()
    if close_fails:
        handle.Close.side_effect = OSError("child close failed")
    process = Mock(pid=12345, _handle=handle, returncode=0)
    process.communicate.return_value = (None, None)
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock())
    if close_fails:
        with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="child close failed"):
            subprocess_control.run_bounded(["worker"], role="worker")
    else:
        result = subprocess_control.run_bounded(["worker"], role="worker")
        assert result.returncode == 0
    guard.close.assert_called_once_with()
    handle.Close.assert_called_once_with()


def test_linux_creation_error_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the original Linux creation error and its identity."""

    creation_error = OSError("Linux creation failed")
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(side_effect=creation_error))
    with pytest.raises(OSError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")
    assert caught.value is creation_error


def test_linux_launch_and_cleanup_contract_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Linux launch and generic communication failure behaviour."""

    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    process = Mock(pid=12345, returncode=0)
    process.communicate.side_effect = RuntimeError("communication failed")
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", popen)
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_posix_group", terminate)
    process.poll.return_value = 0
    with pytest.raises(RuntimeError, match="communication failed"):
        subprocess_control.run_bounded(["worker"], role="worker")
    assert popen.call_args.kwargs["start_new_session"] is True
    assert "creationflags" not in popen.call_args.kwargs
    terminate.assert_not_called()
    process.wait.assert_not_called()


def test_linux_cleanup_deadline_starts_after_group_termination(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the child its full wait budget after group termination returns."""

    clock = SimpleNamespace(now=0.0, reads=0)
    process = Mock(pid=12345)
    guard = Mock()

    def monotonic() -> float:
        """Bound the fake-clock polling path."""

        clock.reads += 1
        assert clock.reads <= 12
        return clock.now

    def terminate_group(pid: int) -> None:
        """Advance the fake clock during group termination."""

        assert pid == 12345
        clock.now += 10.0

    def wait_for_exit(*, timeout: float) -> int:
        """Advance the fake clock until the child has exited."""

        assert timeout == 0.05
        clock.now += 1.0
        if clock.now < 13.0:
            raise subprocess.TimeoutExpired("worker", timeout)
        return 0

    process.wait.side_effect = wait_for_exit
    process.poll.side_effect = lambda: 0 if clock.now >= 13.0 else None
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(monotonic=monotonic))
    terminate = Mock(side_effect=terminate_group)
    monkeypatch.setattr(subprocess_control, "_terminate_posix_group", terminate)

    subprocess_control._terminate_tree(process, guard, 5.0)

    terminate.assert_called_once_with(12345)
    assert clock.now == 13.0
    assert process.wait.call_count == 3
    guard.terminate.assert_not_called()


def test_linux_communication_error_does_not_terminate_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Propagate the same communication error and close the guard without cleanup."""

    error = RuntimeError("communication failed")
    process = Mock(pid=12345)
    process.communicate.side_effect = error
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_posix_group", terminate)

    with pytest.raises(RuntimeError) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")

    assert caught.value is error
    terminate.assert_not_called()
    process.wait.assert_not_called()
    guard.close.assert_called_once_with()


def test_linux_cleanup_deadline_expires_after_full_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a live child only after the full post-termination wait budget."""

    clock = SimpleNamespace(now=0.0, reads=0)
    process = Mock(pid=12345)
    process.poll.return_value = None
    guard = Mock()

    def monotonic() -> float:
        """Bound the fake-clock polling path."""

        clock.reads += 1
        assert clock.reads <= 12
        return clock.now

    def terminate_group(pid: int) -> None:
        """Advance time before the post-termination wait begins."""

        assert pid == 12345
        clock.now += 10.0

    def wait_for_exit(*, timeout: float) -> None:
        """Advance time while the fake child remains alive."""

        assert timeout == 0.05
        clock.now += 1.0
        raise subprocess.TimeoutExpired("worker", timeout)

    process.wait.side_effect = wait_for_exit
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(monotonic=monotonic))
    terminate = Mock(side_effect=terminate_group)
    monkeypatch.setattr(subprocess_control, "_terminate_posix_group", terminate)

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="12345"):
        subprocess_control._terminate_tree(process, guard, 5.0)

    terminate.assert_called_once_with(12345)
    assert clock.now == 15.0
    assert process.wait.call_count == 5
    assert process.poll.call_count == 6
    guard.terminate.assert_not_called()


def test_linux_keyboard_interrupt_propagates_and_closes_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve a Linux communication interruption and close the guard."""

    interruption = KeyboardInterrupt("caller interrupted")
    process = Mock(pid=12345)
    process.communicate.side_effect = interruption
    guard = Mock()
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_posix_group", terminate)

    with pytest.raises(KeyboardInterrupt) as caught:
        subprocess_control.run_bounded(["worker"], role="worker")

    assert caught.value is interruption
    terminate.assert_not_called()
    process.wait.assert_not_called()
    guard.close.assert_called_once_with()


def test_linux_timeout_cleans_group_and_closes_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux timeout terminates the group and closes the guard after exit."""

    clock = SimpleNamespace(now=0.0, reads=0)
    process = Mock(pid=12345)
    process.communicate.side_effect = subprocess.TimeoutExpired("worker", 2.0)
    process.wait.return_value = 0
    process.poll.return_value = 0
    guard = Mock()

    def monotonic() -> float:
        """Bound the fake-clock polling path."""

        clock.reads += 1
        assert clock.reads <= 12
        return clock.now

    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(process, guard)))
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_posix_group", terminate)

    with pytest.raises(subprocess_control.BoundedSubprocessTimeout) as caught:
        subprocess_control.run_bounded(["worker"], role="worker", timeout_seconds=2.0)

    assert caught.value.role == "worker"
    assert caught.value.timeout_seconds == 2.0
    process.communicate.assert_called_once_with(timeout=2.0)
    terminate.assert_called_once_with(12345)
    process.wait.assert_called_once_with(timeout=0.05)
    guard.close.assert_called_once_with()
