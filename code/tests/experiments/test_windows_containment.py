"""In-process checks for Windows worker containment."""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from experiments import subprocess_control


@pytest.fixture(autouse=True)
def forbid_real_process_operations(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block operating system process operations in every selected mock test."""

    if request.node.name == "test_real_owned_child_and_descendant":
        return
    forbidden = Mock(side_effect=AssertionError("Unexpected process or Windows API"))
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess_control.os, "kill", forbidden)
    monkeypatch.setattr(subprocess_control.os, "killpg", forbidden, raising=False)
    monkeypatch.setattr(ctypes, "WinDLL", forbidden, raising=False)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job layouts")
def test_new_job_has_no_automatic_kill_or_breakaway(monkeypatch: pytest.MonkeyPatch) -> None:
    """A private Job must not kill members on close or permit breakaway."""

    flags: list[int] = []

    def record_limits(handle: object, kind: int, pointer: object, size: int) -> int:
        """Record Job limit flags passed to the fake Windows API."""

        limits = ctypes.cast(
                            pointer,
                            ctypes.POINTER(subprocess_control._JOBOBJECT_EXTENDED_LIMIT_INFORMATION),
                            ).contents
        flags.append(limits.BasicLimitInformation.LimitFlags)
        return 1

    kernel = Mock(CreateJobObjectW=Mock(return_value=456),
                  SetInformationJobObject=Mock(side_effect=record_limits))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock())
    monkeypatch.setattr(subprocess_control.os, "kill", Mock())
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(), raising=False)

    assert subprocess_control._windows_create_job(12345) == 456
    kernel.CreateJobObjectW.assert_called_once_with(None, None)
    assert flags == [0]


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job layouts")
@pytest.mark.parametrize("controller_member,incomplete", [(True, False), (False, True)])
def test_uncertain_job_membership_blocks_termination(
        monkeypatch: pytest.MonkeyPatch, controller_member: bool, incomplete: bool,
        ) -> None:
    """Never terminate a Job containing the controller or with an incomplete list."""

    def is_process_in_job(process: object, job: object, result: object) -> int:
        """Return fake controller membership."""

        ctypes.cast(result, ctypes.POINTER(wintypes.BOOL)).contents.value = controller_member
        return 1

    def query_job(job: object, kind: int, result: object, size: int, returned: object) -> int:
        """Return fake Job membership counts."""

        counts = ctypes.cast(result, ctypes.POINTER(wintypes.DWORD))
        counts[0] = 2 if incomplete else 1
        counts[1] = 1
        return 1

    kernel = Mock(GetCurrentProcess=Mock(return_value=-1),
                  IsProcessInJob=Mock(side_effect=is_process_in_job),
                  QueryInformationJobObject=Mock(side_effect=query_job))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock())
    monkeypatch.setattr(subprocess_control.os, "kill", Mock())
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    guard = subprocess_control._WindowsJobGuard(456, 12345, 123, True)

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        guard.terminate()

    terminate.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job setup")
def test_failed_new_job_verification_cleans_unassigned_suspended_child(
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A failure before assignment retains the separately owned child cleanup."""

    child = Mock(pid=12345, _handle=123)
    popen = Mock(return_value=child)
    failure = subprocess_control.BoundedSubprocessCleanupError("Job verification failed")
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", popen)
    monkeypatch.setattr(ctypes, "WinDLL", Mock(side_effect=AssertionError("Unexpected Windows API")))
    monkeypatch.setattr(subprocess_control.os, "kill", Mock())
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock(side_effect=failure))
    assign = Mock()
    resume = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock())

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False)

    assert caught.value is failure
    child.kill.assert_called_once_with()
    child.wait.assert_called_once()
    assign.assert_not_called()
    resume.assert_not_called()
    close.assert_not_called()
    assert any("Job handle retained" in note for note in failure.__notes__)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job layouts")
@pytest.mark.parametrize("failure", [None, "membership", "query", "termination"])
def test_termination_requires_successful_windows_checks(
        monkeypatch: pytest.MonkeyPatch, failure: str | None,
        ) -> None:
    """Only a complete query and excluded controller allow owned Job termination."""

    def is_process_in_job(process: object, job: object, result: object) -> int:
        """Report controller exclusion or a fake membership failure."""

        ctypes.cast(result, ctypes.POINTER(wintypes.BOOL)).contents.value = 0
        return int(failure != "membership")

    def query_job(job: object, kind: int, result: object, size: int, returned: object) -> int:
        """Return a complete fake nested membership list or a query failure."""

        counts = ctypes.cast(result, ctypes.POINTER(wintypes.DWORD))
        counts[0] = 1
        counts[1] = 1
        ids = ctypes.cast(ctypes.addressof(counts.contents) + 8, ctypes.POINTER(ctypes.c_size_t))
        ids[0] = 12345
        return int(failure != "query")

    kernel = Mock(GetCurrentProcess=Mock(return_value=-1),
                  GetProcessId=Mock(side_effect=[999, 12345]), WaitForSingleObject=Mock(return_value=258),
                  IsProcessInJob=Mock(side_effect=is_process_in_job),
                  QueryInformationJobObject=Mock(side_effect=query_job))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock())
    monkeypatch.setattr(subprocess_control.os, "kill", Mock())
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_error", Mock(
                        return_value=subprocess_control.BoundedSubprocessCleanupError("Windows query failed"),
                        ))
    termination = Mock(side_effect=RuntimeError("termination failed") if failure == "termination" else None)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", termination)
    guard = subprocess_control._WindowsJobGuard(456, 12345, 123, True)

    if failure is None:
        guard.terminate()
        termination.assert_called_once_with(456, 12345)
    else:
        with pytest.raises(RuntimeError):
            guard.terminate()
        if failure == "termination":
            termination.assert_called_once_with(456, 12345)
        else:
            termination.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job setup")
@pytest.mark.parametrize("failure", [RuntimeError("nested assignment failed"), KeyboardInterrupt()])
def test_unassigned_child_is_cleaned_after_assignment_failure(
        monkeypatch: pytest.MonkeyPatch, failure: BaseException,
        ) -> None:
    """Keep an assignment failure primary and stop only the retained child."""

    child = Mock(pid=12345, _handle=123)
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(subprocess_control, "_windows_create_job", Mock(return_value=456))
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", Mock(side_effect=failure))
    membership = Mock(return_value=False)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", membership)
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "verify", Mock())
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", Mock(return_value=0))
    close = Mock()
    resume = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)

    with pytest.raises(type(failure)) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assert caught.value is failure
    membership.assert_called_once_with(456, 123, 12345)
    child.kill.assert_called_once_with()
    child.wait.assert_called_once()
    close.assert_called_once_with(456)
    resume.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job setup")
def test_resume_interruption_cleans_owned_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve interruption while the retained guard cleans the assigned child."""

    child = Mock(pid=12345, _handle=123)
    guard = Mock()
    failure = KeyboardInterrupt()
    monkeypatch.setattr(subprocess_control.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(subprocess_control, "_create_windows_job_guard", Mock(return_value=guard))
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", Mock(side_effect=failure))
    cleanup = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_tree", cleanup)

    with pytest.raises(KeyboardInterrupt) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assert caught.value is failure
    cleanup.assert_called_once_with(child, guard, 5.0)
    guard.close.assert_called_once_with()
    child.kill.assert_not_called()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job cleanup")
def test_surviving_descendant_prevents_verified_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child exit does not establish that descendants exited."""

    child = Mock(pid=12345)
    guard = Mock()
    guard.active_processes.return_value = 1
    monkeypatch.setattr(subprocess_control.time, "monotonic", Mock(side_effect=[0.0, 0.0, 0.0, 0.0, 2.0]))
    monkeypatch.setattr(subprocess_control.time, "sleep", Mock())

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="deadline expired"):
        subprocess_control._terminate_tree(child, guard, 1.0)

    guard.terminate.assert_called_once_with()
    child.wait.assert_called_once()
    guard.active_processes.assert_called_once_with()


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job layouts")
def test_nested_membership_query_uses_complete_process_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Query the full nested Job list before terminating the owned Job."""

    def query_job(job: object, kind: int, result: object, size: int, returned: object) -> int:
        """Return two fake member IDs through the requested Job list."""

        assert kind == 3
        counts = ctypes.cast(result, ctypes.POINTER(wintypes.DWORD))
        counts[0] = 2
        counts[1] = 2
        ids = ctypes.cast(ctypes.addressof(counts.contents) + 8, ctypes.POINTER(ctypes.c_size_t))
        ids[0], ids[1] = 12345, 12346
        return 1

    kernel = Mock(GetCurrentProcess=Mock(return_value=-1),
                  GetProcessId=Mock(side_effect=lambda handle: 12345 if handle.value == 123 else 999),
                  WaitForSingleObject=Mock(return_value=258),
                  IsProcessInJob=Mock(return_value=1),
                  QueryInformationJobObject=Mock(side_effect=query_job))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)

    assert subprocess_control._windows_verify_termination_safety(456, 12345, 123) == (12345, 12346)
    subprocess_control._WindowsJobGuard(456, 12345, 123, True).terminate()

    assert kernel.QueryInformationJobObject.call_count == 2
    terminate.assert_called_once_with(456, 12345)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job layouts")
@pytest.mark.parametrize("members,child_state,allowed", [
    ([12345, 12346], 258, True),
    ([12346], 258, False),
    ([12345, 999], 258, False),
    ([12346], 0, True),
    ([12345], 0xFFFFFFFF, False),
])
def test_job_list_checks_retained_process_identities(
        monkeypatch: pytest.MonkeyPatch, members: list[int], child_state: int, allowed: bool,
        ) -> None:
    """Require a live child and exclude the retained controller from the Job list."""

    def query_job(job: object, kind: int, result: object, size: int, returned: object) -> int:
        """Return fake Job members."""

        counts = ctypes.cast(result, ctypes.POINTER(wintypes.DWORD))
        counts[0] = len(members)
        counts[1] = len(members)
        ids = ctypes.cast(ctypes.addressof(counts.contents) + 8, ctypes.POINTER(ctypes.c_size_t))
        for index, member in enumerate(members):
            ids[index] = member
        return 1

    def process_id(handle: object) -> int:
        """Identify only fake retained process handles."""

        return 12345 if handle.value == 123 else 999

    kernel = Mock(GetCurrentProcess=Mock(return_value=-1), GetProcessId=Mock(side_effect=process_id),
                  WaitForSingleObject=Mock(return_value=child_state),
                  IsProcessInJob=Mock(return_value=1), QueryInformationJobObject=Mock(side_effect=query_job))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel))
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_error", Mock(
                        return_value=subprocess_control.BoundedSubprocessCleanupError("Windows query failed"),
                        ))
    terminate = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    guard = subprocess_control._WindowsJobGuard(456, 12345, 123, True)

    if allowed:
        guard.terminate()
        terminate.assert_called_once_with(456, 12345)
    else:
        with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
            guard.terminate()
        terminate.assert_not_called()


def test_real_test_cleanup_preserves_primary_and_reports_unverified_exit(
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Cleanup uncertainty never replaces the original test failure."""

    child = Mock(pid=12345)
    child.poll.return_value = None
    guard = Mock()
    guard.active_processes.return_value = 1
    kernel = Mock(WaitForSingleObject=Mock(return_value=258), CloseHandle=Mock(return_value=1))
    failure = AssertionError("original failure")
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("termination failed")))

    result = _finish_owned_test(child, guard, kernel, 789, None, False, failure)

    assert result is failure
    assert any("termination failed" in note for note in failure.__notes__)
    assert any("child exit" in note for note in failure.__notes__)
    assert any("descendant exit" in note for note in failure.__notes__)
    assert any("Job is not empty" in note for note in failure.__notes__)
    guard.close.assert_not_called()
    kernel.CloseHandle.assert_called_once_with(789)


def test_real_test_cleanup_closes_only_verified_handles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verified exits and safe handles permit closure without replacing a prior error."""

    child = Mock(pid=12345)
    child.poll.return_value = 0
    guard = Mock()
    guard.active_processes.return_value = 0
    kernel = Mock(WaitForSingleObject=Mock(return_value=0), CloseHandle=Mock(return_value=1))
    failure = AssertionError("original failure")
    termination = Mock()
    verify = Mock()
    monkeypatch.setattr(subprocess_control, "_terminate_tree", termination)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", verify)

    assert _finish_owned_test(child, guard, kernel, 789, 456, True, failure) is failure

    termination.assert_called_once_with(child, guard, 5.0)
    guard.close.assert_called_once_with()
    verify.assert_called_once_with(456, 12345)
    assert kernel.CloseHandle.call_args_list == [((456,),), ((789,),)]
    assert not hasattr(failure, "__notes__")


def _finish_owned_test(
        child: Any, guard: Any, kernel: Any, descendant_handle: Any,
        nested_handle: Any, nested_safe: bool, primary: BaseException | None,
        ) -> BaseException | None:
    """Check each owned exit and handle closure without masking a prior failure."""

    errors: list[BaseException] = []
    try:
        subprocess_control._terminate_tree(child, guard, 5.0)
    except BaseException as error:
        errors.append(error)

    child_exited = False
    descendant_exited = False
    job_empty = False
    try:
        child_exited = child.poll() is not None
        if not child_exited:
            raise RuntimeError("Owned child exit is unverified")
    except BaseException as error:
        errors.append(error)
    try:
        descendant_exited = bool(descendant_handle) and kernel.WaitForSingleObject(descendant_handle, 5000) == 0
        if not descendant_exited:
            raise RuntimeError("Owned descendant exit is unverified")
    except BaseException as error:
        errors.append(error)
    try:
        job_empty = guard.active_processes() == 0
        if not job_empty:
            raise RuntimeError("Owned Job is not empty")
    except BaseException as error:
        errors.append(error)

    if child_exited and descendant_exited and job_empty:
        try:
            guard.close()
        except BaseException as error:
            errors.append(RuntimeError(f"Owned Job handle close failed: {error}"))
    else:
        errors.append(RuntimeError("Owned Job handle retained because cleanup is unverified"))
    if nested_handle:
        try:
            if not nested_safe:
                raise RuntimeError("Nested Job handle retained because safety is unverified")
            subprocess_control._windows_verify_job_safety(nested_handle, child.pid)
            if not kernel.CloseHandle(nested_handle):
                raise RuntimeError("Nested Job handle close failed")
        except BaseException as error:
            errors.append(error)
    if descendant_handle:
        try:
            if not kernel.CloseHandle(descendant_handle):
                raise RuntimeError("Descendant handle close failed")
        except BaseException as error:
            errors.append(error)

    for error in errors:
        if primary is None:
            primary = error
        else:
            subprocess_control._merge_exception_notes(primary, error, f"Cleanup failed: {error}")
    return primary


@pytest.mark.skip(reason="Independent safety audit required before this test can run")
@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows Job containment")
def test_real_owned_child_and_descendant(tmp_path: Path) -> None:
    """Check an owned child and its descendant exit through the private Job."""

    ready = tmp_path / "descendant-pid.txt"
    code = (
        "import ctypes, pathlib, subprocess, sys, time\n"
        "from ctypes import wintypes\n"
        "k = ctypes.WinDLL('kernel32', use_last_error=True)\n"
        "k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]\n"
        "k.CreateJobObjectW.restype = wintypes.HANDLE\n"
        "k.GetCurrentProcess.restype = wintypes.HANDLE\n"
        "k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]\n"
        "k.AssignProcessToJobObject.restype = wintypes.BOOL\n"
        "nested = k.CreateJobObjectW(None, None)\n"
        "if not nested or not k.AssignProcessToJobObject(nested, k.GetCurrentProcess()):\n"
        "    payload = 'BLOCKED:' + str(ctypes.get_last_error())\n"
        "else:\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "    payload = str(child.pid) + ',' + str(nested)\n"
        "ready = pathlib.Path(sys.argv[1])\n"
        "pending = ready.with_suffix('.tmp')\n"
        "pending.write_text(payload, encoding='ascii')\n"
        "pending.replace(ready)\n"
        "time.sleep(60)\n"
    )
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessId.argtypes = [wintypes.HANDLE]
    kernel.GetProcessId.restype = wintypes.DWORD
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.DuplicateHandle.argtypes = [wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE,
                                       ctypes.POINTER(wintypes.HANDLE), wintypes.DWORD,
                                       wintypes.BOOL, wintypes.DWORD]
    kernel.DuplicateHandle.restype = wintypes.BOOL
    child, guard = subprocess_control._open_process(
        [sys.executable, "-c", code, str(ready)],
        cwd=None, env=None, capture_output=False, text=False,
    )
    descendant_handle = None
    nested_handle = None
    nested_safe = False
    primary: BaseException | None = None
    try:
        deadline = time.monotonic() + 10.0
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.is_file(), "Owned child did not report its descendant"
        payload = ready.read_text(encoding="ascii")
        if payload.startswith("BLOCKED:"):
            raise RuntimeError(f"Nested Job setup blocked by host: {payload}")
        descendant_text, nested_text = payload.split(",")
        descendant_id = int(descendant_text)
        source_nested_handle = int(nested_text)
        duplicate = wintypes.HANDLE()
        if not kernel.DuplicateHandle(int(child._handle), source_nested_handle, kernel.GetCurrentProcess(),
                                      ctypes.byref(duplicate), 0, False, 2):
            raise RuntimeError("Nested Job handle duplication failed")
        nested_handle = duplicate.value
        subprocess_control._windows_verify_job_safety(nested_handle, child.pid)
        nested_safe = True
        descendant_handle = kernel.OpenProcess(0x00101000, False, descendant_id)
        assert descendant_handle, "Could not retain the descendant handle"
        assert kernel.GetProcessId(descendant_handle) == descendant_id
        assert subprocess_control._windows_process_in_job(guard.job_handle, int(child._handle), child.pid)
        assert subprocess_control._windows_process_in_job(guard.job_handle, descendant_handle, child.pid)
        assert subprocess_control._windows_process_in_job(nested_handle, int(child._handle), child.pid)
        assert subprocess_control._windows_process_in_job(nested_handle, descendant_handle, child.pid)
        assert not subprocess_control._windows_process_in_job(nested_handle, kernel.GetCurrentProcess(), child.pid)
        guard.verify()
        members = subprocess_control._windows_verify_termination_safety(
            guard.job_handle, child.pid, int(child._handle),
        )
        assert child.pid in members and descendant_id in members
    except BaseException as error:
        primary = error
    finally:
        primary = _finish_owned_test(child, guard, kernel, descendant_handle, nested_handle, nested_safe, primary)
    if primary is not None:
        raise primary


def test_sync_lifecycle_job_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unverified Job cleanup never becomes a successful worker result."""

    child = Mock(pid=12345, _handle=123, returncode=0)
    child.communicate.return_value = (None, None)
    guard = Mock()
    monkeypatch.setattr(subprocess_control.sys, "platform", "win32")
    monkeypatch.setattr(subprocess_control, "_open_process", Mock(return_value=(child, guard)))
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock(side_effect=RuntimeError("members remain")))
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        subprocess_control.run_bounded(["worker"], role="worker")
