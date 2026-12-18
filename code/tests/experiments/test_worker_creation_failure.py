"""Exercise failed Windows Job creation without starting a process."""

from __future__ import annotations

import ctypes
import gc
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments import subprocess_control


@pytest.mark.parametrize("failure", ["create_verified", "create_wait_failure", "configuration"])
def test_windows_unknown_setup_retains_process_and_job_after_thread_exit(
        monkeypatch: pytest.MonkeyPatch, failure: str,
        ) -> None:
    """Keep ownership after the lifecycle and its exception have both gone away."""

    child_refs: list[weakref.ReferenceType[object]] = []
    threads: list[threading.Thread] = []
    child_handle = _Handle(123)
    calls: list[str] = []

    def fake_popen(*args: object, **kwargs: object) -> Mock:
        """Return a fake child without retaining it in the factory."""

        del args, kwargs
        child = Mock(pid=12345, _handle=child_handle)
        child.kill.side_effect = lambda: calls.append("child_terminate")
        if failure == "create_wait_failure":
            child.wait.side_effect = OSError("child wait failed")
        child_refs.append(weakref.ref(child))
        return child

    def make_thread(*, target: object, daemon: bool) -> threading.Thread:
        """Capture the lifecycle thread so the test can join it."""

        thread = threading.Thread(target=target, daemon=daemon)
        threads.append(thread)
        return thread

    kernel = Mock(CreateJobObjectW=Mock(return_value=456 if failure == "configuration" else 0),
                  SetInformationJobObject=Mock(return_value=0),
                  GetProcessId=Mock(return_value=12345), GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=threading.Event, Thread=make_thread))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=fake_popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=987654), raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)
    job_close = Mock(side_effect=lambda _handle: calls.append("job_close"))
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", job_close)

    def invoke() -> None:
        """Check the original API evidence without retaining the exception."""

        try:
            subprocess_control.run_bounded(["worker"], role="test")
        except Exception as error:
            chain: list[BaseException] = []
            current: BaseException | None = error
            while current is not None and all(current is not item for item in chain):
                chain.append(current)
                current = current.__cause__
            assert any(getattr(item, "winerror", None) == 987654 for item in chain)
            if failure == "create_verified":
                assert isinstance(error, subprocess_control.BoundedSubprocessSetupError)
            else:
                assert isinstance(error, subprocess_control.BoundedSubprocessCleanupError)
        else:
            pytest.fail("expected setup failure")

    try:
        invoke()
    finally:
        for thread in threads:
            thread.join(timeout=1)
        assert all(not thread.is_alive() for thread in threads)
    assert len(threads) == 1
    gc.collect()
    assert len(child_refs) == 1
    if failure == "create_verified":
        assert child_refs[0]() is None
        child_handle.Close.assert_called_once_with()
    else:
        assert child_refs[0]() is not None
        if failure == "create_wait_failure":
            child_handle.Close.assert_not_called()
        else:
            child_handle.Close.assert_called_once_with()
            job_close.assert_not_called()
    assert calls.count("child_terminate") == 1


@pytest.mark.parametrize("failure", [
                        "new_job_verification", "assignment_unassigned", "assignment_assigned",
                        "assignment_unknown", "resume", "job_close", "child_close", "controller_in_job",
                        ])
def test_windows_setup_failures_preserve_owner_and_close_progress(
        monkeypatch: pytest.MonkeyPatch, failure: str,
        ) -> None:
    """Exercise acquired-Job failures after the lifecycle thread exits."""

    threads: list[threading.Thread] = []
    children: list[weakref.ReferenceType[object]] = []
    errors: list[BaseException] = []
    calls: list[str] = []
    job_members = [12345] if failure in {"assignment_assigned", "resume"} else []
    handle = _Handle(123)
    handle.Close.side_effect = lambda: calls.append("child_close")
    if failure == "child_close":
        def fail_child_close() -> None:
            calls.append("child_close")
            raise OSError("child close failed")

        handle.Close.side_effect = fail_child_close

    def fake_popen(*args: object, **kwargs: object) -> Mock:
        """Create a child without keeping an external strong reference."""

        del args, kwargs
        child = Mock(pid=12345, _handle=handle)
        child.kill.side_effect = lambda: calls.append("child_terminate")
        def wait(**_kwargs: object) -> int:
            calls.append("child_wait")
            if "job_terminate" in calls:
                job_members.clear()
            return 0

        child.wait.side_effect = wait
        children.append(weakref.ref(child))
        return child

    def make_thread(*, target: object, daemon: bool) -> threading.Thread:
        """Record the lifecycle thread for an explicit finite join."""

        thread = threading.Thread(target=target, daemon=daemon)
        threads.append(thread)
        return thread

    def fail_at(label: str) -> None:
        """Create and retain the exact primary error until it is checked."""

        error = RuntimeError(label)
        errors.append(error)
        raise error

    def verify_new(*_args: object) -> None:
        if failure == "new_job_verification":
            fail_at("new Job verification failed")

    def assign(*_args: object) -> None:
        if failure.startswith("assignment") or failure in {"job_close", "child_close", "controller_in_job"}:
            fail_at("assignment failed")

    def membership(_job: int, process_handle: object, _pid: int) -> bool:
        if int(process_handle) == 9999:
            calls.append("controller_check")
            return failure == "controller_in_job"
        if failure == "assignment_unknown":
            raise OSError("membership unknown")
        return failure in {"assignment_assigned", "resume"}

    def resume(*_args: object) -> None:
        if failure == "resume":
            fail_at("resume failed")

    def close_job(_handle: int) -> None:
        calls.append("job_close")
        if failure == "job_close":
            raise OSError("job close failed")

    def query(_job: object, kind: int, result: object, _size: int, _returned: object) -> int:
        """Return the complete fake Job membership list."""

        assert kind == 3
        calls.append("members_live" if job_members else "members_empty")
        counts = ctypes.cast(result, ctypes.POINTER(ctypes.c_ulong))
        counts[0] = counts[1] = len(job_members)
        ids = ctypes.cast(ctypes.addressof(counts.contents) + 8, ctypes.POINTER(ctypes.c_size_t))
        for index, member in enumerate(job_members):
            ids[index] = member
        return 1

    kernel = Mock(CreateJobObjectW=Mock(return_value=456), SetInformationJobObject=Mock(return_value=1),
                  GetCurrentProcess=Mock(return_value=9999), GetCurrentProcessId=Mock(return_value=1),
                  GetProcessId=Mock(side_effect=lambda value: 999 if value.value == 9999 else 12345),
                  QueryInformationJobObject=Mock(side_effect=query))
    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=threading.Event, Thread=make_thread))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=fake_popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", verify_new)
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", membership)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", lambda *_args: None)
    def members(*_args: object) -> tuple[int, ...]:
        calls.append("members_live" if job_members else "members_empty")
        return tuple(job_members)

    def active(_guard: object) -> int:
        calls.append("accounting_live" if job_members else "accounting_empty")
        return len(job_members)

    def terminate(*_args: object) -> None:
        calls.append("job_terminate")

    monkeypatch.setattr(subprocess_control, "_windows_verify_termination_safety", members)
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", active)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close_job)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)
    if failure == "assignment_unknown":
        clock = iter(float(value) for value in range(1000))
        monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(
                            monotonic=lambda: next(clock), sleep=lambda _value: None))

    def invoke() -> None:
        """Check primary identity and discard the complete exception chain."""

        with pytest.raises(Exception) as caught:
            subprocess_control.run_bounded(["worker"], role="test")
        chain: list[BaseException] = []
        current: BaseException | None = caught.value
        while current is not None and all(current is not item for item in chain):
            chain.append(current)
            current = current.__cause__
        assert len(errors) == 1 and any(item is errors[0] for item in chain)
        if failure in {"assignment_unassigned", "assignment_assigned", "resume"}:
            assert isinstance(caught.value, subprocess_control.BoundedSubprocessSetupError)
        else:
            assert isinstance(caught.value, subprocess_control.BoundedSubprocessCleanupError)
        for item in chain:
            item.__traceback__ = None
        errors.clear()

    try:
        invoke()
    finally:
        for thread in threads:
            thread.join(timeout=1)
        assert all(not thread.is_alive() for thread in threads)
    assert len(threads) == 1
    gc.collect()
    assert calls.count("job_close") <= 1
    assert handle.Close.call_count <= 1
    if failure in {"assignment_unassigned", "assignment_assigned", "resume"}:
        assert children[0]() is None
        assert calls.count("job_close") == 1
        handle.Close.assert_called_once_with()
        if failure in {"assignment_assigned", "resume"}:
            assert calls.index("members_live") < calls.index("job_terminate")
            assert calls.index("job_terminate") < calls.index("accounting_empty") < calls.index("job_close")
    else:
        assert children[0]() is not None
    if failure in {"new_job_verification", "assignment_unknown", "controller_in_job"}:
        assert "job_terminate" not in calls and "child_terminate" not in calls
        assert "job_close" not in calls
        handle.Close.assert_not_called()
    if failure in {"assignment_unassigned", "job_close", "child_close"}:
        assert calls.index("controller_check") < calls.index("members_empty")
        assert calls.index("members_empty") < calls.index("accounting_empty") < calls.index("job_close")
        assert calls.count("job_close") == 1
    if failure == "assignment_unassigned":
        assert calls.index("job_close") < calls.index("child_terminate") < calls.index("child_wait")
        assert calls.index("child_wait") < calls.index("child_close")
    elif failure == "job_close":
        assert "child_terminate" not in calls and "child_close" not in calls
        assert any(owner.process is children[0]() and owner.job_handle == 456
                   for owner in subprocess_control._windows_owners)
    elif failure == "child_close":
        assert calls.count("job_close") == 1
        assert calls.index("job_close") < calls.index("child_terminate") < calls.index("child_wait")
        assert calls.index("child_wait") < calls.index("child_close")
        handle.Close.assert_called_once_with()
        assert any(owner.process is children[0]() and owner.job_handle is None
                   for owner in subprocess_control._windows_owners)


class _Handle(int):
    """Provide a fake retained handle with observable closure."""

    def __new__(cls, value: int) -> "_Handle":
        handle = super().__new__(cls, value)
        handle.Close = Mock()
        return handle


def _setup_closure_proof(monkeypatch: pytest.MonkeyPatch, route: str, proof: str) -> None:
    """Exercise setup cleanup with fake Win32 queries and a joined lifecycle thread."""

    calls: list[str] = []
    member_results: list[tuple[int, ...]] = []
    accounting_results: list[int] = []
    threads: list[threading.Thread] = []
    children: list[weakref.ReferenceType[object]] = []
    errors: list[BaseException] = []
    handle = _Handle(123)
    handle.Close.side_effect = lambda: calls.append("child_close")
    state = {"member": route != "unassigned", "terminated": False, "exited": False}
    ticks = iter(value / 1000 for value in range(100000))

    def popen(*_args: object, **_kwargs: object) -> Mock:
        child = Mock(pid=12345, _handle=handle)
        child.kill.side_effect = lambda: calls.append("child_terminate")

        def wait(**_kwargs: object) -> int:
            calls.append("child_wait")
            state["exited"] = True
            if state["terminated"]:
                state["member"] = False
            return 0

        child.wait.side_effect = wait
        children.append(weakref.ref(child))
        return child

    def make_thread(*, target: object, daemon: bool) -> threading.Thread:
        thread = threading.Thread(target=target, daemon=daemon)
        threads.append(thread)
        return thread

    def fail() -> None:
        error = RuntimeError("original setup failure")
        errors.append(error)
        raise error

    def assign(*_args: object) -> None:
        if route != "resume":
            fail()

    def resume(*_args: object) -> None:
        if route == "resume":
            fail()

    def query(_job: object, kind: int, result: object, _size: int, _returned: object) -> int:
        if kind != 3:
            raise AssertionError("unexpected Job query")
        post_cleanup = route == "unassigned" or state["exited"]
        calls.append("members_post" if post_cleanup else "members_live")
        if post_cleanup and proof == "query_failure":
            return 0
        members = [12345] if state["member"] else []
        if post_cleanup and proof == "nonempty_zero":
            members = [54321]
        if post_cleanup:
            member_results.append(tuple(members))
        counts = ctypes.cast(result, ctypes.POINTER(ctypes.c_ulong))
        counts[0] = counts[1] = len(members)
        ids = ctypes.cast(ctypes.addressof(counts.contents) + 8, ctypes.POINTER(ctypes.c_size_t))
        for index, member in enumerate(members):
            ids[index] = member
        return 1

    def active(_guard: object) -> int:
        post_cleanup = route == "unassigned" or state["exited"]
        calls.append("accounting_post" if post_cleanup else "accounting_live")
        count = 1 if post_cleanup and proof == "empty_nonzero" else int(state["member"])
        if post_cleanup:
            accounting_results.append(count)
        return count

    def terminate(*_args: object) -> None:
        calls.append("job_terminate")
        state["terminated"] = True

    def membership(_job: int, process_handle: object, _pid: int) -> bool:
        return int(process_handle) == 123 and state["member"]

    kernel = Mock(CreateJobObjectW=Mock(return_value=456), SetInformationJobObject=Mock(return_value=1),
                  GetCurrentProcess=Mock(return_value=9999), GetCurrentProcessId=Mock(return_value=999),
                  GetProcessId=Mock(side_effect=lambda value: 999 if value.value == 9999 else 12345),
                  WaitForSingleObject=Mock(side_effect=lambda *_args: 0 if state["exited"] else 258),
                  QueryInformationJobObject=Mock(side_effect=query))
    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=threading.Event, Thread=make_thread))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(subprocess_control, "time", SimpleNamespace(
                        monotonic=lambda: next(ticks), sleep=lambda _value: None))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_error", lambda *_args: OSError("member query failed"))
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", lambda *_args: None)
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", membership)
    monkeypatch.setattr(subprocess_control, "_windows_verify_job_safety", lambda *_args: calls.append("safety"))
    monkeypatch.setattr(subprocess_control._WindowsJobGuard, "active_processes", active)
    monkeypatch.setattr(subprocess_control, "_windows_terminate_job", terminate)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", lambda _handle: calls.append("job_close"))
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)

    def invoke() -> None:
        with pytest.raises(Exception) as caught:
            subprocess_control.run_bounded(["worker"], role="test")
        chain: list[BaseException] = []
        current: BaseException | None = caught.value
        while current is not None and all(current is not item for item in chain):
            chain.append(current)
            current = current.__cause__
        assert len(errors) == 1 and any(item is errors[0] for item in chain)
        expected = (subprocess_control.BoundedSubprocessSetupError if proof == "empty"
                    else subprocess_control.BoundedSubprocessCleanupError)
        assert isinstance(caught.value, expected)
        for item in chain:
            item.__traceback__ = None
        errors.clear()

    try:
        invoke()
    finally:
        for thread in threads:
            thread.join(timeout=1)
        assert all(not thread.is_alive() for thread in threads)
    assert len(threads) == 1
    gc.collect()
    assert calls.count("job_terminate") <= 1
    if proof == "empty":
        job_close = calls.index("job_close")
        last_members = max(index for index, call in enumerate(calls[:job_close]) if call == "members_post")
        last_accounting = max(index for index, call in enumerate(calls[:job_close]) if call == "accounting_post")
        assert last_members < last_accounting < job_close < calls.index("child_close")
        assert member_results[-1] == () and accounting_results[-1] == 0
        if route == "unassigned":
            assert calls.index("job_close") < calls.index("child_terminate") < calls.index("child_wait")
        else:
            assert calls.index("members_live") < calls.index("job_terminate") < calls.index("child_wait")
            assert calls.index("child_wait") < calls.index("members_post")
        assert children[0]() is None
    else:
        assert "job_close" not in calls and "child_close" not in calls
        assert children[0]() is not None
        if route == "unassigned":
            assert "child_terminate" not in calls and "job_terminate" not in calls
        else:
            assert calls.count("job_terminate") == 1


@pytest.mark.parametrize("route", ["assignment_assigned", "resume"])
@pytest.mark.parametrize("proof", ["empty", "query_failure", "nonempty_zero", "empty_nonzero"])
def test_windows_setup_cleanup_requires_empty_membership_before_close(
        monkeypatch: pytest.MonkeyPatch, route: str, proof: str,
        ) -> None:
    """Assigned setup cleanup closes only after complete empty-Job proof."""

    _setup_closure_proof(monkeypatch, route, proof)


@pytest.mark.parametrize("proof", ["empty", "query_failure", "nonempty_zero", "empty_nonzero"])
def test_windows_setup_unassigned_job_requires_empty_membership_before_close(
        monkeypatch: pytest.MonkeyPatch, proof: str,
        ) -> None:
    """An unassigned child remains untouched until the Job is proved empty."""

    _setup_closure_proof(monkeypatch, "unassigned", proof)


def _run_lifecycle_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the lifecycle with fake thread and event boundaries."""

    class Event:
        """Keep event state in the calling thread."""

        def __init__(self) -> None:
            self.value = False

        def set(self) -> None:
            self.value = True

        def is_set(self) -> bool:
            return self.value

        def wait(self, timeout: float) -> bool:
            return self.value

    class Thread:
        """Invoke the lifecycle without starting a thread."""

        def __init__(self, *, target: object, daemon: bool) -> None:
            self.target = target

        def start(self) -> None:
            self.target()

    monkeypatch.setattr(subprocess_control, "threading", SimpleNamespace(Event=Event, Thread=Thread))


def test_verified_setup_failure_wraps_exact_api_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verified child cleanup exposes the original Job creation error as the cause."""

    _run_lifecycle_inline(monkeypatch)
    handle = _Handle(123)
    process = Mock(pid=12345, _handle=handle)
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    kernel = Mock(CreateJobObjectW=Mock(return_value=0), GetProcessId=Mock(return_value=12345),
                  GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=987654), raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)
    assign = Mock(side_effect=AssertionError("unexpected assignment"))
    resume = Mock(side_effect=AssertionError("unexpected resume"))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    create_job = subprocess_control._windows_create_job
    api_errors: list[BaseException] = []

    def capture_api_failure(*args: object, **kwargs: object) -> int:
        """Retain the exception produced by the actual Job creation path."""

        try:
            return create_job(*args, **kwargs)
        except BaseException as error:
            api_errors.append(error)
            raise

    monkeypatch.setattr(subprocess_control, "_windows_create_job", capture_api_failure)
    with pytest.raises(RuntimeError) as caught:
        subprocess_control.run_bounded(["worker"], role="test")

    assert len(api_errors) == 1
    setup_error = getattr(subprocess_control, "BoundedSubprocessSetupError", None)
    assert setup_error is not None
    assert isinstance(caught.value, setup_error)
    assert not isinstance(caught.value, subprocess_control.BoundedSubprocessCleanupError)
    assert caught.value.__cause__ is api_errors[0]
    assert getattr(api_errors[0], "winerror", None) == 987654
    assert "CreateJobObjectW" in str(api_errors[0])
    assert popen.call_args.kwargs["creationflags"] & subprocess_control._CREATE_SUSPENDED
    kernel.GetProcessId.assert_called_once()
    kernel.GetCurrentProcessId.assert_called_once()
    process.kill.assert_called_once_with()
    process.wait.assert_called_once()
    handle.Close.assert_called_once_with()
    assign.assert_not_called()
    resume.assert_not_called()


def test_verified_communication_failure_preserves_original_exception(
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A communication failure after setup keeps its identity after verified cleanup."""

    _run_lifecycle_inline(monkeypatch)
    failure = RuntimeError("communication failed")
    handle = _Handle(123)
    process = Mock(pid=12345, _handle=handle)
    process.communicate.side_effect = failure
    guard = Mock()
    guard.active_processes.return_value = 0
    timeout_error = subprocess_control.subprocess.TimeoutExpired
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=Mock(return_value=process), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        TimeoutExpired=timeout_error,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    create_guard = Mock(return_value=guard)
    resume = Mock()
    monkeypatch.setattr(subprocess_control, "_create_windows_job_guard", create_guard)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)

    with pytest.raises(RuntimeError) as caught:
        subprocess_control.run_bounded(["worker"], role="test")

    assert caught.value is failure
    setup_error = getattr(subprocess_control, "BoundedSubprocessSetupError", None)
    assert setup_error is not None
    assert not isinstance(caught.value, setup_error)
    create_guard.assert_called_once()
    resume.assert_called_once_with(process)
    process.communicate.assert_called_once()
    guard.terminate.assert_called_once()
    process.wait.assert_called_once()
    guard.active_processes.assert_called_once()
    guard.close.assert_called_once()
    handle.Close.assert_called_once_with()


@pytest.mark.parametrize("error_code", [987654, 987655])
@pytest.mark.parametrize("cleanup", ["verified", "wait_failure", "close_failure"])
def test_create_job_api_failure_reports_verified_setup_failure(
        monkeypatch: pytest.MonkeyPatch, error_code: int, cleanup: str,
        ) -> None:
    """Preserve the API error and classify each suspended-child cleanup outcome."""

    _run_lifecycle_inline(monkeypatch)
    handle = _Handle(123)
    process = Mock(pid=12345, _handle=handle)
    if cleanup == "wait_failure":
        process.wait.side_effect = RuntimeError("child wait failed")
    elif cleanup == "close_failure":
        handle.Close.side_effect = OSError("child handle close failed")
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    kernel = Mock(CreateJobObjectW=Mock(return_value=0), GetProcessId=Mock(return_value=12345),
                  GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=error_code), raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)
    assign = Mock(side_effect=AssertionError("unexpected assignment"))
    resume = Mock(side_effect=AssertionError("unexpected resume"))
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)

    with pytest.raises(Exception) as caught:
        subprocess_control.run_bounded(["worker"], role="test")

    assert popen.call_args.kwargs["creationflags"] & subprocess_control._CREATE_SUSPENDED
    kernel.CreateJobObjectW.assert_called_once_with(None, None)
    kernel.GetProcessId.assert_called_once()
    kernel.GetCurrentProcessId.assert_called_once()
    process.kill.assert_called_once_with()
    process.wait.assert_called_once()
    if cleanup == "wait_failure":
        handle.Close.assert_not_called()
    else:
        handle.Close.assert_called_once_with()
    assign.assert_not_called()
    resume.assert_not_called()

    errors: list[BaseException] = []
    error: BaseException | None = caught.value
    while error is not None and all(error is not previous for previous in errors):
        errors.append(error)
        error = error.__cause__
    api_errors = [error for error in errors if getattr(error, "winerror", None) == error_code]
    assert len(api_errors) == 1
    api_error = api_errors[0]
    assert api_error.winerror == error_code
    assert "CreateJobObjectW" in str(api_error)
    if cleanup == "verified":
        assert not isinstance(caught.value, subprocess_control.BoundedSubprocessCleanupError)
    else:
        assert isinstance(caught.value, subprocess_control.BoundedSubprocessCleanupError)
        evidence = " ".join(str(error) + " ".join(getattr(error, "__notes__", ())) for error in errors)
        assert ("child wait failed" if cleanup == "wait_failure" else "child handle close failed") in evidence


@pytest.mark.parametrize("defect", ["none", "membership", "nonempty", "identity", "not_suspended"])
def test_unassigned_setup_combines_all_direct_child_proofs(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    """Require the combined Job and retained-child proof before direct cleanup."""

    handle = _Handle(123)
    process = Mock(pid=12345, _handle=handle)
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    if defect == "not_suspended":
        monkeypatch.setattr(subprocess_control, "_launch_options", Mock(return_value=SimpleNamespace(
                            kwargs={"creationflags": 0x200},
                            )))
    failure = RuntimeError("assignment failed")
    identity = Mock(side_effect=[12345, 999 if defect == "identity" else 12345])
    kernel = Mock(CreateJobObjectW=Mock(return_value=456), SetInformationJobObject=Mock(return_value=1),
                  GetHandleInformation=Mock(return_value=1), GetProcessId=identity,
                  GetCurrentProcessId=Mock(return_value=1),
                  AssignProcessToJobObject=Mock(side_effect=failure),
                  IsProcessInJob=Mock(return_value=0 if defect == "membership" else 1),
                  CloseHandle=Mock(return_value=1))
    counts = iter([0, 1 if defect == "nonempty" else 0])

    def query_job(handle_value: object, kind: int, output: object, size: int, returned: object) -> int:
        """Return safe limits and selected Job membership counts."""

        del handle_value, size, returned
        if kind == 1:
            accounting = ctypes.cast(output, ctypes.POINTER(
                                    subprocess_control._JOBOBJECT_BASIC_ACCOUNTING_INFORMATION))
            accounting.contents.ActiveProcesses = next(counts)
        return 1

    kernel.QueryInformationJobObject.side_effect = query_job
    calls = Mock()
    calls.attach_mock(kernel.AssignProcessToJobObject, "assign")
    calls.attach_mock(kernel.IsProcessInJob, "membership")
    calls.attach_mock(kernel.CloseHandle, "job_close")
    calls.attach_mock(kernel.GetProcessId, "identity")
    calls.attach_mock(process.kill, "terminate")
    calls.attach_mock(process.wait, "wait")
    calls.attach_mock(handle.Close, "child_close")
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", Mock(return_value=5), raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")),
                        raising=False)
    resume = Mock(side_effect=AssertionError("unexpected resume"))
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    if defect == "membership":
        monkeypatch.setattr(subprocess_control.time, "monotonic", Mock(side_effect=[0.0, 0.0, 6.0]))
        monkeypatch.setattr(subprocess_control.time, "sleep", Mock())

    with pytest.raises(BaseException) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None, capture_output=False, text=False)

    assert bool(popen.call_args.kwargs["creationflags"] & subprocess_control._CREATE_SUSPENDED) == (
            defect != "not_suspended")
    kernel.AssignProcessToJobObject.assert_called_once()
    kernel.IsProcessInJob.assert_called()
    resume.assert_not_called()
    if defect == "none":
        assert caught.value is failure
        assert identity.call_count == 2
        kernel.CloseHandle.assert_called_once()
        process.kill.assert_called_once_with()
        process.wait.assert_called_once()
        handle.Close.assert_called_once_with()
        assert [call[0] for call in calls.mock_calls] == [
                "identity", "assign", "membership", "job_close", "identity", "terminate", "wait", "child_close",
                ]
    else:
        assert isinstance(caught.value, subprocess_control.BoundedSubprocessCleanupError)
        assert caught.value.__cause__ is failure
        process.kill.assert_not_called()
        process.wait.assert_not_called()
        handle.Close.assert_not_called()
        if defect in {"membership", "nonempty"}:
            kernel.CloseHandle.assert_not_called()


@pytest.mark.parametrize("identity", [0, 54321, 12345])
def test_direct_child_cleanup_requires_identity_and_suspended_state(
        monkeypatch: pytest.MonkeyPatch, identity: int,
        ) -> None:
    """A failed or mismatched retained-handle identity cannot authorise child termination."""

    process = Mock(pid=12345, _handle=_Handle(123))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=Mock(return_value=process), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    kernel = Mock(CreateJobObjectW=Mock(return_value=0), GetProcessId=Mock(return_value=identity),
                  GetCurrentProcessId=Mock(return_value=12345 if identity == 12345 else 1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(subprocess_control.os, "kill", Mock())
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(), raising=False)

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False)

    process.kill.assert_not_called()
    process.wait.assert_not_called()
    kernel.GetProcessId.assert_called_once()


@pytest.mark.parametrize("defect", ["missing_handle", "not_suspended", "assignment_attempted", "resume_attempted"])
def test_direct_child_cleanup_rejects_unproved_state(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    """Incomplete setup facts cannot authorise termination or a wait."""

    handle = None if defect == "missing_handle" else _Handle(123)
    process = Mock(pid=12345, _handle=handle)
    setup = subprocess_control._WindowsSetup(suspended=defect != "not_suspended", stage="pre_assignment")
    if defect in {"assignment_attempted", "resume_attempted"}:
        setup.stage = defect
    api = Mock(side_effect=AssertionError("Unproved state reached Windows API"))
    monkeypatch.setattr(ctypes, "WinDLL", api, raising=False)
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        subprocess_control._windows_cleanup_suspended_child(process, setup, 1.0)
    process.kill.assert_not_called()
    process.wait.assert_not_called()
    api.assert_not_called()


def test_unclassified_setup_failure_preserves_unknown_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unclassified failure preserves its cause and never touches the child."""

    process = Mock(pid=12345, _handle=_Handle(123))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=Mock(return_value=process), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    original = RuntimeError("unknown setup")
    monkeypatch.setattr(subprocess_control, "_create_windows_job_guard", Mock(side_effect=original))
    resume = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(ctypes, "WinDLL", Mock(side_effect=AssertionError("unexpected Windows API")), raising=False)
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False)
    assert caught.value.__cause__ is original
    process.kill.assert_not_called()
    process.wait.assert_not_called()
    process._handle.Close.assert_not_called()
    resume.assert_not_called()


def test_direct_child_close_failure_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed required handle close cannot become verified cleanup."""

    handle = _Handle(123)
    handle.Close.side_effect = OSError("close failed")
    process = Mock(pid=12345, _handle=handle)
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=Mock(return_value=process), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    kernel = Mock(CreateJobObjectW=Mock(return_value=0), GetProcessId=Mock(return_value=12345),
                  GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    original = RuntimeError("creation failed")
    monkeypatch.setattr(subprocess_control, "_windows_error", Mock(return_value=original))
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError, match="close failed") as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False)
    assert caught.value.__cause__ is original
    process.kill.assert_called_once()
    process.wait.assert_called_once()
    handle.Close.assert_called_once()


def test_job_configuration_failure_cannot_report_verified_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unverified retained Job handle prevents a verified cleanup outcome."""

    process = Mock(pid=12345, _handle=_Handle(123))
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=Mock(return_value=process), PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    kernel = Mock(CreateJobObjectW=Mock(return_value=456), SetInformationJobObject=Mock(return_value=0),
                  GetProcessId=Mock(return_value=12345), GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    monkeypatch.setattr(subprocess_control, "_windows_error", Mock(return_value=RuntimeError("limits failed")))
    setup = subprocess_control._WindowsSetup(suspended=False)
    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError):
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False, setup=setup)
    assert setup.stage != "verified_exit"
    kernel.CloseHandle.assert_not_called()


@pytest.mark.parametrize("failure", ["create", "limits"])
@pytest.mark.parametrize("wait_fails", [False, True])
def test_job_creation_failure_cleans_owned_child(
        monkeypatch: pytest.MonkeyPatch, failure: str, wait_fails: bool,
        ) -> None:
    """Keep the original Job failure while cleaning the suspended child."""

    process = Mock(pid=12345, _handle=_Handle(123))
    if wait_fails:
        process.wait.side_effect = RuntimeError("wait failed")
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess_control, "subprocess", SimpleNamespace(
                        Popen=popen, PIPE=object(), CREATE_NEW_PROCESS_GROUP=0x200,
                        ))
    monkeypatch.setattr(subprocess_control, "sys", SimpleNamespace(platform="win32"))
    kernel = Mock(CreateJobObjectW=Mock(return_value=0 if failure == "create" else 456),
                  SetInformationJobObject=Mock(return_value=0),
                  GetProcessId=Mock(return_value=12345), GetCurrentProcessId=Mock(return_value=1))
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    original = subprocess_control.BoundedSubprocessCleanupError(f"{failure} failed")
    monkeypatch.setattr(subprocess_control, "_windows_error", Mock(return_value=original))
    assign = Mock()
    resume = Mock()
    close = Mock()
    monkeypatch.setattr(subprocess_control, "_windows_verify_new_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_assign_process", assign)
    monkeypatch.setattr(subprocess_control, "_windows_process_in_job", Mock())
    monkeypatch.setattr(subprocess_control, "_windows_resume_process", resume)
    monkeypatch.setattr(subprocess_control, "_windows_close_handle", close)
    monkeypatch.setattr(subprocess_control, "_terminate_tree", Mock())
    monkeypatch.setattr(subprocess_control.os, "kill", Mock())
    monkeypatch.setattr(subprocess_control.os, "killpg", Mock(), raising=False)

    with pytest.raises(subprocess_control.BoundedSubprocessCleanupError) as caught:
        subprocess_control._open_process(["worker"], cwd=None, env=None,
                                         capture_output=False, text=False)

    if wait_fails or failure == "limits":
        assert caught.value.__cause__ is original
    else:
        assert caught.value is original
    popen.assert_called_once()
    assert popen.call_args.kwargs["creationflags"] & subprocess_control._CREATE_SUSPENDED
    process.kill.assert_called_once_with()
    process.wait.assert_called_once()
    kernel.GetProcessId.assert_called_once()
    if wait_fails:
        process._handle.Close.assert_not_called()
    else:
        process._handle.Close.assert_called_once()
    assign.assert_not_called()
    resume.assert_not_called()
    close.assert_not_called()
    kernel.CloseHandle.assert_not_called()
    if failure == "limits":
        kernel.SetInformationJobObject.assert_called_once()
        assert "Job handle retained because creation safety is unverified" in original.__notes__
    else:
        kernel.SetInformationJobObject.assert_not_called()
    if wait_fails:
        assert "wait failed" in str(caught.value)
    elif failure == "limits":
        assert "Job creation handle outcome is unknown" in str(caught.value)
