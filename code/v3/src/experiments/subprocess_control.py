"""Bounded subprocess launch and cleanup helpers."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


if sys.platform.startswith("win"):
    import ctypes
    from ctypes import wintypes

    _CREATE_SUSPENDED = 0x00000004

    class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
        """Windows job accounting layout."""

        _fields_ = [("TotalUserTime", ctypes.c_int64),
                    ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64),
                    ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", wintypes.DWORD),
                    ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD),
                    ("TotalTerminatedProcesses", wintypes.DWORD)]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        """ctypes layout for Windows Job basic limit information."""

        _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                    ]


    class _IO_COUNTERS(ctypes.Structure):
        """ctypes layout for Windows Job I/O counters."""

        _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                    ]


    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        """ctypes layout for Windows Job extended limit information."""

        _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                    ]

else:
    pass

class BoundedSubprocessTimeout(RuntimeError):
    """Raised after a bounded subprocess times out and cleanup finishes."""

    def __init__(self, *, role: str, timeout_seconds: float) -> None:
        """Store timeout context for one launched command.

        Args:
            role: Human-readable command role used in failure status.
            timeout_seconds: Positive timeout budget in seconds.

        Returns:
            None.

        Assumptions:
            The caller does not include secrets in command role names.

        Operations:
            Build a short loud error message.

        Use case:
            Launcher boundaries can catch one timeout type and finalise status.
        """

        self.role = role
        self.timeout_seconds = timeout_seconds
        super().__init__(f"{role} timed out after {timeout_seconds:g} seconds")


class BoundedSubprocessCleanupError(RuntimeError):
    """Raised when timeout cleanup cannot stop a child process group."""


class BoundedSubprocessSetupError(RuntimeError):
    """Raised when Windows setup fails after verified subprocess cleanup."""


def _merge_exception_notes(destination: BaseException, source: BaseException, context: str | None = None) -> None:
    """Add context and copy source notes once, preserving shared note lists."""

    source_notes = getattr(source, "__notes__", None)
    shared_notes = source_notes is not None and source_notes is getattr(destination, "__notes__", None)
    notes = tuple(source_notes) if source_notes is not None else ()
    if context is not None:
        destination.add_note(context)
    if not shared_notes:
        for note in notes:
            destination.add_note(note)


def _append_exception_cause(original: BaseException, cleanup: BaseException) -> bool:
    """Append distinct cleanup evidence without replacing or cycling an existing cause."""

    original_chain: list[BaseException] = []
    current: BaseException | None = original
    while current is not None and all(current is not item for item in original_chain):
        original_chain.append(current)
        current = current.__cause__
    if current is not None:
        return False
    cleanup_chain: list[BaseException] = []
    current = cleanup
    while current is not None and all(current is not item for item in cleanup_chain):
        cleanup_chain.append(current)
        current = current.__cause__
    if current is not None or any(item is other for item in original_chain for other in cleanup_chain):
        return False
    original_chain[-1].__cause__ = cleanup
    return True


@dataclass(frozen=True)
class _LaunchOptions:
    """Platform launch options for one isolated child group."""

    kwargs: dict[str, Any]


@dataclass
class _WindowsSetup:
    """Record only setup facts established by the owning lifecycle."""

    suspended: bool
    stage: str = "unclassified"
    deadline: float | None = None
    job_acquisition: str = "unknown"
    process: Any = None
    job_handle: int | None = None
    guard: Any = None


_windows_owners: list[_WindowsSetup] = []
_windows_owners_lock = threading.Lock()


def _retain_windows_owner(setup: _WindowsSetup, process: Any) -> None:
    """Keep the child and acquired Job alive until cleanup is verified."""

    with _windows_owners_lock:
        setup.process = process
        if not any(owner is setup for owner in _windows_owners):
            _windows_owners.append(setup)


def _release_windows_owner(setup: _WindowsSetup) -> None:
    """Release the owner only after all acquired handles are closed."""

    with _windows_owners_lock:
        _windows_owners[:] = [owner for owner in _windows_owners if owner is not setup]


class _ProcessGuard(Protocol):
    """Own platform cleanup state for one launched process."""

    def close(self) -> None:
        """Release platform cleanup state."""

    def terminate(self) -> None:
        """Terminate the guarded process tree."""


@dataclass
class _NullProcessGuard:
    """No-op process guard for POSIX process groups."""

    def close(self) -> None:
        """Release no process state."""

    def terminate(self) -> None:
        """Terminate no process state."""


def run_bounded(
        argv: Sequence[str | os.PathLike[str]],
        *,
        role: str,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        check: bool = False,
        capture_output: bool = False,
        text: bool = False,
        timeout_seconds: float | None = None,
        cleanup_timeout_seconds: float = 5.0,
        ) -> subprocess.CompletedProcess[Any]:
    """Run one subprocess with timeout and process-group cleanup.

    Args:
        argv: Command arguments. Shell strings are unsupported.
        role: Human-readable role for timeout errors.
        cwd: Optional process working directory.
        env: Optional child environment mapping.
        check: Raise ``CalledProcessError`` when the command exits non-zero.
        capture_output: Capture stdout and stderr when true.
        text: Decode captured output when true.
        timeout_seconds: Optional positive timeout budget.
        cleanup_timeout_seconds: Seconds to wait after timeout termination.

    Returns:
        ``subprocess.CompletedProcess`` for the child process.

    Assumptions:
        The command can be killed as an isolated process group.

    Operations:
        Start a new process group, wait for completion, kill that group on
        timeout, and fail if descendants remain alive.

    Use case:
        Repository launchers avoid unbounded child processes.
    """

    if isinstance(argv, (str, bytes)):
        raise TypeError("run_bounded requires an argv sequence, not a shell string")
    if not argv:
        raise ValueError("run_bounded requires a non-empty argv")
    if not role:
        raise ValueError("run_bounded requires a role")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if cleanup_timeout_seconds <= 0:
        raise ValueError("cleanup_timeout_seconds must be positive")

    if not sys.platform.startswith("win"):
        process, guard = _open_process(
                                    [str(item) for item in argv],
                                    cwd=None if cwd is None else str(cwd),
                                    env=None if env is None else dict(env),
                                    capture_output=capture_output,
                                    text=text,
                                    )
        try:
            try:
                stdout, stderr = process.communicate(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                _terminate_tree(process, guard, cleanup_timeout_seconds)
                raise BoundedSubprocessTimeout(role=role, timeout_seconds=float(timeout_seconds)) from None
        finally:
            guard.close()
        completed = subprocess.CompletedProcess([str(item) for item in argv], process.returncode, stdout, stderr)
        if check and completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, completed.args,
                                                output=completed.stdout, stderr=completed.stderr)
        return completed

    cancellation = threading.Event()
    finished = threading.Event()
    outcome: dict[str, Any] = {}

    def own_process() -> None:
        """Own acquisition, communication and cleanup until a terminal outcome."""

        setup = _WindowsSetup(suspended=False) if sys.platform.startswith("win") else None
        try:
            process, guard = _open_process(
                                [str(item) for item in argv],
                                cwd=None if cwd is None else str(cwd),
                                env=None if env is None else dict(env),
                                capture_output=capture_output,
                                text=text,
                                cleanup_timeout_seconds=cleanup_timeout_seconds,
                                **({"setup": setup} if setup is not None else {}),
                                )
        except BaseException as error:
            if setup is not None and setup.stage == "verified_exit":
                _release_windows_owner(setup)
                if isinstance(error, Exception):
                    failure = BoundedSubprocessSetupError("Windows subprocess setup failed after verified cleanup")
                    failure.__cause__ = error
                    outcome["error"] = failure
                else:
                    outcome["error"] = error
            else:
                outcome["error"] = BoundedSubprocessCleanupError("Subprocess creation outcome is unknown")
                outcome["error"].__cause__ = error
            finished.set()
            return

        _retain_windows_owner(setup, process)
        setup.guard = guard

        primary: BaseException | None = None
        stdout: Any = None
        stderr: Any = None
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        try:
            while True:
                if cancellation.is_set():
                    raise InterruptedError("Subprocess cancellation requested")
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise BoundedSubprocessTimeout(role=role, timeout_seconds=float(timeout_seconds))
                try:
                    stdout, stderr = process.communicate(timeout=0.1 if remaining is None else min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException as error:
            primary = error

        checked_error: subprocess.CalledProcessError | None = None
        if primary is None and check and process.returncode != 0:
            checked_error = subprocess.CalledProcessError(
                process.returncode, [str(item) for item in argv], output=stdout, stderr=stderr,
            )
        cleanup_error: BaseException | None = None
        cleanup_deadline = time.monotonic() + cleanup_timeout_seconds
        try:
            _terminate_tree(process, guard, cleanup_timeout_seconds, cleanup_deadline=cleanup_deadline)
        except BaseException as error:
            cleanup_error = error
        if cleanup_error is None:
            try:
                if isinstance(guard, _WindowsJobGuard):
                    guard.verify()
                    members = _windows_verify_termination_safety(guard.job_handle, guard.process_id, guard.process_handle)
                    if members or guard.active_processes() != 0:
                        raise BoundedSubprocessCleanupError("Job is not verified empty")
                guard.close()
                setup.job_handle = None
                setup.guard = None
                _windows_close_process_handle(process)
                if time.monotonic() > cleanup_deadline:
                    raise BoundedSubprocessCleanupError("Subprocess handle closure exceeded cleanup deadline")
            except BaseException as error:
                cleanup_error = error
        if cleanup_error is not None:
            failure = BoundedSubprocessCleanupError(f"Subprocess cleanup was unverified: {cleanup_error}")
            _merge_exception_notes(failure, cleanup_error, f"Subprocess cleanup was unverified: {cleanup_error}")
            original = primary if primary is not None else checked_error
            failure.__cause__ = original if original is not None else cleanup_error
            if original is not None and not _append_exception_cause(original, cleanup_error):
                failure.add_note(f"Cleanup failure: {cleanup_error!r}")
                failure.cleanup_error = cleanup_error
            outcome["error"] = failure
        elif primary is not None or checked_error is not None:
            _release_windows_owner(setup)
            outcome["error"] = primary if primary is not None else checked_error
        else:
            _release_windows_owner(setup)
            outcome["result"] = subprocess.CompletedProcess([str(item) for item in argv], process.returncode, stdout, stderr)
        finished.set()

    def lifecycle() -> None:
        """Keep unexpected thread failures distinguishable from verified exit."""

        try:
            own_process()
        except BaseException as error:
            failure = BoundedSubprocessCleanupError("Subprocess lifecycle outcome is unknown")
            failure.__cause__ = error
            outcome["error"] = failure
        finally:
            finished.set()

    thread = threading.Thread(target=lifecycle, daemon=True)
    try:
        thread.start()
    except BaseException as error:
        cancellation.set()
        raise BoundedSubprocessCleanupError("Subprocess thread start outcome is unknown") from error
    try:
        while not finished.wait(0.1):
            pass
    except KeyboardInterrupt as interruption:
        cancellation.set()
        try:
            while not finished.wait(0.1):
                pass
        except KeyboardInterrupt as repeated:
            failure = BoundedSubprocessCleanupError("Subprocess cleanup remains unknown after repeated interruption")
            failure.add_note(f"First caller interruption: {interruption!r}")
            raise failure from repeated
        error = outcome.get("error")
        if isinstance(error, BoundedSubprocessCleanupError):
            error.add_note(f"Caller interruption: {interruption!r}")
            raise error
        if error is not None and not isinstance(error, InterruptedError):
            interruption.add_note(f"Lifecycle failure after caller interruption: {error!r}")
            interruption.lifecycle_error = error
        raise
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _open_process(
        argv: list[str],
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        capture_output: bool,
        text: bool,
        cleanup_timeout_seconds: float = 5.0,
        setup: _WindowsSetup | None = None,
        ) -> tuple[subprocess.Popen[Any], _ProcessGuard]:
    """Start one child process and return its platform cleanup guard."""

    options = _launch_options()
    process = subprocess.Popen(
                            argv,
                            cwd=cwd,
                            env=env,
                            stdout=subprocess.PIPE if capture_output else None,
                            stderr=subprocess.PIPE if capture_output else None,
                            text=text,
                            **options.kwargs,
                            )
    if sys.platform.startswith("win"):
        guard = None
        if setup is None:
            setup = _WindowsSetup(suspended=False)
        _retain_windows_owner(setup, process)
        setup.suspended = bool(options.kwargs.get("creationflags", 0) & _CREATE_SUSPENDED)
        try:
            guard = _create_windows_job_guard(process, cleanup_timeout_seconds, setup=setup)
            setup.guard = guard
            setup.stage = "resume_attempted"
            _windows_resume_process(process)
        except BaseException as error:
            try:
                if guard is None and setup.stage in {"pre_assignment", "unassigned"}:
                    deadline = setup.deadline or time.monotonic() + cleanup_timeout_seconds
                    _windows_cleanup_suspended_child(process, setup, deadline)
                    if setup.stage == "pre_assignment" and setup.job_acquisition != "none":
                        raise BoundedSubprocessCleanupError("Job creation handle outcome is unknown")
                    setup.stage = "verified_exit"
                elif guard is not None and setup.stage == "resume_attempted":
                    deadline = time.monotonic() + cleanup_timeout_seconds
                    _terminate_tree(process, guard, cleanup_timeout_seconds, cleanup_deadline=deadline)
                    _windows_verify_empty_job(guard, child_assigned=True)
                    guard.close()
                    setup.job_handle = None
                    setup.guard = None
                    _windows_close_process_handle(process)
                    if time.monotonic() > deadline:
                        raise BoundedSubprocessCleanupError("Subprocess handle closure exceeded cleanup deadline")
                    setup.stage = "verified_exit"
                elif setup.stage == "cleaned":
                    _windows_close_process_handle(process)
                    if setup.deadline is None or time.monotonic() > setup.deadline:
                        raise BoundedSubprocessCleanupError("Subprocess handle closure exceeded cleanup deadline")
                    setup.stage = "verified_exit"
                elif setup.stage != "cleaned":
                    raise BoundedSubprocessCleanupError("Windows setup cleanup is unknown")
            except BaseException as cleanup_error:
                failure = BoundedSubprocessCleanupError(f"Subprocess cleanup was unverified: {cleanup_error}")
                _merge_exception_notes(failure, cleanup_error, f"Subprocess cleanup was unverified: {cleanup_error}")
                if not _append_exception_cause(error, cleanup_error):
                    failure.cleanup_error = cleanup_error
                raise failure from error
            _release_windows_owner(setup)
            raise
        return process, guard
    return process, _NullProcessGuard()


def _launch_options() -> _LaunchOptions:
    """Return subprocess options that isolate descendants by platform."""

    if sys.platform.startswith("win"):
        return _LaunchOptions(
                            kwargs={
                                    "creationflags": (
                                            subprocess.CREATE_NEW_PROCESS_GROUP
                                            | _CREATE_SUSPENDED
                                            ),
                                    }
                            )
    return _LaunchOptions(kwargs={"start_new_session": True})


def _terminate_tree(
        process: subprocess.Popen[Any],
        guard: _ProcessGuard,
        cleanup_timeout_seconds: float,
        *,
        cleanup_deadline: float | None = None,
        ) -> None:
    """Terminate one isolated process tree and verify that it stops."""

    pid = int(process.pid)
    if sys.platform.startswith("win"):
        deadline = cleanup_deadline
        if deadline is None:
            deadline = time.monotonic() + cleanup_timeout_seconds
        if isinstance(guard, _WindowsJobGuard):
            guard.verify()
            members = _windows_verify_termination_safety(guard.job_handle, guard.process_id, guard.process_handle)
            active = guard.active_processes()
            if (not members) != (active == 0):
                raise BoundedSubprocessCleanupError("Job membership and accounting disagree")
            if not members:
                if time.monotonic() > deadline:
                    raise BoundedSubprocessCleanupError("Subprocess cleanup deadline expired")
                return
        guard.terminate()
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
            while time.monotonic() < deadline:
                if guard.active_processes() == 0:
                    return
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        except Exception as error:
            raise BoundedSubprocessCleanupError(
                f"subprocess cleanup could not verify job {pid}: {error}"
            ) from error
        raise BoundedSubprocessCleanupError(
            f"subprocess cleanup deadline expired for job {pid}"
        )
    else:
        _terminate_posix_group(pid)
    deadline = time.monotonic() + cleanup_timeout_seconds
    while time.monotonic() < deadline:
        try:
            process.wait(timeout=0.05)
        except subprocess.TimeoutExpired:
            pass
        if process.poll() is not None:
            return
    if process.poll() is None:
        raise BoundedSubprocessCleanupError(
                                        f"subprocess cleanup left process alive: {pid}"
                                        )


@dataclass
class _WindowsJobGuard:
    """Windows Job handle that owns one process tree."""

    job_handle: int
    process_id: int
    process_handle: int | None = None
    ownership_verified: bool = False
    _retained_job_handle: int = 0
    _retained_process_handle: int | None = None
    _retained_process_id: int = 0

    def __post_init__(self) -> None:
        """Remember the handles and child identity established during setup."""

        self._retained_job_handle = self.job_handle
        self._retained_process_handle = self.process_handle
        self._retained_process_id = self.process_id

    def verify(self) -> None:
        """Reject a Job action when its retained ownership premises are missing."""

        if (not self.ownership_verified or self.process_handle is None
                or self.job_handle != self._retained_job_handle
                or self.process_handle != self._retained_process_handle
                or self.process_id != self._retained_process_id):
            raise BoundedSubprocessCleanupError("Job ownership is unverified")
        _windows_verify_job_safety(self.job_handle, self.process_id)

    def terminate(self) -> None:
        """Terminate all processes assigned to the Job."""

        self.verify()
        _windows_verify_termination_safety(self.job_handle, self.process_id, self.process_handle)
        _windows_terminate_job(self.job_handle, self.process_id)

    def close(self) -> None:
        """Close the Windows Job handle."""

        self.verify()
        _windows_close_handle(self.job_handle)

    def active_processes(self) -> int:
        """Return the current job membership count."""

        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                       wintypes.DWORD, ctypes.c_void_p]
        kernel32.QueryInformationJobObject.restype = wintypes.BOOL
        information = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
        ok = kernel32.QueryInformationJobObject(
            wintypes.HANDLE(self.job_handle), 1, ctypes.byref(information),
            ctypes.sizeof(information), None,
        )
        if not ok:
            raise _windows_error("QueryInformationJobObject", self.process_id)
        return int(information.ActiveProcesses)


def _create_windows_job_guard(
        process: subprocess.Popen[Any], cleanup_timeout_seconds: float = 5.0,
        *, setup: _WindowsSetup | None = None,
        ) -> _WindowsJobGuard:
    """Create a Windows Job and assign the suspended child process to it."""

    if setup is None:
        setup = _WindowsSetup(suspended=False)
    setup.stage = "pre_assignment"
    job_handle = _windows_create_job(int(process.pid), setup=setup)
    setup.job_handle = job_handle
    ready = False
    try:
        _windows_verify_new_job(job_handle, int(process._handle), int(process.pid))
        ready = True
        setup.stage = "assignment_attempted"
        _windows_assign_process(job_handle, int(process._handle), int(process.pid))
        if not _windows_process_in_job(job_handle, int(process._handle), int(process.pid)):
            raise BoundedSubprocessCleanupError("Job assignment is unverified")
        guard = _WindowsJobGuard(job_handle=job_handle, process_id=int(process.pid),
                                 process_handle=int(process._handle), ownership_verified=True)
        guard.verify()
        _windows_verify_termination_safety(job_handle, int(process.pid), int(process._handle))
        setup.stage = "assigned"
        return guard
    except BaseException as error:
        deadline = time.monotonic() + cleanup_timeout_seconds
        setup.deadline = deadline
        safe_to_close = False
        try:
            if not ready:
                raise BoundedSubprocessCleanupError("Job creation safety is unverified")
            while True:
                try:
                    assigned = _windows_process_in_job(job_handle, int(process._handle), int(process.pid))
                    break
                except Exception as query_error:
                    _merge_exception_notes(error, query_error, f"Job membership query failed: {query_error}")
                    if not _append_exception_cause(error, query_error):
                        error.add_note(f"Job membership exception retained: {query_error!r}")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise
                    time.sleep(min(0.05, remaining))
            if assigned:
                guard = _WindowsJobGuard(job_handle=job_handle, process_id=int(process.pid),
                                         process_handle=int(process._handle), ownership_verified=True)
                _terminate_tree(process, guard, cleanup_timeout_seconds, cleanup_deadline=deadline)
                _windows_verify_empty_job(guard, child_assigned=True)
                setup.stage = "cleaned"
            else:
                guard = _WindowsJobGuard(job_handle=job_handle, process_id=int(process.pid),
                                         process_handle=int(process._handle), ownership_verified=True)
                _windows_verify_empty_job(guard, child_assigned=False)
                setup.stage = "unassigned"
            safe_to_close = True
        except BaseException as cleanup_error:
            setup.stage = "unclassified"
            _merge_exception_notes(error, cleanup_error, f"Subprocess cleanup was unverified: {cleanup_error}")
            if not _append_exception_cause(error, cleanup_error):
                error.cleanup_error = cleanup_error
        if safe_to_close:
            try:
                guard.close()
                setup.job_handle = None
                if time.monotonic() > deadline:
                    raise BoundedSubprocessCleanupError("Job handle closure exceeded cleanup deadline")
            except BaseException as close_error:
                setup.stage = "unclassified"
                _merge_exception_notes(error, close_error, f"Job handle close failed: {close_error}")
                if not _append_exception_cause(error, close_error):
                    error.close_error = close_error
        else:
            error.add_note("Job handle retained because cleanup was unverified")
        raise


def _windows_cleanup_suspended_child(process: subprocess.Popen[Any], setup: _WindowsSetup,
                                     deadline: float) -> None:
    """Verify and terminate only the retained, provably suspended child."""

    if not setup.suspended or setup.stage not in {"pre_assignment", "unassigned"}:
        raise BoundedSubprocessCleanupError("Suspended child state is unverified")
    handle = getattr(process, "_handle", None)
    pid = getattr(process, "pid", None)
    if handle is None or type(pid) is not int or pid <= 0:
        raise BoundedSubprocessCleanupError("Retained child handle is missing")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetProcessId.argtypes = [wintypes.HANDLE]
    kernel32.GetProcessId.restype = wintypes.DWORD
    kernel32.GetCurrentProcessId.restype = wintypes.DWORD
    actual = int(kernel32.GetProcessId(wintypes.HANDLE(int(handle))))
    controller = int(kernel32.GetCurrentProcessId())
    if actual != pid or controller == 0 or actual == controller:
        raise BoundedSubprocessCleanupError("Retained child identity is unverified")
    process.kill()
    process.wait(timeout=max(0, deadline - time.monotonic()))
    _windows_close_process_handle(process)
    if time.monotonic() > deadline:
        raise BoundedSubprocessCleanupError("Child handle closure exceeded cleanup deadline")


def _windows_close_process_handle(process: subprocess.Popen[Any]) -> None:
    """Close the retained child handle after its exit has been verified."""

    process._handle.Close()


def _windows_verify_job_safety(job_handle: int, process_id: int) -> None:
    """Check that the retained handle is private and Job limits remain safe."""

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    flags = wintypes.DWORD()
    kernel32.GetHandleInformation.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetHandleInformation.restype = wintypes.BOOL
    if not kernel32.GetHandleInformation(wintypes.HANDLE(job_handle), ctypes.byref(flags)):
        raise _windows_error("GetHandleInformation", process_id)
    if flags.value & 1:
        raise BoundedSubprocessCleanupError("Job handle is inheritable")
    limits = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    kernel32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                   wintypes.DWORD, ctypes.c_void_p]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    if not kernel32.QueryInformationJobObject(wintypes.HANDLE(job_handle), 9, ctypes.byref(limits),
                                               ctypes.sizeof(limits), None):
        raise _windows_error("QueryInformationJobObject", process_id)
    if limits.BasicLimitInformation.LimitFlags != 0:
        raise BoundedSubprocessCleanupError("Job limits are unsafe")


def _windows_verify_termination_safety(job_handle: int, process_id: int, process_handle: int) -> tuple[int, ...]:
    """Check controller exclusion and a complete nested Job membership query.

    This assumes a trusted workload and a private Job. It cannot prevent
    privileged handle duplication or arbitrary external interference.
    """

    ids, controller = _windows_job_members(job_handle, process_id)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetProcessId.argtypes = [wintypes.HANDLE]
    kernel32.GetProcessId.restype = wintypes.DWORD
    child_id = kernel32.GetProcessId(wintypes.HANDLE(process_handle))
    if child_id != process_id:
        raise BoundedSubprocessCleanupError("Process identity is unverified")
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    state = kernel32.WaitForSingleObject(wintypes.HANDLE(process_handle), 0)
    if state == 258 and child_id not in ids:
        raise BoundedSubprocessCleanupError("Live child is absent from Job membership")
    if state not in (0, 258):
        raise BoundedSubprocessCleanupError("Child exit is unverified")
    return ids


def _windows_job_members(job_handle: int, process_id: int) -> tuple[tuple[int, ...], int]:
    """Return complete membership after checking controller exclusion."""

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    controller = kernel32.GetCurrentProcess()
    if _windows_process_in_job(job_handle, controller, process_id):
        raise BoundedSubprocessCleanupError("Controller belongs to the Job")

    class ProcessList(ctypes.Structure):
        """Fixed-capacity buffer for a complete Job process list."""

        _fields_ = [("assigned", wintypes.DWORD), ("returned", wintypes.DWORD),
                    ("processes", ctypes.c_size_t * 4096)]

    members = ProcessList()
    kernel32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                   wintypes.DWORD, ctypes.c_void_p]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    if not kernel32.QueryInformationJobObject(wintypes.HANDLE(job_handle), 3, ctypes.byref(members),
                                               ctypes.sizeof(members), None):
        raise _windows_error("QueryInformationJobObject", process_id)
    if members.assigned != members.returned or members.returned > len(members.processes):
        raise BoundedSubprocessCleanupError("Job membership list is incomplete")
    ids = tuple(int(members.processes[index]) for index in range(members.returned))
    kernel32.GetProcessId.argtypes = [wintypes.HANDLE]
    kernel32.GetProcessId.restype = wintypes.DWORD
    controller_id = kernel32.GetProcessId(wintypes.HANDLE(controller))
    if not controller_id:
        raise BoundedSubprocessCleanupError("Controller identity is unverified")
    if controller_id in ids:
        raise BoundedSubprocessCleanupError("Controller appears in Job membership")
    return ids, controller


def _windows_verify_empty_job(guard: _WindowsJobGuard, *, child_assigned: bool) -> None:
    """Require complete empty membership and zero accounting before closure."""

    guard.verify()
    if child_assigned:
        members = _windows_verify_termination_safety(guard.job_handle, guard.process_id, guard.process_handle)
    else:
        members, _controller = _windows_job_members(guard.job_handle, guard.process_id)
    active = guard.active_processes()
    if members or active != 0:
        raise BoundedSubprocessCleanupError("Job is not verified empty")


def _windows_verify_new_job(job_handle: int, process_handle: int, process_id: int) -> None:
    """Verify the new Job is empty and the retained child handle has the expected identity."""

    _windows_verify_job_safety(job_handle, process_id)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetProcessId.argtypes = [wintypes.HANDLE]
    kernel32.GetProcessId.restype = wintypes.DWORD
    if kernel32.GetProcessId(wintypes.HANDLE(process_handle)) != process_id:
        raise BoundedSubprocessCleanupError("Child process identity is unverified")
    guard = _WindowsJobGuard(job_handle=job_handle, process_id=process_id)
    if guard.active_processes() != 0:
        raise BoundedSubprocessCleanupError("New Job is not empty")


def _windows_process_in_job(job_handle: int, process_handle: int, process_id: int) -> bool:
    """Check whether the owned process belongs to the owned job."""

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    assigned = wintypes.BOOL()
    kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                       ctypes.POINTER(wintypes.BOOL)]
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    ok = kernel32.IsProcessInJob(
        wintypes.HANDLE(process_handle), wintypes.HANDLE(job_handle), ctypes.byref(assigned),
    )
    if not ok:
        raise _windows_error("IsProcessInJob", process_id)
    return bool(assigned.value)


def _windows_create_job(process_id: int, *, setup: _WindowsSetup | None = None) -> int:
    """Create an unnamed Windows Job without automatic termination or breakaway."""

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        if setup is not None:
            setup.job_acquisition = "none"
        raise _windows_error("CreateJobObjectW", process_id)
    if setup is not None:
        setup.job_acquisition = "retained"
        setup.job_handle = int(handle)
    try:
        limit_information = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        limit_information.BasicLimitInformation.LimitFlags = 0
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                     ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        ok = kernel32.SetInformationJobObject(
                                        wintypes.HANDLE(handle),
                                        9,
                                        ctypes.byref(limit_information),
                                        ctypes.sizeof(limit_information),
                                        )
        if not ok:
            raise _windows_error("SetInformationJobObject", process_id)
    except BaseException as error:
        error.add_note("Job handle retained because creation safety is unverified")
        raise
    return int(handle)


def _windows_assign_process(job_handle: int, process_handle: int, process_id: int) -> None:
    """Assign one suspended Windows process to a Job."""

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    ok = kernel32.AssignProcessToJobObject(
                                        wintypes.HANDLE(job_handle),
                                        wintypes.HANDLE(process_handle),
                                        )
    if not ok:
        raise _windows_error("AssignProcessToJobObject", process_id)


def _windows_resume_process(process: subprocess.Popen[Any]) -> None:
    """Resume a suspended child after its Windows Job owns the process."""

    import ctypes
    from ctypes import wintypes

    ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    result = ntdll.NtResumeProcess(wintypes.HANDLE(process._handle))
    if result != 0:
        raise BoundedSubprocessCleanupError(
                                            f"NtResumeProcess failed for subprocess {process.pid}: {result}"
                                            )


def _windows_terminate_job(job_handle: int, process_id: int) -> None:
    """Terminate one Windows Job."""

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    ok = kernel32.TerminateJobObject(wintypes.HANDLE(job_handle), 1)
    if not ok:
        raise _windows_error("TerminateJobObject", process_id)


def _windows_close_handle(handle: int) -> None:
    """Close one Windows handle."""

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    if not kernel32.CloseHandle(wintypes.HANDLE(handle)):
        raise BoundedSubprocessCleanupError(
            f"CloseHandle failed for job handle: {ctypes.get_last_error()}"
        )


def _windows_error(function: str, process_id: int) -> OSError:
    """Return an operation error with its exact Windows error code."""

    import ctypes

    code = ctypes.get_last_error()
    error = OSError(code, f"{function} failed for subprocess tree {process_id}: {code}")
    error.winerror = code
    return error


def _terminate_posix_group(pid: int) -> None:
    """Terminate a POSIX process group."""

    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(0.2)
    if _process_alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            return


def _process_alive(pid: int) -> bool:
    """Return true when one process ID is still alive."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
