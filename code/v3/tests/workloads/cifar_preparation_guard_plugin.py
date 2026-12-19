"""Guard the CIFAR preparation host validation session."""

from __future__ import annotations

import socket
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest


class GuardTrip(AssertionError):
    """Report an operation forbidden during host validation."""


_expected_probe = False
_expected: list[str] = []
_unexpected: list[str] = []


def _reject(name: str) -> None:
    """Record and reject one guarded operation before it executes."""
    (_expected if _expected_probe else _unexpected).append(name)
    raise GuardTrip(f"CIFAR host guard blocked {name}")


def _audit(event: str, args: tuple[Any, ...]) -> None:
    """Block network and process audit events for the complete session."""
    if event == "socket.__new__" and args[1] in (socket.AF_INET, socket.AF_INET6):
        _reject(event)
    elif event in {"socket.getaddrinfo", "socket.connect", "socket.sendto", "subprocess.Popen",
                   "os.system", "os.spawn", "os.exec", "os.posix_spawn"}:
        _reject(event)


sys.addaudithook(_audit)


def _block_build(*args: Any, **kwargs: Any) -> None:
    """Reject a PyTorch extension build before it starts."""
    _reject("torch extension build")


def _probe(name: str, operation: Callable[[], Any], expected_event: str) -> None:
    """Check one trap without allowing the protected operation to run."""
    global _expected_probe
    start = len(_expected)
    _expected_probe = True
    try:
        try:
            operation()
        except GuardTrip:
            pass
        else:
            raise AssertionError(f"CIFAR host guard did not block {name}")
    finally:
        _expected_probe = False
    if _expected[start:] != [expected_event]:
        raise AssertionError(f"CIFAR host guard recorded the wrong event for {name}")


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session: pytest.Session) -> None:
    """Install build traps and check the host and audit guards."""
    import torch
    from torch.utils import cpp_extension

    if getattr(session.config, "_cat_host_guard", None) is None:
        raise AssertionError("CIFAR host CUDA guard is not installed")
    if torch.cuda.is_available.__name__ != "_host_cuda_unavailable":
        raise AssertionError("CIFAR host CUDA availability guard is not active")
    cpp_extension.load = _block_build
    cpp_extension.load_inline = _block_build
    cpp_extension.BuildExtension.build_extensions = _block_build
    _probe("internet socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM), "socket.__new__")
    _probe("DNS", lambda: socket.getaddrinfo(None, 0), "socket.getaddrinfo")
    _probe("subprocess", lambda: subprocess.Popen([""]), "subprocess.Popen")
    _probe("extension load", lambda: cpp_extension.load(), "torch extension build")
    _probe("extension load_inline", lambda: cpp_extension.load_inline(), "torch extension build")
    _probe("extension build_extensions", lambda: cpp_extension.BuildExtension.build_extensions(),
           "torch extension build")
    print("CIFAR host guards installed; six self-checks passed")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the session if tested code attempted a forbidden operation."""
    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    terminal.write_line(f"CIFAR host guards at session-finish: self-checks={len(_expected)} unexpected={len(_unexpected)}")
    if _unexpected:
        terminal.write_line(f"CIFAR host guard blocked: {_unexpected}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
