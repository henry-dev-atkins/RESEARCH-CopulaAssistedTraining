"""Inject a caught guard violation during a selected pytest shutdown phase."""

from __future__ import annotations

import os
import socket

from cifar_preparation_guard_plugin import GuardTrip


def _attempt(mode: str) -> None:
    """Check that the network guard rejects a late DNS operation."""
    if os.environ.get("CIFAR_GUARD_LATE_CONTROL") != mode:
        return
    try:
        socket.getaddrinfo(None, 0)
    except GuardTrip:
        print(f"CIFAR late guard caught: {mode}")
    else:
        raise AssertionError("late DNS attempt was not guarded")


def pytest_terminal_summary() -> None:
    """Attempt the guarded operation during terminal reporting."""
    _attempt("terminal")


def pytest_unconfigure() -> None:
    """Attempt the guarded operation during pytest unconfiguration."""
    _attempt("unconfigure")
