"""Private CAT estimator implementation package."""

from __future__ import annotations

from typing import Any

__all__ = ["Estimator"]


def __getattr__(name: str) -> Any:
    """Implement the getattr   operation for the supplied inputs."""
    if name == "Estimator":
        from .base import Estimator

        return Estimator
    raise AttributeError(f"module 'cat.estimators' has no attribute {name!r}")
