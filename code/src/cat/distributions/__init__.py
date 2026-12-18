"""Probability-law primitives used by CAT estimators."""

from __future__ import annotations

from typing import Any

__all__ = [
    "Distribution",
]


def __getattr__(name: str) -> Any:
    """Implement the getattr   operation for the supplied inputs."""
    if name == "Distribution":
        from .base import Distribution

        return Distribution
    raise AttributeError(f"module 'cat.distributions' has no attribute {name!r}")
