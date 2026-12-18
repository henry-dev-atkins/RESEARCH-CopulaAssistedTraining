"""Small helpers for evaluating explicit notebook configuration lists."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import TypeVar

from experiments.outputs import ExistingResultError


T = TypeVar("T")


def run_explicit_configs(
    config_paths: Iterable[str],
    run_one: Callable[[str], T],
) -> tuple[dict[str, T], dict[str, str]]:
    """Run every supplied config and retain failures for aggregate reporting.

    Args:
        config_paths: Explicit config paths already owned by the notebook.
        run_one: One-config runner. It must not discover or add configurations.

    Returns:
        Successful results and failure messages keyed by the original path.

    Assumptions:
        Each call is an independent fresh-worker transaction.
    """

    results: dict[str, T] = {}
    failures: dict[str, str] = {}
    for config_path in config_paths:
        try:
            results[config_path] = run_one(config_path)
        except Exception as error:
            failures[config_path] = f"{type(error).__name__}: {error}"
    return results, failures


def raise_notebook_failures(failures: Mapping[str, str]) -> None:
    """Raise one readable error after all explicit notebook configs finish."""

    if not failures:
        return
    details = "\n".join(
        f"- {config_path}: {message}"
        for config_path, message in failures.items()
    )
    message = f"{len(failures)} notebook configuration(s) failed:\n{details}"
    first_message = next(iter(failures.values()))
    if first_message.startswith("FileNotFoundError:"):
        raise FileNotFoundError(message)
    if first_message.startswith("JSONDecodeError:"):
        raise json.JSONDecodeError(message, "", 0)
    if first_message.startswith("ExistingResultError:"):
        raise ExistingResultError(message)
    if first_message.startswith("ValueError:"):
        raise ValueError(message)
    if first_message.startswith("TypeError:"):
        raise TypeError(message)
    if first_message.startswith("KeyError:"):
        raise KeyError(message)
    raise RuntimeError(message)
