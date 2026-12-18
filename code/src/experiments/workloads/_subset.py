"""Shared schema 1.1 bounded-data subset helpers."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, TypeVar

from cat.common import CATConfigurationError, derive_seed

T = TypeVar("T")

SUBSET_SELECTION = "first_after_seeded_shuffle"


def subset_count(data: Any, key: str, default: int) -> int:
    """Return the configured subset count or the full row count.

    Args:
        data: Validated config data table.
        key: Subset count key, either train_examples or val_examples.
        default: Full prepared row count.

    Returns:
        The positive number of examples to use.

    Raises:
        CATConfigurationError: If a malformed subset table reaches a workload.
    """

    subset = data.subset
    if subset is None:
        return int(default)
    if subset.selection != SUBSET_SELECTION:
        raise CATConfigurationError(
            "data.subset.selection must be 'first_after_seeded_shuffle'"
        )
    value = int(getattr(subset, key))
    if value <= 0 or value > int(default):
        raise CATConfigurationError(f"data.subset.{key} must be in [1, {default}].")
    return value


def subset_indices(
    data: Any,
    key: str,
    default: int,
    *,
    root_seed: int,
    domain: str,
) -> tuple[int, ...]:
    """Return full or seeded-shuffled row indices for one data split.

    Args:
        data: Validated config data table.
        key: Subset count key, either train_examples or val_examples.
        default: Full prepared row count.
        root_seed: Experiment root seed.
        domain: Stable split name for independent subset shuffles.

    Returns:
        Row indices in the chosen subset order.
    """

    count = subset_count(data, key, default)
    if data.subset is None:
        return tuple(range(int(default)))
    indices = list(range(int(default)))
    random.Random(derive_seed(int(root_seed), f"data_subset:{domain}")).shuffle(indices)
    return tuple(indices[:count])


def subset_sequence(values: Sequence[T], indices: Sequence[int]) -> list[T]:
    """Select sequence rows by explicit subset indices.

    Args:
        values: Sequence to subset.
        indices: Row indices from subset_indices.

    Returns:
        Selected rows in the provided order.
    """

    return [values[int(index)] for index in indices]
