"""Check held-out fixed-row geometry before diagnostic evaluation."""

from dataclasses import replace
from typing import Any

import pytest

from experiments.config import load_and_validate_config
from experiments.workloads.mnist import CATConfigurationError, MNISTLinear, _build_linear_geometry, _heldout_active_set


@pytest.fixture
def geometry() -> Any:
    """Build the real CPU linear model and its declared parameter geometry."""

    config = load_and_validate_config("configs/test-suite/heldout_linear_mnist/producer/experiment.toml")
    return _build_linear_geometry(MNISTLinear(), config)


def test_rejects_overlapping_rows(geometry: Any) -> None:
    """Reject a repeated row even when both declared costs are correct."""

    units = list(geometry.units)
    units[1] = replace(units[1], flat_indices=units[0].flat_indices)
    with pytest.raises(CATConfigurationError):
        _heldout_active_set(replace(geometry, units=tuple(units)))


def test_rejects_incomplete_coverage(geometry: Any) -> None:
    """Reject a row that omits a coordinate despite its declared cost."""

    units = list(geometry.units)
    units[1] = replace(units[1], flat_indices=units[1].flat_indices[:-1])
    with pytest.raises(CATConfigurationError):
        _heldout_active_set(replace(geometry, units=tuple(units)))


def test_rejects_wrong_row_membership_with_complete_coverage(geometry: Any) -> None:
    """Reject exchanged biases even when all coordinates remain covered once."""

    units = list(geometry.units)
    first, second = units[:2]
    units[0] = replace(first, flat_indices=(*first.flat_indices[:-1], second.flat_indices[-1]))
    units[1] = replace(second, flat_indices=(*second.flat_indices[:-1], first.flat_indices[-1]))
    with pytest.raises(CATConfigurationError):
        _heldout_active_set(replace(geometry, units=tuple(units)))


def test_rejects_out_of_order_unit_ids(geometry: Any) -> None:
    """Reject a row list whose stable IDs are not in ascending order."""

    units = list(geometry.units)
    units[0], units[1] = units[1], units[0]
    with pytest.raises(CATConfigurationError):
        _heldout_active_set(replace(geometry, units=tuple(units)))


def test_unordered_row_indices_produce_sorted_active_and_complement(geometry: Any) -> None:
    """Accept unordered coordinates within each valid row and sort both sets."""

    units = tuple(replace(unit, flat_indices=tuple(reversed(unit.flat_indices))) for unit in geometry.units)
    result = _heldout_active_set(replace(geometry, units=units))
    active = tuple((*range(784), 7840))
    assert result["selected_unit_id"] == "linear_row:0"
    assert result["unit_ids"] == tuple(f"linear_row:{row}" for row in range(10))
    assert result["active_indices"] == active
    active_set = set(active)
    assert result["dormant_indices"] == tuple(index for index in range(7850) if index not in active_set)
    assert result["functional_a_t"] == 0.1
