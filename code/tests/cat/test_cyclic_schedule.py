"""Pure cyclic schedule contracts for the CAT selector fast path."""

import pytest

from cat.selectors.base import cyclic_unit_schedule, random_unit_schedule


def test_cyclic_schedule_matches_rotating_unit_order() -> None:
    rows = cyclic_unit_schedule(
        coordinate_costs=(4, 4, 4, 4),
        candidate_budget=8,
        selector_seed=0,
        warmup_steps=1,
        planned_steps=5,
    )

    assert rows == (
        (0, 1, 2, 3),
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
    )


@pytest.mark.parametrize("budget", [0, 17])
def test_cyclic_schedule_rejects_invalid_coordinate_budget(budget: int) -> None:
    with pytest.raises(ValueError, match="candidate_budget"):
        cyclic_unit_schedule(
            coordinate_costs=(4, 4, 4, 4),
            candidate_budget=budget,
            selector_seed=0,
            warmup_steps=0,
            planned_steps=1,
        )


def test_random_schedule_matches_seeded_native_key_order() -> None:
    """The setup schedule must preserve the native SplitMix64 ordering."""

    assert random_unit_schedule(
        coordinate_costs=(2, 1, 3),
        candidate_budget=3,
        selector_seed_by_step=(0, 1, 2),
        warmup_steps=1,
    ) == ((0, 1, 2), (0, 2), (0, 2))
