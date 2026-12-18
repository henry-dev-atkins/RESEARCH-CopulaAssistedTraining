"""Regression coverage for cumulative LowRank query fidelity flags."""

from __future__ import annotations

import pytest

from cat.estimators.lowrank_diagonal import LOWRANK_QUERY_I64_SLOTS
from tests.cat.test_lowrank_native import _direct_query, _estimator, _set_query_state


pytestmark = pytest.mark.cuda


def test_solve_clamp_fraction_fidelity_is_cumulative_across_queries() -> None:
    estimator = _estimator(write_unconditional_variance=False)

    _set_query_state(estimator, clamp_one_active=True)
    _direct_query(
        estimator,
        solve_clamp_fraction_warn=0.1,
        solve_clamp_fraction_fail=0.2,
        d_min=1.0,
    )
    slot = LOWRANK_QUERY_I64_SLOTS["solve_clamp_fraction_fidelity"]
    assert int(estimator.query_i64[slot].item()) == 0

    _set_query_state(estimator, clamp_one_active=False)
    _direct_query(
        estimator,
        solve_clamp_fraction_warn=0.1,
        solve_clamp_fraction_fail=1.0,
        d_min=1.0,
    )
    assert int(estimator.query_i64[slot].item()) == 0
