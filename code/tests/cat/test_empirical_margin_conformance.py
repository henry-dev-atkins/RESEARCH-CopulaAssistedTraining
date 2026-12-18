"""Known-answer conformance for the immutable empirical-margin map."""

from __future__ import annotations

import numpy as np
import pytest

from cat.distributions.empirical import EmpiricalMargin


def test_empirical_margin_midrank_ties_endpoints_and_inverse() -> None:
    margin = EmpiricalMargin.fit([1.0, 1.0, 3.0, 5.0])
    np.testing.assert_array_equal(margin.values, np.array([1.0, 1.0, 3.0, 5.0]))
    np.testing.assert_allclose(margin.probabilities, [0.125, 0.375, 0.625, 0.875])
    assert margin.variance == pytest.approx(2.75)
    assert margin.values.flags.writeable is False
    assert margin.probabilities.flags.writeable is False

    np.testing.assert_allclose(
        margin.forward([-10.0, 1.0, 2.0, 4.0, 10.0]),
        [0.125, 0.125, 0.5, 0.75, 0.875],
    )
    np.testing.assert_allclose(
        margin.inverse([0.0, 0.125, 0.25, 0.5, 0.75, 1.0]),
        [1.0, 1.0, 1.0, 2.0, 4.0, 5.0],
    )


def test_empirical_margin_rejects_empty_nonfinite_and_nonfinite_queries() -> None:
    with pytest.raises(ValueError, match="finite observation"):
        EmpiricalMargin.fit([])
    with pytest.raises(ValueError, match="finite observation"):
        EmpiricalMargin.fit([1.0, np.nan])
    margin = EmpiricalMargin.fit([0.0, 1.0])
    with pytest.raises(ValueError, match="forward query"):
        margin.forward([np.inf])
    with pytest.raises(ValueError, match="inverse query"):
        margin.inverse([np.nan])


def test_empirical_margin_endpoint_rules_precede_tied_extrema() -> None:
    margin = EmpiricalMargin.fit([0.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(margin.forward([0.0, 1.0]), [0.125, 0.875])


def test_empirical_margin_forbids_extrapolation_at_both_map_boundaries() -> None:
    margin = EmpiricalMargin.fit([2.0, 4.0, 8.0])

    np.testing.assert_allclose(margin.forward([-100.0, 100.0]), [1.0 / 6.0, 5.0 / 6.0])
    np.testing.assert_allclose(margin.inverse([-1.0, 2.0]), [2.0, 8.0])
