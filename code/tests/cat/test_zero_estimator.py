"""Zero estimator logical-zero semantics."""

from __future__ import annotations

import pytest
import torch

from cat.estimators.base import _EstimatorRuntime
from cat.estimators.zero import ZeroEstimator
from cat.options import EstimatorOptions


pytestmark = pytest.mark.cuda


def test_zero_estimator_returns_logical_none_without_native_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    estimator = ZeroEstimator(
        6,
        options=EstimatorOptions(name="zero"),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )
    A = torch.arange(6, dtype=torch.int64, device="cuda")
    S = torch.arange(6, dtype=torch.int64, device="cuda")
    n_A = torch.tensor(3, dtype=torch.int64, device="cuda")
    n_S = torch.tensor(3, dtype=torch.int64, device="cuda")
    g_A = torch.ones(6, dtype=torch.float32, device="cuda")

    class _Forbidden:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"Zero must not call native op {name}")

    monkeypatch.setattr(torch.ops, "CAT", _Forbidden(), raising=False)
    result = estimator.estimate(A, n_A, S, n_S, g_A, step=0)
    assert result.values is None
    assert result.semantics == "logical_zero"
    estimator.observe(A, n_A, g_A, step=0)
    assert estimator._variance() is None
    assert estimator._psd_report() is None
    assert estimator.variance_score_available is False
    assert estimator.conditional_variance_available is False


def test_zero_estimator_has_no_fit_state_after_estimate_and_observe() -> None:
    """Zero remains an unfitted literal sentinel throughout the estimator lifecycle."""

    estimator = ZeroEstimator(
        6,
        options=EstimatorOptions(name="zero"),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )
    A = torch.arange(6, dtype=torch.int64, device="cuda")
    n_A = torch.tensor(3, dtype=torch.int64, device="cuda")
    g_A = torch.ones(6, dtype=torch.float32, device="cuda")

    estimator.estimate(A, n_A, A, torch.tensor(3, dtype=torch.int64, device="cuda"), g_A, step=0)
    estimator.observe(A, n_A, g_A, step=0)

    assert estimator.snapshot_state() == {}
    assert estimator.report() == {
        "variance_score_available": False,
        "conditional_variance_available": False,
    }


def test_zero_estimator_reports_no_conditional_unconditional_or_gain_products() -> None:
    """Logical-zero estimation exposes no numerical uncertainty products."""

    estimator = ZeroEstimator(
        6,
        options=EstimatorOptions(name="zero"),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )

    report = estimator.report()

    assert report == {
        "variance_score_available": False,
        "conditional_variance_available": False,
    }
    assert all(name not in report for name in ("conditional_variance", "unconditional_variance", "rao_blackwell_gain"))
