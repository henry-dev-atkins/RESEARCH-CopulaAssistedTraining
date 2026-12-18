"""CPU checks for the temporal query dispatch boundary."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch

import cat.estimators.temporal_fill as temporal_fill
from tests.cat.test_temporal_observation_latches_host import _estimator


CASES = (
    (temporal_fill.LastExactEstimator, "last_exact_query_compact_out", ("last_value", "observed")),
    (temporal_fill.CumulativeMeanEstimator, "cumulative_mean_query_compact_out", ("mean",)),
    (temporal_fill.EMAEstimator, "ema_query_compact_out", ("ema", "observed")),
    (temporal_fill.MaxLookbackMeanEstimator, "max_lookback_mean_query_compact_out", ("running_sum", "valid_count")),
)


def test_query_source_has_no_host_read_or_full_domain_work() -> None:
    """The Python query path only validates metadata and dispatches counted inputs."""
    source = inspect.getsource(temporal_fill.TemporalFillEstimator)
    for estimator_type, _, _ in CASES:
        assert estimator_type._query_active is not temporal_fill.TemporalFillEstimator._query_active
        source += inspect.getsource(estimator_type._query_active)
    for forbidden in (".item(", ".cpu(", ".detach(", ".tolist(", "torch._assert_async",
                      "_require_count_in_domain", ".zero_(", "_prediction(",
                      "S[self._positions < n_S]", "active_mask", "A[active_mask]", "g_A[active_mask]"):
        assert forbidden not in source


@pytest.mark.parametrize("estimator_type,operation,state_names", CASES)
def test_query_forwards_counted_operands_and_latches(
    monkeypatch: pytest.MonkeyPatch, estimator_type: type, operation: str, state_names: tuple[str, ...],
) -> None:
    """Real Python dispatch forwards setup-owned buffers to the native boundary."""
    estimator = _estimator(monkeypatch, estimator_type)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(torch.ops.CAT, operation, lambda *args: calls.append(args), raising=False)
    active = torch.arange(4)
    active_count = torch.tensor(2)
    dormant = torch.tensor([1, 3, -99, -99])
    dormant_count = torch.tensor(2)
    exact = torch.ones(4)
    result = estimator.estimate(active, active_count, dormant, dormant_count, exact, step=7)
    assert len(calls) == 1
    operands = calls[0]
    expected = (*(getattr(estimator, name) for name in state_names), active_count, dormant, dormant_count,
                estimator.estimate_out, estimator.fatal_selector_status, estimator.fatal_estimator_status,
                estimator.first_failed_step)
    assert len(operands) == len(expected) + 1
    assert all(value is target for value, target in zip(operands, expected))
    assert operands[-1] == 7
    assert result.values is estimator.estimate_out
