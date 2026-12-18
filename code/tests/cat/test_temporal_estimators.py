"""Temporal-fill estimator behaviour tests."""

from __future__ import annotations

import inspect
import subprocess
import sys

import pytest
import torch

import cat.estimators.temporal_fill as temporal_fill
from cat.estimators.base import _EstimatorRuntime
from cat.estimators.temporal_fill import (
    CumulativeMeanEstimator,
    EMAEstimator,
    LastExactEstimator,
    MaxLookbackMeanEstimator,
)
from cat.options import EstimatorOptions


pytestmark = pytest.mark.cuda


def _count(value: int) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int64, device="cuda")


def _indices(prefix: list[int], *, d: int = 4) -> torch.Tensor:
    buffer = torch.arange(d, dtype=torch.int64, device="cuda")
    buffer[: len(prefix)] = torch.tensor(prefix, dtype=torch.int64, device="cuda")
    return buffer


def test_temporal_fill_estimators_have_no_probability_law_query_surface() -> None:
    """Temporal fills use committed exact state and expose no distribution query."""

    for estimator_type in (
        temporal_fill.TemporalFillEstimator,
        LastExactEstimator,
        CumulativeMeanEstimator,
        EMAEstimator,
        MaxLookbackMeanEstimator,
    ):
        source = inspect.getsource(estimator_type)
        assert "distribution" not in source
        assert "covariance" not in source
    assert "variance_score_available" not in inspect.getsource(temporal_fill.TemporalFillEstimator)


def test_temporal_fill_estimators_cannot_supply_variance_driven_selection() -> None:
    """Temporal-fill ablations expose neither marginal nor conditional variance."""

    for estimator_type in (LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator):
        estimator = _estimator(estimator_type)
        assert estimator.variance_score_available is False
        assert estimator.conditional_variance_available is False
        assert estimator._variance() is None
        assert estimator._variance_at(torch.arange(4, dtype=torch.int64, device="cuda")) is None


def _values(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def _estimator(estimator_type: type[LastExactEstimator], dimension: int = 4) -> LastExactEstimator:
    return estimator_type(
        dimension,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )


def test_last_exact_predict_before_commit() -> None:
    estimator = _estimator(LastExactEstimator)
    S = _indices([0, 1, 2, 3])
    A = _indices([0, 2])

    before = estimator.estimate(A, _count(2), S, _count(4), _values([10.0, 20.0, 0.0, 0.0]), step=0).values.clone()
    estimator.observe(A, _count(2), _values([10.0, 20.0, 0.0, 0.0]), step=0)
    after = estimator.estimate(A, _count(2), S, _count(4), _values([99.0, 99.0, 0.0, 0.0]), step=1).values

    assert before.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert after.tolist() == [10.0, 0.0, 20.0, 0.0]
    assert after.data_ptr() == estimator.estimate_out.data_ptr()


def test_cumulative_mean_per_coordinate_counts() -> None:
    estimator = _estimator(CumulativeMeanEstimator)
    estimator.observe(_indices([0, 1]), _count(2), _values([2.0, 4.0, 0.0, 0.0]), step=0)
    estimator.observe(_indices([0]), _count(1), _values([6.0, 0.0, 0.0, 0.0]), step=1)

    result = estimator.estimate(_indices([0]), _count(1), _indices([0, 1, 2]), _count(3), _values([0.0] * 4), step=2).values

    assert result.tolist() == [4.0, 4.0, 0.0, 0.0]
    assert estimator.count.tolist() == [2, 1, 0, 0]


def test_ema_decay_is_exactly_0p9() -> None:
    estimator = _estimator(EMAEstimator)
    A = _indices([0])
    estimator.observe(A, _count(1), _values([10.0, 0.0, 0.0, 0.0]), step=0)
    estimator.observe(A, _count(1), _values([20.0, 0.0, 0.0, 0.0]), step=1)

    result = estimator.estimate(A, _count(1), _indices([0]), _count(1), _values([0.0] * 4), step=2).values

    assert result[0].item() == pytest.approx(11.0)


def test_max_lookback_mean_window_is_exactly_8() -> None:
    estimator = _estimator(MaxLookbackMeanEstimator)
    A = _indices([0])
    for step in range(9):
        estimator.observe(A, _count(1), _values([float(step + 1), 0.0, 0.0, 0.0]), step=step)

    result = estimator.estimate(A, _count(1), _indices([0]), _count(1), _values([0.0] * 4), step=9).values

    assert result[0].item() == pytest.approx(5.5)
    assert estimator.valid_count[0].item() == 8


def test_temporal_estimators_use_zero_before_first_observation() -> None:
    S = _indices([0, 1, 2, 3])
    for estimator_type in (LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator):
        estimator = _estimator(estimator_type)
        result = estimator.estimate(_indices([0]), _count(1), S, _count(4), _values([9.0] * 4), step=0).values
        assert result.tolist() == [0.0, 0.0, 0.0, 0.0]
        assert estimator._variance() is None
        assert estimator._variance_at(S) is None


def test_temporal_estimators_never_observe_dormant_estimates() -> None:
    estimator = _estimator(LastExactEstimator)
    estimator.observe(_indices([0]), _count(1), _values([1.0, 999.0, 999.0, 999.0]), step=0)

    result = estimator.estimate(_indices([0]), _count(1), _indices([1, 2, 3]), _count(3), _values([0.0] * 4), step=1).values

    assert result.tolist() == [0.0, 0.0, 0.0, 0.0]
    assert estimator.last_value.tolist() == [1.0, 0.0, 0.0, 0.0]


def _without_native_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypass native loading for tests that inspect Python-owned public state."""

    monkeypatch.setattr(temporal_fill.build, "ensure_lowrank_extension_loaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(temporal_fill, "require_registered_ops", lambda *args, **kwargs: None)


def test_temporal_fill_report_publishes_estimator_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Temporal-fill public reports contain estimator-owned identity facts."""

    _without_native_setup(monkeypatch)
    estimator = _estimator(LastExactEstimator)
    report = estimator.report()

    assert report == {"estimator_name": "last_exact", "dimension": 4}


def test_temporal_fill_snapshot_contains_public_state_and_estimator_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Temporal-fill snapshots own state tensors and estimator identity."""

    _without_native_setup(monkeypatch)
    estimator = _estimator(CumulativeMeanEstimator)
    estimator.mean[:2] = torch.tensor([2.0, 4.0], dtype=torch.float32, device="cuda")
    estimator.count[:2] = torch.tensor([1, 1], dtype=torch.int64, device="cuda")

    snapshot = estimator.snapshot_state()

    assert snapshot["format_version"] == "cat_temporal_fill_state_v1"
    assert snapshot["estimator_name"] == "cumulative_mean"
    assert snapshot["dimension"] == 4
    assert snapshot["report"] == {"estimator_name": "cumulative_mean", "dimension": 4}
    assert torch.equal(snapshot["state"]["mean"].cpu(), torch.tensor([2.0, 4.0, 0.0, 0.0]))
    assert torch.equal(snapshot["state"]["count"].cpu(), torch.tensor([1, 1, 0, 0], dtype=torch.int64))


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
def test_temporal_estimators_read_packed_active_values_by_position(estimator_type: type[LastExactEstimator]) -> None:
    """Packed active values are aligned with active rows, not coordinate indices."""

    estimator = _estimator(estimator_type)
    A = _indices([3, 1])
    packed = _values([30.0, 10.0, -1.0, 999.0])

    estimator.observe(A, _count(2), packed, step=0)
    result = estimator.estimate(A, _count(2), _indices([1, 3]), _count(2), _values([0.0] * 4), step=1).values

    assert result.tolist() == [10.0, 30.0, 0.0, 0.0]


def test_temporal_estimator_count_path_has_no_host_scalar_copy() -> None:
    source = inspect.getsource(temporal_fill.TemporalFillEstimator)

    assert "detach()" not in source
    assert ".cpu()" not in source
    assert ".item()" not in source
    assert "S[self._positions < n_S]" not in source
    assert "active_mask" not in source
    assert "A[active_mask]" not in source
    assert "g_A[active_mask]" not in source
    assert "torch._assert_async" not in source


def test_temporal_fill_state_is_per_coordinate_and_not_lre_covariance() -> None:
    """Keep temporal-fill state separate from the global LRE recurrence."""

    source = inspect.getsource(CumulativeMeanEstimator)
    base_source = inspect.getsource(temporal_fill.TemporalFillEstimator)
    assert "self.mean" in source
    assert "self.count" in source
    assert "U_storage" not in source
    assert "observation_count" not in source
    assert "return None" in base_source


def test_ema_has_no_bias_correction_state() -> None:
    """Keep the fixed EMA diagnostic free of Adam-style bias correction."""

    source = inspect.getsource(EMAEstimator)
    assert "bias_correction" not in source
    assert "beta1" not in source
    assert "beta2" not in source


def test_temporal_estimator_invalid_slots_do_not_touch_coordinate_zero() -> None:
    estimator = _estimator(LastExactEstimator)
    A = _indices([0, 2])
    A[2:] = 0
    S = _indices([1, 3])
    S[2:] = 0
    packed = _values([5.0, 7.0, 99.0, 99.0])

    estimator.observe(A, _count(2), packed, step=0)
    result = estimator.estimate(A, _count(2), S, _count(2), _values([0.0] * 4), step=1).values

    assert estimator.last_value.tolist() == [5.0, 0.0, 7.0, 0.0]
    assert result.tolist() == [0.0, 0.0, 0.0, 0.0]


def test_temporal_estimator_invalid_count_latches_without_state_change() -> None:
    """An invalid count reports a device failure without committing state."""
    estimator = _estimator(LastExactEstimator)
    before = estimator.snapshot_state()["state"]
    estimator.observe(_indices([0]), _count(-1), _values([0.0] * 4), step=0)
    after = estimator.snapshot_state()["state"]
    assert estimator.fatal_estimator_status.item() == 4
    assert estimator.first_failed_step.item() == 0
    assert all(torch.equal(before[key], after[key]) for key in before)
