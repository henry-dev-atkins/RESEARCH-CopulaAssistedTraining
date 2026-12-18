"""CUDA temporal counted query and fatal-latch contract checks."""

from __future__ import annotations

import pytest
import torch

from cat.estimators.base import _EstimatorRuntime
from cat.estimators.temporal_fill import (
    CumulativeMeanEstimator,
    EMAEstimator,
    LastExactEstimator,
    MaxLookbackMeanEstimator,
)
from cat.options import EstimatorOptions


pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
def test_zero_dormant_query_preserves_output_capacity(estimator_type: type) -> None:
    """A zero counted query performs no entry writes, including its suffix."""

    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = estimator_type(
        4,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda"), fatal_selector_status=selector_status),
    )
    estimator.estimate_out.fill_(37)
    active = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    dormant = torch.full((4,), -999, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(0, dtype=torch.int64, device="cuda")
    values = torch.zeros(4, dtype=torch.float32, device="cuda")

    result = estimator.estimate(active, active_count, dormant, dormant_count, values, step=0)

    assert result.values is estimator.estimate_out
    assert torch.equal(result.values, torch.full_like(result.values, 37))


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
@pytest.mark.parametrize("active_count,dormant_count", [(-1, 0), (5, 0), (0, -1), (0, 5)])
def test_invalid_counts_latch_failure_without_query_writes(
    estimator_type: type, active_count: int, dormant_count: int,
) -> None:
    """Invalid device counts latch the first step and leave output untouched."""

    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = estimator_type(
        4,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda"), fatal_selector_status=selector_status),
    )
    estimator.estimate_out.fill_(37)
    indices = torch.full((4,), -999, dtype=torch.int64, device="cuda")
    values = torch.zeros(4, dtype=torch.float32, device="cuda")
    estimator.estimate(
        indices, torch.tensor(active_count, dtype=torch.int64, device="cuda"),
        indices, torch.tensor(dormant_count, dtype=torch.int64, device="cuda"),
        values, step=5,
    )

    assert estimator.fatal_estimator_status.item() != 0
    assert estimator.first_failed_step.item() == 5
    assert selector_status.item() == 0
    assert torch.equal(estimator.estimate_out, torch.full_like(estimator.estimate_out, 37))


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
@pytest.mark.parametrize("failed_latch", ["selector", "estimator"])
def test_existing_fatal_status_preserves_query_and_observation(
    estimator_type: type, failed_latch: str,
) -> None:
    """A preset fatal latch cannot be replaced or permit later state changes."""

    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = estimator_type(
        4,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda"), fatal_selector_status=selector_status),
    )
    estimator.estimate_out.fill_(37)
    estimator.first_failed_step.fill_(2)
    if failed_latch == "selector":
        selector_status.fill_(3)
    else:
        estimator.fatal_estimator_status.fill_(4)
    indices = torch.arange(4, dtype=torch.int64, device="cuda")
    count = torch.tensor(4, dtype=torch.int64, device="cuda")
    values = torch.full((4,), 7.0, dtype=torch.float32, device="cuda")
    before = estimator.snapshot_state()["state"]

    estimator.estimate(indices, count, indices, count, values, step=5)
    estimator.observe(indices, count, values, step=5)

    after = estimator.snapshot_state()["state"]
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert estimator.first_failed_step.item() == 2
    assert selector_status.item() == (3 if failed_latch == "selector" else 0)
    assert estimator.fatal_estimator_status.item() == (4 if failed_latch == "estimator" else 0)
    assert torch.equal(estimator.estimate_out, torch.full_like(estimator.estimate_out, 37))


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
@pytest.mark.parametrize("active", [[1, 2, 8, -999], [2, 1, 2, -999]])
def test_invalid_observation_does_not_partially_mutate(
    estimator_type: type, active: list[int],
) -> None:
    """A late invalid or duplicate active coordinate invalidates the whole observation."""

    estimator = estimator_type(
        4,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )
    indices = torch.tensor(active, dtype=torch.int64, device="cuda")
    count = torch.tensor(3, dtype=torch.int64, device="cuda")
    values = torch.tensor([1.0, 2.0, 3.0, 0.0], device="cuda")
    before = estimator.snapshot_state()["state"]

    estimator.observe(indices, count, values, step=7)

    after = estimator.snapshot_state()["state"]
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert estimator.fatal_estimator_status.item() != 0
    assert estimator.first_failed_step.item() == 7


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
def test_query_uses_counted_dormant_order_and_preserves_suffix(estimator_type: type) -> None:
    """The counted dormant prefix gathers committed values in the supplied order."""

    estimator = estimator_type(
        4,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )
    active = torch.tensor([2, 0, -999, -999], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    values = torch.tensor([7.0, 3.0, 0.0, 0.0], device="cuda")
    estimator.observe(active, count, values, step=0)
    estimator.estimate_out.fill_(37)
    dormant = torch.tensor([0, 2, -999, -999], dtype=torch.int64, device="cuda")

    result = estimator.estimate(active, count, dormant, count, values, step=1)

    assert torch.equal(result.values, torch.tensor([3.0, 7.0, 37.0, 37.0], device="cuda"))


@pytest.mark.parametrize(
    "estimator_type",
    [LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator],
)
def test_repeated_step_reuses_query_storage_without_stale_validation(estimator_type: type) -> None:
    """A repeated step number may reuse the same counted buffers safely."""

    estimator = estimator_type(
        4,
        options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda")),
    )
    active = torch.tensor([2, 0, -999, -999], dtype=torch.int64, device="cuda")
    dormant = torch.tensor([0, 2, -999, -999], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    values = torch.tensor([7.0, 3.0, 0.0, 0.0], device="cuda")
    estimator.observe(active, count, values, step=0)
    estimator.estimate(active, count, dormant, count, values, step=1)
    dormant[:2] = torch.tensor([2, 0], dtype=torch.int64, device="cuda")

    result = estimator.estimate(active, count, dormant, count, values, step=1)

    assert estimator.fatal_estimator_status.item() == 0
    assert torch.equal(result.values[:2], torch.tensor([7.0, 3.0], device="cuda"))
