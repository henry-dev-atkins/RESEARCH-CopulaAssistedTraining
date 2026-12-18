"""CPU checks for temporal observation dispatch and failure ownership."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import cat.estimators.temporal_fill as temporal_fill
from cat.estimators.base import _EstimatorRuntime
from cat.options import EstimatorOptions


CASES = (
    (temporal_fill.LastExactEstimator, "last_exact_observe_compact_out"),
    (temporal_fill.CumulativeMeanEstimator, "cumulative_mean_observe_compact_out"),
    (temporal_fill.EMAEstimator, "ema_observe_compact_out"),
    (temporal_fill.MaxLookbackMeanEstimator, "max_lookback_mean_observe_compact_out"),
)


def _estimator(monkeypatch: pytest.MonkeyPatch, estimator_type: type) -> Any:
    """Construct the actual estimator with host allocations and no native loading."""
    real_zeros, real_full, real_tensor = torch.zeros, torch.full, torch.tensor

    def host(factory: Any) -> Any:
        def allocate(*args: Any, **kwargs: Any) -> Any:
            kwargs["device"] = "cpu"
            return factory(*args, **kwargs)
        return allocate

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(temporal_fill.build, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(temporal_fill, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(temporal_fill, "require_cuda_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch, "zeros", host(real_zeros))
    monkeypatch.setattr(torch, "full", host(real_full))
    monkeypatch.setattr(torch, "tensor", host(real_tensor))
    selector = real_zeros((), dtype=torch.int32)
    estimator_status = real_zeros((), dtype=torch.int32)
    return estimator_type(
        4, options=EstimatorOptions(name=estimator_type.method_name),
        runtime=_EstimatorRuntime(device=torch.device("cuda"), fatal_selector_status=selector),
        fatal_status=estimator_status,
    )


@pytest.mark.parametrize("estimator_type,operation", CASES)
def test_observe_does_not_assert_device_count(
    monkeypatch: pytest.MonkeyPatch, estimator_type: type, operation: str,
) -> None:
    """Observation count validation must be performed by the guarded operation."""
    estimator = _estimator(monkeypatch, estimator_type)
    monkeypatch.setattr(torch, "_assert_async", lambda *args: (_ for _ in ()).throw(
        AssertionError("observation called the unguarded count assertion")))
    monkeypatch.setattr(torch.ops.CAT, operation, lambda *args: None, raising=False)
    estimator.observe(torch.arange(4), torch.tensor(4), torch.ones(4), step=7)


@pytest.mark.parametrize("estimator_type,operation", CASES)
def test_observe_forwards_original_latches_and_failure_step(
    monkeypatch: pytest.MonkeyPatch, estimator_type: type, operation: str,
) -> None:
    """The native operation receives the owner's exact statuses and failure facts."""
    estimator = _estimator(monkeypatch, estimator_type)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(torch.ops.CAT, operation, lambda *args: calls.append(args), raising=False)
    estimator.observe(torch.arange(4), torch.tensor(4), torch.ones(4), step=7)
    assert len(calls) == 1
    assert calls[0][-4] is estimator.fatal_selector_status
    assert calls[0][-3] is estimator.fatal_estimator_status
    assert calls[0][-2] is estimator.first_failed_step
    assert calls[0][-1] == 7
