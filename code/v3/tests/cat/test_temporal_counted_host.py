"""Host checks for the temporal counted-query contract."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import cat.estimators.temporal_fill as temporal_fill
import cat.flops as flops
import pytest
import torch

from cat.flops import LowRankFlopFactError, complete_linear_step_flops
from experiments.config import load_and_validate_config
from experiments.workloads.mnist import _linear_image_flop_provider, estimator_options
from cat.estimators.base import _EstimatorRuntime
from cat.options import EstimatorOptions


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("estimator_type", [
    temporal_fill.LastExactEstimator,
    temporal_fill.CumulativeMeanEstimator,
    temporal_fill.EMAEstimator,
    temporal_fill.MaxLookbackMeanEstimator,
])
def test_temporal_selector_latch_is_persistent(
    monkeypatch: pytest.MonkeyPatch, supplied: bool, estimator_type: type,
) -> None:
    """Setup retains the supplied selector latch or allocates one persistent latch."""

    real_zeros = torch.zeros
    real_full = torch.full
    real_tensor = torch.tensor

    def host_allocation(factory: object):
        def allocate(*args: object, **kwargs: object):
            kwargs["device"] = "cpu"
            return factory(*args, **kwargs)
        return allocate

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(temporal_fill.build, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(temporal_fill, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(torch, "zeros", host_allocation(real_zeros))
    monkeypatch.setattr(torch, "full", host_allocation(real_full))
    monkeypatch.setattr(torch, "tensor", host_allocation(real_tensor))
    selector = real_zeros((), dtype=torch.int32) if supplied else None
    runtime = _EstimatorRuntime(device=torch.device("cuda"), fatal_selector_status=selector)

    estimator = estimator_type(
        4, options=EstimatorOptions(name=estimator_type.method_name), runtime=runtime,
    )

    latch = estimator.fatal_selector_status
    assert latch is estimator.fatal_selector_status
    assert latch is selector if supplied else latch.item() == 0


def test_temporal_query_does_not_clear_capacity_or_construct_full_prediction() -> None:
    """A zero dormant count must not cause full-capacity output work."""

    source = inspect.getsource(temporal_fill.TemporalFillEstimator.estimate)
    assert ".zero_(" not in source
    assert "_prediction(" not in source


def test_temporal_count_validation_does_not_use_async_tensor_assertion() -> None:
    """Device count failures must use a persistent fatal latch."""

    source = inspect.getsource(temporal_fill)
    assert "torch._assert_async" not in source
    assert "_require_count_in_domain" not in source


def test_last_exact_native_checks_observed_device() -> None:
    """The Last Exact state and observed mask must share a CUDA device."""

    source = Path("src/cat/kernels/cpp/estimation.cpp").read_text(encoding="utf-8")
    start = source.index("void last_exact_observe_compact_out(")
    end = source.index("void cumulative_mean_observe_compact_out(", start)
    assert 'require_same_device(last_value, observed, "observed")' in source[start:end]


def test_linear_flop_provider_accepts_last_exact_copy() -> None:
    """Last Exact adds no floating arithmetic to an ordinary linear step."""

    result = complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=4,
        active_rows=2,
        estimator="last_exact",
        dense=False,
        bias=True,
        update_rule="sgd",
        mixed_precision_unscale=False,
    )

    assert result.section_flops["estimate_dormant"] == 0
    assert result.section_flops["observe_active"] == 0


@pytest.mark.parametrize(
    ("estimator", "query_flops", "observe_flops"),
    [("cumulative_mean", 0, 6), ("ema", 0, 6), ("max_lookback_mean", 3, 7)],
)
def test_linear_flops_use_recorded_temporal_operation_counts(
    estimator: str, query_flops: int, observe_flops: int,
) -> None:
    """Assign actual query and observation arithmetic to their sections."""

    result = complete_linear_step_flops(
        batch=2, input_width=3, output_width=4, active_rows=2,
        estimator=estimator, dense=False, bias=True, update_rule="sgd",
        mixed_precision_unscale=False, temporal_query_flops=query_flops,
        temporal_observe_flops=observe_flops,
    )

    assert result.section_flops["estimate_dormant"] == query_flops
    assert result.section_flops["observe_active"] == observe_flops
    assert sum(result.section_flops.values()) == result.step_flops


def test_linear_flops_reject_missing_temporal_operation_counts() -> None:
    """Missing realised branch facts cannot be reported as zero work."""

    error_type = getattr(flops, "TemporalFlopFactError", None)
    assert error_type is not None
    assert not issubclass(error_type, LowRankFlopFactError)
    with pytest.raises(error_type, match="temporal"):
        complete_linear_step_flops(
            batch=2, input_width=3, output_width=4, active_rows=2,
            estimator="ema", dense=False, bias=True,
        )


@pytest.mark.parametrize(
    "query_flops,observe_flops,invalid", [(0, 0, False), (0, 6, False),
                                          (None, 6, True), (-1, 6, True), (0, 2**63, True)],
)
def test_linear_provider_routes_temporal_branch_facts(
    query_flops: int | None, observe_flops: int, invalid: bool,
) -> None:
    """The image provider assigns realised temporal arithmetic to each section."""

    config = load_and_validate_config(
        Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    )
    model = SimpleNamespace(linear=torch.nn.Linear(3, 4))
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda step: False),
        estimator=SimpleNamespace(options=estimator_options(config)),
    )
    unit_ids = tuple(f"linear:linear_row:{row}" for row in range(4))
    selection = SimpleNamespace(diagnostics=SimpleNamespace(
        active_count_device=8, selected_unit_ids=unit_ids[:2],
    ))
    kwargs = dict(
        config=config, model=model, coordinate_count=16, unit_ids=unit_ids, step=1, examples=2,
        runtime=runtime, selection=selection, estimate=None,
        flop_facts={"temporal_query_flops": query_flops, "temporal_observe_flops": observe_flops},
    )
    if invalid:
        with pytest.raises(flops.TemporalFlopFactError):
            _linear_image_flop_provider(**kwargs)
        return
    result = _linear_image_flop_provider(**kwargs)

    assert result.section_flops["estimate_dormant"] == query_flops
    assert result.section_flops["observe_active"] == observe_flops


@pytest.mark.parametrize("bad", [-1, 2**63, 1.5, True])
def test_linear_flops_reject_invalid_temporal_operation_counts(bad: object) -> None:
    """Invalid temporal counts are accounting errors, not LowRank failures."""

    with pytest.raises(flops.TemporalFlopFactError, match="temporal"):
        complete_linear_step_flops(
            batch=2, input_width=3, output_width=4, active_rows=2,
            estimator="ema", dense=False, bias=True,
            temporal_query_flops=bad, temporal_observe_flops=0,
        )
