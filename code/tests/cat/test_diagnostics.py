"""CUDA diagnostic reducer and estimator-summary behaviour."""

from __future__ import annotations

from types import SimpleNamespace
import os

import pytest
import torch

from cat.common import CATConfigurationError
from cat.diagnostics import (
    ActiveBudgetDiagnostics,
    DensePathGuard,
    selected_mean_energy_fraction,
    selected_variance_mass,
    summarize_estimator_state,
)
from cat.estimators.base import _EstimatorRuntime
from cat.estimators.zero import ZeroEstimator
from cat.options import EstimatorOptions
from cat.kernels.build import ensure_lowrank_extension_loaded


pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def _load_native() -> None:
    """Load the prepared extension for CUDA diagnostic calls."""
    ensure_lowrank_extension_loaded(".", os.environ["TORCH_EXTENSIONS_DIR"])


def _count(value: int) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int64, device="cuda")


def _selection(prefix: list[int], *, count: int | None = None, capacity: int = 6) -> SimpleNamespace:
    buffer = torch.full((capacity,), 999, dtype=torch.int64, device="cuda")
    if prefix:
        buffer[: len(prefix)] = torch.tensor(prefix, dtype=torch.int64, device="cuda")
    active_count = _count(len(prefix) if count is None else count)
    return SimpleNamespace(
        active_indices=buffer,
        diagnostics=SimpleNamespace(active_count_device=active_count),
    )


def test_selected_variance_mass_reduces_counted_cuda_prefix_in_fp64() -> None:
    variances = torch.tensor([1.0, 2.0, 3.5, 4.5, 99.0], dtype=torch.float32, device="cuda")
    selection = _selection([3, 0, 2], count=2)

    result = selected_variance_mass(variances, selection)

    assert result.is_cuda
    assert result.dtype == torch.float64
    assert torch.allclose(result, torch.tensor(5.5, dtype=torch.float64, device="cuda"))


def test_selected_variance_mass_prefers_selected_candidate_shape_when_available() -> None:
    variances = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device="cuda")
    selection = SimpleNamespace(
        active_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda"),
        diagnostics=SimpleNamespace(
            active_count_device=_count(4),
            flat_indices_selected=torch.tensor([2], dtype=torch.int64, device="cuda"),
            selected_index_count_device=_count(1),
        ),
    )

    result = selected_variance_mass(variances, selection)

    assert torch.equal(result, torch.tensor(3.0, dtype=torch.float64, device="cuda"))


def test_selected_mean_energy_fraction_uses_full_domain_denominator() -> None:
    selected = torch.tensor([2.0, 4.0, 999.0], dtype=torch.float32, device="cuda")
    dormant = torch.tensor([1.0, 3.0, 999.0], dtype=torch.float32, device="cuda")
    fraction, applicable = selected_mean_energy_fraction(
        torch.tensor([0, 1, 2], device="cuda"),
        _count(2),
        selected,
        torch.tensor([0, 1, 2], device="cuda"),
        dormant,
        _count(2),
        torch.zeros((), dtype=torch.int32, device="cuda"),
        torch.zeros((), dtype=torch.int32, device="cuda"),
    )

    assert fraction.is_cuda
    assert fraction.dtype == torch.float64
    assert bool(applicable.item())
    assert torch.allclose(fraction, torch.tensor(20.0 / 30.0, dtype=torch.float64, device="cuda"))


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("cpu_values", "CUDA tensor"),
        ("malformed_selection", "malformed"),
        ("negative_count", "outside the index-buffer capacity"),
        ("out_of_range", "outside the reduced tensor domain"),
        ("nonfinite_selected", "non-finite"),
    ),
)
def test_selected_variance_mass_fails_loudly(case: str, message: str) -> None:
    values = torch.ones(4, device="cuda")
    selection: object = _selection([0], capacity=4)
    if case == "cpu_values":
        values = torch.ones(4)
    elif case == "malformed_selection":
        selection = SimpleNamespace(active_indices=torch.arange(4, dtype=torch.int64, device="cuda"))
    elif case == "negative_count":
        selection = _selection([0], count=-1, capacity=4)
    elif case == "out_of_range":
        selection = _selection([4], capacity=4)
    elif case == "nonfinite_selected":
        values = torch.tensor([1.0, float("nan"), 3.0, 4.0], device="cuda")
        selection = _selection([1], capacity=4)
    with pytest.raises(CATConfigurationError, match=message):
        selected_variance_mass(values, selection)


def test_selected_mean_energy_fraction_rejects_zero_denominator() -> None:
    selected = torch.zeros(2, dtype=torch.float32, device="cuda")
    dormant = torch.zeros(2, dtype=torch.float32, device="cuda")
    _, applicable = selected_mean_energy_fraction(
        torch.tensor([0, 1], device="cuda"),
        _count(2),
        selected,
        torch.tensor([0, 1], device="cuda"),
        dormant,
        _count(2),
        torch.zeros((), dtype=torch.int32, device="cuda"),
        torch.zeros((), dtype=torch.int32, device="cuda"),
    )
    assert not bool(applicable.item())


@pytest.mark.parametrize(("active_count", "selected", "dormant_count", "dormant", "fraction", "applicable"), (
    (2, [1000., 3.], 1, [4.], 9. / 25., True),
    (2, [1000., 0.], 1, [4.], 0., True),
    (2, [1000., 0.], 1, [0.], 0., False),
    (2, [1000., 0.], 0, [float("nan")], 1., True),
    (2, [0., 0.], 0, [float("nan")], 1., True),
    (0, [float("nan"), float("inf")], 1, [4.], 0., True),
    (0, [float("nan"), float("inf")], 0, [float("nan")], 1., True),
))
def test_candidate_energy_regimes(active_count: int, selected: list[float], dormant_count: int,
                                  dormant: list[float], fraction: float, applicable: bool) -> None:
    """Candidate identity excludes forced energy and preserves the three zero regimes."""
    fraction_out = torch.full((), -1., dtype=torch.float64, device="cuda")
    applicable_out = torch.tensor(not applicable, device="cuda")
    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = torch.zeros_like(selector_status)
    result, valid = selected_mean_energy_fraction(
        torch.tensor([0, 1], device="cuda"), _count(active_count),
        torch.tensor(selected, device="cuda"), torch.tensor([1, 2], device="cuda"),
        torch.tensor(dormant, device="cuda"), _count(dormant_count),
        selector_status, estimator_status, fraction_out, applicable_out,
    )
    assert result is fraction_out and valid is applicable_out
    assert result.item() == pytest.approx(fraction)
    assert valid.item() is applicable
    assert selector_status.item() == estimator_status.item() == 0


@pytest.mark.parametrize("source", ("selected", "dormant"))
@pytest.mark.parametrize("value", (float("nan"), float("inf")))
@pytest.mark.parametrize("preset", ("none", "selector", "estimator"))
def test_nonfinite_energy_clears_stale_outputs_unless_latched(source: str, value: float, preset: str) -> None:
    """New nonfinite errors publish null while preset fatal latches preserve all bytes."""
    selected = torch.tensor([value if source == "selected" else 3.], device="cuda")
    dormant = torch.tensor([value if source == "dormant" else 4.], device="cuda")
    selector_status = torch.tensor(17 if preset == "selector" else 0, dtype=torch.int32, device="cuda")
    estimator_status = torch.tensor(19 if preset == "estimator" else 0, dtype=torch.int32, device="cuda")
    fraction = torch.tensor(.75, dtype=torch.float64, device="cuda")
    applicable = torch.tensor(True, device="cuda")
    inputs = (selected, dormant)
    input_before = tuple(tensor.view(torch.uint8).clone() for tensor in inputs)
    outputs = (fraction, applicable, selector_status, estimator_status)
    output_before = tuple(tensor.reshape(-1).view(torch.uint8).clone() for tensor in outputs)
    selected_mean_energy_fraction(
        torch.tensor([1], device="cuda"), _count(1), selected,
        torch.tensor([1, 2], device="cuda"), dormant, _count(1),
        selector_status, estimator_status, fraction, applicable,
    )
    for tensor, before in zip(inputs, input_before, strict=True):
        assert torch.equal(tensor.view(torch.uint8), before)
    if preset == "none":
        assert fraction.item() == 0.0
        assert applicable.item() is False
        assert selector_status.item() == (723 if source == "selected" else 0)
        assert estimator_status.item() == (724 if source == "dormant" else 0)
    else:
        for tensor, before in zip(outputs, output_before, strict=True):
            assert torch.equal(tensor.reshape(-1).view(torch.uint8), before)


class _SummaryEstimator:
    def __init__(self) -> None:
        self.dimension = 3
        self.observation_count_device = torch.tensor(7, dtype=torch.int64, device="cuda")
        self.factor_width = torch.tensor(2, dtype=torch.int32, device="cuda")
        self.state = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")

    def psd_report(self) -> dict[str, object]:
        return {
            "rank_projection_block_fidelity": torch.tensor(1, dtype=torch.uint8, device="cuda"),
            "fatal_estimator_status": torch.tensor(0, dtype=torch.int32, device="cuda"),
            "observe_i64": torch.tensor([10, 11], dtype=torch.int64, device="cuda"),
        }

    def summary_metrics(self) -> dict[str, object]:
        return {"retained_history_rows": 3, "optional_value": None}


def test_history_report_counters_survive_lre_report_migration() -> None:
    """Real History report methods preserve counters from coherent CUDA report state."""
    from cat.estimators.history_svd_ridge import HistorySVDRidgeEstimator
    estimator = object.__new__(HistorySVDRidgeEstimator)
    estimator.dimension = 8
    estimator.device = torch.device("cuda")
    estimator.history_length = 4
    estimator.rank = 1
    estimator.ridge = 1e-6
    estimator.X = torch.zeros((4, 8), dtype=torch.float32, device="cuda")
    estimator.X[0].copy_(torch.arange(8, device="cuda", dtype=torch.float32))
    estimator.X[1].copy_(estimator.X[0] + 1)
    estimator.M = torch.zeros((4, 8), dtype=torch.bool, device="cuda")
    estimator.M[:2].fill_(True)
    estimator._next_row = 2
    estimator._retained_rows = 2
    estimator._observation_count = 2
    estimator._history_numerical_rank_device = torch.zeros((), dtype=torch.int64, device="cuda")
    estimator.fatal_estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")
    before = (estimator.X.clone(), estimator.M.clone())
    torch.cuda.synchronize()
    report = estimator.report()
    assert report["estimator_name"] == "history_svd_ridge"
    assert report["estimator_role"] == "ablation"
    assert report["exact_observation_count_min"] == 2
    assert report["fatal_estimator_status"] == 0
    assert estimator._psd_report()["exact_observation_count_min"] == 2
    assert estimator.report()["exact_observation_count_quantiles"] == (2.0, 2.0, 2.0)
    summary = summarize_estimator_state(estimator)
    assert summary.observation_count == 2
    assert summary.counters["retained_history_rows"] == 2
    assert summary.counters["exact_observation_count_min"] == 2
    assert summary.counters["history_length"] == 4
    assert summary.counters["history_numerical_rank"] == 0
    assert torch.equal(estimator.X, before[0])
    assert torch.equal(estimator.M, before[1])


def test_summarize_estimator_state_uses_reports_and_state_digest() -> None:
    estimator = _SummaryEstimator()

    before = summarize_estimator_state(estimator)
    estimator.state.add_(1.0)
    after = summarize_estimator_state(estimator)

    assert before.observation_count == 7
    assert before.factor_width == 2
    assert before.psd_valid is None
    assert "retained_history_rows" not in before.counters
    assert "fatal_estimator_status" not in before.counters
    assert before.state_digest != after.state_digest
    with pytest.raises(TypeError):
        before.counters["retained_history_rows"] = 99


def test_summarize_estimator_state_preserves_missing_optional_values() -> None:
    summary = summarize_estimator_state(
        ZeroEstimator(
            4,
            options=EstimatorOptions(name="zero"),
            runtime=_EstimatorRuntime(device=torch.device("cuda")),
        )
    )

    assert summary.observation_count == 0
    assert summary.factor_width is None
    assert summary.psd_valid is None
    assert summary.counters == {}
    assert len(summary.state_digest) == 64


def test_dense_path_guard_returns_defensive_cuda_records() -> None:
    """Audit record access cannot mutate the guard's retained evidence."""

    guard = object.__new__(DensePathGuard)
    guard._cuda_api_records = ({"kind": "launch", "metadata": {"count": 1}},)
    records = guard.cuda_api_records()
    records[0]["metadata"]["count"] = 2
    assert guard._cuda_api_records[0]["metadata"]["count"] == 1
