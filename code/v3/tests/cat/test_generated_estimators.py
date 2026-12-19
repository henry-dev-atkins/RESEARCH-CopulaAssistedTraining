"""Generated-gradient estimator contract tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import inspect
import tomllib

import pytest
import torch

pytestmark = pytest.mark.cuda

from cat.estimators import known_law, warmup_historical_mean
from cat.estimators.base import _EstimatorRuntime as EstimatorRuntime
from cat.estimators.known_law import KnownLawConditionalEstimator
from cat.estimators.warmup_historical_mean import WarmupHistoricalMeanEstimator
from cat.options import AnalyticGaussianOptions, EstimatorOptions
from cat.step import CATStep


def test_known_law_native_ops_are_registered(repository_root: Path) -> None:
    """Known-law uses declared native compact conditional operations."""

    bindings = (repository_root / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    cuda = (repository_root / "src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")

    assert "known_law_conditional_prepare_out" in bindings
    assert "known_law_conditional_finalize_out" in bindings
    assert "known_law_prepare_kernel" in cuda
    assert "known_law_finalize_kernel" in cuda


def test_known_law_configs_use_zero_warmup_and_declared_protocols(repository_root: Path) -> None:
    """Analytic known-law rows use no fitted warmup trajectory."""

    paths = sorted(
        path
        for path in (repository_root / "configs" / "paper-suite").rglob("experiment.toml")
        if "ideal_conditional" in path.as_posix()
        and "synthetic_gradient_" in path.as_posix()
    )
    assert len(paths) == 9
    for path in paths:
        with path.open("rb") as handle:
            document = tomllib.load(handle)
        assert document["CAT"]["estimator"]["name"] == "known_law_conditional"
        assert document["CAT"]["warmup_steps"] == 0


def _disable_native_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_law.build, "ensure_lowrank_extension_loaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(known_law, "require_registered_ops", lambda *args, **kwargs: None)
    monkeypatch.setattr(warmup_historical_mean.build, "ensure_lowrank_extension_loaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(warmup_historical_mean, "require_registered_ops", lambda *args, **kwargs: None)


def test_warmup_historical_mean_empty_dormant_query_before_frozen_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-active warmup produces empty dormant queries before the mean is frozen."""

    _disable_native_setup(monkeypatch)

    def warmup_mean_observe(mean: torch.Tensor, A: torch.Tensor, n_A: torch.Tensor,
                            g_A: torch.Tensor, next_count: int) -> None:
        count = int(n_A.item())
        indices = A[:count]
        mean.index_copy_(0, indices, mean.index_select(0, indices) +
                         (g_A[:count] - mean.index_select(0, indices)) / next_count)

    def compact_copy(mean: torch.Tensor, S: torch.Tensor, n_S: torch.Tensor,
                     domain_size: torch.Tensor, output: torch.Tensor, *_args: object) -> None:
        del domain_size
        output.zero_()
        count = int(n_S.item())
        output[:count].copy_(mean.index_select(0, S[:count]))

    monkeypatch.setattr(torch.ops.CAT, "warmup_mean_observe_compact_out", warmup_mean_observe, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "compact_indexed_values_copy_out", compact_copy, raising=False)
    estimator = WarmupHistoricalMeanEstimator(
        4,
        options=EstimatorOptions(name="warmup_historical_mean"),
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
            expected_warmup_observations=2,
        ),
    )
    active = torch.arange(4, dtype=torch.int64, device="cuda")
    dormant = torch.arange(4, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(0, dtype=torch.int64, device="cuda")
    exact = torch.zeros(4, dtype=torch.float32, device="cuda")

    result = estimator.estimate(active, active_count, dormant, dormant_count, exact, step=0)

    torch.cuda.synchronize()
    assert result.values is estimator.estimate_out
    assert result.conditional_variance_diag is None
    assert torch.equal(estimator.estimate_out, torch.zeros_like(estimator.estimate_out))


def test_warmup_historical_mean_freezes_count_normalised_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warmup observations form one cumulative mean before sparse prediction."""

    _disable_native_setup(monkeypatch)

    def warmup_mean_observe(mean: torch.Tensor, A: torch.Tensor, n_A: torch.Tensor,
                            g_A: torch.Tensor, next_count: int) -> None:
        count = int(n_A.item())
        indices = A[:count]
        previous = mean.index_select(0, indices)
        mean.index_copy_(0, indices, previous + (g_A[:count] - previous) / next_count)

    def compact_copy(mean: torch.Tensor, S: torch.Tensor, n_S: torch.Tensor,
                     domain_size: torch.Tensor, output: torch.Tensor, *_args: object) -> None:
        del domain_size
        output.zero_()
        count = int(n_S.item())
        output[:count].copy_(mean.index_select(0, S[:count]))

    monkeypatch.setattr(torch.ops.CAT, "warmup_mean_observe_compact_out", warmup_mean_observe, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "compact_indexed_values_copy_out", compact_copy, raising=False)
    estimator = WarmupHistoricalMeanEstimator(
        4,
        options=EstimatorOptions(name="warmup_historical_mean"),
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
            expected_warmup_observations=2,
        ),
    )
    active = torch.arange(4, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    first = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda")
    second = torch.tensor([3.0, 4.0, 5.0, 6.0], device="cuda")

    estimator.observe(active, active_count, first, step=0)
    estimator.observe(active, active_count, second, step=1)
    dormant = torch.tensor([1, 3, 0, 0], dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    result = estimator.estimate(active, active_count, dormant, dormant_count, first, step=2)

    torch.cuda.synchronize()
    assert estimator.frozen
    assert torch.allclose(estimator.mean, torch.tensor([2.0, 3.0, 4.0, 5.0], device="cuda"))
    assert torch.allclose(result.values[:2], torch.tensor([3.0, 5.0], device="cuda"))

    frozen_before = estimator.mean.clone()
    sparse_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    estimator.observe(active, sparse_count, torch.full((4,), 99.0, device="cuda"), step=2)
    assert torch.equal(estimator.mean, frozen_before)


def test_warmup_historical_mean_owns_no_covariance_or_conditional_fit_state() -> None:
    """The ablation exposes only its frozen mean and warmup progress."""

    source = inspect.getsource(WarmupHistoricalMeanEstimator)
    assert "variance_score_available = False" in source
    assert "def variance(" not in source
    assert "def variance_at(" not in source
    for forbidden in ("covariance", "conditional_variance", "pair_support", "fit_state"):
        assert forbidden not in source


def test_frozen_mean_route_keeps_exact_active_and_estimated_dormant_sources() -> None:
    """CAT applies current exact values to active coordinates and the estimate only to dormant ones."""

    source = inspect.getsource(CATStep._apply_update)
    assert 'source="exact"' in source
    assert 'source="estimated"' in source
    assert "active_values=self._geometry.exact_values" in inspect.getsource(CATStep._prepare_update)


def test_known_law_result_preserves_requested_conditional_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Known-law exposes the borrowed conditional variance buffer when requested."""

    _disable_native_setup(monkeypatch)
    options = SimpleNamespace(
        analytic_gaussian=SimpleNamespace(
            covariance=torch.eye(4, dtype=torch.float32, device="cuda"),
        ),
    )
    estimator = KnownLawConditionalEstimator(
        4,
        options=options,
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
                conditional_variance=True,
            write_conditional_variance=True,
        ),
    )

    result = estimator._result(estimator.estimate_out)

    assert result.conditional_variance_diag is estimator.conditional_out


def test_known_law_accepts_typed_analytic_gaussian_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public typed law is converted to the estimator's CUDA covariance."""

    _disable_native_setup(monkeypatch)
    covariance = tuple(
        tuple(1.0 if row == column else 0.0 for column in range(64))
        for row in range(64)
    )
    options = EstimatorOptions(
        name="known_law_conditional",
        analytic_gaussian=AnalyticGaussianOptions(
            mean=tuple(0.0 for _ in range(64)),
            covariance=covariance,
        ),
    )

    estimator = KnownLawConditionalEstimator(
        64,
        options=options,
        runtime=EstimatorRuntime(device=torch.device("cuda")),
    )

    assert estimator.covariance.device.type == "cuda"
    assert tuple(estimator.covariance.shape) == (64, 64)
    assert torch.equal(estimator.marginal_variance, torch.ones(64, device="cuda"))


def test_known_law_observe_does_not_write_estimate_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observation validates inputs without copying marginal variance into estimates."""

    _disable_native_setup(monkeypatch)
    options = SimpleNamespace(
        analytic_gaussian=SimpleNamespace(
            covariance=torch.eye(4, dtype=torch.float32, device="cuda"),
        ),
    )
    estimator = KnownLawConditionalEstimator(
        4,
        options=options,
        runtime=EstimatorRuntime(device=torch.device("cuda")),
    )
    covariance_before = estimator.covariance.clone()
    assert not hasattr(estimator, "observation_count_device")
    estimator.estimate_out.fill_(7.0)
    active = torch.arange(4, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    exact = torch.zeros(4, dtype=torch.float32, device="cuda")

    estimator.observe(active, active_count, exact, step=3)

    torch.cuda.synchronize()
    assert torch.equal(estimator.estimate_out, torch.full_like(estimator.estimate_out, 7.0))
    assert torch.equal(estimator.covariance, covariance_before)
    assert not hasattr(estimator, "observation_count_device")


def test_ideal_synthetic_arm_uses_stateless_analytic_conditional_estimator() -> None:
    """The ideal arm owns fixed Gaussian state and does not fit trajectory observations."""

    source = inspect.getsource(KnownLawConditionalEstimator)
    assert "observation_count_device" not in source
    assert "warmup" not in source.lower()
    assert "self.covariance" in source
    assert "known_law_conditional" in source
