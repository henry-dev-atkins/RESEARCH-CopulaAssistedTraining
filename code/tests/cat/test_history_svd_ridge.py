"""History-SVD/ridge estimator contract tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.common import CATConfigurationError
from cat.estimators import history_svd_ridge
from cat.estimators.base import _EstimatorRuntime as EstimatorRuntime
from cat.estimators.history_svd_ridge import HistorySVDRidgeEstimator
from cat.options import EstimatorOptions, HistoryOptions, PSDOptions

pytestmark = pytest.mark.cuda


def test_history_svd_native_ops_are_registered(repository_root: Path) -> None:
    """History-SVD uses declared native compact observe and projection operations."""

    bindings = (repository_root / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    cuda = (repository_root / "src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")

    assert "history_svd_observe_compact_out" in bindings
    assert "history_svd_active_projection_out" in bindings
    assert "history_svd_conditional_variance_out" in bindings
    assert "history_svd_observe_kernel" in cuda
    assert "history_svd_active_projection_kernel" in cuda


def test_history_svd_ridge_uses_cholesky_and_declared_failure_policy(repository_root: Path) -> None:
    """The history ridge solve uses Cholesky and fails explicitly without changing estimators."""

    source = (repository_root / "src/cat/estimators/history_svd_ridge.py").read_text(encoding="utf-8")
    factor = source[
        source.index("    def _factor_ridge"):source.index("    def _exact_observation_count_min")
    ]
    fit = source[source.index("    def _solve_active_system"):source.index("    def _fit_history_factor")]
    history_fit = source[source.index("    def _fit_history_factor"):source.index("    def _retained_rank")]

    assert "torch.linalg.cholesky_ex" in factor
    assert "history_svd_ridge_cholesky_failed" in factor
    assert ".item()" not in factor
    assert "torch._assert_async" in factor
    assert ".item()" not in history_fit
    assert "torch._assert_async" in history_fit
    assert "torch.cholesky_solve" in fit
    assert "torch.cholesky_inverse" in fit
    assert "HistorySVDRidgeEstimator(" not in fit


def test_history_svd_ridge_rescues_cholesky_failure_with_declared_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The History ridge solve applies the configured jitter rescue without changing estimator family."""

    estimator = object.__new__(HistorySVDRidgeEstimator)
    estimator.dimension = 3
    estimator.dimension = 2
    estimator._ridge_jitter_values = torch.tensor([0.0, 1.0e-3, 1.0e-2], device="cuda")
    estimator._ridge_identity = torch.eye(2, dtype=torch.float32, device="cuda")
    estimator._ridge_candidates = torch.empty((3, 2, 2), dtype=torch.float32, device="cuda")
    estimator._ridge_factors = torch.empty((3, 2, 2), dtype=torch.float32, device="cuda")
    estimator._ridge_jitters_host = (0.0, 1.0e-3, 1.0e-2)
    estimator._ridge_info = torch.empty((3,), dtype=torch.int64, device="cuda")
    estimator._ridge_success = torch.empty((3,), dtype=torch.bool, device="cuda")
    estimator.options = EstimatorOptions(
        name="history_svd_ridge",
        history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
        psd=PSDOptions(
            on_failure="rescue",
            jitter_initial=1.0e-3,
            jitter_multiplier=10.0,
            jitter_max=1.0e-2,
        ),
    )
    matrix = torch.eye(2, dtype=torch.float32, device="cuda")
    calls: list[torch.Tensor] = []

    def cholesky_ex(candidate: torch.Tensor, *, check_errors: bool, out: tuple[torch.Tensor, torch.Tensor]):
        del check_errors
        calls.append(candidate.detach().clone())
        factors, info = out
        factors.zero_()
        factors.copy_(torch.linalg.cholesky(candidate))
        info.fill_(0)
        return factors, info

    monkeypatch.setattr(torch.linalg, "cholesky_ex", cholesky_ex)

    factor = estimator._factor_ridge(matrix)

    assert len(calls) == 3
    assert calls[0].shape == (2, 2)
    torch.testing.assert_close(calls[1], matrix + 1.0e-3 * torch.eye(2, device="cuda"))
    assert factor.shape == matrix.shape


def test_history_svd_ridge_fit_consumes_current_active_values(repository_root: Path) -> None:
    """History-SVD uses current active values while its fixed ring contract lives in config."""

    source = (repository_root / "src/cat/estimators/history_svd_ridge.py").read_text(encoding="utf-8")
    fit = source[source.index("    def _fit_current"):source.index("    def _fit_history_factor")]
    assert "g_A" in fit
    assert "history_svd_active_projection_out" in fit
    assert "history_svd_conditional_variance_out" in fit

    config = (repository_root / "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed0/experiment.toml").read_text(encoding="utf-8")
    assert "history_length = 256" in config
    assert "rank = 16" in config
    assert "ridge = 1e-06" in config


def test_history_svd_current_fit_passes_g_a_to_native_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The current active values, rather than dormant truth, drive the projection."""

    estimator = object.__new__(HistorySVDRidgeEstimator)
    estimator.dimension = 4
    estimator.ridge = 1.0e-6
    estimator._history_numerical_rank_device = torch.zeros((), dtype=torch.int64, device="cuda")
    estimator._active_factor_compact = (
        torch.zeros((4, 1), dtype=torch.float32, device="cuda"),
    )
    estimator.active_factor = torch.zeros((4, 1), dtype=torch.float32, device="cuda")
    estimator.active_residual = torch.zeros(4, dtype=torch.float32, device="cuda")
    estimator.prediction_out = torch.zeros(4, dtype=torch.float32, device="cuda")
    estimator.mean_out = torch.zeros(4, dtype=torch.float32, device="cuda")
    estimator.write_conditional_variance = False
    estimator._fit_history_factor = lambda: torch.tensor(
        [[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32, device="cuda"
    )
    estimator._solve_active_system = lambda active_factor, active_residual, **kwargs: (
        torch.ones(1, dtype=torch.float32, device="cuda"),
        None,
    )
    captured: dict[str, torch.Tensor] = {}

    def project(
        factor: torch.Tensor,
        mean: torch.Tensor,
        active: torch.Tensor,
        count: torch.Tensor,
        exact: torch.Tensor,
        active_factor: torch.Tensor,
        active_residual: torch.Tensor,
    ) -> None:
        del mean
        selected = active[: int(count.item())]
        captured["exact"] = exact[: selected.numel()].clone()
        active_factor[: selected.numel()].copy_(factor.index_select(0, selected))
        active_residual[: selected.numel()].copy_(exact[: selected.numel()])

    monkeypatch.setattr(
        torch.ops.CAT,
        "history_svd_active_projection_out",
        project,
        raising=False,
    )
    active = torch.tensor([1, 3, 0, 2], dtype=torch.int64, device="cuda")
    exact = torch.tensor([11.0, 23.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    estimator._fit_current(
        active,
        torch.tensor(2, dtype=torch.int64, device="cuda"),
        exact,
        torch.tensor([0, 2, 1, 3], dtype=torch.int64, device="cuda"),
        2,
    )

    torch.testing.assert_close(captured["exact"], exact[:2])
    torch.testing.assert_close(estimator.active_residual[:2], exact[:2])


def test_history_svd_observe_advances_one_ring_row_per_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One committed observation advances the ring exactly once."""

    estimator = object.__new__(HistorySVDRidgeEstimator)
    estimator.dimension = 4
    estimator.history_length = 3
    estimator.X = torch.zeros((3, 4), dtype=torch.float32, device="cuda")
    estimator.M = torch.zeros((3, 4), dtype=torch.bool, device="cuda")
    estimator._next_row = 0
    estimator._retained_rows = 0
    estimator._observation_count = 0

    def observe_out(
        values: torch.Tensor,
        mask: torch.Tensor,
        active: torch.Tensor,
        active_count: torch.Tensor,
        exact: torch.Tensor,
    ) -> None:
        selected = active[: int(active_count.item())]
        values.zero_()
        mask.zero_()
        values[selected] = exact[: selected.numel()]
        mask[selected] = True

    monkeypatch.setattr(
        torch.ops.CAT,
        "history_svd_observe_compact_out",
        observe_out,
        raising=False,
    )
    active = torch.tensor([1, 3, 0, 2], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    exact = torch.tensor([2.0, 4.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    estimator.observe(active, count, exact, step=0)

    assert estimator._next_row == 1
    assert estimator._retained_rows == 1
    assert estimator._observation_count == 1
    torch.testing.assert_close(
        estimator.X[0], torch.tensor([0.0, 2.0, 0.0, 4.0], device="cuda")
    )
    assert estimator.M[0].tolist() == [False, True, False, True]


def test_history_svd_exposes_active_system_solve_and_scaled_inverse() -> None:
    """The active-system helpers return q and the ridge-scaled K inverse."""

    estimator = object.__new__(HistorySVDRidgeEstimator)
    estimator.dimension = 3
    estimator.ridge = 1.0e-6
    estimator.options = EstimatorOptions(
        name="history_svd_ridge",
        history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
        psd=PSDOptions(),
    )
    estimator._factor_ridge = lambda K: torch.linalg.cholesky(K)
    active_factor = torch.tensor(
        [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]],
        dtype=torch.float32,
        device="cuda",
    )
    residual = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")

    q, scaled_inverse = estimator._solve_active_system(
        active_factor,
        residual,
        return_inverse=True,
    )
    system = active_factor.transpose(0, 1).matmul(active_factor)
    system.diagonal().add_(estimator.ridge)
    expected_q = torch.linalg.solve(system, active_factor.transpose(0, 1).matmul(residual))
    expected_inverse = estimator.ridge * torch.linalg.inv(system)
    torch.testing.assert_close(q, expected_q, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(scaled_inverse, expected_inverse, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(
        estimator._active_system_inverse(active_factor),
        expected_inverse,
        rtol=1e-5,
        atol=1e-7,
    )


def test_history_svd_uses_bounded_masked_buffers_without_forbidden_covariance_routes(
    repository_root: Path,
) -> None:
    """History-SVD keeps bounded factors and avoids alternate covariance algorithms."""

    source = (repository_root / "src/cat/estimators/history_svd_ridge.py").read_text(encoding="utf-8")
    assert "torch.zeros((self.history_length, dimension)" in source
    assert "torch.zeros((dimension, self.rank)" in source
    for forbidden in ("pairwise", "matrix completion", "expectation maximization", "co-observation"):
        assert forbidden not in source.lower()
    assert "torch.linalg.svd(C, full_matrices=False)" in source
    assert "torch.where(M, X, self.mean_out.unsqueeze(0))" in source


def _without_native_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(history_svd_ridge.build, "ensure_lowrank_extension_loaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(history_svd_ridge, "require_registered_ops", lambda *args, **kwargs: None)


def test_history_svd_reuses_fit_until_observe_invalidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated queries reuse one fitted history state until observation changes it."""

    _without_native_setup(monkeypatch)
    estimator = HistorySVDRidgeEstimator(
        4,
        options=EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
            psd=PSDOptions(),
        ),
        runtime=EstimatorRuntime(device=torch.device("cuda")),
    )
    svd_calls: list[int] = []
    projection_calls: list[int] = []

    def active_projection(B: torch.Tensor, mean: torch.Tensor, active: torch.Tensor, count: torch.Tensor,
                          exact: torch.Tensor, active_factor: torch.Tensor, active_residual: torch.Tensor) -> None:
        del mean
        assert B.is_contiguous()
        assert active_factor.is_contiguous()
        projection_calls.append(estimator._observation_count)
        selected = active[: int(count.detach().cpu().item())]
        active_factor.zero_()
        active_factor[: selected.numel()].copy_(B.index_select(0, selected))
        active_residual.zero_()
        active_residual[: selected.numel()].copy_(exact[: selected.numel()])

    def copy_out(source: torch.Tensor, indices: torch.Tensor, count: torch.Tensor, domain: torch.Tensor,
                 destination: torch.Tensor, fatal: torch.Tensor, first_failed: torch.Tensor, step: int) -> None:
        del domain, fatal, first_failed, step
        selected = indices[: int(count.detach().cpu().item())]
        destination.zero_()
        destination[: selected.numel()].copy_(source.index_select(0, selected))

    original_svd = torch.linalg.svd

    def counted_svd(*args: object, **kwargs: object) -> object:
        svd_calls.append(estimator._observation_count)
        return original_svd(*args, **kwargs)

    estimator._retained_rows = 2
    estimator.X[:2].copy_(
        torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]],
            dtype=torch.float32,
            device="cuda",
        )
    )
    estimator.M[:2].fill_(True)
    history_values_before = estimator.X.clone()
    history_mask_before = estimator.M.clone()
    monkeypatch.setattr(torch.linalg, "svd", counted_svd)
    monkeypatch.setattr(torch.ops.CAT, "history_svd_active_projection_out", active_projection, raising=False)
    monkeypatch.setattr(torch.ops.CAT, "compact_indexed_values_copy_out", copy_out, raising=False)
    active = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    dormant = torch.tensor([2, 3, 0, 1], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    exact = torch.ones(4, dtype=torch.float32, device="cuda")

    estimator.estimate(active, active_count, dormant, dormant_count, exact, step=0)
    estimator.estimate(active, active_count, dormant, dormant_count, exact, step=1)
    estimator._observation_count += 1
    estimator.estimate(active, active_count, dormant, dormant_count, exact, step=2)

    assert svd_calls == [0, 1]
    assert projection_calls == [0, 0, 1]
    torch.testing.assert_close(estimator.X, history_values_before, rtol=0, atol=0)
    torch.testing.assert_close(estimator.M, history_mask_before, rtol=0, atol=0)
    report = estimator.report()
    assert report["estimator_name"] == "history_svd_ridge"
    assert report["estimator_role"] == "ablation"


def test_history_svd_empty_dormant_query_does_not_read_count_to_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty counted query does not synchronise its device count to Python."""

    _without_native_setup(monkeypatch)
    estimator = HistorySVDRidgeEstimator(
        4,
        options=EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
            psd=PSDOptions(),
        ),
        runtime=EstimatorRuntime(device=torch.device("cuda")),
    )
    monkeypatch.setattr(estimator, "_fit_current", lambda *_args, **_kwargs: estimator.prediction_out.zero_())
    monkeypatch.setattr(
        torch.ops.CAT,
        "compact_indexed_values_copy_out",
        lambda source, indices, count, domain, destination, fatal, first_failed, step: destination.zero_(),
        raising=False,
    )
    values = torch.zeros(4, dtype=torch.float32, device="cuda")
    indices = torch.arange(4, dtype=torch.int64, device="cuda")
    count = torch.tensor(4, dtype=torch.int64, device="cuda")
    empty = torch.zeros((), dtype=torch.int64, device="cuda")

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "item", lambda *_args, **_kwargs: pytest.fail("device count read to host"))
        result = estimator.estimate(indices, count, indices, empty, values, step=0)

    assert result.values is estimator.estimate_out
    assert torch.count_nonzero(result.values).item() == 0


def test_history_svd_preserves_conditional_variance_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """History-SVD exposes conditional variance only when requested by runtime."""

    _without_native_setup(monkeypatch)
    estimator = HistorySVDRidgeEstimator(
        4,
        options=EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
            psd=PSDOptions(),
        ),
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
            conditional_variance=True,
            write_conditional_variance=True,
        ),
    )

    assert estimator.write_conditional_variance is True
    result = estimator._result(estimator.conditional_out)
    assert result.conditional_variance_diag is estimator.conditional_out


def test_history_svd_rank_uses_singular_value_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Numerical rank excludes singular values at the specified FP32 tolerance."""

    _without_native_setup(monkeypatch)
    estimator = HistorySVDRidgeEstimator(
        4,
        options=EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
            psd=PSDOptions(),
        ),
        runtime=EstimatorRuntime(device=torch.device("cuda")),
    )
    estimator._retained_rows = 3
    estimator._observation_count = 3
    estimator.X[:3].copy_(
        torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device="cuda",
        )
    )
    estimator.M[:3].fill_(True)

    factor = estimator._fit_history_factor()
    centred = estimator.X[:3] - estimator.X[:3].mean(dim=0)
    _, singular, vh = torch.linalg.svd(centred, full_matrices=False)
    expected = vh[:1].transpose(0, 1) * (singular[:1] / torch.sqrt(torch.tensor(2.0, device="cuda")))

    assert estimator._history_numerical_rank_device.item() == 1
    assert factor.shape == (4, 2)
    expected_full = torch.zeros((4, 2), dtype=torch.float32, device="cuda")
    expected_full[:, :1].copy_(expected)
    torch.testing.assert_close(factor, expected_full, rtol=1e-5, atol=1e-6)


def test_history_svd_variance_surfaces_use_the_fitted_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """History variance uses B and the active ridge solve without adding ridge to D."""

    _without_native_setup(monkeypatch)
    estimator = HistorySVDRidgeEstimator(
        4,
        options=EstimatorOptions(
            name="history_svd_ridge",
            history=HistoryOptions(history_length=4, rank=2, ridge=1.0e-6),
            psd=PSDOptions(),
        ),
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
            conditional_variance=True,
            write_conditional_variance=True,
        ),
    )
    estimator._retained_rows = 2
    estimator._observation_count = 2
    estimator.X[:2].copy_(
        torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device="cuda",
        )
    )
    estimator.M[:2].fill_(True)

    def active_projection(
        B: torch.Tensor,
        mean: torch.Tensor,
        active: torch.Tensor,
        count: torch.Tensor,
        exact: torch.Tensor,
        active_factor: torch.Tensor,
        active_residual: torch.Tensor,
    ) -> None:
        n = int(count.item())
        coords = active[:n]
        active_factor.zero_()
        active_factor[:n].copy_(B.index_select(0, coords))
        active_residual.zero_()
        active_residual[:n].copy_(exact[:n] - mean.index_select(0, coords))

    monkeypatch.setattr(
        torch.ops.CAT,
        "history_svd_active_projection_out",
        active_projection,
        raising=False,
    )

    def conditional_variance(
        factor: torch.Tensor,
        inverse: torch.Tensor,
        indices: torch.Tensor,
        count: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        n = int(count.item())
        selected = factor.index_select(0, indices[:n])
        output.zero_()
        output[:n].copy_((selected.matmul(inverse) * selected).sum(dim=1))

    monkeypatch.setattr(
        torch.ops.CAT,
        "history_svd_conditional_variance_out",
        conditional_variance,
        raising=False,
    )
    def copy_out(
        source: torch.Tensor,
        indices: torch.Tensor,
        count: torch.Tensor,
        domain: torch.Tensor,
        destination: torch.Tensor,
        fatal: torch.Tensor,
        first_failed: torch.Tensor,
        step: int,
    ) -> None:
        del domain, fatal, first_failed, step
        n = int(count.item())
        destination.zero_()
        destination[:n].copy_(source.index_select(0, indices[:n]))

    monkeypatch.setattr(
        torch.ops.CAT,
        "compact_indexed_values_copy_out",
        copy_out,
        raising=False,
    )
    active = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    dormant = torch.tensor([3, 0, 1, 2], dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    exact = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    estimator._fit_current(active, count, exact, dormant, dormant_count)

    factor = estimator.history_factor
    expected_unconditional = factor.square().sum(dim=1)
    torch.testing.assert_close(estimator._variance(), expected_unconditional)
    torch.testing.assert_close(
        estimator._variance_at(torch.tensor([0, 3], dtype=torch.int64, device="cuda")),
        expected_unconditional[[0, 3]],
    )
    active_factor = factor.index_select(0, active[:2])
    K = active_factor.transpose(0, 1).matmul(active_factor)
    K.diagonal().add_(estimator.ridge)
    expected_conditional = estimator.ridge * (
        factor.index_select(0, dormant[:2]).matmul(torch.linalg.inv(K))
        * factor.index_select(0, dormant[:2])
    ).sum(dim=1)
    estimator.estimate(active, count, dormant, dormant_count, exact, step=0)
    torch.testing.assert_close(estimator.conditional_out[:2], expected_conditional, rtol=1e-4, atol=1e-12)
    assert torch.all(estimator.conditional_out[:2] >= 0)


def test_history_svd_native_estimate_matches_cpu_variance() -> None:
    """Compare a real fitted History query with an FP64 direct solve on CPU."""

    estimator = HistorySVDRidgeEstimator(
        4,
        options=EstimatorOptions(name="history_svd_ridge",
                                 history=HistoryOptions(history_length=4, rank=2, ridge=0.5),
                                 psd=PSDOptions()),
        runtime=EstimatorRuntime(
            device=torch.device("cuda"),
            conditional_variance=True,
            write_conditional_variance=True,
        ),
    )
    all_indices = torch.arange(4, dtype=torch.int64, device="cuda")
    all_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    for step, row in enumerate(([1., 2., 3., 1.], [2., 0., 1., 4.], [0., 1., 4., 2.], [3., 4., 0., 3.])):
        estimator.observe(all_indices, all_count, torch.tensor(row, device="cuda"), step=step)
    active = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    dormant = torch.tensor([2, 3, 0, 1], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    values = torch.tensor([1., 2., 0., 0.], device="cuda")
    result = estimator.estimate(active, count, dormant, count, values, step=4)
    prediction = result.values.clone()
    factor = estimator.history_factor.cpu().double()
    active_factor = factor[:2]
    dormant_factor = factor[2:]
    system = active_factor.T @ active_factor + 0.5 * torch.eye(2, dtype=torch.float64)
    expected = 0.5 * (dormant_factor * torch.linalg.solve(system, dormant_factor.T).T).sum(dim=1)
    assert torch.all(expected > 0)
    torch.testing.assert_close(result.conditional_variance_diag[:2].cpu().double(), expected, rtol=2e-5, atol=1e-9)
    estimator.write_conditional_variance = False
    mean_only = estimator.estimate(active, count, dormant, count, values, step=5)
    assert mean_only.conditional_variance_diag is None
    torch.testing.assert_close(mean_only.values, prediction)


def test_history_svd_rejects_nonfinite_ridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """History configuration rejects NaN before allocating estimator state."""

    _without_native_setup(monkeypatch)
    with pytest.raises(CATConfigurationError, match="finite and positive"):
        HistorySVDRidgeEstimator(
            4,
            options=SimpleNamespace(
                name="history_svd_ridge",
                history=SimpleNamespace(history_length=4, rank=2, ridge=float("nan")),
            ),
            runtime=EstimatorRuntime(device=torch.device("cuda")),
        )


def test_history_svd_reports_per_coordinate_history_support(
    monkeypatch: pytest.MonkeyPatch,
    repository_root: Path,
) -> None:
    """Under-observed history coordinates use a device-side fail-fast assertion."""

    del monkeypatch
    source = (repository_root / "src/cat/estimators/history_svd_ridge.py").read_text(encoding="utf-8")
    history_fit = source[source.index("    def _fit_history_factor"):source.index("    def _retained_rank")]
    assert "(counts >= 2).all()" in history_fit
    assert "torch._assert_async" in history_fit
    assert ".item()" not in history_fit
