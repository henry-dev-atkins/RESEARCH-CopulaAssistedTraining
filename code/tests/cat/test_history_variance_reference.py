"""CPU reference for the History conditional-variance contract."""

from pathlib import Path

import pytest
import torch

from cat.estimators import history_svd_ridge
from cat.estimators.history_svd_ridge import HistorySVDRidgeEstimator
from cat.options import EstimatorOptions, HistoryOptions, PSDOptions


@pytest.mark.parametrize("ridge,expected", [(1.0, [2.0 / 3.0, 2.0 / 3.0]), (0.5, [0.6, 0.6])])
def test_history_variance_direct_solve(ridge: float, expected: list[float]) -> None:
    """Compare an FP64 direct solve against analytically calculated values."""

    active = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    dormant = torch.eye(2, dtype=torch.float64)
    system = active.T @ active + ridge * torch.eye(2, dtype=torch.float64)
    variance = ridge * (dormant * torch.linalg.solve(system, dormant.T).T).sum(dim=1)
    torch.testing.assert_close(variance, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=1e-12)


def test_history_variance_scaled_inverse_avoids_fp32_unscale_overflow() -> None:
    """A rank-deficient system can have a finite scaled inverse and output."""

    ridge = 1e-40
    system = ridge * torch.eye(2, dtype=torch.float64)
    dormant = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    scaled = ridge * torch.linalg.solve(system, torch.eye(2, dtype=torch.float64))
    variance = ridge * (dormant * torch.linalg.solve(system, dormant.T).T).sum(dim=1)
    torch.testing.assert_close(variance, torch.tensor([5.0], dtype=torch.float64))
    assert torch.isfinite(scaled.float()).all()
    assert torch.isinf((scaled / ridge).float().diagonal()).all()
    empty = dormant[:0]
    assert (ridge * (empty * torch.linalg.solve(system, empty.T).T).sum(dim=1)).numel() == 0


def test_history_variance_rescue_retains_original_ridge() -> None:
    """The accepted system includes jitter while the outer scale remains ridge."""

    ridge, jitter = 0.5, 0.25
    active = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    accepted = active.T @ active + (ridge + jitter) * torch.eye(2, dtype=torch.float64)
    dormant = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    variance = ridge * (dormant * torch.linalg.solve(accepted, dormant.T).T).sum(dim=1)
    torch.testing.assert_close(variance, torch.tensor([14.0 / 33.0], dtype=torch.float64))


@pytest.mark.cuda
def test_history_solve_uses_actual_accepted_rescue_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare both production solves with the actual selected CPU rescue factor."""

    estimator = object.__new__(HistorySVDRidgeEstimator)
    estimator.dimension = 2
    estimator.ridge = 0.5
    estimator._ridge_jitter_values = torch.tensor([0.0, 0.25, 0.5], dtype=torch.float32)
    estimator._ridge_jitters_host = (0.0, 0.25, 0.5)
    estimator._ridge_identity = torch.eye(2, dtype=torch.float32)
    estimator._ridge_candidates = torch.empty((3, 2, 2), dtype=torch.float32)
    estimator._ridge_factors = torch.empty((3, 2, 2), dtype=torch.float32)
    estimator._ridge_info = torch.empty(3, dtype=torch.int32)
    estimator._ridge_success = torch.empty(3, dtype=torch.bool)
    estimator.options = EstimatorOptions(
        name="history_svd_ridge",
        history=HistoryOptions(history_length=4, rank=2, ridge=0.5),
        psd=PSDOptions(on_failure="rescue", jitter_initial=0.25, jitter_multiplier=2.0, jitter_max=0.5),
    )
    monkeypatch.setattr(HistorySVDRidgeEstimator, "_validate_active_factor", staticmethod(lambda factor: None))
    monkeypatch.setattr(history_svd_ridge, "require_cuda_tensor", lambda *args, **kwargs: None)
    cholesky_ex = torch.linalg.cholesky_ex
    factor_ridge = estimator._factor_ridge
    candidates: list[torch.Tensor] = []
    accepted_factors: list[torch.Tensor] = []

    def first_failure(
        matrices: torch.Tensor,
        *,
        check_errors: bool,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inject one failed status and retain real candidate factorisations."""

        factors, info = cholesky_ex(matrices, check_errors=check_errors, out=out)
        candidates.append(matrices.clone())
        assert torch.all(info == 0)
        info = info.clone()
        info[...] = 1
        return factors, info

    def observe_factor(matrix: torch.Tensor) -> torch.Tensor:
        """Record the factor selected by the production rescue method."""

        factor = factor_ridge(matrix)
        accepted_factors.append(factor.clone())
        return factor

    monkeypatch.setattr(torch.linalg, "cholesky_ex", first_failure)
    monkeypatch.setattr(estimator, "_factor_ridge", observe_factor)
    active = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    residual = torch.tensor([2.0], dtype=torch.float32)
    q, scaled_inverse = estimator._solve_active_system(active, residual, return_inverse=True)
    second_inverse = estimator._active_system_inverse(active)

    factor = accepted_factors[0].double()
    accepted = factor @ factor.T
    torch.testing.assert_close(accepted, candidates[0].double(), rtol=1e-6, atol=1e-7)
    assert not torch.allclose(accepted, candidates[1].double())
    torch.testing.assert_close(accepted_factors[1], accepted_factors[0])
    assert not torch.allclose(candidates[1], candidates[0])
    rhs = active.double().T @ residual.double()
    expected_q = torch.linalg.solve(accepted, rhs)
    expected_inverse = estimator.ridge * torch.linalg.solve(accepted, torch.eye(2, dtype=torch.float64))
    torch.testing.assert_close(q.double(), expected_q, rtol=1e-6, atol=1e-7)
    assert scaled_inverse is not None
    torch.testing.assert_close(scaled_inverse.double(), expected_inverse, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(second_inverse.double(), expected_inverse, rtol=1e-6, atol=1e-7)
    dormant = torch.tensor([1.0, 0.0], dtype=torch.float64)
    actual_variance = dormant @ scaled_inverse.double() @ dormant
    expected_variance = estimator.ridge * (dormant @ torch.linalg.solve(accepted, dormant))
    torch.testing.assert_close(actual_variance, expected_variance, rtol=1e-6, atol=1e-7)
    unrescued = candidates[1].double()
    assert not torch.allclose(expected_q, torch.linalg.solve(unrescued, rhs), rtol=1e-4, atol=1e-6)
    assert not torch.allclose(expected_variance, estimator.ridge * (dormant @ torch.linalg.solve(unrescued, dormant)),
                              rtol=1e-4, atol=1e-6)


def test_history_native_contract_consumes_scaled_inverse(repository_root: Path) -> None:
    """The declared native contract consumes the scaled inverse without another ridge."""

    bindings = (repository_root / "src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8")
    cuda = (repository_root / "src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    schema = bindings[bindings.index('"history_svd_conditional_variance_out(Tensor B'):]
    schema = schema[:schema.index('-> ()')]
    kernel = cuda[cuda.index("__global__ void history_svd_conditional_variance_kernel"):]
    kernel = kernel[:kernel.index("__global__ void known_law_prepare_kernel")]
    assert "scaled_active_system_inverse" in schema
    assert "float ridge" not in schema
    assert "conditional_out[position] = value;" in kernel
