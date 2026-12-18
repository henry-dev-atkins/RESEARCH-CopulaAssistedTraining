"""Host arithmetic discriminators for C307, without native execution."""

from pathlib import Path
import tomllib

import torch


def _settings() -> tuple[float, float, float, int, float, float]:
    """Read and verify the saved C307 rank, bounds, ridge and tolerances."""
    path = Path('configs/test-suite/mnist_mlp/cat_ar0p1_lre_r8_random_gradient_cpp/experiment.toml')
    with path.open('rb') as source:
        config = tomllib.load(source)
    lowrank = config['CAT']['estimator']['lowrank']
    psd = config['CAT']['estimator']['psd']
    values = (psd['d_min'], psd['d_max'], lowrank['projection_ridge'],
              lowrank['r_max'], lowrank['eig_abs_tol'], lowrank['eig_tol'])
    assert values == (1e-8, 1e6, 1e-6, 8, 1e-12, 1e-4)
    return values


def test_c307_configured_woodbury_boundaries() -> None:
    """Compare configured small and dense solves, including their FP32 boundaries."""
    d_min, d_max, ridge, rank, _, _ = _settings()
    factors = torch.zeros((4, rank), dtype=torch.float32)
    factors[:, 0] = torch.tensor([0.01, 0.02, 100.0, -50.0])
    factors[:, 1] = torch.tensor([0.0, 0.0, 0.5, 1.0])
    mean = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32)
    for diagonal, observation in (
        (torch.tensor([2.0, 3.0, 4.0, 5.0]), mean[:2].clone()),
        (torch.tensor([2.0, 3.0, 4.0, 5.0]), torch.tensor([2.0, -0.5])),
        (torch.tensor([0.0, 2e-8, 4.0, 5.0]), torch.tensor([2.0, -0.5])),
    ):
        saved = (diagonal.clone(), factors.clone(), mean.clone(), observation.clone())
        innovation = (observation.double() - mean[:2].double()).float()
        active = factors[:2].double()
        cross = factors[2:].double() @ active.T
        assert torch.count_nonzero(cross) > 0
        clamped = diagonal[:2].double().clamp(d_min, d_max)
        solve_diag = clamped + ridge
        dense = torch.diag(solve_diag) + active @ active.T
        dense_q = active.T @ torch.linalg.solve(dense, innovation.double())
        inverse = 1.0 / solve_diag
        small = torch.eye(rank, dtype=torch.float64) + active.T @ (inverse[:, None] * active)
        q = torch.linalg.solve(small, active.T @ (inverse * innovation.double()))
        torch.testing.assert_close(q, dense_q, rtol=1e-10, atol=1e-10)
        output = (mean[2:].double() + (factors[2:] @ q.float()).double()).float()
        dense_output = (mean[2:].double() + (factors[2:] @ dense_q.float()).double()).float()
        torch.testing.assert_close(output, dense_output, rtol=1e-6, atol=1e-6)
        if torch.count_nonzero(innovation) == 0:
            assert torch.equal(output, mean[2:])
        if diagonal[0] == 0:
            assert clamped[0] == d_min and clamped[1] > d_min
            assert (clamped != diagonal[:2].double()).float().mean() == 0.5
            assert torch.max(torch.abs(output - mean[2:])) > 1000
            no_ridge = torch.diag(clamped) + active @ active.T
            no_ridge_q = active.T @ torch.linalg.solve(no_ridge, innovation.double())
            assert torch.max(torch.abs(no_ridge_q - dense_q)) > 0.01
        for actual, before in zip((diagonal, factors, mean, observation), saved):
            assert torch.equal(actual, before)


def _retained(values: torch.Tensor, rank: int, absolute: float, relative: float) -> int:
    """Return the qualifying prefix after the complete boundary-tie rule."""
    positive = values[(values > absolute) & (values > relative * max(values[0].item(), 0.0))]
    count = min(rank, positive.numel())
    if positive.numel() > rank and count:
        tied = lambda a, b: abs(a - b) <= absolute + relative * max(abs(a), abs(b))
        if tied(positive[rank - 1].item(), positive[rank].item()):
            while count > 0 and tied(positive[count - 1].item(), positive[count].item()):
                count -= 1
    return count


def test_c307_signed_projection_boundaries() -> None:
    """Compare block-stale and signed targets, then independent PSD projections."""
    _, _, _, rank, absolute, relative = _settings()
    dimension = 19
    assert 2 * rank + 1 < dimension
    alpha, kappa = 0.75, 3.0 / 16.0
    diagonal = torch.full((dimension,), 0.001, dtype=torch.float32)
    distinct = torch.zeros((dimension, rank), dtype=torch.float32)
    distinct[torch.arange(rank), torch.arange(rank)] = torch.arange(8, 0, -1).float()
    tied = torch.zeros_like(distinct)
    tied[torch.arange(rank), torch.arange(rank)] = 1.0
    sparse = torch.zeros_like(distinct)
    sparse[0, 0] = sparse[10, 0] = 1.0
    for name, factors, active, delta in (
        ('full_distinct', distinct, torch.arange(dimension), torch.nn.functional.one_hot(torch.tensor(8), dimension).float()),
        ('full_tie', tied, torch.arange(dimension), 2.0 * torch.nn.functional.one_hot(torch.tensor(8), dimension).float()),
        ('sparse_indefinite', sparse, torch.arange(9), torch.zeros(dimension)),
    ):
        full = active.numel() == dimension
        mask = torch.zeros(dimension, dtype=torch.bool)
        mask[active] = True
        dormant = torch.arange(dimension)[~mask]
        old = torch.diag(diagonal.double()) + factors.double() @ factors.double().T
        target = old.clone()
        target[active[:, None], active] = (alpha * old[active[:, None], active]
                                          + kappa * torch.outer(delta[active].double(), delta[active].double()))
        raw_diagonal = diagonal.double().clone()
        raw_diagonal[active] *= alpha
        selected = torch.zeros_like(factors)
        selected[active] = factors[active]
        scattered = torch.zeros_like(delta)
        scattered[active] = delta[active]
        basis = torch.cat((factors, torch.zeros_like(factors) if full else selected,
                           scattered[:, None]), dim=1)
        signature = torch.tensor(([alpha] * rank + [0.0] * rank if full else
                                  [1.0] * rank + [-(1.0 - alpha)] * rank) + [kappa], dtype=torch.float64)
        signed = (basis.double() * signature) @ basis.double().T
        torch.testing.assert_close(torch.diag(raw_diagonal) + signed, target, rtol=0, atol=1e-12)
        torch.testing.assert_close(target[active[:, None], active],
                                   alpha * old[active[:, None], active] + kappa * torch.outer(delta[active].double(), delta[active].double()),
                                   rtol=0, atol=1e-12)
        if not full:
            assert torch.count_nonzero(old[active[:, None], dormant]) > 0
            torch.testing.assert_close(target[active[:, None], dormant], old[active[:, None], dormant])
            torch.testing.assert_close(target[dormant[:, None], dormant], old[dormant[:, None], dormant])
            assert torch.linalg.eigvalsh(target)[0] < -0.1
            omitted = signature.clone()
            omitted[rank:2 * rank] = 0
            assert torch.max(torch.abs((basis.double() * omitted) @ basis.double().T - signed)) > 0.1

        q, r = torch.linalg.qr(basis, mode='reduced')
        core = (r.double() * signature) @ r.double().T
        core = (core + core.T) * 0.5
        values, vectors = torch.linalg.eigh(core)
        order = torch.arange(values.numel() - 1, -1, -1)
        values, vectors = values[order], vectors[:, order]
        count = _retained(values, rank, absolute, relative)
        coefficient = (vectors[:, :count] * torch.sqrt(values[:count])).float()
        candidate = torch.zeros((dimension, rank), dtype=torch.float32)
        candidate[:, :count] = q @ coefficient
        actual_factor = candidate.double() @ candidate.double().T
        dense_values, dense_vectors = torch.linalg.eigh(signed)
        dense_values, dense_vectors = dense_values.flip(0), dense_vectors.flip(1)
        dense_count = _retained(dense_values, rank, absolute, relative)
        assert count == dense_count
        expected_factor = (dense_vectors[:, :count] * dense_values[:count]) @ dense_vectors[:, :count].T
        torch.testing.assert_close(actual_factor, expected_factor, rtol=1e-5, atol=2e-5)
        remainder = target.diag() - actual_factor.diag()
        candidate_diagonal = remainder.clamp_min(0).float()
        reconstructed = torch.diag(candidate_diagonal.double()) + actual_factor
        reference_diagonal = (target.diag() - expected_factor.diag()).clamp_min(0).float()
        reference_covariance = torch.diag(reference_diagonal.double()) + expected_factor
        torch.testing.assert_close(reconstructed, reference_covariance, rtol=1e-5, atol=2e-5)
        expected_marginal = remainder.clamp_min(0).float().double() + actual_factor.diag()
        torch.testing.assert_close(reconstructed.diag(), expected_marginal, rtol=0, atol=1e-12)
        assert torch.count_nonzero(candidate[:, count:]) == 0
        if name == 'full_distinct':
            assert (values > absolute).sum() > rank and count == rank
        elif name == 'full_tie':
            assert (values > absolute).sum() > rank and count == 0
        else:
            assert (values < -absolute).any()
            projected_count = (remainder < 0).sum().item()
            projected_mass = (-remainder).clamp_min(0).sum().item()
            assert projected_count > 0 and projected_mass > 0
            assert torch.isfinite(candidate_diagonal).all()


def test_c307_retained_tied_projector() -> None:
    """Compare a retained tied eigenspace with its known coordinate projector."""
    _, _, _, rank, absolute, relative = _settings()
    dimension = 19
    assert 2 * rank + 1 < dimension
    alpha = 0.75
    factors = torch.zeros((dimension, rank), dtype=torch.float32)
    factors[torch.arange(4), torch.arange(4)] = torch.tensor([4.0, 2.0, 2.0, 1.0])
    basis = torch.cat((factors, torch.zeros_like(factors),
                       torch.zeros((dimension, 1), dtype=torch.float32)), dim=1)
    signature = torch.tensor([alpha] * rank + [0.0] * rank + [3.0 / 16.0],
                             dtype=torch.float64)
    q, r = torch.linalg.qr(basis, mode='reduced')
    core = (r.double() * signature) @ r.double().T
    values, vectors = torch.linalg.eigh((core + core.T) * 0.5)
    values, vectors = values.flip(0), vectors.flip(1)
    expected_spectrum = torch.tensor([12.0, 3.0, 3.0, 0.75] + [0.0] * 13,
                                     dtype=torch.float64)
    torch.testing.assert_close(values, expected_spectrum, rtol=0, atol=1e-12)
    assert values[1] == values[2] and values[2] > values[3] > 0
    assert values[3] > absolute and values[3] > relative * values[0]
    assert values[4] == 0 and values[rank - 1] == values[rank] == 0

    retained = _retained(values, rank, absolute, relative)
    assert retained == 4
    coefficient = (vectors[:, :retained] * torch.sqrt(values[:retained])).float()
    candidate = torch.zeros((dimension, rank), dtype=torch.float32)
    candidate[:, :retained] = q @ coefficient
    assert torch.count_nonzero(candidate[:, retained:]) == 0

    expected_tied = torch.zeros((dimension, dimension), dtype=torch.float64)
    expected_tied[1, 1] = expected_tied[2, 2] = 3.0
    expected_full = expected_tied.clone()
    expected_full[0, 0], expected_full[3, 3] = 12.0, 0.75
    tied_factors = candidate[:, 1:3].double()
    tied_projector = tied_factors @ tied_factors.T
    full_projector = candidate.double() @ candidate.double().T
    assert torch.count_nonzero(expected_tied) == 2
    torch.testing.assert_close(tied_projector, expected_tied, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(full_projector, expected_full, rtol=1e-6, atol=1e-6)

    rotation = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=torch.float64)
    rotated = tied_factors @ rotation
    assert torch.max(torch.abs(rotated - tied_factors)) > 0.1
    torch.testing.assert_close(rotated @ rotated.T, expected_tied, rtol=1e-6, atol=1e-6)
    missing_direction = tied_factors[:, :1] @ tied_factors[:, :1].T
    assert torch.max(torch.abs(missing_direction - expected_tied)) > 1.0
