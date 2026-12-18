"""CPU arithmetic references, not native LowRank execution tests."""

from fractions import Fraction
import math
from pathlib import Path
import struct

import pytest
import torch


@pytest.mark.parametrize("active", [[0, 2, 4], list(range(6))])
def test_block_stale_recurrence_matches_signed_core(active: list[int]) -> None:
    """Compare dense and signed representations using factual FP32 inputs."""
    diagonal = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.float32)
    factors = torch.tensor([[1, 0], [0.5, 0], [2, 0], [-1, 0],
                            [0.25, 0], [1.5, 0]], dtype=torch.float32)
    mean = torch.tensor([0.5, 1, -1, 2, 0, 3], dtype=torch.float32)
    observation = torch.tensor([1.5, -2, 4, 1, 2, 5], dtype=torch.float32)[active]
    delta = (observation.double() - mean[active].double()).float().double()
    old = torch.diag(diagonal.double()) + factors.double() @ factors.double().T
    n_minus, n_plus = 3, 4
    alpha, kappa = n_minus / n_plus, n_minus / n_plus**2
    inactive = [i for i in range(6) if i not in active]
    target = old.clone()
    target[active, :] = old[active, :]
    target[torch.tensor(active)[:, None], torch.tensor(active)] = (
        alpha * old[torch.tensor(active)[:, None], torch.tensor(active)]
        + kappa * torch.outer(delta, delta)
    )
    raw_d = diagonal.double().clone()
    raw_d[active] *= alpha
    selected = torch.zeros_like(factors)
    selected[active] = factors[active]
    innovation = torch.zeros(6, dtype=torch.float32)
    innovation[active] = delta.float()
    w = torch.cat((factors, selected, innovation[:, None]), dim=1).double()
    j = torch.diag(torch.tensor([1, 1, -(1-alpha), -(1-alpha), kappa], dtype=torch.float64))
    signed = torch.diag(raw_d) + w @ j @ w.T
    torch.testing.assert_close(signed, target, rtol=0, atol=1e-12)
    torch.testing.assert_close(signed[active][:, active], target[active][:, active], rtol=0, atol=1e-12)
    if inactive:
        torch.testing.assert_close(signed[active][:, inactive], old[active][:, inactive], rtol=0, atol=1e-12)
        torch.testing.assert_close(signed[inactive][:, inactive], old[inactive][:, inactive], rtol=0, atol=1e-12)
    assert torch.count_nonzero(w[:, 1]) == 0
    assert torch.count_nonzero(w[:, 3]) == 0
    assert n_plus == n_minus + 1


def test_cancellation_and_single_fp32_cast() -> None:
    """Compare exact binary differences and their single FP32 candidate cast."""
    reported_raw = float("5562937239441.1")
    reported_mass = float("5562936174450.0625")
    pairs = [(reported_raw, reported_mass)]
    pairs.extend((2.0**40 + difference, 2.0**40)
                 for difference in (999999.875, 1000000.0, 1000000.125))
    for raw, mass in pairs:
        exact = Fraction.from_float(raw) - Fraction.from_float(mass)
        assert Fraction.from_float(raw - mass) == exact
        rounded = struct.unpack("f", struct.pack("f", float(exact)))[0]
        assert torch.tensor(float(exact), dtype=torch.float32).item() == rounded
    assert float(Fraction.from_float(reported_raw) - Fraction.from_float(reported_mass)) == 1064991.037109375
    rounded_neighbours = [struct.unpack("f", struct.pack("f", raw - mass))[0]
                          for raw, mass in pairs[1:]]
    assert rounded_neighbours == [999999.875, 1000000.0, 1000000.125]
    assert [value <= 1000000.0 for value in rounded_neighbours] == [True, True, False]


@pytest.mark.parametrize("zero_innovation", [False, True])
def test_query_woodbury_matches_dense_reference(zero_innovation: bool) -> None:
    """Compare dense and Woodbury solves with the specified FP32 boundaries."""
    diagonal = torch.tensor([0.25, 2, 3, 4], dtype=torch.float32)
    factors = torch.tensor([[1, 0.5], [0.5, 1], [2, -1], [1, 2]], dtype=torch.float32)
    mean = torch.tensor([1, -1, 2, 0.5], dtype=torch.float32)
    before = (diagonal.clone(), factors.clone(), mean.clone())
    active, dormant = [0, 1], [2, 3]
    g = mean[active].clone() if zero_innovation else torch.tensor([2.25, -0.25], dtype=torch.float32)
    innovation = (g.double() - mean[active].double()).float()
    u = factors[active].double()
    d = diagonal[active].double().clamp(0.5, 10.0) + 0.125
    covariance = torch.diag(d) + u @ u.T
    cross = factors[dormant].double() @ u.T
    assert torch.count_nonzero(cross) > 0
    dense_q = u.T @ torch.linalg.solve(covariance, innovation.double())
    inverse_d = 1 / d
    small = torch.eye(2, dtype=torch.float64) + u.T @ (inverse_d[:, None] * u)
    q = torch.linalg.solve(small, u.T @ (inverse_d * innovation.double()))
    torch.testing.assert_close(q, dense_q, rtol=1e-13, atol=1e-13)
    correction = factors[dormant] @ q.float()
    dense_correction = factors[dormant] @ dense_q.float()
    torch.testing.assert_close(correction, dense_correction, rtol=0, atol=0)
    output = (mean[dormant].double() + correction.double()).float()
    if zero_innovation:
        torch.testing.assert_close(output, mean[dormant], rtol=0, atol=0)
    for actual, saved in zip((diagonal, factors, mean), before):
        assert torch.equal(actual, saved)


@pytest.mark.parametrize("value,accepted", [(999999.875, True), (1000000.0, True),
                                            (1000000.125, False), (-1.0, False),
                                            (float('nan'), False), (float('inf'), False)])
def test_candidate_diagonal_reference_atomicity(value: float, accepted: bool) -> None:
    """Model candidate validation and atomic commit without executing a kernel."""
    committed = {"count": 3, "mean": (1.0, 2.0), "diagonal": (1.0, 2.0),
                 "factors": ((1.0, 0.0), (0.5, 0.0)), "width": 1,
                 "projection_count": 4, "rescue_count": 2}
    before = committed.copy()
    candidate = {"count": 4, "mean": (2.0, 3.0), "diagonal": (value, 2.0),
                 "factors": ((2.0, 0.0), (1.0, 0.0)), "width": 1,
                 "projection_count": 5, "rescue_count": 2}
    valid = math.isfinite(value) and 0 <= value <= 1000000.0
    status = 0 if valid else 11
    if valid:
        committed = candidate.copy()
    assert valid is accepted
    assert status == (0 if accepted else 11)
    assert committed == (candidate if accepted else before)


def test_candidate_guard_source_is_separate_from_reference() -> None:
    """Inspect source guard and guarded commit without claiming kernel execution."""
    source = Path('src/cat/kernels/cuda/observation.cu').read_text(encoding='utf-8')
    validate = source.split('__global__ void validate_projected_candidate_kernel', 1)[1].split('__global__ void ', 1)[0]
    commit = source.split('__global__ void commit_projected_candidate_kernel', 1)[1].split('__global__ void ', 1)[0]
    assert '!finite_float(diag) || diag < 0.0f || static_cast<double>(diag) > d_max' in validate
    assert 'set_first_error(fatal_estimator_status, 11)' in validate
    assert commit.index('*fatal_estimator_status != 0') < commit.index('mu[row] = candidate_mu[row]')
    launches = source.split('validate_projected_candidate_kernel<<<', 1)[1]
    assert launches.index('commit_projected_candidate_kernel<<<') > 0


def test_rescue_condition_reference_and_failure_precedence() -> None:
    """Account for every configured rescue on diagonal SPD reference matrices."""
    threshold = 1e12
    for maximum in (5e11, 1e12):
        eigenvalues = torch.linalg.eigvalsh(torch.diag(torch.tensor([1.0, maximum], dtype=torch.float64)))
        assert (eigenvalues[-1] / eigenvalues[0]).item() <= threshold
    matrix = torch.diag(torch.tensor([1.0, 2e12], dtype=torch.float64))
    jitter = 1e-6
    attempts = [0.0]
    while jitter <= 1e-2:
        attempts.append(jitter)
        jitter *= 10.0
    assert len(attempts) == 6
    conditions = []
    for amount in attempts:
        candidate = matrix + amount * torch.eye(2, dtype=torch.float64)
        torch.linalg.cholesky(candidate)
        eigenvalues = torch.linalg.eigvalsh(candidate)
        conditions.append((eigenvalues[-1] / eigenvalues[0]).item())
    eigenvalues = torch.linalg.eigvalsh(matrix)
    floor = max(1e-6, torch.finfo(torch.float64).eps * max(eigenvalues[-1].item(), 1.0))
    floored = torch.clamp(eigenvalues, min=floor)
    torch.linalg.cholesky(torch.diag(floored))
    conditions.append((floored[-1] / floored[0]).item())
    assert all(value > threshold for value in conditions)
    factorised = [True] * len(conditions)
    assert (36 if any(factorised) else 35) == 36
    assert (36 if any([False] * len(conditions)) else 35) == 35
    assert (36 if any([False, True, False]) else 35) == 36


def test_rescue_status_source_is_separate_from_reference() -> None:
    """Inspect rescue status precedence without executing native code."""
    source = Path('src/cat/kernels/cuda/estimation.cu').read_text(encoding='utf-8')
    solve = source.split('__global__ void solve_small_system_kernel', 1)[1].split('__global__ void ', 1)[0]
    assert 'kStatusNoFactorisation = 35' in source
    assert 'kStatusIllConditioned = 36' in source
    assert 'any_factorised = any_factorised || factorised' in solve
    assert 'any_factorised ? kStatusIllConditioned : kStatusNoFactorisation' in solve
    assert 'candidate_jitter > jitter_max' in solve
    assert 'used_eigen_floor = fmax(jitter_initial' in solve
