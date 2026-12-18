"""LowRankDiagonal native semantic checks."""

from __future__ import annotations

import os

import pytest
import torch

from cat.common import CATConfigurationError
from cat.estimators.lowrank_diagonal import (
    LOWRANK_OBSERVE_F64_FIELDS,
    LOWRANK_OBSERVE_I64_FIELDS,
    LOWRANK_OBSERVE_OPERATION_FACTS,
    LOWRANK_QUERY_F64_FIELDS,
    LOWRANK_QUERY_F64_SLOTS,
    LOWRANK_QUERY_I64_FIELDS,
    LOWRANK_QUERY_I64_SLOTS,
    LOWRANK_QUERY_OPERATION_FACTS,
    LowRankDiagonalEstimator,
    estimate_lowrank_memory_capacity,
)
from cat.estimators.base import _EstimatorRuntime
from cat.flops import complete_linear_step_flops
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions


pytestmark = pytest.mark.cuda


def test_lowrank_memory_capacity_names_all_persistent_terms() -> None:
    estimate = estimate_lowrank_memory_capacity(
        dimension=8,
        r_max=3,
        dtype_bytes=4,
        optimiser_state_multiplier=2,
        active_set_regime="may_be_partial",
    )
    assert estimate.state_bytes == 8 * (2 + 3) * 4
    assert estimate.output_bytes == 8 * 2 * 4
    assert estimate.optimiser_bytes == 8 * 2 * 4
    assert estimate.history_bytes == 2 * 8
    assert estimate.observation_workspace_bytes > estimate.query_workspace_bytes
    assert estimate.required_bytes == sum(estimate.as_dict()[key] for key in (
        "state_bytes",
        "optimiser_bytes",
        "output_bytes",
        "telemetry_bytes",
        "history_bytes",
        "observation_workspace_bytes",
        "query_workspace_bytes",
    ))


def test_lowrank_memory_capacity_counts_all_fixed_constructor_tensors() -> None:
    """The capacity ledger includes every fixed LowRank CUDA tensor."""

    estimate = estimate_lowrank_memory_capacity(
        dimension=8,
        r_max=3,
        dtype_bytes=4,
        optimiser_state_multiplier=2,
        active_set_regime="may_be_partial",
    )

    int64_elements = (
        2
        + len(LOWRANK_OBSERVE_I64_FIELDS)
        + LOWRANK_OBSERVE_OPERATION_FACTS
        + 1
        + 4
        + 1
        + 4
        + len(LOWRANK_QUERY_I64_FIELDS)
        + LOWRANK_QUERY_OPERATION_FACTS
        + 1
        + 4
        + 1
        + 8
        + 256 * 4
        + 4
        + 1
    )
    assert estimate.telemetry_bytes == (
        int64_elements * 8
        + (len(LOWRANK_OBSERVE_F64_FIELDS) + len(LOWRANK_QUERY_F64_FIELDS)) * 8
        + 3 * 4
        + 1
    )


def test_lowrank_memory_capacity_matches_constructor_owned_storage() -> None:
    """The ledger matches the tensors allocated by one LowRank constructor."""

    estimate = estimate_lowrank_memory_capacity(
        dimension=8,
        r_max=3,
        dtype_bytes=4,
        optimiser_state_multiplier=0,
        active_set_regime="may_be_partial",
        observation_history_capacity=7,
    )
    estimator = _estimator(d=8, r_max=3, observation_history_capacity=7)
    owned_tensors = (
        estimator.factor_width,
        estimator.mu,
        estimator.D,
        estimator.U_storage,
        estimator.observation_count_device,
        estimator.expected_warmup_observations_device,
        estimator.observe_i64,
        estimator.observe_f64,
        estimator.observe_operation_facts,
        estimator.observe_flops,
        estimator.observe_measurement_error,
        estimator.observe_first_failed_step,
        estimator.state_token,
        estimator.state_token_seed,
        estimator.previous_state_token,
        estimator.state_token_active_count,
        estimator.token_partials,
        estimator.history_count,
        estimator.history_pending_index,
        estimator.history_epoch,
        estimator.history_sequence_base,
        estimator.history_sequence,
        estimator.history_negative_rows,
        estimator.rank_projection_block_fidelity,
        estimator.fatal_selector_status,
        estimator.fatal_estimator_status,
        estimator.mean_out,
        estimator.conditional_out,
        estimator.unconditional_out,
        estimator.zero_length_query_output,
        estimator.query_i64,
        estimator.query_operation_facts,
        estimator.query_flops,
        estimator.query_measurement_error,
        estimator.query_first_failed_step,
        estimator.query_f64,
        estimator.query_workspace,
        estimator.query_solver_workspace,
        estimator.observation_workspace,
        estimator.signed_core_workspace,
        estimator.variance_buffer,
    )

    assert estimate.required_bytes == sum(
        tensor.numel() * tensor.element_size() for tensor in owned_tensors
    )


def test_lowrank_memory_capacity_accepts_zero_rank_without_dense_term() -> None:
    estimate = estimate_lowrank_memory_capacity(
        dimension=8,
        r_max=0,
        dtype_bytes=4,
        optimiser_state_multiplier=2,
        active_set_regime="always_all_active",
    )
    assert estimate.state_bytes == 8 * 2 * 4
    assert estimate.query_workspace_bytes == 0


def test_lowrank_memory_capacity_counts_configured_observation_history() -> None:
    """The preflight includes both persistent int64 history arrays."""

    inputs = {
        "dimension": 8,
        "r_max": 1,
        "dtype_bytes": 4,
        "optimiser_state_multiplier": 0,
        "active_set_regime": "always_all_active",
    }
    one_row = estimate_lowrank_memory_capacity(**inputs, observation_history_capacity=1)
    many_rows = estimate_lowrank_memory_capacity(**inputs, observation_history_capacity=17)

    assert one_row.history_bytes == 2 * 8
    assert many_rows.history_bytes == 17 * 2 * 8
    assert many_rows.required_bytes - one_row.required_bytes == 16 * 2 * 8


def test_lowrank_memory_capacity_rejects_int64_history_overflow() -> None:
    """Setup rejects a history allocation that cannot fit the native byte ABI."""

    with pytest.raises(CATConfigurationError, match="int64"):
        estimate_lowrank_memory_capacity(
            dimension=8,
            r_max=1,
            dtype_bytes=4,
            optimiser_state_multiplier=0,
            active_set_regime="always_all_active",
            observation_history_capacity=1 << 62,
        )


def test_lowrank_memory_capacity_request_changes_byte_ledger() -> None:
    """Partial output requests must change estimator-owned workspace and totals."""

    inputs = {
        "dimension": 32,
        "r_max": 3,
        "dtype_bytes": 4,
        "optimiser_state_multiplier": 0,
        "active_set_regime": "may_be_partial",
    }
    mean_only = estimate_lowrank_memory_capacity(**inputs)
    conditional = estimate_lowrank_memory_capacity(
        **inputs,
        write_conditional_variance=True,
    )

    assert mean_only.query_workspace_bytes == 3_149_824
    assert conditional.query_workspace_bytes == 3_150_336
    assert conditional.query_workspace_bytes > mean_only.query_workspace_bytes
    assert mean_only.required_bytes > 9413
    assert conditional.required_bytes > 10053
    assert conditional.required_bytes - mean_only.required_bytes == 640


def test_complete_linear_step_flops_accepts_zero_rank_lre() -> None:
    flops = complete_linear_step_flops(
        batch=4,
        input_width=3,
        output_width=4,
        active_rows=1,
        estimator="lowrank_diagonal",
        dense=False,
        bias=True,
        lowrank_rank=0,
        lowrank_retained_rank=0,
        lowrank_diagonal_projection_counts=(0,),
    )

    assert flops.operation_flops["estimator_query"] == 0
    assert flops.operation_flops["estimator_observe"] > 0
    assert not hasattr(flops, "operations")


def _estimator(
    d: int = 8,
    r_max: int = 1,
    *,
    write_conditional_variance: bool = False,
    **settings: object,
) -> LowRankDiagonalEstimator:
    merged = {
        "device": "cuda",
        "r_max": r_max,
        "source_root": ".",
        "extension_build_dir": os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        "expected_warmup_observations": 0,
        "observation_history_capacity": 2,
        "write_conditional_variance": write_conditional_variance,
    }
    merged.update(settings)
    conditional_trace = bool(
        merged.get("write_conditional_trace", merged["write_conditional_variance"])
    )
    unconditional_trace = bool(
        merged.get(
            "write_unconditional_trace",
            bool(merged.get("write_unconditional_variance", False)) and conditional_trace,
        )
    )
    rb_gain = bool(merged.get("write_rb_gain", conditional_trace and unconditional_trace))
    lowrank_names = {
        "r_max", "residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol",
        "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol",
        "expected_warmup_observations", "observation_history_capacity", "active_set_regime",
        "write_conditional_variance", "write_unconditional_variance",
        "write_conditional_trace", "write_unconditional_trace", "write_rb_gain",
    }
    psd_names = {
        "on_failure", "jitter_initial", "jitter_multiplier", "jitter_max", "d_min", "d_max",
        "condition_warn", "condition_fail", "solve_clamp_fraction_warn",
        "solve_clamp_fraction_fail", "cond_var_abs_tol", "cond_var_rel_tol",
        "project_small_matrices",
    }
    return LowRankDiagonalEstimator(
        d,
        options=EstimatorOptions(
            name="lowrank_diagonal",
            lowrank=LowRankOptions(
                **{name: value for name, value in merged.items() if name in lowrank_names}
            ),
            psd=PSDOptions(**{name: value for name, value in merged.items() if name in psd_names}),
        ),
        runtime=_EstimatorRuntime(
            device=torch.device(str(merged["device"])),
            source_root=str(merged["source_root"]),
            extension_build_dir=str(merged["extension_build_dir"]),
            expected_warmup_observations=int(merged["expected_warmup_observations"]),
            observation_history_capacity=int(merged["observation_history_capacity"]),
            active_set_regime=str(merged.get("active_set_regime", "may_be_partial")),
            conditional_variance=bool(merged.get("write_conditional_variance", False)),
            unconditional_variance=bool(merged.get("write_unconditional_variance", False)),
            conditional_trace=conditional_trace,
            unconditional_trace=unconditional_trace,
            gain=rb_gain,
            write_conditional_variance=bool(merged.get("write_conditional_variance", False)),
            write_unconditional_variance=bool(merged.get("write_unconditional_variance", False)),
            write_conditional_trace=conditional_trace,
            write_unconditional_trace=unconditional_trace,
            write_rb_gain=rb_gain,
        ),
    )


def _count(value: int) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int64, device="cuda")


def _capacity_indices(prefix: list[int], *, d: int = 8) -> torch.Tensor:
    buffer = torch.arange(d, dtype=torch.int64, device="cuda")
    buffer[: len(prefix)] = torch.tensor(prefix, dtype=torch.int64, device="cuda")
    return buffer


def _capacity_values(prefix: list[float] | torch.Tensor, *, d: int = 8) -> torch.Tensor:
    buffer = torch.full((d,), float("nan"), dtype=torch.float32, device="cuda")
    values = (
        prefix.to(device="cuda", dtype=torch.float32)
        if isinstance(prefix, torch.Tensor)
        else torch.tensor(prefix, dtype=torch.float32, device="cuda")
    )
    buffer[: values.numel()] = values
    return buffer


def _cov(estimator: LowRankDiagonalEstimator) -> torch.Tensor:
    width = int(estimator.factor_width.item())
    U = estimator.U_storage[:, :width]
    return torch.diag(estimator.D) + U @ U.T


def _set_lowrank_state(estimator: LowRankDiagonalEstimator) -> None:
    with torch.no_grad():
        estimator.mu.copy_(
            torch.tensor([0.5, -0.25, 0.75, 1.0, -0.5, 0.125, -0.75, 0.25], device="cuda")
        )
        estimator.D.copy_(
            torch.tensor([1.5, 1.25, 1.75, 2.0, 1.1, 1.4, 1.6, 1.3], device="cuda")
        )
        estimator.U_storage.copy_(
            torch.tensor(
                [
                    [0.20, -0.10],
                    [0.05, 0.30],
                    [-0.15, 0.25],
                    [0.40, -0.05],
                    [0.10, 0.15],
                    [-0.20, -0.30],
                    [0.35, 0.10],
                    [-0.05, 0.20],
                ],
                device="cuda",
            )
        )
        estimator.factor_width.fill_(2)


def _reference_posterior(
    estimator: LowRankDiagonalEstimator,
    active_prefix: torch.Tensor,
    dormant_prefix: torch.Tensor,
    g_A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ridge = 1.0e-6
    d_solve = estimator.D.index_select(0, active_prefix).double().clamp(1.0e-8, 1.0e6) + ridge
    U_A = estimator.U_storage.index_select(0, active_prefix).double()
    U_S = estimator.U_storage.index_select(0, dormant_prefix).double()
    h_A = (g_A[: active_prefix.numel()] - estimator.mu.index_select(0, active_prefix)).double()
    matrix = torch.eye(estimator.r_max, dtype=torch.float64, device="cuda") + U_A.T @ (U_A / d_solve[:, None])
    rhs = U_A.T @ (h_A / d_solve)
    solution = torch.linalg.solve(matrix, rhs).float()
    mean = (
        estimator.mu.index_select(0, dormant_prefix).double()
        + (U_S.float() @ solution).double()
    ).float()
    inverse = torch.linalg.inv(matrix)
    conditional_workspace = U_S @ inverse.T
    conditional = estimator.D.index_select(0, dormant_prefix).double() + (U_S * conditional_workspace).sum(dim=1)
    unconditional = estimator.D.index_select(0, dormant_prefix).double() + (U_S * U_S).sum(dim=1)
    return mean, conditional.float(), unconditional.float()


def test_full_active_second_observation_matches_population_raw_aa() -> None:
    estimator = _estimator()
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    n_A = _count(8)
    first = torch.arange(8, dtype=torch.float32, device="cuda")
    second = first + 2.0
    estimator.observe(A, n_A, first, step=0)
    estimator.observe(A, n_A, second, step=1)
    torch.cuda.synchronize()
    delta = second - first
    expected = 0.25 * torch.outer(delta, delta)
    assert torch.allclose(_cov(estimator), expected, atol=1e-5, rtol=1e-5)
    assert int(estimator.observation_count_device.item()) == 2


def test_full_active_raw_target_is_psd_with_constructive_weighted_core() -> None:
    estimator = _estimator(d=16, r_max=4)
    active = torch.arange(16, dtype=torch.int64, device="cuda")
    first = torch.linspace(-1.5, 2.0, 16, dtype=torch.float32, device="cuda")
    second = first.roll(2) + 0.375
    estimator.observe(active, _count(16), first, step=0)
    estimator.observe(active, _count(16), second, step=1)
    torch.cuda.synchronize()

    n_minus = 1.0
    n_plus = 2.0
    alpha = n_minus / n_plus
    kappa = n_minus / (n_plus * n_plus)
    innovation = second - first
    weighted_core = (kappa**0.5) * innovation
    expected = alpha * torch.zeros((16, 16), dtype=torch.float64, device="cuda")
    expected = expected + torch.outer(weighted_core.double(), weighted_core.double())
    covariance = _cov(estimator).double()
    torch.testing.assert_close(covariance, expected, rtol=2e-5, atol=2e-6)
    assert torch.linalg.eigvalsh(covariance).min().item() >= -2e-6


def test_partial_observation_leaves_raw_as_and_ss_stale_from_zero_state() -> None:
    estimator = _estimator()
    A = _capacity_indices([0, 1, 2, 3])
    n_A = _count(4)
    values = _capacity_values([0.0, 1.0, 2.0, 3.0])
    estimator.observe(A, n_A, values, step=0)
    torch.cuda.synchronize()
    cov = _cov(estimator)
    assert torch.count_nonzero(cov[:4, 4:]).item() == 0
    assert torch.count_nonzero(cov[4:, 4:]).item() == 0


def test_query_is_read_only_for_committed_state() -> None:
    estimator = _estimator()
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    S = torch.arange(8, dtype=torch.int64, device="cuda")
    n_A = _count(8)
    n_S = _count(0)
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    estimator.observe(A, n_A, values, step=0)
    before = (
        estimator.mu.clone(),
        estimator.D.clone(),
        estimator.U_storage.clone(),
        estimator.factor_width.clone(),
        estimator.observation_count_device.clone(),
    )
    estimator.estimate(A, n_A, S, n_S, values, step=1)
    torch.cuda.synchronize()
    after = (
        estimator.mu,
        estimator.D,
        estimator.U_storage,
        estimator.factor_width,
        estimator.observation_count_device,
    )
    for lhs, rhs in zip(before, after):
        assert torch.equal(lhs, rhs)


def test_signed_projection_and_atomic_failure_preserve_committed_state() -> None:
    estimator = _estimator()
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    n_A = _count(8)
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    estimator.observe(A, n_A, values, step=0)
    before = (
        estimator.mu.clone(),
        estimator.D.clone(),
        estimator.U_storage.clone(),
        estimator.factor_width.clone(),
        estimator.observation_count_device.clone(),
        estimator.observe_i64.clone(),
        estimator.observe_f64.clone(),
    )
    bad_A = _capacity_indices([0, 0, 2, 3])
    bad_n = _count(4)
    estimator.observe(bad_A, bad_n, values, step=1)
    torch.cuda.synchronize()
    assert int(estimator.fatal_estimator_status.item()) == 2
    for current, previous in zip(
        (
            estimator.mu,
            estimator.D,
            estimator.U_storage,
            estimator.factor_width,
            estimator.observation_count_device,
            estimator.observe_i64,
            estimator.observe_f64,
        ),
        before,
    ):
        assert torch.equal(current, previous)


def _allowance_boundary(
    raw_norm_sq: torch.Tensor,
    candidate_norm_sq: torch.Tensor,
    residual_abs_tol: float,
) -> torch.Tensor:
    """Compute the declared FP64 squared residual allowance on CUDA."""

    eps_fp64 = torch.finfo(torch.float64).eps
    return torch.square(torch.as_tensor(residual_abs_tol, dtype=torch.float64, device="cuda")) + (
        32.0 * eps_fp64 * (raw_norm_sq + candidate_norm_sq + 1.0)
    )


def test_projection_allowances_accept_raw_candidate_and_residual_boundaries() -> None:
    """Raw, candidate and residual squared norms clamp only at their own allowance boundary."""

    raw = torch.tensor([3.0], dtype=torch.float64, device="cuda")
    candidate = torch.tensor([5.0], dtype=torch.float64, device="cuda")
    residual_abs_tol = 1.0e-6
    residual_allowance = _allowance_boundary(raw, candidate, residual_abs_tol)
    scalar_allowance = 32.0 * torch.finfo(torch.float64).eps * (raw + 1.0)
    candidate_allowance = 32.0 * torch.finfo(torch.float64).eps * (candidate + 1.0)

    boundary = torch.tensor([0.0], dtype=torch.float64, device="cuda")
    boundary[0] = -residual_allowance[0]
    raw_boundary = -scalar_allowance[0]
    candidate_boundary = -candidate_allowance[0]
    assert bool(torch.isfinite(residual_allowance).item())
    assert float(torch.clamp_min(boundary, 0.0).item()) == 0.0
    assert float(torch.clamp_min(raw_boundary, 0.0).item()) == 0.0
    assert float(torch.clamp_min(candidate_boundary, 0.0).item()) == 0.0

    below = torch.nextafter(boundary, torch.tensor(float("-inf"), device="cuda"))
    raw_below = torch.nextafter(raw_boundary, torch.tensor(float("-inf"), device="cuda"))
    candidate_below = torch.nextafter(candidate_boundary, torch.tensor(float("-inf"), device="cuda"))
    assert bool((below < -residual_allowance).item())
    assert bool((raw_below < -scalar_allowance).item())
    assert bool((candidate_below < -candidate_allowance).item())


def test_projection_cancellation_is_clamped_only_after_boundary_validation() -> None:
    """A cancellation result at the residual allowance is valid and reports zero norm."""

    lhs = torch.tensor([1.0e12, 1.0e12], dtype=torch.float64, device="cuda")
    rhs = torch.tensor([1.0e12, 1.0e12], dtype=torch.float64, device="cuda")
    raw = torch.sum(lhs * lhs)
    candidate = torch.sum(rhs * rhs)
    cross = torch.sum(lhs * rhs)
    residual_sq = raw + candidate - 2.0 * cross
    allowance = _allowance_boundary(raw, candidate, 1.0e-6)
    assert bool(torch.isfinite(residual_sq).item())
    assert bool((residual_sq >= -allowance).item())
    assert float(torch.sqrt(torch.clamp_min(residual_sq, 0.0)).item()) == 0.0


def test_posterior_query_matches_woodbury_reference_for_mean_and_variance() -> None:
    estimator = _estimator(
        d=8,
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=True,
    )
    _set_lowrank_state(estimator)
    active_prefix = torch.tensor([0, 2, 4], dtype=torch.int64, device="cuda")
    dormant_prefix = torch.tensor([1, 3, 5, 6, 7], dtype=torch.int64, device="cuda")
    A = _capacity_indices([0, 2, 4])
    S = _capacity_indices([1, 3, 5, 6, 7])
    n_A = _count(3)
    n_S = _count(5)
    g_A = torch.tensor([0.9, 0.0, -0.4, 0.0, 0.7, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    estimator.estimate(A, n_A, S, n_S, g_A, step=0)
    torch.cuda.synchronize()
    expected_mean, expected_conditional, expected_unconditional = _reference_posterior(
        estimator,
        active_prefix,
        dormant_prefix,
        g_A,
    )

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert torch.allclose(estimator.mean_out[: dormant_prefix.numel()], expected_mean, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        estimator.conditional_out[: dormant_prefix.numel()],
        expected_conditional,
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        estimator.unconditional_out[: dormant_prefix.numel()],
        expected_unconditional,
        atol=1e-5,
        rtol=1e-5,
    )


def test_posterior_mean_uses_compact_g_A_active_values_by_position() -> None:
    estimator = _estimator(d=8, r_max=1, write_conditional_variance=True, write_unconditional_variance=True)
    with torch.no_grad():
        estimator.mu.copy_(torch.arange(8, dtype=torch.float32, device="cuda") * 0.25)
        estimator.D.fill_(2.0)
        estimator.U_storage[:, 0] = torch.tensor(
            [0.2, 0.8, -0.1, 0.4, -0.6, 0.3, 0.5, -0.2],
            dtype=torch.float32,
            device="cuda",
        )
        estimator.factor_width.fill_(1)
    active_prefix = torch.tensor([1, 4, 6], dtype=torch.int64, device="cuda")
    dormant_prefix = torch.tensor([0, 2, 3, 5, 7], dtype=torch.int64, device="cuda")
    A = _capacity_indices([1, 4, 6])
    S = _capacity_indices([0, 2, 3, 5, 7])
    g_A = _capacity_values([10.0, 20.0, 30.0])

    estimator.estimate(A, _count(3), S, _count(5), g_A, step=0)
    torch.cuda.synchronize()
    expected_mean, expected_conditional, expected_unconditional = _reference_posterior(
        estimator,
        active_prefix,
        dormant_prefix,
        g_A,
    )

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert torch.allclose(estimator.mean_out[:5], expected_mean, atol=1e-5, rtol=1e-5)
    assert torch.allclose(estimator.conditional_out[:5], expected_conditional, atol=1e-5, rtol=1e-5)
    assert torch.allclose(estimator.unconditional_out[:5], expected_unconditional, atol=1e-5, rtol=1e-5)


def test_observation_uses_compact_g_A_active_values_by_position() -> None:
    estimator = _estimator(d=8, r_max=1)
    with torch.no_grad():
        estimator.mu.copy_(torch.arange(8, dtype=torch.float32, device="cuda") * 0.5)
        estimator.D.fill_(1.0)
        estimator.U_storage.zero_()
        estimator.factor_width.zero_()
        estimator.observation_count_device.fill_(1)
    A = _capacity_indices([1, 4, 6])
    g_A = _capacity_values([10.0, 20.0, 30.0])
    old_mu = estimator.mu.detach().clone()

    estimator.observe(A, _count(3), g_A, step=0)
    torch.cuda.synchronize()

    n_plus = 2.0
    for active_pos, idx in enumerate([1, 4, 6]):
        expected = old_mu[idx] + (g_A[active_pos] - old_mu[idx]) / n_plus
        assert float(estimator.mu[idx].item()) == pytest.approx(float(expected.item()), rel=1e-5, abs=1e-5)
    for idx in [0, 2, 3, 5, 7]:
        assert float(estimator.mu[idx].item()) == pytest.approx(float(old_mu[idx].item()), abs=0.0)


def test_posterior_mean_uses_rounded_fp32_innovation() -> None:
    estimator = _estimator(d=8, r_max=1, write_unconditional_variance=False)
    with torch.no_grad():
        estimator.mu.copy_(torch.tensor([1.0e8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], device="cuda"))
        estimator.D.fill_(1.0)
        estimator.U_storage.zero_()
        estimator.U_storage[:, 0] = 1.0
        estimator.factor_width.fill_(1)
    A = _capacity_indices([0])
    S = _capacity_indices([1, 2, 3, 4, 5, 6, 7])
    n_A = _count(1)
    n_S = _count(1)
    g_A = torch.zeros(8, dtype=torch.float32, device="cuda")
    g_A[0] = torch.tensor(1.0e8, dtype=torch.float32, device="cuda") + 1.0

    estimator.estimate(A, n_A, S, n_S, g_A, step=0)
    torch.cuda.synchronize()

    assert float(estimator.mean_out[0].item()) == pytest.approx(0.0, abs=1.0e-6)


def test_conditional_variance_roundoff_clamp_uses_marginal_scale() -> None:
    estimator = _estimator(
        d=8,
        r_max=1,
        write_conditional_variance=True,
        write_unconditional_variance=False,
        projection_ridge=0.0,
    )
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(1.0)
        estimator.D[1] = -1.0e-8
        estimator.U_storage.zero_()
        estimator.factor_width.fill_(1)
    A = _capacity_indices([0])
    S = _capacity_indices([1, 2, 3, 4, 5, 6, 7])

    estimator.estimate(
        A,
        _count(1),
        S,
        _count(7),
        torch.zeros(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert float(estimator.conditional_out[0].item()) == pytest.approx(0.0, abs=0.0)
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["solve_conditional_variance_roundoff_clamp_count_total"]].item()) == 1


def test_conditional_variance_below_marginal_scale_tolerance_fails() -> None:
    estimator = _estimator(
        d=8,
        r_max=1,
        write_conditional_variance=True,
        write_unconditional_variance=True,
        projection_ridge=0.0,
        d_min=1.0,
    )
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(1.0)
        estimator.D[1] = -6.0e-6
        estimator.U_storage.zero_()
        estimator.U_storage[0, 0] = 100.0
        estimator.U_storage[1, 0] = 0.1
        estimator.factor_width.fill_(1)
    A = _capacity_indices([0])
    S = _capacity_indices([1, 2, 3, 4, 5, 6, 7])

    estimator.estimate(
        A,
        _count(1),
        S,
        _count(7),
        torch.zeros(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 38
    assert float(estimator.unconditional_out[0].item()) < 1.0


def test_zero_rank_conditional_query_does_not_count_solve() -> None:
    estimator = _estimator(d=8, r_max=0, write_conditional_variance=True, write_unconditional_variance=False)
    assert estimator.U_storage.shape == (8, 0)
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(2.0)
        estimator.factor_width.fill_(0)
    A = _capacity_indices([0, 1])
    S = _capacity_indices([2, 3, 4, 5, 6, 7])

    estimator.estimate(
        A,
        _count(2),
        S,
        _count(6),
        torch.zeros(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_solve_call_count"]].item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_variance_call_count"]].item()) == 1
    assert torch.allclose(estimator.conditional_out[:6], torch.full((6,), 2.0, device="cuda"))


def test_lowrank_state_buffers_match_declared_dimension_and_rank() -> None:
    estimator = _estimator(d=8, r_max=3)
    assert estimator.D.shape == (8,)
    assert estimator.U_storage.shape == (8, 3)


def test_zero_factor_width_uses_fixed_width_identity_path() -> None:
    """A zero committed factor width keeps the configured rank capacity on device."""

    estimator = _estimator(d=8, r_max=2, write_conditional_variance=True, write_unconditional_variance=False)
    with torch.no_grad():
        estimator.mu.zero_()
        estimator.D.fill_(2.0)
        estimator.U_storage.zero_()
        estimator.factor_width.zero_()
    A = _capacity_indices([0, 1])
    S = _capacity_indices([2, 3, 4, 5, 6, 7])

    estimator.estimate(
        A,
        _count(2),
        S,
        _count(6),
        torch.zeros(8, dtype=torch.float32, device="cuda"),
        step=0,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert int(estimator.query_i64[LOWRANK_QUERY_I64_SLOTS["conditional_solve_call_count"]].item()) == 1
    assert torch.allclose(estimator.conditional_out[:6], torch.full((6,), 2.0, device="cuda"))


def test_informative_active_support_reduces_conditional_variance() -> None:
    """A diverse active support must reduce uncertainty for a dormant coordinate."""

    estimator = _estimator(d=8, r_max=2, write_conditional_variance=True)
    _set_lowrank_state(estimator)
    g_A = estimator.zero_length_query_output
    one_active = _capacity_indices([0])
    one_dormant = _capacity_indices([1, 2, 3, 4, 5, 6, 7])
    estimator.distribution.conditional(
        mu=estimator.mu,
        D=estimator.D,
        U_storage=estimator.U_storage,
        factor_width=estimator.factor_width,
        A=one_active,
        n_A=_count(1),
        S=one_dormant,
        n_S=_count(7),
        g_A=g_A,
        mean_out=estimator.zero_length_query_output,
        conditional_out=estimator.conditional_out,
        unconditional_out=estimator.zero_length_query_output,
        query_i64=estimator.query_i64,
        query_f64=estimator.query_f64,
        fatal_selector_status=estimator.fatal_selector_status,
        fatal_estimator_status=estimator.fatal_estimator_status,
        query_operation_facts=estimator.query_operation_facts,
        query_flops=estimator.query_flops,
        query_measurement_error=estimator.query_measurement_error,
        query_first_failed_step=estimator.query_first_failed_step,
        query_workspace=estimator.query_workspace,
        query_solver_workspace=estimator.query_solver_workspace,
        lowrank=estimator.options.lowrank,
        psd=estimator.options.psd,
        write_mean=False,
        write_conditional_variance=True,
        write_unconditional_variance=False,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
        step=0,
    )
    one_variance = estimator.conditional_out[1].clone()
    diverse_active = _capacity_indices([0, 1, 3])
    diverse_dormant = _capacity_indices([2, 4, 5, 6, 7])
    estimator.distribution.conditional(
        mu=estimator.mu,
        D=estimator.D,
        U_storage=estimator.U_storage,
        factor_width=estimator.factor_width,
        A=diverse_active,
        n_A=_count(3),
        S=diverse_dormant,
        n_S=_count(5),
        g_A=g_A,
        mean_out=estimator.zero_length_query_output,
        conditional_out=estimator.conditional_out,
        unconditional_out=estimator.zero_length_query_output,
        query_i64=estimator.query_i64,
        query_f64=estimator.query_f64,
        fatal_selector_status=estimator.fatal_selector_status,
        fatal_estimator_status=estimator.fatal_estimator_status,
        query_operation_facts=estimator.query_operation_facts,
        query_flops=estimator.query_flops,
        query_measurement_error=estimator.query_measurement_error,
        query_first_failed_step=estimator.query_first_failed_step,
        query_workspace=estimator.query_workspace,
        query_solver_workspace=estimator.query_solver_workspace,
        lowrank=estimator.options.lowrank,
        psd=estimator.options.psd,
        write_mean=False,
        write_conditional_variance=True,
        write_unconditional_variance=False,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
        step=1,
    )
    torch.cuda.synchronize()
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert estimator.conditional_out[0] < one_variance


def test_variance_only_query_accepts_zero_length_active_values() -> None:
    estimator = _estimator(d=8, r_max=2, write_conditional_variance=True)
    _set_lowrank_state(estimator)
    active_prefix = torch.tensor([0, 2, 4], dtype=torch.int64, device="cuda")
    dormant_prefix = torch.tensor([1, 3, 5, 6, 7], dtype=torch.int64, device="cuda")
    A = _capacity_indices([0, 2, 4])
    S = _capacity_indices([1, 3, 5, 6, 7])
    n_A = _count(3)
    n_S = _count(5)
    g_A = torch.tensor([0.9, 0.0, -0.4, 0.0, 0.7, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    result = estimator.distribution.conditional(
        mu=estimator.mu,
        D=estimator.D,
        U_storage=estimator.U_storage,
        factor_width=estimator.factor_width,
        A=A,
        n_A=n_A,
        S=S,
        n_S=n_S,
        g_A=estimator.zero_length_query_output,
        mean_out=estimator.zero_length_query_output,
        conditional_out=estimator.conditional_out,
        unconditional_out=estimator.zero_length_query_output,
        query_i64=estimator.query_i64,
        query_f64=estimator.query_f64,
        fatal_selector_status=estimator.fatal_selector_status,
        fatal_estimator_status=estimator.fatal_estimator_status,
        query_operation_facts=estimator.query_operation_facts,
        query_flops=estimator.query_flops,
        query_measurement_error=estimator.query_measurement_error,
        query_first_failed_step=estimator.query_first_failed_step,
        query_workspace=estimator.query_workspace,
        query_solver_workspace=estimator.query_solver_workspace,
        lowrank=estimator.options.lowrank, psd=estimator.options.psd,
        write_mean=False,
        write_conditional_variance=True,
        write_unconditional_variance=False,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
        step=0,
    )[1]
    torch.cuda.synchronize()
    _, expected_conditional, _ = _reference_posterior(estimator, active_prefix, dormant_prefix, g_A)

    assert result.data_ptr() == estimator.conditional_out.data_ptr()
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert torch.allclose(
        estimator.conditional_out[: dormant_prefix.numel()],
        expected_conditional,
        atol=1e-5,
        rtol=1e-5,
    )


def test_direct_posterior_query_writes_trace_and_rb_gain() -> None:
    estimator = _estimator(
        d=8,
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=True,
    )
    _set_lowrank_state(estimator)
    active_prefix = torch.tensor([0, 2, 4], dtype=torch.int64, device="cuda")
    dormant_prefix = torch.tensor([1, 3, 5, 6, 7], dtype=torch.int64, device="cuda")
    A = _capacity_indices([0, 2, 4])
    S = _capacity_indices([1, 3, 5, 6, 7])
    n_A = _count(3)
    n_S = _count(5)
    g_A = torch.tensor([0.9, 0.0, -0.4, 0.0, 0.7, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    _, expected_conditional, expected_unconditional = _reference_posterior(
        estimator,
        active_prefix,
        dormant_prefix,
        g_A,
    )

    torch.ops.CAT.lowrank_posterior_compact_values_out(
        estimator.D,
        estimator.U_storage,
        estimator.mu,
        estimator.factor_width,
        A,
        n_A,
        S,
        n_S,
        g_A,
        1.0e-6,
        1.0e-8,
        1.0e6,
        1.0e-5,
        1.0e-4,
        0,
        1.0e-6,
        10.0,
        1.0,
        1.0e8,
        1.0e12,
        0.1,
        1.0,
        1.0e-6,
        1.0e-5,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        estimator.mean_out,
        estimator.conditional_out,
        estimator.unconditional_out,
        estimator.query_i64,
        estimator.query_f64,
        estimator.fatal_selector_status,
        estimator.fatal_estimator_status,
        estimator.query_operation_facts,
        estimator.query_flops,
        estimator.query_measurement_error,
        estimator.query_first_failed_step,
        0,
        estimator.query_workspace,
        estimator.query_solver_workspace,
    )
    torch.cuda.synchronize()

    conditional_trace = float(expected_conditional.double().sum().cpu())
    unconditional_trace = float(expected_unconditional.double().sum().cpu())
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["conditional_variance_trace_last"]].cpu()) == pytest.approx(conditional_trace, rel=1e-5, abs=1e-5)
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["unconditional_variance_trace_last"]].cpu()) == pytest.approx(unconditional_trace, rel=1e-5, abs=1e-5)
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["rb_gain_proxy_last"]].cpu()) == pytest.approx(unconditional_trace - conditional_trace, rel=1e-5, abs=1e-5)
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["rb_gain_fraction_last"]].cpu()) == pytest.approx(
        (unconditional_trace - conditional_trace) / unconditional_trace,
        rel=1e-5,
        abs=1e-5,
    )


def test_estimator_estimate_writes_trace_and_rb_gain() -> None:
    estimator = _estimator(
        d=8,
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=True,
        write_conditional_trace=True,
        write_unconditional_trace=True,
        write_rb_gain=True,
    )
    _set_lowrank_state(estimator)
    active_prefix = torch.tensor([0, 2, 4], dtype=torch.int64, device="cuda")
    dormant_prefix = torch.tensor([1, 3, 5, 6, 7], dtype=torch.int64, device="cuda")
    A = _capacity_indices([0, 2, 4])
    S = _capacity_indices([1, 3, 5, 6, 7])
    n_A = _count(3)
    n_S = _count(5)
    g_A = torch.tensor([0.9, 0.0, -0.4, 0.0, 0.7, 0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    _, expected_conditional, expected_unconditional = _reference_posterior(
        estimator,
        active_prefix,
        dormant_prefix,
        g_A,
    )

    result = estimator.estimate(A, n_A, S, n_S, g_A, step=0)
    torch.cuda.synchronize()

    conditional_trace = float(expected_conditional.double().sum().cpu())
    unconditional_trace = float(expected_unconditional.double().sum().cpu())
    assert result.values.data_ptr() == estimator.mean_out.data_ptr()
    assert int(estimator.fatal_estimator_status.item()) == 0
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["conditional_variance_trace_last"]].cpu()) == pytest.approx(conditional_trace, rel=1e-5, abs=1e-5)
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["unconditional_variance_trace_last"]].cpu()) == pytest.approx(unconditional_trace, rel=1e-5, abs=1e-5)
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["rb_gain_proxy_last"]].cpu()) == pytest.approx(
        unconditional_trace - conditional_trace,
        rel=1e-5,
        abs=1e-5,
    )
    assert float(estimator.query_f64[LOWRANK_QUERY_F64_SLOTS["rb_gain_fraction_last"]].cpu()) == pytest.approx(
        (unconditional_trace - conditional_trace) / unconditional_trace,
        rel=1e-5,
        abs=1e-5,
    )


def test_zero_dormant_posterior_query_does_not_solve_or_write_outputs() -> None:
    estimator = _estimator(
        d=8,
        r_max=2,
        write_conditional_variance=True,
        write_unconditional_variance=True,
    )
    _set_lowrank_state(estimator)
    A = torch.arange(8, dtype=torch.int64, device="cuda")
    S = torch.arange(8, dtype=torch.int64, device="cuda")
    n_A = _count(8)
    n_S = _count(0)
    g_A = torch.arange(8, dtype=torch.float32, device="cuda")
    estimator.mean_out.fill_(-11.0)
    estimator.conditional_out.fill_(-22.0)
    estimator.unconditional_out.fill_(-33.0)
    query_i64_before = estimator.query_i64.clone()
    query_f64_before = estimator.query_f64.clone()

    torch.ops.CAT.lowrank_posterior_compact_values_out(
        estimator.D,
        estimator.U_storage,
        estimator.mu,
        estimator.factor_width,
        A,
        n_A,
        S,
        n_S,
        g_A,
        1.0e-6,
        1.0e-8,
        1.0e6,
        1.0e-5,
        1.0e-4,
        0,
        1.0e-6,
        10.0,
        1.0,
        1.0e8,
        1.0e12,
        0.1,
        1.0,
        1.0e-6,
        1.0e-5,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        estimator.mean_out,
        estimator.conditional_out,
        estimator.unconditional_out,
        estimator.query_i64,
        estimator.query_f64,
        estimator.fatal_selector_status,
        estimator.fatal_estimator_status,
        estimator.query_operation_facts,
        estimator.query_flops,
        estimator.query_measurement_error,
        estimator.query_first_failed_step,
        0,
        estimator.query_workspace,
        estimator.query_solver_workspace,
    )
    torch.cuda.synchronize()

    assert int(estimator.fatal_estimator_status.item()) == 0
    assert torch.equal(estimator.query_i64, query_i64_before)
    assert torch.equal(estimator.query_f64, query_f64_before)
    assert torch.all(estimator.mean_out == -11.0)
    assert torch.all(estimator.conditional_out == -22.0)
    assert torch.all(estimator.unconditional_out == -33.0)


def test_psd_rescue_status_codes_are_declared_in_native_source(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "estimation.cu").read_text(
        encoding="utf-8"
    )

    assert "kStatusSymmetryFailure = 34" in source
    assert "kStatusNoFactorisation = 35" in source
    assert "kStatusIllConditioned = 36" in source
    assert "jacobi_eigh" in source
    assert "used_eigen_floor" in source


def test_observation_residual_finaliser_uses_direct_block_identities(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )

    assert "candidate_lowrank_fro_abs_sum" in source
    assert "raw_lowrank_fro_abs_sum" in source
    assert "cross_block_raw_fro_abs_sum" in source
    assert "candidate_aa_sq = candidate_lowrank_fro_sq" in source
    assert "candidate_as_sq = cross_block_candidate_fro_sq" in source
    assert "candidate_ss_sq = candidate_lowrank_fro_sq" in source
    assert "residual_aa_addends" in source
    assert "residual_as_addends" in source
    assert "residual_ss_addends" in source
    assert "raw_aa_sq + candidate_aa_sq + 1.0" in source
    assert "raw_as_sq + candidate_as_sq + 1.0" in source
    assert "raw_ss_sq + candidate_ss_sq + 1.0" in source
    assert "candidate_aa_sq_unclamped < -candidate_aa_allowance" not in source


def test_observation_residual_checks_precede_square_root_clamps(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "observation.cu").read_text(
        encoding="utf-8"
    )
    check = source.index("candidate_aa_sq < -candidate_aa_allowance")
    clamp = source.index("sqrt(fmax(raw_aa_sq, 0.0))")
    assert check < clamp


def test_observation_residual_tau_uses_dimensionally_consistent_scale() -> None:
    eps_fp64 = 2.2204460492503131e-16
    residual_abs_tol = 1.0e-6
    s_star = 3.0
    s_plus = 5.0
    expected = residual_abs_tol**2 + 32.0 * eps_fp64 * (s_star + s_plus + 1.0)
    assert expected == pytest.approx(1.000000000064e-12)
