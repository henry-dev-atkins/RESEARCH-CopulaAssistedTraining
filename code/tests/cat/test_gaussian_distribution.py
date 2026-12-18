"""Gaussian distribution query ABI tests."""

from __future__ import annotations

import os
from itertools import product
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from cat.distributions.gaussian import GaussianDistribution
from cat.estimators.base import _EstimatorRuntime
from cat.estimators.lowrank_diagonal import LowRankDiagonalEstimator
from cat.options import EstimatorOptions, LowRankOptions, PSDOptions


pytestmark = pytest.mark.cuda


def _estimator(*, write_conditional_variance: bool = False) -> LowRankDiagonalEstimator:
    return LowRankDiagonalEstimator(
        8,
        options=EstimatorOptions(
            name="lowrank_diagonal",
            lowrank=LowRankOptions(r_max=1),
            psd=PSDOptions(),
        ),
        runtime=_EstimatorRuntime(
            device=torch.device("cuda"),
            source_root=".",
            extension_build_dir=os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
            conditional_variance=write_conditional_variance,
            unconditional_variance=True,
            conditional_trace=write_conditional_variance,
            unconditional_trace=write_conditional_variance,
            gain=write_conditional_variance,
            write_conditional_variance=write_conditional_variance,
            write_unconditional_variance=True,
            write_conditional_trace=write_conditional_variance,
            write_unconditional_trace=write_conditional_variance,
            write_rb_gain=write_conditional_variance,
        ),
    )


def _query_buffers(d: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    A = torch.arange(d, dtype=torch.int64, device="cuda")
    S = torch.arange(d, dtype=torch.int64, device="cuda")
    n_A = torch.tensor(d, dtype=torch.int64, device="cuda")
    n_S = torch.tensor(0, dtype=torch.int64, device="cuda")
    g_A = torch.arange(d, dtype=torch.float32, device="cuda")
    return A, n_A, S, n_S, g_A


def _operands(estimator: LowRankDiagonalEstimator, A: torch.Tensor, n_A: torch.Tensor,
              S: torch.Tensor, n_S: torch.Tensor, g_A: torch.Tensor, *,
              variance_only: bool = False) -> dict[str, Any]:
    """Bind explicit test operands while preserving estimator-owned buffer identities."""
    zero = estimator.zero_length_query_output
    return {
        "mu": estimator.mu,
        "D": estimator.D,
        "U_storage": estimator.U_storage,
        "factor_width": estimator.factor_width,
        "A": A,
        "n_A": n_A,
        "S": S,
        "n_S": n_S,
        "g_A": zero if variance_only else g_A,
        "mean_out": zero if variance_only else estimator.mean_out,
        "conditional_out": estimator.conditional_out,
        "unconditional_out": zero if variance_only else estimator.unconditional_out,
        "query_i64": estimator.query_i64,
        "query_f64": estimator.query_f64,
        "fatal_selector_status": estimator.fatal_selector_status,
        "fatal_estimator_status": estimator.fatal_estimator_status,
        "query_operation_facts": estimator.query_operation_facts,
        "query_flops": estimator.query_flops,
        "query_measurement_error": estimator.query_measurement_error,
        "query_first_failed_step": estimator.query_first_failed_step,
        "query_workspace": estimator.query_workspace,
        "query_solver_workspace": estimator.query_solver_workspace,
        "lowrank": estimator.options.lowrank,
        "psd": estimator.options.psd,
        "write_mean": not variance_only,
        "write_conditional_variance": True if variance_only else estimator.write_conditional_variance,
        "write_unconditional_variance": False if variance_only else estimator.write_unconditional_variance,
        "write_conditional_trace": False if variance_only else estimator.write_conditional_trace,
        "write_unconditional_trace": False if variance_only else estimator.write_unconditional_trace,
        "write_rb_gain": False if variance_only else estimator.write_rb_gain,
        "step": 3,
    }


def test_gaussian_distribution_delegates_to_native_and_returns_aliases() -> None:
    estimator = _estimator(write_conditional_variance=True)
    A, n_A, S, n_S, g_A = _query_buffers()

    estimator.observe(A, n_A, g_A, step=0)
    mean, conditional, unconditional = estimator.distribution.conditional(
        **_operands(estimator, A, n_A, S, n_S, g_A)
    )
    torch.cuda.synchronize()

    assert mean.data_ptr() == estimator.mean_out.data_ptr()
    assert conditional.data_ptr() == estimator.conditional_out.data_ptr()
    assert unconditional.data_ptr() == estimator.unconditional_out.data_ptr()


def test_gaussian_distribution_query_wires_configured_trace_and_gain_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    estimator = _estimator(write_conditional_variance=True)
    A, n_A, S, n_S, g_A = _query_buffers()
    captured: dict[str, Any] = {}
    calls = 0

    def _fake_lowrank_posterior_compact_values_out(*args: Any) -> None:
        nonlocal calls
        calls += 1
        captured["args"] = args

    monkeypatch.setattr(torch.ops.CAT, "lowrank_posterior_compact_values_out", _fake_lowrank_posterior_compact_values_out)
    result = estimator.estimate(A, n_A, S, n_S, g_A, step=3)

    args = captured["args"]
    assert calls == 1
    assert result.values.data_ptr() == estimator.mean_out.data_ptr()
    assert args[25] is True
    assert args[26] is True
    assert args[27] is True
    assert args[28] is True
    assert args[29] is True
    assert args[30] is True
    assert args[31].data_ptr() == estimator.mean_out.data_ptr()
    assert args[32].data_ptr() == estimator.conditional_out.data_ptr()
    assert args[33].data_ptr() == estimator.unconditional_out.data_ptr()


def test_unrequested_conditional_variance_is_absent_from_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result does not claim conditional variance when the caller did not request it."""

    estimator = _estimator(write_conditional_variance=False)
    A, n_A, S, n_S, g_A = _query_buffers()
    monkeypatch.setattr(
        torch.ops.CAT,
        "lowrank_posterior_compact_values_out",
        lambda *args: None,
    )

    result = estimator.estimate(A, n_A, S, n_S, g_A, step=0)

    assert result.conditional_variance_diag is None


def test_conditional_variance_requires_configured_buffer() -> None:
    estimator = _estimator(write_conditional_variance=False)
    A, n_A, S, n_S, g_A = _query_buffers()

    with pytest.raises(CATConfigurationError, match="conditional variance buffer"):
        estimator.distribution.conditional(**_operands(estimator, A, n_A, S, n_S, g_A, variance_only=True))[1]


def test_variance_only_query_uses_zero_length_mean_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    estimator = _estimator(write_conditional_variance=True)
    A, n_A, S, n_S, g_A = _query_buffers()
    captured: dict[str, Any] = {}

    def _fake_lowrank_posterior_compact_values_out(*args: Any) -> None:
        captured["args"] = args

    monkeypatch.setattr(torch.ops.CAT, "lowrank_posterior_compact_values_out", _fake_lowrank_posterior_compact_values_out)

    result = estimator.distribution.conditional(**_operands(estimator, A, n_A, S, n_S, g_A, variance_only=True))[1]

    args = captured["args"]
    assert result.data_ptr() == estimator.conditional_out.data_ptr()
    assert args[8].numel() == 0
    assert args[25] is False
    assert args[26] is True
    assert args[27] is False
    assert args[31].numel() == 0
    assert args[31].data_ptr() == estimator.zero_length_query_output.data_ptr()
    assert args[32].data_ptr() == estimator.conditional_out.data_ptr()
    assert args[33].data_ptr() == estimator.zero_length_query_output.data_ptr()
    assert args[36].data_ptr() == estimator.fatal_selector_status.data_ptr()
    assert args[37].data_ptr() == estimator.fatal_estimator_status.data_ptr()


def test_old_distribution_call_shapes_are_rejected() -> None:
    distribution = GaussianDistribution()

    with pytest.raises(TypeError):
        distribution.conditional(object(), object(), object(), object())
    with pytest.raises(TypeError):
        distribution.conditional(object(), object(), object())


@pytest.mark.parametrize("flags", [flags for flags in product((False, True), repeat=5) if not flags[4] or (flags[2] and flags[3])])
def test_explicit_gaussian_requests_match_dense_posterior(flags: tuple[bool, ...]) -> None:
    """Every legal setup request combination preserves its numerical result and applicability."""
    cv, uv, ct, ut, gain = flags
    estimator = LowRankDiagonalEstimator(
        8, options=EstimatorOptions(name="lowrank_diagonal", lowrank=LowRankOptions(r_max=1), psd=PSDOptions()),
           runtime=_EstimatorRuntime(device=torch.device("cuda"), source_root=".", extension_build_dir=os.environ["TORCH_EXTENSIONS_DIR"],
                                     conditional_variance=cv, unconditional_variance=uv,
                                     conditional_trace=ct, unconditional_trace=ut, gain=gain,
                                     write_conditional_variance=cv, write_unconditional_variance=uv,
                                 write_conditional_trace=ct, write_unconditional_trace=ut, write_rb_gain=gain),
    )
    estimator.D.fill_(0.2)
    estimator.U_storage[:, 0].copy_(torch.linspace(0.1, 0.8, 8, device="cuda"))
    estimator.mu.copy_(torch.linspace(-0.2, 0.3, 8, device="cuda"))
    estimator.factor_width.fill_(1)
    A, n_A, S, n_S, values = _query_buffers()
    n_A.fill_(3)
    n_S.fill_(5)
    S[:5] = torch.arange(3, 8, device="cuda")
    covariance = torch.diag(estimator.D.double()) + estimator.U_storage.double() @ estimator.U_storage.double().T
    active = covariance[:3, :3] + estimator.options.lowrank.projection_ridge * torch.eye(3, device="cuda", dtype=torch.float64)
    cross = covariance[3:, :3]
    active_diagonal = estimator.D[:3].double() + estimator.options.lowrank.projection_ridge
    active_factor = estimator.U_storage[:3].double()
    small_system = torch.eye(1, dtype=torch.float64, device="cuda") + active_factor.T @ (
        active_factor / active_diagonal[:, None]
    )
    small_rhs = active_factor.T @ (
        (values[:3].double() - estimator.mu[:3].double()) / active_diagonal
    )
    rounded_solution = torch.linalg.solve(small_system, small_rhs).float().reshape(-1)
    expected_mean = estimator.mu[3:].double() + estimator.U_storage[3:].float() @ rounded_solution
    conditional = covariance[3:, 3:] - cross @ torch.linalg.solve(active, cross.T)
    before = (estimator.mu.clone(), estimator.D.clone(), estimator.U_storage.clone())
    result = estimator.estimate(A, n_A, S, n_S, values, step=3)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 0
    torch.testing.assert_close(result.values[:5].double(), expected_mean, rtol=1e-5, atol=1e-5)
    report = estimator.report()
    for flag, requested in zip(("conditional_variance_metrics_applicable", "unconditional_variance_metrics_applicable", "conditional_trace_metrics_applicable", "unconditional_trace_metrics_applicable", "rb_gain_metrics_applicable"), flags, strict=True):
        assert report[flag] is requested
    if cv:
        torch.testing.assert_close(estimator.conditional_out[:5].double(), conditional.diag(), rtol=1e-5, atol=1e-5)
    if uv:
        torch.testing.assert_close(estimator.unconditional_out[:5].double(), covariance[3:, 3:].diag(), rtol=1e-5, atol=1e-5)
    assert report["conditional_variance_trace_last"] == (pytest.approx(conditional.trace().item(), rel=1e-5) if ct else None)
    assert report["unconditional_variance_trace_last"] == (pytest.approx(covariance[3:, 3:].trace().item(), rel=1e-5) if ut else None)
    if gain:
        expected_gain = covariance[3:, 3:].trace() - conditional.trace()
        assert report["rb_gain_proxy_last"] == pytest.approx(expected_gain.item(), rel=1e-5)
        assert report["rb_gain_fraction_last"] == pytest.approx((expected_gain / covariance[3:, 3:].trace()).item(), rel=1e-5)
    else:
        assert report["rb_gain_proxy_last"] is report["rb_gain_fraction_last"] is None
    for tensor, saved in zip((estimator.mu, estimator.D, estimator.U_storage), before, strict=True):
        assert torch.equal(tensor, saved)
    reconstructed_covariance = torch.diag(estimator.D.double()) + estimator.U_storage.double() @ estimator.U_storage.double().T
    torch.testing.assert_close(reconstructed_covariance, covariance, rtol=0.0, atol=0.0)


def test_gain_zero_denominator_keeps_gain_applicable_and_fraction_null() -> None:
    """Zero covariance has a defined gain and an undefined normalised fraction."""
    estimator = _estimator(write_conditional_variance=True)
    A, n_A, S, n_S, values = _query_buffers()
    n_A.fill_(3)
    n_S.fill_(5)
    S[:5] = torch.arange(3, 8, device="cuda")
    estimator.estimate(A, n_A, S, n_S, values, step=0)
    torch.cuda.synchronize()
    report = estimator.report()
    assert report["fatal_estimator_status"] == 0
    assert report["rb_gain_metrics_applicable"] is True
    assert report["rb_gain_proxy_last"] == 0.0
    assert report["rb_gain_fraction_applicable"] is False
    assert report["rb_gain_fraction_last"] is None


@pytest.mark.parametrize("preset", [False, True])
def test_explicit_gaussian_failure_preserves_outputs_and_first_error(preset: bool) -> None:
    """The distribution retains native failure guards and first-error ownership."""
    estimator = _estimator(write_conditional_variance=True)
    A, n_A, S, n_S, values = _query_buffers()
    n_A.fill_(3)
    n_S.fill_(5)
    S[:5] = torch.arange(3, 8, device="cuda")
    values[0] = float("nan")
    if preset:
        estimator.fatal_estimator_status.fill_(73)
    outputs = (estimator.mean_out, estimator.conditional_out, estimator.unconditional_out)
    for output in outputs:
        output.fill_(17.0)
    before = [output.clone() for output in outputs]
    estimator.estimate(A, n_A, S, n_S, values, step=3)
    torch.cuda.synchronize()
    assert estimator.fatal_estimator_status.item() == 73 if preset else estimator.fatal_estimator_status.item() != 0
    for output, saved in zip(outputs, before, strict=True):
        assert torch.equal(output, saved)


def test_setup_full_estimate_never_dispatches_gaussian(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup-proved full activity owns no posterior workspace or query operation."""
    estimator = LowRankDiagonalEstimator(8, options=EstimatorOptions(name="lowrank_diagonal", lowrank=LowRankOptions(r_max=1), psd=PSDOptions()),
        runtime=_EstimatorRuntime(device=torch.device("cuda"), source_root=".", extension_build_dir=os.environ["TORCH_EXTENSIONS_DIR"], active_set_regime="always_all_active"))
    def forbidden(**kwargs: Any) -> None:
        raise AssertionError("all-active estimate must omit Gaussian conditioning")
    monkeypatch.setattr(estimator.distribution, "conditional", forbidden)
    estimator.estimate(*_query_buffers(), step=0)
    assert estimator.query_workspace.numel() == 0
    assert estimator.report()["conditional_solve_call_count"] == 0
