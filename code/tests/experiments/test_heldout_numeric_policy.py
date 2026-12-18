"""Check held-out LowRank policy evidence against its constructed options."""

from types import SimpleNamespace
from typing import Any

import pytest

from experiments.workloads import mnist


def test_lowrank_policy_reports_required_settings_and_constructed_options(
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """The reported fixed policy matches the options passed to the estimator."""
    diagnostic = SimpleNamespace(estimator="lowrank_diagonal", rank=16, ridge=1e-6)
    config = SimpleNamespace(diagnostic=SimpleNamespace(heldout_gradient=diagnostic),
                             experiment=SimpleNamespace(seed=0))
    captured: dict[str, Any] = {}

    def capture(options: Any, **kwargs: Any) -> object:
        """Capture the CPU-side options before CUDA estimator allocation."""
        captured["options"] = options
        return object()

    monkeypatch.setattr(mnist, "build_estimator", capture)
    mnist._heldout_estimator(config, 7850)
    options = captured["options"]
    policy = mnist._heldout_numeric_policy(diagnostic)
    lowrank = policy["lowrank"]
    expected = {
        "mean": "cumulative", "initial_state": "zero_no_prior",
        "covariance_normalization": "population",
        "covariance_update_policy": "cumulative_normalized_active_block",
        "covariance_projection_policy": "signed_core_qr_eigh_psd",
        "reducer": "signed_qr_eigh", "residual_abs_tol": 1e-12,
        "residual_rel_tol": 1e-3, "eig_tol": 1e-4, "eig_abs_tol": 1e-12,
        "projection_ridge": 1e-6, "reference_atol": 1e-6,
        "reference_rtol": 1e-5, "symmetry_atol": 1e-10, "rank": 16,
    }
    assert {key: lowrank[key] for key in expected} == expected
    for key in ("residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol",
                "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol"):
        assert lowrank[key] == getattr(options.lowrank, key)
    assert lowrank["rank"] == options.lowrank.r_max
    psd = {"on_failure": "rescue", "jitter_initial": 1e-6, "jitter_multiplier": 10.0,
           "jitter_max": 1e-2, "d_min": 1e-8, "d_max": 1e6, "condition_warn": 1e8,
           "condition_fail": 1e12, "solve_clamp_fraction_warn": 0.05,
           "solve_clamp_fraction_fail": 0.50, "cond_var_abs_tol": 1e-10,
           "cond_var_rel_tol": 1e-6, "project_small_matrices": True}
    assert policy["psd"] == psd
    assert {key: getattr(options.psd, key) for key in psd} == psd
