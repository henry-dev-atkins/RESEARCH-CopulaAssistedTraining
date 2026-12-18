"""Known-answer pair-law and online-state conformance for the fixed vine."""

from __future__ import annotations

import inspect
import numpy as np
import pytest
import torch
from scipy import stats

from cat.common import CATConfigurationError
from cat.distributions.base import Distribution
from cat.distributions.student_t import StudentTDistribution
from cat.distributions.vine import VineCopulaDistribution
from cat.estimators.base import Estimator, _EstimatorRuntime as EstimatorRuntime
from cat.estimators.student_t_copula import StudentTCopulaEstimator
from cat.estimators.vine_copula import VineCopulaEstimator
from cat.estimators.vine_copula import _family_bic_scores, _fit_parameter, _select_family
from cat.options import (
    DistributionOptions,
    EstimatorOptions,
    VineDistributionOptions,
    VineEstimatorOptions,
)


def test_distribution_interface_exposes_named_probability_operations_only() -> None:
    """Probability laws expose conditional or pair-h operations, never a covariance API."""

    assert set(Distribution.__abstractmethods__) == {
        "conditional_mean",
        "conditional_variance_diag",
    }
    assert not hasattr(Distribution, "covariance")
    assert hasattr(VineCopulaDistribution, "h_function")
    assert hasattr(VineCopulaDistribution, "inverse_h_function")


def test_vine_host_estimator_timer_synchronises_around_cuda_transfers() -> None:
    """Vine host timing brackets synchronisation and excludes pending CUDA work."""

    source = inspect.getsource(VineCopulaEstimator._distribution_query)
    started = source.index("started = time.perf_counter_ns()")
    assert source.index("_synchronise(self.device)") < started
    assert source.rindex("_synchronise(self.device)") > started


def _manual_h(u: np.ndarray, v: np.ndarray, family: str, rho: float) -> np.ndarray:
    if family == "independence":
        return u
    if family == "gaussian":
        return stats.norm.cdf((stats.norm.ppf(u) - rho * stats.norm.ppf(v)) / np.sqrt(1 - rho**2))
    z_u = stats.t.ppf(u, df=5)
    z_v = stats.t.ppf(v, df=5)
    argument = (z_u - rho * z_v) * np.sqrt(6 / ((5 + z_v**2) * (1 - rho**2)))
    return stats.t.cdf(argument, df=6)


def test_non_gaussian_methods_are_isolated_extensions_of_shared_interfaces() -> None:
    """Student-t and vine methods extend shared interfaces without a new axis."""

    assert issubclass(StudentTDistribution, Distribution)
    assert issubclass(VineCopulaDistribution, Distribution)
    assert issubclass(StudentTCopulaEstimator, Estimator)
    assert issubclass(VineCopulaEstimator, Estimator)
    assert StudentTDistribution is not VineCopulaDistribution
    assert StudentTCopulaEstimator is not VineCopulaEstimator


@pytest.mark.parametrize("family,rho", [("independence", 0.0), ("gaussian", 0.6), ("student_t", -0.45)])
def test_pair_h_and_inverse_h_known_answers_in_both_tails(family: str, rho: float) -> None:
    distribution = VineCopulaDistribution()
    u = np.array([1.0e-4, 0.23, 0.91, 1.0 - 1.0e-4])
    v = np.array([0.73, 0.5, 0.19, 0.81])
    expected = np.clip(_manual_h(u, v, family, rho), 1.0e-6, 1.0 - 1.0e-6)
    actual = distribution.h_function(u, v, family=family, parameters=rho)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)
    recovered = distribution.inverse_h_function(actual, v, family=family, parameters=rho)
    if family == "independence":
        expected_recovered = expected
    elif family == "gaussian":
        expected_recovered = stats.norm.cdf(
            rho * stats.norm.ppf(v)
            + np.sqrt(1 - rho**2) * stats.norm.ppf(expected)
        )
    else:
        z_v = stats.t.ppf(v, df=5)
        latent = rho * z_v + stats.t.ppf(expected, df=6) * np.sqrt(
            (5 + z_v**2) * (1 - rho**2) / 6
        )
        expected_recovered = stats.t.cdf(latent, df=5)
    np.testing.assert_allclose(
        recovered,
        np.clip(expected_recovered, 1.0e-6, 1.0 - 1.0e-6),
        rtol=0,
        atol=2e-12,
    )


def test_vine_distribution_uses_vectorised_special_functions() -> None:
    source = inspect.getsource(VineCopulaDistribution)
    assert "special.ndtri" in source
    assert "special.ndtr" in source
    assert "special.stdtr" in source
    assert "special.stdtrit" in source


def test_vine_distribution_owns_only_pure_probability_operations() -> None:
    source = inspect.getsource(VineCopulaDistribution)
    public_methods = {
        name for name in VineCopulaDistribution.__dict__ if not name.startswith("_")
    }
    assert public_methods == {
        "h_function",
        "inverse_h_function",
        "conditional_samples",
        "conditional_mean",
        "conditional_variance_diag",
    }
    assert "self.fit_state" not in source
    assert "estimator.fit_state =" not in source


def test_vine_fit_does_not_depend_on_truth_generator_or_generator_parameters() -> None:
    """The fitted vine consumes only observed exact values and its committed fit state."""

    estimator_source = inspect.getsource(VineCopulaEstimator)
    distribution_source = inspect.getsource(VineCopulaDistribution)
    assert "generate_vine_d8_truth" not in estimator_source
    assert "generator_families" not in estimator_source
    assert "generator_parameters" not in estimator_source
    assert "special.ndtri" in distribution_source


def test_vine_conditional_diagnostics_are_explicit_distribution_operations() -> None:
    source = inspect.getsource(VineCopulaDistribution)
    assert "def conditional_mean(" in source
    assert "def conditional_variance_diag(" in source
    assert VineCopulaDistribution().conditional_variance_diag(None, None, None, None, None) is None


def test_vine_sampler_uses_32_base_uniforms_and_32_antithetic_partners() -> None:
    source = inspect.getsource(VineCopulaDistribution.conditional_samples)
    assert "rng.random((32, dormant_indices.size), dtype=np.float64)" in source
    assert "antithetic_uniforms = 1.0 - base_uniforms" in source
    assert "np.concatenate((base_uniforms, antithetic_uniforms), axis=0)" in source
    assert "samples = np.empty((64, dormant_indices.size), dtype=np.float64)" in source


def test_vine_sampler_contains_both_tail_recursions_and_inverse_margin_mean() -> None:
    source = inspect.getsource(VineCopulaDistribution.conditional_samples)
    assert "for position in range(right + 1, len(order))" in source
    assert "for position in range(left - 1, -1, -1)" in source
    assert "uniforms_by_position[position - 2]" in source
    assert "uniforms_by_position[position + 2]" in source
    assert "margin.inverse(np.array([uniforms_by_position[int(position)]]), clip=clip)" in source
    assert "reordered.mean(axis=0, dtype=np.float64)" in source


def test_vine_pair_inputs_are_clipped_before_probability_law() -> None:
    distribution = VineCopulaDistribution()
    result = distribution.h_function(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        family="independence",
        parameters=0.0,
    )
    np.testing.assert_array_equal(result, [1.0e-6, 1.0 - 1.0e-6])


def test_vine_is_fixed_depth_two_with_independent_higher_trees() -> None:
    """The implementation stores only tree one and tree two pair families."""

    source = inspect.getsource(VineCopulaEstimator)
    assert "self.truncation_depth != 2" in source
    assert "tree1_families" in source
    assert "tree2_families" in source
    assert "tree3_families" not in source
    refit_source = inspect.getsource(VineCopulaEstimator._refit)
    assert "self.M[:, first] & self.M[:, second]" in refit_source
    assert "self.M[:, left] & self.M[:, middle] & self.M[:, right]" in refit_source


def test_vine_state_is_edge_local_and_has_no_global_lowrank_pairwise_surface() -> None:
    """The fixed vine stores edge and triple support only, without a global 252-square state."""

    source = inspect.getsource(VineCopulaEstimator)
    assert "252" not in source
    assert "pairwise" not in source.lower()
    assert "tree1_families" in source
    assert "tree2_families" in source


def test_vine_independence_bic_uses_parameter_free_zero_log_likelihood() -> None:
    values = np.linspace(0.1, 0.9, 32, dtype=np.float64)
    scores = _family_bic_scores(values, values[::-1])
    assert scores["independence"] == 0.0


def test_vine_parameter_fit_uses_declared_bounded_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    import cat.estimators.vine_copula as module

    calls: dict[str, object] = {}

    def fake_minimize_scalar(*args: object, **kwargs: object) -> object:
        calls["args"] = args
        calls["kwargs"] = kwargs
        return type("Result", (), {"success": True, "fun": 2.0, "x": 0.25})()

    monkeypatch.setattr(module.optimize, "minimize_scalar", fake_minimize_scalar)
    fitted = _fit_parameter(
        np.linspace(0.1, 0.9, 16, dtype=np.float64),
        np.linspace(0.2, 0.8, 16, dtype=np.float64),
        "gaussian",
    )
    assert fitted == (0.25, -2.0)
    assert calls["kwargs"] == {
        "method": "bounded",
        "bounds": (-0.95, 0.95),
        "options": {"xatol": 1.0e-8, "maxiter": 256},
    }


def test_vine_parameter_fit_reuses_fixed_normal_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cat.estimators.vine_copula as module

    ppf_calls = 0
    original_ppf = module.stats.norm.ppf

    def counting_ppf(values: object) -> object:
        nonlocal ppf_calls
        ppf_calls += 1
        return original_ppf(values)

    def evaluate_objective(objective: object, **kwargs: object) -> object:
        del kwargs
        objective(-0.25)  # type: ignore[operator]
        objective(0.25)  # type: ignore[operator]
        return type("Result", (), {"success": True, "fun": 2.0, "x": 0.25})()

    monkeypatch.setattr(module.stats.norm, "ppf", counting_ppf)
    monkeypatch.setattr(module.optimize, "minimize_scalar", evaluate_objective)
    _fit_parameter(
        np.linspace(0.1, 0.9, 16, dtype=np.float64),
        np.linspace(0.2, 0.8, 16, dtype=np.float64),
        "gaussian",
    )

    assert ppf_calls == 2


@pytest.mark.cuda
def test_vine_refit_caches_empirical_uniforms_per_coordinate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(8142))
    observations = rng.normal(size=(257, 4)).astype(np.float32)
    for step in range(256):
        estimator.observe(indices, count, torch.from_numpy(observations[step]).to(device), step=step)

    import cat.estimators.vine_copula as module

    calls = 0
    original_forward = module.EmpiricalMargin.forward

    def counting_forward(self: object, query: object, *, clip: float = 1.0e-6) -> object:
        nonlocal calls
        calls += 1
        return original_forward(self, query, clip=clip)  # type: ignore[arg-type]

    monkeypatch.setattr(module.EmpiricalMargin, "forward", counting_forward)
    estimator.observe(
        indices,
        count,
        torch.from_numpy(observations[256]).to(device),
        step=256,
    )

    assert calls == estimator.dimension


@pytest.mark.cuda
def test_vine_refit_builds_both_tree_two_conditionals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(9173))
    observations = rng.normal(size=(257, 4)).astype(np.float32)
    for step in range(256):
        estimator.observe(indices, count, torch.from_numpy(observations[step]).to(device), step=step)

    calls = 0
    original_h_function = estimator.distribution.h_function

    def counting_h_function(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original_h_function(*args, **kwargs)

    monkeypatch.setattr(estimator.distribution, "h_function", counting_h_function)
    estimator.observe(
        indices,
        count,
        torch.from_numpy(observations[256]).to(device),
        step=256,
    )

    assert calls == 2 * (estimator.dimension - 2)


@pytest.mark.parametrize("result", [(False, 0.0, 0.1), (True, float("inf"), 0.1), (True, 0.0, float("nan"))])
def test_vine_ineligible_nonconverged_or_nonfinite_fit_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    result: tuple[bool, float, float],
) -> None:
    import cat.estimators.vine_copula as module

    success, objective, parameter = result
    monkeypatch.setattr(
        module.optimize,
        "minimize_scalar",
        lambda *args, **kwargs: type(
            "Result", (), {"success": success, "fun": objective, "x": parameter}
        )(),
    )
    assert _fit_parameter(
        np.linspace(0.1, 0.9, 16, dtype=np.float64),
        np.linspace(0.2, 0.8, 16, dtype=np.float64),
        "gaussian",
    ) is None


def _estimator(*, device: str = "cuda") -> VineCopulaEstimator:
    return VineCopulaEstimator(
        4,
        options=EstimatorOptions(name="vine_copula", vine_copula=VineEstimatorOptions()),
        runtime=EstimatorRuntime(
            device=torch.device(device),
            seed=73,
            expected_warmup_observations=256,
            family_selection_observations=256,
            vine_order=(0, 1, 2, 3),
            distribution=DistributionOptions(
                name="vine_copula",
                vine_copula=VineDistributionOptions(),
            ),
        ),
    )


def test_vine_copula_rejects_cpu_device_constructor() -> None:
    with pytest.raises(CATConfigurationError, match="CUDA|CPU fallback"):
        _estimator(device="cpu")


@pytest.mark.cuda
def test_vine_families_freeze_estimate_is_read_only_and_refit_commits() -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(9123))
    observations = rng.normal(size=(257, 4)).astype(np.float32)
    observations[:, 1] += 0.6 * observations[:, 0]
    observations[:, 2] -= 0.4 * observations[:, 1]
    for step in range(256):
        estimator.observe(indices, count, torch.from_numpy(observations[step]).to(device), step=step)
    assert estimator.fit_state is not None
    initial = estimator.fit_state
    families = (initial.tree1_families, initial.tree2_families)
    digest = initial.state_digest
    assert initial.order == (0, 1, 2, 3)
    assert len(initial.tree1_families) == 3
    assert len(initial.tree2_families) == 2
    assert initial.tree1_support.shape == (3,)
    assert initial.tree2_support.shape == (2,)
    for coordinate, margin in enumerate(initial.margins):
        assert margin is not None
        uniforms = estimator._uniforms(np.array([0]), coordinate, margin)
        assert np.all(uniforms >= 1.0e-6)
        assert np.all(uniforms <= 1.0 - 1.0e-6)

    active = torch.tensor([1, 2, 0, 0], dtype=torch.int64, device=device)
    dormant = torch.tensor([0, 3, 0, 0], dtype=torch.int64, device=device)
    first = estimator.estimate(
        active,
        torch.tensor(2, device=device),
        dormant,
        torch.tensor(2, device=device),
        torch.tensor([0.2, -0.1, 0.0, 0.0], device=device),
        step=256,
    ).values.clone()
    second = estimator.estimate(
        active,
        torch.tensor(2, device=device),
        dormant,
        torch.tensor(2, device=device),
        torch.tensor([0.2, -0.1, 0.0, 0.0], device=device),
        step=256,
    ).values
    assert torch.equal(first, second)
    assert estimator.fit_state is initial
    assert estimator.fit_state.state_digest == digest

    estimator.observe(indices, count, torch.from_numpy(observations[256]).to(device), step=256)
    assert estimator.fit_state is not None
    assert estimator.host_telemetry[-1]["h2d_bytes"] == estimator.dimension * estimator.mean_out.element_size()
    assert (estimator.fit_state.tree1_families, estimator.fit_state.tree2_families) == families
    assert estimator.fit_state.state_digest != digest
    report = estimator._fit_report()
    assert report["fit_policy"] == "online_masked_vine"
    assert report["empirical_forward_cdf_id"] == "empirical_forward_cdf"
    assert set(report["pair_families"]) <= {"independence", "gaussian", "student_t"}
    assert report["family_refit_interval_steps"] == 0
    assert report["parameter_refit_interval_steps"] == 1
    assert report["student_pair_degrees_of_freedom"] == 5.0
    assert report["conditional_samples"] == 64
    assert report["truncation_depth"] == 2
    assert report["minimum_edge_support"] == 16
    assert report["vine_order_sha256"]
    assert len(report["pair_family_by_edge"]) == 5
    assert len(report["pair_parameter_by_edge"]) == 5
    assert len(report["bic_by_edge_and_family"]) == 5
    assert set(report["bic_by_edge_and_family"][0]) == {"independence", "gaussian", "student_t"}
    assert report["parameter_refit_count"] == 1
    assert report["fit_state_sha256"] == report["state_digest"]
    assert report["unconditional_variance_diag"] == [
        float(value) for value in estimator.fit_state.marginal_variances
    ]
    assert report["unconditional_variance_diag_available"] is True
    assert report["unconditional_variance_trace"] == pytest.approx(
        float(np.asarray(estimator.fit_state.marginal_variances, dtype=np.float64).sum())
    )
    assert report["covariance_psd_applicability"]["reason"] == "non_gaussian_fit"
    assert report["host_operation_summary"]["estimate"]["call_count"] == 2
    assert estimator.report()["state_digest"] == estimator.fit_state.state_digest
    snapshot = estimator.snapshot_state()
    assert snapshot["X"].shape == (256, 4)
    assert snapshot["fit_state"]["state_digest"] == estimator.fit_state.state_digest


@pytest.mark.cuda
def test_vine_parameter_refit_does_not_recompute_frozen_family_bic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Online parameter updates preserve the family-selection evidence."""

    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(3817))
    observations = rng.normal(size=(257, 4)).astype(np.float32)
    for step in range(256):
        estimator.observe(indices, count, torch.from_numpy(observations[step]).to(device), step=step)
    previous = estimator.fit_state
    assert previous is not None
    previous_bic = (previous.tree1_bic, previous.tree2_bic)

    import cat.estimators.vine_copula as module

    def fail_if_called(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("frozen family BIC must not be recomputed during parameter refit")

    monkeypatch.setattr(module, "_family_bic_scores", fail_if_called)
    estimator.observe(indices, count, torch.from_numpy(observations[256]).to(device), step=256)

    assert estimator.fit_state is not None
    assert (estimator.fit_state.tree1_bic, estimator.fit_state.tree2_bic) == previous_bic


@pytest.mark.cuda
def test_vine_failed_commit_retains_previous_state(monkeypatch: pytest.MonkeyPatch) -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(1234))
    for step, row in enumerate(rng.normal(size=(256, 4)).astype(np.float32)):
        estimator.observe(indices, count, torch.from_numpy(row).to(device), step=step)
    previous = estimator.fit_state
    assert previous is not None
    rejected = estimator.fit_commit_rejected_nonfinite

    import cat.estimators.vine_copula as module
    original = module.immutable_array
    calls = 0

    def fail_once(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("independent forced commit failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "immutable_array", fail_once)
    estimator.observe(indices, count, torch.from_numpy(rng.normal(size=4).astype(np.float32)).to(device), step=256)
    assert estimator.fit_state is previous
    assert estimator.fit_state.state_digest == previous.state_digest
    assert estimator.fit_commit_rejected_nonfinite == rejected + 1


@pytest.mark.cuda
def test_vine_failed_supported_edge_rejects_partial_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A supported edge failure rejects the whole candidate fit, including other edges."""

    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(4567))
    for step, row in enumerate(rng.normal(size=(256, 4)).astype(np.float32)):
        estimator.observe(indices, count, torch.from_numpy(row).to(device), step=step)
    previous = estimator.fit_state
    assert previous is not None
    rejected = estimator.fit_commit_rejected_nonfinite

    import cat.estimators.vine_copula as module

    monkeypatch.setattr(module, "_fit_parameter", lambda *args, **kwargs: None)
    estimator.observe(indices, count, torch.from_numpy(rng.normal(size=4).astype(np.float32)).to(device), step=256)

    assert estimator.fit_state is previous
    assert estimator.fit_state.state_digest == previous.state_digest
    assert estimator.fit_commit_rejected_nonfinite == rejected + 1


@pytest.mark.cuda
def test_vine_active_values_are_aligned_to_non_prefix_active_indices() -> None:
    estimator = _estimator()
    device = estimator.device
    active = torch.tensor([1, 3, 0, 0], dtype=torch.int64, device=device)
    values = torch.tensor([10.0, 30.0, -999.0, -999.0], dtype=torch.float32, device=device)

    estimator.observe(active, torch.tensor(2, device=device), values, step=0)

    np.testing.assert_array_equal(estimator.M[0], [False, True, False, True])
    np.testing.assert_allclose(estimator.X[0], [0.0, 10.0, 0.0, 30.0])


@pytest.mark.cuda
def test_vine_observation_ring_is_masked_and_estimates_do_not_enter_it() -> None:
    """The shared time-aligned ring stores only exact active observations."""

    estimator = _estimator()
    device = estimator.device
    active = torch.tensor([1, 3, 0, 0], dtype=torch.int64, device=device)
    values = torch.tensor([10.0, 30.0, -999.0, -999.0], dtype=torch.float32, device=device)

    estimator.observe(active, torch.tensor(2, device=device), values, step=7)
    before = (estimator.X.copy(), estimator.M.copy(), estimator.step_id.copy())
    estimator.estimate(
        active,
        torch.tensor(2, device=device),
        torch.tensor([0, 2, 0, 0], dtype=torch.int64, device=device),
        torch.tensor(2, device=device),
        values,
        step=8,
    )

    assert estimator.X.shape == (256, 4)
    assert estimator.X.dtype == np.float64
    assert estimator.M.shape == (256, 4)
    assert estimator.M.dtype == np.bool_
    assert estimator.step_id.shape == (256,)
    np.testing.assert_array_equal(estimator.X, before[0])
    np.testing.assert_array_equal(estimator.M, before[1])
    np.testing.assert_array_equal(estimator.step_id, before[2])
    np.testing.assert_array_equal(estimator.M[0], [False, True, False, True])
    np.testing.assert_array_equal(estimator.M[0, [0, 2]], [False, False])


@pytest.mark.cuda
def test_vine_margin_refit_excludes_evicted_exact_entries() -> None:
    estimator = _estimator()
    device = estimator.device
    all_indices = torch.arange(4, dtype=torch.int64, device=device)
    all_count = torch.tensor(4, dtype=torch.int64, device=device)
    for step in range(256):
        row = torch.tensor(
            [float(step), 0.1, 0.2, 0.3],
            dtype=torch.float32,
            device=device,
        )
        estimator.observe(all_indices, all_count, row, step=step)

    active = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=device)
    count = torch.tensor(1, dtype=torch.int64, device=device)
    for offset in range(16):
        values = torch.tensor(
            [1000.0 + offset, 0.0, 0.0, 0.0],
            dtype=torch.float32,
            device=device,
        )
        estimator.observe(active, count, values, step=256 + offset)

    assert estimator.fit_state is not None
    retained = set(int(value) for value in estimator.fit_state.margins[0].values.tolist())
    assert retained == set(range(16, 256)) | set(range(1000, 1016))
    assert not retained.intersection(range(16))


@pytest.mark.cuda
def test_vine_host_transfer_telemetry_reconciles() -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    values = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    estimator.observe(indices, count, values, step=0)
    expected = count.element_size() + indices.numel() * indices.element_size() + values.numel() * values.element_size()
    assert estimator.host_telemetry[-1]["d2h_bytes"] == expected
    report = estimator._fit_report()
    assert report["host_operation_summary"]["observe"]["d2h_bytes"] == expected
    assert report["host_operation_summary"]["observe"]["d2h_bytes"] == sum(
        int(item["d2h_bytes"])
        for item in estimator.host_telemetry
        if item["operation"] == "observe"
    )
    assert report["host_operation_summary"]["observe"]["h2d_bytes"] == sum(
        int(item["h2d_bytes"])
        for item in estimator.host_telemetry
        if item["operation"] == "observe"
    )
    assert report["classical_estimator_observe_d2h_bytes"] == expected
    assert report["classical_estimator_estimate_call_count"] == 0
    assert report["classical_estimator_d2h_bytes"] == expected
    assert report["classical_estimator_h2d_bytes"] == 0
    assert report["empirical_forward_cdf_id"] == "empirical_forward_cdf"


def test_vine_report_excludes_unavailable_trace_and_calibration_products() -> None:
    """Vine reporting does not advertise unsupported secondary products."""

    report = _estimator()._fit_report()
    for key in (
        "conditional_variance_trace",
        "conditional_distribution_variance",
        "calibration",
        "rao_blackwell",
    ):
        assert key not in report
    assert report["unconditional_variance_diag"] is None
    assert report["unconditional_variance_diag_available"] is False
    assert report["unconditional_variance_trace"] is None
    assert report["covariance_psd_applicability"] == {
        "applicability": "not_applicable",
        "reason": "non_gaussian_fit",
    }


@pytest.mark.cuda
def test_vine_support_report_persists_per_tree_minima_and_quantiles() -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(771))
    for step, row in enumerate(rng.normal(size=(256, 4)).astype(np.float32)):
        estimator.observe(indices, count, torch.from_numpy(row).to(device), step=step)
    assert estimator.fit_state is not None

    estimator.observe(
        torch.tensor([0, 1, 2, 0], device=device),
        torch.tensor(3, device=device),
        torch.tensor([1.0, 2.0, -1.0, 99.0], device=device),
        step=256,
    )
    report = estimator._fit_report()

    np.testing.assert_array_equal(report["tree1_support"], [256, 256, 255])
    np.testing.assert_array_equal(report["tree2_support"], [256, 255])
    assert report["tree1_support_min"] == 255.0
    assert report["tree1_support_q25"] == 255.5
    assert report["tree1_support_median"] == 256.0
    assert report["tree1_support_q75"] == 256.0
    assert report["tree1_support_q95"] == 256.0
    assert report["tree2_support_min"] == 255.0
    assert report["tree2_support_q25"] == 255.25
    assert report["tree2_support_median"] == 255.5
    assert report["tree2_support_q75"] == 255.75
    assert report["tree2_support_q95"] == 255.95


@pytest.mark.cuda
def test_vine_variance_scores_remain_disabled_after_fit() -> None:
    """Selector capability must not be inferred from variance tensor presence."""

    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(4, dtype=torch.int64, device=device)
    count = torch.tensor(4, dtype=torch.int64, device=device)
    rng = np.random.Generator(np.random.PCG64(881))
    for step, row in enumerate(rng.normal(size=(256, 4)).astype(np.float32)):
        estimator.observe(indices, count, torch.from_numpy(row).to(device), step=step)

    assert estimator.fit_state is not None
    assert estimator._variance() is not None
    assert estimator.variance_score_available is False


def _host_vine_estimator() -> VineCopulaEstimator:
    """Build CPU-owned fit state for reporting tests without invoking the CUDA constructor."""
    estimator = object.__new__(VineCopulaEstimator)
    estimator.dimension = 4
    estimator.options = EstimatorOptions(name="vine_copula", vine_copula=VineEstimatorOptions())
    estimator.device = torch.device("cpu")
    estimator.distribution = VineCopulaDistribution()
    estimator.order = (0, 1, 2, 3)
    estimator.history_window = 256
    estimator.minimum_edge_support = 16
    estimator.family_selection_observations = 256
    estimator.uniform_clip = 1.0e-6
    estimator.conditional_samples = 64
    estimator.truncation_depth = 2
    estimator.student_pair_df = 5.0
    estimator.X = np.random.default_rng(73).normal(size=(256, 4))
    estimator.M = np.ones((256, 4), dtype=np.bool_)
    estimator.observation_count = 256
    estimator.fit_state = None
    estimator.margin_insufficient_support = np.zeros(4, dtype=np.int64)
    estimator.tree1_insufficient_support = np.zeros(3, dtype=np.int64)
    estimator.tree2_insufficient_support = np.zeros(2, dtype=np.int64)
    estimator.fit_commit_count = 0
    estimator.warmup_edge_support_min = None
    estimator.parameter_refit_count = 0
    estimator.fit_commit_rejected_nonfinite = 0
    estimator.fit_evidence_step = None
    estimator.fit_evidence_valid = None
    estimator.fit_evidence_invalid_steps = []
    estimator._mean_host = torch.empty(4, dtype=torch.float32, pin_memory=False)
    estimator._variance_host = torch.empty(4, dtype=torch.float32, pin_memory=False)
    estimator.variance_buffer = torch.zeros(4)
    estimator.last_conditional_pair_mean_variance = None
    estimator.last_conditional_sample_standard_error = None
    estimator.last_conditional_sample_standard_error_max = None
    estimator.host_telemetry = []
    return estimator


def test_vine_bic_report_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """BIC reporting matches the fixed candidate selection without changing the winner."""
    import cat.estimators.vine_copula as module

    monkeypatch.setattr(module, "_fit_parameter", lambda u, v, family: (0.2, 3.0 if family == "gaussian" else 1.0))
    values = np.linspace(0.1, 0.9, 16)
    scores = _family_bic_scores(values, values)
    assert scores["independence"] == 0.0
    assert scores["gaussian"] == pytest.approx(-6.0 + np.log(16))
    assert scores["student_t"] == pytest.approx(-2.0 + np.log(16))
    assert _select_family(values, values) == ("gaussian", 0.2)


def test_vine_fit_report_lifecycle_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report committed warm-up and online support across accepted and rejected fits."""
    import cat.estimators.vine_copula as module

    monkeypatch.setattr(module, "_fit_parameter", lambda u, v, family: (0.2, 3.0))
    estimator = _host_vine_estimator()
    assert estimator._fit_report()["warmup_edge_support_min"] is None
    estimator._refit()
    warmup = estimator._fit_report()
    assert warmup["warmup_edge_support_min"] == 256
    assert warmup["online_fit_commit_count"] == 0
    estimator.M[0, 3] = False
    estimator.observation_count += 1
    estimator._refit()
    report = estimator._fit_report()
    assert report["warmup_edge_support_min"] == 256
    assert report["online_fit_commit_count"] == 1
    for tree, supports in (("one", [256, 256, 255]), ("two", [256, 255])):
        assert report[f"tree_{tree}_online_support_min"] == min(supports)
        expected = dict(zip(("q25", "median", "q75", "q95"), np.quantile(supports, [0.25, 0.5, 0.75, 0.95])))
        assert report[f"tree_{tree}_online_support_quantiles"] == pytest.approx(expected)
    monkeypatch.setattr(module, "_fit_parameter", lambda *args: None)
    estimator.M[1, 3] = False
    estimator._refit()
    rejected = estimator._fit_report()
    for key in ("warmup_edge_support_min", "online_fit_commit_count", "tree_one_online_support_min", "tree_two_online_support_min", "tree_one_online_support_quantiles", "tree_two_online_support_quantiles"):
        assert rejected[key] == report[key]
    assert rejected["fit_commit_rejected_nonfinite"] == 1


@pytest.mark.parametrize("online", [False, True])
def test_vine_tree_two_conditions_both_endpoints_in_vine_order(monkeypatch: pytest.MonkeyPatch, online: bool) -> None:
    """Tree-two fitting uses right given middle and masks the same retained rows."""
    import cat.estimators.vine_copula as module

    estimator = _host_vine_estimator()
    estimator.order = (2, 0, 3, 1)
    fitted: list[tuple[np.ndarray, np.ndarray]] = []
    families = [("gaussian", 0.35), ("student_t", -0.3), ("gaussian", 0.2),
                ("gaussian", 0.1), ("student_t", -0.1)]
    def select(u: np.ndarray, v: np.ndarray) -> tuple[str, float]:
        fitted.append((u.copy(), v.copy()))
        return families[len(fitted) - 1]
    monkeypatch.setattr(module, "_family_bic_scores", lambda *_args: {})
    monkeypatch.setattr(module, "_select_family", select)
    estimator._refit()
    assert estimator.fit_state is not None
    if online:
        fitted.clear()
        estimator.M[0, 0] = False
        estimator.M[1, 1] = False
        def fit(u: np.ndarray, v: np.ndarray, family: str) -> tuple[float, float]:
            fitted.append((u.copy(), v.copy()))
            return {"gaussian": (0.25, 1.0), "student_t": (-0.2, 1.0), "independence": (0.0, 0.0)}[family]
        monkeypatch.setattr(module, "_fit_parameter", fit)
        estimator.observation_count += 1
        estimator._refit()
    state = estimator.fit_state
    assert state is not None
    assert state.tree1_families == ("gaussian", "student_t", "gaussian")
    assert state.tree2_families == ("gaussian", "student_t")
    uniforms = [margin.forward(estimator.X[:, coordinate], clip=estimator.uniform_clip)
                for coordinate, margin in enumerate(state.margins)]
    for edge in range(2):
        left, middle, right = estimator.order[edge:edge + 3]
        rows = np.flatnonzero(estimator.M[:, left] & estimator.M[:, middle] & estimator.M[:, right])
        left_expected = estimator.distribution.h_function(uniforms[left], uniforms[middle],
            family=state.tree1_families[edge], parameters=state.tree1_parameters[edge])[rows]
        right_expected = estimator.distribution.h_function(uniforms[right], uniforms[middle],
            family=state.tree1_families[edge + 1], parameters=state.tree1_parameters[edge + 1])[rows]
        np.testing.assert_allclose(fitted[3 + edge][0], left_expected)
        np.testing.assert_allclose(fitted[3 + edge][1], right_expected)


@pytest.mark.parametrize("failure_path", ["tree1", "tree2", "nonfinite"])
def test_vine_rejection_evidence_preserves_step_and_prior_fit(monkeypatch: pytest.MonkeyPatch, failure_path: str) -> None:
    """A rejected refit records its step and a later success cannot erase it."""
    import cat.estimators.vine_copula as module

    estimator = _host_vine_estimator()
    estimator._next_row = 0
    estimator._retained_rows = 256
    estimator.step_id = np.arange(256, dtype=np.int64)
    estimator.mean_out = torch.zeros(4)
    monkeypatch.setattr(module, "_family_bic_scores", lambda *_args: {})
    monkeypatch.setattr(module, "_select_family", lambda *_args: ("gaussian", 0.2))
    estimator._refit()
    prior = estimator.fit_state
    assert prior is not None
    calls = 0
    def reject(u: np.ndarray, v: np.ndarray, family: str) -> tuple[float, float] | None:
        nonlocal calls
        calls += 1
        if failure_path == "tree1" and calls == 1 or failure_path == "tree2" and calls == 4:
            return None
        if failure_path == "nonfinite" and calls == 1:
            return float("nan"), 0.0
        return 0.2, 0.0
    monkeypatch.setattr(module, "_fit_parameter", reject)
    indices = torch.arange(4)
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    estimator.observe(indices, torch.tensor(4), values, step=256)
    assert estimator.fit_state is prior and estimator.fit_state.state_digest == prior.state_digest
    assert estimator.fit_commit_rejected_nonfinite == 1
    rejected = estimator._fit_report()
    assert rejected["fit_evidence_step"] == 256 and rejected["fit_evidence_valid"] is False
    assert rejected["fit_evidence_invalid_steps"] == [256]
    monkeypatch.setattr(module, "_fit_parameter", lambda *_args: (0.1, 0.0))
    estimator.observe(indices, torch.tensor(4), values + 1, step=257)
    report = estimator._fit_report()
    assert report["fit_evidence_step"] == 257 and report["fit_evidence_valid"] is True
    assert report["fit_evidence_invalid_steps"] == [256]
    assert report["fit_commit_rejected_nonfinite"] == 1


def test_vine_host_failure_latch_skips_query_and_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    import cat.estimators.vine_copula as module

    estimator = _host_vine_estimator()
    monkeypatch.setattr(module, "_family_bic_scores", lambda *_args: {})
    monkeypatch.setattr(module, "_select_family", lambda *_args: ("gaussian", 0.2))
    estimator._refit()
    original_state = estimator.fit_state
    original_values = estimator.X.copy()
    original_count = estimator.observation_count
    original_commits = estimator.fit_commit_count

    class ForbiddenValues:
        def __getitem__(self, _key):
            raise AssertionError("failed transaction read values")

    result = estimator.estimate(ForbiddenValues(), 0, ForbiddenValues(), 0, ForbiddenValues(), step=256)
    estimator.observe(ForbiddenValues(), 0, ForbiddenValues(), step=256)
    assert result.values is None
    assert estimator.fit_state is original_state
    np.testing.assert_array_equal(estimator.X, original_values)
    assert estimator.observation_count == original_count
    assert estimator.fit_commit_count == original_commits
