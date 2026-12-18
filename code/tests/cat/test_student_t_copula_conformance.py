"""Known-answer and lifecycle conformance for the Student-t copula estimator."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import inspect
import pytest
import torch
from scipy import stats
from pathlib import Path

from cat.common import CATConfigurationError
from cat.distributions.empirical import EmpiricalMargin
from cat.distributions.student_t import StudentTDistribution
from cat.distributions.student_t import _seed128
from cat.estimators.base import _EstimatorRuntime as EstimatorRuntime
from cat.estimators.student_t_copula import StudentTCopulaEstimator
from cat.options import (
    DistributionOptions,
    EstimatorOptions,
    StudentDistributionOptions,
    StudentEstimatorOptions,
)


def _host_fit(values: np.ndarray, mask: np.ndarray) -> StudentTCopulaEstimator:
    """Build host fit state without invoking the CUDA constructor."""

    estimator = object.__new__(StudentTCopulaEstimator)
    dimension = values.shape[1]
    estimator.dimension = dimension
    estimator.history_window = 256
    estimator.minimum_pair_support = 16
    estimator.uniform_clip = 1.0e-6
    estimator.degrees_of_freedom = 5.0
    estimator.distribution = StudentTDistribution()
    estimator._ppf_workers = 1
    estimator.device = torch.device("cpu")
    estimator._mean_host = torch.empty(dimension, dtype=torch.float32)
    estimator._variance_host = torch.empty(dimension, dtype=torch.float32)
    estimator.variance_buffer = torch.zeros(dimension)
    estimator.X = np.zeros((256, dimension))
    estimator.M = np.zeros((256, dimension), dtype=bool)
    estimator.X[:len(values)] = values
    estimator.M[:len(mask)] = mask
    estimator._observed_float = estimator.M.astype(float)
    estimator._pair_support = estimator.M.astype(np.int64).T @ estimator.M.astype(np.int64)
    estimator._upper_triangle = np.triu(np.ones((dimension, dimension), dtype=bool), k=1)
    estimator._column_indices = np.arange(dimension)
    estimator._column_revision = np.ones(dimension, dtype=np.int64)
    estimator._margin_revision = np.full(dimension, -1, dtype=np.int64)
    estimator._latent_revision = np.full(dimension, -1, dtype=np.int64)
    estimator._fit_column_revision = np.full(dimension, -1, dtype=np.int64)
    estimator._latent_cache = [None] * dimension
    estimator.observation_count = len(values)
    estimator.fit_state = None
    estimator.margin_insufficient_support = np.zeros(dimension, dtype=np.int64)
    estimator.pair_insufficient_support = np.zeros((dimension, dimension), dtype=np.int64)
    estimator.fit_commit_count = 0
    estimator.fit_commit_rejected_nonfinite = 0
    return estimator


def _host_data() -> tuple[np.ndarray, np.ndarray]:
    """Return overlapping, nonconstant observations with missing values."""

    x = np.arange(32, dtype=float)
    values = np.column_stack((x, x * 0.4 + x % 3, -x * 0.2 + x % 5))
    mask = np.ones_like(values, dtype=bool)
    mask[::5, 0] = False
    mask[1::6, 1] = False
    mask[2::7, 2] = False
    return values, mask


def _oracle(values: np.ndarray, mask: np.ndarray) -> tuple[tuple[EmpiricalMargin, ...], np.ndarray]:
    """Compute joint-observation correlation and the specified PSD repair."""

    margins = tuple(EmpiricalMargin.fit(values[mask[:, i], i]) for i in range(values.shape[1]))
    correlation = np.eye(values.shape[1])
    for i in range(values.shape[1]):
        for j in range(i + 1, values.shape[1]):
            joint = mask[:, i] & mask[:, j]
            first = stats.t.ppf(margins[i].forward(values[joint, i]), df=5)
            second = stats.t.ppf(margins[j].forward(values[joint, j]), df=5)
            correlation[i, j] = correlation[j, i] = np.corrcoef(first, second)[0, 1]
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    repaired = (eigenvectors * np.maximum(eigenvalues, 1.0e-6)) @ eigenvectors.T
    diagonal = np.sqrt(np.diag(repaired))
    repaired = repaired / diagonal[:, None] / diagonal[None, :]
    np.fill_diagonal(repaired, 1.0)
    return margins, repaired


def test_student_masked_latent_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing latent values never affect the joint-observation correlation."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    original_empty = np.empty
    def poisoned_empty(shape: object, *args: object, **kwargs: object) -> np.ndarray:
        result = original_empty(shape, *args, **kwargs)
        if shape == 256 and result.dtype == np.float64:
            result.fill(np.nan)
        return result
    monkeypatch.setattr(np, "empty", poisoned_empty)
    estimator._refit()
    assert estimator.fit_state is not None
    _, expected = _oracle(values, mask)
    np.testing.assert_allclose(estimator.fit_state.correlation, expected, atol=1e-12)


def test_student_rejected_refit_recovery_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed candidate does not poison the next fit's margins and correlation."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    estimator._refit()
    previous = estimator.fit_state
    assert previous is not None
    estimator.X[3, 0] += 10
    estimator._column_revision[0] += 1
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "eigh", lambda *_: (_ for _ in ()).throw(np.linalg.LinAlgError()))
        estimator._refit()
    assert estimator.fit_state is previous
    assert estimator.fit_commit_count == 1
    assert estimator.fit_commit_rejected_nonfinite == 1
    estimator.X[4, 1] += 8
    estimator._column_revision[1] += 1
    estimator._refit()
    margins, expected = _oracle(estimator.X, estimator.M)
    assert estimator.fit_state is not None
    assert estimator.fit_commit_count == 2
    for actual, expected_margin in zip(estimator.fit_state.margins, margins, strict=True):
        np.testing.assert_array_equal(actual.values, expected_margin.values)
    np.testing.assert_allclose(estimator.fit_state.correlation, expected, atol=1e-12)


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("invalid", ["constant", "nonfinite"])
def test_student_supported_invalid_pair_host(prior: bool, invalid: str) -> None:
    """Supported invalid pairs reject the entire initial or subsequent candidate."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    if prior:
        estimator._refit()
    previous = estimator.fit_state
    estimator.X[estimator.M[:, 0], 0] = 1.0 if invalid == "constant" else np.nan
    estimator._column_revision[0] += 1
    estimator._refit()
    assert estimator.fit_state is previous
    assert estimator.fit_commit_count == int(prior)
    assert estimator.fit_commit_rejected_nonfinite == 1


@pytest.mark.parametrize("failure", ["margin", "margin_nonfinite", "latent", "latent_nonfinite", "eigh"])
@pytest.mark.parametrize("prior", [False, True])
def test_student_candidate_failure_host(monkeypatch: pytest.MonkeyPatch, failure: str, prior: bool) -> None:
    """Candidate construction failures preserve the committed fit exactly once."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    if prior:
        estimator._refit()
    previous = estimator.fit_state
    estimator._column_revision += 1
    def fail(*args: object, **kwargs: object) -> object:
        raise ValueError("invalid candidate")
    if failure == "margin":
        monkeypatch.setattr(EmpiricalMargin, "fit", fail)
    elif failure == "margin_nonfinite":
        original_fit = EmpiricalMargin.fit
        monkeypatch.setattr(EmpiricalMargin, "fit", lambda values: replace(original_fit(values), variance=np.nan))
    elif failure == "latent":
        monkeypatch.setattr(estimator, "_ppf", fail)
    elif failure == "latent_nonfinite":
        monkeypatch.setattr(estimator, "_ppf", lambda values: np.full_like(values, np.nan))
    else:
        monkeypatch.setattr(np.linalg, "eigh", fail)
    estimator._refit()
    assert estimator.fit_state is previous
    assert estimator.fit_commit_count == int(prior)
    assert estimator.fit_commit_rejected_nonfinite == 1


def test_student_insufficient_pair_support_retains_prior_host() -> None:
    """A pair below the support threshold retains its committed value."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    estimator._refit()
    previous = estimator.fit_state
    assert previous is not None
    estimator.M[15:, 0] = False
    estimator._observed_float = estimator.M.astype(float)
    estimator._pair_support = estimator.M.astype(np.int64).T @ estimator.M.astype(np.int64)
    estimator._column_revision[0] += 1
    estimator._refit()
    assert estimator.fit_state is not None
    assert estimator.fit_commit_rejected_nonfinite == 0
    np.testing.assert_allclose(estimator.fit_state.correlation, previous.correlation, atol=1e-12)


@pytest.mark.parametrize("invalid", [False, True])
def test_student_initial_mixed_pair_support_host(invalid: bool) -> None:
    """Validate supported pairs even when another initial pair lacks support."""

    x = np.arange(48, dtype=float)
    values = np.column_stack((x, x % 7, x * 0.5 + x % 3))
    mask = np.ones_like(values, dtype=bool)
    mask[:24, 0] = False
    mask[24:, 1] = False
    if invalid:
        values[24:, 0] = 1.0
    estimator = _host_fit(values, mask)
    estimator._refit()
    assert estimator.fit_state is None
    assert estimator.fit_commit_count == 0
    assert estimator.fit_commit_rejected_nonfinite == int(invalid)


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("error", [ValueError, RuntimeError, MemoryError])
def test_student_variance_staging_failure_is_atomic_host(monkeypatch: pytest.MonkeyPatch, prior: bool, error: type[Exception]) -> None:
    """A device staging failure leaves the complete previous fit observable."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    if prior:
        estimator._refit()
    previous = estimator.fit_state
    buffer = estimator.variance_buffer
    buffer_values = buffer.clone()
    revisions = estimator._fit_column_revision.copy()
    estimator._column_revision += 1
    def fail(*args: object, **kwargs: object) -> object:
        raise error("variance staging failed")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "from_numpy", fail)
        with pytest.raises(error, match="variance staging failed"):
            estimator._refit()
    assert estimator.fit_state is previous
    assert estimator.variance_buffer is buffer
    torch.testing.assert_close(estimator.variance_buffer, buffer_values)
    np.testing.assert_array_equal(estimator._fit_column_revision, revisions)
    assert estimator.fit_commit_count == int(prior)
    assert estimator.fit_commit_rejected_nonfinite == 0
    estimator._refit()
    assert estimator.fit_commit_count == int(prior) + 1
    margins, correlation = _oracle(estimator.X, estimator.M)
    for actual, expected in zip(estimator.fit_state.margins, margins, strict=True):
        np.testing.assert_array_equal(actual.values, expected.values)
    np.testing.assert_allclose(estimator.fit_state.correlation, correlation, atol=1e-12)


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("failure", ["revision", "count"])
def test_student_publication_staging_failure_is_atomic_host(prior: bool, failure: str) -> None:
    """A failed publication stage preserves state and allows an unchanged-ring retry."""

    class FailingRevision(np.ndarray):
        def copy(self, *args: object, **kwargs: object) -> np.ndarray:
            raise MemoryError("publication staging failed")

    class FailingCount(int):
        def __add__(self, other: object) -> int:
            raise MemoryError("publication staging failed")

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    if prior:
        estimator._refit()
    previous = estimator.fit_state
    buffer = estimator.variance_buffer
    buffer_values = buffer.clone()
    revisions = estimator._fit_column_revision.copy()
    estimator.X[3, 0] += 10
    estimator._column_revision[0] += 1
    if failure == "revision":
        estimator._column_revision = estimator._column_revision.view(FailingRevision)
    else:
        estimator.fit_commit_count = FailingCount(estimator.fit_commit_count)
    with pytest.raises(MemoryError, match="publication staging failed"):
        estimator._refit()
    assert estimator.fit_state is previous
    assert estimator.variance_buffer is buffer
    torch.testing.assert_close(buffer, buffer_values)
    np.testing.assert_array_equal(estimator._fit_column_revision, revisions)
    assert estimator.fit_commit_count == int(prior)
    assert estimator.fit_commit_rejected_nonfinite == 0
    estimator._column_revision = np.asarray(estimator._column_revision)
    estimator.fit_commit_count = int(estimator.fit_commit_count)
    estimator._refit()
    assert estimator.fit_commit_count == int(prior) + 1
    assert estimator.fit_state is not None
    margins, correlation = _oracle(estimator.X, estimator.M)
    for actual, expected in zip(estimator.fit_state.margins, margins, strict=True):
        np.testing.assert_array_equal(actual.values, expected.values)
    np.testing.assert_allclose(estimator.fit_state.correlation, correlation, atol=1e-12)


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
def test_student_variance_fp32_range_host(monkeypatch: pytest.MonkeyPatch, prior: bool, overflow: bool) -> None:
    """Reject unrepresentable variance before publishing a candidate buffer."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    if prior:
        estimator._refit()
    previous = estimator.fit_state
    buffer = estimator.variance_buffer
    buffer_values = buffer.clone()
    revisions = estimator._fit_column_revision.copy()
    estimator._column_revision += 1
    original_fit = EmpiricalMargin.fit
    maximum = float(np.finfo(np.float32).max)
    variance = maximum * (2.0 if overflow else 0.99)
    monkeypatch.setattr(EmpiricalMargin, "fit", lambda values: replace(original_fit(values), variance=variance))
    estimator._refit()
    assert estimator.fit_commit_rejected_nonfinite == int(overflow)
    assert estimator.fit_commit_count == int(prior) + int(not overflow)
    assert torch.isfinite(estimator.variance_buffer).all()
    if overflow:
        assert estimator.fit_state is previous
        assert estimator.variance_buffer is buffer
        torch.testing.assert_close(buffer, buffer_values)
        np.testing.assert_array_equal(estimator._fit_column_revision, revisions)
    else:
        assert estimator.fit_state is not None
        np.testing.assert_allclose(estimator.fit_state.marginal_variances, variance)
        torch.testing.assert_close(estimator.variance_buffer, torch.full_like(buffer, variance))


@pytest.mark.parametrize("constant", [False, True])
def test_student_near_constant_joint_latent_host(monkeypatch: pytest.MonkeyPatch, constant: bool) -> None:
    """Small nonzero joint variance remains valid while constant values reject."""

    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    monkeypatch.setattr(estimator, "_ppf", lambda uniforms: np.ones_like(uniforms) if constant else 1.0 + 1e-9 * uniforms)
    estimator._refit()
    assert (estimator.fit_state is None) == constant
    assert estimator.fit_commit_rejected_nonfinite == int(constant)
    if not constant:
        latent = np.column_stack(estimator._latent_cache)
        correlation = np.eye(values.shape[1])
        for i in range(values.shape[1]):
            for j in range(i + 1, values.shape[1]):
                joint = estimator.M[:, i] & estimator.M[:, j]
                correlation[i, j] = correlation[j, i] = np.corrcoef(latent[joint, i], latent[joint, j])[0, 1]
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)
        repaired = (eigenvectors * np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T
        diagonal = np.sqrt(np.diag(repaired))
        repaired = repaired / diagonal[:, None] / diagonal[None, :]
        np.fill_diagonal(repaired, 1.0)
        np.testing.assert_allclose(estimator.fit_state.correlation, repaired, atol=1e-12)


def _estimator(*, dimension: int = 3, device: str = "cuda") -> StudentTCopulaEstimator:
    return StudentTCopulaEstimator(
        dimension,
        options=EstimatorOptions(
            name="student_t_copula",
            student_t_copula=StudentEstimatorOptions(),
        ),
        runtime=EstimatorRuntime(
            device=torch.device(device),
            seed=41,
            distribution=DistributionOptions(
                name="student_t_copula",
                student_t_copula=StudentDistributionOptions(),
            ),
        ),
    )


def test_host_estimator_timer_synchronises_around_cuda_transfers() -> None:
    """Host timing brackets synchronisation and excludes pending CUDA work."""

    source = inspect.getsource(StudentTCopulaEstimator._distribution_query)
    started = source.index("started = time.perf_counter_ns()")
    assert source.index("_synchronise(self.device)") < started
    assert source.rindex("_synchronise(self.device)") > started


def test_student_t_copula_rejects_cpu_device_constructor() -> None:
    with pytest.raises(CATConfigurationError, match="CUDA|CPU fallback"):
        _estimator(device="cpu")


def test_student_t_estimator_rejects_alternate_paper_degrees_of_freedom(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(CATConfigurationError, match="degrees of freedom must be 5"):
        StudentTCopulaEstimator(
            3,
            options=EstimatorOptions(
                name="student_t_copula",
                student_t_copula=StudentEstimatorOptions(),
            ),
            runtime=EstimatorRuntime(
                device=torch.device("cuda"),
                seed=41,
                distribution=DistributionOptions(
                    name="student_t_copula",
                    student_t_copula=StudentDistributionOptions(nu=3.0),
                ),
            ),
        )


def test_linalg_estimators_have_no_cpu_fallback(repository_root: Path) -> None:
    """Estimator modules using linear algebra reject CPU execution explicitly."""

    estimator_root = repository_root / "src" / "cat" / "estimators"
    for path in sorted(estimator_root.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "torch.linalg" not in source and "torch.linalg" not in source.replace(" ", ""):
            continue
        assert "CPU fallback is unsupported" in source, path
        assert "device.type != \"cuda\"" in source, path


def test_student_t_cdf_ppf_matches_independent_scipy_values() -> None:
    distribution = StudentTDistribution()
    values = np.array([-2.0, 0.0, 1.5], dtype=np.float64)
    expected = stats.t.cdf(values, df=5.0)
    np.testing.assert_allclose(distribution.cdf(values, degrees_of_freedom=5), expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        distribution.ppf(expected, degrees_of_freedom=5),
        values,
        rtol=0,
        atol=2e-13,
    )


def test_student_conditional_sampler_uses_declared_seed_order_and_antithetic_pairs() -> None:
    """The 64 samples use one seeded normal block and one shared-scale chi-square block."""

    dimension = 3
    degrees_of_freedom = 5.0
    step = 7
    root_seed = 41
    margins = tuple(
        EmpiricalMargin.fit(np.linspace(-2.0 + index, 2.0 + index, 32))
        for index in range(dimension)
    )
    estimator = type("Estimator", (), {})()
    estimator.fit_state = type("State", (), {"fit_ready": True, "margins": margins, "correlation": np.eye(3)})()
    estimator.uniform_clip = 1.0e-6
    estimator.degrees_of_freedom = degrees_of_freedom
    estimator.root_seed = root_seed
    estimator.uniform_clip_count = 0
    distribution = StudentTDistribution()
    active_indices = np.array([0], dtype=np.int64)
    dormant_indices = np.array([1, 2], dtype=np.int64)
    active_values = np.array([0.25], dtype=np.float64)

    actual, _, actual_pair_variance, actual_standard_error, actual_standard_error_max = distribution.conditional_samples(
        estimator,
        active_indices,
        dormant_indices,
        active_values,
        step=step,
    )

    rng = np.random.Generator(np.random.PCG64(_seed128(root_seed, "student_conditional", step)))
    normals = rng.standard_normal((32, dormant_indices.size), dtype=np.float64)
    chi_square = rng.chisquare(degrees_of_freedom, size=32)
    latent_offset = np.zeros((32, dormant_indices.size), dtype=np.float64)
    latent_base = latent_offset + normals * np.sqrt(degrees_of_freedom / chi_square)[:, None]
    latent_antithetic = latent_offset - normals * np.sqrt(degrees_of_freedom / chi_square)[:, None]
    latent_samples = np.concatenate((latent_base, latent_antithetic), axis=0)
    expected_samples = np.column_stack(
        tuple(
            margins[index].inverse(
                np.clip(
                    distribution.cdf(latent_samples[:, column], degrees_of_freedom=degrees_of_freedom),
                    estimator.uniform_clip,
                    1.0 - estimator.uniform_clip,
                ),
                clip=estimator.uniform_clip,
            )
            for column, index in enumerate(dormant_indices)
        )
    )
    expected = expected_samples.mean(axis=0, dtype=np.float64)
    pair_means = 0.5 * (expected_samples[:32] + expected_samples[32:])
    expected_pair_variances = np.var(pair_means, axis=0, ddof=1)
    expected_standard_errors = np.sqrt(expected_pair_variances / 32.0)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-12)
    assert actual_pair_variance == pytest.approx(float(expected_pair_variances.mean()))
    assert actual_standard_error == pytest.approx(float(expected_standard_errors.mean()))
    assert actual_standard_error_max == pytest.approx(float(expected_standard_errors.max()))
    np.testing.assert_array_equal(latent_base[0], -latent_antithetic[0])


@pytest.mark.cuda
def test_student_t_predict_before_commit_and_read_only_estimate() -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(3, dtype=torch.int64, device=device)
    count = torch.tensor(3, dtype=torch.int64, device=device)
    for step in range(16):
        values = torch.tensor(
            [float(step), 0.5 * float(step) + (-1.0) ** step, -0.25 * float(step) + step % 3],
            dtype=torch.float32,
            device=device,
        )
        estimator.observe(indices, count, values, step=step)
        if step < 15:
            assert estimator.fit_state is None
        else:
            assert estimator.fit_state is not None
    assert estimator.fit_state is not None

    state = estimator.fit_state
    digest = state.state_digest
    retained_x = estimator.X.copy()
    retained_m = estimator.M.copy()

    active = torch.tensor([0, 1, 0], dtype=torch.int64, device=device)
    dormant = torch.tensor([2, 0, 0], dtype=torch.int64, device=device)
    n_active = torch.tensor(2, dtype=torch.int64, device=device)
    n_dormant = torch.tensor(1, dtype=torch.int64, device=device)
    active_values = torch.tensor([7.0, 2.5, 0.0], dtype=torch.float32, device=device)
    first = estimator.estimate(active, n_active, dormant, n_dormant, active_values, step=16).values.clone()
    second = estimator.estimate(active, n_active, dormant, n_dormant, active_values, step=16).values
    assert torch.equal(first, second)
    assert torch.isfinite(first[:1]).all()
    assert estimator.fit_state is state
    assert estimator.fit_state.state_digest == digest
    np.testing.assert_array_equal(estimator.X, retained_x)
    np.testing.assert_array_equal(estimator.M, retained_m)

    estimator.observe(indices, count, torch.tensor([16.0, 7.0, -2.0], device=device), step=16)
    assert estimator.fit_state is not None
    assert estimator.host_telemetry[-1]["h2d_bytes"] == estimator.dimension * estimator.mean_out.element_size()
    assert estimator.fit_state.state_digest != digest
    report = estimator._fit_report()
    assert report["fit_ready"] is True
    assert report["fit_commit_count"] == estimator.fit_commit_count
    assert report["estimator_family"] == "student_t_copula"
    assert report["pair_family"] == "student_t"
    assert report["student_t_nu"] == 5.0
    assert report["fit_policy"] == "online_masked_window"
    assert report["conditional_samples"] == 64
    assert report["margin_sample_count"] == [17, 17, 17]
    assert report["latent_corr_condition_number"] >= 1.0
    assert report["fit_state_sha256"] == report["state_digest"]
    assert report["empirical_forward_cdf_id"] == "empirical_forward_cdf"
    assert report["unconditional_variance_diag"] == [
        float(value) for value in estimator.fit_state.marginal_variances
    ]
    assert report["unconditional_variance_diag_available"] is True
    assert report["unconditional_variance_trace"] == pytest.approx(
        float(np.asarray(estimator.fit_state.marginal_variances, dtype=np.float64).sum())
    )
    assert report["covariance_psd_applicability"]["reason"] == "non_gaussian_fit"
    snapshot = estimator.snapshot_state()
    assert snapshot["X"].shape == (256, 3)
    assert snapshot["fit_state"]["state_digest"] == estimator.fit_state.state_digest
    assert report["refit_interval_steps"] == 1
    assert report["host_operation_summary"]["estimate"]["call_count"] == 2
    assert report["host_operation_summary"]["observe"]["call_count"] == 17
    assert estimator.report()["state_digest"] == estimator.fit_state.state_digest


@pytest.mark.cuda
def test_student_t_pair_support_tracks_masked_history_exactly() -> None:
    estimator = _estimator()
    for step in range(32):
        active = torch.tensor(
            [index for index in range(3) if (index + step) % 2 == 0],
            dtype=torch.int64,
            device=estimator.device,
        )
        values = torch.arange(active.numel(), dtype=torch.float32, device=estimator.device) + step
        estimator.observe(
            active,
            torch.tensor(active.numel(), dtype=torch.int64, device=estimator.device),
            values,
            step=step,
        )
        expected = estimator.M.astype(np.int64).T @ estimator.M.astype(np.int64)
        np.testing.assert_array_equal(estimator._pair_support, expected)


@pytest.mark.cuda
def test_student_t_batched_ppf_matches_serial_distribution() -> None:
    estimator = _estimator(dimension=3)
    probabilities = np.linspace(1.0e-6, 1.0 - 1.0e-6, 4096, dtype=np.float64)
    serial = estimator.distribution.ppf(
        probabilities,
        degrees_of_freedom=estimator.degrees_of_freedom,
    )
    actual_workers = estimator._ppf_workers
    estimator._ppf_workers = 8
    try:
        parallel = estimator._ppf(probabilities)
    finally:
        estimator._ppf_workers = actual_workers
    np.testing.assert_array_equal(parallel, serial)


@pytest.mark.cuda
def test_student_t_observation_mask_does_not_treat_missing_values_as_exact() -> None:
    estimator = _estimator()
    device = estimator.device
    active = torch.tensor([0, 2, 0], dtype=torch.int64, device=device)
    estimator.observe(
        active,
        torch.tensor(2, device=device),
        torch.tensor([1.0, -1.0, 999.0], device=device),
        step=0,
    )
    np.testing.assert_array_equal(estimator.M[0], [True, False, True])
    np.testing.assert_allclose(estimator.X[0], [1.0, 0.0, -1.0])


@pytest.mark.cuda
def test_student_t_active_values_are_aligned_to_non_prefix_active_indices() -> None:
    estimator = _estimator(dimension=6)
    device = estimator.device
    active = torch.tensor([2, 5, 0, 0, 0, 0], dtype=torch.int64, device=device)
    values = torch.tensor([20.0, 50.0, -999.0, -999.0, -999.0, -999.0], dtype=torch.float32, device=device)

    estimator.observe(active, torch.tensor(2, device=device), values, step=0)

    np.testing.assert_array_equal(estimator.M[0], [False, False, True, False, False, True])
    np.testing.assert_allclose(estimator.X[0], [0.0, 0.0, 20.0, 0.0, 0.0, 50.0])


@pytest.mark.cuda
def test_student_t_failed_refit_retains_previous_atomic_state(monkeypatch: pytest.MonkeyPatch) -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(3, dtype=torch.int64, device=device)
    count = torch.tensor(3, dtype=torch.int64, device=device)
    for step in range(16):
        estimator.observe(
            indices,
            count,
            torch.tensor(
                [float(step), 0.5 * float(step) + (-1.0) ** step, -0.25 * float(step) + step % 3],
                dtype=torch.float32,
                device=device,
            ),
            step=step,
        )
    previous = estimator.fit_state
    assert previous is not None
    rejected = estimator.fit_commit_rejected_nonfinite

    def fail_eigh(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise np.linalg.LinAlgError("independent forced failure")

    monkeypatch.setattr(np.linalg, "eigh", fail_eigh)
    estimator.observe(indices, count, torch.tensor([17.0, 8.5, -4.0], device=device), step=17)
    assert estimator.fit_state is previous
    assert estimator.fit_state.state_digest == previous.state_digest
    assert estimator.fit_commit_rejected_nonfinite == rejected + 1


@pytest.mark.cuda
def test_student_t_host_transfer_telemetry_reconciles_exact_tensor_bytes() -> None:
    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(3, dtype=torch.int64, device=device)
    count = torch.tensor(3, dtype=torch.int64, device=device)
    values = torch.tensor([1.0, 2.0, 3.0], device=device)
    estimator.observe(indices, count, values, step=0)
    record = estimator.host_telemetry[-1]
    expected = count.element_size() + indices.numel() * indices.element_size() + values.numel() * values.element_size()
    assert record["operation"] == "observe"
    assert record["d2h_bytes"] == expected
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
    assert isinstance(report["host_telemetry_digest"], str) and len(report["host_telemetry_digest"]) == 64


@pytest.mark.cuda
def test_student_t_variance_scores_remain_disabled_after_fit() -> None:
    """Selector capability must not be inferred from variance tensor presence."""

    estimator = _estimator()
    device = estimator.device
    indices = torch.arange(3, dtype=torch.int64, device=device)
    count = torch.tensor(3, dtype=torch.int64, device=device)
    for step in range(16):
        estimator.observe(
            indices,
            count,
            torch.tensor(
                [float(step), 0.5 * float(step) + (-1.0) ** step, -0.25 * float(step) + step % 3],
                dtype=torch.float32,
                device=device,
            ),
            step=step,
        )

    assert estimator.fit_state is not None
    assert estimator._variance() is not None
    assert estimator.variance_score_available is False


@pytest.mark.cuda
def test_student_t_report_excludes_unavailable_trace_and_calibration_products() -> None:
    """Student-t reporting does not advertise unsupported secondary products."""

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


def test_student_host_failure_latch_skips_query_and_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    values, mask = _host_data()
    estimator = _host_fit(values, mask)
    estimator._refit()
    original_state = estimator.fit_state
    original_values = estimator.X.copy()
    original_count = estimator.observation_count
    original_commits = estimator.fit_commit_count

    class ForbiddenValues:
        def __getitem__(self, _key):
            raise AssertionError("failed transaction read values")

    result = estimator.estimate(ForbiddenValues(), 0, ForbiddenValues(), 0, ForbiddenValues(), step=32)
    estimator.observe(ForbiddenValues(), 0, ForbiddenValues(), step=32)
    assert result.values is None
    assert estimator.fit_state is original_state
    np.testing.assert_array_equal(estimator.X, original_values)
    assert estimator.observation_count == original_count
    assert estimator.fit_commit_count == original_commits
