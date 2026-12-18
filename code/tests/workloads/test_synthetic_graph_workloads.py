"""Synthetic heavy-tail workload and graph-route separation tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
import inspect
from types import SimpleNamespace

import pytest

from experiments.workloads import synthetic
from experiments.config import load_and_validate_config
from experiments.config import UseCaseConfig


@dataclass
class _Experiment:
    seed: int = 0
    device: str = "cuda"


def _config(
    *,
    protocol_id: str = "synthetic_heavy_tail_copula",
    active_ratio: float = 0.5,
    control_kind: str | None = None,
    closure: str = "None",
    cat_enabled: bool = True,
) -> SimpleNamespace:
    cat = {
        "active_ratio": active_ratio,
        "closure": closure,
        "selector": {"unit": "flat_parameter"},
    }
    return SimpleNamespace(
        experiment=_Experiment(),
        use_case=UseCaseConfig(
            name="synthetic_heavy_tail_copula",
            protocol_id=protocol_id,
        ),
        training={"max_steps": 1, "learning_rate": 0.01, "epochs": 1},
        optimizer={},
        protocol={},
        data={},
        model={},
        static_support_entry=None,
        baseline_execution="baseline_torch" if not cat_enabled else None,
        support_key=None,
        cat=cat if cat_enabled else None,
        control=SimpleNamespace(kind=control_kind) if control_kind is not None else None,
        raw={"experiment": {"name": f"{protocol_id}_test"}},
    )


def test_heavy_tail_protocol_resolves_to_student_t_copula_law() -> None:
    config = _config()

    assert synthetic._generated_law_for_config(config) == "student_t_copula"


def test_student_t_paper_conditions_declare_exact_sgd_contract(repository_root) -> None:
    """Every retained Student heavy-tail trajectory uses the fixed SGD contract."""

    paths = sorted(
        (repository_root / "configs/paper-suite/synthetic_heavy_tail_copula")
        .glob("cat_ar0p5_student_t_copula_random_flat_parameter_none_dense/seed*/experiment.toml")
    )
    assert len(paths) == 3
    for path in paths:
        config = load_and_validate_config(path)
        assert config.optimizer.rule == "sgd"
        assert config.optimizer.learning_rate == 0.01
        assert config.optimizer.weight_decay == 0.0
        assert config.optimizer.grad_clip_norm == 0.0
        assert config.optimizer.weight_decay_mode == "none"
        assert config.optimizer.weight_decay_scope == "none"
        assert config.optimizer.grad_clip_scope == "none"
        assert config.optimizer.lr_schedule.kind == "constant"
        assert config.cat.distribution["student_t_copula"]["nu"] == 5


def test_student_t_paper_cat_rows_use_256_step_full_active_warmup(repository_root) -> None:
    paths = sorted(
        (repository_root / "configs/paper-suite/synthetic_heavy_tail_copula").glob(
            "**/experiment.toml"
        )
    ) + sorted(
        (repository_root / "configs/paper-suite/student_mnist49").glob(
            "**/*student_t_copula*/experiment.toml"
        )
    )
    assert paths
    cat_paths = 0
    for path in paths:
        config = load_and_validate_config(path)
        if config.cat is None:
            continue
        cat_paths += 1
        assert config.cat.warmup_steps == 256
    assert cat_paths > 0


def test_heavy_tail_builder_metadata_is_not_variance_only(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(cat_enabled=False)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda routed_config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda routed_config: synthetic.torch.device("cpu"))
    workload = synthetic.build_generated_gradient_workload(config)

    assert workload.metadata["protocol_id"] == "synthetic_heavy_tail_copula"
    assert workload.metadata["generator_law"] == "student_t_copula"
    assert workload.metadata["generator_degrees_of_freedom"] == 5
    assert workload.metadata["variance_score_available"] is False
    assert workload.metadata["flops_applicable"] is False


def test_student_target_is_bias_free_width_64_with_private_initialisation_stream() -> None:
    """The direct Student-t target owns exactly one seeded 64-coordinate parameter."""

    root_seed = 17
    target = synthetic.SyntheticUpdateTarget64(
        root_seed=root_seed,
        device=synthetic.torch.device("cpu"),
    )
    parameters = tuple(target.named_parameters())
    assert tuple(name for name, _ in parameters) == ("theta",)
    assert parameters[0][1].shape == (64,)
    assert parameters[0][1].dtype == synthetic.torch.float32

    generator = synthetic.torch.Generator(device="cpu")
    generator.manual_seed(synthetic.derive_seed(root_seed, "model_initialisation"))
    expected = synthetic.torch.empty(64, dtype=synthetic.torch.float32)
    expected.uniform_(-1.0 / math.sqrt(64), 1.0 / math.sqrt(64), generator=generator)
    synthetic.torch.testing.assert_close(parameters[0][1], expected, rtol=0.0, atol=0.0)
    assert "nn.Linear" not in inspect.getsource(synthetic.SyntheticUpdateTarget64)


def test_generated_builder_persists_independent_generator_and_parameter_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(cat_enabled=False)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda routed_config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda routed_config: synthetic.torch.device("cpu"))

    workload = synthetic.build_generated_gradient_workload(config)

    assert workload.metadata["generator_id"] == "student_t_copula_nu5_v1"
    for field in (
        "generator_stream_digest",
        "generator_covariance_digest",
        "initial_parameter_state_digest",
    ):
        value = workload.metadata[field]
        assert isinstance(value, str)
        assert len(value) == 64
    assert workload.metadata["generator_stream_digest"] != workload.metadata["initial_parameter_state_digest"]
    assert workload.metadata["generator_covariance_digest"] != workload.metadata["initial_parameter_state_digest"]


def test_vine_d8_builder_persists_generator_and_parameter_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(protocol_id="vine_d8_synthetic", cat_enabled=False)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda routed_config: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda routed_config: synthetic.torch.device("cpu"))

    workload = synthetic.build_vine_d8_workload(config)

    assert workload.metadata["generator_id"] == "fixed_depth_two_vine_d8_v1"
    for field in (
        "generator_stream_digest",
        "generator_covariance_digest",
        "initial_parameter_state_digest",
    ):
        value = workload.metadata[field]
        assert isinstance(value, str)
        assert len(value) == 64


def test_student_t_truth_uses_deterministic_heavy_tail_stream() -> None:
    first = synthetic.generate_student_t_truth(root_seed=0, step=7)
    repeat = synthetic.generate_student_t_truth(root_seed=0, step=7)
    next_step = synthetic.generate_student_t_truth(root_seed=0, step=8)

    assert first.shape == (64,)
    assert synthetic.torch.equal(first, repeat)
    assert not synthetic.torch.equal(first, next_step)
    assert synthetic.torch.isfinite(first).all()


def test_student_t_truth_matches_scipy_fp64_margin_reference() -> None:
    import numpy as np
    from scipy import stats

    root_seed = 17
    step = 3
    rng = synthetic._student_truth_rng(root_seed, step)
    correlation = np.fromfunction(
        lambda i, j: 0.7 ** np.abs(i - j),
        (synthetic._SYNTHETIC_DIMENSION, synthetic._SYNTHETIC_DIMENSION),
        dtype=np.float64,
    )
    factor = np.linalg.cholesky(correlation)
    normal = rng.standard_normal(synthetic._SYNTHETIC_DIMENSION, dtype=np.float64)
    chi_square = float(rng.chisquare(synthetic._STUDENT_DF))
    z = factor @ normal * np.sqrt(synthetic._STUDENT_DF / chi_square)
    uniforms = np.clip(
        stats.t.cdf(z, df=synthetic._STUDENT_DF),
        synthetic._UNIFORM_CLIP,
        1.0 - synthetic._UNIFORM_CLIP,
    )
    expected = np.array(
        [
            stats.t.ppf(uniforms[0], df=3),
            np.exp(0.5 * stats.norm.ppf(uniforms[1])) - np.exp(0.125),
            stats.norm.ppf(uniforms[3]),
        ],
        dtype=np.float32,
    )

    actual = synthetic.generate_student_t_truth(root_seed=root_seed, step=step).numpy()

    np.testing.assert_allclose(actual[[0, 1, 3]], expected, rtol=0.0, atol=0.0)


def test_generated_gradient_families_match_declared_equations() -> None:
    """The three synthetic update laws use their fixed streams and arithmetic order."""
    import numpy as np

    root_seed = 17
    step = 3
    variance_rng = synthetic._numpy_rng(root_seed, "synthetic_update", 0, step, 0)
    variance_base = variance_rng.standard_normal(64, dtype=np.float64)
    expected_variance = np.sqrt(np.linspace(0.25, 4.0, 64, dtype=np.float64)) * variance_base

    latent_rng = synthetic._numpy_rng(root_seed, "synthetic_update", 1, step, 1)
    residual_rng = synthetic._numpy_rng(root_seed, "synthetic_update", 1, step, 2)
    z = latent_rng.standard_normal(4, dtype=np.float64)
    residual = residual_rng.standard_normal(64, dtype=np.float64)
    rows = np.arange(1, 65, dtype=np.float64)[:, None]
    cols = np.arange(1, 5, dtype=np.float64)[None, :]
    basis = 0.5 * np.cos(rows * cols * np.pi / 65.0)
    expected_quadratic = basis @ z + 0.1 * residual

    toeplitz_rng = synthetic._numpy_rng(root_seed, "synthetic_update", 2, step, 0)
    toeplitz_base = toeplitz_rng.standard_normal(64, dtype=np.float64)
    expected_toeplitz = np.empty(64, dtype=np.float64)
    expected_toeplitz[0] = toeplitz_base[0]
    for index in range(1, 64):
        expected_toeplitz[index] = 0.2 * expected_toeplitz[index - 1] + np.sqrt(0.96) * toeplitz_base[index]

    for law, expected in (
        ("variance_only", expected_variance),
        ("quadratic_rank4", expected_quadratic),
        ("weak_toeplitz", expected_toeplitz),
    ):
        actual = synthetic.generate_gradient(root_seed=root_seed, step=step, law=law).gradient.numpy()
        np.testing.assert_allclose(actual, expected.astype(np.float32), rtol=0.0, atol=0.0)


def test_generated_gradient_equations_use_zero_based_coordinate_labels() -> None:
    """The public coordinate labels are zero-based while quadratic basis rows are one-based offsets."""

    import numpy as np

    root_seed = 23
    step = 4
    rng = synthetic._numpy_rng(root_seed, "synthetic_update", 1, step, 1)
    latent = rng.standard_normal(4, dtype=np.float64)
    residual_rng = synthetic._numpy_rng(root_seed, "synthetic_update", 1, step, 2)
    residual = residual_rng.standard_normal(64, dtype=np.float64)
    zero_based = np.arange(64, dtype=np.float64)
    columns = np.arange(4, dtype=np.float64)
    expected = (0.5 * np.cos((zero_based[:, None] + 1.0) * (columns[None, :] + 1.0) * np.pi / 65.0)) @ latent
    expected += 0.1 * residual

    actual = synthetic.generate_gradient(
        root_seed=root_seed,
        step=step,
        law="quadratic_rank4",
    ).gradient.numpy()
    np.testing.assert_allclose(actual, expected.astype(np.float32), rtol=0.0, atol=0.0)


def test_synthetic_workloads_do_not_export_graph_scaling_route() -> None:
    """Graph-scaling execution lives only in diagnostics."""

    names = set(dir(synthetic))

    assert "build_" + "graph_closed_workload" not in names
    assert "Graph" + "Closed16ExpertModel" not in names


def test_synthetic_source_has_no_graph_scaling_route_terms() -> None:
    """The synthetic workload module contains no executable graph route."""

    source = inspect.getsource(synthetic)

    assert "build_" + "graph_closed_workload" not in source
    assert "graph_" + "control" not in source
    assert "mask_" + "after_backward" not in source
    assert "full_" + "backward" not in source
