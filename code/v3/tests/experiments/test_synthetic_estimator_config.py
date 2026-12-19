"""Validate the generated-gradient estimators at the configuration boundary."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_and_validate_config, load_toml, resolve_extends, validate_resolved_config


PAPER_ROOT = Path("configs/paper-suite")
DIAGNOSTIC_ROOT = Path("configs/diagnostics")
FAMILIES = ("variance", "quadratic", "toeplitz")
ESTIMATORS = ("known_law_conditional", "warmup_historical_mean")
CONDITIONS = {"known_law_conditional": "ideal_conditional", "warmup_historical_mean": "historical_mean"}
DIAGNOSTICS = {
    ("variance", "known_law_conditional"): "synthetic_variance_ideal_257_current",
    ("variance", "warmup_historical_mean"): "synthetic_variance_historical_257_current",
    ("quadratic", "known_law_conditional"): "synthetic_gradient_quadratic_c387_runtime_1_current_20261019",
    ("quadratic", "warmup_historical_mean"): "synthetic_gradient_quadratic_c385_runtime_257_current_20261019",
    ("toeplitz", "known_law_conditional"): "synthetic_toeplitz_ideal_257_current",
    ("toeplitz", "warmup_historical_mean"): "synthetic_toeplitz_historical_257_current",
}
LINEAR = PAPER_ROOT / "linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml"


def _paper(family: str, estimator: str, seed: int = 0) -> Path:
    """Return a declared generated-gradient condition and seed path."""

    return PAPER_ROOT / f"synthetic_gradient_{family}" / CONDITIONS[estimator] / f"seed{seed}" / "experiment.toml"


def _document(path: Path) -> dict[str, Any]:
    """Read an independent resolved document from a real configuration."""

    return deepcopy(dict(resolve_extends(path, load_toml(path))))


def _assert_field_error(document: dict[str, Any], source: Path, field: str, value: Any) -> None:
    """Require a configuration error to identify the field and its rejected value."""

    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=source)
    assert field in str(caught.value)
    assert repr(value) in str(caught.value)


@pytest.mark.parametrize("family", FAMILIES)
def test_known_law_rejects_positive_warmup(family: str) -> None:
    """Known-law estimates never execute a fitted warmup."""

    path = _paper(family, "known_law_conditional")
    document = _document(path)
    document["CAT"]["warmup_steps"] = 1
    _assert_field_error(document, path, "CAT.warmup_steps", 1)


@pytest.mark.parametrize("family", FAMILIES)
def test_historical_mean_rejects_zero_warmup(family: str) -> None:
    """Historical mean requires a configured positive full-active warmup."""

    path = _paper(family, "warmup_historical_mean")
    document = _document(path)
    document["CAT"]["warmup_steps"] = 0
    _assert_field_error(document, path, "CAT.warmup_steps", 0)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("warmup", [32, 257])
def test_historical_mean_accepts_positive_warmups(family: str, warmup: int) -> None:
    """Positive configured warmups are not replaced by a fabricated allowlist."""

    path = _paper(family, "warmup_historical_mean")
    document = _document(path)
    document["CAT"]["warmup_steps"] = warmup
    config = validate_resolved_config(document, source_config=path)
    assert config.cat is not None
    assert config.cat.warmup_steps == warmup


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("selector", ["max_var", "min_var"])
@pytest.mark.parametrize("ratio", [0.1, 1.0])
def test_generated_estimators_reject_variance_selectors(
        family: str, estimator: str, selector: str, ratio: float,
        ) -> None:
    """Neither generated-gradient estimator provides a variance selector score."""

    path = _paper(family, estimator)
    document = _document(path)
    document["CAT"]["selector"]["name"] = selector
    document["CAT"]["active_ratio"] = ratio
    _assert_field_error(document, path, "CAT.selector.name", selector)


def test_other_estimator_keeps_generic_variance_warmup_error() -> None:
    """Partial LowRank variance selection still requires two warmup steps."""

    path = Path("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    document = _document(path)
    document["CAT"]["selector"]["name"] = "max_var"
    document["CAT"]["warmup_steps"] = 1
    with pytest.raises(ConfigError, match="variance-driven selectors require at least two full-active warmup steps"):
        validate_resolved_config(document, source_config=path)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_generated_estimators_reject_other_protocols(estimator: str) -> None:
    """Reject each synthetic-only estimator on a real noncyclic MNIST route."""

    document = _document(LINEAR)
    document["CAT"]["estimator"] = {"name": estimator}
    document["CAT"]["warmup_steps"] = 0 if estimator == "known_law_conditional" else 32
    _assert_field_error(document, LINEAR, "CAT.estimator.name", estimator)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_declared_synthetic_estimator_configs_are_accepted(family: str, estimator: str, seed: int) -> None:
    """All paper configs and seed-zero inherited diagnostics retain their identities."""

    paths = [_paper(family, estimator, seed)]
    if seed == 0:
        paths.append(DIAGNOSTIC_ROOT / DIAGNOSTICS[(family, estimator)] / "experiment.toml")
    for path in paths:
        config = load_and_validate_config(path)
        assert config.use_case.protocol_id == f"synthetic_gradient_{family}"
        assert config.cat is not None
        assert config.cat.estimator["name"] == estimator
        assert config.cat.warmup_steps == (0 if estimator == "known_law_conditional" else 256)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_bounded_synthetic_horizon_preserves_warmup(family: str, estimator: str) -> None:
    """A bounded trajectory may finish before its configured warmup ends."""

    path = DIAGNOSTIC_ROOT / DIAGNOSTICS[(family, estimator)] / "experiment.toml"
    document = _document(path)
    document["training"]["max_steps"] = 1
    config = validate_resolved_config(document, source_config=path)
    assert config.training is not None
    assert config.training.max_steps == 1
    assert config.cat is not None
    assert config.cat.warmup_steps == (0 if estimator == "known_law_conditional" else 256)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_generated_estimators_reject_subtables(estimator: str) -> None:
    """These estimators do not accept unrelated nested estimator settings."""

    path = _paper("variance", estimator)
    document = _document(path)
    document["CAT"]["estimator"]["history"] = {"history_length": 256, "rank": 16, "ridge": 1e-6}
    with pytest.raises(ConfigError, match="accepts no nested estimator settings"):
        validate_resolved_config(document, source_config=path)


def test_unrelated_estimator_is_unchanged() -> None:
    """A declared ordinary LowRank MNIST configuration remains accepted."""

    config = load_and_validate_config(LINEAR)
    assert config.cat is not None
    assert config.cat.estimator["name"] == "lowrank_diagonal"
