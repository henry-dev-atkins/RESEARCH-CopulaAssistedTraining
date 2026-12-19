"""Check the estimator restriction on the linear-MNIST cyclic route."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from experiments.config import (
    ConfigError,
    _validate_cat_cross_fields,
    load_and_validate_config,
    load_toml,
    resolve_extends,
    validate_resolved_config,
)


LINEAR_ROOT = Path("configs/paper-suite/linear_mnist")
ZERO = LINEAR_ROOT / "cat_ar0p1_zero_cyclic_linear_row_none_dense/seed0/experiment.toml"
HISTORY = LINEAR_ROOT / "cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed0/experiment.toml"
LOWRANK = LINEAR_ROOT / "cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed0/experiment.toml"
CIFAR_ZERO = Path("configs/paper-suite/cifar10_resnet18/lr_1_cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml")
CIFAR_LOWRANK = Path("configs/paper-suite/cifar10_resnet18/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml")


def _document(path: Path) -> dict[str, Any]:
    """Return an independent resolved configuration loaded from a real TOML."""

    return deepcopy(dict(resolve_extends(path, load_toml(path))))


@pytest.mark.parametrize("estimator", ["known_law_conditional", "warmup_historical_mean"])
def test_linear_cyclic_rejects_unrelated_estimators(estimator: str) -> None:
    """Reject unrelated estimators at the linear cyclic cross-field boundary."""

    document = _document(ZERO)
    document["CAT"]["estimator"] = {"name": estimator}
    with pytest.raises(ConfigError) as caught:
        validate_resolved_config(document, source_config=ZERO)
    assert str(caught.value) == (
        f"CAT.estimator.name={estimator!r} is invalid for the linear_mnist cyclic selector; "
        "expected zero, lowrank_diagonal, or history_svd_ridge"
    )


@pytest.mark.parametrize(
    ("path", "estimator"),
    [(ZERO, "zero"), (LOWRANK, "lowrank_diagonal"), (HISTORY, "history_svd_ridge")],
)
def test_declared_linear_cyclic_estimators_are_accepted(path: Path, estimator: str) -> None:
    """Accept each declared seed-zero History ablation condition."""

    config = load_and_validate_config(path)
    assert config.cat is not None
    assert config.cat.selector["name"] == "cyclic"
    assert config.cat.estimator["name"] == estimator


@pytest.mark.parametrize(
    ("path", "estimator"),
    [
        (Path("configs/paper-suite/synthetic_gradient_variance/historical_mean/seed0/experiment.toml"),
         "warmup_historical_mean"),
        (Path("configs/diagnostics/synthetic_variance_ideal_257_current/experiment.toml"),
         "known_law_conditional"),
    ],
)
def test_noncyclic_estimator_route_is_unchanged(path: Path, estimator: str) -> None:
    """Preserve real synthetic routes with unrelated estimators and noncyclic selection."""

    config = load_and_validate_config(path)
    assert config.cat is not None
    assert config.cat.estimator["name"] == estimator
    assert config.cat.selector["name"] != "cyclic"


@pytest.mark.parametrize("path", [CIFAR_ZERO, CIFAR_LOWRANK])
@pytest.mark.parametrize("compute", ["tensor", "cpp_kernel"])
def test_cifar_cyclic_cross_field_route_is_unchanged(path: Path, compute: str) -> None:
    """Preserve CIFAR's independent cyclic cross-field route for both estimators."""

    document = _document(path)
    cat = document["CAT"]
    cat["selector"] = {"name": "cyclic", "unit": "resnet_natural_component"}
    cat["compute_level"] = compute
    _validate_cat_cross_fields(
        use_case=document["use_case"],
        cat=cat,
        optimizer=document["optimizer"],
        training=document["training"],
    )
