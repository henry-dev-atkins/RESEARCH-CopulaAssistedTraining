"""Regression coverage for synthetic-gradient model-card fields."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.config import ConfigError, load_toml, validate_resolved_config


ROUTES = (
    Path("configs/paper-suite/synthetic_gradient_variance/full_exact_sgd/seed0/experiment.toml"),
    Path("configs/paper-suite/synthetic_gradient_quadratic/full_exact_sgd/seed0/experiment.toml"),
    Path("configs/paper-suite/synthetic_gradient_toeplitz/full_exact_sgd/seed0/experiment.toml"),
)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [("model", "activation", "relu"), ("model", "bias", True), ("data", "dataset", "MNIST")],
)
@pytest.mark.parametrize("path", ROUTES)
def test_synthetic_gradient_rejects_unused_card_field(
    path: Path, section: str, field: str, value: object
) -> None:
    document = load_toml(path)
    document[section][field] = value

    with pytest.raises(ConfigError, match="requires"):
        validate_resolved_config(document, source_config=path)


def test_synthetic_gradient_model_cards_are_accepted() -> None:
    for path in ROUTES:
        validate_resolved_config(load_toml(path), source_config=path)
