"""Regression coverage for the CIFAR-10 loss-sampling factual card."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.config import ConfigError, load_toml, validate_resolved_config


ROUTE = Path(
    "configs/paper-suite/cifar10_loss_sampling/"
    "uniform_sampler_baseline_cpp/seed0/experiment.toml"
)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("data", "batch_size", 32),
        ("training", "epochs", 1),
    ],
)
def test_cifar_loss_sampling_rejects_non_paper_horizon(
    section: str, field: str, value: int
) -> None:
    document = load_toml(ROUTE)
    document[section][field] = value

    with pytest.raises(ConfigError, match="cifar10_loss_sampling requires"):
        validate_resolved_config(document, source_config=ROUTE)


def test_cifar_loss_sampling_factual_card_is_accepted() -> None:
    validate_resolved_config(load_toml(ROUTE), source_config=ROUTE)
