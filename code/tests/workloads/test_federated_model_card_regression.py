"""Regression coverage for the fixed federated CIFAR model card."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads.federated import _require_federated_config


CONFIG = Path(
    "configs/paper-suite/federated_cifar10_resnet18/baseline_torch/seed0/experiment.toml"
)


def test_federated_cifar_rejects_wrong_hidden_width() -> None:
    config = load_and_validate_config(CONFIG)
    mutated = replace(
        config,
        model=replace(config.model, hidden_dims=(64, 128, 256, 1024)),
    )

    with pytest.raises(CATConfigurationError, match="exact CIFAR ResNet-18 model card"):
        _require_federated_config(mutated)


def test_federated_cifar_accepts_declared_model_card() -> None:
    _require_federated_config(load_and_validate_config(CONFIG))


def test_federated_cifar_rejects_wrong_epoch_horizon() -> None:
    config = load_and_validate_config(CONFIG)
    mutated = replace(
        config,
        training=replace(config.training, epochs=1),
    )

    with pytest.raises(CATConfigurationError, match="epochs=100"):
        _require_federated_config(mutated)
