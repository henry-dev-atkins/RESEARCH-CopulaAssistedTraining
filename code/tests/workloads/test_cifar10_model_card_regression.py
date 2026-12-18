"""Regression coverage for the fixed CIFAR-10 ResNet-18 model card."""

from __future__ import annotations

from dataclasses import replace

import pytest

from cat.common import CATConfigurationError
from experiments.workloads.cifar10 import _require_cifar10_config
from tests.workloads.test_cifar10_workload import _baseline_config


def test_cifar10_rejects_model_card_with_wrong_hidden_width() -> None:
    config = _baseline_config()
    mutated = replace(
        config,
        model=replace(config.model, hidden_dims=(64, 128, 256, 1024)),
    )

    with pytest.raises(CATConfigurationError, match="fixed cifar_resnet18 model card"):
        _require_cifar10_config(mutated)


def test_cifar10_accepts_the_declared_model_card() -> None:
    _require_cifar10_config(_baseline_config())
