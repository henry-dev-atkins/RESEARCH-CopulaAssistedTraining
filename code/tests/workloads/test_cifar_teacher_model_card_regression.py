"""Regression coverage for the CIFAR-10 KD teacher model card."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads.cifar10 import _require_cifar_teacher_config


ROUTE = Path(
    "configs/paper-suite/cifar10_kd/teacher_prerequisite/seed0/experiment.toml"
)


def test_cifar_teacher_rejects_wrong_hidden_width() -> None:
    config = load_and_validate_config(ROUTE)
    assert config.model is not None
    mutated = replace(
        config,
        model=replace(config.model, hidden_dims=(64, 128, 256, 1024)),
    )

    with pytest.raises(CATConfigurationError, match="model.hidden_dims"):
        _require_cifar_teacher_config(mutated)


def test_cifar_teacher_accepts_declared_model_card() -> None:
    _require_cifar_teacher_config(load_and_validate_config(ROUTE))
