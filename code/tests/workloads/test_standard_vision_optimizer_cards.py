"""Regression coverage for standard vision optimiser cards."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads.mnist import _require_vision_image_model_config


FASHION_ROUTES = (
    (Path("configs/test-suite/fashion_mlp/reference_condition/experiment.toml"), "fashion_mlp", 0.05),
    (Path("configs/test-suite/fashion_convnet/reference_condition/experiment.toml"), "fashion_convnet", 1e-4),
)


@pytest.mark.parametrize(("path", "use_case", "value"), FASHION_ROUTES)
def test_fashion_vision_rejects_wrong_learning_rate(
    path: Path, use_case: str, value: float
) -> None:
    config = load_and_validate_config(path)
    mutated = replace(config, optimizer=replace(config.optimizer, learning_rate=value))

    with pytest.raises(CATConfigurationError, match=use_case):
        _require_vision_image_model_config(mutated, allowed_use_cases={use_case})


@pytest.mark.parametrize(("path", "use_case"), [(Path("configs/test-suite/fashion_mlp/reference_condition/experiment.toml"), "fashion_mlp"), (Path("configs/test-suite/fashion_convnet/reference_condition/experiment.toml"), "fashion_convnet")])
def test_fashion_vision_declared_learning_rates_are_accepted(path: Path, use_case: str) -> None:
    config = load_and_validate_config(path)
    _require_vision_image_model_config(config, allowed_use_cases={use_case})


def test_mnist_mlp_rejects_nonconstant_schedule() -> None:
    config = load_and_validate_config(
        "configs/test-suite/mnist_mlp/reference_condition/experiment.toml"
    )
    schedule = replace(config.optimizer.lr_schedule, kind="cosine")
    mutated = replace(config, optimizer=replace(config.optimizer, lr_schedule=schedule))

    with pytest.raises(CATConfigurationError, match="mnist_mlp"):
        _require_vision_image_model_config(mutated, allowed_use_cases={"mnist_mlp"})
