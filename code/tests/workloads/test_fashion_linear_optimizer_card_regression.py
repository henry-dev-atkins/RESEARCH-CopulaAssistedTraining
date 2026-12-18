"""Regression coverage for the fixed Fashion linear optimiser card."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cat.common import CATConfigurationError
from experiments.config import load_and_validate_config
from experiments.workloads.mnist import _require_linear_image_config


CONFIG = Path("configs/test-suite/fashion_linear/reference_condition/experiment.toml")


@pytest.mark.parametrize(
    ("field", "value"),
    [("rule", "momentum"), ("learning_rate", 0.001)],
)
def test_fashion_linear_rejects_optimizer_card_mutation(field: str, value: object) -> None:
    config = load_and_validate_config(CONFIG)
    optimizer = replace(config.optimizer, **{field: value})
    mutated = replace(config, optimizer=optimizer)

    with pytest.raises(CATConfigurationError, match="fashion_linear"):
        _require_linear_image_config(mutated, allowed_use_cases={"fashion_linear"})


def test_fashion_linear_accepts_declared_optimizer_card() -> None:
    config = load_and_validate_config(CONFIG)
    _require_linear_image_config(config, allowed_use_cases={"fashion_linear"})
