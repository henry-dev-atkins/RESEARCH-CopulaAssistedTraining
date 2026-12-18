"""Regression coverage for the MNIST MLP factual schedule card."""

from copy import deepcopy
from pathlib import Path

import pytest

from experiments import config as config_schema, runner


CONFIG = Path("configs/test-suite/mnist_mlp/reference_condition/experiment.toml")


def test_mnist_mlp_factual_card_rejects_nonconstant_schedule() -> None:
    document = deepcopy(runner.resolve_extends(CONFIG, runner.load_toml(CONFIG)))
    document["optimizer"]["lr_schedule"] = {
        "kind": "cosine",
        "min_learning_rate": 0.001,
    }

    with pytest.raises(runner.ConfigError, match="optimizer.lr_schedule.kind"):
        runner.validate_resolved_config(document, source_config=CONFIG)


def test_mnist_mlp_declared_schedule_card_is_accepted() -> None:
    config_schema.load_and_validate_config(CONFIG)
