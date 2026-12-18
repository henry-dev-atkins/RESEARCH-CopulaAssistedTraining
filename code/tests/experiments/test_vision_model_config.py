"""Check ordinary vision graph declarations during configuration validation."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config


@pytest.mark.parametrize("family", ["linear_mnist", "fashion_linear", "mnist_mlp", "fashion_mlp",
                                    "mnist_convnet", "fashion_convnet", "cifar10_resnet18"])
@pytest.mark.parametrize("route", ["cat", "baseline_torch", "baseline_cpp"])
@pytest.mark.parametrize("field", ["activation", "bias", "valid"])
def test_vision_model_card_matches_graph(family: str, route: str, field: str) -> None:
    """Reject graph declarations that disagree with the fixed protocol."""
    condition = route
    if route == "cat":
        condition = ("lr_1_cat_ar0p1_zero_random_gradient_cpp" if family == "cifar10_resnet18"
                     else "cat_ar0p9_zero_random_gradient_cpp")
    path = Path("configs/paper-suite") / family / condition / "seed0" / "experiment.toml"
    document: dict[str, Any] = deepcopy(dict(resolve_extends(path, load_toml(path))))
    if field == "activation":
        document["model"][field] = "tanh"
    elif field == "bias":
        document["model"][field] = False
    if field == "valid":
        config = validate_resolved_config(document, source_config=path)
        assert config.model.bias is True
    else:
        with pytest.raises(ConfigError, match=f"model.{field}"):
            validate_resolved_config(document, source_config=path)
