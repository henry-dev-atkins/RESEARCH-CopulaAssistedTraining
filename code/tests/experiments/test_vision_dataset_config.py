"""Verify dataset identity for ordinary vision experiment configurations."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config


VISION_CASES = (
    ("linear_mnist", "MNIST"),
    ("fashion_linear", "FashionMNIST"),
    ("mnist_mlp", "MNIST"),
    ("fashion_mlp", "FashionMNIST"),
    ("mnist_convnet", "MNIST"),
    ("fashion_convnet", "FashionMNIST"),
    ("cifar10_resnet18", "CIFAR10"),
)


@pytest.mark.parametrize("family,dataset", VISION_CASES)
@pytest.mark.parametrize("replacement", ["MNIST", "FashionMNIST", "CIFAR10"])
@pytest.mark.parametrize("route", ["cat", "baseline_torch", "baseline_cpp"])
def test_vision_dataset_matches_protocol(family: str, dataset: str, replacement: str, route: str) -> None:
    """Real vision configurations reject dataset identities from other families."""
    path = (Path("configs/paper-suite") / family /
            "cat_ar0p9_zero_random_gradient_cpp" / "seed0" / "experiment.toml")
    if family == "cifar10_resnet18":
        path = (Path("configs/paper-suite") / family /
                "lr_1_cat_ar0p1_zero_random_gradient_cpp" / "seed0" / "experiment.toml")
    if route != "cat":
        path = Path("configs/paper-suite") / family / route / "seed0" / "experiment.toml"
    document: dict[str, Any] = deepcopy(dict(resolve_extends(path, load_toml(path))))
    document["data"]["dataset"] = replacement
    if replacement == dataset:
        config = validate_resolved_config(document, source_config=path)
        assert config.data.dataset == dataset
    else:
        with pytest.raises(ConfigError, match="data.dataset"):
            validate_resolved_config(document, source_config=path)
