"""Check ordinary vision optimiser constraints at configuration validation."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config


FAMILIES = (
    "linear_mnist", "fashion_linear", "mnist_mlp", "fashion_mlp",
    "mnist_convnet", "fashion_convnet", "cifar10_resnet18",
)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("change", ["decay", "clip", "none"])
@pytest.mark.parametrize("route", ["cat", "baseline_torch", "baseline_cpp"])
def test_ordinary_vision_rejects_decay_and_clipping(family: str, change: str, route: str) -> None:
    """The fixed vision protocol forbids positive weight decay and gradient clipping."""
    condition = "cat_ar0p9_zero_random_gradient_cpp"
    if family == "cifar10_resnet18":
        condition = "lr_1_cat_ar0p1_zero_random_gradient_cpp"
    if route != "cat":
        condition = route
    path = Path("configs/paper-suite") / family / condition / "seed0" / "experiment.toml"
    document: dict[str, Any] = deepcopy(dict(resolve_extends(path, load_toml(path))))
    if change == "decay":
        document["optimizer"].update(weight_decay=0.1, weight_decay_mode="coupled",
                                     weight_decay_scope="all_trainable")
    elif change == "clip":
        document["optimizer"].update(grad_clip_norm=1.0, grad_clip_scope="exact_only")
    if change == "none":
        config = validate_resolved_config(document, source_config=path)
        assert config.optimizer.weight_decay == config.optimizer.grad_clip_norm == 0.0
    else:
        field = "weight_decay" if change == "decay" else "grad_clip_norm"
        with pytest.raises(ConfigError, match=field):
            validate_resolved_config(document, source_config=path)
