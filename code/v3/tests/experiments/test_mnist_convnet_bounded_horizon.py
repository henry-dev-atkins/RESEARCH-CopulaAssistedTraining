"""Check bounded MNIST ConvNet sparse horizons."""

from pathlib import Path

import pytest

from experiments.config import load_and_validate_config
from experiments.workloads import vision_config_steps_per_epoch, vision_planned_steps


@pytest.mark.parametrize(
                        ("condition", "selector", "unit", "ratio"),
                        [
                            ("reference_condition", "max_var", "convnet_natural_component", 0.1),
                            ("conv_out_channel_reference_condition", "random_sparse_architectural", "conv_out_channel", 0.5),
                        ],
                        )
def test_mnist_convnet_bounded_route_reaches_sparse_selection(
                                                            condition: str, selector: str,
                                                            unit: str, ratio: float,
                                                            ) -> None:
    """Each declared route has enough MNIST batches for a post-warmup step."""

    path = Path("configs/test-suite/mnist_convnet") / condition / "experiment.toml"
    config = load_and_validate_config(path)
    assert config.use_case.protocol_id == "mnist_convnet"
    assert config.data.dataset == "MNIST"
    assert config.data.subset is None
    assert config.data.batch_size == 256
    assert config.cat is not None and config.cat.enabled
    assert config.cat.selector == {"name": selector, "unit": unit}
    assert config.cat.active_ratio == ratio
    assert config.cat.warmup_steps == 32
    steps_per_epoch = vision_config_steps_per_epoch(config)
    assert steps_per_epoch == 235
    assert vision_planned_steps(config, steps_per_epoch) > config.cat.warmup_steps
    assert config.training.max_steps <= steps_per_epoch
