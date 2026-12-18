"""Check the bounded MNIST MLP max-variance sparse horizon."""

from pathlib import Path

from experiments.config import load_and_validate_config
from experiments.workloads import vision_config_steps_per_epoch, vision_planned_steps


def test_c534_reaches_sparse_selection_within_the_training_loader() -> None:
    """The MNIST MLP route has enough batches for a post-warmup step."""

    config = load_and_validate_config(Path("configs/test-suite/mnist_mlp/reference_condition/experiment.toml"))
    assert config.use_case.protocol_id == "mnist_mlp"
    assert config.data.dataset == "MNIST"
    assert config.data.subset is None
    assert config.data.batch_size == 256
    assert config.cat is not None and config.cat.enabled
    assert config.cat.selector == {"name": "max_var", "unit": "linear_row"}
    assert config.cat.active_ratio == 0.1
    assert config.cat.warmup_steps == 32
    steps_per_epoch = vision_config_steps_per_epoch(config)
    assert steps_per_epoch == 235
    assert vision_planned_steps(config, steps_per_epoch) > config.cat.warmup_steps
    assert config.training.max_steps <= steps_per_epoch
