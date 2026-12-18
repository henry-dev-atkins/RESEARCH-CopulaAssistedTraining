"""Check bounded Fashion routes reach sparse CAT with the declared identity."""

from pathlib import Path

import pytest

from experiments.config import load_and_validate_config


@pytest.mark.parametrize(
                        ("family", "condition", "selector", "unit", "ratio"),
                        [
                            ("fashion_linear", "reference_condition", "max_var", "linear_row", 0.1),
                            ("fashion_mlp", "reference_condition", "max_var", "linear_row", 0.1),
                            ("fashion_convnet", "reference_condition", "max_var", "convnet_natural_component", 0.1),
                            ("fashion_convnet", "conv_out_channel_reference_condition", "random_sparse_architectural", "conv_out_channel", 0.5),
                        ],
                        )
def test_bounded_fashion_cat_reaches_sparse_steps(
                                                family: str, condition: str, selector: str,
                                                unit: str, ratio: float,
                                                ) -> None:
    """Parse each bounded route and check seed, data, selection and sparse horizon."""

    path = Path("configs/test-suite") / family / condition / "experiment.toml"
    config = load_and_validate_config(path)
    assert config.use_case.name == config.use_case.protocol_id == family
    assert config.data.dataset == "FashionMNIST"
    assert config.experiment.seed == 0
    assert config.cat is not None and config.cat.enabled
    assert config.cat.selector == {"name": selector, "unit": unit}
    assert config.cat.active_ratio == ratio
    assert config.cat.closure == "gradient"
    assert config.cat.compute_level == "cpp_kernel"
    assert config.cat.warmup_steps == 32
    assert config.training.max_steps >= config.cat.warmup_steps + 32
