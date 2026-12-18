"""Check the matched bounded Linear-MNIST sparse configuration."""

from pathlib import Path
import tomllib


def test_linear_mnist_bounded_zero_and_lre_reach_matched_sparse_step() -> None:
    """Both seed-zero conditions reach a partial step on the same schedule."""

    root = Path("configs/test-suite/linear_mnist")
    paths = (
        root / "cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
        root / "cat_ar0p1_lre_random_gradient_cpp/experiment.toml",
    )
    configs = [tomllib.loads(path.read_text(encoding="utf-8")) for path in paths]
    zero, lre = configs
    for config in configs:
        cat = config["CAT"]
        assert cat["enabled"] is True
        assert cat["active_ratio"] == 0.1
        assert cat["selector"] == {"name": "random_sparse_architectural", "unit": "linear_row"}
        assert config["training"]["max_steps"] > cat["warmup_steps"]
    assert zero["CAT"]["estimator"]["name"] == "zero"
    assert lre["CAT"]["estimator"]["name"] == "lowrank_diagonal"
    assert zero["CAT"]["warmup_steps"] == lre["CAT"]["warmup_steps"] == 32
    assert zero["experiment"]["seed"] == lre["experiment"]["seed"] == 0
    assert zero["training"]["max_steps"] == lre["training"]["max_steps"]
