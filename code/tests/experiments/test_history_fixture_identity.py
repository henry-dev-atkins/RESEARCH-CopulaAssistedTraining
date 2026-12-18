"""Parser fixture identity for the linear-MNIST History ablation."""

from pathlib import Path

from experiments.config import load_and_validate_config


def test_history_fixture_resolves_the_declared_history_route() -> None:
    """Parse the fixture as the actual cyclic History-SVD/ridge condition."""

    path = Path("tests/fixtures/config/current/history/experiment.toml")
    config = load_and_validate_config(path)

    assert config.cat.estimator["name"] == "history_svd_ridge"
    assert config.cat.estimator["history"] == {"history_length": 256, "rank": 16, "ridge": 1e-6}
    assert config.cat.selector["name"] == "cyclic"
    assert config.cat.selector["unit"] == "linear_row"
    assert config.cat.closure == "None"
    assert config.cat.compute_level == "dense"
    assert config.diagnostic.kind == "linear_mnist_history"
