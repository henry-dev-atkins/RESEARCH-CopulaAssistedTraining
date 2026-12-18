"""Regression coverage for protocol-specific vision CAT route identity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cat.common import CATConfigurationError
from experiments.config import DataConfig, ModelConfig, UseCaseConfig
from experiments.workloads import fashion_mnist, mnist


def _fashion_mlp_config() -> SimpleNamespace:
    """Return the smallest config needed to validate a Fashion MLP route."""

    return SimpleNamespace(
        experiment=SimpleNamespace(device="cuda", seed=0),
        use_case=UseCaseConfig(name="fashion_mlp", protocol_id="fashion_mlp"),
        model=ModelConfig(
            name="mlp",
            input_dim=784,
            output_dim=10,
            hidden_dims=(128, 64),
            activation="relu",
            bias=True,
        ),
        data=DataConfig(
            dataset="FashionMNIST",
            root="data",
            prepared_manifest="data/fashion_mnist/manifest.json",
            batch_size=4,
            eval_batch_size=4,
            num_workers=0,
            pin_memory=False,
        ),
        cat=SimpleNamespace(
            closure="gradient",
            compute_level="tensor",
            active_ratio=1.0,
            active_count=None,
            warmup_steps=0,
            selector={"name": "random_sparse_architectural", "unit": "linear_row"},
        ),
    )


def test_fashion_mlp_rejects_mnist_route_identity() -> None:
    """A Fashion MLP must not accept the MNIST MLP route identifier."""

    config = _fashion_mlp_config()
    with pytest.raises(CATConfigurationError, match="supports only"):
        mnist._require_vision_cat_route(
            config,
            fashion_mnist.FashionMNISTMLP(),
            forced_count=0,
            route_id=mnist.VISION_LINEAR_ROW_CAT_ROUTE_ID,
            dataset_name="FashionMNIST",
        )


def test_fashion_mlp_accepts_its_protocol_route_identity() -> None:
    """A Fashion MLP accepts the route derived from its own protocol."""

    config = _fashion_mlp_config()
    mnist._require_vision_cat_route(
        config,
        fashion_mnist.FashionMNISTMLP(),
        forced_count=0,
        route_id=mnist._vision_expected_cat_route_id(config, "linear_row"),
        dataset_name="FashionMNIST",
    )
