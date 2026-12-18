"""Prepared-data checks for shared vision subset selection."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from cat.common import derive_seed
from experiments.config import DataConfig, DataSubsetConfig, load_and_validate_config
from experiments.workloads import fashion_mnist, mnist


ROOT = Path(__file__).resolve().parents[2]
PRODUCER = ROOT / "configs/test-suite/heldout_linear_mnist/producer/experiment.toml"
STUDENT = ROOT / "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"
ROUTES = (
    "linear_mnist", "heldout_linear_mnist", "mnist_mlp", "mnist_convnet",
    "fashion_linear", "fashion_mlp", "fashion_convnet", "student_mnist49",
)


def make_config(route: str, subset: DataSubsetConfig | None) -> Any:
    """Build a real-data loader configuration with zero loader workers."""
    data_root = str(ROOT / "data")
    manifest = str(ROOT / "data" / "manifest.json")
    if route in {"heldout_linear_mnist", "student_mnist49"}:
        config = load_and_validate_config(PRODUCER if route == "heldout_linear_mnist" else STUDENT)
        return replace(config, experiment=replace(config.experiment, seed=7),
                       data=replace(config.data, root=data_root, prepared_manifest=manifest,
                                    batch_size=256, eval_batch_size=256, num_workers=0,
                                    pin_memory=False, subset=subset))
    dataset = "FashionMNIST" if route.startswith("fashion_") else "MNIST"
    return SimpleNamespace(
        experiment=SimpleNamespace(seed=7),
        use_case=SimpleNamespace(name=route, protocol_id=mnist.VISION_PROTOCOLS[route]),
        data=DataConfig(dataset=dataset, root=data_root, prepared_manifest=manifest,
                        batch_size=256, eval_batch_size=256, num_workers=0,
                        pin_memory=False, subset=subset),
    )


def build_loaders(route: str, config: Any) -> tuple[Any, Any]:
    """Call the actual builder for the requested vision route."""
    if route == "student_mnist49":
        return mnist.build_student_mnist49_data(config)
    if route.startswith("fashion_"):
        return fashion_mnist.build_fashion_mnist_data(config)
    return mnist.build_mnist_data(config)


def expected_indices(domain: str, count: int) -> list[int]:
    """Independently compute the first 257 selected source indices."""
    indices = list(range(count))
    random.Random(derive_seed(7, f"data_subset:{domain}")).shuffle(indices)
    return indices[:257]


def item_key(image: torch.Tensor, label: Any) -> tuple[bytes, int]:
    """Represent one CPU image and label for exact multiset comparison."""
    return image.contiguous().numpy().tobytes(), int(label)


def test_prepared_linear_image_subsets() -> None:
    """Check actual prepared data, split selection, loader batches and held-out membership."""
    from torchvision import datasets, transforms

    saved_rng = torch.random.get_rng_state()
    try:
        assert (ROOT / "data" / "manifest.json").is_file()
        canonical: dict[str, tuple[Any, Any]] = {}
        for name, dataset_type in (("mnist", datasets.MNIST), ("fashion_mnist", datasets.FashionMNIST)):
            canonical[name] = (
                dataset_type(root=str(ROOT / "data"), train=True, transform=transforms.ToTensor(), download=False),
                dataset_type(root=str(ROOT / "data"), train=False, transform=transforms.ToTensor(), download=False),
            )
        subset = DataSubsetConfig(257, 257, "first_after_seeded_shuffle")
        for route in ROUTES:
            domain = "fashion_mnist" if route.startswith("fashion_") else "mnist"
            source_train, source_eval = canonical[domain]
            config = make_config(route, subset)
            train, evaluation = build_loaders(route, config)
            expected_train = expected_indices(f"{domain}_train", 60000)
            expected_eval = expected_indices(f"{domain}_validation", 10000)
            assert list(train.dataset.indices) == expected_train
            assert list(evaluation.dataset.indices) == expected_eval
            repeat_train, repeat_eval = build_loaders(route, config)
            assert list(repeat_train.dataset.indices) == expected_train
            assert list(repeat_eval.dataset.indices) == expected_eval
            for selected, source, indices in ((train.dataset, source_train, expected_train),
                                               (evaluation.dataset, source_eval, expected_eval)):
                for position, index in enumerate(indices):
                    actual_image, actual_label = selected[position]
                    source_image, source_label = source[index]
                    assert torch.equal(actual_image, source_image)
                    assert actual_label == source_label
            train_batches = list(train)
            eval_batches = list(evaluation)
            assert [len(labels) for _, labels in train_batches] == [256, 1]
            assert [len(labels) for _, labels in eval_batches] == [256, 1]
            actual_train = Counter(item_key(image, label) for images, labels in train_batches
                                   for image, label in zip(images, labels, strict=True))
            expected_train_items = Counter(item_key(*source_train[index]) for index in expected_train)
            assert actual_train == expected_train_items
            actual_eval = [item_key(image, label) for images, labels in eval_batches
                           for image, label in zip(images, labels, strict=True)]
            assert actual_eval == [item_key(*source_eval[index]) for index in expected_eval]
            if route == "heldout_linear_mnist":
                consumer = mnist._mnist_train_dataset(
                    config, vision_raw_data_identity=train.vision_raw_data_identity,
                )
                assert list(consumer.indices) == expected_train
                for position, index in enumerate(expected_train):
                    image, label = consumer[position]
                    source_image, source_label = source_train[index]
                    assert torch.equal(image, source_image)
                    assert label == source_label
            full_train, full_eval = build_loaders(route, make_config(route, None))
            assert type(full_train.dataset) is type(source_train)
            assert type(full_eval.dataset) is type(source_eval)
            assert len(full_train.dataset) == 60000
            assert len(full_eval.dataset) == 10000
    finally:
        torch.random.set_rng_state(saved_rng)
