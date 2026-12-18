"""Offline checks for canonical MNIST and Fashion-MNIST source split sizes."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from experiments.config import DataConfig, DataSubsetConfig, load_and_validate_config
from experiments.workloads import fashion_mnist, mnist
from tests.experiments.test_vision_loaded_data_identity import _prepared


ROOT = Path(__file__).resolve().parents[2]
STUDENT = ROOT / "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml"


def make_config(route: str, root: Path, subset: DataSubsetConfig | None) -> Any:
    """Create a route configuration using a temporary manifest and CPU loaders."""
    manifest = root / "manifest.json"
    if route == "student_mnist49":
        config = load_and_validate_config(STUDENT)
        return replace(config, data=replace(config.data, root=str(root), prepared_manifest=str(manifest),
                                            num_workers=0, pin_memory=False, subset=subset))
    dataset = "FashionMNIST" if route == "fashion_linear" else "MNIST"
    return SimpleNamespace(
        experiment=SimpleNamespace(seed=7),
        use_case=SimpleNamespace(name=route, protocol_id=mnist.VISION_PROTOCOLS[route]),
        data=DataConfig(dataset=dataset, root=str(root), prepared_manifest=str(manifest),
                        batch_size=256, eval_batch_size=256, num_workers=0, pin_memory=False,
                        subset=subset),
    )


def install_images(monkeypatch: pytest.MonkeyPatch, train_count: int, test_count: int) -> None:
    """Replace torchvision with virtual indexed examples and no dataset I/O."""
    class Images:
        """Represent a split with the requested virtual length."""

        def __init__(self, *, root: str, train: bool, transform: Any, download: bool) -> None:
            """Record the split and require offline construction."""
            del root, transform
            assert download is False
            self.train = train
            count = train_count if train else test_count
            self.data = torch.zeros((count, 28, 28), dtype=torch.uint8)
            self.targets = torch.zeros(count, dtype=torch.int64)

        def __len__(self) -> int:
            """Return the configured split length."""
            return train_count if self.train else test_count

        def __getitem__(self, index: int) -> tuple[int, int]:
            """Return the source index and split label."""
            return index, int(not self.train)

    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace(
        datasets=SimpleNamespace(MNIST=Images, FashionMNIST=Images),
        transforms=SimpleNamespace(ToTensor=lambda: None),
    ))


def build(route: str, config: Any) -> tuple[Any, Any]:
    """Call the public builder for the specified route."""
    if route == "student_mnist49":
        return mnist.build_student_mnist49_data(config)
    if route == "fashion_linear":
        return fashion_mnist.build_fashion_mnist_data(config)
    return mnist.build_mnist_data(config)


@pytest.fixture(scope="module")
def prepared_roots(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Share unchanged IDX inputs with equal class and split counts."""
    roots: dict[tuple[str, int, int], Path] = {}

    def get(route: str, train_count: int, test_count: int) -> Path:
        dataset = "FashionMNIST" if route == "fashion_linear" else "MNIST"
        key = (dataset, train_count, test_count)
        if key not in roots:
            root = tmp_path_factory.mktemp("cardinality")
            _prepared(root, dataset, train_count=train_count, test_count=test_count)
            roots[key] = root
        return roots[key]

    return get


@pytest.mark.parametrize("route", ["linear_mnist", "fashion_linear", "student_mnist49"])
@pytest.mark.parametrize("split,expected", [("train", 60000), ("test", 10000)])
@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("bounded", [False, True])
def test_rejects_wrong_source_split_size(route: str, split: str, expected: int, delta: int,
                                         bounded: bool, prepared_roots: Any,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject each wrong source split before creating a subset or loader."""
    actual = expected + delta
    install_images(monkeypatch, actual if split == "train" else 60000,
                   actual if split == "test" else 10000)
    subset = DataSubsetConfig(257, 257, "first_after_seeded_shuffle") if bounded else None
    config = make_config(route, prepared_roots(route, actual if split == "train" else 60000,
                                              actual if split == "test" else 10000), subset)
    calls: list[str] = []
    original_loader, original_subset = torch.utils.data.DataLoader, torch.utils.data.Subset

    def loader(*args: Any, **kwargs: Any) -> Any:
        """Record loader construction while retaining normal behaviour."""
        calls.append("loader")
        return original_loader(*args, **kwargs)

    def select_subset(*args: Any, **kwargs: Any) -> Any:
        """Record subset construction while retaining normal behaviour."""
        calls.append("subset")
        return original_subset(*args, **kwargs)

    monkeypatch.setattr(torch.utils.data, "DataLoader", loader)
    monkeypatch.setattr(torch.utils.data, "Subset", select_subset)
    with pytest.raises(CATConfigurationError) as caught:
        build(route, config)
    message = str(caught.value)
    assert config.data.dataset in message
    assert split in message
    assert str(expected) in message and str(actual) in message
    assert calls == []


@pytest.mark.parametrize("route", ["linear_mnist", "fashion_linear", "student_mnist49"])
@pytest.mark.parametrize("bounded", [False, True])
def test_canonical_source_splits_keep_loader_contract(route: str, bounded: bool, prepared_roots: Any,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """Canonical sources retain full or deterministic bounded loader behaviour."""
    install_images(monkeypatch, 60000, 10000)
    subset = DataSubsetConfig(257, 257, "first_after_seeded_shuffle") if bounded else None
    config = make_config(route, prepared_roots(route, 60000, 10000), subset)
    first, evaluation = build(route, config)
    repeat, repeat_evaluation = build(route, config)
    assert len(first.dataset) == (257 if bounded else 60000)
    assert len(evaluation.dataset) == (257 if bounded else 10000)
    assert first.drop_last is False and evaluation.drop_last is False
    if bounded:
        assert list(first.dataset.indices) == list(repeat.dataset.indices)
        assert list(evaluation.dataset.indices) == list(repeat_evaluation.dataset.indices)
        assert [len(values) for values, _ in first] == [256, 1]
        assert [len(values) for values, _ in evaluation] == [256, 1]
