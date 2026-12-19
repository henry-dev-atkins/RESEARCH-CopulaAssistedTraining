"""Host checks for canonical CIFAR split sizes at loader boundaries."""

import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cat.common import CATConfigurationError, derive_seed
from experiments.workloads import cifar10, federated
from experiments.workloads._subset import subset_indices


def _config(tmp_path: Path, bounded: bool) -> Any:
    """Build a zero-worker config with an isolated manifest and optional subset."""

    manifest = tmp_path / "prepared.json"
    manifest.write_text("{}", encoding="utf-8")
    subset = SimpleNamespace(selection="first_after_seeded_shuffle", train_examples=516, val_examples=257) if bounded else None
    return SimpleNamespace(
                            data=SimpleNamespace(root=str(tmp_path), prepared_manifest=str(manifest), subset=subset,
                                                 batch_size=128, eval_batch_size=128, num_workers=0, pin_memory=False),
                            experiment=SimpleNamespace(seed=17),
                            training=SimpleNamespace(max_steps=1 if bounded else 0, epochs=1),
                            )


def _install_datasets(monkeypatch: pytest.MonkeyPatch, train_count: int, test_count: int) -> list[bool]:
    """Install no-I/O dataset constructors with independently controlled lengths."""

    calls: list[bool] = []

    class Dataset:
        """Represent only source cardinality, without opening CIFAR data."""

        def __init__(self, *, train: bool, download: bool, **kwargs: Any) -> None:
            assert download is False
            calls.append(train)
            self.count = train_count if train else test_count
            self.data = np.empty((0, 2, 2, 3), dtype=np.uint8)
            self.targets: list[int] = []

        def __len__(self) -> int:
            return self.count

        def __getitem__(self, index: int) -> Any:
            raise AssertionError("dataset access is outside this host test")

    torchvision = ModuleType("torchvision")
    torchvision.datasets = SimpleNamespace(CIFAR10=Dataset)
    torchvision.transforms = SimpleNamespace(Compose=lambda values: values, ToTensor=lambda: None,
                                              Normalize=lambda *args: None)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setattr(cifar10, "_require_cifar_data_config", lambda config: None)
    return calls


@pytest.mark.parametrize("route", ["ordinary", "federated"])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("split,actual,expected", [("train", 49999, 50000), ("train", 50001, 50000),
                                                    ("test", 9999, 10000), ("test", 10001, 10000)])
def test_bad_source_sizes_fail_before_selection(route: str, bounded: bool, split: str, actual: int,
                                                expected: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject malformed complete splits before any ordinary or federated subset is drawn."""

    config = _config(tmp_path, bounded)
    _install_datasets(monkeypatch, actual if split == "train" else 50000, actual if split == "test" else 10000)
    module = cifar10 if route == "ordinary" else federated
    selected: list[str] = []

    def observe_subset(*args: Any, **kwargs: Any) -> tuple[int, ...]:
        selected.append(args[1])
        return subset_indices(*args, **kwargs)

    monkeypatch.setattr(module, "subset_indices", observe_subset)
    builder = cifar10.build_cifar10_data if route == "ordinary" else federated._build_federated_data
    with pytest.raises(CATConfigurationError, match=rf"{split}.*{expected}.*{actual}"):
        builder(config)
    assert selected == []


@pytest.mark.parametrize("route", ["ordinary", "federated"])
@pytest.mark.parametrize("bounded", [False, True])
def test_valid_source_preserves_subsets(route: str, bounded: bool, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid full splits retain real loader sizes, selected IDs and batch tails."""

    config = _config(tmp_path, bounded)
    assert _install_datasets(monkeypatch, 50000, 10000) == []
    module = cifar10 if route == "ordinary" else federated
    monkeypatch.setattr(module, "_verify_cifar_raw_data", lambda *args, **kwargs: {"fixture": True})
    builder = cifar10.build_cifar10_data if route == "ordinary" else federated._build_federated_data
    train, evaluation = builder(config)
    train_count = 516 if bounded else 50000
    assert len(evaluation.dataset) == (257 if bounded else 10000)
    assert evaluation.drop_last is False
    if route == "ordinary":
        assert len(train.dataset) == train_count
        assert train.drop_last is False
        assert len(train) == (train_count + 127) // 128
        assert len(train.dataset.indices) % 128 == train_count % 128
    else:
        assert isinstance(train, federated._FederatedEpochLoader)
        assert train.example_count == train_count
        expected = subset_indices(config.data, "train_examples", 50000, root_seed=17,
                                  domain="federated_cifar10_train")
        assert train.example_ids == expected


def test_federated_selected_source_ids_match_independent_shuffle(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Check selected train and evaluation IDs before federated client assignment."""

    config = _config(tmp_path, True)
    _install_datasets(monkeypatch, 50000, 10000)
    monkeypatch.setattr(federated, "_verify_cifar_raw_data", lambda *args, **kwargs: {"fixture": True})
    train, evaluation = federated._build_federated_data(config)
    expected_train = list(range(50000))
    random.Random(derive_seed(17, "data_subset:federated_cifar10_train")).shuffle(expected_train)
    expected_train = expected_train[:516]
    expected_test = list(range(10000))
    random.Random(derive_seed(17, "data_subset:federated_cifar10_validation")).shuffle(expected_test)
    expected_test = expected_test[:257]
    assert train.example_ids == tuple(expected_train)
    assert tuple(evaluation.dataset.indices) == tuple(expected_test)
    assert expected_train != list(range(516))
    assert expected_test != list(range(257))


@pytest.mark.parametrize("count", [49999, 50001])
def test_sampling_reopened_train_is_checked_before_staging(count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject the separately reopened training object before sampling setup."""

    _install_datasets(monkeypatch, count, 10000)
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (None, "evaluation"))
    selected: list[object] = []
    monkeypatch.setattr(cifar10, "subset_indices", lambda *args, **kwargs: selected.append(args) or ())
    monkeypatch.setattr(cifar10, "_CUDACIFARSamplingController", lambda *args: pytest.fail("controller reached"))
    config = SimpleNamespace(data=SimpleNamespace(root="unused", batch_size=2), experiment=SimpleNamespace(seed=17))
    with pytest.raises(CATConfigurationError, match=rf"train.*50000.*{count}"):
        cifar10._build_cuda_sampling_data(config)
    assert selected == []


def test_sampling_valid_reopened_train_reaches_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve sorted source IDs and row alignment at the host controller boundary."""

    images = np.arange(8 * 2 * 2 * 3, dtype=np.uint8).reshape(8, 2, 2, 3)

    class Dataset:
        """Expose eight accessible fixture rows and the canonical logical length."""

        data = images
        targets = list(range(8))

        def __len__(self) -> int:
            return 50000

    torchvision = ModuleType("torchvision")
    torchvision.datasets = SimpleNamespace(CIFAR10=lambda **kwargs: Dataset())
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (SimpleNamespace(vision_raw_data_identity={"fixture": True}), "evaluation"))
    monkeypatch.setattr(cifar10, "_verify_cifar_raw_data", lambda *args, **kwargs: {"fixture": True})
    monkeypatch.setattr(cifar10, "subset_indices", lambda *args, **kwargs: [6, 1, 7, 3, 4])
    received: list[tuple[Any, ...]] = []

    def controller(*args: Any) -> Any:
        received.append(args)
        return SimpleNamespace(draws_per_epoch=5)

    monkeypatch.setattr(cifar10, "_CUDACIFARSamplingController", controller)
    config = SimpleNamespace(data=SimpleNamespace(root="unused", batch_size=2), experiment=SimpleNamespace(seed=17))
    _, evaluation, _ = cifar10._build_cuda_sampling_data(config)
    assert evaluation == "evaluation"
    _, staged_images, staged_labels, ids = received[0]
    expected = [1, 3, 4, 6, 7]
    assert torch.equal(ids, torch.tensor(expected, dtype=torch.int64))
    assert torch.equal(staged_labels, torch.tensor(expected, dtype=torch.int64))
    assert torch.equal(staged_images, torch.from_numpy(images[expected]).permute(0, 3, 1, 2).contiguous())


@pytest.mark.parametrize("route", ["ordinary", "sampling", "federated"])
@pytest.mark.parametrize("configuration_error", [False, True])
def test_constructor_failure_preserves_cause(route: str, configuration_error: bool, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep configuration exceptions distinct from genuine dataset runtime errors."""

    config = _config(tmp_path, False)
    _install_datasets(monkeypatch, 50000, 10000)
    error = CATConfigurationError("constructor configuration") if configuration_error else RuntimeError("constructor runtime")

    def fail(**kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(sys.modules["torchvision"].datasets, "CIFAR10", fail)
    if route == "sampling":
        monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (None, "evaluation"))
    builder = {"ordinary": cifar10.build_cifar10_data, "sampling": cifar10._build_cuda_sampling_data,
               "federated": federated._build_federated_data}[route]
    with pytest.raises(CATConfigurationError if configuration_error else FileNotFoundError) as caught:
        builder(config)
    if configuration_error:
        assert caught.value is error
    else:
        assert caught.value.__cause__ is error


@pytest.mark.parametrize("route", ["ordinary", "sampling", "federated"])
def test_subset_configuration_error_is_not_reclassified(route: str, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Propagate the actual subset configuration error from every loader route."""

    config = _config(tmp_path, True)
    _install_datasets(monkeypatch, 50000, 10000)
    if route == "sampling":
        monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (SimpleNamespace(vision_raw_data_identity={"fixture": True}), "evaluation"))
    module = federated if route == "federated" else cifar10
    monkeypatch.setattr(module, "_verify_cifar_raw_data", lambda *args, **kwargs: {"fixture": True})
    error = CATConfigurationError("invalid subset")

    def fail(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(module, "subset_indices", fail)
    builder = {"ordinary": cifar10.build_cifar10_data, "sampling": cifar10._build_cuda_sampling_data,
               "federated": federated._build_federated_data}[route]
    with pytest.raises(CATConfigurationError) as caught:
        builder(config)
    assert caught.value is error
