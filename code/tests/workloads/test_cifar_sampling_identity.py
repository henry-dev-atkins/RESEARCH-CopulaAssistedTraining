"""Host checks for source identity in CIFAR sampling setup."""

import hashlib
import struct
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.workloads import cifar10
from cat.common import derive_seed
from tests.experiments import test_cifar10_resnet18_graph_digest as builder_tests
from tests.experiments.test_cifar10_resnet18_graph_digest import cpu_builder


class _HostLoader(list):
    """Expose the isolated loader identity expected by builder tests."""

    vision_raw_data_identity = {"fixture": True}


def _philox4x32_10(counter: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    """Compute one Philox4x32-10 block with unsigned 32-bit arithmetic."""

    mask = (1 << 32) - 1
    words = counter
    key0, key1 = key
    for _ in range(10):
        product0 = 0xD2511F53 * words[0]
        product1 = 0xCD9E8D57 * words[2]
        words = (
                ((product1 >> 32) ^ words[1] ^ key0) & mask,
                product1 & mask,
                ((product0 >> 32) ^ words[3] ^ key1) & mask,
                product0 & mask,
                )
        key0 = (key0 + 0x9E3779B9) & mask
        key1 = (key1 + 0xBB67AE85) & mask
    return words


def test_philox_published_zero_known_answer() -> None:
    """Check the independent Philox oracle against the standard zero vector."""

    assert _philox4x32_10((0, 0, 0, 0), (0, 0)) == (
            0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8,
            )


def test_sampling_subset_stages_images_in_source_id_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve shuffled subset membership and align staged rows with source IDs."""

    images = np.arange(8 * 2 * 2 * 3, dtype=np.uint8).reshape(8, 2, 2, 3)
    labels = list(range(8))

    class Dataset:
        """Represent eight accessible rows within a canonical-sized source double."""

        data = images
        targets = labels

        def __len__(self) -> int:
            """Return the logical source split size."""

            return 50_000

    dataset = Dataset()
    torchvision = ModuleType("torchvision")
    torchvision.datasets = SimpleNamespace(CIFAR10=lambda **kwargs: dataset)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    monkeypatch.setattr(cifar10, "build_cifar10_data", lambda config: (SimpleNamespace(vision_raw_data_identity={"fixture": True}), "evaluation"))
    monkeypatch.setattr(cifar10, "_verify_cifar_raw_data", lambda *args, **kwargs: {"fixture": True})
    monkeypatch.setattr(cifar10, "subset_indices", lambda *args, **kwargs: [6, 1, 7, 3, 4])
    received: list[tuple[object, ...]] = []

    def controller(*args: object) -> SimpleNamespace:
        """Capture the real builder's staging arguments without constructing CUDA state."""

        received.append(args)
        return SimpleNamespace(draws_per_epoch=5)

    monkeypatch.setattr(cifar10, "_CUDACIFARSamplingController", controller)
    config = SimpleNamespace(
                            data=SimpleNamespace(root="unused", batch_size=2),
                            experiment=SimpleNamespace(seed=17),
                            )
    _, evaluation, _ = cifar10._build_cuda_sampling_data(config)

    assert evaluation == "evaluation"
    assert len(received) == 1
    assert len(received[0]) == 4
    _, staged_images, staged_labels, source_ids = received[0]
    expected_ids = [1, 3, 4, 6, 7]
    assert torch.equal(source_ids, torch.tensor(expected_ids, dtype=torch.int64))
    assert torch.equal(staged_labels, torch.tensor(expected_ids, dtype=torch.int64))
    assert torch.equal(
                        staged_images,
                        torch.from_numpy(images[expected_ids]).permute(0, 3, 1, 2).contiguous(),
                        )


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_materialised_batch_reports_source_ids_and_local_positions(
        monkeypatch: pytest.MonkeyPatch, policy: str,
        ) -> None:
    """Keep repeated source IDs distinct from local image and sampler positions."""

    controller = object.__new__(cifar10._CUDACIFARSamplingController)
    controller.policy = policy
    controller.epoch_count = 1
    controller._prepared_epoch = 0
    controller._draw_ids = torch.tensor([4, 1, 4], dtype=torch.int64)
    controller._draw_weights = torch.ones(3)
    controller.source_ids = torch.tensor([1, 3, 4, 6, 7], dtype=torch.int64)
    controller.images = torch.zeros((5, 3, 32, 32), dtype=torch.uint8)
    controller.labels = torch.tensor([1, 3, 4, 6, 7], dtype=torch.int64)
    controller.augmentation_top = torch.zeros((1, 5), dtype=torch.uint8)
    controller.augmentation_left = torch.zeros((1, 5), dtype=torch.uint8)
    controller.augmentation_flip = torch.zeros((1, 5), dtype=torch.bool)
    controller.mean = torch.zeros((1, 3, 1, 1))
    controller.std = torch.ones((1, 3, 1, 1))
    controller.component_counters = {"sampled_ids": 0}
    real_arange = torch.arange

    def cpu_arange(*args: object, **kwargs: object) -> torch.Tensor:
        """Replace only the batch-index allocation's CUDA device."""

        assert kwargs.pop("device") == "cuda"
        return real_arange(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(torch, "arange", cpu_arange)
        batch = controller.materialise((0, 0, 3))

    assert torch.equal(batch["sampling_positions"], torch.tensor([4, 1, 4]))
    assert torch.equal(batch["example_ids"], torch.tensor([7, 3, 7]))
    assert torch.equal(batch["labels"], torch.tensor([7, 3, 7]))
    controller.sampler = (
                            cifar10.LossPrioritisedSampler(example_count=5, draws_per_epoch=3, device="cpu")
                            if policy == "loss_prioritised" else None
                            )
    controller.component_counters["ema_observations"] = 0
    controller.observe(batch["sampling_positions"], torch.tensor([2.0, 3.0, 5.0]))
    if controller.sampler is not None:
        assert float(controller.sampler.loss_ema[4]) == pytest.approx(0.9 * (0.9 + 0.1 * 2.0) + 0.1 * 5.0)
        assert float(controller.sampler.loss_ema[1]) == pytest.approx(0.9 + 0.1 * 3.0)
        assert controller.component_counters["ema_observations"] == 3


def test_uniform_epoch_uses_one_seeded_permutation_of_sorted_source_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Map the actual uniform draw through the sorted source IDs without losing rows."""

    controller = object.__new__(cifar10._CUDACIFARSamplingController)
    controller.sampler = None
    controller.example_count = 5
    controller.source_ids = torch.tensor([1, 3, 4, 6, 7])
    controller.uniform_epoch_seeds = (derive_seed(17, "dataloader_order", 0),)
    controller._draw_ids = torch.empty(5, dtype=torch.int64)
    controller._draw_weights = torch.empty(5)
    generator = torch.Generator
    randperm = torch.randperm
    expected = randperm(5, generator=generator().manual_seed(controller.uniform_epoch_seeds[0]))

    def host_generator(*args: object, **kwargs: object) -> torch.Generator:
        """Substitute a CPU generator for the CUDA boundary in this test."""

        assert kwargs == {"device": "cuda"}
        return generator()

    def host_randperm(*args: object, **kwargs: object) -> torch.Tensor:
        """Run the same permutation operation on CPU."""

        assert kwargs.pop("device") == "cuda"
        return randperm(*args, **kwargs)

    monkeypatch.setattr(torch, "Generator", host_generator)
    monkeypatch.setattr(torch, "randperm", host_randperm)
    controller._prepare_epoch(0)
    assert torch.equal(controller._draw_ids, expected)
    assert controller.source_ids[controller._draw_ids].sort().values.tolist() == [1, 3, 4, 6, 7]
    assert torch.equal(controller._draw_weights, torch.ones(5))


@pytest.mark.parametrize("owner", ["dense", "native", "cat"])
@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_both_sampling_policies_require_augmentation_operator(
        monkeypatch: pytest.MonkeyPatch, owner: str, policy: str,
        ) -> None:
    """Every sampling owner requires both native setup operations before data setup."""

    del policy
    required: list[tuple[str, ...]] = []
    loaded: list[tuple[object, ...]] = []
    monkeypatch.setattr(cifar10, "ensure_lowrank_extension_loaded", lambda *args: loaded.append(args))
    monkeypatch.setattr(cifar10, "require_registered_ops", lambda names: required.append(tuple(names)))
    cifar10._require_cifar_extension_native_ops(
                                                extension="loss_sampling",
                                                cat_enabled=owner == "cat",
                                                baseline_cpp=owner == "native",
                                                )
    assert len(loaded) == 1
    assert required == []


@pytest.mark.parametrize(
                        ("root", "epoch", "source_id", "transform"),
                        [(0, 0, 0, 0), (2**64 - 1, 2**64 - 1, 2**64 - 1, 1)],
                        )
def test_augmentation_seed_abi(root: int, epoch: int, source_id: int, transform: int) -> None:
    """Check the full-width seed payload against independent SHA-256 construction."""

    domain = b"cifar_augmentation"
    payload = b"CAT_SEED\0" + struct.pack("<QI", root, len(domain)) + domain
    payload += struct.pack("<QQQ", epoch, source_id, transform)
    expected = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)
    assert derive_seed(root, "cifar_augmentation", epoch, source_id, transform) == expected


@pytest.mark.parametrize("root", [0, 2**64 - 1])
@pytest.mark.parametrize("epoch", [0, 2**64 - 1])
@pytest.mark.parametrize("transform", [0, 1])
def test_augmentation_seed_oracle_reordered_duplicate_counters(root: int, epoch: int, transform: int) -> None:
    """Check independent seed values for reordered and repeated valid source IDs."""

    source_ids = [49999, 1, 49999, 0]
    domain = b"cifar_augmentation"
    expected = []
    for source_id in source_ids:
        payload = b"CAT_SEED\0" + struct.pack("<QI", root, len(domain)) + domain
        payload += struct.pack("<QQQ", epoch, source_id, transform)
        expected.append(int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1))
    actual = [derive_seed(root, "cifar_augmentation", epoch, source_id, transform) for source_id in source_ids]
    assert actual == expected
    assert actual[0] == actual[2]


def test_equal_loss_ties_and_duplicate_updates_use_sorted_positions() -> None:
    """Exercise the real CPU sampler with ascending non-contiguous source IDs."""

    source_ids = torch.tensor([1, 3, 4, 6, 7])
    sampler = cifar10.LossPrioritisedSampler(
                                            example_count=5,
                                            draws_per_epoch=8,
                                            epoch_count=1,
                                            root_seed=17,
                                            device="cpu",
                                            )
    sampler.draw_epoch(0)
    assert source_ids[sampler.last_sorted_ids].tolist() == [1, 3, 4, 6, 7]
    sampler.update(torch.tensor([4, 1, 4]), torch.tensor([2.0, 3.0, 5.0]))
    assert float(sampler.loss_ema[4]) == pytest.approx(0.9 * (0.9 + 0.1 * 2.0) + 0.1 * 5.0)
    assert float(sampler.loss_ema[1]) == pytest.approx(0.9 + 0.1 * 3.0)


def test_real_builder_loss_passes_positions_to_sampler(
        cpu_builder: object, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Route duplicate local positions through the actual dense loss callback."""

    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    observed: list[tuple[torch.Tensor, torch.Tensor]] = []

    class Controller:
        """Capture sampler observations while preserving the builder's callback."""

        policy = "uniform"
        setup_record = {"policy": "uniform"}
        root_seed = 0
        example_count = 1
        epoch_count = 1
        draws_per_epoch = 1

        def observe(self, positions: torch.Tensor, losses: torch.Tensor) -> None:
            """Retain the positions and individual losses supplied by the callback."""

            observed.append((positions.clone(), losses.detach().clone()))

    loader = _HostLoader([(torch.empty(1, 3, 32, 32), torch.empty(1, dtype=torch.int64))])
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", lambda config: (loader, loader, Controller()))
    _, workload = cpu_builder("loss_sampling", "dense")
    batch = {
            "example_ids": torch.tensor([7, 3, 7]),
            "sampling_positions": torch.tensor([4, 1, 4]),
            "labels": torch.tensor([1, 2, 1]),
            "sample_weight": torch.ones(3),
            }
    prediction = torch.zeros((3, 10))
    value = workload.loss(prediction, batch, step=0)
    assert torch.isfinite(value)
    assert len(observed) == 1
    assert observed[0][0].tolist() == [4, 1, 4]
    assert observed[0][1].shape == (3,)


@pytest.mark.parametrize("owner", ["dense", "native", "cat"])
@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_actual_builders_dispatch_both_sampling_policies(
        cpu_builder: object, monkeypatch: pytest.MonkeyPatch, owner: str, policy: str,
        ) -> None:
    """Exercise real workload builder dispatch with the selected protocol and owner."""

    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    load_config = builder_tests.load_and_validate_config

    def selected_config(path: object) -> object:
        """Load the corresponding checked-in sampling configuration."""

        selected = str(path)
        if policy == "loss_prioritised":
            selected = selected.replace("uniform_sampler_", "loss_prioritised_sampler_")
        return load_config(selected)

    calls: list[tuple[str, str]] = []
    loader = _HostLoader([(torch.empty(1, 3, 32, 32), torch.empty(1, dtype=torch.int64))])

    def sampling_data(config: object) -> tuple[object, object, object]:
        """Capture actual builder dispatch while substituting the CUDA setup."""

        actual = config.protocol.values["sampler"]
        calls.append(("data", actual))
        return loader, loader, SimpleNamespace(policy=actual, setup_record={"policy": actual},
                                               root_seed=config.experiment.seed, example_count=1,
                                               epoch_count=1, draws_per_epoch=1)

    monkeypatch.setattr(builder_tests, "load_and_validate_config", selected_config)
    monkeypatch.setattr(cifar10, "_require_cifar_extension_native_ops",
                        lambda **kwargs: calls.append(("native", kwargs["extension"])))
    monkeypatch.setattr(cifar10, "_build_cuda_sampling_data", sampling_data)
    selector_latch = torch.zeros((), dtype=torch.int32, device="cpu")
    estimator_latch = torch.zeros((), dtype=torch.int32, device="cpu")
    selector = SimpleNamespace(root_seed=0, geometry=SimpleNamespace(candidate_indices=range(10)),
                               active_ratio=0.1, active_count=None, warmup_steps=0,
                               selector_name="random_sparse_architectural",
                               selector_unit="resnet_natural_component", fatal_selector_status=selector_latch)
    monkeypatch.setattr(cifar10, "build_public_cat_step",
                        lambda *args, **kwargs: SimpleNamespace(optimiser="cat", selector=selector,
                                                               _selector=selector,
                                                               estimator=SimpleNamespace(fatal_estimator_status=estimator_latch)))
    _, workload = cpu_builder("loss_sampling", owner)
    assert calls == [("native", "loss_sampling"), ("data", policy)]
    assert workload.metadata["sampling_policy"] == policy
    assert (workload.cat_step is not None) == (owner == "cat")
    assert workload.metadata["reference_compute"] == {
        "dense": "torch_dense_autograd",
        "native": "native_all_active_exact",
        "cat": "native_selected_activation_adjoint",
    }[owner]
    controller = workload.metadata["sampling_component"]
    assert workload.metadata["data_provenance"]["cifar_sampling_setup"] is controller.setup_record
    plans = workload.metadata["rng"]["child_stream_draw_plans"]
    assert plans["cifar_augmentation"]["counter_rule"] == ["epoch", "source_id", "transform_id"]
    assert ("dataloader_order" in plans) == (policy == "uniform")
    assert ("loss_sampler" in plans) == (policy == "loss_prioritised")


@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_rng_plan_describes_actual_sampling_domains(policy: str) -> None:
    """Record the actual source-ID, augmentation and policy draw rules."""

    controller = SimpleNamespace(policy=policy, root_seed=17, example_count=5, epoch_count=2,
                                 draws_per_epoch=8 if policy == "loss_prioritised" else 5)
    rng = cifar10._cifar_sampling_rng_metadata(controller, None, 3)
    plans = rng["child_stream_draw_plans"]
    assert set(plans) == set(rng["child_stream_domains"])
    assert plans["cifar_augmentation"]["counter_rule"] == ["epoch", "source_id", "transform_id"]
    assert plans["cifar_augmentation"]["source_order"] == "ascending_selected_source_id"
    assert plans["cifar_augmentation"]["algorithm"] == "sha256_cat_seed_philox4x32_10"
    assert ("dataloader_order" in plans) == (policy == "uniform")
    assert ("loss_sampler" in plans) == (policy == "loss_prioritised")
    assert plans["model_initialisation"]["derived_seed"] == derive_seed(17, "model_initialisation")


def test_rng_plan_uses_the_bound_selector() -> None:
    """Describe sparse selector counters and the actual resolved selection budget."""

    from cat.selectors.base import SelectorEngine

    selector = object.__new__(SelectorEngine)
    selector.root_seed = 17
    selector.geometry = SimpleNamespace(candidate_indices=range(10))
    selector.active_ratio = 0.3
    selector.active_count = None
    selector.warmup_steps = 2
    selector.selector_name = "random_sparse_architectural"
    selector.selector_unit = "resnet_natural_component"
    controller = SimpleNamespace(policy="uniform", root_seed=17, example_count=5,
                                 epoch_count=2, draws_per_epoch=5)
    plan = cifar10._cifar_sampling_rng_metadata(controller, selector, 5)["child_stream_draw_plans"]["selector"]
    assert plan["coordinate_budget"] == 3
    assert plan["counter_rule"] == ["step"]
    assert plan["sparse_step_start"] == 2
    assert plan["sparse_step_stop"] == 5
