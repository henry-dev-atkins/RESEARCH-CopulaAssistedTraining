"""Deferred device checks for stable-ID CIFAR augmentation setup."""

import bisect
import hashlib
import math
import struct
from collections.abc import Iterable

import pytest
import torch

from cat.kernels.build import ensure_lowrank_extension_loaded
from experiments.workloads import cifar10
from tests.workloads.test_cifar_extensions import _loss_sampling_config
from tests.workloads.test_cifar_sampling_identity import _philox4x32_10


def _words(seed: int) -> tuple[int, int, int, int]:
    """Return the first independent Philox block for one CAT child seed."""

    return _philox4x32_10((0, 0, 0, 0), (seed & 0xFFFFFFFF, seed >> 32))


def _domain_seed(root: int, domain: bytes, *counters: int) -> int:
    """Construct the specified SHA-256 payload independently of production code."""

    payload = b"CAT_SEED\0" + struct.pack("<QI", root, len(domain)) + domain
    payload += b"".join(struct.pack("<Q", counter) for counter in counters)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def _seed(root: int, epoch: int, source_id: int, transform: int) -> int:
    """Derive the crop or flip seed from the stable source identity."""

    return _domain_seed(root, b"cifar_augmentation", epoch, source_id, transform)


def _crop_from_blocks(blocks: Iterable[tuple[int, int, int, int]]) -> tuple[int, int]:
    """Read two unbiased modulo-nine draws, including across block boundaries."""

    accepted: list[int] = []
    for words in blocks:
        for word in words:
            if word < 4294967292:
                accepted.append(word % 9)
                if len(accepted) == 2:
                    return accepted[0], accepted[1]
    raise ValueError("insufficient Philox words for two crop offsets")


def _crop(seed: int) -> tuple[int, int]:
    """Derive crop offsets from successive independent-oracle Philox blocks."""

    def blocks() -> Iterable[tuple[int, int, int, int]]:
        """Yield the full unsigned 64-bit block-counter sequence."""

        for block in range(1 << 64):
            yield _philox4x32_10(
                                (block & 0xFFFFFFFF, block >> 32, 0, 0),
                                (seed & 0xFFFFFFFF, seed >> 32),
                                )

    return _crop_from_blocks(blocks())


def test_crop_oracle_rejects_words_across_blocks() -> None:
    """Check rejection and draw ordering without depending on rare random values."""

    assert _crop_from_blocks([(4294967292, 4294967295, 11, 4294967293),
                              (4294967294, 15, 0, 0)]) == (2, 6)


@pytest.mark.cuda
@pytest.mark.parametrize("root", [0, (1 << 64) - 1])
@pytest.mark.parametrize("epoch", [0, (1 << 64) - 1])
def test_device_augmentation_matches_stable_source_seed_oracle(root: int, epoch: int) -> None:
    """Compare actual CUDA output with independently computed CAT and Philox draws."""

    ensure_lowrank_extension_loaded()
    source_ids = [0, 1, 17, 49999]
    device_ids = torch.tensor(source_ids, dtype=torch.int64, device="cuda")
    top = torch.empty(len(source_ids), dtype=torch.uint8, device="cuda")
    left = torch.empty_like(top)
    flip = torch.empty(len(source_ids), dtype=torch.bool, device="cuda")
    torch.ops.CAT.cifar_augmentation_plan_out(
        device_ids, root & 0xFFFFFFFF, root >> 32,
        epoch & 0xFFFFFFFF, epoch >> 32, top, left, flip,
    )
    expected_top: list[int] = []
    expected_left: list[int] = []
    expected_flip: list[bool] = []
    for source_id in source_ids:
        crop = _crop(_seed(root, epoch, source_id, 0))
        expected_top.append(crop[0])
        expected_left.append(crop[1])
        flip_words = _words(_seed(root, epoch, source_id, 1))
        expected_flip.append(flip_words[0] < 2147483648)
    assert top.cpu().tolist() == expected_top
    assert left.cpu().tolist() == expected_left
    assert flip.cpu().tolist() == expected_flip


@pytest.mark.cuda
def test_device_operator_uses_the_current_stream() -> None:
    """Generate IDs and augmentations in order on a non-default CUDA stream."""

    ensure_lowrank_extension_loaded()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        source_ids = torch.tensor([1, 17, 49999], dtype=torch.int64, device="cuda")
        top = torch.empty(3, dtype=torch.uint8, device="cuda")
        left = torch.empty_like(top)
        flip = torch.empty(3, dtype=torch.bool, device="cuda")
        torch.ops.CAT.cifar_augmentation_plan_out(source_ids, 0, 0, 3, 0, top, left, flip)
    stream.synchronize()
    expected = [_crop(_seed(0, 3, source_id, 0)) for source_id in (1, 17, 49999)]
    assert top.cpu().tolist() == [offsets[0] for offsets in expected]
    assert left.cpu().tolist() == [offsets[1] for offsets in expected]
    assert flip.cpu().tolist() == [
        _words(_seed(0, 3, source_id, 1))[0] < 2147483648 for source_id in (1, 17, 49999)
    ]


@pytest.mark.cuda
def test_device_augmentation_follows_source_identity_across_orders() -> None:
    """The same source and epoch yield the same draws in any position."""

    ensure_lowrank_extension_loaded()
    source_ids = torch.tensor([49999, 0, 17, 0], dtype=torch.int64, device="cuda")
    top = torch.empty(4, dtype=torch.uint8, device="cuda")
    left = torch.empty_like(top)
    flip = torch.empty(4, dtype=torch.bool, device="cuda")
    torch.ops.CAT.cifar_augmentation_plan_out(source_ids, 7, 0, 2, 0, top, left, flip)
    ids = source_ids.cpu().tolist()
    expected_crop = [_crop(_seed(7, 2, source_id, 0)) for source_id in ids]
    assert top.cpu().tolist() == [value[0] for value in expected_crop]
    assert left.cpu().tolist() == [value[1] for value in expected_crop]
    assert flip.cpu().tolist() == [_words(_seed(7, 2, source_id, 1))[0] < 2147483648 for source_id in ids]


@pytest.mark.cuda
def test_device_operator_rejects_wrong_shape_dtype_seed_and_output_aliases() -> None:
    """Reject malformed operands before launching the setup kernel."""

    ensure_lowrank_extension_loaded()
    ids = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    storage = torch.empty(4, dtype=torch.uint8, device="cuda")
    flip = torch.empty(2, dtype=torch.bool, device="cuda")
    operation = torch.ops.CAT.cifar_augmentation_plan_out
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, storage[:2], storage[:2], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, storage[:2], storage[1:3], flip)
    with pytest.raises(RuntimeError):
        operation(ids, -1, 0, 0, 0, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, storage[:1], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids.to(torch.int32), 0, 0, 0, 0, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 1 << 32, 0, 0, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, -1, 0, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 1 << 32, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids.reshape(1, 2), 0, 0, 0, 0, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, storage[:2].to(torch.int32), storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, storage[:2], storage[2:], flip.to(torch.uint8))
    with pytest.raises(RuntimeError):
        operation(ids.cpu(), 0, 0, 0, 0, storage[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, ids.view(torch.uint8)[:2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids, 0, 0, 0, 0, storage[::2], storage[2:], flip)
    with pytest.raises(RuntimeError):
        operation(ids[:0], 0, 0, 0, 0, storage[:0], storage[:0], flip[:0])


@pytest.mark.cuda
def test_device_operator_does_not_copy_or_synchronise_on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the operator asynchronous and device-resident at its call boundary."""

    ensure_lowrank_extension_loaded()
    ids = torch.tensor([0, 49999], dtype=torch.int64, device="cuda")
    top = torch.empty(2, dtype=torch.uint8, device="cuda")
    left = torch.empty_like(top)
    flip = torch.empty(2, dtype=torch.bool, device="cuda")

    def reject_host_boundary(*args: object, **kwargs: object) -> None:
        """Fail if the operator explicitly enters a host boundary."""

        pytest.fail("augmentation operator entered a host boundary")

    with monkeypatch.context() as guard:
        guard.setattr(torch.cuda, "synchronize", reject_host_boundary)
        guard.setattr(torch.Tensor, "cpu", reject_host_boundary)
        guard.setattr(torch.Tensor, "item", reject_host_boundary)
        torch.ops.CAT.cifar_augmentation_plan_out(ids, 0, 0, 0, 0, top, left, flip)
    torch.cuda.synchronize()
    assert torch.all(top <= 8).item()
    assert torch.all(left <= 8).item()


@pytest.mark.cuda
@pytest.mark.parametrize("policy", ["uniform", "loss_prioritised"])
def test_device_controller_preserves_identity_setup_and_live_storage(policy: str) -> None:
    """Exercise both real CUDA policies and retain staged tensors across peak reset."""

    ensure_lowrank_extension_loaded()
    source_ids = torch.tensor([1, 3, 4, 6, 7, 11, 17, 31], dtype=torch.int64)
    images = torch.zeros((8, 3, 32, 32), dtype=torch.uint8)
    labels = source_ids.clone()
    controller = cifar10._CUDACIFARSamplingController(_loss_sampling_config(policy), images, labels, source_ids)
    setup = controller.setup_record
    assert setup["image_label"]["image_bytes"] == controller.images.numel() * controller.images.element_size()
    assert setup["image_label"]["label_bytes"] == controller.labels.numel() * controller.labels.element_size()
    assert setup["stable_ids"]["bytes"] == controller.source_ids.numel() * controller.source_ids.element_size()
    assert setup["seed_table"]["status"] == ("not_applicable" if policy == "uniform" else "measured")
    torch.cuda.reset_peak_memory_stats()
    batch = controller.materialise((0, 0, 4))
    torch.cuda.synchronize()
    assert torch.equal(batch["example_ids"], controller.source_ids[batch["sampling_positions"]])
    assert torch.equal(batch["labels"], batch["example_ids"])
    assert torch.cuda.max_memory_allocated() >= setup["image_label"]["bytes"]
    if controller.sampler is not None:
        controller.sampler.loss_ema.fill_(1.0)
        controller.sampler.draw_epoch(0)
        assert controller.source_ids[controller.sampler.last_sorted_ids].cpu().tolist() == source_ids.tolist()
        positions = torch.tensor([4, 1, 4], dtype=torch.int64, device="cuda")
        losses = torch.tensor([2.0, 3.0, 5.0], device="cuda")
        controller.observe(positions, losses)
        torch.cuda.synchronize()
        assert float(controller.sampler.loss_ema[4]) == pytest.approx(0.9 * (0.9 + 0.1 * 2.0) + 0.1 * 5.0)


@pytest.mark.cuda
def test_device_prioritised_draws_match_strict_cdf_oracle() -> None:
    """Compare the real device sampler with the specified seed and FP64 CDF law."""

    ensure_lowrank_extension_loaded()
    sampler = cifar10.LossPrioritisedSampler(
                                            example_count=8, draws_per_epoch=8,
                                            root_seed=23, epoch_count=2, device="cuda",
                                            )
    sampler.loss_ema.copy_(torch.tensor([4, 2, 1, 3, 1, 4, 2, 3], device="cuda"))
    result = sampler.draw_epoch(1)
    sorted_positions = [2, 4, 1, 6, 3, 7, 0, 5]
    member_probabilities = [0.025, 0.025, 0.05, 0.05, 0.10, 0.10, 0.25, 0.40]
    cdf: list[float] = []
    cumulative = 0.0
    for probability in member_probabilities:
        cumulative += probability
        cdf.append(cumulative)
    cdf[-1] = 1.0
    slots = []
    for ordinal in range(8):
        seed = _domain_seed(23, b"loss_sampler", 1, ordinal)
        uniform = ((seed >> 10) + 0.5) / (2**53)
        slots.append(min(bisect.bisect_right(cdf, uniform), 7))
    assert sampler.last_sorted_ids.cpu().tolist() == sorted_positions
    assert result.example_ids.cpu().tolist() == [sorted_positions[slot] for slot in slots]
    assert result.draw_probabilities.cpu().tolist() == pytest.approx([member_probabilities[slot] for slot in slots])
    assert result.importance_weights.cpu().tolist() == pytest.approx(
        [math.sqrt((1 / 8) / member_probabilities[slot]) for slot in slots]
    )
