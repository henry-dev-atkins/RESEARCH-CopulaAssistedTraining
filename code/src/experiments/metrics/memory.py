"""Allocator and explicit update/materialisation memory accounting."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any


@dataclass(frozen=True)
class MemorySummary:
    """Peak allocator and logical-versus-resident update representation."""

    peak_cuda_allocated_bytes: int | None
    peak_cuda_reserved_bytes: int | None
    activation_saved_bytes_peak: int | None
    update_stream_logical_bytes: int | None
    update_stream_resident_bytes: int | None
    update_stream_peak_resident_bytes: int | None

    def __post_init__(self) -> None:
        """Reject malformed byte counts at the record boundary."""

        for name, value in self.__dict__.items():
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer byte count or None")


def resident_tensor_storage_bytes(tensors: Iterable[Any]) -> int:
    """Count unique allocated tensor-storage capacities.

    Args:
        tensors: The caller-owned tensors that form one resident update stream.

    Returns:
        Sum of each distinct tensor storage allocation in bytes.

    Raises:
        TypeError: If an item is not a tensor.

    Aliased views count once by storage identity.  Logical byte spans and
    explicit transfer payloads are separate quantities and are not included.
    """

    import torch

    seen: set[tuple[str, int, int]] = set()
    total = 0
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("resident update streams require tensors")
        storage = tensor.untyped_storage()
        nbytes = int(storage.nbytes())
        if nbytes == 0:
            continue
        identity = (str(tensor.device), int(storage.data_ptr()), nbytes)
        if identity in seen:
            continue
        seen.add(identity)
        total += nbytes
    return total


def reset_allocator_peaks() -> None:
    """Reset CUDA peak statistics once immediately before timing."""

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for allocator peak reset; refusing CPU fallback")
    torch.cuda.reset_peak_memory_stats()


def collect_memory_summary(**values: Any) -> MemorySummary:
    """Validate and reduce final memory counters without fabricating gaps."""

    allowed = set(MemorySummary.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown memory summary fields: {sorted(unknown)}")
    normalised: dict[str, int | None] = {}
    for field in allowed:
        value = values.get(field)
        if value is None:
            normalised[field] = None
            continue
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise ValueError(f"{field} must be a non-negative integer byte count or None")
        normalised[field] = int(value)
    return MemorySummary(**normalised)
