"""Generic CAT records, type aliases, errors, and validation helpers."""

from __future__ import annotations

import hashlib
import struct
from typing import Any, Literal, TypeAlias

SupportKey: TypeAlias = tuple[str, str, str, str]
BaselineExecution: TypeAlias = Literal["baseline_torch", "baseline_cpp"]
PrecisionPolicy: TypeAlias = Literal["fp32", "fp16_mixed_static"]
ActiveSetRegime: TypeAlias = Literal["always_all_active", "may_be_partial"]


class CATError(RuntimeError):
    """Base error for CAT setup and execution."""


class CATConfigurationError(CATError):
    """Raised when resolved CAT inputs are inconsistent."""


class CATSupportError(CATConfigurationError):
    """Raised when a requested support cell is unavailable."""


class CATSetupError(CATError):
    """Raised when runtime resources cannot be prepared."""


class CATLifecycleError(CATError):
    """Raised when a CAT step violates the fixed lifecycle."""


class CATNumericalError(CATError):
    """Raised at a permitted boundary after a device numerical failure."""


def derive_seed(root_seed: int, domain: str, *counters: int) -> int:
    """Derive one deterministic private child seed using ``CAT_SEED``."""

    if not isinstance(root_seed, int) or isinstance(root_seed, bool) or not 0 <= root_seed < 2**64:
        raise CATConfigurationError("root_seed must be an unsigned 64-bit integer")
    if type(domain) is not str or not domain:
        raise CATConfigurationError("seed domain must be a non-empty string")
    encoded_domain = domain.encode("utf-8")
    payload = bytearray(b"CAT_SEED\0")
    payload.extend(struct.pack("<Q", root_seed))
    payload.extend(struct.pack("<I", len(encoded_domain)))
    payload.extend(encoded_domain)
    for counter in counters:
        if not isinstance(counter, int) or isinstance(counter, bool) or not 0 <= counter < 2**64:
            raise CATConfigurationError("seed counters must be unsigned 64-bit integers")
        payload.extend(struct.pack("<Q", counter))
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def numpy_generator(root_seed: int, domain: str, *counters: int) -> Any:
    """Return one private NumPy PCG64 generator from the CAT seed ABI.

    Args:
        root_seed: Unsigned 64-bit experiment seed.
        domain: Stable child stream name.
        counters: Unsigned 64-bit child stream counters.

    Returns:
        A NumPy ``Generator`` with a ``PCG64`` bit generator.

    Assumptions:
        NumPy is installed when a caller needs a NumPy stream.

    Operations:
        Derive one child seed with ``derive_seed`` and construct a private
        generator without touching NumPy module state.

    Use case:
        Workloads use this for deterministic local stochastic draws.
    """

    import numpy as np

    return np.random.Generator(np.random.PCG64(derive_seed(root_seed, domain, *counters)))
