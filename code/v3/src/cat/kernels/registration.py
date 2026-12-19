"""Check explicitly requested operations in the installed CAT dispatcher."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from cat.common import CATSetupError

from .loader import load_extension


def require_registered_ops(required_ops: Iterable[str]) -> None:
    """Fail setup when an explicitly requested dispatcher operation is absent."""

    missing: list[str] = []
    for op_name in tuple(required_ops):
        qualified_name = f"CAT::{op_name}"
        try:
            schema = torch._C._dispatch_find_schema_or_throw(qualified_name, "").schema()
            # CAT operations are scientific native boundaries.  A composite
            # implementation is not evidence that the required CUDA kernel
            # was loaded and must never satisfy setup.
            usable = schema.name == qualified_name and (
                op_name == "lowrank_observe_workspace_sizes"
                or torch._C._dispatch_has_kernel_for_dispatch_key(qualified_name, "CUDA")
            )
        except RuntimeError:
            usable = False
        if not usable:
            missing.append(f"torch.ops.CAT.{op_name}")
    if missing:
        raise CATSetupError(
            "Required CAT dispatcher operations are unavailable: "
            f"missing={missing}"
        )


def load_and_require(binary_path: str | Path, required_ops: Iterable[str]) -> Any:
    """Load one prepared extension and verify its requested operations."""

    extension = load_extension(binary_path)
    require_registered_ops(required_ops)
    return extension


def probe_cuda(device: Any) -> None:
    """Execute the registered CUDA probe on the declared device."""

    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        raise CATSetupError("CAT native preflight requires an explicit CUDA device.")
    if not torch.cuda.is_available():
        raise CATSetupError("CAT native preflight requires an available CUDA device.")
    if torch_device.index is not None:
        device_count = torch.cuda.device_count()
        if torch_device.index < 0 or torch_device.index >= device_count:
            raise CATSetupError(
                f"CAT native preflight CUDA device {torch_device} is outside available devices."
            )
    require_registered_ops(("probe_cuda",))
    try:
        token = torch.zeros(1, dtype=torch.uint8, device=torch_device)
        torch.ops.CAT.probe_cuda(token)
        torch.cuda.synchronize(torch_device)
    except RuntimeError as exc:
        raise CATSetupError(f"CAT native CUDA probe failed on {torch_device}: {exc}") from exc
    if int(token.item()) != 1:
        raise CATSetupError(f"CAT native CUDA probe did not update device token on {torch_device}.")
