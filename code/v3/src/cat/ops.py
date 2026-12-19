"""Public forwarding boundary for registered CAT operators."""

from __future__ import annotations

import torch


def __getattr__(name: str):
    """Resolve one registered CAT operator without duplicating the native table."""

    return getattr(torch.ops.CAT, name)
