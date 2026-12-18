"""Pure metric calculations shared by training and benchmark reports."""
from __future__ import annotations

from collections.abc import Iterable, Sequence


def token_accuracy(logits, targets) -> tuple[int, int]:
    """Return correct and scored token counts from logits and target IDs.

    Args:
        logits: Tensor shaped ``(..., vocabulary)``.
        targets: Integer tensor shaped like ``logits[..., 0]``.
        The value ``-1`` marks an ignored target.

    Returns:
        A pair containing correct predictions and scored targets.
    """
    if logits.ndim < 2 or targets.shape != logits.shape[:-1]:
        raise ValueError("logits and targets have incompatible shapes")
    mask = targets.ne(-1)
    predictions = logits.argmax(dim=-1)
    return int((predictions.eq(targets) & mask).sum().item()), int(mask.sum().item())


def dense_equivalent_flops(parameter_count: int, tokens: int) -> int:
    """Estimate dense training FLOPs with the common six-parameter-token rule."""
    if not isinstance(parameter_count, int) or parameter_count < 0:
        raise ValueError("parameter_count must be a nonnegative integer")
    if not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a nonnegative integer")
    return 6 * parameter_count * tokens


def linear_execution_flops(
    parameter_sizes: Iterable[int],
    *,
    tokens: int,
    forward: Sequence[bool],
    input_backward: Sequence[bool],
    weight_backward: Sequence[bool],
) -> int:
    """Estimate linear forward and backward FLOPs from explicit execution flags.

    Args:
        parameter_sizes: Number of weight elements for each linear operation.
        tokens: Number of processed tokens.
        forward: Flags for the forward matrix multiply.
        input_backward: Flags for the activation-gradient matrix multiply.
        weight_backward: Flags for the weight-gradient matrix multiply.

    Returns:
        Estimated multiply-add FLOPs for the listed operations.
    """
    sizes = list(parameter_sizes)
    flags = (list(forward), list(input_backward), list(weight_backward))
    if len({len(sizes), *(len(values) for values in flags)}) != 1:
        raise ValueError("parameter sizes and execution flags must have equal length")
    if not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a nonnegative integer")
    if any(not isinstance(size, int) or size < 0 for size in sizes):
        raise ValueError("parameter sizes must be nonnegative integers")
    return 2 * tokens * sum(
        size * sum(int(values[index]) for values in flags)
        for index, size in enumerate(sizes)
    )
