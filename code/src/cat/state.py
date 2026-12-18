"""Live federated estimator transfer and exact-message replay boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .estimators.lowrank_diagonal import LowRankDiagonalEstimator
from .estimators.zero import ZeroEstimator


def _estimator(owner: Any) -> Any:
    """Resolve a constructed CAT owner or supported live computational estimator."""
    from .step import CATStep

    estimator = owner._estimator if isinstance(owner, CATStep) else owner
    if not isinstance(estimator, (LowRankDiagonalEstimator, ZeroEstimator)):
        raise TypeError("Live transfer supports LowRankDiagonal and Zero only")
    return estimator


def export_estimator_state(owner: Any) -> Mapping[str, Any]:
    """Return owned CPU fit tensors and integer width/count at a quiescent boundary."""
    estimator = _estimator(owner)
    if isinstance(estimator, ZeroEstimator):
        return {}
    return _copy_live_payload(estimator)


def _copy_live_payload(estimator: Any) -> Mapping[str, Any]:
    """Copy a supported estimator after its caller joins the round boundary."""
    if isinstance(estimator, ZeroEstimator):
        return {}
    return dict(mu=estimator.mu.detach().cpu().clone(),
                D=estimator.D.detach().cpu().clone(),
                U_storage=estimator.U_storage.detach().cpu().clone(),
                factor_width=int(estimator.factor_width.item()),
                observation_count=int(estimator.observation_count_device.item()))


def copy_estimator_state(
    owner: Any,
    state: Mapping[str, Any],
    *,
    expected_warmup_observations: int | None = None,
) -> None:
    """Validate all live fields and phase rules before copying existing destination storage."""
    from .step import CATStep

    estimator = _estimator(owner)
    if not isinstance(state, Mapping):
        return _copy_estimator_state_device(
            owner,
            state,
            expected_warmup_observations=expected_warmup_observations,
        )
    if isinstance(estimator, ZeroEstimator):
        if state:
            raise ValueError("Zero live state must be empty")
        return
    if set(state) != {"mu", "D", "U_storage", "factor_width", "observation_count"}:
        raise ValueError("Live LowRank state requires exactly five computational fields")
    width, count = state["factor_width"], state["observation_count"]
    if type(width) is not int or not 0 <= width <= estimator.r_max:
        raise ValueError("factor_width is outside the destination capacity")
    if type(count) is not int or not 0 <= count <= 2**63 - 1:
        raise ValueError("observation_count must fit a nonnegative int64")
    for name in ("mu", "D", "U_storage"):
        value, target = state[name], getattr(estimator, name)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != torch.float32 or value.shape != target.shape
                or not value.is_contiguous() or not bool(torch.isfinite(value).all())):
            raise ValueError(f"{name} must be finite contiguous CPU FP32 with the destination shape")
    if bool((state["D"] < 0).any()) or bool((state["D"] > estimator.options.psd.d_max).any()):
        raise ValueError("D is outside its configured bounds")
    if bool((state["U_storage"][:, width:] != 0).any()):
        raise ValueError("Inactive factor columns must be exactly zero")
    if expected_warmup_observations is not None:
        if (type(expected_warmup_observations) is not int
                or not 0 <= expected_warmup_observations <= 2**63 - 1):
            raise ValueError("expected_warmup_observations must fit a nonnegative int64")
        expected = expected_warmup_observations
    elif isinstance(owner, CATStep):
        warmup = owner._options.warmup_steps
        if type(warmup) is not int or not 0 <= warmup <= (2**63 - 1) // 4:
            raise ValueError("Configured federated warmup is outside int64 bounds")
        expected = 4 * warmup
    else:
        expected = estimator.runtime.expected_warmup_observations
    regime = estimator.runtime.active_set_regime
    if type(expected) is not int or not 0 <= expected <= 2**63 - 1:
        raise ValueError("Expected warmup observations must fit a nonnegative int64")
    if regime not in {"may_be_partial", "always_all_active"}:
        raise ValueError("Live destination active-set regime is invalid")
    warmup_count = min(count, expected)
    sparse_count = max(count - expected, 0) if regime == "may_be_partial" else 0
    with torch.no_grad():
        for name in ("mu", "D", "U_storage"):
            getattr(estimator, name).copy_(state[name])
        estimator.factor_width.fill_(width)
        estimator.observation_count_device.fill_(count)
        estimator.observation_count = estimator.observation_count_device
        estimator.expected_warmup_observations_device.fill_(expected)
        estimator.observe_i64[0].fill_(warmup_count)
        estimator.observe_i64[1].fill_(sparse_count)
        estimator._refresh_state_token()


def _copy_estimator_state_device(
    owner: Any,
    source: Any,
    *,
    expected_warmup_observations: int | None = None,
) -> None:
    """Copy a live estimator between CUDA owners without a CPU wire round-trip."""
    from .step import CATStep

    estimator = _estimator(owner)
    source_estimator = _estimator(source)
    if isinstance(estimator, ZeroEstimator):
        if not isinstance(source_estimator, ZeroEstimator):
            raise ValueError("Zero live state requires a Zero source")
        return
    if not isinstance(source_estimator, LowRankDiagonalEstimator):
        raise TypeError("Device live transfer requires matching LowRankDiagonal owners")
    if any(
        tensor.device.type != "cuda"
        for tensor in (
            estimator.mu,
            estimator.D,
            estimator.U_storage,
            source_estimator.mu,
            source_estimator.D,
            source_estimator.U_storage,
        )
    ):
        raise ValueError("Device live transfer requires CUDA estimator storage")
    if any(
        destination.shape != source_tensor.shape
        or destination.dtype != source_tensor.dtype
        or destination.device != source_tensor.device
        for destination, source_tensor in (
            (estimator.mu, source_estimator.mu),
            (estimator.D, source_estimator.D),
            (estimator.U_storage, source_estimator.U_storage),
        )
    ):
        raise ValueError("Device live transfer requires matching estimator shapes and dtypes")
    scalar_pairs = (
        (estimator.factor_width, source_estimator.factor_width),
        (estimator.observation_count_device, source_estimator.observation_count_device),
    )
    if any(
        destination.ndim != 0
        or source_tensor.ndim != 0
        or destination.dtype != source_tensor.dtype
        or destination.device != source_tensor.device
        or destination.device.type != "cuda"
        or source_tensor.device.type != "cuda"
        for destination, source_tensor in scalar_pairs
    ):
        raise ValueError("Device live transfer requires matching CUDA estimator scalars")
    if not bool(torch.isfinite(source_estimator.mu).all().to(device="cpu")):
        raise ValueError("Source mu must be finite")
    if not bool(torch.isfinite(source_estimator.D).all().to(device="cpu")):
        raise ValueError("Source D must be finite")
    if not bool(torch.isfinite(source_estimator.U_storage).all().to(device="cpu")):
        raise ValueError("Source U_storage must be finite")
    if not bool(((source_estimator.D >= 0) & (source_estimator.D <= source_estimator.options.psd.d_max)).all().to(device="cpu")):
        raise ValueError("Source D is outside its configured bounds")
    source_count_valid = bool((source_estimator.observation_count_device >= 0).to(device="cpu"))
    if not source_count_valid:
        raise ValueError("Source observation_count must be nonnegative")
    if bool((source_estimator.fatal_selector_status != 0).to(device="cpu")):
        raise ValueError("Source selector status is fatal")
    if bool((source_estimator.fatal_estimator_status != 0).to(device="cpu")):
        raise ValueError("Source estimator status is fatal")
    source_columns = source_estimator._state_column_indices
    torch.ge(source_estimator.factor_width, 0, out=source_estimator._state_width_valid)
    torch.logical_and(
        source_estimator._state_width_valid,
        source_estimator.factor_width <= source_estimator.r_max,
        out=source_estimator._state_width_valid,
    )
    source_width_valid = bool(source_estimator._state_width_valid.to(device="cpu"))
    if not source_width_valid:
        raise ValueError("Source factor_width is outside its capacity")
    torch.eq(
        source_estimator.U_storage,
        0,
        out=source_estimator._state_validation_mask,
    )
    torch.lt(
        source_columns,
        source_estimator.factor_width,
        out=source_estimator._state_active_columns,
    )
    torch.logical_or(
        source_estimator._state_validation_mask,
        source_estimator._state_active_columns.unsqueeze(0),
        out=source_estimator._state_validation_mask,
    )
    source_suffix_zero = bool(
        source_estimator._state_validation_mask.all().to(device="cpu")
    )
    if not source_suffix_zero:
        raise ValueError("Source inactive factor columns must be exactly zero")
    if expected_warmup_observations is not None:
        if (type(expected_warmup_observations) is not int
                or not 0 <= expected_warmup_observations <= 2**63 - 1):
            raise ValueError("expected_warmup_observations must fit a nonnegative int64")
        expected = expected_warmup_observations
    elif isinstance(owner, CATStep):
        warmup = owner._options.warmup_steps
        if not 0 <= warmup <= (2**63 - 1) // 4:
            raise ValueError("Configured federated warmup is outside int64 bounds")
        expected = 4 * warmup
    else:
        expected = estimator.runtime.expected_warmup_observations
    regime = estimator.runtime.active_set_regime
    if regime not in {"may_be_partial", "always_all_active"}:
        raise ValueError("Live destination active-set regime is invalid")
    with torch.no_grad():
        estimator.mu.copy_(source_estimator.mu)
        estimator.D.copy_(source_estimator.D)
        estimator.U_storage.copy_(source_estimator.U_storage)
        estimator.factor_width.copy_(source_estimator.factor_width)
        estimator.observation_count_device.copy_(source_estimator.observation_count_device)
        estimator.observation_count = estimator.observation_count_device
        estimator.expected_warmup_observations_device.fill_(expected)
        torch.minimum(
            estimator.observation_count_device,
            estimator.expected_warmup_observations_device,
            out=estimator.observe_i64[0],
        )
        if regime == "may_be_partial":
            torch.sub(
                estimator.observation_count_device,
                estimator.expected_warmup_observations_device,
                out=estimator.observe_i64[1],
            )
            estimator.observe_i64[1].clamp_min_(0)
        else:
            estimator.observe_i64[1].zero_()
        estimator._refresh_state_token()


def _replay_exact_updates(
    step: Any,
    messages: Any,
    *,
    recorder: Any = None,
    synchronization_stream: Any = None,
    defer_synchronization: bool = False,
    return_result: bool = True,
    selection_seed_prefix: tuple[int, ...] = (),
    selection_warmup_from_local_step: bool = False,
) -> Mapping[str, Any] | None:
    """Validate a complete bounded replay batch before invoking its owner's shared body."""
    from .step import CATStep

    if not isinstance(step, CATStep):
        raise TypeError("Replay requires a constructed CATStep")
    _estimator(step)
    options = step._options.optimizer
    if (options is None or options.rule != "sgd" or options.momentum not in (None, 0)
            or options.weight_decay != 0 or options.grad_clip_norm != 0):
        raise ValueError("Replay requires SGD without momentum, decay or clipping")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or len(messages) > 32:
        raise ValueError("Replay requires at most 32 plain exact-message records")
    if step._host_failed_step >= 0:
        raise RuntimeError("Replay rejects a synchronously failed CAT owner")
    if recorder is not None and recorder is not step._recorder:
        raise ValueError("Replay recorder must be the setup-owned recorder")
    if type(defer_synchronization) is not bool:
        raise TypeError("defer_synchronization must be a bool")
    if defer_synchronization and return_result:
        raise ValueError("deferred replay cannot return a result")
    if (
        not isinstance(selection_seed_prefix, tuple)
        or len(selection_seed_prefix) > 1
        or any(type(value) is not int or value < 0 for value in selection_seed_prefix)
    ):
        raise ValueError("selection_seed_prefix must contain at most one non-negative integer")
    if type(selection_warmup_from_local_step) is not bool:
        raise TypeError("selection_warmup_from_local_step must be a bool")
    setup_owned_messages = recorder is not None and recorder is step._recorder
    replay_wire_authorised = bool(
        getattr(step, "_federated_replay_wire_indices", False)
    )
    prevalidated_captures = bool(
        getattr(step, "_federated_replay_captures_validated", False)
    )
    if prevalidated_captures and not replay_wire_authorised:
        raise ValueError(
            "prevalidated replay requires federated wire authorisation"
        )
    trainable = step._geometry.trainable_indices
    forced = step._geometry.forced_indices
    for offset, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"local_step", "active_indices", "exact_values"}:
            raise ValueError("Replay message requires local_step, active_indices and exact_values")
        ordinal = message["local_step"]
        if type(ordinal) is not int or ordinal != step._next_submitted_step + offset:
            raise ValueError("Replay local_step must match the next strict ordinal")
        indices, values = message["active_indices"], message["exact_values"]
        message_device = step._geometry.active_indices.device
        wire_indices = (
            (setup_owned_messages or replay_wire_authorised)
            and isinstance(indices, torch.Tensor)
            and indices.dtype == torch.uint32
        )
        if (not isinstance(indices, torch.Tensor) or
                indices.device.type != "cpu" and indices.device != message_device
                or indices.dtype not in (torch.int64, torch.uint32) or
                (indices.dtype == torch.uint32
                 and not (setup_owned_messages or replay_wire_authorised)) or
                indices.ndim != 1 or not indices.is_contiguous()
                or not 0 < indices.numel() <= step._geometry.total_coordinates):
            raise ValueError(
                "Replay active_indices must be a nonempty contiguous CPU or owner-device "
                "int64 vector, or setup-owned CUDA uint32 wire indices"
            )
        invalid_values = (
            not isinstance(values, torch.Tensor)
            or values.device != indices.device
            or values.dtype != torch.float32
            or values.shape != indices.shape
            or not values.is_contiguous()
        )
        if invalid_values:
            raise ValueError("Replay exact_values must be finite CPU or owner-device FP32 with matching shape")
        if setup_owned_messages or prevalidated_captures:
            canonical = True
        else:
            if not bool(torch.isfinite(values).all()):
                raise ValueError("Replay exact_values must be finite CPU or owner-device FP32 with matching shape")
            if indices.device.type == "cpu":
                coordinates = indices.tolist()
                canonical = (
                    not any(left >= right for left, right in zip(coordinates, coordinates[1:]))
                    and all(index in trainable for index in coordinates)
                    and set(forced).issubset(coordinates)
                )
            else:
                trainable_device = step._selector.trainable_indices_tensor
                forced_device = step._selector.forced_indices_tensor
                index_values = indices.to(dtype=trainable_device.dtype)
                full_domain = index_values.shape == trainable_device.shape and torch.equal(index_values, trainable_device)
                trainable_positions = torch.searchsorted(trainable_device, index_values)
                trainable_in_domain = trainable_positions < trainable_device.numel()
                safe_trainable_positions = trainable_positions.clamp_max(trainable_device.numel() - 1)
                trainable_membership = trainable_in_domain & (
                    trainable_device.index_select(0, safe_trainable_positions) == index_values
                )
                if forced_device.numel() > 0:
                    forced_positions = torch.searchsorted(index_values, forced_device)
                    forced_in_domain = forced_positions < index_values.numel()
                    safe_forced_positions = forced_positions.clamp_max(index_values.numel() - 1)
                    forced_membership = forced_in_domain & (
                        index_values.index_select(0, safe_forced_positions) == forced_device
                    )
                else:
                    forced_membership = torch.ones((), dtype=torch.bool, device=indices.device)
                canonical = full_domain or (
                    bool(torch.all(index_values[1:] > index_values[:-1]).item())
                    and bool(trainable_membership.all().item())
                    and bool(forced_membership.all().item())
                )
        if not canonical:
            raise ValueError("Replay active_indices must be canonical and include forced coordinates")
    return step._replay_exact_updates(
        messages,
        synchronization_stream=synchronization_stream,
        defer_synchronization=defer_synchronization,
        return_result=return_result,
        selection_seed_prefix=selection_seed_prefix,
        selection_warmup_from_local_step=selection_warmup_from_local_step,
    )


def replay_exact_updates(
    step: Any,
    messages: Any,
    *,
    recorder: Any = None,
    synchronization_stream: Any = None,
    defer_synchronization: bool = False,
    return_result: bool = True,
    selection_seed_prefix: tuple[int, ...] = (),
    selection_warmup_from_local_step: bool = False,
) -> Mapping[str, Any] | None:
    """Replay validated exact observations through the fixed public boundary."""

    return _replay_exact_updates(
        step,
        messages,
        recorder=recorder,
        synchronization_stream=synchronization_stream,
        defer_synchronization=defer_synchronization,
        return_result=return_result,
        selection_seed_prefix=selection_seed_prefix,
        selection_warmup_from_local_step=selection_warmup_from_local_step,
    )
