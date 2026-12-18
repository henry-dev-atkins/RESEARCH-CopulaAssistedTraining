"""CIFAR-10 ResNet-18, distillation, and loss-sampling workloads."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
import os
import pickle
import tomllib
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np

from cat.common import CATConfigurationError, derive_seed
from cat.flops import (
    FLOP_SECTION_IDS,
    PartialStepFlops,
    batchnorm2d_affine_gradient_flops,
    batchnorm2d_forward_flops,
    batchnorm2d_input_adjoint_flops,
    build_partial_step_flops,
    build_step_flops,
    checked_int64,
    conv2d_forward_flops,
    conv2d_selected_output_channel_gradient_flops,
    cross_entropy_forward_flops,
    cross_entropy_logit_backward_flops,
    exact_value_packing_flops,
    global_average_pool2d_flops,
    kd_kl_loss_flops,
    linear_forward_flops,
    lowrank_conditional_query_flops,
    lowrank_observation_projection_flops,
    require_lowrank_flop_facts,
    LowRankFlopFactError,
    optimiser_section_flops,
    realised_conditional_variance_scale_coordinates,
    relu_forward_flops,
    residual_add_flops,
    sample_weight_loss_flops,
    selected_linear_row_gradient_flops,
)
from cat.index_domain import compact_domain, domains_partition
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels import require_registered_ops
from cat.selectors.base import resolve_coordinate_budget
from ..config import ALLOWED_CONDITIONS
from ..outputs import (
    ExistingResultError,
    os_path,
    path_is_file,
    load_ordinary_status,
    read_snapshot_index,
    sha256_file,
)
from . import (
    _empty_update_result,
    _StepResult,
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    epoch_checkpoint_schedule,
    vision_planned_steps,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from ._reference import (
    _CATUnit,
    _ParameterEntry,
    _Geometry,
    ReferenceOptimiser,
    _model_applier_provenance,
    _model_reference_provenance,
    _sgd_geometry_provenance,
    apply_native_full_control,
    _baseline_geometry as _reference_baseline_geometry,
    build_native_full_control_state,
    build_public_cat_step,
    dense_exact_gradients,
    explicit_parameter_group_membership,
    planned_steps,
    resolve_ordinary_event_capacity,
    require_cuda_config,
    seed_process,
    seed_process as _seed_process,
)
from ._subset import subset_indices


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_RESNET18_NATURAL_CAT_ROUTE_ID = (
    "static_support/cifar10_resnet18/resnet_natural_component/gradient/cpp_kernel"
)
CIFAR10_RESNET18_PARAMETER_COUNT = 11_173_962
CIFAR10_RESIDUAL_PARAMETER_UNIT_ORDINALS = {
    "residual_block:stage1:0": 0,
    "residual_block:stage1:1": 1,
    "residual_block:stage2:1": 2,
    "residual_block:stage3:1": 3,
    "residual_block:stage4:1": 4,
}
_RESIDUAL_PARAMETER_UNIT_ORDINALS = CIFAR10_RESIDUAL_PARAMETER_UNIT_ORDINALS


def _require_cifar_extension_native_ops(
    *,
    extension: str,
    cat_enabled: bool,
    baseline_cpp: bool,
) -> None:
    """Load and validate native operations required by the selected route."""

    if not (cat_enabled or baseline_cpp or extension == "loss_sampling"):
        return
    ensure_lowrank_extension_loaded()


def _cifar_active_coordinates(coordinate_count: int, selection: Any | None, runtime: Any | None, step: int) -> int | None:
    """Return realised active coordinates from available selector diagnostics."""

    diagnostics = getattr(selection, "diagnostics", None)
    del runtime, step
    if diagnostics is None:
        return None
    active_count = getattr(diagnostics, "active_count_device", None)
    if type(active_count) is int:
        return int(active_count)
    return None


def _cifar_dormant_semantics(dormant_coordinates: int, runtime: Any | None, estimate: Any | None) -> str | None:
    """Return realised dormant value semantics for optimiser FLOP accounting."""

    if int(dormant_coordinates) == 0:
        return "none"
    semantics = getattr(estimate, "semantics", None)
    if semantics in {"estimated", "logical_zero"}:
        return str(semantics)
    del runtime
    return None


def _cifar_optimiser_facts(
        config: Any,
        *,
        active_coordinates: int,
        dormant_coordinates: int,
        dormant_semantics: str,
        flop_facts: Mapping[str, Any] | None = None,
        ) -> dict[str, int | str]:
    """Return config-owned optimiser branch facts for one CIFAR step."""

    update_rule = str(config.training.update_rule)
    weight_decay = float(config.training.weight_decay)
    decay_scope = str(config.optimizer.weight_decay_scope)
    grad_clip_norm = float(config.training.grad_clip_norm)
    grad_clip_scope = str(config.optimizer.grad_clip_scope)
    clip_enabled = grad_clip_norm > 0.0
    clip_dormant = dormant_coordinates if clip_enabled and grad_clip_scope == "exact_plus_estimated_stream" else 0
    clip_active = active_coordinates if clip_enabled else 0
    requires_realised = weight_decay > 0.0 or (
        clip_enabled and grad_clip_scope == "exact_plus_estimated_stream" and dormant_coordinates > 0
    )
    if requires_realised and flop_facts is None:
        raise RuntimeError("CIFAR optimiser FLOPs require completed-operation facts")
    coupled_active = int(flop_facts["coupled_active_coordinates"]) if requires_realised else 0
    coupled_dormant = int(flop_facts["coupled_dormant_coordinates"]) if requires_realised else 0
    decoupled = int(flop_facts["decoupled_coordinates"]) if requires_realised else 0
    zero_dormant = max(clip_dormant - coupled_dormant, 0) if dormant_semantics == "logical_zero" else 0
    materialised = clip_active + clip_dormant - zero_dormant
    variance_scaled = clip_dormant if update_rule == "conditional_adam" and dormant_semantics == "estimated" else 0
    return {
        "active_coordinates": active_coordinates,
        "dormant_coordinates": dormant_coordinates,
        "dormant_semantics": dormant_semantics,
        "update_rule": update_rule,
        "adam_group_count": (
            2 if decay_scope == "declared_parameter_group" else 1
        ) if update_rule in {"adamw", "conditional_adam"} else 0,
        "coupled_decay_active_coordinates": coupled_active,
        "coupled_decay_dormant_coordinates": coupled_dormant,
        "decoupled_decay_coordinates": decoupled,
        "decoupled_decay_group_count": 1 if decoupled else 0,
        "logical_norm_coordinates": clip_active + clip_dormant,
        "materialised_norm_value_coordinates": materialised,
        "zero_dormant_no_decay_coordinates": zero_dormant,
        "value_scale_coordinates": materialised,
        "conditional_variance_scale_coordinates": variance_scaled,
    }


def _cifar_rank(config: Any) -> int:
    """Return the configured LowRankDiagonal rank for FLOP ledgers."""

    cat_config = getattr(config, "cat", None)
    if cat_config is None:
        return 0
    estimator = getattr(cat_config, "estimator", {})
    if not isinstance(estimator, Mapping):
        raise CATConfigurationError("CAT estimator configuration must be a table.")
    if estimator.get("name") != "lowrank_diagonal":
        return 0
    lowrank = estimator.get("lowrank", {})
    if not isinstance(lowrank, Mapping):
        raise CATConfigurationError("LowRankDiagonal estimator configuration must be a table.")
    if "r_max" not in lowrank:
        raise CATConfigurationError("LowRankDiagonal estimator configuration requires r_max.")
    return int(lowrank["r_max"])


def _cifar_estimator_sections(
        config: Any,
        coordinate_count: int,
        active_coordinates: int,
        runtime: Any | None,
        observe_facts: Mapping[str, int | None],
        query_facts: Mapping[str, int | float | None] | None = None,
        ) -> tuple[int, int]:
    """Return estimate and observation FLOPs for a realised CIFAR CAT step."""

    estimator_state = getattr(runtime, "estimator", None)
    if estimator_state is None:
        estimator_state = getattr(runtime, "_estimator", None)
    estimator_options = getattr(estimator_state, "options", None)
    psd_options = getattr(estimator_options, "psd", None)
    configured_estimator = getattr(getattr(config, "cat", None), "estimator", None)
    if runtime is None:
        if isinstance(configured_estimator, Mapping):
            estimator_name = configured_estimator.get("name", "zero")
        else:
            estimator_name = getattr(configured_estimator, "name", "zero")
        if isinstance(configured_estimator, Mapping):
            psd_options = configured_estimator.get("psd")
    else:
        estimator_name = getattr(estimator_options, "name", None)
        if estimator_name is None:
            raise CATConfigurationError("CIFAR FLOP accounting requires the runtime estimator name.")
    estimator = str(estimator_name)
    if estimator != "lowrank_diagonal":
        return 0, 0
    dormant = max(int(coordinate_count) - int(active_coordinates), 0)
    rank = _cifar_rank(config)
    require_lowrank_flop_facts(active=active_coordinates, dormant=dormant, rank=rank,
                               observe=observe_facts, query=query_facts)
    estimator_runtime = getattr(estimator_state, "runtime", None)
    state_settings = getattr(estimator_state, "settings", {})
    lowrank_options = getattr(estimator_state, "options", None)
    lowrank_options = getattr(lowrank_options, "lowrank", None)
    def runtime_flag(name: str) -> bool:
        """Return the runtime flag result for the supplied inputs."""
        if runtime is None and isinstance(configured_estimator, Mapping):
            lowrank_settings = configured_estimator.get("lowrank", {})
            if isinstance(lowrank_settings, Mapping) and name in lowrank_settings:
                return bool(lowrank_settings[name])
            return False
        if hasattr(estimator_runtime, name):
            return bool(getattr(estimator_runtime, name))
        if isinstance(state_settings, Mapping) and name in state_settings:
            return bool(state_settings[name])
        return False

    def projection_ridge_enabled() -> bool:
        """Return the projection ridge enabled result for the supplied inputs."""
        if lowrank_options is not None:
            return float(getattr(lowrank_options, "projection_ridge", 1.0e-6)) != 0.0
        if isinstance(state_settings, Mapping) and "projection_ridge" in state_settings:
            return float(state_settings["projection_ridge"]) != 0.0
        return True

    projection_count = observe_facts["projection_count"]
    rank_truncation_step_count = observe_facts["rank_truncation_step_count"]
    return (
        lowrank_conditional_query_flops(
            active=active_coordinates,
            dormant=dormant,
            rank=rank,
            request_mean=True,
            request_conditional_variance=(
                dormant > 0
                and (
                    bool(getattr(estimator_runtime, "write_conditional_variance", False))
                    or runtime_flag("write_conditional_variance")
                    or str(config.training.update_rule) == "conditional_adam"
                )
            ),
            request_conditional_trace=runtime_flag("write_conditional_trace"),
            request_unconditional_norm=runtime_flag("write_unconditional_variance"),
            request_unconditional_trace=runtime_flag("write_unconditional_trace"),
            request_gain=runtime_flag("write_rb_gain"),
            projection_ridge=projection_ridge_enabled(),
            rescue_count=int((query_facts or {}).get("rescue_count", 0) or 0),
            eigen_floor_rescue_count=int((query_facts or {}).get("eigen_floor_rescue_count", 0) or 0),
            jitter_retry_count=int((query_facts or {}).get("jitter_retry_count", 0) or 0),
            rescue_arithmetic_flops=(query_facts or {}).get("rescue_arithmetic_flops"),
            psd_jitter_used_last=(query_facts or {}).get("psd_jitter_used_last"),
            jitter_initial=getattr(psd_options, "jitter_initial", None),
            jitter_multiplier=getattr(psd_options, "jitter_multiplier", None),
            jitter_max=getattr(psd_options, "jitter_max", None),
            active_diagonal_clamp_count=int((query_facts or {}).get("active_diagonal_clamp_count", 0) or 0),
            conditional_variance_roundoff_clamp_count=int(
                (query_facts or {}).get("conditional_variance_roundoff_clamp_count", 0) or 0
            ),
        ),
            lowrank_observation_projection_flops(
                active=active_coordinates,
                dimension=int(coordinate_count),
            rank=rank,
            retained_rank=observe_facts["retained_rank"],
            projection_count=int(projection_count),
            rank_truncation_step_count=int(rank_truncation_step_count),
            diagonal_projection_counts=observe_facts.get("diagonal_projection_counts"),
        ),
    )


def _cifar_lre_observe_facts(
        *,
        estimate: Any | None,
        selection: Any | None,
        ) -> dict[str, int | None]:
    """Return realised LowRankDiagonal observe facts from estimate or diagnostics."""

    facts: dict[str, int | None] = {
        "retained_rank": None,
        "signed_core_input_width": None,
        "projection_count": None,
        "rank_truncation_step_count": None,
        "diagonal_projection_counts": None,
    }
    diagnostics = getattr(selection, "diagnostics", None)
    for source in (estimate, diagnostics):
        if source is None:
            continue
        payload = getattr(source, "lre_observe_facts", None)
        if payload is None:
            payload = getattr(source, "lowrank_observe_facts", None)
        for name in tuple(facts):
            value = payload.get(name) if isinstance(payload, Mapping) else getattr(source, name, None)
            if value is None:
                continue
            if name == "diagonal_projection_counts":
                if not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value):
                    raise LowRankFlopFactError("LRE diagonal projection counts must be host integers.")
                facts[name] = tuple(value)
                continue
            if type(value) is not int:
                raise LowRankFlopFactError("LRE observe FLOP facts must be realised host integers.")
            facts[name] = value
    return facts


def _cifar_lre_query_facts(
        *,
        estimate: Any | None,
        selection: Any | None,
        ) -> dict[str, int | float | None]:
    """Return realised LowRankDiagonal query rescue facts."""

    facts: dict[str, int | float | None] = {
        "rescue_count": None,
        "eigen_floor_rescue_count": None,
        "jitter_retry_count": None,
        "rescue_arithmetic_flops": None,
        "active_diagonal_clamp_count": None,
        "conditional_variance_roundoff_clamp_count": None,
        "psd_jitter_used_last": None,
        "psd_eigen_floor_last": None,
    }
    diagnostics = getattr(selection, "diagnostics", None)
    for source in (estimate, diagnostics):
        if source is None:
            continue
        payload = getattr(source, "lre_query_facts", None)
        if payload is None:
            payload = getattr(source, "lowrank_query_facts", None)
        if isinstance(payload, Mapping):
            for name in tuple(facts):
                if payload.get(name) is not None:
                    facts[name] = payload[name]
    return facts


def _cifar_resnet18_forward_flops(batch: int) -> int:
    """Return direct forward FLOPs for the fixed CIFAR ResNet-18 graph."""

    return _cifar_resnet_forward_flops(batch, (2, 2, 2, 2))


def _cifar_parameter_closure_forward_flops(
        batch: int,
        selected_unit_ids: Sequence[str],
        ) -> int:
    """Count the executed CIFAR forward graph for residual parameter closure."""

    identity_blocks = {
        "residual_block:stage1:0": (64, 32),
        "residual_block:stage1:1": (64, 32),
        "residual_block:stage2:1": (128, 16),
        "residual_block:stage3:1": (256, 8),
        "residual_block:stage4:1": (512, 4),
    }
    selected = tuple(str(unit_id) for unit_id in selected_unit_ids)
    if len(selected) != len(set(selected)):
        raise CATConfigurationError(
            "CIFAR parameter closure selected duplicate residual units."
        )
    unknown = sorted(set(selected).difference(identity_blocks))
    if unknown:
        raise CATConfigurationError(
            "CIFAR parameter closure selected unknown residual units: "
            f"{unknown!r}."
        )
    identity_cost = {
        unit_id: (
            2 * conv2d_forward_flops(
                batch=batch,
                input_channels=channels,
                output_channels=channels,
                output_height=side,
                output_width=side,
                kernel_height=3,
                kernel_width=3,
                bias=False,
            )
            + 2 * batchnorm2d_forward_flops(
                batch=batch, channels=channels, height=side, width=side, affine=True
            )
            + 2 * relu_forward_flops(batch * channels * side * side)
            + residual_add_flops(batch * channels * side * side)
        )
        for unit_id, (channels, side) in identity_blocks.items()
    }
    return checked_int64(
        _cifar_resnet18_forward_flops(batch)
        - sum(identity_cost.values())
        + sum(identity_cost[unit_id] for unit_id in selected),
        "cifar_parameter_closure_forward",
    )


def _cifar_resnet34_forward_flops(batch: int) -> int:
    """Return direct forward FLOPs for the fixed CIFAR ResNet-34 teacher graph."""

    return _cifar_resnet_forward_flops(batch, (3, 4, 6, 3))


def _cifar_resnet_forward_flops(batch: int, block_counts: Sequence[int]) -> int:
    """Return direct forward FLOPs for one CIFAR ResNet block-count plan."""

    total = conv2d_forward_flops(
        batch=batch,
        input_channels=3,
        output_channels=64,
        output_height=32,
        output_width=32,
        kernel_height=3,
        kernel_width=3,
        bias=False,
    )
    total += batchnorm2d_forward_flops(batch=batch, channels=64, height=32, width=32, affine=True)
    total += relu_forward_flops(batch * 64 * 32 * 32)
    stage_specs = (
        (64, 64, 32, 1, int(block_counts[0])),
        (64, 128, 16, 2, int(block_counts[1])),
        (128, 256, 8, 2, int(block_counts[2])),
        (256, 512, 4, 2, int(block_counts[3])),
    )
    shapes: list[tuple[int, int, int, int]] = []
    for input_channels, output_channels, side, first_stride, count in stage_specs:
        shapes.append((input_channels, output_channels, side, first_stride))
        shapes.extend((output_channels, output_channels, side, 1) for _ in range(count - 1))
    for input_channels, output_channels, side, stride in shapes:
        total += conv2d_forward_flops(
            batch=batch,
            input_channels=input_channels,
            output_channels=output_channels,
            output_height=side,
            output_width=side,
            kernel_height=3,
            kernel_width=3,
            bias=False,
        )
        total += batchnorm2d_forward_flops(
            batch=batch,
            channels=output_channels,
            height=side,
            width=side,
            affine=True,
        )
        total += relu_forward_flops(batch * output_channels * side * side)
        total += conv2d_forward_flops(
            batch=batch,
            input_channels=output_channels,
            output_channels=output_channels,
            output_height=side,
            output_width=side,
            kernel_height=3,
            kernel_width=3,
            bias=False,
        )
        total += batchnorm2d_forward_flops(
            batch=batch,
            channels=output_channels,
            height=side,
            width=side,
            affine=True,
        )
        if stride == 2:
            total += conv2d_forward_flops(
                batch=batch,
                input_channels=input_channels,
                output_channels=output_channels,
                output_height=side,
                output_width=side,
                kernel_height=1,
                kernel_width=1,
                bias=False,
            )
            total += batchnorm2d_forward_flops(
                batch=batch,
                channels=output_channels,
                height=side,
                width=side,
                affine=True,
            )
        total += residual_add_flops(batch * output_channels * side * side)
        total += relu_forward_flops(batch * output_channels * side * side)
    total += global_average_pool2d_flops(batch=batch, channels=512, height=4, width=4)
    total += linear_forward_flops(batch, 512, 10, bias=True)
    return total


def _cifar_block_gradient_flops(
        *,
        batch: int,
        input_channels: int,
        output_channels: int,
        side: int,
        stride: int,
        saved_statistics: bool = False,
        ) -> int:
    """Return selected-gradient FLOPs for one complete CIFAR residual block."""

    total = conv2d_selected_output_channel_gradient_flops(
        batch=batch,
        input_channels=input_channels,
        height=side,
        width=side,
        kernel_height=3,
        kernel_width=3,
        active_channels=output_channels,
        bias=False,
    )
    total += batchnorm2d_affine_gradient_flops(
        batch=batch,
        channels=output_channels,
        height=side,
        width=side,
    )
    total += conv2d_selected_output_channel_gradient_flops(
        batch=batch,
        input_channels=output_channels,
        height=side,
        width=side,
        kernel_height=3,
        kernel_width=3,
        active_channels=output_channels,
        bias=False,
    )
    total += batchnorm2d_affine_gradient_flops(
        batch=batch,
        channels=output_channels,
        height=side,
        width=side,
    )
    if stride == 2:
        total += conv2d_selected_output_channel_gradient_flops(
            batch=batch,
            input_channels=input_channels,
            height=side,
            width=side,
            kernel_height=1,
            kernel_width=1,
            active_channels=output_channels,
            bias=False,
        )
        total += batchnorm2d_affine_gradient_flops(
            batch=batch,
            channels=output_channels,
            height=side,
            width=side,
        )
    if saved_statistics:
        total += 2 * batch * output_channels * side * side * (3 if stride == 2 else 2)
    return total


def _cifar_residual_block_adjoint_flops(
        *, batch: int, input_channels: int, output_channels: int, side: int,
        ) -> int:
    """Count one complete identity residual-block backward composition."""
    spatial = batch * output_channels * side * side
    total = _cifar_block_gradient_flops(
        batch=batch, input_channels=input_channels, output_channels=output_channels,
        side=side, stride=1,
    )
    total += 2 * spatial * output_channels * 9
    total += batchnorm2d_input_adjoint_flops(
        batch=batch, channels=output_channels, height=side, width=side,
    )
    total += 2 * spatial * input_channels * 9
    total += batchnorm2d_input_adjoint_flops(
        batch=batch, channels=output_channels, height=side, width=side,
    )
    total += residual_add_flops(spatial)
    return checked_int64(total, "cifar_parameter_closure_adjoint")


def _cifar_selected_gradient_flops(
        unit_ids: Sequence[str],
        selection: Any | None,
        runtime: Any | None,
        *,
        step: int,
        batch: int,
        block_counts: Sequence[int] = (2, 2, 2, 2),
        saved_statistics: bool = False,
        ) -> int:
    """Return direct selected-unit gradient FLOPs for one CIFAR step."""

    if not unit_ids:
        total = selected_linear_row_gradient_flops(
            batch=batch,
            input_width=512,
            active_rows=10,
            bias=True,
        )
        stage_specs = (
            (64, 64, 32, 1, int(block_counts[0])),
            (64, 128, 16, 2, int(block_counts[1])),
            (128, 256, 8, 2, int(block_counts[2])),
            (256, 512, 4, 2, int(block_counts[3])),
        )
        specs: list[tuple[int, int, int, int]] = []
        for input_channels, output_channels, side, stride, count in stage_specs:
            specs.append((input_channels, output_channels, side, stride))
            specs.extend((output_channels, output_channels, side, 1) for _ in range(count - 1))
        for spec in specs:
            total += _cifar_block_gradient_flops(
                batch=batch,
                input_channels=spec[0],
                output_channels=spec[1],
                side=spec[2],
                stride=spec[3],
                saved_statistics=saved_statistics,
            )
        return total
    del runtime, step
    if selection is None:
        selected_ids = tuple(unit_ids)
    else:
        selected_ids_value = getattr(selection.diagnostics, "selected_unit_ids", None)
        if selected_ids_value is None:
            raise CATConfigurationError("CIFAR FLOP accounting requires selected unit IDs.")
        selected_ids = tuple(selected_ids_value or ())
    if len(selected_ids) != len(set(selected_ids)):
        raise CATConfigurationError("CIFAR FLOP accounting received duplicate selected units.")
    total = 0
    for unit_id in selected_ids:
        parts = str(unit_id).split(":")
        if len(parts) == 3 and parts[0] == "basic_block" and parts[1].startswith("stage"):
            try:
                stage = int(parts[1].removeprefix("stage"))
                block = int(parts[2])
            except ValueError as error:
                raise CATConfigurationError(
                    f"malformed CIFAR block unit {unit_id!r}."
                ) from error
            specs = {
                (1, 0): (64, 64, 32, 1),
                (1, 1): (64, 64, 32, 1),
                (2, 0): (64, 128, 16, 2),
                (2, 1): (128, 128, 16, 1),
                (3, 0): (128, 256, 8, 2),
                (3, 1): (256, 256, 8, 1),
                (4, 0): (256, 512, 4, 2),
                (4, 1): (512, 512, 4, 1),
            }
            try:
                input_channels, output_channels, side, stride = specs[(stage, block)]
            except KeyError as error:
                raise CATConfigurationError(
                    f"unknown CIFAR block unit {unit_id!r}."
                ) from error
            total += _cifar_block_gradient_flops(
                batch=batch,
                input_channels=input_channels,
                output_channels=output_channels,
                side=side,
                stride=stride,
                saved_statistics=saved_statistics,
            )
        elif len(parts) == 2 and parts[0] == "linear_row":
            try:
                classifier_row = int(parts[1])
            except ValueError as error:
                raise CATConfigurationError(
                    f"invalid CIFAR classifier row {unit_id!r}."
                ) from error
            if not 0 <= classifier_row < 10:
                raise CATConfigurationError(
                    f"invalid CIFAR classifier row {unit_id!r}."
                )
            total += selected_linear_row_gradient_flops(
                batch=batch,
                input_width=512,
                active_rows=1,
                bias=True,
            )
        elif len(parts) == 3 and parts[0] == "residual_block" and parts[1].startswith("stage"):
            try:
                stage = int(parts[1].removeprefix("stage"))
                block = int(parts[2])
            except ValueError as error:
                raise CATConfigurationError(
                    f"malformed CIFAR residual unit {unit_id!r}."
                ) from error
            specs = {
                (1, 0): (64, 64, 32, 1),
                (1, 1): (64, 64, 32, 1),
                (2, 1): (128, 128, 16, 1),
                (3, 1): (256, 256, 8, 1),
                (4, 1): (512, 512, 4, 1),
            }
            try:
                input_channels, output_channels, side, stride = specs[(stage, block)]
            except KeyError as error:
                raise CATConfigurationError(
                    f"unknown CIFAR residual unit {unit_id!r}."
                ) from error
            total += _cifar_block_gradient_flops(
                batch=batch,
                input_channels=input_channels,
                output_channels=output_channels,
                side=side,
                stride=stride,
            )
        else:
            raise CATConfigurationError(f"Unsupported CIFAR selected unit for FLOPs: {unit_id!r}.")
    return total


def _cifar_fixed_graph_adjoint_flops(batch: int, block_counts: Sequence[int]) -> int:
    """Count fixed graph adjoints, excluding BatchNorm and the image input."""
    total = batch * 64 * 32 * 32
    for stage, (cin, cout, side) in enumerate(
            ((64, 64, 32), (64, 128, 16), (128, 256, 8), (256, 512, 4))):
        for block in range(int(block_counts[stage])):
            first_input = cin if block == 0 else cout
            spatial = batch * cout * side * side
            total += 2 * spatial
            total += 2 * spatial * first_input * 9
            total += 2 * spatial * cout * 9
            if stage and block == 0:
                total += 2 * spatial * first_input
                total += batch * cin * side * side * 4
            else:
                total += spatial
    return checked_int64(total, "cifar_fixed_graph_adjoint")


def _cifar_fixed_graph_batchnorm_input_adjoint_flops(
        batch: int, block_counts: Sequence[int]
        ) -> int:
    """Count BatchNorm input adjoints executed by one fixed CIFAR graph."""

    total = batchnorm2d_input_adjoint_flops(batch=batch, channels=64, height=32, width=32)
    for stage, (cin, cout, side) in enumerate(
            ((64, 64, 32), (64, 128, 16), (128, 256, 8), (256, 512, 4))):
        for block in range(int(block_counts[stage])):
            total += 2 * batchnorm2d_input_adjoint_flops(
                batch=batch, channels=cout, height=side, width=side
            )
            if stage and block == 0:
                total += batchnorm2d_input_adjoint_flops(
                    batch=batch, channels=cout, height=side, width=side
                )
    return checked_int64(total, "cifar_batchnorm_input_adjoint")


def _cifar_resnet_flop_provider(
        *,
        config: Any,
        coordinate_count: int,
        unit_ids: Sequence[str],
        extension: str | None,
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None,
        estimate: Any | None,
        flop_facts: Mapping[str, Any] | None = None,
        sampling_schedule: tuple[int, int, int] | None = None,
        ) -> PartialStepFlops:
    """Return calculated FLOPs for one CIFAR ResNet-family step."""

    cat = getattr(config, "cat", None)
    diagnostics = getattr(selection, "diagnostics", None)
    active_coordinates = _cifar_active_coordinates(coordinate_count, selection, runtime, step)
    if cat is None and active_coordinates is None:
        active_coordinates = int(coordinate_count)
    dormant_count = getattr(diagnostics, "dormant_count_device", None)
    dormant_count_known = cat is None or type(dormant_count) is int
    observe_facts = _cifar_lre_observe_facts(estimate=estimate, selection=selection)
    query_facts = _cifar_lre_query_facts(estimate=estimate, selection=selection)
    student_forward = _cifar_resnet18_forward_flops(int(examples))
    teacher_forward = 0
    loss = cross_entropy_forward_flops(int(examples), 10)
    if extension == "knowledge_distillation":
        protocol = getattr(config, "protocol", None)
        values = getattr(protocol, "values", None)
        objective = values.get("objective") if isinstance(values, Mapping) else None
        if objective not in ("supervised", "knowledge_distillation"):
            raise CATConfigurationError("CIFAR knowledge distillation requires a valid objective.")
        if objective == "knowledge_distillation":
            teacher_forward = _cifar_resnet34_forward_flops(int(examples))
            loss += kd_kl_loss_flops(int(examples), 10)
    elif extension == "teacher_prerequisite":
        student_forward = 0
        teacher_forward = _cifar_resnet34_forward_flops(int(examples))
    elif extension == "loss_sampling":
        loss += sample_weight_loss_flops(int(examples))
    selected_ids_value = getattr(diagnostics, "selected_unit_ids", None)
    membership_known = diagnostics is not None and selected_ids_value is not None
    missing_selection = cat is not None and not membership_known
    native_saved_statistics = (cat is not None and str(cat.compute_level) == "cpp_kernel") or (
        cat is None and getattr(getattr(config, "control", None), "kind", None) == "baseline_cpp")
    backward = None if missing_selection else _cifar_selected_gradient_flops(
        unit_ids, selection, runtime, step=step, batch=int(examples),
        block_counts=(3, 4, 6, 3) if extension == "teacher_prerequisite" else (2, 2, 2, 2),
        saved_statistics=native_saved_statistics)
    estimator_unknown = active_coordinates is None or not dormant_count_known or (cat is not None and runtime is None)
    estimator, observe = (None, None) if estimator_unknown else _cifar_estimator_sections(
        config,
        coordinate_count,
        active_coordinates,
        runtime,
        observe_facts,
        query_facts,
    )
    exact_active_update = (None if active_coordinates is None
                           else exact_value_packing_flops(active_coordinates))
    if cat is None:
        dormant_coordinates = max(int(coordinate_count) - int(active_coordinates), 0)
    elif active_coordinates is None or not dormant_count_known:
        dormant_coordinates = None
    else:
        dormant_coordinates = int(dormant_count)
    dormant_semantics = (None if dormant_coordinates is None else
                         _cifar_dormant_semantics(dormant_coordinates, runtime, estimate))
    clip_enabled = float(config.training.grad_clip_norm) > 0.0
    needs_update_facts = float(config.training.weight_decay) > 0.0 or (
        clip_enabled and str(config.optimizer.grad_clip_scope) == "exact_plus_estimated_stream"
        and dormant_coordinates is not None and dormant_coordinates > 0
    )
    required_update_facts = ("coupled_active_coordinates", "coupled_dormant_coordinates", "decoupled_coordinates")
    missing_update_facts = needs_update_facts and (
        flop_facts is None or any(flop_facts.get(name) is None for name in required_update_facts))
    missing_scale = (str(config.training.update_rule) == "conditional_adam" and dormant_semantics == "estimated"
                     and clip_enabled and str(config.optimizer.grad_clip_scope) == "exact_plus_estimated_stream"
                     and dormant_coordinates is not None and dormant_coordinates > 0 and (flop_facts is None
                     or flop_facts.get("dormant_clip_scale_non_unit") is None))
    facts = None if dormant_semantics is None or missing_update_facts or missing_scale else _cifar_optimiser_facts(
        config,
        active_coordinates=active_coordinates,
        dormant_coordinates=dormant_coordinates,
        dormant_semantics=dormant_semantics,
        flop_facts=flop_facts,
    )
    if facts is not None:
        facts["conditional_variance_scale_coordinates"] = realised_conditional_variance_scale_coordinates(
            dormant_coordinates=dormant_coordinates,
            dormant_semantics=dormant_semantics,  # type: ignore[arg-type]
            update_rule=str(config.training.update_rule),
            candidate_coordinates=int(facts["conditional_variance_scale_coordinates"]),
            dormant_clip_scale_non_unit=(
                None if flop_facts is None else flop_facts.get("dormant_clip_scale_non_unit")
            ),
        )
    optimiser = None if facts is None else optimiser_section_flops(**facts)  # type: ignore[arg-type]
    if clip_enabled:
        physical_norm_flops = (None if flop_facts is None or flop_facts.get("physical_norm_flops") is None
                               else int(flop_facts["physical_norm_flops"]))
    else:
        physical_norm_flops = 0
    parameter_closure = cat is not None and str(cat.closure) == "parameter"
    retains_normalized = cat is not None and str(cat.compute_level) != "cpp_kernel"
    operations = {
        "cifar_resnet18_student_forward": student_forward,
        "cifar_resnet34_teacher_forward": teacher_forward,
        "cifar_resnet_loss": loss,
    }
    operation_sections = {
        "cifar_resnet18_student_forward": "forward",
        "cifar_resnet34_teacher_forward": "forward",
        "cifar_resnet_loss": "loss",
    }
    operations["cifar_batchnorm_input_adjoint"] = _cifar_fixed_graph_batchnorm_input_adjoint_flops(
        int(examples), (3, 4, 6, 3) if extension == "teacher_prerequisite" else (2, 2, 2, 2)
    )
    operation_sections["cifar_batchnorm_input_adjoint"] = "exact_values"
    missing: list[tuple[str, str, str]] = []
    if active_coordinates is None:
        missing.extend((
            ("cifar_active_count", "exact_values", "realised active count is unavailable"),
            ("cifar_exact_unscale_and_packing", "prepare_exact_values",
             "realised active count is unavailable"),
        ))
    else:
        operations["cifar_resnet_exact_unscale_and_packing"] = exact_active_update
        operation_sections["cifar_resnet_exact_unscale_and_packing"] = "prepare_exact_values"
    if not dormant_count_known:
        missing.append(("cifar_dormant_count", "estimate_dormant", "realised dormant count is unavailable"))
    if estimator_unknown:
        missing.extend((
            ("cifar_estimator_query_facts", "estimate_dormant", "realised estimator facts are unavailable"),
            ("cifar_estimator_observe_facts", "observe_active", "realised estimator facts are unavailable"),
        ))
    else:
        operations["cifar_resnet_estimator_query"] = estimator
        operations["cifar_resnet_estimator_observe"] = observe
        operation_sections["cifar_resnet_estimator_query"] = "estimate_dormant"
        operation_sections["cifar_resnet_estimator_observe"] = "observe_active"
    if backward is None:
        missing.append(("cifar_selection_membership", "exact_values", "selected membership is unavailable"))
    else:
        operations["cifar_resnet_selected_gradient"] = backward
        operation_sections["cifar_resnet_selected_gradient"] = "exact_values"
    if optimiser is None:
        reason = "dormant semantics are unavailable" if dormant_semantics is None else "completed optimiser facts are unavailable"
        prefix = "cifar_dormant" if dormant_semantics is None else "cifar_optimiser"
        missing.extend((
            (f"{prefix}_state_facts", "optimizer_state", reason),
            (f"{prefix}_apply_facts", "apply_update", reason),
        ))
    else:
        operations["cifar_resnet_optimiser_prepare"] = optimiser["optimizer_state"]
        operations["cifar_resnet_apply_update"] = optimiser["apply_update"]
        operation_sections["cifar_resnet_optimiser_prepare"] = "optimizer_state"
        operation_sections["cifar_resnet_apply_update"] = "apply_update"
    batch = int(examples)
    if extension in {"loss_sampling", "knowledge_distillation"}:
        operations.pop("cifar_resnet_loss")
        operation_sections.pop("cifar_resnet_loss")
        missing.append(("cifar_smoothed_objective", "loss",
                        "smoothed objective arithmetic is not established"))
        if extension == "loss_sampling":
            operations["cifar_sample_weight_loss"] = sample_weight_loss_flops(batch)
            operation_sections["cifar_sample_weight_loss"] = "loss"
        elif config.protocol.values["objective"] == "knowledge_distillation":
            operations["cifar_kd_kl_loss"] = kd_kl_loss_flops(batch, 10)
            operation_sections["cifar_kd_kl_loss"] = "loss"
    operations.update({
        "cifar_stem_weight_gradient": 2 * batch * 64 * 32 * 32 * 3 * 9,
        "cifar_stem_batchnorm_affine_gradient": batchnorm2d_affine_gradient_flops(
            batch=batch, channels=64, height=32, width=32) + (
                2 * batch * 64 * 32 * 32 if native_saved_statistics else 0),
        "cifar_classifier_input_adjoint": 2 * batch * 512 * 10,
        "cifar_pool_input_adjoint": batch * 512 * 4 * 4,
    })
    operation_sections.update({name: "exact_values" for name in (
        "cifar_stem_weight_gradient", "cifar_stem_batchnorm_affine_gradient",
        "cifar_classifier_input_adjoint", "cifar_pool_input_adjoint")})
    if unit_ids and all(str(unit).startswith("residual_block:") for unit in unit_ids):
        for stage, cin, cout, side in ((2, 64, 128, 16), (3, 128, 256, 8), (4, 256, 512, 4)):
            name = f"cifar_forced_stage{stage}_downsample_gradient"
            operations[name] = _cifar_block_gradient_flops(
                batch=batch, input_channels=cin, output_channels=cout, side=side, stride=2,
                saved_statistics=native_saved_statistics)
            operation_sections[name] = "exact_values"
        operations["cifar_forced_classifier_gradient"] = selected_linear_row_gradient_flops(
            batch=batch, input_width=512, active_rows=10, bias=True)
        operation_sections["cifar_forced_classifier_gradient"] = "exact_values"
    if not parameter_closure:
        operations["cifar_fixed_graph_adjoint"] = _cifar_fixed_graph_adjoint_flops(
            batch, (3, 4, 6, 3) if extension == "teacher_prerequisite" else (2, 2, 2, 2))
        operation_sections["cifar_fixed_graph_adjoint"] = "exact_values"
    else:
        operations.pop("cifar_resnet_selected_gradient", None)
        operation_sections.pop("cifar_resnet_selected_gradient", None)
        operations.pop("cifar_resnet18_student_forward")
        operation_sections.pop("cifar_resnet18_student_forward")
        selected_ids = None if diagnostics is None else getattr(diagnostics, "selected_unit_ids", None)
        if selected_ids is None:
            missing.append(("cifar_parameter_closure_forward", "forward",
                            "selected residual paths are unavailable"))
        else:
            operations["cifar_parameter_closure_forward"] = _cifar_parameter_closure_forward_flops(
                batch, selected_ids
            )
            operation_sections["cifar_parameter_closure_forward"] = "forward"
        if (
            selected_ids is not None
            and int(coordinate_count) == CIFAR10_RESNET18_PARAMETER_COUNT
            and all(str(unit).startswith("residual_block:") for unit in selected_ids)
        ):
            specs = {
                "residual_block:stage1:0": (64, 64, 32),
                "residual_block:stage1:1": (64, 64, 32),
                "residual_block:stage2:1": (128, 128, 16),
                "residual_block:stage3:1": (256, 256, 8),
                "residual_block:stage4:1": (512, 512, 4),
            }
            if all(str(unit) in specs for unit in selected_ids):
                operations["cifar_parameter_closure_adjoint"] = sum(
                    _cifar_residual_block_adjoint_flops(
                        batch=batch, input_channels=specs[str(unit)][0],
                        output_channels=specs[str(unit)][1], side=specs[str(unit)][2],
                    )
                    for unit in selected_ids
                )
                operation_sections["cifar_parameter_closure_adjoint"] = "exact_values"
            else:
                missing.append(("cifar_parameter_closure_adjoint", "exact_values",
                                "selected residual paths are unavailable"))
        else:
            missing.append(("cifar_parameter_closure_adjoint", "exact_values",
                            "executed residual adjoints are not established"))
    if retains_normalized and not parameter_closure and extension != "teacher_prerequisite":
        saved = batch * (64 * 32 * 32 + 4 * 64 * 32 * 32 + 5 * 128 * 16 * 16
                         + 5 * 256 * 8 * 8 + 5 * 512 * 4 * 4)
        operations["cifar_saved_batchnorm_input_arithmetic"] = 2 * saved
        operation_sections["cifar_saved_batchnorm_input_arithmetic"] = "forward"
    if extension is None or extension == "teacher_prerequisite":
        operations["cifar_loss_logit_backward"] = cross_entropy_logit_backward_flops(batch, 10)
        operation_sections["cifar_loss_logit_backward"] = "exact_values"
    elif extension == "loss_sampling":
        operations["cifar_loss_logit_backward"] = (
            cross_entropy_logit_backward_flops(batch, 10) + batch * 10
        )
        operation_sections["cifar_loss_logit_backward"] = "exact_values"
    else:
        missing.append(("cifar_extended_objective_backward", "exact_values",
                        "extended objective backward arithmetic is not established"))
    if extension == "loss_sampling":
        operations["cifar_sampling_image_arithmetic"] = 3 * batch * 3 * 32 * 32
        operation_sections["cifar_sampling_image_arithmetic"] = "data_to_device"
        policy = config.protocol.values["sampler"]
        if policy == "loss_prioritised":
            if sampling_schedule is None:
                missing.append(("cifar_sampling_epoch_schedule", "data_to_device",
                                "sampling epoch schedule is unavailable"))
            else:
                draws, batch_size, count = sampling_schedule
                steps_per_epoch = (draws + batch_size - 1) // batch_size
                operations["cifar_sampling_epoch_known_arithmetic"] = (
                    count + 3 * draws if step % steps_per_epoch == 0 else 0)
                operation_sections["cifar_sampling_epoch_known_arithmetic"] = "data_to_device"
                if step % steps_per_epoch == 0:
                    missing.append(("cifar_sampling_pow", "data_to_device",
                                    "sampling pow and scalar arithmetic are not established"))
            missing.append(("cifar_sampling_ema", "loss", "EMA emitted arithmetic is not established"))
    complete = tuple(section for section in FLOP_SECTION_IDS if section not in {item[1] for item in missing})
    if not missing:
        return build_step_flops(
            operation_flops=operations,
            operation_sections=operation_sections,
            physical_norm_flops=physical_norm_flops or 0,
        )
    return build_partial_step_flops(
        operation_flops=operations,
        operation_sections=operation_sections,
        complete_sections=complete,
        missing_components=missing,
        physical_norm_flops=physical_norm_flops,
    )


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    if config.use_case.protocol_id not in {
        "cifar10_resnet18",
        "cifar10_kd",
        "cifar10_loss_sampling",
    }:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=CIFAR10_RESNET18_PARAMETER_COUNT,
        metadata_source="experiments.workloads.cifar10.lowrank_memory_metadata",
    )


class CIFAR10BasicBlock(nn.Module):
    """One exact two-convolution CIFAR ResNet-18 basic block."""

    def __init__(self, in_width: int, out_width: int, stride: int = 1) -> None:
        """Initialise the CIFAR10BasicBlock from the supplied arguments."""
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_width,
            out_width,
            kernel_size=3,
            stride=stride,
            padding=1,
            dilation=1,
            groups=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(
            out_width,
            eps=1e-5,
            momentum=0.1,
            affine=True,
            track_running_stats=True,
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_width,
            out_width,
            kernel_size=3,
            stride=1,
            padding=1,
            dilation=1,
            groups=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(
            out_width,
            eps=1e-5,
            momentum=0.1,
            affine=True,
            track_running_stats=True,
        )
        self.projection = (
            nn.Sequential(
                nn.Conv2d(
                    in_width,
                    out_width,
                    kernel_size=1,
                    stride=2,
                    padding=0,
                    dilation=1,
                    groups=1,
                    bias=False,
                ),
                nn.BatchNorm2d(
                    out_width,
                    eps=1e-5,
                    momentum=0.1,
                    affine=True,
                    track_running_stats=True,
                ),
            )
            if stride == 2
            else None
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        capture: dict[str, Any] | None = None,
        prefix: str | None = None,
    ) -> torch.Tensor:
        """Apply the residual branch and optionally record graph-backed sources."""

        capturing = isinstance(capture, dict)
        if capturing and prefix is None:
            raise CATConfigurationError("CIFAR capture requires a residual block name.")
        if self.projection is None:
            shortcut = inputs
        else:
            projection_input = inputs.detach().contiguous()
            projection_output = self.projection[0](inputs)
            if capturing:
                capture["conv_sources"][f"{prefix}.projection.0"] = (
                    projection_input,
                    torch.autograd.graph.get_gradient_edge(projection_output),
                )
            shortcut = (
                _batchnorm2d_forward_with_source(
                    f"{prefix}.projection.1",
                    self.projection[1],
                    projection_output,
                    capture["batchnorm_sources"],
                    capture["batchnorm_exact"],
                    graph_edge=True,
                )
                if capturing else self.projection[1](projection_output)
            )
        conv1_input = inputs.detach().contiguous()
        outputs = self.conv1(inputs)
        if capturing:
            capture["conv_sources"][f"{prefix}.conv1"] = (
                conv1_input,
                torch.autograd.graph.get_gradient_edge(outputs),
            )
        outputs = (
            _batchnorm2d_forward_with_source(
                f"{prefix}.bn1",
                self.bn1,
                outputs,
                capture["batchnorm_sources"],
                capture["batchnorm_exact"],
                graph_edge=True,
            )
            if capturing else self.bn1(outputs)
        )
        outputs = self.relu(outputs)
        conv2_input = outputs.detach().contiguous()
        outputs = self.conv2(outputs)
        if capturing:
            capture["conv_sources"][f"{prefix}.conv2"] = (
                conv2_input,
                torch.autograd.graph.get_gradient_edge(outputs),
            )
        outputs = (
            _batchnorm2d_forward_with_source(
                f"{prefix}.bn2",
                self.bn2,
                outputs,
                capture["batchnorm_sources"],
                capture["batchnorm_exact"],
                graph_edge=True,
            )
            if capturing else self.bn2(outputs)
        )
        outputs = outputs + shortcut
        return self.relu(outputs)


class CIFAR10ResNet18(nn.Module):
    """The exact CIFAR stem, eight basic blocks, mean pool, and head."""

    def __init__(self) -> None:
        """Initialise the CIFAR10ResNet18 from the supplied arguments."""
        super().__init__()
        self.stem_conv = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(
            64,
            eps=1e-5,
            momentum=0.1,
            affine=True,
            track_running_stats=True,
        )
        self.relu = nn.ReLU(inplace=True)
        self.stage1 = nn.Sequential(
            CIFAR10BasicBlock(64, 64, stride=1),
            CIFAR10BasicBlock(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            CIFAR10BasicBlock(64, 128, stride=2),
            CIFAR10BasicBlock(128, 128, stride=1),
        )
        self.stage3 = nn.Sequential(
            CIFAR10BasicBlock(128, 256, stride=2),
            CIFAR10BasicBlock(256, 256, stride=1),
        )
        self.stage4 = nn.Sequential(
            CIFAR10BasicBlock(256, 512, stride=2),
            CIFAR10BasicBlock(512, 512, stride=1),
        )
        self.fc = nn.Linear(512, 10, bias=True)
        self._initialise_resnet()

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        capture: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Return ten CIFAR-10 logits and optionally record exact source metadata."""

        capturing = isinstance(capture, dict)
        outputs = self.stem_conv(inputs)
        if capturing:
            capture["conv_sources"]["stem_conv"] = (
                inputs.detach().contiguous(),
                torch.autograd.graph.get_gradient_edge(outputs),
            )
        outputs = (
            _batchnorm2d_forward_with_source(
                "stem_bn",
                self.stem_bn,
                outputs,
                capture["batchnorm_sources"],
                capture["batchnorm_exact"],
                graph_edge=True,
            )
            if capturing else self.stem_bn(outputs)
        )
        outputs = self.relu(outputs)
        for stage_index in range(1, 5):
            stage = getattr(self, f"stage{stage_index}")
            if capturing:
                for block_index, block in enumerate(stage):
                    outputs = block(
                        outputs,
                        capture=capture,
                        prefix=f"stage{stage_index}.{block_index}",
                    )
            else:
                outputs = stage(outputs)
        outputs = outputs.mean(dim=(2, 3))
        logits = self.fc(outputs)
        if capturing:
            capture["final_activation_shape"] = tuple(int(dimension) for dimension in outputs.shape)
            capture["linear_sources"]["fc"] = (outputs.detach().contiguous(), logits)
            capture["logits"] = logits
        return logits

    def _initialise_resnet(self) -> None:
        """Implement the initialise resnet operation for the supplied inputs."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)


def _cifar_resnet18_graph_record(model: CIFAR10ResNet18) -> dict[str, Any]:
    """Describe the model forward and initialiser implementations without executing them."""
    graph = torch.fx.symbolic_trace(model)
    nodes = list(graph.graph.nodes)
    ordinals = {node: index for index, node in enumerate(nodes)}

    def encode(value: Any) -> Any:
        """Encode graph arguments without unstable object representations."""
        if isinstance(value, torch.fx.Node):
            return {"node": ordinals[value]}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, (tuple, list)):
            return [encode(item) for item in value]
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            return {key: encode(item) for key, item in value.items()}
        raise CATConfigurationError(f"Unsupported CIFAR graph argument: {type(value).__qualname__}.")

    records = []
    for node in nodes:
        if node.op == "call_function":
            module_name = getattr(node.target, "__module__", None)
            qualified_name = getattr(node.target, "__qualname__", None)
            if not module_name or not qualified_name:
                raise CATConfigurationError("CIFAR graph function has no stable qualified name.")
            target = f"{module_name}.{qualified_name}"
        elif node.op in {"placeholder", "output", "call_method", "call_module", "get_attr"} and isinstance(node.target, str):
            target = node.target
        else:
            raise CATConfigurationError(f"Unsupported CIFAR graph operation: {node.op}.")
        record = {"op": node.op, "target": target, "args": encode(node.args), "kwargs": encode(node.kwargs)}
        if node.op == "call_module":
            layer = graph.get_submodule(target)
            attrs: dict[str, Any] = {"class": f"{type(layer).__module__}.{type(layer).__qualname__}"}
            if isinstance(layer, nn.Conv2d):
                attrs.update({name: encode(getattr(layer, name)) for name in (
                    "in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups")})
                attrs["bias"] = layer.bias is not None
            elif isinstance(layer, nn.BatchNorm2d):
                attrs.update({name: encode(getattr(layer, name)) for name in (
                    "num_features", "eps", "momentum", "affine", "track_running_stats", "training")})
            elif isinstance(layer, nn.ReLU):
                attrs["inplace"] = layer.inplace
            elif isinstance(layer, nn.Linear):
                attrs.update({"in_features": layer.in_features, "out_features": layer.out_features,
                              "bias": layer.bias is not None})
            else:
                raise CATConfigurationError(f"Unsupported CIFAR graph module: {type(layer).__qualname__}.")
            record["module"] = attrs
        records.append(record)

    initialisers = []
    for function in (type(model).__init__, type(model)._initialise_resnet, type(model.fc).reset_parameters):
        try:
            source = inspect.getsource(function).encode("utf-8")
        except (OSError, TypeError) as exc:
            raise CATConfigurationError("CIFAR initialiser source is unavailable.") from exc
        initialisers.append({"name": f"{function.__module__}.{function.__qualname__}",
                             "source_sha256": hashlib.sha256(source).hexdigest()})
    return {"format": "cifar_resnet18_model_forward_graph_v1", "nodes": records,
            "initialisers": initialisers, "torch_version": str(torch.__version__)}


def _cifar_resnet18_graph_digest(model: CIFAR10ResNet18) -> str:
    """Return SHA-256 of the canonical model-forward graph record."""
    payload = json.dumps(_cifar_resnet18_graph_record(model), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CIFAR10ResNet34(nn.Module):
    """Closed CIFAR-adapted ResNet-34 teacher with block counts 3/4/6/3."""

    def __init__(self) -> None:
        """Initialise the CIFAR10ResNet34 from the supplied arguments."""
        super().__init__()
        self.stem_conv = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(
            64, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True
        )
        self.relu = nn.ReLU(inplace=True)
        self.stage1 = self._stage(64, 64, 3, first_stride=1)
        self.stage2 = self._stage(64, 128, 4, first_stride=2)
        self.stage3 = self._stage(128, 256, 6, first_stride=2)
        self.stage4 = self._stage(256, 512, 3, first_stride=2)
        self.fc = nn.Linear(512, 10, bias=True)
        self._initialise_resnet()

    @staticmethod
    def _stage(
        in_width: int,
        out_width: int,
        count: int,
        *,
        first_stride: int,
    ) -> nn.Sequential:
        """Implement the stage operation for the supplied inputs."""
        blocks = [CIFAR10BasicBlock(in_width, out_width, stride=first_stride)]
        blocks.extend(CIFAR10BasicBlock(out_width, out_width, stride=1) for _ in range(count - 1))
        return nn.Sequential(*blocks)

    def _initialise_resnet(self) -> None:
        """Implement the initialise resnet operation for the supplied inputs."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run the CIFAR10ResNet34 forward operation for the supplied inputs."""
        outputs = self.relu(self.stem_bn(self.stem_conv(inputs)))
        outputs = self.stage1(outputs)
        outputs = self.stage2(outputs)
        outputs = self.stage3(outputs)
        outputs = self.stage4(outputs)
        return self.fc(outputs.mean(dim=(2, 3)))


@dataclass(frozen=True)
class LossSamplingEpoch:
    """One persistent epoch draw law returned without host materialisation."""

    example_ids: torch.Tensor
    importance_weights: torch.Tensor
    draw_probabilities: torch.Tensor


def _cross_entropy_logits_adjoint(
                                logits: torch.Tensor,
                                labels: torch.Tensor,
                                *,
                                label_smoothing: float = 0.0,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiate mean smoothed CE into FP32 batch-by-class activation values."""
    if float(label_smoothing) == 0.0 and sample_weight is None:
        log_probs = torch.log_softmax(logits.float(), dim=1)
        total_weight = torch.tensor(
            labels.numel(), dtype=log_probs.dtype, device=log_probs.device
        )
        nll_gradient = torch.ops.aten.nll_loss_backward(
            torch.ones((), dtype=log_probs.dtype, device=log_probs.device),
            log_probs,
            labels,
            None,
            1,
            -100,
            total_weight,
        )
        return torch.ops.aten._log_softmax_backward_data(
            nll_gradient, log_probs, 1, logits.dtype
        ).contiguous()
    gradient = torch.log_softmax(logits.float(), dim=1).exp()
    gradient.sub_(float(label_smoothing) / logits.shape[1])
    gradient.scatter_add_(1, labels.reshape(-1, 1),
                          torch.full((labels.numel(), 1), float(label_smoothing) - 1.0,
                                     dtype=gradient.dtype, device=gradient.device))
    if sample_weight is not None:
        gradient.mul_(sample_weight.reshape(-1, 1))
    return gradient.mul_(1.0 / labels.numel()).contiguous()


@dataclass
class KnowledgeDistillationObjective:
    """Fixed temperature-4, lambda-0.5 KD objective."""

    teacher: nn.Module | None
    temperature: float = 4.0
    weight: float = 0.5
    label_smoothing: float = 0.1

    def __call__(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Combine label-smoothed CE and batch-mean teacher KL exactly."""

        supervised = nn.functional.cross_entropy(
            student_logits.float(),
            labels,
            reduction="mean",
            label_smoothing=float(self.label_smoothing),
        )
        if teacher_logits is None:
            if self.teacher is None:
                return supervised
            raise CATConfigurationError(
                "KD objective requires teacher_logits produced on the same augmented batch."
            )
        temperature = float(self.temperature)
        teacher_probability = torch.softmax(teacher_logits.float() / temperature, dim=1)
        student_log_probability = torch.log_softmax(student_logits.float() / temperature, dim=1)
        teacher_log_probability = torch.log(teacher_probability.clamp_min(torch.finfo(torch.float32).tiny))
        divergence = torch.sum(
            teacher_probability * (teacher_log_probability - student_log_probability),
            dim=1,
        ).mean()
        return (1.0 - float(self.weight)) * supervised + (
            float(self.weight) * temperature * temperature * divergence
        )

    def logits_adjoint(self, student_logits: torch.Tensor, labels: torch.Tensor, *,
                       teacher_logits: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiate the same objective without parameter-gradient autograd."""
        supervised = _cross_entropy_logits_adjoint(
            student_logits, labels, label_smoothing=float(self.label_smoothing))
        if teacher_logits is None:
            if self.teacher is None:
                return supervised
            raise CATConfigurationError(
                "KD objective requires teacher_logits produced on the same augmented batch.")
        temperature = float(self.temperature)
        divergence = torch.softmax(student_logits.float() / temperature, dim=1)
        divergence.sub_(torch.softmax(teacher_logits.float() / temperature, dim=1))
        return supervised.mul_(1.0 - float(self.weight)).add_(
            divergence, alpha=float(self.weight) * temperature / labels.numel())


class _CIFARSetupTimer:
    """Measure one setup boundary while retaining structured timing failures."""

    def __init__(self, field: str) -> None:
        """Store the affected setup field and initialise the unavailable result."""

        self.field = field
        self.start: float | None = None
        self.elapsed_seconds: float | None = None
        self.error: dict[str, Any] | None = None

    def _fail(self, observed: str) -> None:
        """Record a JSON-safe setup timing failure for the resources check."""

        self.error = {
                    "code": "cifar_setup_timing",
                    "global_step": None,
                    "field": self.field,
                    "expected": "finite non-negative elapsed seconds",
                    "observed": observed,
                    "message": "CIFAR sampling setup timing is unavailable.",
                    }

    def __enter__(self) -> _CIFARSetupTimer:
        """Read the first clock without treating a timing error as execution failure."""

        try:
            self.start = float(perf_counter())
            if not math.isfinite(self.start):
                self._fail(repr(self.start))
                self.start = None
        except Exception as exc:
            self._fail(str(exc))
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        """Read the final clock without suppressing a setup operation failure."""

        if self.start is not None:
            try:
                elapsed = float(perf_counter()) - self.start
                if math.isfinite(elapsed) and elapsed >= 0:
                    self.elapsed_seconds = elapsed
                else:
                    self._fail(repr(elapsed))
            except Exception as error:
                self._fail(str(error))
        return False


@dataclass
class LossPrioritisedSampler:
    """Persistent five-bin EMA sampler for stable CIFAR example IDs.

    The canonical workload constructs this object on CUDA before timing.  The
    same implementation remains CPU-testable for small deterministic fixtures.
    """

    example_count: int = 50_000
    beta: float = 0.9
    epsilon: float = 1e-3
    importance_gamma: float = 0.5
    alpha: float = 1.0
    draws_per_epoch: int = 50_000
    root_seed: int = 0
    epoch_count: int = 1
    device: str | torch.device = "cpu"
    bin_probabilities: tuple[float, ...] = (0.05, 0.10, 0.20, 0.25, 0.40)
    initial_loss: float = 1.0

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        if self.example_count < len(self.bin_probabilities) or self.draws_per_epoch <= 0:
            raise CATConfigurationError("Loss sampler requires a nonempty count-balanced domain.")
        if self.epoch_count <= 0:
            raise CATConfigurationError("Loss sampler epoch_count must be positive.")
        self.device = torch.device(self.device)
        self.loss_ema = torch.full(
            (self.example_count,),
            float(self.initial_loss),
            dtype=torch.float32,
            device=self.device,
        )
        self.seed_table_setup: dict[str, Any] | None = None
        self.seed_table_error: dict[str, Any] | None = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        with _CIFARSetupTimer("seed_table.elapsed_seconds") as seed_timer:
            seed_rows = [
                [
                    derive_seed(self.root_seed, "loss_sampler", epoch, draw)
                    for draw in range(self.draws_per_epoch)
                ]
                for epoch in range(self.epoch_count)
            ]
            self.draw_seed_table = torch.tensor(seed_rows, dtype=torch.int64, device=self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        if self.device.type == "cuda":
            self.seed_table_setup = {
                                    "status": "measured",
                                    "epochs": self.epoch_count,
                                    "draws_per_epoch": self.draws_per_epoch,
                                    "bytes": self.draw_seed_table.numel() * self.draw_seed_table.element_size(),
                                    "elapsed_seconds": seed_timer.elapsed_seconds,
                                    "transfer_occurred": True,
                                    }
            self.seed_table_error = seed_timer.error
        self._probabilities = torch.tensor(
            self.bin_probabilities, dtype=torch.float64, device=self.device
        )
        if not math.isclose(float(self._probabilities.sum().cpu()), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise CATConfigurationError("Loss-sampler bin probabilities must sum to one.")
        self.last_sorted_ids = torch.arange(self.example_count, dtype=torch.int64, device=self.device)
        self.last_cdf = torch.empty(self.example_count, dtype=torch.float64, device=self.device)
        self._priority = torch.empty(self.example_count, dtype=torch.float32, device=self.device)
        self._position_bins = torch.empty(self.example_count, dtype=torch.int64, device=self.device)
        self._member_probability = torch.empty(self.example_count, dtype=torch.float64, device=self.device)
        self._draw_uniforms = torch.empty(self.draws_per_epoch, dtype=torch.float64, device=self.device)
        self._draw_shifted_seeds = torch.empty(self.draws_per_epoch, dtype=torch.int64, device=self.device)
        self._draw_positions = torch.empty(self.draws_per_epoch, dtype=torch.int64, device=self.device)
        self._draw_ids = torch.empty(self.draws_per_epoch, dtype=torch.int64, device=self.device)
        self._draw_probabilities = torch.empty(self.draws_per_epoch, dtype=torch.float64, device=self.device)
        self._draw_weights = torch.empty(self.draws_per_epoch, dtype=torch.float32, device=self.device)
        self._update_order = torch.empty(self.draws_per_epoch, dtype=torch.int64, device=self.device)
        self._update_ids = torch.empty(self.draws_per_epoch, dtype=torch.int64, device=self.device)
        self._update_values = torch.empty(self.draws_per_epoch, dtype=torch.float32, device=self.device)
        self._sorted_ids = torch.empty(self.draws_per_epoch, dtype=torch.int64, device=self.device)
        self._sorted_values = torch.empty(self.draws_per_epoch, dtype=torch.float32, device=self.device)
        self._update_count = torch.empty((), dtype=torch.int64, device=self.device)
        sizes = _balanced_bin_sizes(self.example_count, len(self.bin_probabilities), self.device)
        self._position_bins.copy_(torch.repeat_interleave(
            torch.arange(len(self.bin_probabilities), device=self.device, dtype=torch.int64), sizes
        ))
        self._member_probability.copy_(
            self._probabilities.index_select(0, self._position_bins) /
            sizes.index_select(0, self._position_bins).to(torch.float64)
        )
        self.last_cdf.copy_(torch.cumsum(self._member_probability, dim=0))
        self.last_cdf[-1] = 1.0

    def draw_epoch(self, epoch: int) -> LossSamplingEpoch:
        """Return the exact deterministic with-replacement epoch draw on-device."""

        if not 0 <= int(epoch) < self.epoch_count:
            raise CATConfigurationError("Loss sampler epoch exceeds its setup-owned seed table.")
        # Stable sorting from an already-ID-ordered source resolves ties by ID.
        self._priority.copy_(self.loss_ema).add_(float(self.epsilon)).pow_(float(self.alpha))
        self.last_sorted_ids.copy_(torch.argsort(self._priority, stable=True))
        seeds = self.draw_seed_table[int(epoch)]
        self._draw_shifted_seeds.copy_(torch.bitwise_right_shift(seeds, 10))
        self._draw_uniforms.copy_(self._draw_shifted_seeds).add_(0.5).div_(float(2**53))
        self._draw_positions.copy_(torch.searchsorted(self.last_cdf, self._draw_uniforms, right=True))
        self._draw_positions.clamp_max_(self.example_count - 1)
        self._draw_ids.copy_(self.last_sorted_ids.index_select(0, self._draw_positions))
        self._draw_probabilities.copy_(self._member_probability.index_select(0, self._draw_positions))
        self._draw_weights.copy_(
            ((1.0 / float(self.example_count)) / self._draw_probabilities).pow_(float(self.importance_gamma))
        )
        return LossSamplingEpoch(self._draw_ids, self._draw_weights, self._draw_probabilities)

    def update(self, example_ids: torch.Tensor, losses: torch.Tensor) -> None:
        """Apply stable-ID ordered sequential EMA updates without a host loop."""

        ids = example_ids.to(device=self.device, dtype=torch.int64).reshape(-1)
        values = losses.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        if ids.numel() != values.numel() or ids.numel() == 0 or ids.numel() > self.draws_per_epoch:
            raise CATConfigurationError("Loss-sampler EMA update requires matching nonempty arrays.")
        count = ids.numel()
        self._update_ids[:count].copy_(ids)
        self._update_values[:count].copy_(values)
        torch.sort(
            self._update_ids[:count],
            stable=True,
            out=(self._sorted_ids[:count], self._update_order[:count]),
        )
        torch.index_select(
            self._update_values[:count],
            0,
            self._update_order[:count],
            out=self._sorted_values[:count],
        )
        self._update_count.fill_(count)
        if self.device.type == "cuda":
            torch.ops.CAT.loss_sampler_sequential_ema_update_out(
                self.loss_ema,
                self._sorted_ids,
                self._sorted_values,
                self._update_count,
                float(self.beta),
            )
            return
        for position in range(count):
            coordinate = int(self._sorted_ids[position])
            self.loss_ema[coordinate] = (
                float(self.beta) * self.loss_ema[coordinate]
                + (1.0 - float(self.beta)) * self._sorted_values[position]
            )


def _cifar_data_path(value: str | Path) -> Path:
    """Resolve configured CIFAR inputs against the repository root."""
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[3] / path


def _verify_cifar_raw_data(config: Any, *, train: Any | None = None, test: Any | None = None,
                           manifest_sha256: str | None = None) -> dict[str, Any]:
    """Verify prepared CIFAR bytes and compare any loaded full split objects."""
    raw_paths = tuple(f"cifar-10-batches-py/data_batch_{index}" for index in range(1, 6)) + (
        "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta")
    provenance_path = "CIFAR10/provenance.json"
    try:
        manifest_path = _cifar_data_path(config.data.prepared_manifest)
        manifest_bytes = manifest_path.read_bytes()
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        if manifest_sha256 is not None and manifest_digest != manifest_sha256:
            raise ValueError("manifest digest mismatch")
        manifest = json.loads(manifest_bytes)
        if not isinstance(manifest, Mapping) or manifest.get("format_version") != "cat_prepared_data_v1":
            raise ValueError("invalid manifest format")
        entries = manifest.get("datasets")
        if not isinstance(entries, list):
            raise ValueError("invalid manifest entries")
        matches = [entry for entry in entries if isinstance(entry, Mapping) and entry.get("name") == "cifar10"]
        if len(matches) != 1:
            raise ValueError("invalid CIFAR entry")
        entry = matches[0]
        hashes = entry.get("sha256")
        paths = entry.get("relative_paths")
        revision = entry.get("revision")
        if (not isinstance(revision, str) or not revision.startswith("torchvision-cifar10-")
                or not isinstance(paths, list) or paths != [*raw_paths, provenance_path]
                or not isinstance(hashes, Mapping) or set(hashes) != set(paths)
                or any(not isinstance(value, str) or len(value) != 64
                       or any(char not in "0123456789abcdef" for char in value) for value in hashes.values())):
            raise ValueError("invalid CIFAR manifest identity")
        provenance_bytes = (manifest_path.parent / provenance_path).read_bytes()
        if hashlib.sha256(provenance_bytes).hexdigest() != hashes[provenance_path]:
            raise ValueError("prepared provenance digest mismatch")
        prepared = json.loads(provenance_bytes)
        raw = {path: hashes[path] for path in raw_paths}
        if (not isinstance(prepared, Mapping) or prepared.get("dataset") != "cifar10"
                or prepared.get("downloaded_file_digests") != raw):
            raise ValueError("prepared provenance identity mismatch")
        version = prepared.get("torchvision_version")
        if (not isinstance(version, str) or not version
                or revision != f"torchvision-cifar10-{version}-canonical-50000-10000"):
            raise ValueError("invalid CIFAR prepared version or revision")
        classes = prepared.get("class_order")
        if (not isinstance(classes, list) or len(classes) != 10
                or any(not isinstance(value, str) or not value for value in classes)
                or len(set(classes)) != 10
                or prepared.get("train_examples") != 50_000 or prepared.get("test_examples") != 10_000):
            raise ValueError("invalid CIFAR class metadata")
        root = _cifar_data_path(config.data.root)
        metadata = None
        for index, relative in enumerate(raw_paths):
            payload = (root / relative).read_bytes()
            if hashlib.sha256(payload).hexdigest() != raw[relative]:
                raise ValueError(f"prepared file digest mismatch: {relative}")
            if train is None and test is None:
                continue
            decoded = pickle.loads(payload, encoding="latin1")
            if not isinstance(decoded, Mapping):
                raise ValueError("invalid CIFAR data object")
            if index == 6:
                metadata = decoded
                continue
            data = decoded.get("data")
            labels = decoded.get("labels")
            if (not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.shape != (10_000, 3072)
                    or not isinstance(labels, list) or len(labels) != 10_000
                    or any(type(label) is not int or not 0 <= label < 10 for label in labels)):
                raise ValueError("invalid CIFAR batch")
            dataset = train if index < 5 else test
            if dataset is not None:
                offset = index * 10_000 if index < 5 else 0
                expected_size = 50_000 if index < 5 else 10_000
                images = getattr(dataset, "data", None)
                actual_labels = getattr(dataset, "targets", None)
                if (not isinstance(images, np.ndarray) or images.dtype != np.uint8
                        or images.shape != (expected_size, 32, 32, 3)
                        or not isinstance(actual_labels, list) or len(actual_labels) != expected_size
                        or actual_labels[offset:offset + 10_000] != labels
                        or not np.array_equal(images[offset:offset + 10_000],
                                              data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))):
                    raise ValueError("loaded CIFAR batch mismatch")
        if ((train is not None or test is not None)
                and (not isinstance(metadata, Mapping) or metadata.get("label_names") != classes)):
            raise ValueError("invalid CIFAR class metadata")
        for dataset in (train, test):
            if dataset is not None and (getattr(dataset, "classes", None) != classes
                    or getattr(dataset, "class_to_idx", None) != {name: index for index, name in enumerate(classes)}):
                raise ValueError("loaded CIFAR class mismatch")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError, pickle.UnpicklingError) as exc:
        raise CATConfigurationError("CIFAR10 prepared-data identity is invalid.") from exc
    return {"dataset": "CIFAR10", "manifest_sha256": manifest_digest, "raw_sha256": raw}


def _require_cifar_split_size(dataset: Any, split: str, expected: int) -> None:
    """Require the complete CIFAR source split before selecting examples."""

    actual = len(dataset)
    if actual != expected:
        raise CATConfigurationError(f"CIFAR10 {split} split expected {expected} examples, got {actual}.")


def build_cifar10_data(
    config: Any,
    *,
    order_domain: str = "dataloader_order",
    augmentation_domain: str = "cifar_augmentation",
) -> tuple[Any, Any]:
    """Build seeded real CIFAR data under explicit RNG-domain ownership."""

    _require_cifar_data_config(config)
    manifest = _cifar_data_path(config.data.prepared_manifest)
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Prepared real CIFAR10 manifest is required at {manifest.as_posix()}; "
            "silent download and synthetic data are unsupported."
        )
    try:
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("torchvision is required for real CIFAR10 loading.") from exc

    seed = int(config.experiment.seed)
    root = str(_cifar_data_path(config.data.root))
    train_transform = _SeededCIFAR10TrainTransform(seed, domain=augmentation_domain)
    eval_transform = transforms.Compose(
        (
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        )
    )
    try:
        raw_train = datasets.CIFAR10(root=root, train=True, transform=None, download=False)
        eval_dataset = datasets.CIFAR10(
            root=root,
            train=False,
            transform=eval_transform,
            download=False,
        )
    except CATConfigurationError:
        raise
    except RuntimeError as exc:
        raise FileNotFoundError(
            f"Prepared real CIFAR10 files are required under {root!r}; "
            "download=False is enforced for validation."
        ) from exc

    _require_cifar_split_size(raw_train, "train", 50_000)
    _require_cifar_split_size(eval_dataset, "test", 10_000)
    identity = _verify_cifar_raw_data(config, train=raw_train, test=eval_dataset)
    train_indices = subset_indices(
        config.data, "train_examples", 50_000, root_seed=seed, domain="cifar10_train",
    )
    train_dataset = _EpochIndexedDataset(raw_train, train_transform, indices=train_indices)
    validation_indices = subset_indices(
        config.data, "val_examples", len(eval_dataset), root_seed=seed, domain="cifar10_validation",
    )
    if len(validation_indices) < len(eval_dataset):
        from torch.utils.data import Subset

        eval_dataset = Subset(eval_dataset, validation_indices)

    generator = torch.Generator()
    generator.manual_seed(_derive_seed(seed, order_domain, 0))
    loader_kwargs = {
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "generator": generator,
    }
    train_loader = _EpochAwareDataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        drop_last=False,
        root_seed=seed,
        order_domain=order_domain,
        **loader_kwargs,
    )
    train_loader.vision_raw_data_identity = identity
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.data.eval_batch_size,
        shuffle=False,
        drop_last=False,
        persistent_workers=(config.data.num_workers > 0),
        **loader_kwargs,
    )
    return train_loader, eval_loader


def _build_cifar_geometry(model: CIFAR10ResNet18, config: Any) -> Any:
    """Emit ResNet natural-component or identity-skip residual-block units."""

    if not isinstance(model, CIFAR10ResNet18):
        raise CATConfigurationError("CIFAR10 parameter mapping requires CIFAR10ResNet18.")
    entries, spans_by_name, total = _parameter_entries(model, config.use_case.name)
    surface = _selector_unit(config)
    if surface == "resnet_natural_component":
        units = _resnet_natural_units(model, spans_by_name)
        forced_names = ("stem_conv.weight", "stem_bn.weight", "stem_bn.bias")
    elif surface == "residual_block":
        units = _residual_block_units(model, spans_by_name)
        candidate_names = {
            name
            for unit in units
            for name in _parameter_names_for_indices(spans_by_name, unit.flat_indices)
        }
        forced_names = tuple(name for name in spans_by_name if name not in candidate_names)
    else:
        raise CATConfigurationError(
            "CIFAR10 ResNet-18 supports selector units "
            "'resnet_natural_component' and 'residual_block' only."
        )
    forced_indices = compact_domain(
        (spans_by_name[name][0], spans_by_name[name][1]) for name in forced_names
    )
    try:
        candidate_indices = compact_domain(
            run
            for unit in units
            for run in (
                unit.flat_indices.runs
                if hasattr(unit.flat_indices, "runs")
                else compact_domain(unit.flat_indices).runs
            )
        )
    except ValueError as exc:
        raise CATConfigurationError("CIFAR10 parameter units overlap.") from exc
    trainable_indices = compact_domain(((0, total),))
    if not domains_partition(trainable_indices, forced_indices, candidate_indices):
        raise CATConfigurationError("CIFAR10 parameter units do not cover trainable coordinates.")
    return _Geometry(
        entries=entries,
        units=tuple(units),
        total_coordinates=total,
        trainable_indices=trainable_indices,
        forced_indices=forced_indices,
        candidate_indices=candidate_indices,
        metadata={
            "protocol_id": config.use_case.protocol_id,
            "use_case": config.use_case.name,
            "model": "CIFAR10ResNet18",
            "surface": surface,
            "block_unit_count": sum(unit.family == "resnet_basic_block" for unit in units),
            "classifier_row_count": sum(unit.family == "linear_row" for unit in units),
            "forced_stem_coordinate_count": len(forced_indices),
        },
    )


def _allocate_cifar10_cudnn_workspace(
    model: nn.Module, batch_sizes: tuple[int, ...]
) -> tuple[torch.Tensor, dict[tuple[str, int], int]]:
    """Query CAT cuDNN resources for every training batch size before allocation."""

    convolution_inputs: dict[str, tuple[int, int, int]] = {}
    hooks = []

    def capture(name: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...]], None]:
        """Return a hook that records one convolution input shape.

        Inputs are a module name and a tuple of module inputs. The output is a
        forward-pre-hook callable returning ``None``. The type and shape
        assumption is that the first input is a four-dimensional CUDA tensor
        with channel, height and width dimensions. The operation records that
        shape under the layer name. The use case is sizing the declared cuDNN
        workspace before CIFAR training allocations.
        """
        def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            """Return the hook result for the supplied inputs."""
            source = inputs[0]
            convolution_inputs[name] = (int(source.size(1)), int(source.size(2)), int(source.size(3)))

        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d):
            hooks.append(layer.register_forward_pre_hook(capture(name)))
    training_state = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            model(torch.zeros((1, 3, 32, 32), dtype=torch.float32, device="cuda"))
    finally:
        for hook in hooks:
            hook.remove()
        for module, training in training_state.items():
            module.train(training)
    if not convolution_inputs:
        raise CATConfigurationError("CIFAR10 CAT cuDNN setup found no convolution layers.")
    device_index = torch.cuda.current_device()
    workspace_bytes = 0
    scratch_bytes = 0
    algorithms: dict[tuple[str, int], int] = {}
    unique_batch_sizes = tuple(dict.fromkeys(int(size) for size in batch_sizes))
    if not unique_batch_sizes or any(size <= 0 for size in unique_batch_sizes):
        raise CATConfigurationError("CIFAR10 CAT cuDNN setup requires positive batch sizes.")
    for name, layer in model.named_modules():
        if not isinstance(layer, nn.Conv2d):
            continue
        scratch_bytes = max(scratch_bytes, int(layer.weight.numel()) * 4)
        input_channels, input_h, input_w = convolution_inputs[name]
        for batch_size in unique_batch_sizes:
            try:
                algorithms[(name, batch_size)] = int(
                    torch.ops.CAT.conv2d_all_active_cudnn_filter_algorithm(
                        batch_size,
                        input_channels,
                        input_h,
                        input_w,
                        int(layer.out_channels),
                        int(layer.kernel_size[0]),
                        int(layer.kernel_size[1]),
                        int(layer.stride[0]),
                        int(layer.stride[1]),
                        int(layer.padding[0]),
                        int(layer.padding[1]),
                        int(layer.dilation[0]),
                        int(layer.dilation[1]),
                        int(layer.groups),
                        device_index,
                    )
                )
                workspace_bytes = max(
                    workspace_bytes,
                    int(
                        torch.ops.CAT.conv2d_all_active_cudnn_filter_workspace_bytes(
                            batch_size,
                            input_channels,
                            input_h,
                            input_w,
                            int(layer.out_channels),
                            int(layer.kernel_size[0]),
                            int(layer.kernel_size[1]),
                            int(layer.stride[0]),
                            int(layer.stride[1]),
                            int(layer.padding[0]),
                            int(layer.padding[1]),
                            int(layer.dilation[0]),
                            int(layer.dilation[1]),
                            int(layer.groups),
                            device_index,
                        )
                    )
                )
            except RuntimeError as error:
                if "no strict FP32 backend engine configuration" not in str(error):
                    raise
    return torch.empty(
        max(workspace_bytes + 255 + scratch_bytes, 1), dtype=torch.uint8, device="cuda"
    ), algorithms


def _cifar_training_batch_sizes(train_loader: Any, configured_batch_size: int) -> tuple[int, ...]:
    """Return every batch size that the retained CIFAR training route can supply."""

    dataset = getattr(train_loader, "dataset", None)
    if dataset is not None:
        final_batch_size = len(dataset) % configured_batch_size
        return (
            (configured_batch_size,)
            if final_batch_size == 0
            else (configured_batch_size, final_batch_size)
        )
    if isinstance(train_loader, Sequence) and train_loader:
        final_batch = train_loader[-1]
        inputs = final_batch["inputs"] if isinstance(final_batch, Mapping) else final_batch[0]
        if isinstance(inputs, torch.Tensor) and inputs.ndim > 0:
            return (configured_batch_size, int(inputs.size(0)))
    return (configured_batch_size,)


def _cifar10_native_backend_is_all_active(cat_config: Any, coordinate_count: int, step: int) -> bool:
    """Return the setup-owned full CAT route decision for one training step."""

    if step < int(cat_config.warmup_steps):
        return True
    return (
        (cat_config.active_ratio is not None and float(cat_config.active_ratio) == 1.0)
        or (cat_config.active_count is not None and int(cat_config.active_count) == coordinate_count)
    )


def _cifar10_native_residual_route(
    config: Any,
    *,
    native_cat: bool,
    surface: str,
) -> bool:
    """Select native residual state only for configured partial parameter runs.

    ``config`` supplies the CAT closure, active ratio and optional explicit active-count contract.
    The route is selected before training so a partial run retains native state during warmup,
    while an always-all-active parameter run shares the graph-backed acquisition path.
    """

    if not native_cat or surface != "residual_block" or str(config.cat.closure) != "parameter":
        return False
    if config.cat.active_count is not None:
        return True
    return config.cat.active_ratio is not None and float(config.cat.active_ratio) < 1.0


def _cifar10_selected_cudnn_preferred(
    state: Mapping[str, Any], layer: nn.Conv2d, source_input: torch.Tensor,
) -> bool:
    """Choose the measured full-gradient route for convolution geometries it serves well."""

    ratio = state.get("cat_active_ratio")
    if ratio is None:
        return False
    ratio = float(ratio)
    if ratio >= 0.25:
        return True
    if int(source_input.size(1)) <= 3 and int(layer.out_channels) >= 64:
        return True
    return int(source_input.size(1)) >= 128 and int(source_input.size(2)) <= 8


def build_cifar10_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the ordinary CIFAR-10 ResNet-18 workload."""

    torch.use_deterministic_algorithms(bool(config.training.deterministic_algorithms))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    _require_cifar10_config(config)
    _seed_process(config)
    if not torch.cuda.is_available():
        raise CATConfigurationError("CIFAR10 ResNet-18 workloads require CUDA; CPU fallback is unsupported.")
    if torch.device(config.experiment.device).type != "cuda":
        raise CATConfigurationError("CIFAR10 ResNet-18 workloads require experiment.device='cuda'.")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        model_seed = derive_seed(int(config.experiment.seed), "model_initialisation")
        torch.manual_seed(model_seed)
        torch.cuda.manual_seed_all(model_seed)
        model = CIFAR10ResNet18().cuda()
    model.train()
    train_loader, evaluation_loader = build_cifar10_data(config)
    cat_enabled = config.cat is not None
    native_cat = cat_enabled and config.cat.compute_level == "cpp_kernel"
    baseline_cpp = not cat_enabled and config.control.kind == "baseline_cpp"
    exact_execution = cat_enabled or baseline_cpp
    planned_step_count = planned_steps(config, train_loader)
    snapshot_steps = {
        step: label for step, label in epoch_checkpoint_schedule(
            steps_per_epoch=len(train_loader), epochs=int(config.training.epochs)
        ).items() if step <= planned_step_count
    }
    event_capacity = resolve_ordinary_event_capacity(config, planned_step_count, snapshot_steps)
    geometry = None if cat_enabled else _baseline_geometry(model, config, model_name="CIFAR10ResNet18")
    parameter_pairs = parameter_offsets = component_ids = component_families = component_runs = forced_runs = ()
    parameter_spans = () if cat_enabled else tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries)
    surface = str(config.cat.selector["unit"]) if cat_enabled else geometry.metadata["surface"]
    coordinate_count = 0 if cat_enabled else int(geometry.total_coordinates)
    unit_ids: tuple[str, ...] = ()
    route_id = (
        CIFAR10_RESNET18_NATURAL_CAT_ROUTE_ID
        if native_cat and surface == "resnet_natural_component"
        else f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}"
    )
    runtime = None
    if cat_enabled:
        if native_cat:
            ensure_lowrank_extension_loaded()
    elif baseline_cpp:
        ensure_lowrank_extension_loaded()
    state: dict[str, Any] = {"route_id": route_id}
    if not cat_enabled:
        state["dense_values"] = torch.empty(
            geometry.total_coordinates,
            dtype=torch.float32,
            device="cuda",
        )
    if native_cat or baseline_cpp:
        batch_sizes = _cifar_training_batch_sizes(train_loader, int(config.data.batch_size))
        workspace, algorithms = _allocate_cifar10_cudnn_workspace(model, batch_sizes)
        state["cudnn_filter_workspace"] = workspace
        state["cudnn_filter_algorithms"] = algorithms
    native_residual_route = _cifar10_native_residual_route(
        config,
        native_cat=native_cat,
        surface=surface,
    )
    if native_residual_route:
        ensure_lowrank_extension_loaded()
        batch_capacity = config.data.batch_size
        site_shapes = ((64, 32, 32), (64, 32, 32), (128, 16, 16), (256, 8, 8), (512, 4, 4))
        sites: list[dict[str, torch.Tensor]] = []
        for channels, height, width in site_shapes:
            shape = (batch_capacity, channels, height, width)
            sites.append(
                {
                    "output": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "conv1": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "bn1": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "relu1": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "conv2": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "bn2": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "add": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "bn1_stats": torch.empty(2 * channels, dtype=torch.float32, device="cuda"),
                    "bn2_stats": torch.empty(2 * channels, dtype=torch.float32, device="cuda"),
                    "input_grad": torch.empty(shape, dtype=torch.float32, device="cuda"),
                    "backward_workspace": torch.empty(2 * batch_capacity * channels * height * width, device="cuda"),
                    "reduction_workspace": torch.empty(4 * channels, dtype=torch.float64, device="cuda"),
                }
            )
        state["native_residual"] = {
            "mask": torch.empty(5, dtype=torch.float32, device="cuda"),
            "element_count": torch.tensor(batch_capacity, dtype=torch.int64, device="cuda"),
            "fatal_status": torch.zeros((), dtype=torch.int32, device="cuda"),
            "sites": sites,
            "use_native_forward": True,
        }
    if baseline_cpp:
        state["native_values"] = torch.zeros(
            geometry.total_coordinates,
            dtype=torch.float32,
            device="cuda",
        )
    if baseline_cpp:
        state["native_control"] = build_native_full_control_state(
            config, model, geometry, device="cuda"
        )


    def bind_coordinates(pairs: tuple, offsets: tuple, ids: tuple, families: tuple, runs: tuple, forced: tuple) -> None:
        """Retain canonical coordinate objects and allocate counted mask storage once."""
        nonlocal parameter_pairs, parameter_offsets, component_ids, component_families, component_runs, forced_runs, parameter_spans, coordinate_count, unit_ids
        parameter_pairs, parameter_offsets = pairs, offsets
        component_ids, component_families, component_runs, forced_runs = ids, families, runs, forced
        coordinate_count = int(offsets[-1][1]) if offsets else 0
        unit_ids = tuple(str(value) for value in ids)
        state["coordinate_data"] = (pairs, offsets, ids, families, runs, forced)
        parameter_spans = tuple((name, start, stop) for (name, _), (start, stop) in zip(pairs, offsets, strict=True))
        if native_cat:
            _require_cifar10_cat_route(config, sum(len(range(*run)) for run in forced))
        if surface == "residual_block" and str(config.cat.closure) == "parameter":
            capacity = offsets[-1][1]
            state["residual_mask"] = torch.empty(5, dtype=torch.float32, device="cuda")
            state["mask_ordinals"] = torch.arange(capacity, device="cuda")
            state["mask_valid"] = torch.empty(capacity, dtype=torch.bool, device="cuda")
            state["mask_lower"] = torch.empty(capacity, dtype=torch.bool, device="cuda")
            state["mask_upper"] = torch.empty(capacity, dtype=torch.bool, device="cuda")
            state["mask_any"] = torch.empty((), dtype=torch.bool, device="cuda")
            state["mask_accum"] = torch.empty((), dtype=torch.bool, device="cuda")

    def data_to_device(batch: Any, *, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        inputs, target = batch
        return (
            inputs.to(device="cuda", dtype=torch.float32, non_blocking=True),
            target.to(device="cuda", dtype=torch.int64, non_blocking=True),
        )

    def forward(selection: Any, batch: tuple[torch.Tensor, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del step
        model.zero_grad(set_to_none=True)
        if not exact_execution:
            return model(batch[0]).contiguous()
        selected_unit_mask_device: torch.Tensor | None = None
        if surface == "residual_block" and str(config.cat.closure) == "parameter" and selection is not None:
            selected_unit_mask_device = _residual_mask_from_counted(
                state, selection.active_indices, selection.diagnostics.active_count_device, component_runs)
        native_state = state.get("native_residual")
        if native_state is not None:
            if selected_unit_mask_device is None:
                raise CATConfigurationError("Native residual parameter route requires a device unit mask.")
            native_state["mask"].copy_(selected_unit_mask_device)
            native_state["element_count"].fill_(int(batch[0].shape[0]))
            native_state["fatal_status"].zero_()
        if native_cat and native_state is None and surface == "residual_block":
            capture: dict[str, Any] = {
                "conv_sources": {},
                "batchnorm_sources": {},
                "batchnorm_exact": {},
                "linear_sources": {},
            }
            logits = model(batch[0], capture=capture)
            state["conv_sources"] = capture["conv_sources"]
            state["batchnorm_sources"] = capture["batchnorm_sources"]
            state["linear_sources"] = capture["linear_sources"]
            state["cifar10_exact"] = {
                "batchnorm": capture["batchnorm_exact"],
                "final_activation_shape": capture["final_activation_shape"],
                "logits": capture["logits"].detach().contiguous(),
            }
            state["target"] = batch[1]
            return logits
        return _forward_resnet18_with_exact_sources(
            model,
            batch[0],
            state,
            selected_unit_mask_device=selected_unit_mask_device,
            native_residual_state=native_state,
            retain_batchnorm_normalized=not (native_cat or baseline_cpp),
        )

    def loss(
        prediction: torch.Tensor,
        batch: tuple[torch.Tensor, torch.Tensor],
        *,
        step: int,
    ) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        state["target"] = batch[1].detach().contiguous()
        value = nn.functional.cross_entropy(prediction, batch[1])
        state["loss"] = value
        return value

    def acquire_exact(
        selection: Any,
        loss_value: torch.Tensor,
        *,
        step: int,
        exact_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return the acquire exact result for the supplied inputs."""
        if baseline_cpp:
            control = state["native_control"]
            values = exact_out if exact_out is not None else state["native_values"]
            _acquire_cifar10_native_exact(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=control.all_indices,
                active_count=control.all_count_device,
                fatal_selector_status=control.fatal_selector_status,
                fatal_estimator_status=control.fatal_estimator_status,
                loss_value=loss_value,
                exact_out=values,
                all_active_backend=True,
            )
            return None if exact_out is not None else values
        if not cat_enabled:
            del selection
            loss_value.backward()
            return _flatten_current_grads(model, geometry, state["dense_values"])
        if selection is None or exact_out is None:
            raise CATConfigurationError("CIFAR10 CAT acquisition requires counted selection and CAT-owned exact_out.")
        if native_cat:
            _acquire_cifar10_native_exact(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=selection.active_indices,
                active_count=selection.diagnostics.active_count_device,
                fatal_selector_status=state["cat_selector_status"],
                fatal_estimator_status=state["cat_estimator_status"],
                loss_value=loss_value,
                exact_out=exact_out,
                all_active_backend=_cifar10_native_backend_is_all_active(
                    config.cat, coordinate_count, step
                ),
            )
            return None
        values = exact_out
        _acquire_cifar10_tensor_exact(
            state=state,
            model=model,
            parameter_spans=parameter_spans,
            active_indices=selection.active_indices,
            active_count=selection.diagnostics.active_count_device,
            values=values,
        )
        return None if exact_out is not None else values

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del exact_active, estimate, step
        if runtime is None:
            return
        raise CATConfigurationError("CATStep owns optimiser preparation for CIFAR CAT execution.")

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if baseline_cpp:
            del selection, estimate
            flop_facts = apply_native_full_control(
                state["native_control"],
                exact_active,
                completed_optimizer_steps=int(step),
                planned_optimizer_steps=planned_step_count,
            )
            model.zero_grad(set_to_none=True)
            result = _StepResult(successful_commit=True, flop_facts=flop_facts)
            return result
        if runtime is not None:
            raise CATConfigurationError("CATStep owns optimiser updates for CIFAR CAT execution.")
        del estimate, step
        _apply_flat_update(model, geometry, exact_active, float(config.training.learning_rate))
        model.zero_grad(set_to_none=True)
        return _empty_update_result()

    def evaluator() -> dict[str, float]:
        """Return the evaluator result for the supplied inputs."""
        return dict(_evaluate(model, evaluation_loader, int(config.training.validation_max_batches)))

    cat_step = None
    if cat_enabled:
        def cat_forward(
            batch: tuple[torch.Tensor, torch.Tensor],
            *,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            step: int,
        ) -> torch.Tensor:
            """Return the cat forward result for the supplied inputs."""
            selection = SimpleNamespace(
                active_indices=active_indices,
                diagnostics=SimpleNamespace(active_count_device=active_count),
            )
            return forward(selection, batch, step=step)

        def cat_exact(
            loss_value: torch.Tensor,
            *,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            exact_out: torch.Tensor,
            step: int,
        ) -> None:
            """Return the cat exact result for the supplied inputs."""
            if str(config.cat.compute_level) == "tensor":
                if str(config.cat.closure) == "parameter":
                    _acquire_cifar10_tensor_parameter_exact(
                        state=state,
                        model=model,
                        parameter_spans=parameter_spans,
                        active_indices=active_indices,
                        active_count=active_count,
                        values=exact_out,
                        loss_value=loss_value,
                    )
                else:
                    _acquire_cifar10_tensor_exact(
                        state=state,
                        model=model,
                        parameter_spans=parameter_spans,
                        active_indices=active_indices,
                        active_count=active_count,
                        values=exact_out,
                    )
            else:
                all_active_backend = _cifar10_native_backend_is_all_active(
                    config.cat, coordinate_count, step
                )
                _acquire_cifar10_native_exact(
                    state=state,
                    model=model,
                    parameter_spans=parameter_spans,
                    active_indices=active_indices,
                    active_count=active_count,
                    fatal_selector_status=state["cat_selector_status"],
                    fatal_estimator_status=state["cat_estimator_status"],
                    loss_value=loss_value,
                    exact_out=exact_out,
                    all_active_backend=all_active_backend,
                )

        cat_step = build_public_cat_step(
            config=config,
            model=model,
            prepare_batch_fn=data_to_device,
            forward_fn=cat_forward,
            loss_fn=lambda prediction, batch, *, step: loss(prediction, batch, step=step),
            exact_fn=cat_exact,
            planned_steps=planned_step_count,
            bind_coordinate_data=bind_coordinates,
            recorder_factory=recorder_factory,
            event_capacity=event_capacity,
            setup_bindings=state,
        )
        runtime = cat_step

    if cat_step is not None:
        cat_optimiser = getattr(cat_step, "optimiser", None)
        if cat_optimiser is None:
            cat_optimiser = state["cat_optimiser"]
        model_provenance = _model_applier_provenance(model, cat_optimiser)
    elif baseline_cpp:
        model_provenance = _model_applier_provenance(model, state["native_control"].optimizer_applier)
    else:
        model_provenance = _sgd_geometry_provenance(model, geometry, float(config.training.learning_rate))
    model_provenance["model_forward_graph"] = _cifar_resnet18_graph_digest(model)
    workload = Workload(
        model=model,
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=evaluator,
        cat_step=cat_step,
        cat_recorder=state.get("cat_recorder"),
        native_control=state.get("native_control"),
        _model_provenance=model_provenance,
        step_flops=partial(
            _cifar_resnet_flop_provider,
            config=config,
            coordinate_count=coordinate_count,
            unit_ids=unit_ids,
            extension=None,
        ),
        metadata={
            "route_id": route_id,
            "vision_raw_data_identity": train_loader.vision_raw_data_identity,
            "cat_runtime": runtime,
            "config_path": config.source_config.as_posix(),
            "dataset_root": str(config.data.root),
            "prepared_manifest": str(config.data.prepared_manifest),
            "loss": config.training.loss,
            "update_rule": config.training.update_rule,
            "model": type(model).__name__,
            "unit_surface": surface,
            "natural_unit_count": len(component_ids) if cat_enabled else len(geometry.units),
        },
    )
    return _with_cifar10_checkpoints(config, workload)


def _with_cifar10_checkpoints(config: Any, workload: Workload, *, name_prefix: str = "cifar10_resnet18") -> Workload:
    """Attach the required epoch snapshots to an ordinary CIFAR trajectory."""

    evaluator = workload.evaluator
    if config.use_case.protocol_id == "cifar10_resnet18" and evaluator is not None:
        def evaluate_with_model_digest() -> dict[str, Any]:
            """Attach the current model state to the terminal quality result."""
            from experiments.outputs import state_digest

            metrics = dict(evaluator())
            metrics["model_state_sha256"] = state_digest(workload.model.state_dict())
            return metrics

        workload.evaluator = evaluate_with_model_digest

    full_schedule = epoch_checkpoint_schedule(
        steps_per_epoch=len(workload.train_loader),
        epochs=int(config.training.epochs),
    )
    max_steps = int(config.training.max_steps)
    if max_steps <= 0:
        schedule = full_schedule
    else:
        schedule = {
            step: checkpoint_id
            for step, checkpoint_id in full_schedule.items()
            if step <= max_steps
        }
        schedule = dict(sorted(schedule.items()))
    workload.snapshot_after_steps = schedule
    workload.snapshot_writer = scientific_snapshot_writer(
        config=config,
        model=workload.model,
        runtime_getter=lambda: workload.metadata.get("cat_runtime"),
        planned_optimizer_steps=vision_planned_steps(config, len(workload.train_loader)),
        name_prefix=name_prefix,
        evaluation_role_prefix=f"{name_prefix}_checkpoint",
    )
    workload.evaluate_after_training_range = _cifar10_checkpoint_evaluator(
        config=config,
        workload=workload,
        schedule=schedule,
    )
    return workload


def _cifar10_checkpoint_evaluator(
    *,
    config: Any,
    workload: Workload,
    schedule: Mapping[int, str],
) -> Any:
    """Evaluate each immutable CIFAR checkpoint after the training range."""

    def _evaluate_checkpoints(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Implement the evaluate checkpoints operation for the supplied inputs."""
        if not schedule:
            return {}
        result_root = Path(result_dir).resolve()
        snapshot_dir = (Path(result_dir) / "snapshots").resolve()
        if not snapshot_dir.is_relative_to(result_root):
            raise CATConfigurationError("CIFAR-10 checkpoint snapshot directory escapes result root.")
        index_path = Path(result_dir) / "snapshots" / "index.json"
        if not index_path.resolve().is_relative_to(snapshot_dir):
            raise CATConfigurationError("CIFAR-10 checkpoint index escapes snapshot directory.")
        expected = {label: step for step, label in schedule.items() if step <= completed_steps}
        if not expected and not path_is_file(index_path):
            return {}
        try:
            payload = read_snapshot_index(result_dir, verify_files=False)
        except ExistingResultError as exc:
            raise CATConfigurationError(f"CIFAR-10 checkpoint index is invalid: {exc}") from exc
        if not isinstance(payload, Mapping) or payload.get("format") != "cat_snapshot_index":
            raise CATConfigurationError("CIFAR-10 checkpoint index has invalid format.")
        rows = payload.get("snapshots")
        if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
            raise CATConfigurationError("CIFAR-10 checkpoint index has invalid rows.")
        if len(set(schedule.values())) != len(schedule):
            raise CATConfigurationError("CIFAR-10 checkpoint schedule has duplicate IDs.")
        found: dict[str, Mapping[str, Any]] = {}
        scheduled_ids = set(schedule.values())
        for row in rows:
            if "checkpoint_id" not in row:
                continue
            label = row["checkpoint_id"]
            if not isinstance(label, str) or label not in scheduled_ids or label in found:
                raise CATConfigurationError("CIFAR-10 checkpoint has unexpected or duplicate ID.")
            found[label] = row
        if set(expected) != set(found):
            raise CATConfigurationError("CIFAR-10 checkpoint index does not match the confirmed prefix.")
        completion_rows = tuple(found[label] for label, step in sorted(expected.items(), key=lambda item: item[1]))
        if not completion_rows:
            return {}
        provenance = getattr(terminal_metadata, "provenance", None)
        digest = provenance.get("resolved_toml_sha256") if isinstance(provenance, Mapping) else None
        if (not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise CATConfigurationError("CIFAR-10 checkpoint producer has invalid terminal digest.")
        source = getattr(config, "source_config", None)
        if not isinstance(source, (str, Path)) or not str(source):
            raise CATConfigurationError("CIFAR-10 checkpoint producer has invalid source config.")
        producer = {"producer_result": Path(result_dir).as_posix(),
                    "producer_config": Path(source).as_posix(),
                    "producer_resolved_toml_sha256": digest}
        for row in completion_rows:
            for field, value in producer.items():
                if row.get(field) != value:
                    raise CATConfigurationError(f"CIFAR-10 checkpoint producer mismatch for {field}.")
        paths: set[Path] = set()
        for row in completion_rows:
            label = row["checkpoint_id"]
            step = expected[label]
            for field in ("step", "completed_global_step", "completed_optimizer_steps"):
                if type(row.get(field)) is not int or row[field] != step:
                    raise CATConfigurationError(f"CIFAR-10 checkpoint {label} has invalid {field}.")
            epoch = int(label.removeprefix("epoch_"))
            for field in ("epoch", "snapshot_epoch"):
                if type(row.get(field)) is not int or row[field] != epoch:
                    raise CATConfigurationError(f"CIFAR-10 checkpoint {label} has invalid {field}.")
            path = row.get("path")
            if not isinstance(path, str) or not path or row.get("path") != path:
                raise CATConfigurationError(f"CIFAR-10 checkpoint {label} has invalid path.")
            relative = Path(path)
            resolved = (Path(result_dir) / relative).resolve()
            if relative.is_absolute() or not resolved.is_relative_to(snapshot_dir) or resolved in paths:
                raise CATConfigurationError(f"CIFAR-10 checkpoint {label} has invalid or duplicate path.")
            paths.add(resolved)
            if not path_is_file(resolved) or type(row.get("byte_length")) is not int:
                raise CATConfigurationError(f"CIFAR-10 checkpoint {label} has missing file evidence.")
            digest = row.get("sha256")
            if (os.stat(os_path(resolved)).st_size != row["byte_length"] or not isinstance(digest, str)
                    or digest != row.get("sha256") or sha256_file(resolved) != digest):
                raise CATConfigurationError(f"CIFAR-10 checkpoint {label} has invalid file evidence.")
        model = workload.model
        original_training = model.training
        original_state = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        try:
            quality_rows: dict[str, Mapping[str, Any]] = {}
            for completion in completion_rows:
                checkpoint_id = str(completion["checkpoint_id"])
                path = Path(result_dir) / str(completion["path"])
                with open(os_path(path), "rb") as stream:
                    snapshot_bytes = stream.read()
                if (len(snapshot_bytes) != completion["byte_length"]
                        or hashlib.sha256(snapshot_bytes).hexdigest() != completion["sha256"]):
                    raise CATConfigurationError(f"CIFAR-10 checkpoint {checkpoint_id} has invalid file evidence.")
                snapshot = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
                del snapshot_bytes
                if not isinstance(snapshot, Mapping):
                    raise CATConfigurationError("CIFAR-10 snapshot payload must be a mapping.")
                if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                    raise CATConfigurationError("CIFAR-10 snapshot format is unsupported.")
                if type(snapshot.get("step")) is not int or snapshot["step"] != expected[checkpoint_id]:
                    raise CATConfigurationError(f"CIFAR-10 checkpoint {checkpoint_id} has invalid payload step.")
                model_state = snapshot.get("model_state")
                if not isinstance(model_state, Mapping):
                    raise CATConfigurationError("CIFAR-10 snapshot lacks model_state.")
                model.load_state_dict(model_state, strict=True)
                metrics = _evaluate(
                    model,
                    workload.evaluation_loader,
                    int(config.training.validation_max_batches),
                )
                quality_rows[checkpoint_id] = {
                    "checkpoint_validation_cross_entropy": float(metrics["validation_cross_entropy"]),
                    "checkpoint_validation_accuracy": float(metrics["validation_accuracy"]),
                }
            return {
                "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                    completion_rows=completion_rows,
                    snapshot_index=payload,
                    quality_rows=quality_rows,
                )
            }
        finally:
            model.load_state_dict(original_state, strict=True)
            model.train(original_training)

    return _evaluate_checkpoints


def build_knowledge_distillation_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build the explicit teacher prerequisite or one seed-matched student row."""

    _require_cifar_extension_config(config, expected_protocol="cifar10_kd")
    if config.control is not None and config.control.kind == "teacher_prerequisite":
        return _build_cifar_teacher_workload(config)
    return _build_cifar_extension_workload(
        config,
        extension="knowledge_distillation",
        recorder_factory=recorder_factory,
    )


def _build_cifar_teacher_workload(config: Any) -> Workload:
    """Train the closed ResNet-34 prerequisite and emit its final scientific snapshot."""

    _require_cifar_teacher_config(config)
    require_cuda_config(config, "CIFAR-10 KD teacher prerequisite")
    seed_process(config)
    root_seed = int(config.experiment.seed)
    model_seed = derive_seed(root_seed, "teacher_initialisation")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(model_seed)
        torch.cuda.manual_seed_all(model_seed)
        model = CIFAR10ResNet34().cuda()
    model.train()
    train_loader, evaluation_loader = build_cifar10_data(
        config,
        order_domain="teacher_dataloader_order",
        augmentation_domain="teacher_cifar_augmentation",
    )
    geometry = _baseline_geometry(model, config, model_name="CIFAR10ResNet34")
    optimizer = ReferenceOptimiser(model, geometry, config, steps_per_epoch=len(train_loader))
    total_steps = planned_steps(config, train_loader)

    def data_to_device(batch: Any, *, step: int) -> dict[str, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        inputs, labels = batch
        return {
            "inputs": inputs.to(device="cuda", dtype=torch.float32, non_blocking=True),
            "labels": labels.to(device="cuda", dtype=torch.int64, non_blocking=True),
        }

    def forward(selection: Any, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del selection, step
        return model(batch["inputs"]).contiguous()

    def loss(prediction: torch.Tensor, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        return nn.functional.cross_entropy(prediction.float(), batch["labels"])

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int) -> torch.Tensor:
        """Return the acquire exact result for the supplied inputs."""
        del selection, step
        return dense_exact_gradients(model, loss_value, geometry)

    def prepare_optimizer_state(
        selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int
    ) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        del selection, estimate
        flop_facts = optimizer._apply_full(exact_active, step=step, planned_steps=total_steps)
        result = _StepResult(successful_commit=True, flop_facts=flop_facts)
        return result

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        return _evaluate(model, evaluation_loader, int(config.training.validation_max_batches))

    workload = Workload(
        model=model,
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=evaluator,
        _model_provenance=_model_reference_provenance(model, optimizer),
        step_flops=partial(
            _cifar_resnet_flop_provider,
            config=config,
            coordinate_count=int(geometry.total_coordinates),
            unit_ids=(),
            extension="teacher_prerequisite",
        ),
        metadata={
            "route_id": f"{config.use_case.protocol_id}__{config.control.kind}",
            "vision_raw_data_identity": train_loader.vision_raw_data_identity,
            "cat_runtime": None,
            "extension": "teacher_prerequisite",
            "reference_compute": "torch_dense_autograd",
            "rng_domains": {
                "initialisation": "teacher_initialisation",
                "epoch_order": "teacher_dataloader_order",
                "augmentation": "teacher_cifar_augmentation",
            },
            "rng": {
                "child_stream_domains": (
                    "teacher_initialisation",
                    "teacher_dataloader_order",
                    "teacher_cifar_augmentation",
                ),
            },
        },
    )
    return _with_cifar10_checkpoints(config, workload, name_prefix="cifar10_kd")


def build_loss_prioritised_sampling_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one arm of the fixed uniform/prioritized 2x2 design."""

    _require_cifar_extension_config(config, expected_protocol="cifar10_loss_sampling")
    return _build_cifar_extension_workload(
        config,
        extension="loss_sampling",
        recorder_factory=recorder_factory,
    )


def _build_cifar_extension_workload(
    config: Any,
    *,
    extension: str,
    recorder_factory: Any | None = None,
) -> Workload:
    """Implement the build cifar extension workload operation for the supplied inputs."""
    require_cuda_config(config, f"CIFAR-10 {extension}")
    seed_process(config)
    root_seed = int(config.experiment.seed)
    teacher: CIFAR10ResNet34 | None = None
    if extension == "knowledge_distillation" and config.protocol.values["objective"] == "knowledge_distillation":
        teacher = _load_verified_teacher(config)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(derive_seed(root_seed, "model_initialisation"))
        torch.cuda.manual_seed_all(derive_seed(root_seed, "model_initialisation"))
        model = CIFAR10ResNet18().cuda()
    model.train()

    objective: KnowledgeDistillationObjective | None = None
    sampling_controller: _CUDACIFARSamplingController | None = None
    cat_enabled = config.cat is not None
    baseline_cpp = not cat_enabled and config.control.kind == "baseline_cpp"
    _require_cifar_extension_native_ops(
        extension=extension,
        cat_enabled=cat_enabled,
        baseline_cpp=baseline_cpp,
    )
    if extension == "knowledge_distillation":
        objective = KnowledgeDistillationObjective(
            teacher=teacher,
            temperature=float(config.protocol.values["temperature"]),
            weight=float(config.protocol.values["kd_weight"]),
            label_smoothing=float(config.protocol.values["label_smoothing"]),
        )
        train_loader, evaluation_loader = build_cifar10_data(config)
    elif extension == "loss_sampling":
        train_loader, evaluation_loader, sampling_controller = _build_cuda_sampling_data(config)
    else:
        raise CATConfigurationError(f"Unknown CIFAR extension: {extension!r}.")

    sampling_schedule = (
        (int(sampling_controller.draws_per_epoch), int(config.data.batch_size),
         int(sampling_controller.example_count))
        if sampling_controller is not None else None
    )

    native_execution = cat_enabled or baseline_cpp
    geometry = None if cat_enabled else _baseline_geometry(model, config, model_name="CIFAR10ResNet18")
    parameter_pairs = () if cat_enabled else geometry.parameters
    parameter_offsets = () if cat_enabled else geometry.offsets
    component_ids = component_families = component_runs = forced_runs = ()
    parameter_spans = tuple((name, start, stop) for (name, _), (start, stop)
                            in zip(parameter_pairs, parameter_offsets, strict=True))
    coordinate_count = 0 if cat_enabled else int(geometry.total_coordinates)
    unit_ids: tuple[str, ...] = ()
    route_id = f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}"
    runtime = None
    optimizer = None
    total_steps = planned_steps(config, train_loader)
    if cat_enabled:
        if config.cat.compute_level != "cpp_kernel" or config.cat.closure != "gradient":
            raise CATConfigurationError(
                "CIFAR extension claim routes require gradient closure at compute_level='cpp_kernel'."
            )
    else:
        optimizer = ReferenceOptimiser(model, geometry, config, steps_per_epoch=len(train_loader))
    state: dict[str, Any] = {}
    if not cat_enabled:
        state["dense_values"] = torch.empty(
            geometry.total_coordinates,
            dtype=torch.float32,
            device="cuda",
        )
    if baseline_cpp:
        state["native_values"] = torch.zeros(
            geometry.total_coordinates, dtype=torch.float32, device="cuda"
        )
    if cat_enabled or baseline_cpp:
        batch_sizes = _cifar_training_batch_sizes(train_loader, int(config.data.batch_size))
        workspace, algorithms = _allocate_cifar10_cudnn_workspace(model, batch_sizes)
        state["cudnn_filter_workspace"] = workspace
        state["cudnn_filter_algorithms"] = algorithms
    if baseline_cpp:
        state["native_control"] = build_native_full_control_state(
            config, model, geometry, device="cuda"
        )

    def bind_coordinates(pairs: tuple, offsets: tuple, ids: tuple, families: tuple, runs: tuple, forced: tuple) -> None:
        """Retain the canonical six tuples before native acquisition setup."""
        nonlocal parameter_pairs, parameter_offsets, component_ids, component_families, component_runs, forced_runs, parameter_spans, coordinate_count, unit_ids
        parameter_pairs, parameter_offsets = pairs, offsets
        component_ids, component_families, component_runs, forced_runs = ids, families, runs, forced
        coordinate_count = int(offsets[-1][1]) if offsets else 0
        if config.cat is not None:
            state["cat_active_ratio"] = (
                float(config.cat.active_ratio)
                if config.cat.active_ratio is not None
                else (float(config.cat.active_count) / float(coordinate_count)
                      if config.cat.active_count is not None and coordinate_count > 0 else None)
            )
        unit_ids = tuple(str(value) for value in ids)
        state["coordinate_data"] = (pairs, offsets, ids, families, runs, forced)
        parameter_spans = tuple((name, start, stop) for (name, _), (start, stop)
                                in zip(pairs, offsets, strict=True))
        _require_cifar10_cat_route(config, sum(len(range(*run)) for run in forced))

    def data_to_device(batch: Any, *, step: int) -> dict[str, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        if sampling_controller is not None:
            if sampling_schedule is None:
                raise CATConfigurationError("CIFAR sampling schedule is unavailable.")
            _validate_cifar_sampling_descriptor(
                batch, step=step, draws_per_epoch=sampling_schedule[0], batch_size=sampling_schedule[1]
            )
            return sampling_controller.materialise(batch)
        inputs, labels = batch
        return {
            "inputs": inputs.to(device="cuda", dtype=torch.float32, non_blocking=True),
            "labels": labels.to(device="cuda", dtype=torch.int64, non_blocking=True),
        }

    def forward(selection: Any, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        del selection, step
        student_logits = (
            _forward_resnet18_with_exact_sources(
                model, batch["inputs"], state, retain_batchnorm_normalized=False)
            if native_execution
            else model(batch["inputs"]).contiguous()
        )
        if teacher is not None:
            with torch.inference_mode():
                state["teacher_logits"] = teacher(batch["inputs"]).detach()
        return student_logits

    def loss(prediction: torch.Tensor, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        state["target"] = batch["labels"]
        if objective is not None:
            teacher_logits = state.pop("teacher_logits", None)
            loss_value = objective(prediction, batch["labels"], teacher_logits=teacher_logits)
            if native_execution:
                state["cifar10_exact"]["logits_adjoint"] = objective.logits_adjoint(
                    prediction.detach(), batch["labels"], teacher_logits=teacher_logits)
            return loss_value
        per_example = nn.functional.cross_entropy(
            prediction.float(),
            batch["labels"],
            reduction="none",
            label_smoothing=0.1,
        )
        if sampling_controller is None:
            raise CATConfigurationError("Loss-sampling objective has no sampling controller.")
        if native_execution:
            state["cifar10_exact"]["logits_adjoint"] = _cross_entropy_logits_adjoint(
                prediction.detach(), batch["labels"], label_smoothing=0.1,
                sample_weight=batch["sample_weight"])
        sampling_controller.observe(batch["sampling_positions"], per_example)
        return (batch["sample_weight"] * per_example).mean()

    def acquire_exact(selection: Any, loss_value: torch.Tensor, *, step: int,
                      exact_out: torch.Tensor | None = None) -> torch.Tensor | None:
        """Return the acquire exact result for the supplied inputs."""
        if baseline_cpp:
            control = state["native_control"]
            values = exact_out if exact_out is not None else state["native_values"]
            _acquire_cifar10_native_exact(
                state=state,
                model=model,
                parameter_spans=parameter_spans,
                active_indices=control.all_indices,
                active_count=control.all_count_device,
                fatal_selector_status=control.fatal_selector_status,
                fatal_estimator_status=control.fatal_estimator_status,
                loss_value=loss_value,
                exact_out=values,
                all_active_backend=True,
            )
            return None if exact_out is not None else values
        if runtime is None:
            del selection
            return dense_exact_gradients(model, loss_value, geometry, out=state["dense_values"])
        if selection is None or exact_out is None:
            raise CATConfigurationError("CIFAR extension CAT acquisition requires counted selection and CAT-owned exact_out.")
        values = exact_out
        _acquire_cifar10_native_exact(
            state=state,
            model=model,
            parameter_spans=parameter_spans,
            active_indices=selection.active_indices,
            active_count=selection.diagnostics.active_count_device,
            fatal_selector_status=state["cat_selector_status"],
            fatal_estimator_status=state["cat_estimator_status"],
            loss_value=loss_value,
            exact_out=values,
            all_active_backend=_cifar10_native_backend_is_all_active(
                config.cat, coordinate_count, step
            ),
        )
        return None if exact_out is not None else values

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step
        if cat_enabled:
            raise CATConfigurationError("CATStep owns optimiser preparation for CIFAR extension CAT execution.")

    def apply_update(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> _StepResult:
        """Apply update to the supplied state."""
        if baseline_cpp:
            del selection, estimate
            flop_facts = apply_native_full_control(
                state["native_control"],
                exact_active,
                completed_optimizer_steps=int(step),
                planned_optimizer_steps=total_steps,
            )
            result = _StepResult(successful_commit=True, flop_facts=flop_facts)
            return result
        if runtime is None:
            assert optimizer is not None
            flop_facts = optimizer._apply_full(
                exact_active,
                step=step,
                planned_steps=total_steps,
            )
            result = _StepResult(successful_commit=True, flop_facts=flop_facts)
            return result
        raise CATConfigurationError("CATStep owns optimiser updates for CIFAR extension CAT execution.")

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        return _evaluate(model, evaluation_loader, int(config.training.validation_max_batches))

    cat_step = None
    if cat_enabled:
        def cat_forward(
            batch: Mapping[str, torch.Tensor],
            *,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            step: int,
        ) -> torch.Tensor:
            """Return the cat forward result for the supplied inputs."""
            del active_indices, active_count
            return forward(None, batch, step=step)

        def cat_exact(
            loss_value: torch.Tensor,
            *,
            active_indices: torch.Tensor,
            active_count: torch.Tensor,
            exact_out: torch.Tensor,
            step: int,
        ) -> None:
            """Return the cat exact result for the supplied inputs."""
            if str(config.cat.compute_level) == "tensor":
                _acquire_cifar10_tensor_exact(
                    state=state,
                    model=model,
                    parameter_spans=parameter_spans,
                    active_indices=active_indices,
                    active_count=active_count,
                    values=exact_out,
                )
            else:
                all_active_backend = _cifar10_native_backend_is_all_active(
                    config.cat, coordinate_count, step
                )
                _acquire_cifar10_native_exact(
                    state=state,
                    model=model,
                    parameter_spans=parameter_spans,
                    active_indices=active_indices,
                    active_count=active_count,
                    fatal_selector_status=state["cat_selector_status"],
                    fatal_estimator_status=state["cat_estimator_status"],
                    loss_value=loss_value,
                    exact_out=exact_out,
                    all_active_backend=all_active_backend,
                )

        cat_step = build_public_cat_step(
            config=config,
            model=model,
            prepare_batch_fn=data_to_device,
            forward_fn=cat_forward,
            loss_fn=lambda prediction, batch, *, step: loss(prediction, batch, step=step),
            exact_fn=cat_exact,
            planned_steps=total_steps,
            bind_coordinate_data=bind_coordinates,
            recorder_factory=recorder_factory,
            setup_bindings=state,
        )
        runtime = cat_step

    metadata: dict[str, Any] = {
        "route_id": route_id,
        "vision_raw_data_identity": train_loader.vision_raw_data_identity,
        "cat_runtime": runtime,
        "extension": extension,
        "reference_compute": (
            "native_all_active_exact"
            if baseline_cpp
            else "native_selected_activation_adjoint"
            if runtime
            else "torch_dense_autograd"
        ),
    }
    if teacher is not None:
        metadata.update(
            {
                "teacher_path": str(config.protocol.values["teacher_path"]),
                "teacher_sha256": str(config.protocol.values["teacher_sha256"]),
            }
        )
    if sampling_controller is not None:
        metadata["sampling_policy"] = sampling_controller.policy
        metadata["sampling_component"] = sampling_controller
        metadata["data_provenance"] = {"cifar_sampling_setup": sampling_controller.setup_record}
    if sampling_controller is not None:
        metadata["rng"] = _cifar_sampling_rng_metadata(
                                                        sampling_controller,
                                                        state.get("cat_selector") if cat_step is not None else None,
                                                        total_steps,
                                                        )
    else:
        rng_domains = ["model_initialisation", "dataloader_order", "cifar_augmentation"]
        if cat_enabled:
            rng_domains.append("selector")
        metadata["rng"] = {"child_stream_domains": tuple(rng_domains)}

    if cat_step is not None:
        cat_optimiser = getattr(cat_step, "optimiser", None)
        if cat_optimiser is None:
            cat_optimiser = state["cat_optimiser"]
        model_provenance = _model_applier_provenance(model, cat_optimiser)
    elif baseline_cpp:
        model_provenance = _model_applier_provenance(model, state["native_control"].optimizer_applier)
    else:
        model_provenance = _model_reference_provenance(model, optimizer)
    model_provenance["model_forward_graph"] = _cifar_resnet18_graph_digest(model)
    workload = Workload(
        model=model,
        train_loader=train_loader,
        evaluation_loader=evaluation_loader,
        data_to_device=data_to_device,
        forward=forward,
        loss=loss,
        acquire_exact=acquire_exact,
        prepare_optimizer_state=prepare_optimizer_state,
        apply_update=apply_update,
        evaluator=evaluator,
        cat_step=cat_step,
        cat_recorder=state.get("cat_recorder"),
        _model_provenance=model_provenance,
        native_control=state.get("native_control"),
        step_flops=partial(
            _cifar_resnet_flop_provider,
            config=config,
            coordinate_count=coordinate_count,
            unit_ids=unit_ids,
            extension=extension,
            sampling_schedule=sampling_schedule,
        ),
        completed_work_counts=(
            _cifar_sampling_work_counts if sampling_controller is not None else None
        ),
        metadata=metadata,
    )
    return _with_cifar10_checkpoints(config, workload, name_prefix=config.use_case.protocol_id)



def _cifar_sampling_rng_metadata(controller: Any, selector: Any | None, planned_steps: int) -> dict[str, Any]:
    """Describe the actual sampled source order, seed domains and bound selector."""

    seed = controller.root_seed
    common = {"status": "planned", "derivation_id": "CAT_SEED", "root_seed": seed}
    plans: dict[str, dict[str, Any]] = {
        "model_initialisation": {**common, "domain": "model_initialisation", "algorithm": "torch_manual_seed",
                                 "counter_rule": [], "derived_seed": derive_seed(seed, "model_initialisation")},
        "cifar_augmentation": {**common, "domain": "cifar_augmentation",
                               "algorithm": "sha256_cat_seed_philox4x32_10",
                               "counter_rule": ["epoch", "source_id", "transform_id"],
                               "source_order": "ascending_selected_source_id",
                               "source_count": controller.example_count, "epoch_count": controller.epoch_count,
                               "transforms": {"0": "crop_top_then_left", "1": "horizontal_flip"}},
    }
    if controller.policy == "uniform":
        plans["dataloader_order"] = {**common, "domain": "dataloader_order", "algorithm": "cuda_randperm",
                                     "counter_rule": ["epoch"], "epoch_count": controller.epoch_count,
                                     "source_order": "ascending_selected_source_id",
                                     "source_count": controller.example_count}
    else:
        plans["loss_sampler"] = {**common, "domain": "loss_sampler", "algorithm": "seeded_strict_fp64_cdf",
                                 "counter_rule": ["epoch", "draw_ordinal"],
                                 "epoch_count": controller.epoch_count,
                                 "draws_per_epoch": controller.draws_per_epoch,
                                 "tie_order": "ascending_source_id"}
    if selector is not None:
        if selector.root_seed != seed:
            raise CATConfigurationError("CIFAR sampling selector seed disagrees with its workload.")
        budget = resolve_coordinate_budget(selector.geometry, selector.active_ratio, selector.active_count)
        candidates = len(selector.geometry.candidate_indices)
        sparse_start = selector.warmup_steps if budget < candidates and selector.warmup_steps < planned_steps else None
        plans["selector"] = {**common, "domain": "selector", "algorithm": "bound_selector_engine",
                             "counter_rule": [0] if selector.selector_name == "cyclic" else ["step"],
                             "selector_name": selector.selector_name, "selector_unit": selector.selector_unit,
                             "coordinate_budget": budget, "candidate_coordinates": candidates,
                             "warmup_steps": selector.warmup_steps, "planned_steps": planned_steps,
                             "sparse_step_start": sparse_start,
                             "sparse_step_stop": planned_steps if sparse_start is not None else None}
    return {"child_stream_domains": tuple(plans), "child_stream_draw_plans": plans}


def _validate_cifar_sampling_descriptor(
        descriptor: Any, *, step: int, draws_per_epoch: int, batch_size: int,
        ) -> None:
    """Check a sampling descriptor against its immutable sequential step schedule."""
    if type(step) is not int or step < 0 or draws_per_epoch <= 0 or batch_size <= 0:
        raise CATConfigurationError("CIFAR sampling step schedule is invalid.")
    steps_per_epoch = (draws_per_epoch + batch_size - 1) // batch_size
    epoch, ordinal = divmod(step, steps_per_epoch)
    start = ordinal * batch_size
    expected = (epoch, start, min(start + batch_size, draws_per_epoch))
    if (not isinstance(descriptor, tuple) or len(descriptor) != 3
            or any(type(value) is not int for value in descriptor) or descriptor != expected):
        raise CATConfigurationError("CIFAR sampling descriptor disagrees with its step schedule.")


class _EpochBatchPlan:
    """Yield lightweight epoch/slice descriptors; all sampling stays in data_to_device."""

    def __init__(self, *, draws_per_epoch: int, batch_size: int) -> None:
        """Initialise the _EpochBatchPlan from the supplied arguments."""
        self.draws_per_epoch = int(draws_per_epoch)
        self.batch_size = int(batch_size)
        self._epoch = 0

    def __iter__(self) -> Any:
        """Implement the iter   operation for the supplied inputs."""
        epoch = self._epoch
        self._epoch += 1
        for start in range(0, self.draws_per_epoch, self.batch_size):
            yield (epoch, start, min(start + self.batch_size, self.draws_per_epoch))

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return math.ceil(self.draws_per_epoch / self.batch_size)


def _cifar_sampling_work_counts(batch: tuple[int, int, int] | Mapping[str, Any]) -> tuple[int, int]:
    """Return the realised examples represented by one CUDA sampling slice."""

    if isinstance(batch, Mapping):
        example_ids = batch.get("example_ids")
        if not isinstance(example_ids, torch.Tensor) or example_ids.ndim != 1:
            raise CATConfigurationError("Materialised CIFAR sampling batches require one-dimensional example_ids.")
        return int(example_ids.numel()), 0
    if len(batch) != 3:
        raise CATConfigurationError("CIFAR sampling batches require (epoch, start, stop).")
    _, start, stop = (int(value) for value in batch)
    if start < 0 or stop < start:
        raise CATConfigurationError("CIFAR sampling batch bounds are invalid.")
    return stop - start, 0


class _CUDACIFARSamplingController:
    """Setup-staged images, exact epoch draw law, augmentation and EMA state."""

    def __init__(self, config: Any, images: torch.Tensor, labels: torch.Tensor, source_ids: torch.Tensor) -> None:
        """Initialise the _CUDACIFARSamplingController from the supplied arguments."""
        if not torch.cuda.is_available():
            raise CATConfigurationError(
                "CUDA is required for CIFAR-10 loss sampling; CPU fallback is unsupported."
            )
        protocol = config.protocol if isinstance(config.protocol, Mapping) else config.protocol.values
        if not isinstance(protocol, Mapping):
            raise CATConfigurationError("CIFAR sampling protocol must be a validated mapping.")
        training = config.training
        epoch_count = (
            int(training["epochs"])
            if isinstance(training, Mapping)
            else int(training.epochs)
        )
        self.policy = str(protocol["sampler"])
        self.root_seed = int(config.experiment.seed)
        if (images.device.type != "cpu" or images.dtype != torch.uint8 or images.ndim != 4
                or labels.device.type != "cpu" or labels.dtype != torch.int64 or labels.ndim != 1
                or source_ids.device.type != "cpu" or source_ids.dtype != torch.int64 or source_ids.ndim != 1
                or source_ids.numel() == 0 or source_ids.numel() != images.shape[0]
                or source_ids.numel() != labels.numel() or not source_ids.is_contiguous()
                or bool(torch.any(source_ids < 0)) or bool(torch.any(source_ids >= 50_000))
                or bool(torch.any(source_ids[1:] <= source_ids[:-1]))):
            raise CATConfigurationError("CIFAR sampling requires ordered, unique source IDs aligned with data.")
        torch.cuda.synchronize()
        with _CIFARSetupTimer("image_label.elapsed_seconds") as image_timer:
            self.images = images.to(device="cuda", dtype=torch.uint8)
            self.labels = labels.to(device="cuda", dtype=torch.int64)
            torch.cuda.synchronize()
        torch.cuda.synchronize()
        with _CIFARSetupTimer("stable_ids.elapsed_seconds") as id_timer:
            self.source_ids = source_ids.to(device="cuda", dtype=torch.int64)
            torch.cuda.synchronize()
        self.mean = torch.tensor(
            CIFAR10_MEAN, dtype=torch.float32, device="cuda"
        )[None, :, None, None]
        self.std = torch.tensor(
            CIFAR10_STD, dtype=torch.float32, device="cuda"
        )[None, :, None, None]
        self.example_count = int(self.images.shape[0])
        self.batch_size = config.data.batch_size
        self.draws_per_epoch = (
            int(protocol["draws_per_epoch"])
            if self.policy == "loss_prioritised"
            else self.example_count
        )
        self.epoch_count = epoch_count
        torch.cuda.synchronize()
        with _CIFARSetupTimer("augmentation_plan.elapsed_seconds") as augmentation_timer:
            self.augmentation_top, self.augmentation_left, self.augmentation_flip = (
                _build_augmentation_plan(self.root_seed, self.epoch_count, self.source_ids)
            )
            torch.cuda.synchronize()
        self.uniform_epoch_seeds = tuple(
            derive_seed(self.root_seed, "dataloader_order", epoch)
            for epoch in range(self.epoch_count)
        )
        self.sampler = (
            LossPrioritisedSampler(
                example_count=self.example_count,
                beta=float(protocol["ema_beta"]),
                epsilon=float(protocol["epsilon"]),
                importance_gamma=float(protocol["importance_gamma"]),
                alpha=float(protocol["alpha"]),
                draws_per_epoch=int(protocol["draws_per_epoch"]),
                root_seed=self.root_seed,
                epoch_count=self.epoch_count,
                device="cuda",
                bin_probabilities=tuple(float(value) for value in protocol["bin_probabilities"]),
                initial_loss=float(protocol["initial_loss"]),
            )
            if self.policy == "loss_prioritised"
            else None
        )
        image_bytes = self.images.numel() * self.images.element_size()
        label_bytes = self.labels.numel() * self.labels.element_size()
        augmentation_bytes = sum(
                                tensor.numel() * tensor.element_size()
                                for tensor in (self.augmentation_top, self.augmentation_left, self.augmentation_flip)
                                )
        errors = [timer.error for timer in (image_timer, id_timer, augmentation_timer) if timer.error is not None]
        if self.sampler is not None and self.sampler.seed_table_error is not None:
            errors.append(self.sampler.seed_table_error)
        self.setup_record = {
                            "policy": self.policy,
                            "boundary": "host work and completed device operations",
                            "image_label": {"image_bytes": image_bytes, "label_bytes": label_bytes,
                                            "bytes": image_bytes + label_bytes,
                                            "elapsed_seconds": image_timer.elapsed_seconds,
                                            "transfer_occurred": True},
                            "seed_table": ({"status": "not_applicable"} if self.sampler is None
                                           else self.sampler.seed_table_setup),
                            "stable_ids": {"bytes": self.source_ids.numel() * self.source_ids.element_size(),
                                           "elapsed_seconds": id_timer.elapsed_seconds,
                                           "transfer_occurred": True},
                            "augmentation_plan": {"bytes": augmentation_bytes,
                                                  "elapsed_seconds": augmentation_timer.elapsed_seconds,
                                                  "transfer_occurred": False},
                            "measurement_errors": errors,
                            }
        self._prepared_epoch: int | None = None
        self._draw_ids = torch.empty(self.draws_per_epoch, dtype=torch.int64, device="cuda")
        self._draw_weights = torch.ones(self.draws_per_epoch, dtype=torch.float32, device="cuda")
        self.component_counters = {
            "bin_refreshes": 0,
            "sampled_ids": 0,
            "ema_observations": 0,
        }

    def materialise(self, descriptor: tuple[int, int, int]) -> dict[str, torch.Tensor]:
        """Return the materialise result for the supplied inputs."""
        epoch, start, stop = map(int, descriptor)
        if not 0 <= epoch < self.epoch_count:
            raise CATConfigurationError("CIFAR sampling epoch exceeds the setup plan.")
        if self._prepared_epoch != epoch:
            self._prepare_epoch(epoch)
        ids = self._draw_ids[start:stop]
        weights = self._draw_weights[start:stop]
        raw = self.images.index_select(0, ids).to(torch.float32).div_(255.0)
        padded = nn.functional.pad(raw, (4, 4, 4, 4), mode="reflect")
        patches = padded.unfold(2, 32, 1).unfold(3, 32, 1).permute(0, 2, 3, 1, 4, 5)
        top = self.augmentation_top[epoch].index_select(0, ids).to(torch.int64)
        left = self.augmentation_left[epoch].index_select(0, ids).to(torch.int64)
        batch_index = torch.arange(ids.numel(), dtype=torch.int64, device="cuda")
        augmented = patches[batch_index, top, left]
        flip = self.augmentation_flip[epoch].index_select(0, ids)
        augmented = torch.where(
            flip[:, None, None, None],
            augmented.flip(-1),
            augmented,
        )
        augmented = (augmented - self.mean) / self.std
        self.component_counters["sampled_ids"] += int(ids.numel())
        return {
            "inputs": augmented.contiguous(),
            "labels": self.labels.index_select(0, ids),
            "example_ids": self.source_ids.index_select(0, ids),
            "sampling_positions": ids,
            "sample_weight": weights,
        }

    def observe(self, example_ids: torch.Tensor, losses: torch.Tensor) -> None:
        """Return the observe result for the supplied inputs."""
        if self.sampler is not None:
            self.sampler.update(example_ids, losses)
            self.component_counters["ema_observations"] += int(example_ids.numel())

    def _prepare_epoch(self, epoch: int) -> None:
        """Implement the prepare epoch operation for the supplied inputs."""
        if self.sampler is not None:
            draw = self.sampler.draw_epoch(epoch)
            self._draw_ids.copy_(draw.example_ids)
            self._draw_weights.copy_(draw.importance_weights)
            self.component_counters["bin_refreshes"] += 1
        else:
            generator = torch.Generator(device="cuda")
            generator.manual_seed(self.uniform_epoch_seeds[epoch])
            self._draw_ids.copy_(torch.randperm(self.example_count, generator=generator, device="cuda"))
            self._draw_weights.fill_(1.0)
        self._prepared_epoch = epoch


def _build_cuda_sampling_data(config: Any) -> tuple[Any, Any, _CUDACIFARSamplingController]:
    # Reuse the ordinary verified evaluation loader; the training image array is
    # staged once on CUDA before the trajectory timer starts.
    """Implement the build cuda sampling data operation for the supplied inputs."""
    ordinary_train, evaluation_loader = build_cifar10_data(config)
    try:
        from torchvision import datasets
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("torchvision is required for CIFAR-10 loss sampling.") from exc
    try:
        dataset = datasets.CIFAR10(
            root=str(_cifar_data_path(config.data.root)), train=True, transform=None, download=False
        )
    except CATConfigurationError:
        raise
    except RuntimeError as exc:
        raise FileNotFoundError("Prepared real CIFAR-10 files are required for loss sampling.") from exc
    _require_cifar_split_size(dataset, "train", 50_000)
    reopened_identity = _verify_cifar_raw_data(config, train=dataset)
    if reopened_identity != ordinary_train.vision_raw_data_identity:
        raise CATConfigurationError("CIFAR10 reopened training identity does not match the original loader.")
    indices = subset_indices(
        config.data,
        "train_examples",
        len(dataset),
        root_seed=int(config.experiment.seed),
        domain="cifar10_loss_sampling_train",
    )
    sorted_indices = sorted(indices)
    images = torch.from_numpy(dataset.data[sorted_indices]).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor([dataset.targets[index] for index in sorted_indices], dtype=torch.int64)
    source_ids = torch.tensor(sorted_indices, dtype=torch.int64)
    controller = _CUDACIFARSamplingController(config, images, labels, source_ids)
    plan = _EpochBatchPlan(
        draws_per_epoch=controller.draws_per_epoch,
        batch_size=config.data.batch_size,
    )
    plan.vision_raw_data_identity = reopened_identity
    return plan, evaluation_loader, controller


def _build_augmentation_plan(
    root_seed: int,
    epoch_count: int,
    source_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve every crop/flip draw before timing and stage one immutable plan."""

    if not torch.cuda.is_available():
        raise CATConfigurationError(
            "CUDA is required for CIFAR-10 loss sampling; CPU fallback is unsupported."
        )
    if not 0 <= root_seed < 2**64 or not 0 < epoch_count <= 2**64:
        raise CATConfigurationError("CIFAR augmentation seed and epoch horizon are out of range.")
    example_count = source_ids.numel()
    top = torch.empty((epoch_count, example_count), dtype=torch.uint8, device="cuda")
    left = torch.empty_like(top)
    flip = torch.empty((epoch_count, example_count), dtype=torch.bool, device="cuda")
    for epoch in range(epoch_count):
        torch.ops.CAT.cifar_augmentation_plan_out(
            source_ids, root_seed & 0xffffffff, root_seed >> 32,
            epoch & 0xffffffff, epoch >> 32, top[epoch], left[epoch], flip[epoch],
        )
    return top, left, flip


def _balanced_bin_sizes(count: int, bins: int, device: torch.device) -> torch.Tensor:
    """Implement the balanced bin sizes operation for the supplied inputs."""
    quotient, remainder = divmod(int(count), int(bins))
    return torch.tensor(
        [quotient + (index < remainder) for index in range(bins)],
        dtype=torch.int64,
        device=device,
    )


def _verified_teacher_final_snapshot(
    config: Any, result_dir: Path, completed_steps: int, provenance: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, torch.Tensor]]:
    """Authenticate the final canonical teacher snapshot and its model state."""
    from ..outputs import state_digest
    from . import vision_config_steps_per_epoch

    epoch = int(config.training.epochs)
    step = vision_config_steps_per_epoch(config) * epoch
    if type(completed_steps) is not int or completed_steps != step:
        raise CATConfigurationError("KD teacher has not completed its final epoch.")
    resolved_digest = provenance.get("resolved_toml_sha256")
    source_digest = provenance.get("source_toml_sha256")
    for digest in (resolved_digest, source_digest):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise CATConfigurationError("KD teacher provenance digest is invalid.")
    source = Path(__file__).resolve().parents[3] / config.source_config
    if sha256_file(source) != source_digest or sha256_file(result_dir / "resolved.toml") != resolved_digest:
        raise CATConfigurationError("KD teacher configuration digest is invalid.")
    try:
        index = read_snapshot_index(result_dir)
    except ExistingResultError as exc:
        raise CATConfigurationError(f"KD teacher snapshot index is invalid: {exc}") from exc
    rows = index.get("snapshots") if isinstance(index, Mapping) else None
    if not isinstance(index, Mapping) or index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
        raise CATConfigurationError("KD teacher snapshot index is invalid.")
    label = f"epoch_{epoch}"
    matches = [row for row in rows if isinstance(row, Mapping) and row.get("checkpoint_id") == label]
    if len(matches) != 1:
        raise CATConfigurationError("KD teacher final snapshot is not unique.")
    row = matches[0]
    name = f"cifar10_kd_{label}"
    relative = f"snapshots/{name}_step_{step:012d}.pt"
    expected = {"path": relative, "path": relative, "name": name,
                "evaluation_role": f"cifar10_kd_checkpoint_{label}", "step": step,
                "epoch": epoch, "snapshot_epoch": epoch, "completed_global_step": step,
                "completed_optimizer_steps": step, "producer_config": Path(config.source_config).as_posix(),
                "producer_result": result_dir.as_posix(), "producer_resolved_toml_sha256": resolved_digest}
    if any(row.get(key) != value for key, value in expected.items()) or any(
            type(row.get(key)) is not int for key in
            ("step", "epoch", "snapshot_epoch", "completed_global_step", "completed_optimizer_steps")):
        raise CATConfigurationError("KD teacher final snapshot identity is invalid.")
    path = result_dir / relative
    snapshot_root = (result_dir / "snapshots").resolve()
    if (not snapshot_root.is_relative_to(result_dir.resolve())
            or not path.resolve().is_relative_to(snapshot_root)):
        raise CATConfigurationError("KD teacher snapshot path escapes its result.")
    with open(os_path(path), "rb") as stream:
        payload = stream.read()
    digest = hashlib.sha256(payload).hexdigest()
    if (type(row.get("byte_length")) is not int or row["byte_length"] <= 0
            or len(payload) != row["byte_length"] or row.get("sha256") != digest
            or row.get("sha256") != digest):
        raise CATConfigurationError("KD teacher final snapshot bytes are invalid.")
    snapshot = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (not isinstance(snapshot, Mapping) or snapshot.get("format_version") != "cat_scientific_snapshot_v1"
            or snapshot.get("name") != name or type(snapshot.get("step")) is not int
            or snapshot.get("step") != step or snapshot.get("evaluation_role") != expected["evaluation_role"]
            or not isinstance(snapshot.get("model_state"), Mapping)):
        raise CATConfigurationError("KD teacher snapshot payload is invalid.")
    state = snapshot["model_state"]
    computed_state_digest = state_digest(state)
    if row.get("model_state_sha256") != computed_state_digest:
        raise CATConfigurationError("KD teacher snapshot state digest is invalid.")
    return ({"path": relative, "byte_length": len(payload), "sha256": digest,
             "model_state_sha256": computed_state_digest, "source_config_sha256": source_digest,
             "producer_resolved_toml_sha256": resolved_digest,
             "final_successful_step_count": step, "epoch": epoch}, state)


def _teacher_final_provenance_matches(value: Any, expected: Mapping[str, Any]) -> bool:
    """Require exact final fields and strict integer types."""
    return (isinstance(value, Mapping) and set(value) == set(expected) and value == expected
            and all(type(value.get(key)) is int for key in ("byte_length", "final_successful_step_count", "epoch")))




def _teacher_final_validation_accuracy(
    summary: Mapping[str, Any],
    *,
    expected_steps: int,
) -> float:
    """Read the live terminal validation accuracy at the confirmed prefix."""

    final = summary.get("final_quality") if isinstance(summary, Mapping) else None
    if (not isinstance(final, Mapping) or type(final.get("completed_global_step")) is not int
            or final["completed_global_step"] != expected_steps or "validation_accuracy" not in final):
        raise CATConfigurationError("KD teacher prerequisite lacks final validation quality.")
    value = final["validation_accuracy"]
    if type(value) not in (int, float):
        raise CATConfigurationError("KD teacher final validation_accuracy is not numeric.")
    try:
        accuracy = float(value)
    except (OverflowError, ValueError) as exc:
        raise CATConfigurationError("KD teacher final validation_accuracy is not numeric.") from exc
    if not math.isfinite(accuracy):
        raise CATConfigurationError("KD teacher final validation_accuracy is not finite.")
    return accuracy


def _teacher_horizon_from_resolved_config(
    resolved: Mapping[str, Any],
    *,
    bounded: bool,
) -> tuple[int, int]:
    """Validate the producer shape and return its planned step and epoch horizon."""

    required_shape = (
        ("CAT", "enabled", False),
        ("control", "kind", "teacher_prerequisite"),
        ("data", "dataset", "CIFAR10"),
        ("data", "batch_size", 512),
        ("model", "name", "cifar_resnet34"),
        ("protocol", "card_id", "cifar10_kd"),
        ("protocol", "objective", "supervised"),
        ("protocol", "teacher_model", "cifar_resnet34"),
        ("protocol", "teacher_batch_size", 512),
        ("training", "loss", "cross_entropy"),
    )
    sections: dict[str, Mapping[str, Any]] = {}
    for section, key, expected in required_shape:
        value = resolved.get(section)
        if not isinstance(value, Mapping):
            raise CATConfigurationError(f"KD teacher producer shape lacks [{section}].")
        sections[section] = value
        if value.get(key) != expected:
            raise CATConfigurationError(
                f"KD teacher producer shape field {section}.{key} is invalid."
            )

    training = sections["training"]
    epochs = int(training.get("epochs", 0))
    max_steps = int(training.get("max_steps", 0))
    subset = sections["data"].get("subset")
    train_examples = 50_000
    if isinstance(subset, Mapping):
        train_examples = int(subset.get("train_examples", 0))
    producer_is_bounded = max_steps > 0 or epochs < 200
    if bounded != producer_is_bounded:
        branch = "bounded" if bounded else "paper"
        raise CATConfigurationError(
            f"KD {branch} consumer cannot use a {'bounded' if producer_is_bounded else 'paper'} producer."
        )
    if epochs < 1 or epochs > 200 or max_steps < 0 or train_examples < 1:
        raise CATConfigurationError("KD teacher producer horizon is invalid.")
    if not bounded:
        if epochs != 200 or max_steps != 0 or isinstance(subset, Mapping):
            raise CATConfigurationError("KD paper producer must retain the fixed 200-epoch horizon.")
        return 19_600, 200
    batch_size = int(sections["data"]["batch_size"])
    horizon = epochs * math.ceil(train_examples / batch_size)
    planned = min(max_steps, horizon) if max_steps > 0 else horizon
    return planned, epochs


def _load_verified_teacher(config: Any) -> CIFAR10ResNet34:
    """Verify the exact same-seed prerequisite result before constructing the student."""

    path = Path(config.protocol.values["teacher_path"])
    expected_digest = str(config.protocol.values["teacher_sha256"])
    if not path_is_file(path):
        raise FileNotFoundError(f"KD teacher snapshot is missing: {path.as_posix()}.")
    if path.parent.name != "snapshots":
        raise CATConfigurationError("KD teacher snapshot must be the indexed final prerequisite artifact.")
    result_dir = path.parent.parent.resolve()
    path = result_dir / "snapshots" / path.name
    index_path = result_dir / "snapshots" / "index.json"
    status_path = result_dir / "status.json"
    provenance_path = result_dir / "provenance.json"
    resolved_path = result_dir / "resolved.toml"
    summary_path = result_dir / "summary.json"
    required = (index_path, status_path, provenance_path, resolved_path, summary_path)
    if not all(candidate.is_file() for candidate in required):
        raise CATConfigurationError("KD teacher prerequisite provenance is incomplete.")

    status = load_ordinary_status(result_dir)
    if status.state != "completed":
        raise CATConfigurationError("KD teacher prerequisite result is not a valid completed run.")
    resolved_digest = sha256_file(resolved_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("resolved_toml_sha256") != resolved_digest:
        raise CATConfigurationError("KD teacher provenance resolved-config digest is invalid.")
    if int(provenance.get("seed", -1)) != int(config.experiment.seed):
        raise CATConfigurationError("KD teacher provenance seed does not match the student seed.")
    try:
        producer_resolved = tomllib.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CATConfigurationError("KD teacher resolved producer configuration is unreadable.") from exc
    if not isinstance(producer_resolved, Mapping):
        raise CATConfigurationError("KD teacher resolved producer configuration is invalid.")
    producer_experiment = producer_resolved.get("experiment")
    if not isinstance(producer_experiment, Mapping):
        raise CATConfigurationError("KD teacher producer experiment section is invalid.")
    if producer_experiment.get("seed") != int(config.experiment.seed):
        raise CATConfigurationError("KD teacher producer seed does not match the student seed.")
    bounded_consumer = any(
        part.casefold() in {"diagnostics", "test-suite"}
        for part in Path(config.source_config).parts
    )
    expected_steps, _ = _teacher_horizon_from_resolved_config(
        producer_resolved,
        bounded=bounded_consumer,
    )
    if int(getattr(status, "completed_global_step", -1)) != expected_steps - 1:
        raise CATConfigurationError("KD teacher status completed_global_step is invalid.")

    from ..config import validate_resolved_config

    source_config = provenance.get("source_config")
    if not isinstance(source_config, str):
        raise CATConfigurationError("KD teacher source configuration is invalid.")
    producer_config = validate_resolved_config(producer_resolved, source_config=Path(source_config))
    final, state = _verified_teacher_final_snapshot(producer_config, result_dir, expected_steps, provenance)
    if (not _teacher_final_provenance_matches(provenance.get("teacher_final_snapshot"), final)
            or final["sha256"] != expected_digest
            or path.resolve() != (result_dir / final["path"]).resolve()):
        raise CATConfigurationError("KD teacher final provenance does not match the bound snapshot.")

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CATConfigurationError("KD teacher final metrics are unreadable.") from exc
    _teacher_final_validation_accuracy(summary, expected_steps=expected_steps)

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        teacher_seed = derive_seed(int(config.experiment.seed), "teacher_initialisation")
        torch.manual_seed(teacher_seed)
        torch.cuda.manual_seed_all(teacher_seed)
        teacher = CIFAR10ResNet34()
    teacher.load_state_dict(state, strict=True)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher.cuda()


def _require_cifar_data_config(config: Any) -> None:
    """Implement the require cifar data config operation for the supplied inputs."""
    if config.data.dataset != "CIFAR10":
        raise CATConfigurationError("CIFAR-10 workloads require data.dataset='CIFAR10'.")
    if int(config.model.output_dim) != 10:
        raise CATConfigurationError("CIFAR-10 workloads require output_dim=10.")
    if config.training.precision.policy != "fp32":
        raise CATConfigurationError("CIFAR-10 workloads require FP32 precision.")


def _require_cifar_teacher_config(config: Any) -> None:
    """Enforce the closed prerequisite trajectory before allocating its graph."""

    if config.control is None or config.control.kind != "teacher_prerequisite":
        raise CATConfigurationError("KD teacher requires control.kind='teacher_prerequisite'.")
    if config.protocol is None or config.protocol.values["objective"] != "supervised":
        raise CATConfigurationError("KD teacher protocol.objective must be 'supervised'.")
    expected = {
        "model.name": (config.model.name, "cifar_resnet34"),
        "model.input_dim": (int(config.model.input_dim), 3072),
        "model.hidden_dims": (tuple(config.model.hidden_dims), (64, 128, 256, 512)),
        "model.activation": (config.model.activation, "relu"),
        "model.output_dim": (int(config.model.output_dim), 10),
        "model.bias": (bool(config.model.bias), True),
        "data.batch_size": (config.data.batch_size, 512),
        "training.loss": (config.training.loss, "cross_entropy"),
        "optimizer.rule": (config.optimizer.rule, "momentum"),
        "optimizer.learning_rate": (float(config.optimizer.learning_rate), 0.1),
        "optimizer.weight_decay": (float(config.optimizer.weight_decay), 5e-4),
        "optimizer.grad_clip_norm": (float(config.optimizer.grad_clip_norm), 0.0),
        "optimizer.lr_schedule.kind": (config.optimizer.lr_schedule.kind, "cosine"),
        "optimizer.lr_schedule.min_learning_rate": (
            float(config.optimizer.lr_schedule.min_learning_rate),
            1e-5,
        ),
        "training.precision.policy": (config.training.precision.policy, "fp32"),
        "optimizer.momentum": (float(config.optimizer.momentum or 0.0), 0.9),
        "optimizer.weight_decay_mode": (config.optimizer.weight_decay_mode, "coupled"),
        "optimizer.weight_decay_scope": (config.optimizer.weight_decay_scope, "all_trainable"),
        "optimizer.grad_clip_scope": (config.optimizer.grad_clip_scope, "none"),
        "training.deterministic_algorithms": (config.training.deterministic_algorithms, True),
    }
    mismatches = [
        f"{field}={actual!r} (expected {wanted!r})"
        for field, (actual, wanted) in expected.items()
        if actual != wanted
    ]
    epochs = int(config.training.epochs)
    max_steps = int(config.training.max_steps)
    if epochs < 1 or epochs > 200:
        mismatches.append(f"training.epochs={epochs!r} (expected an integer in [1, 200])")
    if max_steps < 0:
        mismatches.append(f"training.max_steps={max_steps!r} (expected a nonnegative integer)")
    if bool(config.training.allow_tf32):
        mismatches.append("training.allow_tf32=True (expected False)")
    if mismatches:
        raise CATConfigurationError("Invalid CIFAR KD teacher card: " + "; ".join(mismatches))


def _require_cifar_extension_config(config: Any, *, expected_protocol: str) -> None:
    """Implement the require cifar extension config operation for the supplied inputs."""
    _require_cifar_data_config(config)
    if config.use_case.protocol_id != expected_protocol:
        raise CATConfigurationError(
            f"Expected CIFAR extension protocol_id={expected_protocol!r}."
        )
    expected_name = {
        "cifar10_kd": "cifar10_kd",
        "cifar10_loss_sampling": "cifar10_loss_sampling",
    }[expected_protocol]
    if config.use_case.name != expected_name:
        raise CATConfigurationError(f"Expected use_case.name={expected_name!r}.")
    teacher_prerequisite = (
        expected_protocol == "cifar10_kd"
        and config.control is not None
        and config.control.kind == "teacher_prerequisite"
    )
    expected_model = "cifar_resnet34" if teacher_prerequisite else "cifar_resnet18"
    if config.model.name != expected_model:
        raise CATConfigurationError(
            f"CIFAR {expected_protocol} route requires model.name={expected_model!r}."
        )
    if config.protocol is None or config.protocol.values["card_id"] != expected_protocol:
        raise CATConfigurationError("CIFAR extension requires its validated protocol card.")
    if expected_protocol == "cifar10_kd":
        if not teacher_prerequisite and config.training.loss not in {
            "knowledge_distillation",
            "label_smoothed_cross_entropy",
        }:
            raise CATConfigurationError("KD rows require KD or label-smoothed supervised loss.")
    elif config.training.loss != "label_smoothed_cross_entropy":
        raise CATConfigurationError("Loss-sampling rows require label-smoothed cross-entropy.")

def _residual_mask_from_counted(state: dict[str, Any], active: torch.Tensor,
                              count: torch.Tensor, component_runs: tuple) -> torch.Tensor:
    """Write five component masks into setup-owned storage from the counted CUDA prefix."""
    torch.lt(state["mask_ordinals"], count, out=state["mask_valid"])
    for ordinal, runs in enumerate(component_runs):
        state["mask_accum"].zero_()
        for start, stop, stride in runs:
            if stride != 1:
                raise CATConfigurationError("Residual parameter runs must be contiguous.")
            torch.ge(active, start, out=state["mask_lower"])
            torch.lt(active, stop, out=state["mask_upper"])
            torch.logical_and(state["mask_lower"], state["mask_upper"], out=state["mask_lower"])
            torch.logical_and(state["mask_lower"], state["mask_valid"], out=state["mask_lower"])
            torch.any(state["mask_lower"], out=state["mask_any"])
            torch.logical_or(state["mask_accum"], state["mask_any"], out=state["mask_accum"])
        state["residual_mask"][ordinal].copy_(state["mask_accum"])
    return state["residual_mask"]


def _require_cifar10_cat_route(
    config: Any, forced_count: int
) -> None:
    """Implement the require cifar10 cat route operation for the supplied inputs."""
    cat = getattr(config, "cat", None)
    if cat is None:
        raise CATConfigurationError("CIFAR10 native CAT route requires CAT configuration.")
    route = (
        config.use_case.protocol_id,
        str(cat.selector["unit"]),
        str(cat.closure),
        str(cat.compute_level),
    )
    if route not in ALLOWED_CONDITIONS:
        raise CATConfigurationError(f"CIFAR10 native CAT route is unsupported: {route!r}.")
    selector_name = str(cat.selector["name"])
    if selector_name not in {
        "random_sparse_architectural",
        "max_var",
        "min_var",
        "cyclic",
    }:
        raise CATConfigurationError(
            "CIFAR10 native CAT route supports selector.name in "
            "{'random_sparse_architectural', 'max_var', 'min_var', 'cyclic'}."
        )
    if selector_name in {"max_var", "min_var"} and str(cat.estimator["name"]) != "lowrank_diagonal":
        raise CATConfigurationError(
            f"CIFAR10 {selector_name} selector requires an estimator with variance scores."
        )
    if forced_count == 0:
        raise CATConfigurationError("CIFAR10 native CAT route requires forced coordinates.")


def _forward_resnet18_with_exact_sources(
    model: CIFAR10ResNet18,
    inputs: torch.Tensor,
    state: dict[str, Any],
    *,
    selected_unit_mask_device: torch.Tensor | None = None,
    native_residual_state: dict[str, Any] | None = None,
    retain_batchnorm_normalized: bool = True,
    retain_block_state: bool = True,
) -> torch.Tensor:
    """Implement the forward resnet18 with exact sources operation for the supplied inputs."""
    conv_sources: dict[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]] = {}
    batchnorm_sources: dict[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]] = {}
    batchnorm_exact: dict[str, dict[str, torch.Tensor]] = {}
    block_states: list[dict[str, Any]] = []

    stem_conv = model.stem_conv(inputs)
    conv_sources["stem_conv"] = (inputs.detach().contiguous(), stem_conv)
    stem_bn = _batchnorm2d_forward_with_source(
        "stem_bn",
        model.stem_bn,
        stem_conv,
        batchnorm_sources,
        batchnorm_exact,
        retain_normalized=retain_batchnorm_normalized,
    )
    if not stem_bn.requires_grad:
        raise CATConfigurationError("CIFAR CAT exact acquisition requires a graph-backed stem output.")
    normalized, _ = batchnorm_sources["stem_bn"]
    batchnorm_sources["stem_bn"] = (normalized, torch.autograd.graph.get_gradient_edge(stem_bn))
    outputs = nn.functional.relu(stem_bn, inplace=True)
    for stage_index in range(1, 5):
        stage = getattr(model, f"stage{stage_index}")
        for block_index, block in enumerate(stage):
            outputs = _forward_block_with_exact_sources(
                block,
                outputs,
                f"stage{stage_index}.{block_index}",
                conv_sources,
                batchnorm_sources,
                batchnorm_exact,
                block_states,
                selected_unit_mask_device=selected_unit_mask_device,
                native_residual_state=native_residual_state,
                retain_batchnorm_normalized=retain_batchnorm_normalized,
                retain_block_state=retain_block_state,
            )
    pooled = outputs.mean(dim=(2, 3))
    logits = model.fc(pooled)
    state["conv_sources"] = conv_sources
    state["batchnorm_sources"] = batchnorm_sources
    state["linear_sources"] = {"fc": (pooled.detach().contiguous(), logits)}
    exact_state: dict[str, Any] = {
        "batchnorm": batchnorm_exact,
        "blocks": block_states,
        "final_activation_shape": tuple(int(dimension) for dimension in outputs.shape),
        "logits": logits.detach().contiguous(),
    }
    if retain_block_state:
        exact_state["stem_bn"] = stem_bn.detach().contiguous()
    state["cifar10_exact"] = exact_state
    return logits.contiguous()


def _forward_block_with_exact_sources(
    block: CIFAR10BasicBlock,
    inputs: torch.Tensor,
    prefix: str,
    conv_sources: dict[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]],
    batchnorm_sources: dict[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]] | None,
    batchnorm_exact: dict[str, dict[str, torch.Tensor]] | None,
    block_states: list[dict[str, Any]],
    *,
    selected_unit_mask_device: torch.Tensor | None = None,
    native_residual_state: dict[str, Any] | None = None,
    retain_batchnorm_normalized: bool = True,
    retain_block_state: bool = True,
) -> torch.Tensor:
    """Implement the forward block with exact sources operation for the supplied inputs."""
    unit_id = f"residual_block:{prefix.replace('.', ':')}"
    selected_identity = None
    if block.projection is None and selected_unit_mask_device is not None:
        ordinal = _RESIDUAL_PARAMETER_UNIT_ORDINALS.get(unit_id)
        if ordinal is None:
            raise CATConfigurationError(f"Unknown residual parameter unit {unit_id}.")
        selected_identity = selected_unit_mask_device[ordinal]
        if bool(selected_identity.item() == 0):
            return inputs
    if (
        block.projection is None
        and native_residual_state is not None
        and bool(native_residual_state.get("use_native_forward", False))
    ):
        ordinal = _RESIDUAL_PARAMETER_UNIT_ORDINALS.get(unit_id)
        if ordinal is None:
            raise CATConfigurationError(f"Unknown residual parameter unit {unit_id}.")
        buffers = native_residual_state["sites"][ordinal]
        state_buffers = {
            name: value.narrow(0, 0, inputs.size(0))
            if value.dim() == 4
            else value
            for name, value in buffers.items()
        }
        torch.ops.CAT.residual_block_forward_active_out(
            inputs,
            native_residual_state["mask"],
            ordinal,
            native_residual_state["element_count"],
            block.conv1.weight,
            block.bn1.weight,
            block.bn1.bias,
            block.bn1.running_mean,
            block.bn1.running_var,
            block.conv2.weight,
            block.bn2.weight,
            block.bn2.bias,
            block.bn2.running_mean,
            block.bn2.running_var,
            float(block.bn1.eps),
            float(block.bn1.momentum or 0.1),
            state_buffers["output"],
            state_buffers["conv1"],
            state_buffers["bn1"],
            state_buffers["relu1"],
            state_buffers["conv2"],
            state_buffers["bn2"],
            state_buffers["add"],
            state_buffers["bn1_stats"],
            state_buffers["bn2_stats"],
            native_residual_state["fatal_status"],
        )
        block.bn1.num_batches_tracked.add_(
            selected_unit_mask_device[ordinal].to(dtype=block.bn1.num_batches_tracked.dtype)
        )
        block.bn2.num_batches_tracked.add_(
            selected_unit_mask_device[ordinal].to(dtype=block.bn2.num_batches_tracked.dtype)
        )
        conv_sources[f"{prefix}.conv1"] = (
            inputs.detach().contiguous(), state_buffers["conv1"]
        )
        conv_sources[f"{prefix}.conv2"] = (
            state_buffers["relu1"], state_buffers["conv2"]
        )
        for name, source, output, stats, layer in (
            (f"{prefix}.bn1", state_buffers["conv1"], state_buffers["bn1"], state_buffers["bn1_stats"], block.bn1),
            (f"{prefix}.bn2", state_buffers["conv2"], state_buffers["bn2"], state_buffers["bn2_stats"], block.bn2),
        ):
            mean = stats[: layer.num_features].reshape(1, -1, 1, 1)
            invstd = stats[layer.num_features :].reshape(1, -1, 1, 1)
            batchnorm_sources[name] = (source, output)
            batchnorm_exact[name] = {"input": source, "mean": mean, "invstd": invstd}
        if retain_block_state:
            block_states.append(
                {
                    "activation_shape": tuple(int(dimension) for dimension in state_buffers["relu1"].shape),
                    "add": state_buffers["add"].detach().contiguous(),
                    "bn1": state_buffers["bn1"].detach().contiguous(),
                    "input_shape": tuple(int(dimension) for dimension in inputs.shape),
                    "input": inputs.detach().contiguous(),
                    "native_residual": True,
                    "prefix": prefix,
                    "site_ordinal": ordinal,
                }
            )
        return state_buffers["output"]
    if block.projection is None:
        shortcut = inputs
    else:
        projection_conv = block.projection[0](inputs)
        conv_sources[f"{prefix}.projection.0"] = (inputs.detach().contiguous(), projection_conv)
        shortcut = _batchnorm2d_forward_with_source(
            f"{prefix}.projection.1",
            block.projection[1],
            projection_conv,
            batchnorm_sources,
            batchnorm_exact,
            retain_normalized=retain_batchnorm_normalized,
        )
    conv1 = block.conv1(inputs)
    conv_sources[f"{prefix}.conv1"] = (inputs.detach().contiguous(), conv1)
    bn1 = _batchnorm2d_forward_with_source(
        f"{prefix}.bn1",
        block.bn1,
        conv1,
        batchnorm_sources,
        batchnorm_exact,
        retain_normalized=retain_batchnorm_normalized,
    )
    activation = nn.functional.relu(bn1, inplace=False)
    conv2 = block.conv2(activation)
    conv_sources[f"{prefix}.conv2"] = (activation.detach().contiguous(), conv2)
    bn2 = _batchnorm2d_forward_with_source(
        f"{prefix}.bn2",
        block.bn2,
        conv2,
        batchnorm_sources,
        batchnorm_exact,
        retain_normalized=retain_batchnorm_normalized,
    )
    residual_sum = bn2 + shortcut
    if retain_block_state:
        block_states.append(
            {
                "activation_shape": tuple(int(dimension) for dimension in activation.shape),
                "add": residual_sum.detach().contiguous(),
                "bn1": bn1.detach().contiguous(),
                "input_shape": tuple(int(dimension) for dimension in inputs.shape),
                "prefix": prefix,
            }
        )
    output = nn.functional.relu(residual_sum, inplace=False)
    if selected_identity is not None:
        output = torch.where(selected_identity != 0, output, inputs)
    return output


def _batchnorm2d_forward_with_source(
    name: str,
    layer: nn.BatchNorm2d,
    inputs: torch.Tensor,
    batchnorm_sources: dict[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]],
    batchnorm_exact: dict[str, dict[str, torch.Tensor]],
    *,
    retain_normalized: bool = True,
    graph_edge: bool = False,
) -> torch.Tensor:
    """Implement the batchnorm2d forward with source operation for the supplied inputs."""
    output, mean, invstd, reserve = torch.ops.aten.cudnn_batch_norm(
        inputs,
        layer.weight,
        layer.bias,
        layer.running_mean,
        layer.running_var,
        layer.training,
        layer.momentum,
        layer.eps,
    )
    if layer.training and layer.track_running_stats:
        layer.num_batches_tracked.add_(1)
    source_input = inputs.detach().contiguous()
    if batchnorm_sources is None or batchnorm_exact is None:
        return output
    mean = mean.reshape(1, -1, 1, 1)
    invstd = invstd.detach().reshape(1, -1, 1, 1).contiguous()
    normalized = ((inputs - mean) * invstd).detach().contiguous() if retain_normalized else source_input
    if batchnorm_sources is not None and batchnorm_exact is not None:
        batchnorm_sources[name] = (
            normalized,
            torch.autograd.graph.get_gradient_edge(output) if graph_edge else output,
        )
        batchnorm_exact[name] = {
            "input": source_input,
            "invstd": invstd,
            "mean": mean.detach().contiguous(),
            "normalized": normalized,
            "reserve": reserve,
        }
    return output


def _acquire_cifar10_native_exact(
    *,
    state: dict[str, Any],
    model: nn.Module,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    loss_value: torch.Tensor,
    exact_out: torch.Tensor,
    all_active_backend: bool = False,
) -> None:
    """Implement the acquire cifar10 native exact operation for the supplied inputs."""
    values = exact_out
    if active_indices.numel() == 0:
        return
    coordinate_count = parameter_spans[-1][2]
    conv_sources = state.get("conv_sources", {})
    batchnorm_sources = state.get("batchnorm_sources", {})
    linear_sources = state.get("linear_sources", {})
    native_source_names = {
        name
        for block_state in state.get("cifar10_exact", {}).get("blocks", ())
        if block_state.get("native_residual")
        for name in (
            f"{block_state['prefix']}.conv1",
            f"{block_state['prefix']}.conv2",
            f"{block_state['prefix']}.bn1",
            f"{block_state['prefix']}.bn2",
        )
    }
    source_names = tuple(
        name
        for name in (*conv_sources.keys(), *batchnorm_sources.keys(), *linear_sources.keys())
        if name not in native_source_names
    )
    if not source_names:
        raise CATConfigurationError("CIFAR10 CAT exact acquisition has no activation-gradient sources.")
    target = state.get("target")
    exact_state = state.get("cifar10_exact", {})
    if target is None or not exact_state:
        raise CATConfigurationError("CIFAR10 CAT exact acquisition requires logits and target state.")
    native_residual = state.get("native_residual")
    native_context = None
    if native_residual is not None:
        native_context = {
            "sites": native_residual["sites"],
            "mask": native_residual["mask"],
            "element_count": native_residual["element_count"],
            "fatal_status": fatal_selector_status,
            "fatal_estimator_status": fatal_estimator_status,
            "active_indices": active_indices,
            "active_count": active_count,
            "parameter_spans": parameter_spans,
            "coordinate_count": coordinate_count,
            "values": values,
        }
    if native_residual is None:
        if bool(state.get("use_explicit_activation_adjoint", False)):
            gradient_by_name = _cifar10_resnet18_activation_adjoint(
                model,
                exact_state,
                state["target"],
                conv_sources,
                fatal_status=fatal_selector_status,
                fatal_estimator_status=fatal_estimator_status,
            )
        else:
            gradient_by_name = _cifar10_graph_output_adjoint(
                loss_value,
                conv_sources=conv_sources,
                batchnorm_sources=batchnorm_sources,
                linear_sources=linear_sources,
            )
    else:
        with torch.no_grad():
            gradient_by_name = _cifar10_resnet18_activation_adjoint(
                model,
                exact_state,
                target,
                conv_sources,
                fatal_status=fatal_selector_status,
                fatal_estimator_status=fatal_estimator_status,
                native_context=native_context,
            )
    missing = tuple(name for name in source_names if name not in gradient_by_name)
    if missing:
        raise CATConfigurationError(f"CIFAR10 CAT exact acquisition missed adjoints for {missing!r}.")
    modules = dict(model.named_modules())
    for name, (source_input, _) in conv_sources.items():
        if name in native_source_names:
            continue
        layer = modules[name]
        weight_start, bias_start = _weight_bias_starts(parameter_spans, name, require_bias=False)
        workspace = state.get("cudnn_filter_workspace")
        algorithms = state.get("cudnn_filter_algorithms")
        if not isinstance(algorithms, Mapping):
            raise CATConfigurationError("CIFAR10 CAT requires setup-owned cuDNN algorithm resources.")
        algorithm = algorithms.get((name, int(source_input.size(0))))
        if all_active_backend and algorithm is not None:
            if not isinstance(workspace, torch.Tensor):
                raise CATConfigurationError("CIFAR10 all-active CAT requires setup-owned cuDNN workspace.")
            torch.ops.CAT.conv2d_all_active_cudnn_filter_gradient_values(
                source_input,
                gradient_by_name[name].contiguous(),
                layer.weight.detach().contiguous(),
                coordinate_count,
                weight_start,
                bias_start,
                layer.stride[0],
                layer.stride[1],
                layer.padding[0],
                layer.padding[1],
                layer.dilation[0],
                layer.dilation[1],
                layer.groups,
                layer.bias is not None,
                int(algorithm),
                fatal_selector_status,
                fatal_estimator_status,
                values,
                workspace,
            )
        elif (
            algorithm is not None
            and isinstance(workspace, torch.Tensor)
            and _cifar10_selected_cudnn_preferred(state, layer, source_input)
        ):
            torch.ops.CAT.conv2d_selected_cudnn_filter_gradient_values(
                source_input,
                gradient_by_name[name].contiguous(),
                layer.weight.detach().contiguous(),
                active_indices,
                active_count,
                coordinate_count,
                weight_start,
                bias_start,
                layer.stride[0],
                layer.stride[1],
                layer.padding[0],
                layer.padding[1],
                layer.dilation[0],
                layer.dilation[1],
                layer.groups,
                layer.bias is not None,
                int(algorithm),
                fatal_selector_status,
                fatal_estimator_status,
                values,
                workspace,
            )
        else:
            torch.ops.CAT.conv2d_selected_output_channel_backward_values(
                source_input,
                gradient_by_name[name].contiguous(),
                active_indices,
                active_count,
                coordinate_count,
                weight_start,
                bias_start,
                layer.out_channels,
                layer.kernel_size[0],
                layer.kernel_size[1],
                layer.stride[0],
                layer.stride[1],
                layer.padding[0],
                layer.padding[1],
                layer.dilation[0],
                layer.dilation[1],
                layer.groups,
                layer.bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
    for name in batchnorm_sources:
        if name in native_source_names:
            continue
        layer = modules[name]
        weight_start, bias_start = _weight_bias_starts(parameter_spans, name, require_bias=True)
        exact_source = exact_state["batchnorm"][name]
        if all_active_backend:
            torch.ops.CAT.batchnorm2d_all_active_backward_values(
                exact_source["input"],
                gradient_by_name[name].contiguous(),
                layer.weight.detach(),
                exact_source["mean"].reshape(-1),
                exact_source["invstd"].reshape(-1),
                exact_source["reserve"],
                coordinate_count,
                weight_start,
                bias_start,
                layer.num_features,
                layer.eps,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
        else:
            torch.ops.CAT.batchnorm2d_selected_affine_backward_values(
                exact_source["input"],
                gradient_by_name[name].contiguous(),
                exact_source["mean"].reshape(-1),
                exact_source["invstd"].reshape(-1),
                active_indices,
                active_count,
                coordinate_count,
                weight_start,
                bias_start,
                layer.num_features,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
    for name, (source_input, _) in linear_sources.items():
        layer = modules[name]
        weight_start, bias_start = _weight_bias_starts(parameter_spans, name, require_bias=True)
        if all_active_backend:
            torch.ops.CAT.linear_all_active_backward_values(
                source_input,
                gradient_by_name[name].contiguous(),
                coordinate_count,
                weight_start,
                bias_start,
                layer.bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
        else:
            torch.ops.CAT.linear_selected_backward_values(
                source_input,
                gradient_by_name[name].contiguous(),
                active_indices,
                active_count,
                coordinate_count,
                weight_start,
                bias_start,
                layer.out_features,
                layer.in_features,
                layer.bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
    return None


def _cifar10_graph_output_adjoint(
    loss_value: torch.Tensor,
    *,
    conv_sources: Mapping[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]],
    batchnorm_sources: Mapping[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]],
    linear_sources: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Return CAT upstream adjoints for each selected-operation output.

    Inputs are the graph-backed outputs saved during the CAT forward pass.
    The operation asks autograd only for activation and logits adjoints.
    Native CAT operations still calculate and write the selected parameter
    gradients into the compact CAT output.  Parameter gradients are never
    requested from autograd.
    """

    if not isinstance(loss_value, torch.Tensor) or not loss_value.requires_grad:
        raise CATConfigurationError(
            "CIFAR CAT exact acquisition requires a graph-backed loss for activation adjoints."
        )
    names: list[str] = []
    outputs: list[torch.Tensor | torch.autograd.graph.GradientEdge] = []
    for name, (_, output) in conv_sources.items():
        names.append(name)
        outputs.append(output)
    for name, (_, output) in batchnorm_sources.items():
        names.append(name)
        outputs.append(output)
    logits = linear_sources.get("fc")
    if logits is None:
        raise CATConfigurationError("CIFAR CAT exact acquisition requires the classifier output source.")
    names.append("fc")
    outputs.append(logits[1])
    if any(not isinstance(output, torch.autograd.graph.GradientEdge)
           and (not isinstance(output, torch.Tensor) or not output.requires_grad) for output in outputs):
        raise CATConfigurationError(
            "CIFAR CAT exact acquisition lost a graph-backed selected-operation output."
        )
    gradients = torch.autograd.grad(
        loss_value,
        tuple(outputs),
        retain_graph=False,
        allow_unused=False,
    )
    return dict(zip(names, gradients, strict=True))


def _acquire_cifar10_tensor_parameter_exact(
    *,
    state: dict[str, Any],
    model: CIFAR10ResNet18,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    values: torch.Tensor,
    active_count: torch.Tensor,
    loss_value: torch.Tensor,
) -> None:
    """Write active parameters from the graph that parameter closure executed."""

    positions = torch.arange(active_indices.numel(), device=active_indices.device, dtype=torch.int64)
    valid = positions < active_count
    selected_positions = torch.nonzero(valid, as_tuple=False).flatten()
    if selected_positions.numel() == 0:
        return
    exact_state = state.get("cifar10_exact", {})
    block_states = exact_state.get("blocks")
    if not isinstance(block_states, list):
        raise CATConfigurationError("CIFAR parameter closure requires executed block state.")
    executed_prefixes = tuple(str(row["prefix"]) for row in block_states)
    selected_names = (
        "stem_conv.weight",
        "stem_bn.weight",
        "stem_bn.bias",
        "fc.weight",
        "fc.bias",
    ) + tuple(
        name
        for name, _ in model.named_parameters()
        if any(name.startswith(f"{prefix}.") for prefix in executed_prefixes)
    )
    parameters = dict(model.named_parameters())
    names = tuple(name for name in selected_names if name in parameters)
    if not names or not loss_value.requires_grad:
        raise CATConfigurationError("CIFAR parameter closure requires a graph-backed loss.")
    gradients = torch.autograd.grad(
        loss_value,
        tuple(parameters[name] for name in names),
        retain_graph=False,
        allow_unused=False,
    )
    gradient_by_name = dict(zip(names, gradients, strict=True))
    selected_indices = active_indices[valid]
    gradients_by_span = {
        name: gradient.reshape(-1)
        for name, gradient in gradient_by_name.items()
    }
    for name, start, stop in parameter_spans:
        gradient = gradients_by_span.get(name)
        if gradient is None:
            continue
        mask = (selected_indices >= start) & (selected_indices < stop)
        values.index_copy_(
            0,
            selected_positions[mask],
            gradient.index_select(0, selected_indices[mask] - start),
        )


def _acquire_cifar10_tensor_exact(
    *,
    state: dict[str, Any],
    model: CIFAR10ResNet18,
    parameter_spans: tuple[tuple[str, int, int], ...],
    active_indices: torch.Tensor,
    values: torch.Tensor,
    active_count: torch.Tensor,
) -> None:
    """Write selected CIFAR gradients with PyTorch tensor algebra only."""

    exact_state = state.get("cifar10_exact", {})
    target = state.get("target")
    if target is None or not exact_state:
        raise CATConfigurationError("CIFAR10 tensor exact acquisition requires logits and target state.")
    conv_sources = state.get("conv_sources", {})
    batchnorm_sources = state.get("batchnorm_sources", {})
    linear_sources = state.get("linear_sources", {})
    if not conv_sources and not batchnorm_sources and not linear_sources:
        raise CATConfigurationError("CIFAR10 tensor exact acquisition has no graph sources.")
    fatal_status = state.get("cat_selector_status")
    if fatal_status is None:
        fatal_status = torch.zeros((), dtype=torch.int32, device=active_indices.device)
    gradient_by_name = _cifar10_resnet18_activation_adjoint(
        model,
        exact_state,
        target,
        conv_sources,
        fatal_status=fatal_status,
        use_native_input_adjoint=False,
    )
    modules = dict(model.named_modules())
    positions = torch.arange(active_indices.numel(), device=active_indices.device, dtype=torch.int64)
    valid = positions < active_count
    selected_indices = active_indices[valid]
    selected_positions = positions[valid]

    def selected_coordinates(start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the selected coordinates result for the supplied inputs."""
        mask = (selected_indices >= start) & (selected_indices < stop)
        return selected_indices[mask] - start, selected_positions[mask]

    def write_linear(name: str, source: torch.Tensor, gradient: torch.Tensor) -> None:
        """Write linear to the configured output."""
        layer = modules[name]
        weight_start, bias_start = _weight_bias_starts(parameter_spans, name, require_bias=True)
        weight_rows = int(layer.in_features)
        local_weight, output_weight = selected_coordinates(weight_start, bias_start)
        if local_weight.numel():
            rows, inverse = torch.unique_consecutive(
                torch.div(local_weight, weight_rows, rounding_mode="floor"),
                return_inverse=True,
            )
            row_gradient = gradient.index_select(1, rows).transpose(0, 1).matmul(source)
            values.index_copy_(
                0,
                output_weight,
                row_gradient[inverse].gather(1, torch.remainder(local_weight, weight_rows).view(-1, 1)).view(-1),
            )
        local_bias, output_bias = selected_coordinates(bias_start, bias_start + int(layer.out_features))
        if local_bias.numel():
            values.index_copy_(0, output_bias, gradient.sum(0).index_select(0, local_bias))

    def write_conv(name: str, source: torch.Tensor, gradient: torch.Tensor) -> None:
        """Write conv to the configured output."""
        layer = modules[name]
        weight_start, bias_start = _weight_bias_starts(parameter_spans, name, require_bias=False)
        row_width = int(layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1])
        weight_stop = weight_start + int(layer.out_channels * row_width)
        local_weight, output_weight = selected_coordinates(weight_start, weight_stop)
        if local_weight.numel():
            rows, inverse = torch.unique_consecutive(
                torch.div(local_weight, row_width, rounding_mode="floor"),
                return_inverse=True,
            )
            selected_gradient = gradient.index_select(1, rows)
            row_gradient = torch.nn.grad.conv2d_weight(
                source,
                (int(rows.numel()), int(layer.in_channels), int(layer.kernel_size[0]), int(layer.kernel_size[1])),
                selected_gradient,
                stride=layer.stride,
                padding=layer.padding,
                dilation=layer.dilation,
                groups=layer.groups,
            )
            values.index_copy_(
                0,
                output_weight,
                row_gradient.flatten(1)[inverse]
                .gather(1, torch.remainder(local_weight, row_width).view(-1, 1))
                .view(-1),
            )
        if layer.bias is not None:
            local_bias, output_bias = selected_coordinates(bias_start, bias_start + int(layer.out_channels))
            if local_bias.numel():
                values.index_copy_(0, output_bias, gradient.sum((0, 2, 3)).index_select(0, local_bias))

    def write_batchnorm(name: str, source: torch.Tensor, gradient: torch.Tensor) -> None:
        """Write batchnorm to the configured output."""
        layer = modules[name]
        weight_start, bias_start = _weight_bias_starts(parameter_spans, name, require_bias=True)
        local_weight, output_weight = selected_coordinates(weight_start, bias_start)
        if local_weight.numel():
            values.index_copy_(
                0,
                output_weight,
                (gradient * source).sum((0, 2, 3)).index_select(0, local_weight),
            )
        local_bias, output_bias = selected_coordinates(bias_start, bias_start + int(layer.num_features))
        if local_bias.numel():
            values.index_copy_(0, output_bias, gradient.sum((0, 2, 3)).index_select(0, local_bias))

    for name, (source, _) in conv_sources.items():
        write_conv(name, source, gradient_by_name[name].contiguous())
    for name, (source, _) in batchnorm_sources.items():
        write_batchnorm(name, source, gradient_by_name[name].contiguous())
    for name, (source, _) in linear_sources.items():
        write_linear(name, source, gradient_by_name[name].contiguous())


def _cifar10_resnet18_activation_adjoint(
    model: nn.Module,
    exact_state: Mapping[str, Any],
    target: torch.Tensor,
    conv_sources: Mapping[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]],
    fatal_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None = None,
    native_context: Mapping[str, Any] | None = None,
    use_native_input_adjoint: bool = True,
) -> dict[str, torch.Tensor]:
    """Implement the cifar10 resnet18 activation adjoint operation for the supplied inputs."""
    if not isinstance(model, CIFAR10ResNet18):
        raise CATConfigurationError("CIFAR10 native exact acquisition requires CIFAR10ResNet18.")
    logits = exact_state.get("logits")
    if logits is None:
        raise CATConfigurationError("CIFAR10 native exact acquisition requires stored logits.")
    gradient_by_name: dict[str, torch.Tensor] = {}
    logits_adjoint = exact_state.get("logits_adjoint")
    if logits_adjoint is None:
        logits_adjoint = _cross_entropy_logits_adjoint(logits, target)
    gradient_by_name["fc"] = logits_adjoint
    final_shape = tuple(int(dimension) for dimension in exact_state["final_activation_shape"])
    pooled_adjoint = _linear_input_adjoint(logits_adjoint, model.fc.weight)
    activation_adjoint = pooled_adjoint.reshape(pooled_adjoint.shape[0], pooled_adjoint.shape[1], 1, 1)
    activation_adjoint = activation_adjoint.expand(final_shape).mul(1.0 / float(final_shape[2] * final_shape[3]))
    modules = dict(model.named_modules())
    for block_state in reversed(exact_state["blocks"]):
        block = modules[str(block_state["prefix"])]
        if not isinstance(block, CIFAR10BasicBlock):
            raise CATConfigurationError("CIFAR10 exact state references a non-basic-block module.")
        if block_state.get("native_residual"):
            if native_context is None:
                raise CATConfigurationError("Native residual state requires a native acquisition context.")
            ordinal = int(block_state["site_ordinal"])
            buffers = native_context["sites"][ordinal]
            input_view = block_state["input"]
            state_buffers = {
                name: value.narrow(0, 0, input_view.size(0))
                if value.dim() == 4
                else value
                for name, value in buffers.items()
            }
            conv1_weight_start, _ = _weight_bias_starts(
                native_context["parameter_spans"], f"{block_state['prefix']}.conv1", require_bias=False
            )
            conv2_weight_start, _ = _weight_bias_starts(
                native_context["parameter_spans"], f"{block_state['prefix']}.conv2", require_bias=False
            )
            bn1_weight_start, bn1_bias_start = _weight_bias_starts(
                native_context["parameter_spans"], f"{block_state['prefix']}.bn1", require_bias=True
            )
            bn2_weight_start, bn2_bias_start = _weight_bias_starts(
                native_context["parameter_spans"], f"{block_state['prefix']}.bn2", require_bias=True
            )
            torch.ops.CAT.residual_block_backward_values_out(
                activation_adjoint.contiguous(),
                input_view,
                native_context["mask"],
                ordinal,
                native_context["element_count"],
                block.conv1.weight,
                block.conv2.weight,
                block.bn1.weight,
                block.bn2.weight,
                state_buffers["conv1"],
                state_buffers["bn1"],
                state_buffers["relu1"],
                state_buffers["conv2"],
                state_buffers["bn2"],
                state_buffers["add"],
                state_buffers["bn1_stats"],
                state_buffers["bn2_stats"],
                native_context["active_indices"],
                native_context["active_count"],
                native_context["coordinate_count"],
                conv1_weight_start,
                conv2_weight_start,
                bn1_weight_start,
                bn1_bias_start,
                bn2_weight_start,
                bn2_bias_start,
                state_buffers["backward_workspace"],
                state_buffers["reduction_workspace"],
                state_buffers["input_grad"],
                native_context["values"],
                native_context["fatal_status"],
                native_context["fatal_estimator_status"],
            )
            activation_adjoint = state_buffers["input_grad"]
        else:
            activation_adjoint = _cifar10_basic_block_input_adjoint(
                block,
                block_state,
                exact_state["batchnorm"],
                conv_sources,
                gradient_by_name,
                activation_adjoint.contiguous(),
                fatal_status=fatal_status,
                fatal_estimator_status=fatal_estimator_status,
                use_native_input_adjoint=use_native_input_adjoint,
            )
    stem_bn_adjoint = _relu_adjoint(activation_adjoint, exact_state["stem_bn"])
    gradient_by_name["stem_bn"] = stem_bn_adjoint
    gradient_by_name["stem_conv"] = _batchnorm2d_input_adjoint(
        stem_bn_adjoint,
        exact_state["batchnorm"]["stem_bn"],
        model.stem_bn.weight,
        fatal_selector_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    return gradient_by_name


def _cifar10_basic_block_input_adjoint(
    block: CIFAR10BasicBlock,
    block_state: Mapping[str, Any],
    batchnorm_exact: Mapping[str, Mapping[str, torch.Tensor]],
    conv_sources: Mapping[str, tuple[torch.Tensor, torch.Tensor | torch.autograd.graph.GradientEdge]],
    gradient_by_name: dict[str, torch.Tensor],
    output_adjoint: torch.Tensor,
    *,
    fatal_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    use_native_input_adjoint: bool = True,
) -> torch.Tensor:
    """Implement the cifar10 basic block input adjoint operation for the supplied inputs."""
    prefix = str(block_state["prefix"])
    add_adjoint = _relu_adjoint(output_adjoint, block_state["add"])
    gradient_by_name[f"{prefix}.bn2"] = add_adjoint
    conv2_adjoint = _batchnorm2d_input_adjoint(
        add_adjoint,
        batchnorm_exact[f"{prefix}.bn2"],
        block.bn2.weight,
        fatal_selector_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    gradient_by_name[f"{prefix}.conv2"] = conv2_adjoint
    activation_adjoint = _conv2d_input_adjoint(
        conv_sources[f"{prefix}.conv2"][0].shape,
        block.conv2,
        conv2_adjoint,
        fatal_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    bn1_adjoint = _relu_adjoint(activation_adjoint, block_state["bn1"])
    gradient_by_name[f"{prefix}.bn1"] = bn1_adjoint
    conv1_adjoint = _batchnorm2d_input_adjoint(
        bn1_adjoint,
        batchnorm_exact[f"{prefix}.bn1"],
        block.bn1.weight,
        fatal_selector_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    gradient_by_name[f"{prefix}.conv1"] = conv1_adjoint
    input_adjoint = _conv2d_input_adjoint(
        block_state["input_shape"],
        block.conv1,
        conv1_adjoint,
        fatal_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    if block.projection is None:
        return input_adjoint.add(add_adjoint).contiguous()
    gradient_by_name[f"{prefix}.projection.1"] = add_adjoint
    projection_conv_adjoint = _batchnorm2d_input_adjoint(
        add_adjoint,
        batchnorm_exact[f"{prefix}.projection.1"],
        block.projection[1].weight,
        fatal_selector_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    gradient_by_name[f"{prefix}.projection.0"] = projection_conv_adjoint
    projection_input_adjoint = _conv2d_input_adjoint(
        block_state["input_shape"],
        block.projection[0],
        projection_conv_adjoint,
        fatal_status=fatal_status,
        fatal_estimator_status=fatal_estimator_status,
        use_native=use_native_input_adjoint,
    )
    return input_adjoint.add(projection_input_adjoint).contiguous()


def _linear_input_adjoint(grad_output: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Implement the linear input adjoint operation for the supplied inputs."""
    return grad_output.matmul(weight.detach()).contiguous()


def _relu_adjoint(grad_output: torch.Tensor, activation_source: torch.Tensor) -> torch.Tensor:
    """Implement the relu adjoint operation for the supplied inputs."""
    return grad_output.mul(activation_source.gt(0).to(dtype=grad_output.dtype)).contiguous()


def _batchnorm2d_input_adjoint(
    grad_output: torch.Tensor,
    exact_source: Mapping[str, torch.Tensor],
    weight: torch.Tensor,
    *,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    use_native: bool,
) -> torch.Tensor:
    """Implement the batchnorm2d input adjoint operation for the supplied inputs."""
    if use_native:
        if fatal_estimator_status is None:
            raise CATConfigurationError("Native BatchNorm adjoint requires both CAT latches.")
        output = torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        torch.ops.CAT.batchnorm2d_input_adjoint_out(
            exact_source["input"], grad_output.contiguous(), weight.detach().contiguous(),
            exact_source["mean"].reshape(-1), exact_source["invstd"].reshape(-1),
            fatal_selector_status, fatal_estimator_status, output,
        )
        return output
    if "reserve" in exact_source:
        input_adjoint, _, _ = torch.ops.aten.cudnn_batch_norm_backward(
            exact_source["input"],
            grad_output.contiguous(),
            weight.detach(),
            None,
            None,
            exact_source["mean"],
            exact_source["invstd"].reshape(-1),
            1e-5,
            exact_source["reserve"],
        )
        return input_adjoint.contiguous()
    normalized = exact_source["normalized"]
    invstd = exact_source["invstd"]
    channel_count = int(grad_output.shape[1])
    element_count = float(grad_output.numel() // channel_count)
    scaled = grad_output.mul(weight.detach().reshape(1, channel_count, 1, 1))
    scaled_sum = scaled.sum(dim=(0, 2, 3), keepdim=True)
    scaled_normalized_sum = scaled.mul(normalized).sum(dim=(0, 2, 3), keepdim=True)
    return (
        scaled.sub(scaled_sum.mul(1.0 / element_count))
        .sub(normalized.mul(scaled_normalized_sum).mul(1.0 / element_count))
        .mul(invstd)
        .contiguous()
    )


def _conv2d_input_adjoint(
    input_shape: Sequence[int],
    layer: nn.Conv2d,
    grad_output: torch.Tensor,
    *,
    fatal_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    use_native: bool = True,
) -> torch.Tensor:
    """Implement the conv2d input adjoint operation for the supplied inputs."""
    output_shape = tuple(int(dimension) for dimension in input_shape)
    if not use_native:
        return torch.nn.grad.conv2d_input(
            output_shape,
            layer.weight.detach(),
            grad_output.contiguous(),
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            groups=layer.groups,
        ).contiguous()
    output = torch.empty(output_shape, dtype=grad_output.dtype, device=grad_output.device)
    if fatal_estimator_status is None:
        raise CATConfigurationError("Native Conv2d adjoint requires both CAT latches.")
    torch.ops.CAT.conv2d_input_adjoint_out(
        grad_output.contiguous(),
        layer.weight.detach(),
        output_shape[0],
        output_shape[1],
        output_shape[2],
        output_shape[3],
        layer.stride[0],
        layer.stride[1],
        layer.padding[0],
        layer.padding[1],
        layer.dilation[0],
        layer.dilation[1],
        layer.groups,
        fatal_status,
        fatal_estimator_status,
        output,
    )
    return output.contiguous()


def _weight_bias_starts(
    parameter_spans: tuple[tuple[str, int, int], ...],
    layer_name: str,
    *,
    require_bias: bool,
) -> tuple[int, int]:
    """Implement the weight bias starts operation for the supplied inputs."""
    spans = {name: (start, stop) for name, start, stop in parameter_spans}
    weight = spans.get(f"{layer_name}.weight")
    if weight is None:
        raise CATConfigurationError(f"Missing parameter-map weight span for {layer_name}.")
    bias = spans.get(f"{layer_name}.bias")
    if bias is None:
        if require_bias:
            raise CATConfigurationError(f"Missing parameter-map bias span for {layer_name}.")
        return int(weight[0]), int(weight[1])
    return int(weight[0]), int(bias[0])


class _SeededCIFAR10TrainTransform:
    """Seed crop and flip from the configured CIFAR augmentation stream."""

    def __init__(self, root_seed: int, *, domain: str = "cifar_augmentation") -> None:
        """Initialise the _SeededCIFAR10TrainTransform from the supplied arguments."""
        self.root_seed = int(root_seed)
        self.domain = str(domain)

    def __call__(self, image: Any, *, example_id: int, epoch: int) -> torch.Tensor:
        """Implement the call   operation for the supplied inputs."""
        from torchvision.transforms import functional as transform_functional

        image = transform_functional.pad(image, 4, padding_mode="reflect")
        crop_generator = torch.Generator()
        crop_generator.manual_seed(
            _derive_seed(self.root_seed, self.domain, epoch, example_id, 0)
        )
        top = int(torch.randint(0, 9, (1,), generator=crop_generator).item())
        left = int(torch.randint(0, 9, (1,), generator=crop_generator).item())
        image = transform_functional.crop(image, top, left, 32, 32)
        flip_generator = torch.Generator()
        flip_generator.manual_seed(
            _derive_seed(self.root_seed, self.domain, epoch, example_id, 1)
        )
        if float(torch.rand((), generator=flip_generator).item()) < 0.5:
            image = transform_functional.hflip(image)
        tensor = transform_functional.to_tensor(image)
        return transform_functional.normalize(tensor, CIFAR10_MEAN, CIFAR10_STD)


class _EpochIndexedDataset:
    """Expose stable CIFAR example IDs and the current DataLoader epoch."""

    def __init__(
        self,
        dataset: Any,
        transform: _SeededCIFAR10TrainTransform,
        *,
        indices: Sequence[int],
    ) -> None:
        """Initialise the _EpochIndexedDataset from the supplied arguments."""
        self.dataset = dataset
        self.transform = transform
        self.indices = tuple(int(index) for index in indices)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set epoch on the current state."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return len(self.indices)

    def __getitem__(self, index: int | tuple[int, int]) -> tuple[torch.Tensor, int]:
        """Implement the getitem   operation for the supplied inputs."""
        if isinstance(index, tuple):
            epoch, local_index = index
        else:
            epoch, local_index = self.epoch, index
        example_id = self.indices[int(local_index)]
        image, target = self.dataset[example_id]
        return self.transform(image, example_id=example_id, epoch=int(epoch)), int(target)


class _EpochIndexSampler:
    """Yield seeded local indices tagged with the epoch consumed by workers."""

    def __init__(self, count: int, *, root_seed: int, order_domain: str) -> None:
        """Initialise the _EpochIndexSampler from the supplied arguments."""
        if count < 0:
            raise CATConfigurationError("Epoch sampler count must be nonnegative.")
        self.count = int(count)
        self.root_seed = int(root_seed)
        self.order_domain = str(order_domain)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch whose deterministic order the next iterator emits."""

        self.epoch = int(epoch)

    def __iter__(self) -> Any:
        """Yield `(epoch, local_index)` pairs in the declared seeded order."""

        generator = torch.Generator(device="cpu")
        generator.manual_seed(_derive_seed(self.root_seed, self.order_domain, self.epoch))
        order = torch.randperm(self.count, generator=generator).tolist()
        return iter((self.epoch, int(index)) for index in order)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return self.count


class _EpochAwareDataLoader:
    """Increment the wrapped dataset epoch once for each training iterator."""

    def __init__(
        self,
        dataset: _EpochIndexedDataset,
        *args: Any,
        root_seed: int,
        order_domain: str,
        **kwargs: Any,
    ) -> None:
        """Initialise the _EpochAwareDataLoader from the supplied arguments."""
        from torch.utils.data import DataLoader

        self.dataset = dataset
        self.root_seed = int(root_seed)
        self.order_domain = str(order_domain)
        self._sampler = _EpochIndexSampler(
            len(dataset),
            root_seed=self.root_seed,
            order_domain=self.order_domain,
        )
        kwargs.pop("shuffle", None)
        kwargs["sampler"] = self._sampler
        if int(kwargs.get("num_workers", 0)) > 0:
            kwargs["persistent_workers"] = True
        self._loader = DataLoader(dataset, *args, **kwargs)
        self._epoch = 0

    def __iter__(self) -> Any:
        """Implement the iter   operation for the supplied inputs."""
        epoch = self._epoch
        self.dataset.set_epoch(epoch)
        self._sampler.set_epoch(epoch)
        self._epoch += 1
        return iter(self._loader)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return len(self._loader)

    def __getattr__(self, name: str) -> Any:
        """Implement the getattr   operation for the supplied inputs."""
        return getattr(self._loader, name)


def _compact_descriptor(indices: Sequence[int]) -> Any:
    """Implement the compact descriptor operation for the supplied inputs."""
    domain = indices if hasattr(indices, "runs") else compact_domain(indices)
    return {"runs": domain.descriptor(), "count": len(domain)}


def _derive_seed(root_seed: int, domain: str, *counters: int) -> int:
    """Use the repository-wide CAT_SEED ABI for CIFAR stochastic domains."""

    return derive_seed(int(root_seed), domain, *map(int, counters))


def _selector_unit(config: Any) -> str:
    """Implement the selector unit operation for the supplied inputs."""
    cat = getattr(config, "cat", None)
    if cat is None:
        return "resnet_natural_component"
    return str(cat.selector["unit"])


def _parameter_entries(
    model: nn.Module,
    owner_id: str,
) -> tuple[tuple[_ParameterEntry, ...], dict[str, tuple[int, int]], int]:
    """Implement the parameter entries operation for the supplied inputs."""
    entries: list[_ParameterEntry] = []
    roles = dict(
        zip(
            (name for name, _ in model.named_parameters(remove_duplicate=False)),
            explicit_parameter_group_membership(model),
            strict=True,
        )
    )
    spans_by_name: dict[str, tuple[int, int]] = {}
    offset = 0
    for ordinal, (name, parameter) in enumerate(model.named_parameters()):
        if not parameter.requires_grad:
            continue
        count = int(parameter.numel())
        entries.append(
            _ParameterEntry(
                name=name,
                param_id=ordinal,
                storage_id=f"storage_{ordinal}",
                offset_start=offset,
                offset_end=offset + count,
                shape=tuple(int(dimension) for dimension in parameter.shape),
                dtype=parameter.dtype,
                device=parameter.device,
                requires_grad=bool(parameter.requires_grad),
                frozen=not bool(parameter.requires_grad),
                cat_managed=True,
                forced_active=False,
                family=str(owner_id),
                parameter_group="decay" if roles[name] else "no_decay",
                aliases=(),
            )
        )
        spans_by_name[name] = (offset, offset + count)
        offset += count
    return tuple(entries), spans_by_name, offset


def _baseline_geometry(
    model: nn.Module,
    config: Any,
    *,
    model_name: str = "CIFAR10ResNet18",
) -> _Geometry:
    """Build the dense reference map without exposing CAT selector domains."""

    geometry = _reference_baseline_geometry(model, config, model_name=model_name)
    return replace(
        geometry,
        trainable_indices=(),
        forced_indices=(),
        candidate_indices=(),
    )


def _indices_for_names(
    spans_by_name: dict[str, tuple[int, int]],
    names: tuple[str, ...],
) -> Any:
    """Implement the indices for names operation for the supplied inputs."""
    return compact_domain(
        (spans_by_name[name][0], spans_by_name[name][1]) for name in names
    )


def _parameter_names_for_indices(
    spans_by_name: dict[str, tuple[int, int]],
    indices: Sequence[int],
) -> tuple[str, ...]:
    """Implement the parameter names for indices operation for the supplied inputs."""
    domain = indices if hasattr(indices, "runs") else compact_domain(indices)
    return tuple(
        name
        for name, (start, stop) in spans_by_name.items()
        if any(run.start < stop and start < run.stop for run in domain.runs)
    )


def _block_parameter_names(prefix: str, *, include_projection: bool) -> tuple[str, ...]:
    """Implement the block parameter names operation for the supplied inputs."""
    names = (
        f"{prefix}.conv1.weight",
        f"{prefix}.bn1.weight",
        f"{prefix}.bn1.bias",
        f"{prefix}.conv2.weight",
        f"{prefix}.bn2.weight",
        f"{prefix}.bn2.bias",
    )
    if not include_projection:
        return names
    return (
        *names,
        f"{prefix}.projection.0.weight",
        f"{prefix}.projection.1.weight",
        f"{prefix}.projection.1.bias",
    )


def _resnet_natural_units(
    model: CIFAR10ResNet18,
    spans_by_name: dict[str, tuple[int, int]],
) -> tuple[_CATUnit, ...]:
    """Implement the resnet natural units operation for the supplied inputs."""
    units: list[_CATUnit] = []
    for stage_index in range(1, 5):
        stage = getattr(model, f"stage{stage_index}")
        for block_index, block in enumerate(stage):
            prefix = f"stage{stage_index}.{block_index}"
            names = _block_parameter_names(prefix, include_projection=block.projection is not None)
            indices = _indices_for_names(spans_by_name, names)
            units.append(
                _CATUnit(
                    unit_id=f"basic_block:stage{stage_index}:{block_index}",
                    family="resnet_basic_block",
                    flat_start=None,
                    flat_stop=None,
                    flat_indices=indices,
                    coordinate_cost=len(indices),
                    closure_dependencies=("residual_branch",),
                    forced_active=False,
                    sparsify_enabled=True,
                    native_capabilities=(
                        "batchnorm2d_selected_affine_backward_values",
                        "conv2d_selected_output_channel_backward_values",
                    ),
                )
            )
    fc_weight_start, _ = spans_by_name["fc.weight"]
    fc_bias_start, _ = spans_by_name["fc.bias"]
    for row in range(10):
        indices = compact_domain(
            (
                (fc_weight_start + row * 512, fc_weight_start + (row + 1) * 512),
                (fc_bias_start + row, fc_bias_start + row + 1),
            )
        )
        units.append(
            _CATUnit(
                unit_id=f"linear_row:{row}",
                family="linear_row",
                flat_start=None,
                flat_stop=None,
                flat_indices=indices,
                coordinate_cost=513,
                closure_dependencies=("logits", "target", "pooled_features"),
                forced_active=False,
                sparsify_enabled=True,
                native_capabilities=("linear_selected_backward_values",),
            )
        )
    return tuple(units)


def _residual_block_units(
    model: CIFAR10ResNet18,
    spans_by_name: dict[str, tuple[int, int]],
) -> tuple[_CATUnit, ...]:
    """Implement the residual block units operation for the supplied inputs."""
    del model
    identity_blocks = (
        (1, 0),
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
    )
    units = []
    for stage_index, block_index in identity_blocks:
        prefix = f"stage{stage_index}.{block_index}"
        names = _block_parameter_names(prefix, include_projection=False)
        indices = _indices_for_names(spans_by_name, names)
        units.append(
            _CATUnit(
                unit_id=f"residual_block:stage{stage_index}:{block_index}",
                family="residual_block",
                flat_start=None,
                flat_stop=None,
                flat_indices=indices,
                coordinate_cost=len(indices),
                closure_dependencies=("identity_skip_residual_branch",),
                forced_active=False,
                sparsify_enabled=True,
                native_capabilities=(),
            )
        )
    return tuple(units)


def _flatten_current_grads(
    model: CIFAR10ResNet18,
    geometry: _Geometry,
    values: torch.Tensor,
) -> torch.Tensor:
    """Implement the flatten current grads operation for the supplied inputs."""
    if values.shape != (geometry.total_coordinates,) or values.dtype != torch.float32:
        raise CATConfigurationError("CIFAR dense exact output has the wrong setup capacity")
    named_parameters = dict(model.named_parameters())
    for entry in geometry.entries:
        parameter = named_parameters[entry.name]
        if parameter.grad is None:
            raise CATConfigurationError(f"Missing dense baseline gradient for {entry.name}.")
        values[entry.offset_start : entry.offset_end].copy_(parameter.grad.detach().reshape(-1))
    return values


def _apply_flat_update(
    model: CIFAR10ResNet18,
    geometry: _Geometry,
    update: torch.Tensor,
    learning_rate: float,
) -> None:
    """Apply flat update to the supplied state."""
    named_parameters = dict(model.named_parameters())
    with torch.no_grad():
        for entry in geometry.entries:
            parameter = named_parameters[entry.name]
            parameter.reshape(-1).add_(
                update[entry.offset_start : entry.offset_end],
                alpha=-learning_rate,
            )


def _evaluate(model: CIFAR10ResNet18, loader: Any, max_batches: int) -> dict[str, float]:
    """Implement the evaluate operation for the supplied inputs."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative.")
    was_training = model.training
    model.eval()
    correct_device = torch.zeros((), dtype=torch.int64, device="cuda")
    total = 0
    loss_sum_device = torch.zeros((), dtype=torch.float64, device="cuda")
    with torch.inference_mode():
        for batch_index, (inputs, target) in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            inputs = inputs.to(device="cuda", dtype=torch.float32, non_blocking=True)
            target = target.to(device="cuda", dtype=torch.int64, non_blocking=True)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, target)
            loss_sum_device.add_(loss.detach().to(dtype=torch.float64) * int(target.numel()))
            correct_device.add_((logits.argmax(dim=1) == target).to(dtype=torch.int64).sum())
            total += int(target.numel())
    if was_training:
        model.train()
    if total == 0:
        raise CATConfigurationError("Evaluation loader produced no CIFAR10 samples.")
    loss_sum = float(loss_sum_device.cpu())
    correct = int(correct_device.cpu())
    return {"validation_cross_entropy": loss_sum / total, "validation_accuracy": correct / total}


def _require_cifar10_config(config: Any) -> None:
    """Implement the require cifar10 config operation for the supplied inputs."""
    if config.use_case.name != "cifar10_resnet18":
        raise CATConfigurationError("CIFAR10 workload requires use_case.name='cifar10_resnet18'.")
    if config.use_case.protocol_id != "cifar10_resnet18":
        raise CATConfigurationError("CIFAR10 workload requires protocol_id='cifar10_resnet18'.")
    if config.data.dataset != "CIFAR10":
        raise CATConfigurationError("CIFAR10 workload requires data.dataset='CIFAR10'.")
    expected_model_card = {
        "name": "cifar_resnet18",
        "input_dim": 3072,
        "hidden_dims": (64, 128, 256, 512),
        "activation": "relu",
        "output_dim": 10,
        "bias": True,
    }
    actual_model_card = {
        "name": config.model.name,
        "input_dim": config.model.input_dim,
        "hidden_dims": config.model.hidden_dims,
        "activation": config.model.activation,
        "output_dim": config.model.output_dim,
        "bias": config.model.bias,
    }
    if actual_model_card != expected_model_card:
        raise CATConfigurationError(
            "CIFAR10 workload requires the fixed cifar_resnet18 model card."
        )
    if config.training.loss != "cross_entropy":
        raise CATConfigurationError("CIFAR10 workload requires cross_entropy loss.")
    if getattr(config, "cat", None) is None:
        if config.training.update_rule != "sgd":
            raise CATConfigurationError("CIFAR10 baseline supports only plain SGD.")
        if float(config.training.weight_decay) != 0.0 or float(config.training.grad_clip_norm) != 0.0:
            raise CATConfigurationError("CIFAR10 baseline supports no weight decay or gradient clipping.")
    if config.training.precision.policy != "fp32":
        raise CATConfigurationError("CIFAR10 baseline supports only fp32 precision.")


verify_cifar_raw_data = _verify_cifar_raw_data
verified_teacher_final_snapshot = _verified_teacher_final_snapshot
teacher_final_provenance_matches = _teacher_final_provenance_matches
