"""Pinned WikiText-2 Transformer and top-2 MoE diagnostic workloads.

The module owns the exact protocol graph, tokenizer/windowing contract, compact
natural-unit parameter maps and one ordinary-autograd tensor reference route.
The tensor route is intentionally labelled diagnostic by static support: it is
scientifically faithful, but it does not claim native sparse FLOP savings.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from cat.common import CATConfigurationError, derive_seed
from cat.flops import (
    FLOP_SECTION_IDS,
    attention_flops,
    build_step_flops,
    checked_int64,
    cross_entropy_forward_flops,
    cross_entropy_logit_backward_flops,
    embedding_lookup_flops,
    elementwise_scale_flops,
    gelu_backward_flops,
    gelu_forward_flops,
    layer_norm_forward_flops,
    layer_norm_beta_gradient_flops,
    layer_norm_gamma_gradient_flops,
    layer_norm_input_backward_flops,
    linear_forward_flops,
    learning_rate_schedule_flops,
    lowrank_conditional_query_flops,
    lowrank_observation_projection_flops,
    require_lowrank_flop_facts,
    LowRankFlopFactError,
    TemporalFlopFactError,
    optimiser_section_flops,
    realised_conditional_variance_scale_coordinates,
    residual_add_flops,
    softmax_forward_flops,
    softmax_backward_flops,
)
from cat.index_domain import compact_domain
from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    OptimizerOptions,
)
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels import require_registered_ops
from experiments.outputs import os_path, sha256_file
from experiments.protocols import WIKITEXT_CONFIG, WIKITEXT_DATASET, WIKITEXT_REVISION

from . import (
    _empty_update_result,
    _StepResult,
    StepSeededDropout,
    Workload,
    checkpoint_metric_rows_from_snapshot_evidence,
    epoch_checkpoint_schedule,
    lowrank_memory_metadata_record,
    nn,
    scientific_snapshot_writer,
    torch,
)
from ._reference import (
    _CATUnit,
    _Geometry,
    ReferenceOptimiser,
    _model_applier_provenance,
    _model_pinned_provenance,
    _model_reference_provenance,
    apply_dense_optimiser,
    apply_native_full_control,
    autocast_context,
    _baseline_geometry,
    build_native_full_control_state,
    build_dense_optimiser,
    build_public_cat_step,
    dense_exact_gradients,
    decay_parameter_projection,
    explicit_parameter_group_membership,
    _finalise_geometry,
    loss_scale,
    planned_steps,
    require_cuda_config,
    resolve_ordinary_event_capacity,
    seed_process,
    trainable_spans,
)
from ._subset import subset_indices, subset_sequence

_PINNED_WIKITEXT_PROTOCOL_IDS = frozenset({
    "transformer_wikitext2",
    "moe_wikitext2",
})


def _wikitext_optimizer_options(config: Any) -> OptimizerOptions:
    """Build the typed optimiser operand from the resolved current input."""

    values = config.optimizer
    schedule = values.lr_schedule
    kind = schedule.kind
    if kind == "constant":
        typed_schedule = ConstantSchedule()
    elif kind == "cosine":
        typed_schedule = CosineSchedule(kind=kind, min_learning_rate=float(schedule.min_learning_rate))
    elif kind == "linear_warmup_epochs_cosine":
        steps_per_epoch = config.training.steps_per_epoch
        if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
            raise CATConfigurationError("WikiText schedule requires factual steps_per_epoch")
        typed_schedule = EpochWarmupCosineSchedule(
            kind=kind,
            warmup_epochs=int(schedule.warmup_epochs),
            warmup_start_factor=float(schedule.warmup_start_factor),
            min_learning_rate=float(schedule.min_learning_rate),
            warmup_optimizer_steps=int(schedule.warmup_epochs) * steps_per_epoch,
        )
    elif kind == "linear_warmup_fraction_linear_decay":
        typed_schedule = FractionWarmupLinearSchedule(
            kind=kind,
            warmup_fraction=float(schedule.warmup_fraction),
            start_learning_rate=float(schedule.start_learning_rate),
            final_learning_rate=float(schedule.final_learning_rate),
        )
    else:
        raise CATConfigurationError(f"unsupported learning-rate schedule: {kind!r}")
    return OptimizerOptions(
        rule=str(values.rule),
        learning_rate=float(values.learning_rate),
        weight_decay=float(values.weight_decay),
        weight_decay_mode=str(values.weight_decay_mode),
        weight_decay_scope=str(values.weight_decay_scope),
        grad_clip_norm=float(values.grad_clip_norm),
        grad_clip_scope=str(values.grad_clip_scope),
        momentum=values.momentum,
        beta1=values.beta1,
        beta2=values.beta2,
        eps=values.eps,
        lr_schedule=typed_schedule,
    )


def _uses_pinned_wikitext_optimiser(config: Any) -> bool:
    """Return whether this exact ordinary control claims the pinned optimiser."""

    control = getattr(config, "control", {})
    return (
        getattr(config, "cat", None) is None
        and config.use_case.protocol_id in _PINNED_WIKITEXT_PROTOCOL_IDS
        and control is not None
        and control.kind == "baseline_torch"
    )

_SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
_EXPECTED_ROWS = {"train": 36_718, "validation": 3_760, "test": 4_358}
_SEQUENCE_LENGTH = 128
_D_MODEL = 256
_TRANSFORMER_LAYER_COUNT = 6
_HEAD_COUNT = 8
_HEAD_WIDTH = _D_MODEL // _HEAD_COUNT
_FFN_WIDTH = 1_024
_VOCABULARY_SIZE = 15_000
TRANSFORMER_WIKITEXT2_PARAMETER_COUNT = 8_626_840
MOE_WIKITEXT2_PARAMETER_COUNT = 11_782_304


def _wikitext_active_coordinates(coordinate_count: int, selection: Any | None, runtime: Any | None, step: int) -> int:
    """Return realised active coordinates from selector diagnostics."""

    diagnostics = getattr(selection, "diagnostics", None)
    if runtime is None:
        return int(coordinate_count)
    active_count = getattr(diagnostics, "active_count_device", None)
    if type(active_count) is int:
        return int(active_count)
    if diagnostics is None:
        return 0
    raise CATConfigurationError("WikiText FLOP accounting requires realised active selector counts.")


def _wikitext_runtime_estimator(runtime: Any | None) -> Any | None:
    """Return the estimator owner exposed by the current CAT runtime."""

    if runtime is None:
        return None
    estimator = getattr(runtime, "estimator", None)
    if estimator is None:
        estimator = getattr(runtime, "_estimator", None)
    return estimator


def _wikitext_dormant_semantics(dormant_coordinates: int, runtime: Any | None, estimate: Any | None) -> str:
    """Return realised dormant value semantics for optimiser FLOP accounting."""

    if int(dormant_coordinates) == 0:
        return "none"
    dormant = getattr(estimate, "dormant", None)
    semantics = getattr(dormant, "semantics", None)
    if semantics in {"estimated", "logical_zero"}:
        return str(semantics)
    if runtime is None:
        estimator = "zero"
    else:
        estimator_options = getattr(_wikitext_runtime_estimator(runtime), "options", None)
        estimator_name = getattr(estimator_options, "name", None)
        if estimator_name is None:
            raise CATConfigurationError("WikiText dormant semantics require the runtime estimator name.")
        estimator = str(estimator_name)
    if estimator == "zero":
        return "logical_zero"
    return "estimated"


def _wikitext_optimiser_facts(
        config: Any,
        *,
        active_coordinates: int,
        dormant_coordinates: int,
        dormant_semantics: str,
        schedule_flops: int,
        dormant_clip_scale_non_unit: bool | None = None,
        flop_facts: Mapping[str, Any] | None = None,
        ) -> dict[str, int | str]:
    """Return config-owned optimiser branch facts for one WikiText step."""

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
        raise RuntimeError("WikiText optimiser FLOPs require completed-operation facts")
    coupled_active = int(flop_facts["coupled_active_coordinates"]) if requires_realised else 0
    coupled_dormant = int(flop_facts["coupled_dormant_coordinates"]) if requires_realised else 0
    decoupled = int(flop_facts["decoupled_coordinates"]) if requires_realised else 0
    zero_dormant = max(clip_dormant - coupled_dormant, 0) if dormant_semantics == "logical_zero" else 0
    materialised = clip_active + clip_dormant - zero_dormant
    variance_scaled = realised_conditional_variance_scale_coordinates(
        dormant_coordinates=dormant_coordinates,
        dormant_semantics=dormant_semantics,  # type: ignore[arg-type]
        update_rule=update_rule,
        candidate_coordinates=clip_dormant,
        dormant_clip_scale_non_unit=dormant_clip_scale_non_unit,
    )
    return {
        "active_coordinates": active_coordinates,
        "dormant_coordinates": dormant_coordinates,
        "dormant_semantics": dormant_semantics,
        "update_rule": update_rule,
        "schedule_flops": schedule_flops,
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


def _wikitext_dense_update_facts(
        config: Any,
        geometry: Any,
        optimizer_spans: Sequence[Any],
        optimizer_membership: Sequence[bool],
        facts: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
    """Return realised optimiser facts for one ordinary dense update."""

    coordinate_count = int(geometry.total_coordinates)
    weight_decay = float(config.training.weight_decay)
    weight_decay_mode = str(config.optimizer.weight_decay_mode)
    clip_enabled = float(config.training.grad_clip_norm) > 0.0
    parameter_count = len(optimizer_spans)
    if len(optimizer_membership) != parameter_count:
        raise CATConfigurationError("WikiText optimiser membership must match parameter spans")
    decay_coordinates = sum(span.count for span, member in zip(optimizer_spans, optimizer_membership, strict=True) if member)
    values = {
        "coupled_active_coordinates": (
            decay_coordinates if weight_decay and weight_decay_mode == "coupled" else 0
        ),
        "coupled_dormant_coordinates": 0,
        "decoupled_coordinates": (
            decay_coordinates if weight_decay and weight_decay_mode == "decoupled" else 0
        ),
        "physical_norm_flops": (
            2 * coordinate_count + 2 * parameter_count if clip_enabled else 0
        ),
    }
    for name, value in values.items():
        facts[name].fill_(value)
    return facts


def _wikitext_rank(config: Any) -> int:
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


def _wikitext_lre_observe_facts(
        estimate: Any | None,
        diagnostics: Any | None,
        ) -> dict[str, int]:
    """Return realised LowRankDiagonal observe facts for formula accounting."""

    facts: dict[str, object] = {"diagonal_projection_counts": None}
    for name in (
        "retained_rank",
        "signed_core_input_width",
        "projection_count",
        "rank_truncation_step_count",
        "diagonal_projection_counts",
    ):
        for source in (estimate, diagnostics):
            if source is None:
                continue
            value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
            if value is None:
                continue
            if name == "diagonal_projection_counts":
                if not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value):
                    raise LowRankFlopFactError("WikiText diagonal projection counts must be host integers.")
                facts[name] = tuple(value)  # type: ignore[assignment]
                break
            if type(value) is not int:
                raise LowRankFlopFactError(f"WikiText LRE observe fact {name!r} must be a realised integer.")
            facts[name] = int(value)
            break
    return facts


def _wikitext_lre_query_facts(
        estimate: Any | None,
        diagnostics: Any | None,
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
    for source in (estimate, diagnostics):
        payload = getattr(source, "lre_query_facts", None) if source is not None else None
        if payload is None and source is not None:
            payload = getattr(source, "lowrank_query_facts", None)
        if isinstance(payload, Mapping):
            for name in tuple(facts):
                if payload.get(name) is not None:
                    facts[name] = payload[name]
    return facts


def _wikitext_estimator_sections(
        config: Any,
        coordinate_count: int,
        active_coordinates: int,
        runtime: Any | None,
        estimate: Any | None,
        diagnostics: Any | None,
        query_facts: Mapping[str, int | float | None] | None = None,
        ) -> tuple[int, int]:
    """Return estimate and observation FLOPs for a realised WikiText CAT step."""

    estimator_owner = _wikitext_runtime_estimator(runtime)
    if estimator_owner is None:
        estimator = "zero"
    else:
        estimator_options = getattr(estimator_owner, "options", None)
        estimator_name = getattr(estimator_options, "name", None)
        if estimator_name is None:
            raise CATConfigurationError("WikiText FLOP accounting requires the runtime estimator name.")
        estimator = str(estimator_name)
    if estimator != "lowrank_diagonal":
        return 0, 0
    dormant = max(int(coordinate_count) - int(active_coordinates), 0)
    rank = _wikitext_rank(config)
    estimator_runtime = getattr(estimator_owner, "runtime", None)
    psd_options = getattr(getattr(estimator_owner, "options", None), "psd", None)
    lowrank_options = getattr(estimator_owner, "options", None)
    lowrank_options = getattr(lowrank_options, "lowrank", None)
    observe_facts = _wikitext_lre_observe_facts(estimate, diagnostics)
    require_lowrank_flop_facts(active=active_coordinates, dormant=dormant, rank=rank,
                               observe=observe_facts, query=query_facts)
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
                    or str(config.training.update_rule) == "conditional_adam"
                )
            ),
        request_conditional_trace=bool(getattr(estimator_runtime, "write_conditional_trace", False)),
        request_unconditional_norm=bool(getattr(estimator_runtime, "write_unconditional_variance", False)),
        request_unconditional_trace=bool(getattr(estimator_runtime, "write_unconditional_trace", False)),
        request_gain=bool(getattr(estimator_runtime, "write_rb_gain", False)),
        projection_ridge=float(getattr(lowrank_options, "projection_ridge", 1.0e-6)) != 0.0,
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
            projection_count=int(observe_facts["projection_count"]),
            rank_truncation_step_count=int(observe_facts["rank_truncation_step_count"] or 0),
            diagonal_projection_counts=observe_facts.get("diagonal_projection_counts"),
        ),
    )


def _wikitext_planned_optimizer_steps(config: Any) -> int:
    """Return the resolved WikiText optimiser horizon for schedule FLOPs."""

    steps_per_epoch = config.training.steps_per_epoch
    if type(steps_per_epoch) is not int or steps_per_epoch <= 0:
        raise CATConfigurationError("WikiText FLOP provider requires resolved training._steps_per_epoch")
    from . import vision_planned_steps
    return vision_planned_steps(config, steps_per_epoch)


def _wikitext_moe_counts(
        route_facts: Any,
        tokens: int,
        *,
        global_step: int,
        expected_layers: int = 2,
        routes_per_token: int = 2,
        ) -> tuple[tuple[int, ...], ...]:
    """Validate host-owned MoE route facts for one accounted step."""

    if route_facts is None:
        raise CATConfigurationError(f"MoE FLOP accounting requires route facts for global_step={global_step}.")
    if not isinstance(route_facts, tuple) or len(route_facts) != int(expected_layers):
        raise CATConfigurationError(f"MoE route facts for global_step={global_step} are incomplete.")
    if int(routes_per_token) not in {2, 4}:
        raise CATConfigurationError("MoE FLOP accounting requires two or four routes per token.")
    expected_total = int(tokens) * int(routes_per_token)
    counts: list[tuple[int, ...]] = []
    for row in route_facts:
        if not isinstance(row, tuple) or len(row) != 4:
            raise CATConfigurationError(f"MoE route facts for global_step={global_step} must have four experts.")
        if any(type(value) is not int for value in row):
            raise CATConfigurationError(f"MoE route facts for global_step={global_step} must be host integers.")
        if any(value < 0 for value in row):
            raise CATConfigurationError(f"MoE route facts for global_step={global_step} must be non-negative.")
        if sum(row) != expected_total:
            raise CATConfigurationError(
                f"MoE route facts for global_step={global_step} do not match the declared routes per token."
            )
        counts.append(row)
    return tuple(counts)


def _wikitext_transformer_forward_flops(
        *,
        batch: int,
        sequence_length: int,
        moe: bool,
        model: Any | None = None,
        step: int = 0,
        route_facts: Any,
        ) -> int:
    """Return established forward FLOPs excluding exact-GELU arithmetic."""

    layers = len(model.layers) if model is not None else _TRANSFORMER_LAYER_COUNT
    tokens = batch * sequence_length
    activations = tokens * _D_MODEL
    total = embedding_lookup_flops(tokens, _D_MODEL)
    total += embedding_lookup_flops(tokens, _D_MODEL)
    total += residual_add_flops(activations)
    if moe:
        routes_per_token = 4 if bool(getattr(model, "all_experts", False)) else 2
        moe_counts = iter(
            _wikitext_moe_counts(
                route_facts,
                tokens,
                global_step=int(step),
                expected_layers=sum(1 for layer_index in range(layers) if layer_index in {2, 5}),
                routes_per_token=routes_per_token,
            )
        )
    else:
        moe_counts = iter(())
    for layer_index in range(layers):
        total += layer_norm_forward_flops(tokens, _D_MODEL, affine=True)
        total += 4 * linear_forward_flops(tokens, _D_MODEL, _D_MODEL, bias=True)
        total += attention_flops(
            batch=batch,
            query_length=sequence_length,
            key_length=sequence_length,
            heads=_HEAD_COUNT,
            head_width=_HEAD_WIDTH,
        )
        total += elementwise_scale_flops(batch * _HEAD_COUNT * sequence_length * sequence_length)
        total += elementwise_scale_flops(activations)
        total += residual_add_flops(activations)
        total += layer_norm_forward_flops(tokens, _D_MODEL, affine=True)
        if moe and layer_index in {2, 5}:
            expert_counts = next(moe_counts)
            routed_tokens = sum(expert_counts)
            if routed_tokens % routes_per_token != 0:
                raise CATConfigurationError("MoE FLOP accounting requires complete per-token route counts.")
            total += linear_forward_flops(tokens, _D_MODEL, 4, bias=True)
            total += softmax_forward_flops(tokens, routes_per_token)
            for count in expert_counts:
                total += linear_forward_flops(count, _D_MODEL, _FFN_WIDTH, bias=True)
                total += linear_forward_flops(count, _FFN_WIDTH, _D_MODEL, bias=True)
            total += checked_int64(tokens * _D_MODEL * (2 * routes_per_token - 1), "moe_combine_flops")
            total += elementwise_scale_flops(activations)
        else:
            total += linear_forward_flops(tokens, _D_MODEL, _FFN_WIDTH, bias=True)
            total += linear_forward_flops(tokens, _FFN_WIDTH, _D_MODEL, bias=True)
            total += elementwise_scale_flops(tokens * _FFN_WIDTH)
            total += elementwise_scale_flops(activations)
        total += residual_add_flops(activations)
    total += layer_norm_forward_flops(tokens, _D_MODEL, affine=True)
    total += linear_forward_flops(tokens, _D_MODEL, _VOCABULARY_SIZE, bias=True)
    return checked_int64(total, "wikitext_non_gelu_forward_flops")


def _wikitext_transformer_backward_flops(
        *, batch: int, sequence_length: int, moe: bool, model: Any | None,
        route_facts: Any,
        ) -> dict[str, int]:
    """Return realised backward arithmetic for the pinned WikiText graph.

    Inputs are the realised batch, sequence length, route kind, model depth and
    MoE route counts. Outputs are checked operation counts owned by exact-values.
    The count follows the same matrix, attention, normalisation and activation
    conventions as the forward ledger.
    """
    layers = len(model.layers) if model is not None else _TRANSFORMER_LAYER_COUNT
    tokens = batch * sequence_length
    activations = tokens * _D_MODEL
    attention_backward = 0
    normalisation_backward = 0
    ffn_backward = 0
    gelu_forward = 0
    route_index = 0
    routes_per_token = 4 if bool(getattr(model, "all_experts", False)) else 2
    for layer_index in range(layers):
        normalisation_backward += 2 * layer_norm_input_backward_flops(tokens, _D_MODEL, affine=True)
        normalisation_backward += layer_norm_gamma_gradient_flops(rows=tokens, width=_D_MODEL)
        normalisation_backward += layer_norm_beta_gradient_flops(rows=tokens, width=_D_MODEL)
        attention_backward += 2 * attention_flops(
            batch=batch, query_length=sequence_length, key_length=sequence_length,
            heads=_HEAD_COUNT, head_width=_HEAD_WIDTH,
        )
        if moe and layer_index in {2, 5}:
            expert_counts = tuple(int(value) for value in route_facts[route_index])
            route_index += 1
            routed_tokens = sum(expert_counts)
            gelu_forward += gelu_forward_flops(routed_tokens * _FFN_WIDTH)
            for count in expert_counts:
                ffn_backward += linear_forward_flops(count, _D_MODEL, _FFN_WIDTH, bias=True)
                ffn_backward += gelu_backward_flops(count * _FFN_WIDTH)
                ffn_backward += linear_forward_flops(count, _FFN_WIDTH, _D_MODEL, bias=True)
        else:
            gelu_forward += gelu_forward_flops(tokens * _FFN_WIDTH)
            ffn_backward += linear_forward_flops(tokens, _D_MODEL, _FFN_WIDTH, bias=True)
            ffn_backward += gelu_backward_flops(tokens * _FFN_WIDTH)
            ffn_backward += linear_forward_flops(tokens, _FFN_WIDTH, _D_MODEL, bias=True)
        ffn_backward += residual_add_flops(activations)
    return {
        "wikitext_exact_gelu_forward": checked_int64(gelu_forward, "wikitext_exact_gelu_forward"),
        "wikitext_attention_backward": checked_int64(attention_backward, "wikitext_attention_backward"),
        "wikitext_normalisation_backward": checked_int64(normalisation_backward, "wikitext_normalisation_backward"),
        "wikitext_selected_ffn_backward": checked_int64(ffn_backward, "wikitext_selected_ffn_backward"),
        "wikitext_tied_head_backward": linear_forward_flops(tokens, _D_MODEL, _VOCABULARY_SIZE, bias=True),
        "wikitext_embedding_backward": 0,
        "wikitext_acquisition_scaling": elementwise_scale_flops(activations),
    }


def _wikitext_flop_provider(
        *,
        config: Any,
        geometry: Any | None = None,
        coordinate_count: int | None = None,
        component_ids: tuple[str, ...] = (),
        moe: bool,
        model: Any | None = None,
        step: int,
        examples: int,
        runtime: Any | None,
        selection: Any | None,
        estimate: Any | None,
        flop_facts: Mapping[str, Any] | None = None,
    ) -> Any:
    """Return one complete WikiText FLOP row or raise for missing realised facts."""

    if coordinate_count is None:
        if geometry is None:
            raise CATConfigurationError("WikiText FLOP recording requires workload geometry")
        coordinate_count = int(geometry.total_coordinates)
    batch = int(examples)
    tokens = batch * _SEQUENCE_LENGTH
    diagnostics = getattr(selection, "diagnostics", None)
    activity_unknown = runtime is not None and (
        diagnostics is None
        or getattr(diagnostics, "active_count_device", None) is None
        or getattr(diagnostics, "dormant_count_device", None) is None
    )
    active_coordinates = 0 if activity_unknown else _wikitext_active_coordinates(
        coordinate_count, selection, runtime, step
    )
    query_facts = _wikitext_lre_query_facts(estimate, diagnostics)
    forward = _wikitext_transformer_forward_flops(
        batch=batch,
        sequence_length=_SEQUENCE_LENGTH,
        moe=moe,
        model=model,
        step=step,
        route_facts=None if flop_facts is None else flop_facts.get("moe_route_facts"),
    )
    loss = cross_entropy_forward_flops(tokens, _VOCABULARY_SIZE)
    del component_ids
    backward = cross_entropy_logit_backward_flops(tokens, _VOCABULARY_SIZE)
    estimator_name = "zero" if runtime is None else getattr(
        getattr(getattr(runtime, "estimator", None), "options", None), "name", None
    )
    if activity_unknown and estimator_name == "lowrank_diagonal":
        estimator = observe = None
    else:
        estimator, observe = _wikitext_estimator_sections(
            config,
            coordinate_count,
            active_coordinates,
            runtime,
            estimate,
            diagnostics,
            query_facts,
        )
    dormant_coordinates = max(int(coordinate_count) - int(active_coordinates), 0)
    dormant_semantics = _wikitext_dormant_semantics(dormant_coordinates, runtime, estimate)
    schedule = learning_rate_schedule_flops(
        _wikitext_optimizer_options(config),
        completed_optimizer_steps=int(step),
        planned_optimizer_steps=_wikitext_planned_optimizer_steps(config),
    )
    clip_enabled = float(config.training.grad_clip_norm) > 0.0
    clip_dormant = (dormant_coordinates if clip_enabled
                    and str(config.optimizer.grad_clip_scope) == "exact_plus_estimated_stream" else 0)
    requires_realised = float(config.training.weight_decay) > 0.0 or clip_dormant > 0
    required = ("coupled_active_coordinates", "coupled_dormant_coordinates", "decoupled_coordinates")
    missing_update = activity_unknown or (
        requires_realised and (flop_facts is None or any(flop_facts.get(name) is None for name in required))
    )
    missing_scale = activity_unknown or (str(config.training.update_rule) == "conditional_adam" and dormant_semantics == "estimated"
                     and clip_dormant > 0 and (flop_facts is None
                     or flop_facts.get("dormant_clip_scale_non_unit") is None))
    optimiser = None if missing_update or missing_scale else optimiser_section_flops(
        **_wikitext_optimiser_facts(
            config,
            active_coordinates=active_coordinates,
            dormant_coordinates=dormant_coordinates,
            dormant_semantics=dormant_semantics,
            schedule_flops=schedule,
            dormant_clip_scale_non_unit=(
                None if flop_facts is None else flop_facts.get("dormant_clip_scale_non_unit")
            ),
            flop_facts=flop_facts,
        ),  # type: ignore[arg-type]
    )
    if clip_enabled:
        physical_norm_flops = (None if flop_facts is None or flop_facts.get("physical_norm_flops") is None
                               else int(flop_facts["physical_norm_flops"]))
    else:
        physical_norm_flops = 0
    closure = config.cat is not None and config.cat.closure == "parameter" and not moe
    operations = {
        "wikitext_loss": loss,
        "wikitext_loss_logit_backward": backward,
        "wikitext_head_bias_gradient": checked_int64(
            _VOCABULARY_SIZE * max(tokens - 1, 0), "wikitext_head_bias_gradient"
        ),
        "wikitext_estimator_query": estimator,
        "wikitext_estimator_observe": observe,
    }
    operation_sections = {
        "wikitext_loss": "loss",
        "wikitext_loss_logit_backward": "exact_values",
        "wikitext_head_bias_gradient": "exact_values",
        "wikitext_estimator_query": "estimate_dormant",
        "wikitext_estimator_observe": "observe_active",
    }
    backward = _wikitext_transformer_backward_flops(
        batch=batch, sequence_length=_SEQUENCE_LENGTH, moe=moe, model=model,
        route_facts=None if flop_facts is None else flop_facts.get("moe_route_facts"),
    )
    operations.update(backward)
    operation_sections.update({name: "forward" if name == "wikitext_exact_gelu_forward" else "exact_values"
                               for name in backward})
    missing: list[tuple[str, str, str]] = []
    if physical_norm_flops is None:
        missing.append(("wikitext_physical_norm", "prepare_exact_values",
                        "physical norm FLOP facts are unavailable"))
    if estimator is None:
        del operations["wikitext_estimator_query"], operations["wikitext_estimator_observe"]
        del operation_sections["wikitext_estimator_query"], operation_sections["wikitext_estimator_observe"]
        missing.extend((
            ("wikitext_estimator_query", "estimate_dormant", "active and dormant counts are unavailable"),
            ("wikitext_estimator_observe", "observe_active", "active and dormant counts are unavailable"),
        ))
    if moe:
        operations["wikitext_moe_expert_backward"] = operations.pop("wikitext_selected_ffn_backward")
        operation_sections.pop("wikitext_selected_ffn_backward")
        operation_sections["wikitext_moe_expert_backward"] = "exact_values"
        operations["wikitext_moe_router_backward"] = checked_int64(
            linear_forward_flops(tokens, _D_MODEL, 4, bias=True)
            + softmax_backward_flops(tokens, 4),
            "wikitext_moe_router_backward",
        )
        operation_sections["wikitext_moe_router_backward"] = "exact_values"
        operations["wikitext_moe_dense_layer_backward"] = residual_add_flops(tokens * _D_MODEL)
        operation_sections["wikitext_moe_dense_layer_backward"] = "exact_values"
    explicit = (config.cat is not None and config.cat.compute_level != "dense") or (
        config.cat is None and (moe or getattr(config.control, "kind", None) == "baseline_cpp")
    )
    if explicit:
        operations["wikitext_tied_head_input_adjoint"] = checked_int64(
            2 * tokens * _VOCABULARY_SIZE * _D_MODEL, "wikitext_tied_head_input_adjoint"
        )
        operation_sections["wikitext_tied_head_input_adjoint"] = "exact_values"
        operations["wikitext_explicit_logit_softmax_recomputation"] = softmax_backward_flops(
            tokens, _VOCABULARY_SIZE
        )
        operation_sections["wikitext_explicit_logit_softmax_recomputation"] = "exact_values"
    elif config.cat is not None:
        operations["wikitext_native_exact_values"] = 0
        operation_sections["wikitext_native_exact_values"] = "exact_values"
    complete = ["data_to_device", "select_active", "loss", "estimate_dormant", "observe_active"]
    if estimator is None:
        complete.remove("estimate_dormant")
        complete.remove("observe_active")
    if optimiser is None:
        reason = "completed optimiser coordinates or dormant scale are unavailable"
        missing.extend((("wikitext_optimiser_state_facts", "optimizer_state", reason),
                        ("wikitext_optimiser_apply_facts", "apply_update", reason)))
    else:
        operations.update(wikitext_optimiser_prepare=optimiser["optimizer_state"], wikitext_apply_update=optimiser["apply_update"])
        operation_sections.update(wikitext_optimiser_prepare="optimizer_state", wikitext_apply_update="apply_update")
        complete.extend(("optimizer_state", "apply_update"))
    if config.cat is None:
        if physical_norm_flops is not None:
            complete.append("prepare_exact_values")
    else:
        operations["wikitext_prepare_exact_values_arithmetic"] = 0
        operation_sections["wikitext_prepare_exact_values_arithmetic"] = "prepare_exact_values"
    if closure:
        operations["wikitext_embedding_add"] = residual_add_flops(tokens * _D_MODEL)
        operations["wikitext_tied_head_forward"] = linear_forward_flops(tokens, _D_MODEL, _VOCABULARY_SIZE, bias=True)
        operation_sections["wikitext_embedding_add"] = "forward"
        operation_sections["wikitext_tied_head_forward"] = "forward"
        operations["wikitext_parameter_closure_forward"] = 0
        operation_sections["wikitext_parameter_closure_forward"] = "forward"
    else:
        operations["wikitext_forward_non_gelu"] = forward
        operation_sections["wikitext_forward_non_gelu"] = "forward"
    complete.append("forward")
    if config.cat is None:
        complete.append("exact_values")
    if missing:
        details = "; ".join(f"{name}: {reason}" for name, _section, reason in missing)
        raise TemporalFlopFactError(f"WikiText FLOP facts are incomplete for step {step}: {details}")
    sections = {
        section: sum(value for name, value in operations.items()
                     if operation_sections[name] == section)
        for section in FLOP_SECTION_IDS
    }
    return build_step_flops(
        operation_flops=operations,
        operation_sections=operation_sections,
        section_flops=sections,
        physical_norm_flops=physical_norm_flops,
    )


def lowrank_memory_metadata(config: Any) -> Any:
    """Return the lowrank memory metadata result for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id == "transformer_wikitext2":
        count = TRANSFORMER_WIKITEXT2_PARAMETER_COUNT
    elif protocol_id == "moe_wikitext2":
        count = MOE_WIKITEXT2_PARAMETER_COUNT
    else:
        raise CATConfigurationError("LowRank memory preflight requires workload memory metadata")
    return lowrank_memory_metadata_record(
        config,
        parameter_count=count,
        metadata_source="experiments.workloads.wikitext2.lowrank_memory_metadata",
    )


def _wikitext_checkpoint_schedule(config: Any, *, steps_per_epoch: int, planned_step_count: int) -> dict[int, str]:
    """Return stable completed-step epoch checkpoints for WikiText-2."""

    full_schedule = epoch_checkpoint_schedule(
        steps_per_epoch=int(steps_per_epoch),
        epochs=int(config.training.epochs),
    )
    schedule = {
        step: checkpoint_id
        for step, checkpoint_id in full_schedule.items()
        if step <= int(planned_step_count)
    }
    if int(planned_step_count) not in schedule:
        schedule[int(planned_step_count)] = f"epoch_{len(schedule) + 1}"
    return dict(sorted(schedule.items()))


def _wikitext_checkpoint_evaluator(
    *,
    config: Any,
    model: nn.Module,
    evaluation_loader: Any,
    schedule: Mapping[int, str],
) -> Any:
    """Return a post-range evaluator that loads saved WikiText-2 snapshots."""

    def _evaluate_checkpoints(
        *,
        result_dir: Path,
        terminal_metadata: Any,
        completed_steps: int,
    ) -> Mapping[str, Any]:
        """Implement the evaluate checkpoints operation for the supplied inputs."""
        if type(completed_steps) is not int or completed_steps < 0:
            raise CATConfigurationError("WikiText-2 checkpoint completed_steps is invalid.")
        if (any(type(step) is not int or step <= 0 or not isinstance(label, str)
                or not label.startswith("epoch_") or not label[6:].isdecimal()
                or int(label[6:]) <= 0 or label != f"epoch_{int(label[6:])}"
                for step, label in schedule.items()) or len(set(schedule.values())) != len(schedule)):
            raise CATConfigurationError("WikiText-2 checkpoint schedule is invalid.")
        expected = {step: schedule[step] for step in sorted(schedule) if step <= completed_steps}
        source_config = getattr(config, "source_config", None)
        model_name = getattr(getattr(config, "use_case", None), "name", None)
        provenance = getattr(terminal_metadata, "provenance", None)
        digest = provenance.get("resolved_toml_sha256") if isinstance(provenance, Mapping) else None
        if (not isinstance(source_config, (str, os.PathLike)) or not str(source_config)
                or not isinstance(model_name, str) or not model_name or not isinstance(digest, str)
                or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)):
            raise CATConfigurationError("WikiText-2 checkpoint producer metadata is invalid.")
        root = Path(result_dir).resolve()
        snapshot_root = (root / "snapshots").resolve()
        index_path = root / "snapshots" / "index.json"
        if not snapshot_root.is_relative_to(root) or not index_path.resolve().is_relative_to(snapshot_root):
            raise CATConfigurationError("WikiText-2 checkpoint index escapes the result directory.")
        if not expected and not index_path.exists():
            return {}
        snapshot_index = _read_snapshot_index(index_path)
        producer = {"producer_result": Path(result_dir).as_posix(),
                    "producer_config": Path(source_config).as_posix(),
                    "producer_resolved_toml_sha256": digest}
        completion_rows = _read_snapshot_completion_rows(
            root, snapshot_root, snapshot_index, expected, schedule, producer, model_name, completed_steps)
        if not expected:
            return {}
        quality_rows = _wikitext_checkpoint_quality_rows(
            model=model,
            evaluation_loader=evaluation_loader,
            result_dir=Path(result_dir),
            completion_rows=completion_rows,
            validation_max_batches=int(config.training.validation_max_batches),
            config=config,
        )
        return {
            "_checkpoint_metric_rows": checkpoint_metric_rows_from_snapshot_evidence(
                completion_rows=completion_rows,
                snapshot_index=snapshot_index,
                quality_rows=quality_rows,
            )
        }

    return _evaluate_checkpoints


def _wikitext_checkpoint_quality_rows(
    *,
    model: nn.Module,
    evaluation_loader: Any,
    result_dir: Path,
    completion_rows: tuple[Mapping[str, Any], ...],
    validation_max_batches: int,
    config: Any,
) -> dict[str, Mapping[str, Any]]:
    """Evaluate each immutable WikiText-2 snapshot after training."""

    original_training = model.training
    original_state = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
    }
    try:
        rows: dict[str, Mapping[str, Any]] = {}
        for completion in completion_rows:
            checkpoint_id = str(completion["checkpoint_id"])
            snapshot_path = Path(result_dir) / str(completion["path"])
            with open(os_path(snapshot_path), "rb") as stream:
                snapshot_bytes = stream.read()
            if (len(snapshot_bytes) != completion["byte_length"]
                    or hashlib.sha256(snapshot_bytes).hexdigest() != completion["sha256"]):
                raise CATConfigurationError(f"WikiText-2 checkpoint {checkpoint_id} has invalid snapshot bytes.")
            snapshot = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
            del snapshot_bytes
            if not isinstance(snapshot, Mapping):
                raise CATConfigurationError("WikiText-2 snapshot payload must be a mapping.")
            if snapshot.get("format_version") != "cat_scientific_snapshot_v1":
                raise CATConfigurationError("WikiText-2 snapshot format is unsupported.")
            if (type(snapshot.get("step")) is not int or snapshot["step"] != completion["completed_global_step"]
                    or snapshot.get("name") != completion["name"]
                    or snapshot.get("evaluation_role") != completion["evaluation_role"]):
                raise CATConfigurationError("WikiText-2 snapshot payload identity is invalid.")
            model_state = snapshot.get("model_state")
            if not isinstance(model_state, Mapping):
                raise CATConfigurationError("WikiText-2 snapshot lacks model_state.")
            model.load_state_dict(model_state, strict=True)
            metrics = _evaluate_language_model(
                model,
                evaluation_loader,
                validation_max_batches,
                config,
            )
            rows[checkpoint_id] = {
                "validation_nll": float(metrics["validation_nll"]),
                "validation_perplexity": float(metrics["validation_perplexity"]),
                "validation_next_token_accuracy": float(metrics["validation_next_token_accuracy"]),
            }
        return rows
    finally:
        model.load_state_dict(original_state, strict=True)
        model.train(original_training)


def _read_snapshot_completion_rows(
        root: Path, snapshot_root: Path, index: Mapping[str, Any], expected: Mapping[int, str],
        schedule: Mapping[int, str], producer: Mapping[str, str], model_name: str, completed_steps: int,
        ) -> tuple[Mapping[str, Any], ...]:
    """Validate index evidence against the confirmed WikiText checkpoint schedule."""
    rows = index.get("snapshots")
    if index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
        raise CATConfigurationError("WikiText-2 snapshot index is invalid.")
    if any(isinstance(row, Mapping) and type(row.get("step")) is int and row["step"] > completed_steps
           for row in rows):
        raise CATConfigurationError("WikiText-2 snapshot exceeds the confirmed prefix.")
    by_step: dict[int, Mapping[str, Any]] = {}
    paths: set[Path] = set()
    ids: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise CATConfigurationError("WikiText-2 snapshot index row is invalid.")
        step, path = row.get("step"), row.get("path")
        if type(step) is not int or step <= 0 or not isinstance(path, str) or not path:
            raise CATConfigurationError("WikiText-2 snapshot index has invalid or duplicate identities.")
        relative = Path(path)
        target = (root / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts or relative.as_posix() != path
                or len(relative.parts) < 2 or relative.parts[0] != "snapshots"
                or not target.is_relative_to(snapshot_root) or target in paths):
            raise CATConfigurationError("WikiText-2 checkpoint snapshot path is invalid or duplicate.")
        paths.add(target)
        epoch = row.get("epoch")
        estimator_digest = row.get("estimator_state_sha256")
        if (any(not isinstance(row.get(field), str) or not row[field]
                for field in ("name", "producer_result", "producer_config", "evaluation_role"))
                or type(epoch) not in (int, str) or type(row.get("byte_length")) is not int
                or row["byte_length"] < 0 or "estimator_state_sha256" not in row
                or any(row.get(field) != value for field, value in producer.items())):
            raise CATConfigurationError("WikiText-2 snapshot index identity is invalid.")
        for field in ("producer_resolved_toml_sha256", "sha256", "model_state_sha256", "estimator_state_sha256"):
            digest = row.get(field)
            if field == "estimator_state_sha256" and estimator_digest is None:
                continue
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise CATConfigurationError(f"WikiText-2 snapshot index {field} is invalid.")
        if os.stat(os_path(target)).st_size != row["byte_length"] or sha256_file(target) != row["sha256"]:
            raise CATConfigurationError("WikiText-2 snapshot file evidence is invalid.")
        if "checkpoint_id" not in row:
            continue
        label = row["checkpoint_id"]
        if (not isinstance(label, str) or not label or label in ids or step in by_step
                or schedule.get(step) != label):
            raise CATConfigurationError("WikiText-2 checkpoint identity is invalid or duplicate.")
        ids.add(label)
        by_step[step] = row
    completed: list[Mapping[str, Any]] = []
    for step, label in expected.items():
        row = by_step.get(step)
        if row is None:
            raise CATConfigurationError(f"WikiText-2 checkpoint {label} is missing.")
        digest = row.get("sha256")
        timing = row.get("cumulative_training_wall_time_seconds_at_checkpoint")
        epoch = int(label.removeprefix("epoch_"))
        if (row.get("checkpoint_id") != label or type(row.get("completed_global_step")) is not int
                or row["completed_global_step"] != step or type(row.get("step")) is not int
                or row["step"] != step or type(row.get("path")) is not str
                or row.get("sha256") != digest or type(row.get("epoch")) is not int
                or row["epoch"] != epoch or type(row.get("byte_length")) is not int
                or row["byte_length"] < 0 or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or row.get("name") != f"{model_name}_{label}"
                or row.get("evaluation_role") != f"{model_name}_checkpoint_{label}"
                or any(row.get(field) != value for field, value in producer.items())
                or type(timing) not in (int, float) or not math.isfinite(timing) or timing < 0):
            raise CATConfigurationError(f"WikiText-2 checkpoint {label} has invalid index identity.")
        if os.stat(os_path(root / str(row["path"]))).st_size != row["byte_length"]:
            raise CATConfigurationError(f"WikiText-2 checkpoint {label} has invalid snapshot size.")
        completed.append(row)
    return tuple(completed)


def _read_snapshot_index(index_path: Path) -> Mapping[str, Any]:
    """Read the explicit WikiText-2 snapshot index."""

    with open(os_path(index_path), encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, Mapping):
        raise CATConfigurationError("WikiText-2 snapshot index must be a mapping.")
    return payload


def normalize_wikitext_row(text: str) -> tuple[str, ...]:
    """Apply the card's NFKC/lower/alphanumeric whitespace normalization."""

    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    normalized = _NON_ALPHANUMERIC.sub(" ", normalized).strip()
    return tuple(normalized.split()) if normalized else ()


def build_wikitext_vocabulary(rows: Sequence[str]) -> tuple[str, ...]:
    """Build the exact train-only 15k vocabulary with byte-order ties."""

    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(normalize_wikitext_row(row))
    ordered = sorted(counts, key=lambda token: (-counts[token], token.encode("utf-8")))
    vocabulary = _SPECIAL_TOKENS + tuple(ordered[: _VOCABULARY_SIZE - len(_SPECIAL_TOKENS)])
    if len(vocabulary) < _VOCABULARY_SIZE:
        # The canonical train split has far more than 14,996 distinct tokens;
        # a short/noncanonical source is an invalid protocol input.
        raise CATConfigurationError(
            f"WikiText-2 vocabulary requires {_VOCABULARY_SIZE} entries; got {len(vocabulary)}."
        )
    return vocabulary


def build_nonoverlapping_windows(
    rows: Sequence[str],
    token_to_id: Mapping[str, int],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Concatenate one split independently and emit non-overlapping 129 windows."""

    unknown = int(token_to_id["<unk>"])
    bos = int(token_to_id["<bos>"])
    eos = int(token_to_id["<eos>"])
    stream: list[int] = []
    for row in rows:
        tokens = normalize_wikitext_row(row)
        if not tokens:
            continue
        stream.append(bos)
        stream.extend(int(token_to_id.get(token, unknown)) for token in tokens)
        stream.append(eos)
    window_width = _SEQUENCE_LENGTH + 1
    complete = len(stream) // window_width
    windows: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for index in range(complete):
        window = stream[index * window_width : (index + 1) * window_width]
        windows.append((tuple(window[:-1]), tuple(window[1:])))
    return tuple(windows)


class _EpochSeededLoader:
    """Reseed the train DataLoader from the explicit epoch counter."""

    def __init__(self, loader: Any, *, root_seed: int, domain: str) -> None:
        """Initialise the _EpochSeededLoader from the supplied arguments."""
        self.loader = loader
        self.root_seed = int(root_seed)
        self.domain = str(domain)
        self.steps_per_epoch = len(loader)
        self.epoch = 0

    def __iter__(self) -> Any:
        """Implement the iter   operation for the supplied inputs."""
        generator = getattr(self.loader, "generator", None)
        if generator is None:
            raise CATConfigurationError("Epoch-seeded loader requires a DataLoader generator.")
        generator.manual_seed(derive_seed(self.root_seed, self.domain, self.epoch))
        self.epoch += 1
        return iter(self.loader)

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return self.steps_per_epoch

    def __getattr__(self, name: str) -> Any:
        """Implement the getattr   operation for the supplied inputs."""
        return getattr(self.loader, name)


class _TokenWindowDataset(Sequence[tuple[torch.Tensor, torch.Tensor]]):
    """Represent TokenWindowDataset state and behaviour."""
    def __init__(self, windows: Sequence[tuple[Sequence[int], Sequence[int]]]) -> None:
        """Initialise the _TokenWindowDataset from the supplied arguments."""
        self.inputs = torch.tensor([item[0] for item in windows], dtype=torch.int64)
        self.targets = torch.tensor([item[1] for item in windows], dtype=torch.int64)
        if self.inputs.ndim != 2 or self.inputs.shape[1] != _SEQUENCE_LENGTH:
            raise CATConfigurationError("WikiText-2 produced no complete 129-token windows.")

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Implement the getitem   operation for the supplied inputs."""
        return self.inputs[index], self.targets[index]


class _CausalSelfAttention(nn.Module):
    """Causal self-attention block with optional native adjoint state."""

    def __init__(self, *, root_seed: int, stable_id: int, batch_size: int) -> None:
        """Initialise the _CausalSelfAttention from the supplied arguments."""
        super().__init__()
        self.num_heads = _HEAD_COUNT
        self.query = nn.Linear(_D_MODEL, _D_MODEL, bias=True)
        self.key = nn.Linear(_D_MODEL, _D_MODEL, bias=True)
        self.value = nn.Linear(_D_MODEL, _D_MODEL, bias=True)
        self.output = nn.Linear(_D_MODEL, _D_MODEL, bias=True)
        self.attention_dropout = StepSeededDropout(
            0.1,
            root_seed,
            stable_id,
            (batch_size, _HEAD_COUNT, _SEQUENCE_LENGTH, _SEQUENCE_LENGTH),
        )
        self.residual_dropout = StepSeededDropout(
            0.1,
            root_seed,
            stable_id + 1,
            (batch_size, _SEQUENCE_LENGTH, _D_MODEL),
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(_SEQUENCE_LENGTH, _SEQUENCE_LENGTH, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self.native_state: dict[str, torch.Tensor] = {}

    def forward(self, hidden: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Run the _CausalSelfAttention forward operation for the supplied inputs."""
        batch, length, _ = hidden.shape
        query = self.query(hidden).reshape(batch, length, _HEAD_COUNT, _HEAD_WIDTH).transpose(1, 2)
        key = self.key(hidden).reshape(batch, length, _HEAD_COUNT, _HEAD_WIDTH).transpose(1, 2)
        value = self.value(hidden).reshape(batch, length, _HEAD_COUNT, _HEAD_WIDTH).transpose(1, 2)
        scores = _attention_score_matmul(query, key)
        scores = scores.masked_fill(self.causal_mask[:length, :length], float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        dropped_probabilities = self.attention_dropout(
            probabilities, global_step=global_step
        ).to(dtype=query.dtype)
        context = torch.matmul(dropped_probabilities, value)
        context = context.transpose(1, 2).contiguous().reshape(batch, length, _D_MODEL)
        output = self.output(context)
        self.native_state = {
            "input": hidden.detach(),
            "query": query.detach(),
            "key": key.detach(),
            "value": value.detach(),
            "probabilities": probabilities.detach(),
            "dropped_probabilities": dropped_probabilities.detach(),
            "context": context.detach(),
        }
        return self.residual_dropout(output, global_step=global_step)


def _attention_score_matmul(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Return FP32 attention scores from the current model operands."""

    if query.ndim != 4 or key.ndim != 4 or query.shape != key.shape:
        raise CATConfigurationError("Attention score operands must have matching four-dimensional shapes.")
    if query.dtype != key.dtype or query.dtype not in {torch.float16, torch.float32}:
        raise CATConfigurationError("Attention score operands must share FP16 or FP32 precision.")
    if query.dtype == torch.float32:
        return torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(_HEAD_WIDTH)
    with torch.autocast(device_type="cuda", enabled=False):
        return torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(_HEAD_WIDTH)

class _DenseFFN(nn.Module):
    """Dense feed-forward block with optional native adjoint state."""

    def __init__(self, *, root_seed: int, stable_id: int, batch_size: int) -> None:
        """Initialise the _DenseFFN from the supplied arguments."""
        super().__init__()
        self.linear1 = nn.Linear(_D_MODEL, _FFN_WIDTH, bias=True)
        self.linear2 = nn.Linear(_FFN_WIDTH, _D_MODEL, bias=True)
        self.activation_dropout = StepSeededDropout(
            0.1,
            root_seed,
            stable_id,
            (batch_size, _SEQUENCE_LENGTH, _FFN_WIDTH),
        )
        self.residual_dropout = StepSeededDropout(
            0.1,
            root_seed,
            stable_id + 1,
            (batch_size, _SEQUENCE_LENGTH, _D_MODEL),
        )
        self.register_buffer(
            "active_block_mask", torch.ones(_FFN_WIDTH // 64, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_all_row_indices", torch.arange(_FFN_WIDTH, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_active_row_storage", torch.empty(_FFN_WIDTH, dtype=torch.int64), persistent=False
        )
        self.parameter_closure_enabled = False
        self.active_row_indices: torch.Tensor | None = None
        self.active_row_count = 0
        self.native_state: dict[str, torch.Tensor] = {}

    def _bind_active_rows(self, active_blocks: Sequence[int] | None = None) -> None:
        """Cache the selected FFN rows on the model device."""

        if not self.parameter_closure_enabled:
            self.active_row_indices = None
            self.active_row_count = 0
            return
        if active_blocks is not None:
            cursor = 0
            for block in active_blocks:
                self._active_row_storage[cursor:cursor + 64].copy_(
                    self._all_row_indices[block * 64:(block + 1) * 64]
                )
                cursor += 64
            self.active_row_count = cursor
            self.active_row_indices = self._active_row_storage[:cursor]
            return
        block_count = _FFN_WIDTH // 64
        rows = self._all_row_indices.to(device=self.linear1.weight.device)
        block_mask = self.active_block_mask.to(device=rows.device, dtype=torch.bool)
        self.active_row_indices = rows.reshape(block_count, 64)[block_mask].reshape(-1).contiguous()
        self.active_row_count = int(self.active_row_indices.numel())

    def bind_parameter_closure(self, active_blocks: Sequence[int] | None) -> None:
        """Return the bind parameter closure result for the supplied inputs."""
        self.parameter_closure_enabled = active_blocks is not None
        self.active_block_mask.zero_() if active_blocks is not None else self.active_block_mask.fill_(1.0)
        if active_blocks is not None:
            for block in active_blocks:
                if block < 0 or block >= _FFN_WIDTH // 64:
                    raise CATConfigurationError("FFN closure block is outside the 16-tile domain.")
                self.active_block_mask[block] = 1.0
        self._bind_active_rows(active_blocks)

    def bind_native_parameter_closure(self, active_block_mask: torch.Tensor) -> None:
        """Bind the setup-owned selector mask without a per-step host read or copy."""

        if active_block_mask.shape != (
            _FFN_WIDTH // 64,
        ) or active_block_mask.dtype != torch.float32:
            raise CATConfigurationError("native FFN closure mask must be a 16-element FP32 tensor")
        if active_block_mask.device != self.linear1.weight.device or not active_block_mask.is_contiguous():
            raise CATConfigurationError("native FFN closure mask must be contiguous on the model device")
        self.active_block_mask = active_block_mask
        self.parameter_closure_enabled = True
        self._bind_active_rows()

    def forward(self, hidden: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Run the _DenseFFN forward operation for the supplied inputs."""
        source = hidden
        rows = self.active_row_indices
        if self.parameter_closure_enabled:
            if rows is None:
                raise CATConfigurationError("FFN parameter closure has no selected rows.")
            first_weight = self.linear1.weight.index_select(0, rows)
            first_bias = self.linear1.bias.index_select(0, rows) if self.linear1.bias is not None else None
            pre_selected = nn.functional.linear(source, first_weight, first_bias)
            selected = nn.functional.gelu(pre_selected, approximate="none")
            selected = self.activation_dropout(selected, global_step=global_step)
            dropped_selected = selected
            second_weight = self.linear2.weight.index_select(1, rows)
            hidden = nn.functional.linear(selected, second_weight, self.linear2.bias)
            pre_gelu = pre_selected
            dropped = dropped_selected
            linear2_input = dropped_selected
        else:
            pre_gelu = self.linear1(hidden)
            hidden = nn.functional.gelu(pre_gelu, approximate="none")
            hidden = self.activation_dropout(hidden, global_step=global_step)
            dropped = hidden
            linear2_input = hidden
        self.native_state = {
            "input": source.detach(),
            "pre_gelu": pre_gelu.detach(),
            "dropped": dropped.detach(),
            "linear2_input": linear2_input.detach(),
        }
        if rows is not None:
            self.native_state["closure_rows"] = rows.detach()
        if self.parameter_closure_enabled:
            output = hidden
        else:
            output = self.linear2(hidden)
        return self.residual_dropout(output, global_step=global_step)

class _Expert(nn.Module):
    """One MoE expert with optional native adjoint state."""

    def __init__(self, *, root_seed: int, stable_id: int, batch_size: int) -> None:
        """Initialise the _Expert from the supplied arguments."""
        super().__init__()
        self.linear1 = nn.Linear(_D_MODEL, _FFN_WIDTH, bias=True)
        self.linear2 = nn.Linear(_FFN_WIDTH, _D_MODEL, bias=True)
        self.activation_dropout = StepSeededDropout(
            0.1,
            root_seed,
            stable_id,
            (batch_size * _SEQUENCE_LENGTH * 2, _FFN_WIDTH),
        )
        self.native_state: dict[str, torch.Tensor] = {}

    def forward(self, hidden: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Run the _Expert forward operation for the supplied inputs."""
        pre_gelu = self.linear1(hidden)
        activated = nn.functional.gelu(pre_gelu, approximate="none")
        dropped = self.activation_dropout(activated, global_step=global_step)
        self.native_state = {
            "input": hidden.detach(),
            "pre_gelu": pre_gelu.detach(),
            "dropped": dropped.detach(),
        }
        return self.linear2(dropped)


class _Top2MoEFFN(nn.Module):
    """Capacity-free MoE router with ordinary top-2 or dense all-four routing."""

    def __init__(self, *, root_seed: int, stable_id: int, batch_size: int, all_experts: bool = False) -> None:
        """Initialise the _Top2MoEFFN from the supplied arguments."""
        super().__init__()
        self.router = nn.Linear(_D_MODEL, 4, bias=True)
        self.experts = nn.ModuleList(
            _Expert(root_seed=root_seed, stable_id=stable_id + expert, batch_size=batch_size)
            for expert in range(4)
        )
        self.residual_dropout = StepSeededDropout(
            0.1,
            root_seed,
            stable_id + 4,
            (batch_size, _SEQUENCE_LENGTH, _D_MODEL),
        )
        self.last_expert_counts: torch.Tensor | None = None
        self.route_fact_step: int | None = None
        self.last_pre_reroute_indices: torch.Tensor | None = None
        self.last_post_reroute_indices: torch.Tensor | None = None
        self.register_buffer("active_expert_mask", torch.ones(4, dtype=torch.float32), persistent=False)
        max_tokens = int(batch_size) * _SEQUENCE_LENGTH
        self.register_buffer(
            "native_source_adjoint_workspace",
            torch.empty((max_tokens, _D_MODEL), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "native_routed_weight_adjoint_workspace",
            torch.empty((max_tokens, 4), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "native_router_adjoint_workspace",
            torch.empty((max_tokens, 4), dtype=torch.float32),
            persistent=False,
        )
        max_route_slots = max_tokens * 2
        self.register_buffer(
            "route_positions_workspace",
            torch.empty((4, max_route_slots), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "route_ranks_workspace",
            torch.empty((4, max_route_slots), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "route_counts_device",
            torch.zeros(4, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("route_activity_device", torch.empty(6, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "route_fatal_status",
            torch.zeros((), dtype=torch.int32),
            persistent=False,
        )
        self.route_update_guard = None
        self.register_buffer(
            "expert_values_workspace",
            torch.empty((4, max_route_slots, _D_MODEL), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "expert_values_workspace_fp16",
            torch.empty((4, max_route_slots, _D_MODEL), dtype=torch.float16),
            persistent=False,
        )
        self.register_buffer(
            "expert_input_workspace",
            torch.empty((4, max_route_slots, _D_MODEL), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "expert_pre_gelu_workspace",
            torch.empty((4, max_route_slots, _FFN_WIDTH), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "expert_mask_workspace",
            torch.empty((4, max_route_slots, _FFN_WIDTH), dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "expert_dropped_workspace",
            torch.empty((4, max_route_slots, _FFN_WIDTH), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "expert_pre_adjoint_scratch",
            None,
            persistent=False,
        )
        self.register_buffer(
            "expert_output_adjoint_scratch",
            None,
            persistent=False,
        )
        self.register_buffer(
            "route_ordinals",
            torch.arange(max_route_slots, dtype=torch.int64),
            persistent=False,
        )
        self.native_max_tokens = max_tokens
        self.all_experts = bool(all_experts)
        self.parameter_closure_enabled = False
        self.native_state: dict[str, Any] = {}

    def bind_parameter_closure(self, active_experts: Sequence[int] | None) -> None:
        """Return the bind parameter closure result for the supplied inputs."""
        self.parameter_closure_enabled = active_experts is not None
        self.active_expert_mask.fill_(1.0) if active_experts is None else self.active_expert_mask.zero_()
        if active_experts is not None:
            expert_bits = 0
            for expert in active_experts:
                if expert < 0 or expert >= 4:
                    raise CATConfigurationError("MoE closure expert is outside the four-expert domain.")
                self.active_expert_mask[expert] = 1.0
                expert_bits |= 1 << expert
            if expert_bits.bit_count() < 2:
                raise CATConfigurationError("MoE parameter closure requires at least two active experts per layer.")

    def bind_native_parameter_closure(self, active_expert_mask: torch.Tensor) -> None:
        """Bind one layer's setup-owned expert mask directly to the router."""

        if active_expert_mask.shape != (4,) or active_expert_mask.dtype != torch.float32:
            raise CATConfigurationError("native MoE closure mask must be a four-element FP32 tensor")
        if active_expert_mask.device != self.router.weight.device or not active_expert_mask.is_contiguous():
            raise CATConfigurationError("native MoE closure mask must be contiguous on the model device")
        self.active_expert_mask = active_expert_mask
        self.parameter_closure_enabled = True

    @staticmethod
    def _stable_top2(logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Implement the stable top2 operation for the supplied inputs."""
        ranked = logits if mask is None else logits.masked_fill(mask.view(1, 4) <= 0.0, float("-inf"))
        return torch.argsort(ranked, dim=-1, descending=True, stable=True)[:, :2]

    def forward(self, hidden: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Return routed expert output and record host route facts for this step."""

        shape = hidden.shape
        flat = hidden.reshape(-1, _D_MODEL)
        token_count = int(flat.shape[0])
        if token_count > self.native_max_tokens:
            raise CATConfigurationError("MoE batch exceeds setup-owned native workspace capacity.")
        logits = self.router(flat).float()
        ordinary_indices = self._stable_top2(logits)
        if self.all_experts and not self.parameter_closure_enabled:
            top_indices = torch.arange(4, device=logits.device, dtype=torch.int64).expand(token_count, 4)
        else:
            top_indices = (
                self._stable_top2(logits, self.active_expert_mask)
                if self.parameter_closure_enabled
                else ordinary_indices
            )
        top_values = logits.gather(1, top_indices)
        weights = torch.softmax(top_values, dim=-1).to(dtype=hidden.dtype)
        mixed = torch.zeros_like(flat)
        counts = torch.bincount(top_indices.reshape(-1), minlength=4).to(dtype=torch.int64).contiguous()
        if flat.is_cuda:
            torch.ops.CAT.moe_route_activity_out(
                ordinary_indices.contiguous(), top_indices.contiguous(),
                self.route_activity_device, self.route_fatal_status,
            )
            torch.ops.CAT.moe_route_pack_out(
                top_indices.contiguous(),
                self.route_positions_workspace,
                self.route_ranks_workspace,
                self.route_counts_device,
                self.route_fatal_status,
            )
            route_positions = tuple(self.route_positions_workspace[expert_id] for expert_id in range(4))
            route_ranks = tuple(self.route_ranks_workspace[expert_id] for expert_id in range(4))
            counts = self.route_counts_device
        else:
            self.route_activity_device[:4].copy_(torch.bincount(ordinary_indices.reshape(-1), minlength=4))
            if top_indices.shape[1] == 2:
                self.route_activity_device[4] = (ordinary_indices != top_indices).any(dim=1).sum()
            else:
                self.route_activity_device[4] = token_count
            self.route_activity_device[5] = token_count
            route_positions = tuple(
                torch.where(top_indices == expert_id)[0]
                for expert_id in range(4)
            )
            route_ranks = tuple(
                torch.where(top_indices == expert_id)[1]
                for expert_id in range(4)
            )
            self.route_counts_device.copy_(counts)
        expert_values: torch.Tensor | None = None
        for expert_id, expert in enumerate(self.experts):
            positions = route_positions[expert_id]
            ranks = route_ranks[expert_id]
            if expert_values is None:
                expert_values = (
                    self.expert_values_workspace_fp16
                    if flat.dtype == torch.float16
                    else self.expert_values_workspace
                )
            if flat.is_cuda:
                torch.ops.CAT.moe_expert_dispatch_out(
                    flat,
                    positions,
                    ranks,
                    self.route_counts_device[expert_id],
                    weights,
                    expert.linear1.weight,
                    expert.linear1.bias,
                    expert.linear2.weight,
                    expert.linear2.bias,
                    float(expert.activation_dropout.probability),
                    int(expert.activation_dropout._step_seed(int(global_step))),
                    self.route_fatal_status,
                    self.expert_input_workspace[expert_id],
                    self.expert_pre_gelu_workspace[expert_id],
                    self.expert_mask_workspace[expert_id],
                    self.expert_dropped_workspace[expert_id],
                    expert_values[expert_id],
                    mixed,
                )
                expert.native_state = {
                    "input": self.expert_input_workspace[expert_id],
                    "pre_gelu": self.expert_pre_gelu_workspace[expert_id],
                    "dropped": self.expert_dropped_workspace[expert_id],
                }
            else:
                selected = flat.index_select(0, positions)
                values = expert(selected, global_step=global_step)
                expert_values[expert_id, : values.shape[0]].copy_(values.detach())
                weighted = values * weights[positions, ranks].unsqueeze(1)
                _deterministic_index_add(mixed, positions, weighted)
        if self.route_update_guard is not None:
            torch.ops.CAT.moe_merge_route_status_out(self.route_fatal_status, self.route_update_guard)
        self.last_expert_counts = counts.detach().contiguous()
        self.route_fact_step = int(global_step)
        self.last_pre_reroute_indices = ordinary_indices.detach()
        self.last_post_reroute_indices = top_indices.detach()
        self.native_state = {
            "shape": (int(shape[0]), int(shape[1]), _D_MODEL),
            "input": flat.detach(),
            "router_logits": logits.detach(),
            "top_indices": top_indices.detach(),
            "top_values": top_values.detach(),
            "weights": weights.detach(),
            "route_positions": route_positions,
            "route_ranks": route_ranks,
            "expert_values": expert_values,
            "native_dispatch": bool(flat.is_cuda),
            "source_adjoint_workspace": self.native_source_adjoint_workspace,
            "routed_weight_adjoint_workspace": self.native_routed_weight_adjoint_workspace,
            "router_adjoint_workspace": self.native_router_adjoint_workspace,
        }
        return self.residual_dropout(mixed.reshape(shape), global_step=global_step)

    def route_count_device_facts_for_step(self, global_step: int) -> torch.Tensor:
        """Return one detached device route-count vector for an exact step."""

        row = self.last_expert_counts
        if row is None or self.route_fact_step != int(global_step):
            raise CATConfigurationError(f"MoE route facts are missing for global_step={global_step}.")
        expected_device = self.router.weight.device
        if (
            not isinstance(row, torch.Tensor)
            or row.shape != (4,)
            or row.dtype != torch.int64
            or row.device != expected_device
            or row.requires_grad
            or row.grad_fn is not None
            or not row.is_contiguous()
        ):
            raise CATConfigurationError("MoE device route facts have the wrong tensor contract.")
        return row

class _DecoderLayer(nn.Module):
    """One pre-normalised decoder layer."""

    def __init__(
        self,
        *,
        root_seed: int,
        stable_id: int,
        batch_size: int,
        moe: bool,
        all_experts: bool = False,
    ) -> None:
        """Initialise the _DecoderLayer from the supplied arguments."""
        super().__init__()
        self.norm1 = nn.LayerNorm(_D_MODEL, eps=1e-5)
        self.attention = _CausalSelfAttention(
            root_seed=root_seed,
            stable_id=stable_id,
            batch_size=batch_size,
        )
        self.norm2 = nn.LayerNorm(_D_MODEL, eps=1e-5)
        self.ffn: nn.Module
        if moe:
            self.ffn = _Top2MoEFFN(
                root_seed=root_seed,
                stable_id=stable_id + 2,
                batch_size=batch_size,
                all_experts=all_experts,
            )
        else:
            self.ffn = _DenseFFN(
                root_seed=root_seed,
                stable_id=stable_id + 2,
                batch_size=batch_size,
            )

    def forward(self, hidden: torch.Tensor, *, global_step: int | None = None) -> torch.Tensor:
        """Return one decoder layer output for the current training step."""

        source = hidden
        norm1 = self.norm1(hidden)
        if global_step is None:
            raise CATConfigurationError("Transformer forward requires global_step for seeded dropout.")
        hidden = hidden + self.attention(norm1, global_step=int(global_step))
        norm2 = self.norm2(hidden)
        if isinstance(self.ffn, _Top2MoEFFN):
            output = hidden + self.ffn(norm2, global_step=int(global_step))
        else:
            output = hidden + self.ffn(norm2, global_step=int(global_step))
        self.native_state = {
            "input": source.detach(),
            "post_attention": hidden.detach(),
            "norm1": norm1.detach(),
            "norm2": norm2.detach(),
        }
        return output

class WikiText2Transformer(nn.Module):
    """Six-layer pre-LayerNorm decoder with tied embeddings."""

    def __init__(self, *, root_seed: int, batch_size: int = 32) -> None:
        """Initialise the WikiText2Transformer from the supplied arguments."""
        super().__init__()
        self.token_embedding = nn.Embedding(_VOCABULARY_SIZE, _D_MODEL)
        self.position_embedding = nn.Embedding(_SEQUENCE_LENGTH, _D_MODEL)
        self.layers = nn.ModuleList()
        self.native_state: dict[str, Any] = {}
        stable_id = 0
        for _ in range(_TRANSFORMER_LAYER_COUNT):
            layer = _DecoderLayer(
                root_seed=root_seed,
                stable_id=stable_id,
                batch_size=batch_size,
                moe=False,
            )
            self.layers.append(layer)
            stable_id += 4
        self.final_norm = nn.LayerNorm(_D_MODEL, eps=1e-5)
        self.output_head = nn.Linear(_D_MODEL, _VOCABULARY_SIZE, bias=True)
        self.output_head.weight = self.token_embedding.weight
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Implement the reset parameters operation for the supplied inputs."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if module is not self.output_head:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Return next-token logits with step-seeded training dropout."""

        length = int(tokens.shape[1])
        positions = torch.arange(length, device=tokens.device, dtype=torch.int64)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions).unsqueeze(0)
        for layer in self.layers:
            hidden = layer(hidden, global_step=int(global_step))
        pre_final_norm = hidden
        hidden = self.final_norm(hidden)
        logits = self.output_head(hidden).contiguous()
        self.native_state = {
            "tokens": tokens.detach(),
            "positions": positions.detach(),
            "pre_final_norm": pre_final_norm.detach(),
            "final_norm": hidden.detach(),
            "logits": logits.detach(),
        }
        return logits

class WikiText2MoE(WikiText2Transformer):
    """The routed expert decoder workload."""

    def __init__(self, *, root_seed: int, batch_size: int = 32, all_experts: bool = False) -> None:
        """Initialise the WikiText2MoE from the supplied arguments."""
        nn.Module.__init__(self)
        self.token_embedding = nn.Embedding(_VOCABULARY_SIZE, _D_MODEL)
        self.position_embedding = nn.Embedding(_SEQUENCE_LENGTH, _D_MODEL)
        self.layers = nn.ModuleList()
        stable_id = 0
        for layer_index in range(6):
            layer = _DecoderLayer(
                root_seed=root_seed,
                stable_id=stable_id,
                batch_size=batch_size,
                moe=layer_index in {2, 5},
                all_experts=all_experts,
            )
            self.layers.append(layer)
            stable_id += 7 if layer_index in {2, 5} else 4
        self.final_norm = nn.LayerNorm(_D_MODEL, eps=1e-5)
        self.output_head = nn.Linear(_D_MODEL, _VOCABULARY_SIZE, bias=True)
        self.output_head.weight = self.token_embedding.weight
        self._reset_parameters()
        self.all_experts = bool(all_experts)

    def prepare_native_expert_gradient_scratch(self) -> None:
        """Allocate one route-sized scratch pair shared by sequential MoE layers."""

        experts = [layer.ffn for layer in self.layers if isinstance(layer.ffn, _Top2MoEFFN)]
        if not experts:
            raise CATConfigurationError("MoE gradient scratch requires an expert layer.")
        capacity = int(experts[0].route_positions_workspace.shape[1])
        device = experts[0].route_positions_workspace.device
        if any(int(ffn.route_positions_workspace.shape[1]) != capacity
               or ffn.route_positions_workspace.device != device for ffn in experts):
            raise CATConfigurationError("MoE gradient scratch requires matching layer capacities and devices.")
        pre_adjoint = torch.empty((capacity, _FFN_WIDTH), dtype=torch.float32, device=device)
        output_adjoint = torch.empty((capacity, _D_MODEL), dtype=torch.float32, device=device)
        for ffn in experts:
            ffn.expert_pre_adjoint_scratch = pre_adjoint
            ffn.expert_output_adjoint_scratch = output_adjoint

    def forward(self, tokens: torch.Tensor, *, global_step: int) -> torch.Tensor:
        """Return next-token logits and preserve the declared top-2 objective."""

        return super().forward(tokens, global_step=global_step)

    def moe_route_count_facts_for_step(self, global_step: int) -> tuple[tuple[int, int, int, int], ...]:
        """Return host-owned MoE route-count facts for the exact training step."""

        rows: list[tuple[int, int, int, int]] = []
        for layer in self.layers:
            if not isinstance(layer.ffn, _Top2MoEFFN):
                continue
            row = layer.ffn.route_count_device_facts_for_step(global_step)
            rows.append(tuple(int(value) for value in row.detach().cpu().tolist()))
        if len(rows) != 2:
            raise CATConfigurationError(f"MoE route facts are incomplete for global_step={global_step}.")
        return tuple(rows)

    def moe_route_count_device_facts_for_step(self, global_step: int) -> tuple[torch.Tensor, ...]:
        """Return detached device route-count vectors for the exact training step."""

        rows: list[torch.Tensor] = []
        for layer in self.layers:
            if not isinstance(layer.ffn, _Top2MoEFFN):
                continue
            rows.append(layer.ffn.route_count_device_facts_for_step(global_step))
        if len(rows) != 2:
            raise CATConfigurationError(f"MoE route facts are incomplete for global_step={global_step}.")
        return tuple(rows)

    @property
    def routing_activity(self) -> tuple[torch.Tensor, ...]:
        """Return current bounded pre-route and reroute counts for each MoE layer."""

        return tuple(layer.ffn.route_activity_device for layer in self.layers
                     if isinstance(layer.ffn, _Top2MoEFFN) and layer.ffn.route_fact_step is not None)

    @property
    def routing_status(self) -> tuple[torch.Tensor, ...]:
        """Return each MoE layer's route failure latch."""

        return tuple(layer.ffn.route_fatal_status for layer in self.layers
                     if isinstance(layer.ffn, _Top2MoEFFN))

    @property
    def routing_counts(self) -> tuple[torch.Tensor, ...]:
        """Return the routing counts result for the supplied inputs."""
        return tuple(
            layer.ffn.last_expert_counts
            for layer in self.layers
            if isinstance(layer.ffn, _Top2MoEFFN) and layer.ffn.last_expert_counts is not None
        )

    @property
    def routing_diagnostics(self) -> tuple[dict[str, torch.Tensor], ...]:
        """Return saved pre-reroute and post-reroute expert choices for MoE layers."""

        rows: list[dict[str, torch.Tensor]] = []
        for layer in self.layers:
            if not isinstance(layer.ffn, _Top2MoEFFN):
                continue
            if (
                layer.ffn.last_expert_counts is None
                or layer.ffn.last_pre_reroute_indices is None
                or layer.ffn.last_post_reroute_indices is None
            ):
                continue
            rows.append(
                {
                    "post_counts": layer.ffn.last_expert_counts,
                    "pre_indices": layer.ffn.last_pre_reroute_indices,
                    "post_indices": layer.ffn.last_post_reroute_indices,
                }
            )
        return tuple(rows)


def build_wikitext2_data(config: Any) -> tuple[Any, Any]:
    """Validate the pinned revision and build non-overlapping token windows."""

    _require_wikitext_config(config)
    root = Path(config.data.root)
    _verify_prepared_wikitext(root, Path(config.data.prepared_manifest))
    rows = {split: _read_rows(root / f"wikitext2/{split}.jsonl") for split in _EXPECTED_ROWS}
    for split, expected in _EXPECTED_ROWS.items():
        if len(rows[split]) != expected:
            raise CATConfigurationError(
                f"WikiText-2 {split} row count must be {expected}; got {len(rows[split])}."
            )
    vocabulary = build_wikitext_vocabulary(rows["train"])
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    train_rows = subset_sequence(
        rows["train"],
        subset_indices(
            config.data,
            "train_examples",
            len(rows["train"]),
            root_seed=int(config.experiment.seed),
            domain="wikitext2_train",
        ),
    )
    validation_rows = subset_sequence(
        rows["validation"],
        subset_indices(
            config.data,
            "val_examples",
            len(rows["validation"]),
            root_seed=int(config.experiment.seed),
            domain="wikitext2_validation",
        ),
    )
    train_windows = build_nonoverlapping_windows(train_rows, token_to_id)
    validation_windows = build_nonoverlapping_windows(validation_rows, token_to_id)
    try:
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise CATConfigurationError("PyTorch DataLoader is required for WikiText-2.") from exc
    generator = torch.Generator()
    generator.manual_seed(derive_seed(int(config.experiment.seed), "dataloader_order", 0))
    common = {
        "batch_size": config.data.batch_size,
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "drop_last": False,
    }
    train_loader = _EpochSeededLoader(
        DataLoader(
            _TokenWindowDataset(train_windows),
            shuffle=True,
            generator=generator,
            **common,
        ),
        root_seed=int(config.experiment.seed),
        domain="dataloader_order",
    )
    validation_loader = DataLoader(
        _TokenWindowDataset(validation_windows),
        shuffle=False,
        **common,
    )
    return train_loader, validation_loader


def _build_wikitext_geometry(model: nn.Module, config: Any) -> _Geometry:
    """Emit compact natural Transformer components or complete expert units."""

    protocol_id = config.use_case.protocol_id
    if protocol_id == "moe_wikitext2":
        if not isinstance(model, WikiText2MoE):
            raise CATConfigurationError("MoE parameter mapping requires WikiText2MoE.")
        return _build_expert_map(model, config)
    if protocol_id != "transformer_wikitext2" or not isinstance(model, WikiText2Transformer):
        raise CATConfigurationError("Transformer mapping requires WikiText2Transformer.")
    return _build_transformer_map(model, config)




def _bind_wikitext_parameter_closure(model: nn.Module, config: Any, selection: Any, runtime: Any, step: int) -> None:
    """Bind complete FFN/expert units selected for this parameter-closure step."""

    if config.cat is None or config.cat.closure != "parameter":
        return
    selected_ids = tuple(getattr(selection.diagnostics, "selected_unit_ids", ()))
    full_active = runtime._selection_is_full_active(step)
    unit = str(config.cat.selector["unit"])
    if unit == "ffn_block":
        layer_indices = tuple(range(len(model.layers)))
        by_layer: dict[int, list[int]] = {layer: [] for layer in layer_indices}
        if full_active:
            by_layer = {layer: list(range(_FFN_WIDTH // 64)) for layer in layer_indices}
        else:
            for unit_id in selected_ids:
                parts = unit_id.split(":")
                if len(parts) != 4 or parts[0] != "layer" or parts[2] != "ffn_block":
                    raise CATConfigurationError(f"Unexpected FFN closure unit id {unit_id!r}.")
                by_layer[int(parts[1])].append(int(parts[3]))
        for layer_index, layer in enumerate(model.layers):
            if not isinstance(layer.ffn, _DenseFFN):
                raise CATConfigurationError("FFN parameter closure requires dense FFN layers.")
            layer.ffn.bind_parameter_closure(by_layer[layer_index])
        return
    if unit == "expert":
        by_layer = {2: [], 5: []}
        if full_active:
            by_layer = {2: list(range(4)), 5: list(range(4))}
        else:
            for unit_id in selected_ids:
                parts = unit_id.split(":")
                if len(parts) != 4 or parts[0] != "layer" or parts[2] != "expert":
                    raise CATConfigurationError(f"Unexpected expert closure unit id {unit_id!r}.")
                by_layer[int(parts[1])].append(int(parts[3]))
        for layer_index in (2, 5):
            ffn = model.layers[layer_index].ffn
            if not isinstance(ffn, _Top2MoEFFN):
                raise CATConfigurationError("Expert parameter closure requires MoE layers 3 and 6.")
            ffn.bind_parameter_closure(by_layer[layer_index])
        return
    raise CATConfigurationError(f"Parameter closure is unsupported for WikiText unit {unit!r}.")

def _bind_wikitext_native_parameter_closure_views(
    model: nn.Module,
    config: Any,
    selector: Any,
) -> None:
    """Bind native selector-unit mask views once before measured execution."""

    if config.cat is None or config.cat.closure != "parameter":
        return
    unit = str(config.cat.selector["unit"])
    unit_ids = selector.native_unit_ids
    unit_mask = selector.native_selected_unit_mask
    if unit == "ffn_block":
        layer_indices = tuple(range(len(model.layers)))
        expected = tuple(
            f"layer:{layer}:ffn_block:{block}"
            for layer in layer_indices
            for block in range(_FFN_WIDTH // 64)
        )
        if unit_ids != expected or unit_mask.numel() != len(expected):
            raise CATConfigurationError("native FFN selector-unit order does not match the model graph")
        for layer_index, layer in enumerate(model.layers):
            if not isinstance(layer.ffn, _DenseFFN):
                raise CATConfigurationError("native FFN closure requires dense FFN layers")
            start = layer_index * (_FFN_WIDTH // 64)
            layer.ffn.bind_native_parameter_closure(
                unit_mask.narrow(0, start, _FFN_WIDTH // 64)
            )
        return
    if unit == "expert":
        expected = tuple(
            f"layer:{layer}:expert:{expert}"
            for layer in (2, 5)
            for expert in range(4)
        )
        if unit_ids != expected or unit_mask.numel() != len(expected):
            raise CATConfigurationError("native MoE selector-unit order does not match the model graph")
        for ordinal, layer_index in enumerate((2, 5)):
            ffn = model.layers[layer_index].ffn
            if not isinstance(ffn, _Top2MoEFFN):
                raise CATConfigurationError("native expert closure requires MoE layers 3 and 6")
            ffn.bind_native_parameter_closure(unit_mask.narrow(0, ordinal * 4, 4))
        return
    raise CATConfigurationError(f"Native parameter closure is unsupported for WikiText unit {unit!r}.")


def _candidate_linear_names(
    model: nn.Module,
    config: Any,
    *,
    full_native_baseline: bool = False,
) -> tuple[str, ...]:
    """Return Linear modules whose parameter values use native exact-source ops.

    CAT routes include only the selected natural surface.  ``baseline_cpp``
    includes every Linear module, while embeddings and normalisation remain
    explicit forced-active framework operations as permitted by SPEC §2.17.
    """

    unit = None if config.cat is None else str(config.cat.selector["unit"])
    names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if full_native_baseline:
            names.append(name)
            continue
        is_attention = ".attention." in name
        is_dense_ffn = ".ffn.linear" in name
        is_expert = ".ffn.experts." in name
        if unit == "transformer_natural_component" and (is_attention or is_dense_ffn):
            names.append(name)
        elif unit == "attention_head" and is_attention:
            names.append(name)
        elif unit == "ffn_block" and is_dense_ffn:
            names.append(name)
        elif unit == "expert" and is_expert:
            names.append(name)
    if not names:
        label = "baseline_cpp" if full_native_baseline else repr(unit)
        raise CATConfigurationError(f"WikiText-2 selector surface {label} owns no Linear modules.")
    return tuple(names)


def _install_linear_source_hooks(model: nn.Module, state: dict[str, Any]) -> tuple[Any, ...]:
    """Capture each Linear input and differentiable output without parameter hooks."""

    handles: list[Any] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        def capture(_module: Any, inputs: tuple[torch.Tensor, ...], output: torch.Tensor, *, name: str = name) -> None:
            """Return the capture result for the supplied inputs."""
            if not inputs:
                raise CATConfigurationError(f"Linear source hook for {name} received no input.")
            state.setdefault("linear_sources", {})[name] = (inputs[0].detach(), output)

        handles.append(module.register_forward_hook(capture))
    return tuple(handles)


def _transformer_tensor_active_prefix_capacity(
    coordinate_count: int,
    component_runs: tuple[tuple[tuple[int, int, int], ...], ...],
    forced_runs: tuple[tuple[int, int, int], ...],
    config: Any,
) -> int:
    """Bound tensor active-prefix scratch from the retained component ranges."""
    if config.cat is None:
        raise CATConfigurationError("Transformer tensor CAT prefix capacity requires CAT config.")
    return coordinate_count


def _build_transformer_tensor_route_scratch(coordinate_count: int, component_runs: tuple, forced_runs: tuple, config: Any) -> dict[str, torch.Tensor]:
    """Build setup-owned CUDA scratch for the Transformer tensor CAT route."""

    capacity = _transformer_tensor_active_prefix_capacity(coordinate_count, component_runs, forced_runs, config)
    return {
        "ordinal": torch.arange(capacity, dtype=torch.int64, device="cuda"),
        "prefix_mask": torch.empty(capacity, dtype=torch.bool, device="cuda"),
    }


def _parameter_span_lookup(
    parameter_pairs: tuple[tuple[str, nn.Parameter], ...],
    parameter_offsets: tuple[tuple[int, int], ...],
) -> dict[str, tuple[int, int]]:
    """Index retained offsets without changing parameter order."""
    return {name: offsets for (name, _), offsets in zip(parameter_pairs, parameter_offsets, strict=True)}


def _flat_parameter_value(value: torch.Tensor) -> torch.Tensor:
    """Return a contiguous FP32 flat parameter adjoint on the same device."""

    return value.reshape(-1).to(dtype=torch.float32).contiguous()


def _copy_parameter_value(
    values: torch.Tensor,
    spans: Mapping[str, Any],
    name: str,
    value: torch.Tensor,
    active_indices: torch.Tensor | None = None,
    active_count: torch.Tensor | None = None,
    compact_output: bool | None = None,
) -> None:
    """Write one parameter adjoint into full or compact CAT-owned storage."""

    entry = spans[name]
    flat = _flat_parameter_value(value)
    if active_indices is None:
        values.narrow(0, int(entry[0]), int(entry[1] - entry[0])).copy_(flat)
        return
    if active_count is None:
        raise CATConfigurationError("compact parameter output requires active count")
    positions = torch.arange(active_indices.numel(), dtype=torch.int64, device=active_indices.device)
    mask = (
        (positions < active_count.to(dtype=torch.int64))
        & (active_indices >= int(entry[0]))
        & (active_indices < int(entry[1]))
    )
    selected_positions = torch.nonzero(mask, as_tuple=False).flatten()
    selected_indices = active_indices.index_select(0, selected_positions)
    if compact_output is None:
        compact_output = values.numel() < max(stop for _, stop in spans.values())
    destination = selected_positions if compact_output else selected_indices
    values.index_copy_(
        0,
        destination,
        flat.index_select(0, selected_indices - int(entry[0])),
    )


def _linear_adjoint(
    module: nn.Linear,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return input, weight and optional bias adjoints for one Linear module."""

    source_2d = source.reshape(-1, int(module.in_features)).to(dtype=torch.float32)
    output_2d = output_adjoint.reshape(-1, int(module.out_features)).to(dtype=torch.float32)
    input_adjoint = output_2d.matmul(module.weight.detach().to(dtype=torch.float32))
    weight_adjoint = output_2d.transpose(0, 1).matmul(source_2d)
    bias_adjoint = output_2d.sum(dim=0) if module.bias is not None else None
    return input_adjoint.reshape(source.shape), weight_adjoint, bias_adjoint


def _linear_input_adjoint(
    module: nn.Linear,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
) -> torch.Tensor:
    """Return only the activation adjoint for one Linear module."""

    output_2d = output_adjoint.reshape(-1, int(module.out_features)).to(dtype=torch.float32)
    input_adjoint = output_2d.matmul(module.weight.detach().to(dtype=torch.float32))
    return input_adjoint.reshape(source.shape)


def _linear_parameter_adjoint(
    module: nn.Linear,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return full weight and optional bias adjoints for non-native Linear paths."""

    source_2d = source.reshape(-1, int(module.in_features)).to(dtype=torch.float32)
    output_2d = output_adjoint.reshape(-1, int(module.out_features)).to(dtype=torch.float32)
    weight_adjoint = output_2d.transpose(0, 1).matmul(source_2d)
    bias_adjoint = output_2d.sum(dim=0) if module.bias is not None else None
    return weight_adjoint, bias_adjoint


def _deterministic_index_add(
    destination: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Accumulate repeated rows in a fixed order on the owning CUDA device."""

    if indices.numel() == 0:
        return
    order = torch.argsort(indices, stable=True)
    sorted_indices = indices.index_select(0, order)
    sorted_values = values.index_select(0, order)
    unique_indices, lengths = torch.unique_consecutive(sorted_indices, return_counts=True)
    reduced_values = torch.segment_reduce(sorted_values, "sum", lengths=lengths)
    destination.index_copy_(
        0,
        unique_indices,
        destination.index_select(0, unique_indices) + reduced_values,
    )


def _emit_selected_linear_parameter_values(
    *,
    module: nn.Linear,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
    name: str,
    active_prefix: torch.Tensor,
    active_prefix_mask: torch.Tensor,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    compact_output: bool | None = None,
) -> None:
    """Write selected Linear parameter adjoints without forming a dense parameter tensor."""

    source_2d = source.reshape(-1, int(module.in_features)).to(dtype=torch.float32)
    output_2d = output_adjoint.reshape(-1, int(module.out_features)).to(dtype=torch.float32)
    positions = torch.arange(active_prefix.numel(), dtype=torch.int64, device=active_prefix.device)
    active = active_prefix[active_prefix_mask]
    active_positions = positions[active_prefix_mask]
    if compact_output is None:
        compact_output = values.numel() < max(stop for _, stop in spans.values())
    weight = spans[f"{name}.weight"]
    weight_start = int(weight[0])
    weight_stop = int(weight[1])
    weight_mask = (active >= weight_start) & (active < weight_stop)
    local_weight = active[weight_mask] - weight_start
    output_weight_positions = active_positions[weight_mask]
    chunk = 4096
    for offset in range(0, int(local_weight.numel()), chunk):
        local = local_weight.narrow(0, offset, min(chunk, int(local_weight.numel()) - offset))
        rows = torch.div(local, int(module.in_features), rounding_mode="floor")
        cols = local.remainder(int(module.in_features))
        selected = (output_2d.index_select(1, rows) * source_2d.index_select(1, cols)).sum(dim=0)
        destination = (
            output_weight_positions.narrow(0, offset, local.numel())
            if compact_output
            else local + weight_start
        )
        values.index_copy_(0, destination, selected)
    bias = spans.get(f"{name}.bias")
    if bias is None:
        return
    bias_start = int(bias[0])
    bias_stop = int(bias[1])
    bias_mask = (active >= bias_start) & (active < bias_stop)
    local_bias = active[bias_mask] - bias_start
    output_bias_positions = active_positions[bias_mask]
    if int(local_bias.numel()) > 0:
        destination = output_bias_positions if compact_output else local_bias + bias_start
        values.index_copy_(0, destination, output_2d.index_select(1, local_bias).sum(dim=0))


def _emit_linear_parameter_values(
    *,
    module: nn.Linear,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
    name: str,
    native_names: set[str],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    copy_native_full_parameters: bool,
    use_native_selected_ops: bool,
    active_prefix: torch.Tensor | None,
    active_prefix_mask: torch.Tensor | None,
    native_mixed: bool = False,
    compact_output: bool | None = None,
) -> torch.Tensor:
    """Store one Linear adjoint and return its input adjoint."""

    if compact_output is None:
        compact_output = values.numel() < max(stop for _, stop in spans.values())
    if source.numel() == 0:
        if active_prefix is None:
            active_positions = torch.arange(active_indices.numel(), device=active_indices.device)
            active = active_indices[active_positions < active_count.to(dtype=torch.int64)]
        else:
            if active_prefix_mask is None:
                raise CATConfigurationError("empty expert route requires an active coordinate prefix mask")
            active = active_prefix[active_prefix_mask]
            active_positions = torch.nonzero(active_prefix_mask, as_tuple=False).flatten()
        for parameter_name in ("weight", "bias"):
            span = spans.get(f"{name}.{parameter_name}")
            if span is not None:
                selected_mask = (active >= int(span[0])) & (active < int(span[1]))
                selected = active[selected_mask]
                destination = selected if not compact_output else active_positions[selected_mask]
                values.index_fill_(0, destination, 0.0)
        return torch.zeros_like(source)

    input_adjoint = _linear_input_adjoint(module, source, output_adjoint)
    if name in native_names:
        if copy_native_full_parameters:
            source_2d = source.reshape(-1, int(module.in_features)).to(dtype=torch.float32)
            output_2d = output_adjoint.reshape(-1, int(module.out_features)).to(dtype=torch.float32)
            weight = spans[f"{name}.weight"]
            bias = spans.get(f"{name}.bias")
            torch.ops.CAT.linear_all_active_backward_values(
                source_2d,
                output_2d,
                max(int(stop) for _, stop in spans.values()),
                int(weight[0]),
                int(bias[0]) if bias is not None else int(weight[1]),
                bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
            return input_adjoint
        if not use_native_selected_ops:
            if active_prefix is None or active_prefix_mask is None:
                raise CATConfigurationError("Transformer tensor selected Linear route requires active-prefix scratch.")
            _emit_selected_linear_parameter_values(
                module=module,
                source=source,
                output_adjoint=output_adjoint,
                name=name,
                active_prefix=active_prefix,
                active_prefix_mask=active_prefix_mask,
                values=values,
                spans=spans,
                compact_output=compact_output,
            )
            return input_adjoint
        weight = spans[f"{name}.weight"]
        bias = spans.get(f"{name}.bias")
        bias_start = int(bias[0]) if bias is not None else int(weight[1])
        op_name = (
            "moe_active_expert_backward_values_from_state_out"
            if ".ffn.experts." in name
            else "attention_head_backward_values_out"
            if ".attention." in name
            else "ffn_block_backward_values_out"
            if ".ffn.linear" in name
            else "linear_selected_backward_values"
        )
        if op_name == "moe_active_expert_backward_values_from_state_out":
            positions = torch.arange(active_indices.numel(), dtype=torch.int64, device=active_indices.device)
            _emit_selected_linear_parameter_values(
                module=module,
                source=source,
                output_adjoint=output_adjoint,
                name=name,
                active_prefix=active_indices,
                active_prefix_mask=positions < active_count.to(dtype=torch.int64),
                values=values,
                spans=spans,
                compact_output=compact_output,
            )
            return input_adjoint
        graph_source = source.reshape(-1, int(module.in_features)).contiguous()
        graph_adjoint = output_adjoint.reshape(-1, int(module.out_features)).contiguous()
        if native_mixed:
            # Native mixed kernels consume the loss-scaled FP16 model-facing adjoint.
            graph_adjoint = (graph_adjoint * 1024.0).to(dtype=torch.float16)
            graph_source = graph_source.to(dtype=torch.float16)
        else:
            graph_adjoint = graph_adjoint.to(dtype=torch.float32)
            graph_source = graph_source.to(dtype=torch.float32)
        if op_name == "linear_selected_backward_values":
            getattr(torch.ops.CAT, op_name)(
                graph_source,
                graph_adjoint,
                active_indices,
                active_count,
                max(int(stop) for _, stop in spans.values()),
                int(weight[0]),
                bias_start,
                int(module.out_features),
                int(module.in_features),
                bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
        else:
            getattr(torch.ops.CAT, op_name)(
                graph_source,
                graph_adjoint,
                active_indices,
                active_count,
                max(int(stop) for _, stop in spans.values()),
                int(weight[0]),
                bias_start,
                int(module.out_features),
                int(module.in_features),
                bias is not None,
                fatal_selector_status,
                fatal_estimator_status,
                values,
            )
        return input_adjoint
    weight_adjoint, bias_adjoint = _linear_parameter_adjoint(module, source, output_adjoint)
    _copy_parameter_value(
        values, spans, f"{name}.weight", weight_adjoint, active_indices, active_count,
        compact_output=compact_output,
    )
    if bias_adjoint is not None:
        _copy_parameter_value(
            values, spans, f"{name}.bias", bias_adjoint, active_indices, active_count,
            compact_output=compact_output,
        )
    return input_adjoint


def _emit_compact_linear_parameter_values(
    *,
    module: nn.Linear,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
    input_indices: torch.Tensor | None,
    output_indices: torch.Tensor | None,
    name: str,
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    compact_output: bool | None = None,
) -> torch.Tensor:
    """Emit selected Linear values while retaining compact closure dimensions."""

    active_positions = torch.arange(active_indices.numel(), device=active_indices.device)
    active_mask = active_positions < active_count.to(dtype=torch.int64)
    active = active_indices[active_mask]
    active_positions = active_positions[active_mask]
    if compact_output is None:
        compact_output = values.numel() < max(stop for _, stop in spans.values())
    weight_start, weight_stop = (int(value) for value in spans[f"{name}.weight"])
    weight_mask = (active >= weight_start) & (active < weight_stop)
    local_weight = active[weight_mask] - weight_start
    output_weight_positions = active_positions[weight_mask]
    bias = spans.get(f"{name}.bias")
    local_bias = None
    if bias is not None:
        bias_start, bias_stop = (int(value) for value in bias)
        bias_mask = (active >= bias_start) & (active < bias_stop)
        local_bias = active[bias_mask] - bias_start
        output_bias_positions = active_positions[bias_mask]
    output_2d = None
    empty_input = int(source.shape[-1]) == 0
    empty_output = int(output_adjoint.shape[-1]) == 0
    if (
        not empty_output
        and (int(local_weight.numel()) > 0 or (local_bias is not None and int(local_bias.numel()) > 0))
    ):
        output_2d = output_adjoint.reshape(-1, int(output_adjoint.shape[-1])).to(dtype=torch.float32)
    rows = torch.div(local_weight, int(module.in_features), rounding_mode="floor")
    cols = local_weight.remainder(int(module.in_features))
    row_positions = rows if output_indices is None else torch.searchsorted(output_indices, rows)
    col_positions = cols if input_indices is None else torch.searchsorted(input_indices, cols)
    if int(local_weight.numel()) > 0:
        if empty_input or empty_output:
            destination = output_weight_positions if compact_output else local_weight + weight_start
            values.index_fill_(0, destination, 0.0)
        else:
            source_2d = source.reshape(-1, int(source.shape[-1])).to(dtype=torch.float32)
            if output_2d is None:
                raise CATConfigurationError("selected compact Linear weights have no output adjoint.")
            selected = (
                output_2d.index_select(1, row_positions)
                * source_2d.index_select(1, col_positions)
            ).sum(dim=0)
            destination = output_weight_positions if compact_output else local_weight + weight_start
            values.index_copy_(0, destination, selected)
    if local_bias is not None:
        bias_positions = local_bias if output_indices is None else torch.searchsorted(output_indices, local_bias)
        if int(local_bias.numel()) > 0:
            if empty_output:
                destination = output_bias_positions if compact_output else local_bias + bias_start
                values.index_fill_(0, destination, 0.0)
            else:
                if output_2d is None:
                    raise CATConfigurationError("selected compact Linear biases have no output adjoint.")
                destination = output_bias_positions if compact_output else local_bias + bias_start
                values.index_copy_(0, destination, output_2d.index_select(1, bias_positions).sum(dim=0))
    weight = module.weight.detach()
    if output_indices is not None:
        weight = weight.index_select(0, output_indices)
    if input_indices is not None:
        weight = weight.index_select(1, input_indices)
    return torch.matmul(output_adjoint, weight)


def _layer_norm_adjoint(
    *,
    module: nn.LayerNorm,
    source: torch.Tensor,
    output_adjoint: torch.Tensor,
    name: str,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    active_indices: torch.Tensor | None = None,
    active_count: torch.Tensor | None = None,
    compact_output: bool | None = None,
) -> torch.Tensor:
    """Store LayerNorm parameter adjoints and return the source adjoint."""

    source_fp32 = source.to(dtype=torch.float32)
    output_fp32 = output_adjoint.to(dtype=torch.float32)
    mean = source_fp32.mean(dim=-1, keepdim=True)
    centred = source_fp32 - mean
    variance = centred.square().mean(dim=-1, keepdim=True)
    reciprocal_std = torch.rsqrt(variance + float(module.eps))
    normalised = centred * reciprocal_std
    weight = module.weight.detach().to(dtype=torch.float32)
    axes = tuple(range(output_fp32.ndim - 1))
    _copy_parameter_value(
        values,
        spans,
        f"{name}.weight",
        (output_fp32 * normalised).sum(dim=axes),
        active_indices,
        active_count,
        compact_output=compact_output,
    )
    _copy_parameter_value(
        values,
        spans,
        f"{name}.bias",
        output_fp32.sum(dim=axes),
        active_indices,
        active_count,
        compact_output=compact_output,
    )
    hidden = int(source.shape[-1])
    scaled = output_fp32 * weight
    summed = scaled.sum(dim=-1, keepdim=True)
    projected = (scaled * normalised).sum(dim=-1, keepdim=True)
    return (scaled * hidden - summed - normalised * projected) * (reciprocal_std / hidden)


def _gelu_adjoint(source: torch.Tensor, output_adjoint: torch.Tensor) -> torch.Tensor:
    """Return the exact GELU input adjoint for approximate='none'."""

    source_fp32 = source.to(dtype=torch.float32)
    output_fp32 = output_adjoint.to(dtype=torch.float32)
    cdf = 0.5 * (1.0 + torch.erf(source_fp32 / math.sqrt(2.0)))
    pdf_term = source_fp32 * torch.exp(-0.5 * source_fp32.square()) / math.sqrt(2.0 * math.pi)
    return output_fp32 * (cdf + pdf_term)


def _cross_entropy_logits_adjoint(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return the mean cross-entropy logits adjoint for one saved batch."""

    flat_logits = logits.float().reshape(-1, int(logits.shape[-1]))
    flat_targets = targets.reshape(-1)
    probabilities = torch.softmax(flat_logits, dim=-1)
    row_ids = torch.arange(flat_targets.numel(), device=flat_targets.device, dtype=torch.int64)
    probabilities[row_ids, flat_targets] -= 1.0
    probabilities /= float(flat_targets.numel())
    return probabilities.reshape(logits.shape)


def _attention_adjoint(
    *,
    layer_index: int,
    attention: _CausalSelfAttention,
    output_adjoint: torch.Tensor,
    native_names: set[str],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    copy_native_full_parameters: bool,
    use_native_selected_ops: bool,
    active_prefix: torch.Tensor | None,
    active_prefix_mask: torch.Tensor | None,
    native_mixed: bool,
    compact_output: bool = False,
) -> torch.Tensor:
    """Store attention Linear adjoints and return the block input adjoint."""

    prefix = f"layers.{layer_index}.attention"
    state = attention.native_state
    residual_adjoint = attention.residual_dropout.backward_out(output_adjoint.contiguous())
    context_adjoint = _emit_linear_parameter_values(
        module=attention.output,
        source=state["context"],
        output_adjoint=residual_adjoint,
        name=f"{prefix}.output",
        native_names=native_names,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        values=values,
        spans=spans,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=use_native_selected_ops,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
        native_mixed=native_mixed,
        compact_output=compact_output,
    )
    batch, length, _ = context_adjoint.shape
    context_heads = context_adjoint.reshape(batch, length, _HEAD_COUNT, _HEAD_WIDTH).transpose(1, 2)
    dropped_probabilities = state["dropped_probabilities"].to(dtype=torch.float32)
    probabilities = state["probabilities"].to(dtype=torch.float32)
    query = state["query"].to(dtype=torch.float32)
    key = state["key"].to(dtype=torch.float32)
    value = state["value"].to(dtype=torch.float32)
    dropped_adjoint = torch.matmul(context_heads, value.transpose(-1, -2))
    value_adjoint = torch.matmul(dropped_probabilities.transpose(-1, -2), context_heads)
    probability_adjoint = attention.attention_dropout.backward_out(dropped_adjoint.contiguous())
    score_adjoint = probabilities * (
        probability_adjoint - (probability_adjoint * probabilities).sum(dim=-1, keepdim=True)
    )
    scale = 1.0 / math.sqrt(_HEAD_WIDTH)
    query_adjoint = torch.matmul(score_adjoint, key) * scale
    key_adjoint = torch.matmul(score_adjoint.transpose(-1, -2), query) * scale
    source = state["input"]
    query_adjoint = query_adjoint.transpose(1, 2).reshape(batch, length, _D_MODEL)
    key_adjoint = key_adjoint.transpose(1, 2).reshape(batch, length, _D_MODEL)
    value_adjoint = value_adjoint.transpose(1, 2).reshape(batch, length, _D_MODEL)
    source_adjoint = _emit_linear_parameter_values(
        module=attention.query,
        source=source,
        output_adjoint=query_adjoint,
        name=f"{prefix}.query",
        native_names=native_names,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        values=values,
        spans=spans,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=use_native_selected_ops,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
        native_mixed=native_mixed,
        compact_output=compact_output,
    )
    source_adjoint += _emit_linear_parameter_values(
        module=attention.key,
        source=source,
        output_adjoint=key_adjoint,
        name=f"{prefix}.key",
        native_names=native_names,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        values=values,
        spans=spans,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=use_native_selected_ops,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
        native_mixed=native_mixed,
        compact_output=compact_output,
    )
    source_adjoint += _emit_linear_parameter_values(
        module=attention.value,
        source=source,
        output_adjoint=value_adjoint,
        name=f"{prefix}.value",
        native_names=native_names,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        values=values,
        spans=spans,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=use_native_selected_ops,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
        native_mixed=native_mixed,
        compact_output=compact_output,
    )
    return source_adjoint


def _dense_ffn_adjoint(
    *,
    layer_index: int,
    ffn: _DenseFFN,
    output_adjoint: torch.Tensor,
    native_names: set[str],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    copy_native_full_parameters: bool,
    use_native_selected_ops: bool,
    active_prefix: torch.Tensor | None,
    active_prefix_mask: torch.Tensor | None,
    native_mixed: bool,
    compact_output: bool = False,
) -> torch.Tensor:
    """Store dense FFN Linear adjoints and return the block input adjoint."""

    prefix = f"layers.{layer_index}.ffn"
    state = ffn.native_state
    residual_adjoint = ffn.residual_dropout.backward_out(output_adjoint.contiguous())
    if ffn.parameter_closure_enabled:
        rows = state.get("closure_rows")
        if rows is None:
            raise CATConfigurationError("FFN parameter closure state has no selected rows.")
        hidden_adjoint = _emit_compact_linear_parameter_values(
            module=ffn.linear2,
            source=state["linear2_input"],
            output_adjoint=residual_adjoint,
            input_indices=rows,
            output_indices=None,
            name=f"{prefix}.linear2",
            active_indices=active_indices,
            active_count=active_count,
            values=values,
            spans=spans,
            compact_output=compact_output,
        )
    else:
        hidden_adjoint = _emit_linear_parameter_values(
            module=ffn.linear2,
            source=state["linear2_input"],
            output_adjoint=residual_adjoint,
            name=f"{prefix}.linear2",
            native_names=native_names,
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
            spans=spans,
            copy_native_full_parameters=copy_native_full_parameters,
            use_native_selected_ops=use_native_selected_ops,
            active_prefix=active_prefix,
            active_prefix_mask=active_prefix_mask,
            native_mixed=native_mixed,
            compact_output=compact_output,
        )
    hidden_adjoint = ffn.activation_dropout.backward_out(hidden_adjoint.contiguous())
    pre_gelu_source = state["pre_gelu"]
    pre_gelu_adjoint = _gelu_adjoint(pre_gelu_source, hidden_adjoint)
    if ffn.parameter_closure_enabled:
        return _emit_compact_linear_parameter_values(
            module=ffn.linear1,
            source=state["input"],
            output_adjoint=pre_gelu_adjoint,
            input_indices=None,
            output_indices=rows,
            name=f"{prefix}.linear1",
            active_indices=active_indices,
            active_count=active_count,
            values=values,
            spans=spans,
            compact_output=compact_output,
        )
    return _emit_linear_parameter_values(
        module=ffn.linear1,
        source=state["input"],
        output_adjoint=pre_gelu_adjoint,
        name=f"{prefix}.linear1",
        native_names=native_names,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        values=values,
        spans=spans,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=use_native_selected_ops,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
        native_mixed=native_mixed,
        compact_output=compact_output,
    )


def _moe_ffn_adjoint(
    *,
    layer_index: int,
    ffn: _Top2MoEFFN,
    output_adjoint: torch.Tensor,
    native_names: set[str],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    values: torch.Tensor,
    spans: Mapping[str, Any],
    copy_native_full_parameters: bool,
    use_native_selected_ops: bool,
    active_prefix: torch.Tensor | None,
    active_prefix_mask: torch.Tensor | None,
    native_mixed: bool,
    compact_output: bool = False,
) -> torch.Tensor:
    """Store MoE FFN adjoints and return the block input adjoint."""

    prefix = f"layers.{layer_index}.ffn"
    state = ffn.native_state
    shape = tuple(int(value) for value in state["shape"])
    residual_adjoint = ffn.residual_dropout.backward_out(output_adjoint.contiguous()).reshape(-1, _D_MODEL)
    token_count = int(state["input"].shape[0])
    source_workspace = state["source_adjoint_workspace"]
    weight_workspace = state["routed_weight_adjoint_workspace"]
    route_width = int(state["weights"].shape[1])
    router_workspace = state["router_adjoint_workspace"]
    if token_count > int(source_workspace.shape[0]):
        raise CATConfigurationError("MoE backward batch exceeds setup-owned native workspace capacity.")
    source_adjoint = source_workspace.narrow(0, 0, token_count)
    weight_adjoint_output = weight_workspace.narrow(0, 0, token_count)
    weight_adjoint = weight_adjoint_output.narrow(1, 0, route_width)
    router_output_adjoint = router_workspace.narrow(0, 0, token_count)
    if state.get("native_dispatch", False) and use_native_selected_ops:
        torch.ops.CAT.moe_guarded_scratch_zero_out(
            source_adjoint, weight_adjoint_output, router_output_adjoint,
            fatal_selector_status, fatal_estimator_status,
        )
    else:
        source_adjoint.zero_()
        weight_adjoint.zero_()
        router_output_adjoint.zero_()
    if state.get("native_dispatch", False):
        if (copy_native_full_parameters or not use_native_selected_ops) and active_prefix is None:
            active_positions = torch.arange(active_indices.numel(), device=active_indices.device)
            emission_prefix_mask = active_positions < active_count.to(dtype=torch.int64)
            emission_prefix = active_indices
        elif copy_native_full_parameters or not use_native_selected_ops:
            if active_prefix_mask is None:
                raise CATConfigurationError("native MoE backward active prefix mask is missing")
            emission_prefix = active_prefix
            emission_prefix_mask = active_prefix_mask
        for expert_id, expert in enumerate(ffn.experts):
            if not use_native_selected_ops:
                continue
            pre_adjoint = ffn.expert_pre_adjoint_scratch
            output_adjoint_scratch = ffn.expert_output_adjoint_scratch
            if pre_adjoint is None or output_adjoint_scratch is None:
                raise CATConfigurationError("MoE expert adjoint scratch was not prepared at setup.")
            torch.ops.CAT.moe_expert_backward_out(
                expert.native_state["input"],
                ffn.expert_pre_gelu_workspace[expert_id],
                ffn.expert_mask_workspace[expert_id],
                expert.native_state["dropped"],
                state["expert_values"][expert_id],
                residual_adjoint,
                state["route_positions"][expert_id],
                state["route_ranks"][expert_id],
                ffn.route_counts_device[expert_id],
                state["weights"],
                expert.linear1.weight,
                expert.linear2.weight,
                float(expert.activation_dropout.probability),
                fatal_selector_status,
                fatal_estimator_status,
                source_adjoint,
                weight_adjoint_output,
                pre_adjoint,
                output_adjoint_scratch,
            )
            for transform, source, gradient in (
                ("linear1", expert.native_state["input"], pre_adjoint),
                ("linear2", expert.native_state["dropped"], output_adjoint_scratch),
            ):
                name = f"{prefix}.experts.{expert_id}.{transform}"
                if name not in native_names:
                    continue
                module = getattr(expert, transform)
                weight = spans[f"{name}.weight"]
                bias = spans.get(f"{name}.bias")
                if copy_native_full_parameters:
                    torch.ops.CAT.moe_all_active_expert_backward_values_from_state_out(
                        source, gradient, ffn.route_counts_device[expert_id],
                        max(int(stop) for _, stop in spans.values()), int(weight[0]),
                        int(bias[0]) if bias is not None else int(weight[1]),
                        int(module.out_features), int(module.in_features), bias is not None,
                        fatal_selector_status, fatal_estimator_status, values,
                    )
                else:
                    torch.ops.CAT.moe_active_expert_backward_values_from_state_out(
                        source, gradient, active_indices, active_count, ffn.route_counts_device[expert_id],
                        max(int(stop) for _, stop in spans.values()), int(weight[0]),
                        int(bias[0]) if bias is not None else int(weight[1]),
                        int(module.out_features), int(module.in_features), bias is not None,
                        fatal_selector_status, fatal_estimator_status, values,
                    )
        if not use_native_selected_ops:
            source_adjoint.zero_()
            weight_adjoint.zero_()
            for expert_id, expert in enumerate(ffn.experts):
                route_positions = state["route_positions"][expert_id]
                route_slots = torch.arange(route_positions.numel(), device=route_positions.device)
                route_mask = route_slots < ffn.route_counts_device[expert_id]
                positions = route_positions[route_mask]
                ranks = state["route_ranks"][expert_id][route_mask]
                native_input = expert.native_state["input"][route_mask]
                native_pre_gelu = ffn.expert_pre_gelu_workspace[expert_id][route_mask]
                native_mask = ffn.expert_mask_workspace[expert_id][route_mask]
                native_dropped = expert.native_state["dropped"][route_mask]
                routed_output_adjoint = residual_adjoint.index_select(0, positions)
                expert_output_adjoint = routed_output_adjoint * state["weights"][positions, ranks].unsqueeze(1)
                expert_values = state["expert_values"][expert_id][route_mask]
                weight_adjoint[positions, ranks] = (routed_output_adjoint * expert_values).sum(dim=1)
                expert_input_adjoint = _linear_input_adjoint(
                    expert.linear2,
                    native_dropped,
                    expert_output_adjoint,
                )
                keep_probability = 1.0 - float(expert.activation_dropout.probability)
                expert_input_adjoint = torch.where(
                    native_mask.to(dtype=torch.bool),
                    expert_input_adjoint / keep_probability,
                    torch.zeros_like(expert_input_adjoint),
                )
                expert_input_adjoint = _gelu_adjoint(native_pre_gelu, expert_input_adjoint)
                source_input_adjoint = _linear_input_adjoint(
                    expert.linear1,
                    native_input,
                    expert_input_adjoint,
                )
                _deterministic_index_add(source_adjoint, positions, source_input_adjoint)
                if copy_native_full_parameters or not use_native_selected_ops:
                    _emit_linear_parameter_values(
                        module=expert.linear2,
                        source=native_dropped,
                        output_adjoint=expert_output_adjoint,
                        name=f"{prefix}.experts.{expert_id}.linear2",
                        native_names=native_names,
                        active_indices=active_indices,
                        active_count=active_count,
                        fatal_selector_status=fatal_selector_status,
                        fatal_estimator_status=fatal_estimator_status,
                        values=values,
                        spans=spans,
                        copy_native_full_parameters=False,
                        use_native_selected_ops=use_native_selected_ops,
                        active_prefix=emission_prefix,
                        active_prefix_mask=emission_prefix_mask,
                        native_mixed=native_mixed,
                        compact_output=compact_output,
                    )
                    _emit_linear_parameter_values(
                        module=expert.linear1,
                        source=native_input,
                        output_adjoint=expert_input_adjoint,
                        name=f"{prefix}.experts.{expert_id}.linear1",
                        native_names=native_names,
                        active_indices=active_indices,
                        active_count=active_count,
                        fatal_selector_status=fatal_selector_status,
                        fatal_estimator_status=fatal_estimator_status,
                        values=values,
                        spans=spans,
                        copy_native_full_parameters=False,
                        use_native_selected_ops=use_native_selected_ops,
                        active_prefix=emission_prefix,
                        active_prefix_mask=emission_prefix_mask,
                        native_mixed=native_mixed,
                        compact_output=compact_output,
                    )
        weights = state["weights"].to(dtype=torch.float32)
        top_value_adjoint = weights * (
            weight_adjoint - (weight_adjoint * weights).sum(dim=1, keepdim=True)
        )
        if use_native_selected_ops:
            router_output_adjoint = torch.zeros_like(router_output_adjoint)
        router_output_adjoint.scatter_add_(1, state["top_indices"], top_value_adjoint)
        router_input_adjoint = _emit_linear_parameter_values(
            module=ffn.router,
            source=state["input"],
            output_adjoint=router_output_adjoint,
            name=f"{prefix}.router",
            native_names=native_names,
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
            spans=spans,
            copy_native_full_parameters=copy_native_full_parameters,
            use_native_selected_ops=use_native_selected_ops,
            active_prefix=active_prefix,
            active_prefix_mask=active_prefix_mask,
            native_mixed=native_mixed,
            compact_output=compact_output,
        )
        return (source_adjoint + router_input_adjoint).reshape(shape)
    active_positions = torch.arange(active_indices.numel(), device=active_indices.device)
    active_prefix = active_indices[active_positions < active_count.to(dtype=torch.int64)]
    for expert_id, expert in enumerate(ffn.experts):
        positions = state["route_positions"][expert_id]
        ranks = state["route_ranks"][expert_id]
        routed_output_adjoint = residual_adjoint.index_select(0, positions)
        expert_output_adjoint = routed_output_adjoint * state["weights"][positions, ranks].unsqueeze(1)
        expert_values = state["expert_values"][expert_id].narrow(0, 0, positions.shape[0])
        weight_adjoint[positions, ranks] = (routed_output_adjoint * expert_values).sum(dim=1)
        expert_input_adjoint = _emit_linear_parameter_values(
            module=expert.linear2,
            source=expert.native_state["dropped"],
            output_adjoint=expert_output_adjoint,
            name=f"{prefix}.experts.{expert_id}.linear2",
            native_names=native_names,
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
            spans=spans,
            copy_native_full_parameters=copy_native_full_parameters,
            use_native_selected_ops=use_native_selected_ops,
            active_prefix=active_prefix,
            active_prefix_mask=active_prefix_mask,
            native_mixed=native_mixed,
            compact_output=compact_output,
        )
        expert_input_adjoint = expert.activation_dropout.backward_out(expert_input_adjoint.contiguous())
        expert_input_adjoint = _gelu_adjoint(expert.native_state["pre_gelu"], expert_input_adjoint)
        expert_input_adjoint = _emit_linear_parameter_values(
            module=expert.linear1,
            source=expert.native_state["input"],
            output_adjoint=expert_input_adjoint,
            name=f"{prefix}.experts.{expert_id}.linear1",
            native_names=native_names,
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
            spans=spans,
            copy_native_full_parameters=copy_native_full_parameters,
            use_native_selected_ops=use_native_selected_ops,
            active_prefix=active_prefix,
            active_prefix_mask=active_prefix_mask,
            native_mixed=native_mixed,
            compact_output=compact_output,
        )
        source_adjoint.index_add_(0, positions, expert_input_adjoint)
    weights = state["weights"].to(dtype=torch.float32)
    top_value_adjoint = weights * (weight_adjoint - (weight_adjoint * weights).sum(dim=1, keepdim=True))
    router_output_adjoint.scatter_add_(1, state["top_indices"], top_value_adjoint)
    source_adjoint += _emit_linear_parameter_values(
        module=ffn.router,
        source=state["input"],
        output_adjoint=router_output_adjoint,
        name=f"{prefix}.router",
        native_names=native_names,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        values=values,
        spans=spans,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=use_native_selected_ops,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
        native_mixed=native_mixed,
        compact_output=compact_output,
    )
    return source_adjoint.reshape(shape)


def _wikitext_explicit_adjoint(
    *,
    model: nn.Module,
    state: dict[str, Any],
    parameter_pairs: tuple[tuple[str, nn.Parameter], ...],
    parameter_offsets: tuple[tuple[int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor | None,
    candidate_names: tuple[str, ...],
    copy_native_full_parameters: bool,
    use_native_selected_ops: bool,
    values: torch.Tensor | None = None,
    active_prefix: torch.Tensor | None = None,
    active_prefix_mask: torch.Tensor | None = None,
    native_mixed: bool = False,
    compact_output: bool | None = None,
) -> torch.Tensor:
    """Return the explicit one-batch exact source tensor from saved forward state."""

    if not isinstance(model, WikiText2Transformer):
        raise CATConfigurationError("WikiText-2 native source requires a WikiText model.")
    targets = state.get("last_targets")
    if not isinstance(targets, torch.Tensor):
        raise CATConfigurationError("WikiText-2 native source requires saved target ids.")
    if values is None:
        values = state["exact_out"]
    spans = _parameter_span_lookup(parameter_pairs, parameter_offsets)
    native_names = set(candidate_names)
    if compact_output is None:
        full_coordinate_count = max(stop for _, stop in spans.values())
        compact_output = values.numel() < full_coordinate_count
    compact_indices = active_indices if compact_output else None
    compact_count = active_count if compact_output else None
    values.fill_(float("nan"))
    if compact_output:
        compact_positions = torch.arange(values.numel(), device=values.device, dtype=torch.int64)
        values.index_fill_(
            0,
            torch.nonzero(compact_positions < active_count.to(dtype=torch.int64), as_tuple=False).flatten(),
            0.0,
        )
    logits = model.native_state["logits"]
    logits_adjoint = _cross_entropy_logits_adjoint(logits, targets)
    _copy_parameter_value(
        values, spans, "output_head.bias", logits_adjoint.reshape(-1, _VOCABULARY_SIZE).sum(dim=0),
        compact_indices, compact_count,
        compact_output=compact_output,
    )
    final_state = model.native_state["final_norm"]
    final_norm_fp32 = final_state.reshape(-1, _D_MODEL).to(dtype=torch.float32).contiguous()
    hidden_adjoint = logits_adjoint.reshape(-1, _VOCABULARY_SIZE).matmul(
        model.token_embedding.weight.detach().to(dtype=torch.float32)
    ).reshape(final_state.shape)
    hidden_adjoint = _layer_norm_adjoint(
        module=model.final_norm,
        source=model.native_state["pre_final_norm"],
        output_adjoint=hidden_adjoint,
        name="final_norm",
        values=values,
        spans=spans,
        active_indices=compact_indices,
        active_count=compact_count,
        compact_output=compact_output,
    )
    for layer_index in reversed(range(len(model.layers))):
        layer = model.layers[layer_index]
        layer_output_adjoint = hidden_adjoint
        ffn_adjoint = layer_output_adjoint
        if isinstance(layer.ffn, _Top2MoEFFN):
            ffn_input_adjoint = _moe_ffn_adjoint(
                layer_index=layer_index,
                ffn=layer.ffn,
                output_adjoint=ffn_adjoint,
                native_names=native_names,
                active_indices=active_indices,
                active_count=active_count,
                fatal_selector_status=fatal_selector_status,
                fatal_estimator_status=fatal_estimator_status,
                values=values,
                spans=spans,
                copy_native_full_parameters=copy_native_full_parameters,
                use_native_selected_ops=use_native_selected_ops,
                active_prefix=active_prefix,
                active_prefix_mask=active_prefix_mask,
                native_mixed=native_mixed,
                compact_output=compact_output,
            )
        elif isinstance(layer.ffn, _DenseFFN):
            ffn_input_adjoint = _dense_ffn_adjoint(
                layer_index=layer_index,
                ffn=layer.ffn,
                output_adjoint=ffn_adjoint,
                native_names=native_names,
                active_indices=active_indices,
                active_count=active_count,
                fatal_selector_status=fatal_selector_status,
                fatal_estimator_status=fatal_estimator_status,
                values=values,
                spans=spans,
                copy_native_full_parameters=copy_native_full_parameters,
                use_native_selected_ops=use_native_selected_ops,
                active_prefix=active_prefix,
                active_prefix_mask=active_prefix_mask,
                native_mixed=native_mixed,
                compact_output=compact_output,
            )
        else:
            raise CATConfigurationError("WikiText-2 native source found an unsupported FFN block.")
        post_attention_adjoint = layer_output_adjoint + _layer_norm_adjoint(
            module=layer.norm2,
            source=layer.native_state["post_attention"],
            output_adjoint=ffn_input_adjoint,
            name=f"layers.{layer_index}.norm2",
            values=values,
            spans=spans,
            active_indices=compact_indices,
            active_count=compact_count,
            compact_output=compact_output,
        )
        attention_input_adjoint = _attention_adjoint(
            layer_index=layer_index,
            attention=layer.attention,
            output_adjoint=post_attention_adjoint,
            native_names=native_names,
            active_indices=active_indices,
            active_count=active_count,
            fatal_selector_status=fatal_selector_status,
            fatal_estimator_status=fatal_estimator_status,
            values=values,
            spans=spans,
            copy_native_full_parameters=copy_native_full_parameters,
            use_native_selected_ops=use_native_selected_ops,
            active_prefix=active_prefix,
            active_prefix_mask=active_prefix_mask,
            native_mixed=native_mixed,
            compact_output=compact_output,
        )
        hidden_adjoint = post_attention_adjoint + _layer_norm_adjoint(
            module=layer.norm1,
            source=layer.native_state["input"],
            output_adjoint=attention_input_adjoint,
            name=f"layers.{layer_index}.norm1",
            values=values,
            spans=spans,
            active_indices=compact_indices,
            active_count=compact_count,
            compact_output=compact_output,
        )
    if use_native_selected_ops:
        token_start, _ = spans["token_embedding.weight"]
        torch.ops.CAT.tied_embedding_backward_values_out(
            logits_adjoint.reshape(-1, _VOCABULARY_SIZE).contiguous(),
            final_norm_fp32,
            hidden_adjoint.reshape(-1, _D_MODEL).contiguous(),
            model.native_state["tokens"].reshape(-1).contiguous(),
            active_indices,
            active_count,
            max(int(stop) for _, stop in spans.values()),
            int(token_start),
            _VOCABULARY_SIZE,
            _D_MODEL,
            fatal_selector_status,
            fatal_estimator_status,
            values,
        )
    else:
        token_adjoint = logits_adjoint.reshape(-1, _VOCABULARY_SIZE).transpose(0, 1).matmul(
            final_norm_fp32
        )
        _deterministic_index_add(
            token_adjoint,
            model.native_state["tokens"].reshape(-1),
            hidden_adjoint.reshape(-1, _D_MODEL),
        )
    position_adjoint = torch.zeros_like(model.position_embedding.weight, dtype=torch.float32)
    _deterministic_index_add(
        position_adjoint,
        model.native_state["positions"],
        hidden_adjoint.sum(dim=0),
    )
    if not use_native_selected_ops:
        _copy_parameter_value(
            values,
            spans,
            "token_embedding.weight",
            token_adjoint,
            compact_indices,
            compact_count,
            compact_output=compact_output,
        )
    _copy_parameter_value(
        values, spans, "position_embedding.weight", position_adjoint,
        compact_indices, compact_count,
        compact_output=compact_output,
    )
    return values


def _wikitext_native_exact(
    *,
    model: nn.Module,
    state: dict[str, Any],
    parameter_pairs: tuple[tuple[str, nn.Parameter], ...],
    parameter_offsets: tuple[tuple[int, int], ...],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    loss_value: torch.Tensor,
    configured_loss_scale: float,
    candidate_names: tuple[str, ...],
    exact_out: torch.Tensor,
    copy_native_full_parameters: bool = False,
) -> None:
    """Acquire exact native-surface and forced-active graph values."""

    scale = float(configured_loss_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise CATConfigurationError("WikiText-2 loss scale must be finite and positive.")
    del loss_value
    return _wikitext_explicit_adjoint(
        model=model,
        state=state,
        parameter_pairs=parameter_pairs,
        parameter_offsets=parameter_offsets,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        candidate_names=candidate_names,
        copy_native_full_parameters=copy_native_full_parameters,
        use_native_selected_ops=True,
        native_mixed=scale == 1024.0,
        compact_output=not copy_native_full_parameters,
        values=exact_out,
    )


def transformer_selected_backward_values(
    model: nn.Module,
    loss_value: torch.Tensor,
    parameter_pairs: tuple[tuple[str, nn.Parameter], ...],
    parameter_offsets: tuple[tuple[int, int], ...],
    *,
    state: dict[str, Any],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    fatal_selector_status: torch.Tensor,
    fatal_estimator_status: torch.Tensor,
    candidate_names: tuple[str, ...],
    tensor_route_scratch: Mapping[str, torch.Tensor],
    exact_out: torch.Tensor,
    configured_loss_scale: float = 1.0,
) -> None:
    """Produce the tensor route's exact FP32 capacity-d source."""

    scale = float(configured_loss_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise CATConfigurationError("WikiText-2 loss scale must be finite and positive.")
    values = exact_out
    ordinal = tensor_route_scratch["ordinal"]
    prefix_mask = tensor_route_scratch["prefix_mask"]
    prefix_capacity = min(int(ordinal.numel()), int(active_indices.numel()))
    active_prefix = active_indices.narrow(0, 0, prefix_capacity)
    active_prefix_mask = prefix_mask.narrow(0, 0, prefix_capacity)
    torch.lt(
        ordinal.narrow(0, 0, prefix_capacity),
        active_count.to(dtype=torch.int64),
        out=active_prefix_mask,
    )
    return _wikitext_explicit_adjoint(
        model=model,
        state=state,
        parameter_pairs=parameter_pairs,
        parameter_offsets=parameter_offsets,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=fatal_selector_status,
        fatal_estimator_status=fatal_estimator_status,
        candidate_names=candidate_names,
        copy_native_full_parameters=False,
        use_native_selected_ops=False,
        compact_output=True,
        values=values,
        active_prefix=active_prefix,
        active_prefix_mask=active_prefix_mask,
    )


def moe_active_expert_backward_values_from_state(
    model: nn.Module,
    loss_value: torch.Tensor,
    geometry: _Geometry,
    *,
    state: dict[str, Any],
    active_indices: torch.Tensor,
    active_count: torch.Tensor,
    exact_out: torch.Tensor,
    candidate_names: tuple[str, ...],
    configured_loss_scale: float = 1.0,
) -> None:
    """Produce exact expert/forced values from the preserved top-2 graph."""

    del loss_value
    positions = torch.arange(active_indices.numel(), dtype=torch.int64, device=active_indices.device)
    active_prefix_mask = positions < active_count.to(dtype=torch.int64)
    _wikitext_explicit_adjoint(
        model=model,
        state=state,
        parameter_pairs=geometry.parameters,
        parameter_offsets=geometry.offsets,
        active_indices=active_indices,
        active_count=active_count,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=active_indices.device),
        fatal_estimator_status=None,
        candidate_names=candidate_names,
        copy_native_full_parameters=False,
        use_native_selected_ops=False,
        compact_output=True,
        values=exact_out,
        active_prefix=active_indices,
        active_prefix_mask=active_prefix_mask,
    )


def build_transformer_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one validated Transformer trajectory."""

    _require_wikitext_config(config, expected_protocol="transformer_wikitext2")
    return _build_workload(
        config,
        lambda: WikiText2Transformer(
            root_seed=int(config.experiment.seed),
            batch_size=config.data.batch_size,
        ),
        recorder_factory=recorder_factory,
    )


def build_moe_workload(config: Any, *, recorder_factory: Any | None = None) -> Workload:
    """Build one validated MoE trajectory."""

    _require_wikitext_config(config, expected_protocol="moe_wikitext2")
    return _build_workload(
        config,
        lambda: WikiText2MoE(
            root_seed=int(config.experiment.seed),
            batch_size=config.data.batch_size,
            all_experts=(
                config.cat is None
                and str(config.optimizer.rule) == "conditional_adam"
            ),
        ),
        recorder_factory=recorder_factory,
    )


def _wikitext_expert_tokens(*, batch: int, sequence: int, expert: int, all_experts: bool = False) -> int:
    """Return the deterministic top-2 routed token count used before selection."""

    if all_experts:
        return int(batch) * int(sequence)
    routed = int(batch) * int(sequence) * 2
    base = routed // 4
    return base + (1 if int(expert) < routed % 4 else 0)


def _build_workload(
    config: Any,
    model_factory: Any,
    *,
    recorder_factory: Any | None = None,
) -> Workload:
    """Build one WikiText workload and validate native prerequisites before steps."""

    require_cuda_config(config, "WikiText-2 Transformer/MoE")
    seed_process(config)
    model_seed = derive_seed(int(config.experiment.seed), "model_initialisation")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(model_seed)
        torch.cuda.manual_seed_all(model_seed)
        model = model_factory().cuda().float()
    model.train()
    train_loader, evaluation_loader = build_wikitext2_data(config)
    steps_per_epoch = int(getattr(train_loader, "steps_per_epoch", len(train_loader)))
    if steps_per_epoch <= 0:
        raise CATConfigurationError("WikiText-2 train loader has no batches.")
    config = replace(
        config,
        training=replace(config.training, steps_per_epoch=steps_per_epoch),
    )
    runtime = None
    dense_cat = config.cat is not None and config.cat.compute_level == "dense"
    native_cat = config.cat is not None and config.cat.compute_level == "cpp_kernel"
    baseline_cpp = config.cat is None and config.control.kind == "baseline_cpp"
    native_execution = native_cat or baseline_cpp
    if native_execution and isinstance(model, WikiText2MoE):
        model.prepare_native_expert_gradient_scratch()
    framework_graph_required = dense_cat or (config.cat is None and not baseline_cpp)
    if dense_cat:
        ensure_lowrank_extension_loaded()
        require_registered_ops(("compact_indexed_values_copy_out",))
    if config.cat is None:
        geometry = _baseline_geometry(model, config, model_name=model.__class__.__name__)
    else:
        geometry = _build_wikitext_geometry(model, config)
    route_id = f"{config.use_case.protocol_id}__{'cat' if config.cat is not None else config.control.kind}"
    total_steps = planned_steps(config, train_loader)
    schedule = _wikitext_checkpoint_schedule(
        config,
        steps_per_epoch=steps_per_epoch,
        planned_step_count=total_steps,
    )
    ensure_lowrank_extension_loaded()
    require_registered_ops(("step_seeded_dropout_backward_out", "step_seeded_dropout_out"))
    if isinstance(model, WikiText2MoE):
        require_registered_ops(("moe_route_activity_out", "moe_merge_route_status_out"))
    if native_execution:
        native_ops = (
            (
                "attention_head_backward_values_out",
                "ffn_block_backward_values_out",
                "moe_active_expert_backward_values_from_state_out",
                "moe_all_active_expert_backward_values_from_state_out",
                "moe_guarded_scratch_zero_out",
                "linear_selected_backward_values",
            )
            if isinstance(model, WikiText2MoE)
            else (
                "attention_head_backward_values_out",
                "ffn_block_backward_values_out",
                "linear_selected_backward_values",
                "tied_embedding_backward_values_out",
            )
        )
        if isinstance(model, WikiText2MoE):
            native_ops += ("tied_embedding_backward_values_out",)
        if native_cat:
            native_ops += ("compact_indexed_values_copy_out",)
        require_registered_ops(native_ops)
    state: dict[str, Any] = {
        "linear_sources": {},
        "dense_flop_facts": {
            name: torch.zeros((), dtype=torch.int64, device="cuda")
            for name in (
                "coupled_active_coordinates",
                "coupled_dormant_coordinates",
                "decoupled_coordinates",
                "physical_norm_flops",
            )
        },
    }
    if dense_cat or native_execution or config.cat is None or config.cat.enabled:
        state["exact_out"] = torch.empty(
            geometry.total_coordinates,
            dtype=torch.float32,
            device="cuda",
        )
    if dense_cat:
        state["dense_values"] = torch.empty(
            geometry.total_coordinates, dtype=torch.float32, device="cuda"
        )
        state["dense_copy_failed_step"] = torch.full((), -1, dtype=torch.int64, device="cuda")
        state["coordinate_count"] = torch.tensor(
            geometry.total_coordinates, dtype=torch.int64, device="cuda"
        )
    optimizer = None
    optimizer_tag = None
    optimizer_options = None
    optimizer_spans: tuple[Any, ...] = ()
    optimizer_membership: tuple[bool, ...] = ()
    pinned_ordinary_optimiser = _uses_pinned_wikitext_optimiser(config)
    if native_execution:
        state["exact_out"].zero_()
        state["coordinate_count"] = torch.tensor(
            geometry.total_coordinates, dtype=torch.int64, device="cuda"
        )
        state["candidate_linear_names"] = _candidate_linear_names(
            model, config, full_native_baseline=baseline_cpp
        )
        state["source_hook_handles"] = _install_linear_source_hooks(model, state)
        if native_cat:
            state["native_compact_failed_step"] = torch.full(
                (), -1, dtype=torch.int64, device="cuda"
            )
        if not native_cat:
            state["native_control"] = build_native_full_control_state(
                config, model, geometry, device="cuda"
            )
        optimizer = None
    else:
        if config.cat is not None:
            state["candidate_linear_names"] = _candidate_linear_names(
                model, config, full_native_baseline=False
            )
        if config.cat is None:
            if pinned_ordinary_optimiser:
                optimizer_options = _wikitext_optimizer_options(config)
                optimizer, optimizer_tag, optimizer_spans = build_dense_optimiser(
                    model,
                    geometry,
                    config,
                    optimizer_options,
                )
                optimizer_membership, _ = decay_parameter_projection(
                    geometry,
                    str(optimizer_options.weight_decay_scope),
                )
            else:
                optimizer = ReferenceOptimiser(
                    model,
                    geometry,
                    config,
                    steps_per_epoch=steps_per_epoch,
                )
    def data_to_device(batch: Sequence[torch.Tensor], *, step: int) -> dict[str, torch.Tensor]:
        """Return the data to device result for the supplied inputs."""
        del step
        inputs, targets = batch
        staged_targets = targets.to(device="cuda", dtype=torch.int64, non_blocking=True)
        state["last_targets"] = staged_targets
        return {
            "inputs": inputs.to(device="cuda", dtype=torch.int64, non_blocking=True),
            "targets": staged_targets,
        }

    def forward(selection: Any, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Run the module forward operation for the supplied inputs."""
        if native_execution:
            state["linear_sources"] = {}
        if config.cat is not None and config.cat.closure == "parameter":
            if selection is None:
                raise CATConfigurationError("WikiText parameter closure requires a selection.")
            if runtime is not None:
                _bind_wikitext_native_parameter_closure_views(model, config, state["cat_selector"])
        with torch.set_grad_enabled(framework_graph_required):
            with autocast_context(config):
                return model(batch["inputs"], global_step=step)

    def loss(prediction: torch.Tensor, batch: Mapping[str, torch.Tensor], *, step: int) -> torch.Tensor:
        """Return the loss result for the supplied inputs."""
        del step
        return nn.functional.cross_entropy(
            prediction.float().reshape(-1, _VOCABULARY_SIZE),
            batch["targets"].reshape(-1),
            reduction="mean",
        )

    def acquire_exact(
        selection: Any,
        loss_value: torch.Tensor,
        *,
        exact_out: torch.Tensor | None = None,
        step: int,
    ) -> torch.Tensor:
        """Return the acquire exact result for the supplied inputs."""
        if exact_out is None:
            if "exact_out" not in state:
                raise CATConfigurationError(
                    "WikiText-2 compact CAT acquisition requires CAT-owned exact output storage."
                )
            exact_out = state["exact_out"]
            if not (baseline_cpp or native_cat):
                exact_out.fill_(float("nan"))
        if baseline_cpp:
            control = state["native_control"]
            _wikitext_native_exact(
                model=model,
                state=state,
                parameter_pairs=geometry.parameters,
                parameter_offsets=geometry.offsets,
                active_indices=control.all_indices,
                active_count=control.all_count_device,
                fatal_selector_status=control.fatal_selector_status,
                fatal_estimator_status=control.fatal_estimator_status,
                loss_value=loss_value,
                configured_loss_scale=loss_scale(config),
                candidate_names=state["candidate_linear_names"],
                exact_out=exact_out,
                copy_native_full_parameters=True,
            )
            return exact_out
        if native_cat:
            if selection is None or runtime is None:
                raise CATConfigurationError("WikiText-2 native CAT acquisition requires a selection.")
            candidate_names = state["candidate_linear_names"]
            full_active_selection = (
                runtime._selection_is_full_active(step)
                and selection.active_indices.data_ptr()
                == runtime._selector_for_callbacks().active_indices_buffer.data_ptr()
            )
            if full_active_selection:
                candidate_names = _candidate_linear_names(model, config, full_native_baseline=True)
            _wikitext_native_exact(
                model=model,
                state=state,
                parameter_pairs=geometry.parameters,
                parameter_offsets=geometry.offsets,
                active_indices=selection.active_indices,
                active_count=selection.diagnostics.active_count_device,
                fatal_selector_status=state["cat_fatal_selector_status"],
                fatal_estimator_status=state["cat_fatal_estimator_status"],
                loss_value=loss_value,
                configured_loss_scale=loss_scale(config),
                candidate_names=candidate_names,
                exact_out=exact_out,
                copy_native_full_parameters=full_active_selection,
            )
            return exact_out
        if dense_cat:
            configured_loss_scale = float(loss_scale(config))
            scaled_loss = loss_value * configured_loss_scale
            scaled_loss.backward()
            dense_values = state["dense_values"]
            named_parameters = dict(model.named_parameters())
            for (name, _), (start, stop) in zip(geometry.parameters, geometry.offsets, strict=True):
                gradient = named_parameters[name].grad
                if gradient is None:
                    raise CATConfigurationError(f"Missing dense CAT gradient for {name}.")
                dense_values[start:stop].copy_(gradient.detach().reshape(-1))
            if configured_loss_scale != 1.0:
                dense_values.mul_(1.0 / configured_loss_scale)
            torch.ops.CAT.compact_indexed_values_copy_out(
                dense_values,
                selection.active_indices,
                selection.diagnostics.active_count_device,
                state["coordinate_count"],
                exact_out,
                state["cat_fatal_selector_status"],
                state["dense_copy_failed_step"],
                int(step),
            )
            model.zero_grad(set_to_none=True)
            return exact_out
        if runtime is not None and isinstance(model, WikiText2Transformer):
            if selection is None:
                raise CATConfigurationError("WikiText-2 tensor CAT acquisition requires a selection.")
            tensor_values = exact_out
            tensor_values.fill_(float("nan"))
            active_positions = torch.arange(tensor_values.numel(), device=tensor_values.device, dtype=torch.int64)
            tensor_values.masked_fill_(
                active_positions < selection.diagnostics.active_count_device.to(dtype=torch.int64), 0.0
            )
            if isinstance(model, WikiText2MoE):
                moe_active_expert_backward_values_from_state(
                    model,
                    loss_value,
                    geometry,
                    state=state,
                    active_indices=selection.active_indices,
                    active_count=selection.diagnostics.active_count_device,
                    exact_out=tensor_values,
                    candidate_names=state["candidate_linear_names"],
                    configured_loss_scale=loss_scale(config),
                )
            else:
                transformer_selected_backward_values(
                    model,
                    loss_value,
                    geometry.parameters,
                    geometry.offsets,
                    state=state,
                    active_indices=selection.active_indices,
                    active_count=selection.diagnostics.active_count_device,
                    fatal_selector_status=state["cat_fatal_selector_status"],
                    fatal_estimator_status=state["cat_fatal_estimator_status"],
                    candidate_names=state["candidate_linear_names"],
                    tensor_route_scratch=state["tensor_route_scratch"],
                    exact_out=tensor_values,
                    configured_loss_scale=loss_scale(config),
                )
            return exact_out
        if runtime is None:
            if isinstance(model, WikiText2MoE):
                all_indices = torch.arange(geometry.total_coordinates, dtype=torch.int64, device="cuda")
                _wikitext_explicit_adjoint(
                    model=model,
                    state=state,
                    parameter_pairs=geometry.parameters,
                    parameter_offsets=geometry.offsets,
                    active_indices=all_indices,
                    active_count=torch.tensor(geometry.total_coordinates, dtype=torch.int64, device="cuda"),
                    fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                    fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                    candidate_names=_candidate_linear_names(model, config, full_native_baseline=True),
                    copy_native_full_parameters=True,
                    use_native_selected_ops=False,
                    values=exact_out,
                    active_prefix=all_indices,
                    active_prefix_mask=torch.ones(geometry.total_coordinates, dtype=torch.bool, device="cuda"),
                )
                return exact_out
            exact_out.copy_(dense_exact_gradients(model, loss_value, geometry, loss_scale=loss_scale(config)))
            return exact_out
        moe_active_expert_backward_values_from_state(
            model,
            loss_value,
            geometry,
            state=state,
            active_indices=selection.active_indices,
            active_count=selection.diagnostics.active_count_device,
            exact_out=exact_out,
            candidate_names=state["candidate_linear_names"],
            configured_loss_scale=loss_scale(config),
        )
        return exact_out

    def wikitext_cat_forward(
        batch: Mapping[str, torch.Tensor],
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        """Run one WikiText forward pass through the public CAT callback."""

        selection = SimpleNamespace(
            active_indices=active_indices,
            diagnostics=SimpleNamespace(active_count_device=active_count),
        )
        return forward(selection, batch, step=step)

    def wikitext_cat_exact(
        loss_value: torch.Tensor,
        *,
        active_indices: torch.Tensor,
        active_count: torch.Tensor,
        exact_out: torch.Tensor,
        step: int,
    ) -> None:
        """Write selected WikiText exact values into caller-owned compact storage."""

        exact_out.fill_(float("nan"))
        selection = SimpleNamespace(
            active_indices=active_indices,
            diagnostics=SimpleNamespace(active_count_device=active_count),
        )
        acquire_exact(selection, loss_value, exact_out=exact_out, step=step)

    def prepare_optimizer_state(selection: Any, exact_active: torch.Tensor, estimate: Any, *, step: int) -> None:
        """Return the prepare optimizer state result for the supplied inputs."""
        del selection, exact_active, estimate, step
        if runtime is not None:
            raise CATConfigurationError("WikiText-2 CAT optimiser preparation is owned by CATStep.")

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
        elif native_cat:
            del selection, exact_active, estimate, step
            raise CATConfigurationError("WikiText-2 CAT updates are owned by CATStep.")
        elif runtime is None:
            if optimizer is None:
                raise CATConfigurationError("WikiText non-CAT execution requires an optimiser.")
            if pinned_ordinary_optimiser:
                if optimizer_options is None:
                    raise CATConfigurationError("WikiText optimiser options are required for non-CAT execution.")
                apply_dense_optimiser(
                    optimizer,
                    optimizer_spans,
                    exact_active,
                    optimizer_options,
                    step=step,
                    planned_steps=total_steps,
                    decay_membership=optimizer_membership,
                )
            else:
                optimizer._apply_full(exact_active, step=step, planned_steps=total_steps)
            if pinned_ordinary_optimiser:
                result = _StepResult(
                    successful_commit=True,
                    flop_facts=_wikitext_dense_update_facts(
                        config,
                        geometry,
                        optimizer_spans,
                        optimizer_membership,
                        state["dense_flop_facts"],
                    ),
                )
                return result
            return _empty_update_result()
        else:
            del selection, exact_active, estimate, step
            raise CATConfigurationError("WikiText-2 CAT updates are owned by CATStep.")

    def evaluator() -> Mapping[str, float]:
        """Return the evaluator result for the supplied inputs."""
        return _evaluate_language_model(
            model,
            evaluation_loader,
            int(config.training.validation_max_batches),
            config,
        )

    cat_step = None
    if config.cat is not None:
        event_capacity = resolve_ordinary_event_capacity(
            config,
            total_steps,
            schedule,
        )
        cat_step = build_public_cat_step(
            config=config,
            model=model,
            forward_fn=wikitext_cat_forward,
            loss_fn=loss,
            exact_fn=wikitext_cat_exact,
            planned_steps=total_steps,
            recorder_factory=recorder_factory,
            event_capacity=event_capacity,
            setup_bindings=state,
        )
        runtime = cat_step
        bound_selector_status = getattr(getattr(cat_step, "_selector", None), "fatal_selector_status", None)
        bound_estimator_status = getattr(getattr(cat_step, "_estimator", None), "fatal_estimator_status", None)
        if bound_selector_status is not None:
            state["cat_fatal_selector_status"] = bound_selector_status
        if bound_estimator_status is not None:
            state["cat_fatal_estimator_status"] = bound_estimator_status
        state.setdefault("cat_fatal_selector_status", torch.zeros((), dtype=torch.int32, device="cuda"))
        state.setdefault("cat_fatal_estimator_status", torch.zeros((), dtype=torch.int32, device="cuda"))
        if native_cat and config.cat.closure == "parameter":
            _bind_wikitext_native_parameter_closure_views(model, config, state["cat_selector"])
        if not native_cat and not dense_cat and isinstance(model, WikiText2Transformer):
            require_registered_ops(("compact_indexed_values_copy_out",))
            state["tensor_compact_failed_step"] = torch.full(
                (), -1, dtype=torch.int64, device="cuda"
            )
            state["coordinate_count"] = torch.tensor(
                geometry.total_coordinates, dtype=torch.int64, device="cuda"
            )
            if not isinstance(model, WikiText2MoE):
                state["tensor_route_scratch"] = _build_transformer_tensor_route_scratch(
                    geometry.total_coordinates,
                    tuple(unit.flat_indices.descriptor() for unit in geometry.units if unit.sparsify_enabled),
                    geometry.forced_indices.descriptor(),
                    config,
                )
    if isinstance(model, WikiText2MoE):
        route_guard = (state["cat_fatal_selector_status"] if cat_step is not None else
                       state["native_control"].fatal_selector_status if baseline_cpp else None)
        for layer in model.layers:
            if isinstance(layer.ffn, _Top2MoEFFN):
                layer.ffn.route_update_guard = route_guard
    name_prefix = config.use_case.name

    if cat_step is not None:
        cat_optimiser = getattr(cat_step, "optimiser", None)
        if cat_optimiser is None:
            cat_optimiser = state["cat_optimiser"]
        model_provenance = _model_applier_provenance(model, cat_optimiser)
    elif baseline_cpp:
        model_provenance = _model_applier_provenance(model, state["native_control"].optimizer_applier)
    elif pinned_ordinary_optimiser:
        model_provenance = _model_pinned_provenance(
            model, optimizer, optimizer_spans, optimizer_options, optimizer_membership
        )
    else:
        model_provenance = _model_reference_provenance(model, optimizer)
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
        cat_step=cat_step,
        cat_recorder=state.get("cat_recorder"),
        native_control=state.get("native_control"),
        _model_provenance=model_provenance,
        evaluator=evaluator,
        evaluate_after_training_range=_wikitext_checkpoint_evaluator(
            config=config,
            model=model,
            evaluation_loader=evaluation_loader,
            schedule=schedule,
        ),
        step_flops=partial(
            _wikitext_flop_provider,
            config=config,
            geometry=geometry,
            moe=isinstance(model, WikiText2MoE),
            model=model,
        ),
        snapshot_after_steps=schedule,
        snapshot_writer=scientific_snapshot_writer(
            config=config,
            model=model,
            runtime_getter=lambda: runtime,
            planned_optimizer_steps=total_steps,
            name_prefix=name_prefix,
            evaluation_role_prefix=f"{name_prefix}_checkpoint",
        ),
        metadata={
            "route_id": route_id,
            "planned_optimizer_steps": total_steps,
            "cat_runtime": runtime,
            "reference_compute": (
                "native_all_active_exact"
                if baseline_cpp
                else "native_selected_activation_adjoint"
                if native_cat
                else "torch_tensor_selected_adjoint"
                if runtime is not None and not dense_cat and isinstance(model, WikiText2Transformer)
                else "torch_dense_autograd_selected_pack"
                if runtime is not None
                else "torch_dense_autograd"
            ),
            "dataset_id": WIKITEXT_DATASET,
            "dataset_config": WIKITEXT_CONFIG,
            "dataset_revision": WIKITEXT_REVISION,
            "vocabulary_size": _VOCABULARY_SIZE,
            "baseline_optimizer_implementation": (
                None if optimizer is None else str(getattr(optimizer, "cat_implementation_tag", optimizer_tag))
            ),
            "protocol_id": config.use_case.protocol_id,
            "selector_unit": None if config.cat is None else str(config.cat.selector["unit"]),
            "eligible_attention_head_count": int(geometry.metadata.get("attention_head_count", 0)),
            "eligible_ffn_block_count": int(geometry.metadata.get("ffn_block_count", 0)),
            "eligible_expert_count": 8 if isinstance(model, WikiText2MoE) else 0,
        },
    )
    workload._geometry = geometry
    workload._cat_planned_steps = total_steps
    workload._cat_event_capacity_hint = event_capacity if cat_step is not None else total_steps
    return workload


def _evaluate_language_model(
    model: WikiText2Transformer,
    loader: Any,
    max_batches: int,
    config: Any,
) -> dict[str, float]:
    """Implement the evaluate language model operation for the supplied inputs."""
    if max_batches < 0:
        raise CATConfigurationError("training.validation_max_batches must be non-negative.")
    was_training = model.training
    model.eval()
    token_count = correct = 0
    nll_sum = 0.0
    with torch.no_grad():
        for batch_index, (inputs, targets) in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            inputs = inputs.to(device="cuda", dtype=torch.int64)
            targets = targets.to(device="cuda", dtype=torch.int64)
            with autocast_context(config):
                logits = model(inputs, global_step=0)
            flat_logits = logits.float().reshape(-1, _VOCABULARY_SIZE)
            flat_targets = targets.reshape(-1)
            nll = nn.functional.cross_entropy(flat_logits, flat_targets, reduction="sum")
            nll_sum += float(nll.detach().cpu())
            token_count += int(flat_targets.numel())
            correct += int((flat_logits.argmax(dim=1) == flat_targets).sum().detach().cpu())
    if was_training:
        model.train()
    if token_count == 0:
        raise CATConfigurationError("WikiText-2 validation loader produced no tokens.")
    validation_nll = nll_sum / token_count
    return {
        "validation_nll": validation_nll,
        "validation_perplexity": math.exp(min(validation_nll, 20.0)),
        "validation_next_token_accuracy": correct / token_count,
    }


def _append_attention_units(
    *,
    by_name: Mapping[str, Any],
    layer_indices: Sequence[int],
    units: list[_CATUnit],
    candidate_names: set[str],
) -> None:
    """Append complete head units for the declared decoder layers."""

    for layer_index in layer_indices:
        prefix = f"layers.{layer_index}"
        for head in range(_HEAD_COUNT):
            row_start = head * _HEAD_WIDTH
            row_stop = row_start + _HEAD_WIDTH
            runs: list[tuple[int, int]] = []
            for projection in ("query", "key", "value"):
                name = f"{prefix}.attention.{projection}"
                weight = by_name[f"{name}.weight"]
                bias = by_name[f"{name}.bias"]
                runs.append((weight.start + row_start * _D_MODEL, weight.start + row_stop * _D_MODEL))
                runs.append((bias.start + row_start, bias.start + row_stop))
                candidate_names.update((f"{name}.weight", f"{name}.bias"))
            output = by_name[f"{prefix}.attention.output.weight"]
            for row in range(_D_MODEL):
                base = output.start + row * _D_MODEL
                runs.append((base + row_start, base + row_stop))
            candidate_names.add(f"{prefix}.attention.output.weight")
            domain = compact_domain(runs)
            units.append(
                _CATUnit(
                    unit_id=f"layer:{layer_index}:attention_head:{head}",
                    family="attention_head",
                    flat_start=None,
                    flat_stop=None,
                    flat_indices=domain,
                    coordinate_cost=len(domain),
                    closure_dependencies=("self_attention_residual",),
                    forced_active=False,
                    sparsify_enabled=True,
                    native_capabilities=("attention_head_backward_values_out",),
                )
            )


def _append_ffn_units(
    *,
    by_name: Mapping[str, Any],
    layer_indices: Sequence[int],
    units: list[_CATUnit],
    candidate_names: set[str],
) -> None:
    """Append complete 64-neuron FFN tiles for dense FFN layers."""

    for layer_index in layer_indices:
        prefix = f"layers.{layer_index}"
        first_weight = by_name[f"{prefix}.ffn.linear1.weight"]
        first_bias = by_name[f"{prefix}.ffn.linear1.bias"]
        second_weight = by_name[f"{prefix}.ffn.linear2.weight"]
        candidate_names.update(
            (
                f"{prefix}.ffn.linear1.weight",
                f"{prefix}.ffn.linear1.bias",
                f"{prefix}.ffn.linear2.weight",
            )
        )
        for block in range(_FFN_WIDTH // 64):
            start = block * 64
            stop = start + 64
            runs = [
                (first_weight.start + start * _D_MODEL, first_weight.start + stop * _D_MODEL),
                (first_bias.start + start, first_bias.start + stop),
            ]
            for row in range(_D_MODEL):
                base = second_weight.start + row * _FFN_WIDTH
                runs.append((base + start, base + stop))
            domain = compact_domain(runs)
            units.append(
                _CATUnit(
                    unit_id=f"layer:{layer_index}:ffn_block:{block}",
                    family="ffn_block",
                    flat_start=None,
                    flat_stop=None,
                    flat_indices=domain,
                    coordinate_cost=len(domain),
                    closure_dependencies=("ffn_residual",),
                    forced_active=False,
                    sparsify_enabled=True,
                    native_capabilities=("ffn_block_backward_values_out",),
                )
            )


def _build_transformer_map(model: WikiText2Transformer, config: Any) -> _Geometry:
    """Implement the build transformer map operation for the supplied inputs."""
    named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    membership = explicit_parameter_group_membership(model, named_parameters)
    entries, spans, by_name, total = trainable_spans(
        model, config.use_case.name, membership, named_parameters=named_parameters
    )
    if config.cat is None:
        raise CATConfigurationError("Transformer CAT parameter mapping requires [CAT].")
    surface = str(config.cat.selector["unit"])
    if surface not in {"transformer_natural_component", "attention_head", "ffn_block"}:
        raise CATConfigurationError(f"Unsupported Transformer selector unit {surface!r}.")
    units: list[_CATUnit] = []
    candidate_names: set[str] = set()
    layer_indices = tuple(range(len(model.layers)))
    if surface in {"transformer_natural_component", "attention_head"}:
        _append_attention_units(
            by_name=by_name,
            layer_indices=layer_indices,
            units=units,
            candidate_names=candidate_names,
        )
    if surface in {"transformer_natural_component", "ffn_block"}:
        _append_ffn_units(
            by_name=by_name,
            layer_indices=layer_indices,
            units=units,
            candidate_names=candidate_names,
        )
    forced = compact_domain(
        (span.start, span.stop) for span in spans if span.name not in candidate_names
    )
    return _finalise_geometry(
        model=model,
        config=config,
        model_name="WikiText2Transformer",
        surface=surface,
        units=units,
        forced_indices=forced,
        metadata={
            "attention_head_count": (
                len(layer_indices) * _HEAD_COUNT
                if surface in {"transformer_natural_component", "attention_head"}
                else 0
            ),
            "ffn_block_count": (
                len(layer_indices) * (_FFN_WIDTH // 64)
                if surface in {"transformer_natural_component", "ffn_block"}
                else 0
            ),
        },
        parameter_group_membership=membership,
        prepared=(entries, spans, by_name, total, named_parameters),
    )


def _build_expert_map(model: WikiText2MoE, config: Any) -> _Geometry:
    """Implement the build expert map operation for the supplied inputs."""
    named_parameters = tuple(model.named_parameters(remove_duplicate=False))
    membership = explicit_parameter_group_membership(model, named_parameters)
    entries, spans, by_name, total = trainable_spans(
        model, config.use_case.name, membership, named_parameters=named_parameters
    )
    if config.cat is None:
        raise CATConfigurationError("MoE CAT parameter mapping requires [CAT].")
    surface = str(config.cat.selector["unit"])
    if surface not in {"expert", "attention_head"}:
        raise CATConfigurationError(f"Unsupported MoE selector unit {surface!r}.")
    units: list[_CATUnit] = []
    candidate_names: set[str] = set()
    if surface == "expert":
        for layer_index in (2, 5):
            for expert_index in range(4):
                prefix = f"layers.{layer_index}.ffn.experts.{expert_index}"
                selected_spans = [span for span in spans if span.name.startswith(prefix + ".")]
                if len(selected_spans) != 4:
                    raise CATConfigurationError(f"MoE expert {prefix} does not own four parameter tensors.")
                domain = compact_domain((span.start, span.stop) for span in selected_spans)
                candidate_names.update(span.name for span in selected_spans)
                units.append(
                    _CATUnit(
                        unit_id=f"layer:{layer_index}:expert:{expert_index}",
                        family="expert",
                        flat_start=None,
                        flat_stop=None,
                        flat_indices=domain,
                        coordinate_cost=len(domain),
                        closure_dependencies=("top2_router_reroute",),
                        forced_active=False,
                        sparsify_enabled=True,
                        native_capabilities=("moe_active_expert_backward_values_from_state_out",),
                    )
                )
    else:
        _append_attention_units(
            by_name=by_name,
            layer_indices=range(6),
            units=units,
            candidate_names=candidate_names,
        )
    forced = compact_domain(
        (span.start, span.stop) for span in spans if span.name not in candidate_names
    )
    return _finalise_geometry(
        model=model,
        config=config,
        model_name="WikiText2MoE",
        surface=surface,
        units=units,
        forced_indices=forced,
        metadata={
            "moe_layers": (3, 6),
            "expert_count": 8 if surface == "expert" else 0,
            "attention_head_count": 48 if surface == "attention_head" else 0,
            "top_k": 2,
            **(
                {
                    "selector_quota": {
                        "unit_strata": ("layer:2",) * 4 + ("layer:5",) * 4,
                        "minimum_per_stratum": 2,
                    }
                }
                if surface == "expert" and config.cat.selector.get("schedule") == "stratified"
                else {}
            ),
        },
        parameter_group_membership=membership,
        prepared=(entries, spans, by_name, total, named_parameters),
    )

def _read_rows(path: Path) -> list[str]:
    """Implement the read rows operation for the supplied inputs."""
    if not path.is_file():
        raise FileNotFoundError(f"Prepared WikiText-2 split is missing: {path.as_posix()}.")
    rows: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CATConfigurationError(f"Invalid WikiText-2 JSONL at {path}:{line_number}.") from exc
            if not isinstance(payload, Mapping) or not isinstance(payload.get("text"), str):
                raise CATConfigurationError(f"WikiText-2 row {path}:{line_number} lacks text.")
            rows.append(payload["text"])
    return rows


def _verify_prepared_wikitext(root: Path, manifest: Path) -> None:
    """Implement the verify prepared wikitext operation for the supplied inputs."""
    if not manifest.is_file():
        raise FileNotFoundError(f"Prepared-data manifest is required at {manifest.as_posix()}.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    entries = payload.get("datasets")
    if payload.get("format_version") != "cat_prepared_data_v1" or not isinstance(entries, list):
        raise CATConfigurationError("Prepared-data manifest has an invalid format.")
    entry = next((item for item in entries if item.get("name") == "wikitext2"), None)
    if not isinstance(entry, Mapping):
        raise CATConfigurationError("Prepared-data manifest does not contain WikiText-2.")
    required = {
        "wikitext2/train.jsonl",
        "wikitext2/validation.jsonl",
        "wikitext2/test.jsonl",
        "wikitext2/dataset_info.json",
    }
    hashes = entry.get("sha256")
    if not isinstance(hashes, Mapping) or not required <= set(hashes):
        raise CATConfigurationError("WikiText-2 manifest entry is missing required file digests.")
    for relative in sorted(required):
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[relative]:
            raise CATConfigurationError(f"Prepared WikiText-2 file failed SHA-256 verification: {relative}.")
    info = json.loads((root / "wikitext2/dataset_info.json").read_text(encoding="utf-8"))
    if (
        info.get("dataset") != WIKITEXT_DATASET
        or info.get("config") != WIKITEXT_CONFIG
        or info.get("dataset_revision") != WIKITEXT_REVISION
    ):
        raise CATConfigurationError("Prepared WikiText-2 metadata does not match the pinned revision.")
    if info.get("split_counts") != _EXPECTED_ROWS:
        raise CATConfigurationError("Prepared WikiText-2 split counts do not match the protocol card.")
    parquet_hashes = info.get("parquet_sha256")
    if (not isinstance(parquet_hashes, Mapping) or set(parquet_hashes) != set(_EXPECTED_ROWS)
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in parquet_hashes.values())):
        raise CATConfigurationError("Prepared WikiText-2 Parquet digests are invalid. Prepare the dataset again.")


def _require_wikitext_config(config: Any, *, expected_protocol: str | None = None) -> None:
    """Implement the require wikitext config operation for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if expected_protocol is not None and protocol_id != expected_protocol:
        raise CATConfigurationError(f"Expected protocol_id={expected_protocol!r}, got {protocol_id!r}.")
    if protocol_id not in {"transformer_wikitext2", "moe_wikitext2"}:
        raise CATConfigurationError("WikiText-2 workload received the wrong protocol.")
    if config.data.dataset != "WikiText-2":
        raise CATConfigurationError("WikiText-2 workload requires data.dataset='WikiText-2'.")
    expected_model_card = (
        {
            "name": "wikitext2_transformer",
            "hidden_dims": (256, 1024),
            "activation": "gelu",
            "bias": True,
            "input_dim": 15000,
            "output_dim": 15000,
        }
        if protocol_id == "transformer_wikitext2"
        else {
            "name": "wikitext2_moe",
            "hidden_dims": (256, 1024, 4),
            "activation": "gelu",
            "bias": True,
            "input_dim": 15000,
            "output_dim": 15000,
        }
    )
    actual_model_card = {
        "name": config.model.name,
        "hidden_dims": config.model.hidden_dims,
        "activation": config.model.activation,
        "bias": config.model.bias,
        "input_dim": config.model.input_dim,
        "output_dim": config.model.output_dim,
    }
    if actual_model_card != expected_model_card:
        raise CATConfigurationError(
            "WikiText-2 model card does not match the selected protocol."
        )
    if config.training.precision.policy != "fp16_mixed_static":
        raise CATConfigurationError("WikiText-2 requires FP16 mixed static precision.")
    protocol = config.protocol.values
    if protocol is None:
        raise CATConfigurationError("WikiText-2 requires a validated protocol card.")
    exact = {
        "dataset_id": WIKITEXT_DATASET,
        "dataset_config": WIKITEXT_CONFIG,
        "dataset_revision": WIKITEXT_REVISION,
        "vocabulary_size": _VOCABULARY_SIZE,
        "sequence_length": _SEQUENCE_LENGTH,
        "d_model": _D_MODEL,
        "layer_count": _TRANSFORMER_LAYER_COUNT,
        "head_count": _HEAD_COUNT,
        "ffn_width": _FFN_WIDTH,
        "dropout": 0.1,
        "layernorm_eps": 1e-5,
        "tied_embeddings": True,
    }
    for key, expected in exact.items():
        if protocol[key] != expected:
            raise CATConfigurationError(f"WikiText-2 protocol.{key} must equal {expected!r}.")
    if protocol_id == "moe_wikitext2":
        for key, expected in {
            "moe_layers": (3, 6),
            "expert_count": 4,
            "top_k": 2,
            "expert_width": _FFN_WIDTH,
        }.items():
            if protocol[key] != expected:
                raise CATConfigurationError(f"MoE protocol.{key} must equal {expected!r}.")
        if config.data.batch_size <= 0 or config.data.eval_batch_size != config.data.batch_size:
            raise CATConfigurationError("WikiText-2 requires a positive matching train and evaluation batch size.")


__all__ = [
    "WikiText2MoE",
    "WikiText2Transformer",
    "build_moe_workload",
    "build_nonoverlapping_windows",
    "build_transformer_workload",
    "build_wikitext2_data",
    "build_wikitext_vocabulary",
    "moe_active_expert_backward_values_from_state",
    "normalize_wikitext_row",
    "transformer_selected_backward_values",
]
