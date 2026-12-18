"""Boundary-only producers for normative scientific evidence artifacts."""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from cat.common import CATConfigurationError
from cat.diagnostics import summarize_estimator_state
from cat.estimators.lowrank_diagonal import (
    LOWRANK_OBSERVE_F64_SLOTS,
    LOWRANK_OBSERVE_I64_SLOTS,
    LOWRANK_QUERY_F64_SLOTS,
    LOWRANK_QUERY_I64_SLOTS,
)
from experiments.outputs import ExistingResultError, _strict_identity_value, append_jsonl, write_json_atomic


LEARNED_ESTIMATOR_EVIDENCE_NAMES = frozenset(
    {
        "lowrank_diagonal",
        "history_svd_ridge",
        "student_t_copula",
        "vine_copula",
    }
)


def learned_estimator_evidence_applicable(estimator_name: str | None) -> bool:
    """Return whether an estimator must write learned root evidence.

    Args:
        estimator_name: Config estimator name, or ``None`` when CAT is absent.

    Returns:
        True only for estimators with a spec-required post-warmup fit state.

    Assumptions:
        The caller passes the name from the resolved CAT estimator config.

    Operations:
        Compare the name against the explicit learned evidence allow-list.

    Use case:
        Fresh finalisation and reuse checks share one evidence rule.
    """

    return estimator_name in LEARNED_ESTIMATOR_EVIDENCE_NAMES


def _json_scalar(value: Any) -> Any:
    """Copy a boundary-safe tensor/scalar into a deterministic JSON value."""

    try:
        import torch

        if isinstance(value, torch.Tensor):
            copied = value.detach().cpu()
            if copied.numel() == 1:
                return copied.item()
            return copied.tolist()
    except ImportError as exc:  # pragma: no cover - project runtime owns torch
        raise RuntimeError("learned evidence serialisation requires tensor support") from exc
    try:
        return _strict_identity_value(value)
    except ExistingResultError as exc:
        if "non-finite" in str(exc):
            raise ValueError("scientific evidence may not serialize non-finite values") from exc
        if "mapping keys" in str(exc):
            raise ValueError("scientific evidence mapping keys must be strings") from exc
        raise TypeError(
            "scientific evidence contains an unsupported value type: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        ) from exc


def _lowrank_scalar_digest(estimator: Any, health: Mapping[str, Any]) -> str:
    """Digest LowRank scalar telemetry without copying full device state."""

    payload = {
        "estimator_type": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
        "dimension": _json_scalar(getattr(estimator, "dimension", None)),
        "D_shape": tuple(getattr(getattr(estimator, "D", None), "shape", ())),
        "D_dtype": str(getattr(getattr(estimator, "D", None), "dtype", None)),
        "D_device": str(getattr(getattr(estimator, "D", None), "device", None)),
        "U_storage_shape": tuple(getattr(getattr(estimator, "U_storage", None), "shape", ())),
        "U_storage_dtype": str(getattr(getattr(estimator, "U_storage", None), "dtype", None)),
        "U_storage_device": str(getattr(getattr(estimator, "U_storage", None), "device", None)),
        "health": {
            key: value
            for key, value in health.items()
            if key not in {
                "format_version",
                "row_id",
                "completed_global_step",
                "checkpoint_id",
                "estimator_state_sha256",
                "lowrank_scalar_telemetry_sha256",
            }
        },
    }
    encoded = json.dumps(
        _json_scalar(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_step_identity(value: Any) -> int:
    """Require one exact non-negative step identity at every evidence boundary."""

    if type(value) is not int or value < 0:
        raise ValueError("completed_global_step must be a non-negative integer")
    return value


def _lowrank_health(estimator: Any, *, completed_global_step: int, checkpoint_id: str | None) -> dict[str, Any]:
    """Copy produced LRE report values after the existing boundary synchronisation."""
    completed_global_step = _require_step_identity(completed_global_step)
    summary = summarize_estimator_state(estimator)
    report = dict(estimator.report())
    reasons: list[str] = []
    if not report["rank_projection_block_fidelity"]:
        reasons.append("rank_projection_block_fidelity_failed")
    if not report["solve_clamp_fraction_fidelity"]:
        reasons.append("solve_clamp_fraction_fidelity_failed")
    health = {
        **report,
        "format_version": "cat_estimator_health_v1",
        "row_id": int(completed_global_step),
        "completed_global_step": int(completed_global_step),
        "checkpoint_id": checkpoint_id,
        "estimator_state_sha256": summary.state_digest,
        "history_numerical_rank": report["factor_width"],
        "solve_applicability": "valid" if report["solve_metrics_applicable"] else "not_applicable",
        "covariance_trace": report["committed_trace_last"],
        "applicability": "valid" if not reasons else "invalid",
        "reason_codes": reasons,
        "lowrank_observe_i64_slot_names": tuple(LOWRANK_OBSERVE_I64_SLOTS),
        "lowrank_observe_f64_slot_names": tuple(LOWRANK_OBSERVE_F64_SLOTS),
        "lowrank_query_i64_slot_names": tuple(LOWRANK_QUERY_I64_SLOTS),
        "lowrank_query_f64_slot_names": tuple(LOWRANK_QUERY_F64_SLOTS),
    }
    health["lowrank_scalar_telemetry_sha256"] = _lowrank_scalar_digest(estimator, health)
    return health


def _generic_health(estimator: Any, *, completed_global_step: int, checkpoint_id: str | None) -> dict[str, Any]:
    """Build generic estimator evidence without coercing its step identity."""
    completed_global_step = _require_step_identity(completed_global_step)
    summary = summarize_estimator_state(estimator)
    report_method = getattr(estimator, "report", None)
    report = report_method() if callable(report_method) else None
    metrics = {}
    if report is not None and not isinstance(report, Mapping):
        raise RuntimeError("estimator report must return a mapping")
    if metrics is not None and not isinstance(metrics, Mapping):
        raise RuntimeError("estimator report metrics must return a mapping")
    merged = {**dict(metrics or {}), **dict(report or {})}
    return {
        **merged,
        "format_version": "cat_estimator_health_v1",
        "row_id": int(completed_global_step),
        "completed_global_step": int(completed_global_step),
        "checkpoint_id": checkpoint_id,
        "estimator_state_sha256": summary.state_digest,
        "factor_width": summary.factor_width,
        "history_numerical_rank": merged.get("history_numerical_rank", summary.factor_width),
        "fit_commit_count": merged.get("fit_commit_count"),
        "exact_observation_count_min": merged.get("exact_observation_count_min", summary.observation_count),
        "covariance_trace": merged.get("covariance_trace"),
        "projection_ridge": merged.get("ridge", merged.get("projection_ridge")),
        "applicability": "valid",
        "reason_codes": [],
        "fit_state_sha256": merged.get("state_digest", summary.state_digest),
    }


def runtime_checkpoint_evidence(
    runtime: Any | None,
    *,
    completed_global_step: int,
    checkpoint_id: str | None,
) -> Mapping[str, Any]:
    """Collect immutable estimator evidence after an existing stream synchronization."""

    completed_global_step = _require_step_identity(completed_global_step)
    if runtime is None:
        return {}
    from cat.step import CATStep

    if isinstance(runtime, CATStep):
        estimator = runtime._checkpoint_estimator()
    else:
        estimator = getattr(runtime, "_estimator", None)
        if estimator is None:
            estimator = getattr(runtime, "estimator", None)
    if estimator is None:
        return {}
    runtime_report = runtime.report() if isinstance(runtime, CATStep) else {}
    temporal_fill_report = runtime_report.get("temporal_fill_report")
    if not isinstance(runtime, CATStep):
        temporal_fill_report = getattr(runtime, "_temporal_fill_report", None)
    if isinstance(temporal_fill_report, Mapping):
        history = (
            runtime_report.get("temporal_fill_dense_gradient_steps")
            if isinstance(runtime, CATStep)
            else getattr(runtime, "_temporal_fill_dense_gradient_steps", None)
        )
        if not isinstance(history, list):
            raise ValueError("Temporal-fill dense gradient history must be a list.")
        previous = -1
        for step in history:
            if type(step) is not int or step <= previous:
                raise ValueError("Temporal-fill dense gradient steps must be non-negative and increasing.")
            previous = step
        report = _json_scalar(temporal_fill_report)
        report["dense_exact_gradient_materialised_count"] = sum(
            step < completed_global_step for step in history
        )
        return {"temporal_fill_report": report}
    estimator_name = getattr(getattr(estimator, "options", None), "name", None)
    if estimator_name is None:
        raise CATConfigurationError("Runtime checkpoint evidence requires the estimator name.")
    estimator_name = str(estimator_name)
    if not learned_estimator_evidence_applicable(estimator_name):
        return {}
    if estimator_name == "lowrank_diagonal":
        health = _lowrank_health(
            estimator,
            completed_global_step=completed_global_step,
            checkpoint_id=checkpoint_id,
        )
        psd = {
            key: value
            for key, value in health.items()
            if key not in {"format_version", "row_id", "completed_global_step", "checkpoint_id"}
        }
        psd["format_version"] = "cat_psd_report_v1"
        # Covariance qualification is a separate held-out exact-gradient experiment.
        # Estimator-state diagnostics are not a substitute for the required pooled
        # prediction/calibration evidence and must never self-qualify the claim.
        return {"estimator_health": health, "psd_report": psd}
    health = _generic_health(
        estimator,
        completed_global_step=completed_global_step,
        checkpoint_id=checkpoint_id,
    )
    if estimator_name in {"student_t_copula", "vine_copula"}:
        psd = {
            "format_version": "cat_psd_report_v1",
            "applicability": "not_applicable",
            "reason": "non_gaussian_fit",
        }
    else:
        report_method = getattr(estimator, "report", None)
        psd_report = report_method() if callable(report_method) else None
        psd = None if psd_report is None else {"format_version": "cat_psd_report_v1", **_json_scalar(psd_report)}
    payload: dict[str, Any] = {"estimator_health": health}
    if psd is not None:
        payload["psd_report"] = psd
    return payload


def language_activity_row(
    workload: Any,
    batch: Any,
    *,
    selection: Any,
    global_step: int,
) -> Mapping[str, Any] | None:
    """Capture device-owned language activity without a per-step host synchronisation."""

    if type(global_step) is not int or global_step < 0:
        raise ValueError("language activity global_step must be a non-negative integer")
    metadata = dict(getattr(workload, "metadata", {}))
    protocol_id = str(metadata.get("protocol_id", ""))
    if protocol_id not in {"transformer_wikitext2", "moe_wikitext2"}:
        return None
    token_count = 0
    if isinstance(batch, (tuple, list)) and batch:
        shape = getattr(batch[0], "shape", ())
        if len(shape) >= 2:
            token_count = int(shape[0]) * int(shape[1])
    elif isinstance(batch, Mapping):
        inputs = batch.get("inputs")
        shape = getattr(inputs, "shape", ())
        if len(shape) >= 2:
            token_count = int(shape[0]) * int(shape[1])
    unit_ids: tuple[str, ...] = ()
    selected_unit_mask: Any | None = None
    route_id = metadata.get("route_id")
    if not isinstance(route_id, str) or route_id not in {
            f"{protocol_id}__cat", f"{protocol_id}__baseline_torch", f"{protocol_id}__baseline_cpp"}:
        raise ValueError("language activity requires a resolved route identity")
    baseline = not route_id.endswith("__cat")
    diagnostics = getattr(selection, "diagnostics", None)
    if diagnostics is not None:
        ids = getattr(diagnostics, "unit_ids", None)
        selected_ids = getattr(diagnostics, "selected_unit_ids", None)
        unit_ids = tuple(ids or selected_ids or ())
        selected_unit_mask = getattr(diagnostics, "selected_unit_mask_device", None)
        if selected_unit_mask is not None:
            detach = getattr(selected_unit_mask, "detach", None)
            selected_unit_mask = (detach().clone() if callable(detach)
                                  else getattr(selected_unit_mask, "clone", lambda: selected_unit_mask)())
        if selected_unit_mask is None and selected_ids and unit_ids:
            selected = frozenset(selected_ids)
            selected_unit_mask = tuple(1.0 if unit_id in selected else 0.0 for unit_id in unit_ids)
    def snapshot(value: Any) -> Any:
        """Return the snapshot result for the supplied inputs."""
        clone = getattr(value, "clone", None)
        if callable(clone):
            return clone()
        if isinstance(value, Mapping):
            return {key: snapshot(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(snapshot(item) for item in value)
        if isinstance(value, list):
            return [snapshot(item) for item in value]
        return value

    routing = getattr(getattr(workload, "model", None), "routing_counts", None)
    routing_diagnostics = getattr(getattr(workload, "model", None), "routing_diagnostics", None)
    routing_activity = getattr(getattr(workload, "model", None), "routing_activity", None)
    routing_status = getattr(getattr(workload, "model", None), "routing_status", None)
    return {
        "format_version": "cat_language_activity_pending_v1",
        "row_id": int(global_step),
        "global_step": int(global_step),
        "token_count": int(token_count),
        "protocol_id": protocol_id,
        "selector_unit": metadata.get("selector_unit"),
        "eligible_attention_head_count": int(metadata.get("eligible_attention_head_count", 0)),
        "eligible_ffn_block_count": int(metadata.get("eligible_ffn_block_count", 0)),
        "eligible_expert_count": int(metadata.get("eligible_expert_count", 0)),
        "unit_ids": unit_ids,
        "selected_unit_mask": selected_unit_mask,
        "routing_counts": None if routing is None else snapshot(tuple(routing)),
        "routing_diagnostics": None if routing_diagnostics is None else snapshot(tuple(routing_diagnostics)),
        "routing_activity": None if routing_activity is None else snapshot(tuple(routing_activity)),
        "routing_status": None if routing_status is None else snapshot(tuple(routing_status)),
        "baseline": baseline,
    }


def _materialise_language_activity(row: Mapping[str, Any]) -> dict[str, Any]:
    """Materialise one pending row after the trajectory's mandatory final join."""

    materialised = row.get("materialised_activity")
    if materialised is not None:
        if not isinstance(materialised, Mapping):
            raise ValueError("materialised language activity must be a mapping")
        expected = {
            "format_version", "row_id", "global_step", "token_count",
            "active_attention_head_fraction", "active_ffn_block_fraction",
            "active_expert_block_fraction", "active_expert_route_fraction",
            "moe_reroute_fraction", "moe_load_cv_pre_reroute",
            "moe_load_cv_post_reroute", "expert_token_assignments",
        }
        if set(materialised) != expected:
            raise ValueError("materialised language activity has an invalid schema")
        if materialised["format_version"] != "cat_language_activity_step_v1":
            raise ValueError("materialised language activity format is invalid")
        for field in ("row_id", "global_step", "token_count"):
            value = materialised[field]
            if type(value) is not int or value < 0:
                raise ValueError(f"materialised language activity {field} is invalid")
        for field in (
            "active_attention_head_fraction", "active_ffn_block_fraction",
            "active_expert_block_fraction", "active_expert_route_fraction",
            "moe_reroute_fraction", "moe_load_cv_pre_reroute",
            "moe_load_cv_post_reroute",
        ):
            value = materialised[field]
            if value is not None and (type(value) not in {int, float} or not math.isfinite(float(value))):
                raise ValueError(f"materialised language activity {field} is non-finite")
            if value is not None and field not in {
                "moe_load_cv_pre_reroute", "moe_load_cv_post_reroute",
            } and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"materialised language activity {field} fraction is invalid")
            if value is not None and field in {
                "moe_load_cv_pre_reroute", "moe_load_cv_post_reroute",
            } and float(value) < 0.0:
                raise ValueError(f"materialised language activity {field} is negative")
        assignment_count = materialised["expert_token_assignments"]
        if assignment_count is not None and (type(assignment_count) is not int or assignment_count < 0):
            raise ValueError("materialised language activity expert assignments are invalid")
        return dict(materialised)
    unit_ids = tuple(str(value) for value in row.get("unit_ids", ()))
    mask_source = row.get("selected_unit_mask")
    if mask_source is None:
        selected_mask: tuple[float, ...] = ()
    else:
        values = _json_scalar(mask_source)
        if isinstance(values, (int, float)):
            values = [values]
        if not isinstance(values, list):
            values = list(values)
        selected_mask = tuple(float(value) for value in values)
    if mask_source is not None and unit_ids and len(unit_ids) != len(selected_mask):
        raise ValueError("language activity unit IDs and selected-unit mask have different lengths")
    selected_attention = sum(
        selected_mask[index]
        for index, unit_id in enumerate(unit_ids)
        if ":attention_head:" in unit_id
    )
    selected_ffn = sum(
        selected_mask[index]
        for index, unit_id in enumerate(unit_ids)
        if ":ffn_block:" in unit_id
    )
    selected_experts = sum(
        selected_mask[index]
        for index, unit_id in enumerate(unit_ids)
        if ":expert:" in unit_id
    )
    attention_total = int(row.get("eligible_attention_head_count", 0))
    ffn_total = int(row.get("eligible_ffn_block_count", 0))
    expert_total = int(row.get("eligible_expert_count", 0))
    baseline = bool(row.get("baseline", False))
    routing_source = row.get("routing_counts")
    routing_diagnostics = row.get("routing_diagnostics")
    routing_activity = row.get("routing_activity")
    routed_assignments = 0
    executed_experts = 0
    reroute_total = 0
    reroute_changed = 0
    pre_counts_by_layer: list[list[int]] = []
    post_counts_by_layer: list[list[int]] = []
    if routing_source is not None:
        for tensor in tuple(routing_source):
            values = _json_scalar(tensor)
            if isinstance(values, list):
                routed_assignments += sum(int(value) for value in values)
                executed_experts += sum(int(value) > 0 for value in values)
            else:
                routed_assignments += int(values)
    if routing_activity is not None:
        for tensor in routing_activity:
            values = _json_scalar(tensor)
            if not isinstance(values, list) or len(values) != 6:
                raise ValueError("MoE route activity must contain six counts per layer")
            pre_counts_by_layer.append([int(value) for value in values[:4]])
            reroute_changed += int(values[4])
            reroute_total += int(values[5])
        for tensor in tuple(routing_source or ()):
            values = _json_scalar(tensor)
            if not isinstance(values, list):
                raise ValueError("MoE route counts must be vectors")
            post_counts_by_layer.append([int(value) for value in values])
    elif routing_diagnostics is not None:
        for layer in tuple(routing_diagnostics):
            if not isinstance(layer, Mapping):
                continue
            pre_indices = _json_scalar(layer.get("pre_indices"))
            post_indices = _json_scalar(layer.get("post_indices"))
            post_counts = _json_scalar(layer.get("post_counts"))
            if isinstance(post_counts, list):
                post_counts_by_layer.append([int(value) for value in post_counts])
            if isinstance(pre_indices, list):
                counts = [0, 0, 0, 0]
                for token_pair in pre_indices:
                    if isinstance(token_pair, list):
                        for expert_id in token_pair:
                            counts[int(expert_id)] += 1
                pre_counts_by_layer.append(counts)
            if isinstance(pre_indices, list) and isinstance(post_indices, list):
                for pre_pair, post_pair in zip(pre_indices, post_indices, strict=True):
                    reroute_total += 1
                    if tuple(pre_pair) != tuple(post_pair):
                        reroute_changed += 1
    token_count = int(row.get("token_count", 0))

    def fraction(selected: float, total: int, *, baseline_value: float | None = None) -> float | None:
        """Return the fraction result for the supplied inputs."""
        if total <= 0:
            return None
        if baseline and baseline_value is not None:
            return baseline_value
        if not baseline and mask_source is None:
            return None
        return float(selected) / float(total)

    def mean_cv(rows: Sequence[Sequence[int]]) -> float | None:
        """Return the mean cv result for the supplied inputs."""
        values: list[float] = []
        for counts in rows:
            if not counts:
                continue
            mean = sum(float(value) for value in counts) / float(len(counts))
            if mean <= 0.0:
                values.append(0.0)
                continue
            variance = sum((float(value) - mean) ** 2 for value in counts) / float(len(counts))
            values.append(math.sqrt(variance) / mean)
        return sum(values) / len(values) if values else None

    return {
        "format_version": "cat_language_activity_step_v1",
        "row_id": int(row["row_id"]),
        "global_step": int(row["global_step"]),
        "token_count": token_count,
        "active_attention_head_fraction": (
            1.0 if row.get("protocol_id") == "transformer_wikitext2" and baseline
            else fraction(selected_attention, attention_total, baseline_value=1.0)
        ),
        "active_ffn_block_fraction": fraction(selected_ffn, ffn_total, baseline_value=1.0),
        "active_expert_block_fraction": (
            float(executed_experts) / float(expert_total)
            if mask_source is None and expert_total > 0
            else fraction(selected_experts, expert_total, baseline_value=1.0)
        ),
        "active_expert_route_fraction": (
            float(routed_assignments) / float(token_count * expert_total)
            if token_count > 0 and expert_total > 0
            else None
        ),
        "moe_reroute_fraction": (
            float(reroute_changed) / float(reroute_total)
            if reroute_total > 0
            else None
        ),
        "moe_load_cv_pre_reroute": mean_cv(pre_counts_by_layer),
        "moe_load_cv_post_reroute": mean_cv(post_counts_by_layer),
        "expert_token_assignments": routed_assignments if expert_total > 0 else None,
    }


def write_language_activity(
    result_dir: str | Path,
    rows: Sequence[Mapping[str, Any]],
    extra_artifacts: list[str],
) -> None:
    """Write exact language rows and trajectory means after the final stream join."""

    if not rows:
        return
    root = Path(result_dir)
    materialised = [_materialise_language_activity(row) for row in rows]
    for row in materialised:
        append_jsonl(root / "language_activity/step_activity.jsonl", row)
    summary: dict[str, Any] = {
        "format_version": "cat_language_activity_summary_v1",
        "step_count": len(materialised),
        "token_count": int(sum(int(row["token_count"]) for row in materialised)),
    }
    for metric_id in (
        "active_attention_head_fraction",
        "active_ffn_block_fraction",
        "active_expert_block_fraction",
        "active_expert_route_fraction",
        "moe_reroute_fraction",
        "moe_load_cv_pre_reroute",
        "moe_load_cv_post_reroute",
    ):
        values = [float(row[metric_id]) for row in materialised if row[metric_id] is not None]
        summary[metric_id] = sum(values) / len(values) if len(values) == len(materialised) else None
    write_json_atomic(root / "language_activity/summary.json", summary)
    _append_unique(extra_artifacts, "language_activity/step_activity.jsonl")
    _append_unique(extra_artifacts, "language_activity/summary.json")

def _append_unique(values: list[str], value: str) -> None:
    """Implement the append unique operation for the supplied inputs."""
    if value not in values:
        values.append(value)
