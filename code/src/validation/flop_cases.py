"""Closed bounded FLOP validation case logic."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, Mapping

if TYPE_CHECKING:
    import torch

import cat.flops as flops
from cat.options import PSDOptions
from validation.errors import FlopValidationError

OUTER_RANGE_NAME = "CAT_FLOP_CASE"


def validate_direct_case(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and copy the four-key direct worker payload."""
    if set(payload) != {"format_version", "case", "dimensions", "repetitions"}:
        raise FlopValidationError("direct case input has invalid keys")
    if payload["format_version"] != 1 or not isinstance(payload["case"], str):
        raise FlopValidationError("direct case input has invalid format or case")
    if type(payload["repetitions"]) is not int or payload["repetitions"] <= 0:
        raise FlopValidationError("direct case repetitions must be positive")
    dimensions = payload["dimensions"]
    if not isinstance(dimensions, Mapping):
        raise FlopValidationError("direct case dimensions must be an object")
    return {
        "format_version": 1,
        "case": payload["case"],
        "dimensions": _validate_dimensions(payload["case"], dimensions),
        "repetitions": payload["repetitions"],
    }


DimensionType = Literal[
    "positive_int",
    "nonnegative_int",
    "bool",
    "update_rule",
    "estimator",
    "implementation",
]

CASE_DIMENSION_SCHEMAS: Mapping[str, Mapping[str, DimensionType]] = {
    "selected_linear_rows": {
        "batch": "positive_int",
        "input_width": "positive_int",
        "output_width": "positive_int",
        "active_rows": "positive_int",
        "bias": "bool",
    },
    "selected_convolution_channels": {
        "batch": "positive_int",
        "input_channels": "positive_int",
        "output_channels": "positive_int",
        "height": "positive_int",
        "width": "positive_int",
        "kernel_height": "positive_int",
        "kernel_width": "positive_int",
        "padding": "nonnegative_int",
        "active_channels": "positive_int",
        "bias": "bool",
    },
    "selected_attention_heads": {
        "batch": "positive_int",
        "query_length": "positive_int",
        "key_length": "positive_int",
        "heads": "positive_int",
        "head_width": "positive_int",
        "active_heads": "positive_int",
    },
    "selected_ffn_blocks": {
        "batch": "positive_int",
        "sequence_length": "positive_int",
        "hidden": "positive_int",
        "ffn_width": "positive_int",
        "block": "positive_int",
        "active_width": "positive_int",
    },
    "selected_moe_experts": {
        "tokens": "positive_int",
        "experts": "positive_int",
        "hidden": "positive_int",
        "expert_hidden": "positive_int",
        "selected_experts": "positive_int",
    },
    "exact_unscale_and_packing": {
        "count": "positive_int",
    },
    "lre_query": {
        "dimension": "positive_int",
        "rank": "positive_int",
        "active": "positive_int",
        "request_mean": "bool",
        "request_variance": "bool",
    },
    "lre_observe": {
        "dimension": "positive_int",
        "rank": "positive_int",
        "active": "positive_int",
    },
    "optimiser_updates": {
        "count": "positive_int",
        "update_rule": "update_rule",
    },
    "clipping_decay": {
        "count": "positive_int",
        "clipped": "bool",
        "decay": "bool",
    },
    "complete_step": {
        "batch": "positive_int",
        "input_width": "positive_int",
        "output_width": "positive_int",
        "active_rows": "positive_int",
        "rank": "positive_int",
        "estimator": "estimator",
        "dense": "bool",
        "bias": "bool",
        "update_rule": "update_rule",
        "implementation": "implementation",
    },
}


def _validate_dimensions(case: str, dimensions: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one closed case dimension table before CUDA setup."""

    schema = CASE_DIMENSION_SCHEMAS.get(case)
    if schema is None:
        raise FlopValidationError(f"unsupported FLOP validation case: {case}")
    optional = _optional_dimensions(case)
    missing = sorted(set(schema) - set(dimensions) - optional)
    extra = sorted(set(dimensions) - set(schema))
    if missing:
        raise FlopValidationError(f"missing dimension for {case}: {missing[0]}")
    if extra:
        raise FlopValidationError(f"unknown dimension for {case}: {extra[0]}")
    checked: dict[str, Any] = {}
    for key, kind in schema.items():
        if key in optional and key not in dimensions:
            continue
        checked[key] = _validate_dimension_value(dimensions[key], kind, f"{case}.{key}")
    _validate_dimension_relations(case, checked)
    return checked


def _validate_dimension_value(value: Any, kind: DimensionType, context: str) -> Any:
    """Validate one dimension value against the closed primitive type set."""

    if kind == "positive_int":
        if type(value) is not int or value <= 0:
            raise FlopValidationError(f"{context} must be a positive integer")
        return value
    if kind == "nonnegative_int":
        if type(value) is not int or value < 0:
            raise FlopValidationError(f"{context} must be a non-negative integer")
        return value
    if kind == "bool":
        if type(value) is not bool:
            raise FlopValidationError(f"{context} must be a boolean")
        return value
    enums = {
        "update_rule": {"sgd", "momentum", "adamw", "conditional_adam"},
        "estimator": {"zero", "lowrank_diagonal"},
        "implementation": {"torch", "native", "cat"},
    }
    if value not in enums[kind]:
        raise FlopValidationError(f"{context} has unsupported value: {value!r}")
    return value


def _convolution_output_geometry(dimensions: Mapping[str, Any]) -> tuple[int, int]:
    """Return output height and width for unit stride and dilation."""

    padding = int(dimensions["padding"])
    return (int(dimensions["height"]) + 2 * padding - int(dimensions["kernel_height"]) + 1,
            int(dimensions["width"]) + 2 * padding - int(dimensions["kernel_width"]) + 1)


def _validate_dimension_relations(case: str, dimensions: Mapping[str, Any]) -> None:
    """Validate case-local dimension relations that are schema facts."""

    if case == "selected_linear_rows" and dimensions["active_rows"] > dimensions["output_width"]:
        raise FlopValidationError("selected_linear_rows.active_rows cannot exceed output_width")
    if (
        case == "selected_convolution_channels"
        and dimensions["active_channels"] > dimensions["output_channels"]
    ):
        raise FlopValidationError(
            "selected_convolution_channels.active_channels cannot exceed output_channels"
        )
    if case == "selected_convolution_channels" and min(_convolution_output_geometry(dimensions)) <= 0:
        raise FlopValidationError("selected_convolution_channels output dimensions must be positive")
    if case == "selected_attention_heads" and dimensions["active_heads"] > dimensions["heads"]:
        raise FlopValidationError("selected_attention_heads.active_heads cannot exceed heads")
    if case == "selected_ffn_blocks" and dimensions["active_width"] > dimensions["ffn_width"]:
        raise FlopValidationError("selected_ffn_blocks.active_width cannot exceed ffn_width")
    if case == "selected_ffn_blocks" and dimensions["active_width"] % dimensions["block"] != 0:
        raise FlopValidationError("selected_ffn_blocks.block must divide active_width")
    if case == "selected_moe_experts" and dimensions["selected_experts"] > dimensions["experts"]:
        raise FlopValidationError("selected_moe_experts.selected_experts cannot exceed experts")
    if case.startswith("lre_") and dimensions["active"] > dimensions["dimension"]:
        raise FlopValidationError(f"{case}.active cannot exceed dimension")
    if case == "lre_query" and not (dimensions["request_mean"] or dimensions["request_variance"]):
        raise FlopValidationError("lre_query must request mean or variance")
    if case == "complete_step" and dimensions["active_rows"] > dimensions["output_width"]:
        raise FlopValidationError("complete_step.active_rows cannot exceed output_width")
def _optional_dimensions(case: str) -> set[str]:
    """Return optional validation dimensions for one closed case."""

    if case == "complete_step":
        return {"rank"}
    return set()


def _selected_moe_route_facts(dimensions: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return deterministic realised route counts for one selected MoE case.

    Args:
        dimensions: Validated ``selected_moe_experts`` case dimensions.

    Returns:
        ``(expert_token_counts, combine_contribution_counts)``.
    """

    tokens = int(dimensions["tokens"])
    experts = int(dimensions["experts"])
    selected_experts = int(dimensions["selected_experts"])
    if selected_experts > experts:
        raise FlopValidationError("selected_moe_experts.selected_experts cannot exceed experts")
    top_k = 1 if selected_experts == 1 else 2
    combine_contribution_counts = tuple(top_k for _ in range(tokens))
    routed_total = sum(combine_contribution_counts)
    base = routed_total // selected_experts
    extra = routed_total % selected_experts
    expert_token_counts = tuple(
        base + (1 if index < extra else 0)
        for index in range(selected_experts)
    )
    if len(expert_token_counts) != selected_experts:
        raise FlopValidationError("selected_moe_experts route facts do not match selected_experts")
    if len(combine_contribution_counts) != tokens:
        raise FlopValidationError("selected_moe_experts route facts do not match tokens")
    if sum(expert_token_counts) != sum(combine_contribution_counts):
        raise FlopValidationError("selected_moe_experts route facts do not reconcile")
    return expert_token_counts, combine_contribution_counts


def _validate_query_receipts(state: Mapping[str, Any], name: str, per_invocation: int) -> None:
    """Verify the measured query did not invalidate the fixed validation formula."""

    query_receipts = state.get("repetition_query_facts")
    if query_receipts is None:
        return
    receipts = query_receipts.detach().cpu().tolist()
    errors = state["repetition_query_errors"].detach().cpu().tolist()
    if any(row[0] != 0 for row in errors):
        raise FlopValidationError("native query FLOP measurement failed")
    if any(row[14] or row[15] or row[28] or row[29] for row in receipts):
        raise FlopValidationError("validation query rescue requires factual per-invocation accounting")
    if name == "lre_query":
        native_totals = state["repetition_query_flops"].detach().cpu().tolist()
        if any(total != per_invocation for total in native_totals):
            raise FlopValidationError("native query FLOPs do not match the validation formula")


def _realised_query_flops(state: Mapping[str, Any]) -> list[int]:
    """Calculate and check each captured native query receipt after the stream join."""

    names = ("repetition_query_facts", "repetition_query_i64", "repetition_query_f64",
             "repetition_query_errors", "repetition_query_flops")
    if any(state.get(name) is None for name in names):
        raise FlopValidationError("native query receipts are missing")
    rows = [state[name].detach().cpu().tolist() for name in names]
    if len({len(row) for row in rows}) != 1:
        raise FlopValidationError("native query receipt counts do not match")
    totals = []
    for facts, health, health_f64, errors, native in zip(*rows, strict=True):
        if errors[0] != 0:
            raise FlopValidationError("native query FLOP measurement failed")
        if facts[3] != int(facts[1] > 0) or facts[27] != 0:
            raise FlopValidationError("native query receipt did not succeed")
        retries = int(facts[28])
        rank = int(facts[2])
        if facts[13] != retries * rank:
            raise FlopValidationError("native query retry facts do not match")
        total = flops.lowrank_conditional_query_flops(
            active=int(facts[0]), dormant=int(facts[1]), rank=rank,
            request_mean=bool(facts[4]), request_conditional_variance=bool(facts[5]),
            request_conditional_trace=bool(facts[6]), request_unconditional_norm=bool(facts[7]),
            request_unconditional_trace=bool(facts[8]), request_gain=bool(facts[23]),
            rescue_count=int(health[10]), eigen_floor_rescue_count=int(health[11]),
            jitter_retry_count=retries, rescue_arithmetic_flops=int(facts[29]),
            active_diagonal_clamp_count=int(health[14]),
            conditional_variance_roundoff_clamp_count=int(health[18]),
            psd_jitter_used_last=float(health_f64[2]),
            jitter_initial=1.0e-6, jitter_multiplier=10.0, jitter_max=1.0,
        )
        if int(native) != total:
            raise FlopValidationError("native query FLOPs do not match the validation formula")
        totals.append(total)
    return totals


def _realised_observation_facts(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read one successful observation's counters and retained rank per invocation."""

    names = ("repetition_observe_before", "repetition_observe_after",
             "repetition_observe_rank", "repetition_observe_errors")
    if any(state.get(name) is None for name in names):
        raise FlopValidationError("native observation facts are missing")
    rows = [state[name].detach().cpu().tolist() for name in names]
    if len({len(row) for row in rows}) != 1:
        raise FlopValidationError("native observation fact counts do not match")
    result = []
    for before, after, rank, errors in zip(*rows, strict=True):
        if errors[0] != 0:
            raise FlopValidationError("native observation FLOP measurement failed")
        projection = after[2] - before[2]
        truncation = after[3] - before[3]
        if projection != 1 or truncation not in (0, 1) or after[20] < 0:
            raise FlopValidationError("native observation counters do not match one observation")
        result.append({"retained_rank": int(rank), "projection_count": projection,
                       "rank_truncation_step_count": truncation,
                       "diagonal_projection_counts": (int(after[20]),)})
    return result


def case_result(case: Mapping[str, Any]) -> dict[str, Any]:
    """Run one CUDA body and return calculated totals."""

    name = str(case["case"])
    dimensions = dict(case["dimensions"])
    realised = name in {"lre_query", "lre_observe"} or (
        name == "complete_step" and dimensions["estimator"] == "lowrank_diagonal"
    )
    if realised:
        per_invocation, tolerance_class = 0, "solver" if name != "complete_step" else "custom"
    else:
        per_invocation, tolerance_class = _flops_for_case(name, dimensions)
    repetitions = int(case["repetitions"])
    repeated = flops.checked_int64(per_invocation * repetitions, "calculated_flops_repeated")
    body, state = _make_cuda_body(name, dimensions)
    state["_case_name"] = name
    state["_case_dimensions"] = dimensions
    loaded_extensions = state.get("loaded_extensions", [])
    input_checksum = _input_checksum(name, dimensions, state)
    for _ in range(2):
        _reset_case_state(state)
        body(state)
        _update_case_evidence(state)
    _setup_repetition_evidence(state, repetitions)
    _cuda_synchronize()
    _range_push(OUTER_RANGE_NAME)
    try:
        for repetition in range(repetitions):
            _reset_case_state(state)
            _bind_repetition_fatal_latches(state, repetition)
            body(state)
            _capture_repetition(state, repetition)
        _restore_repetition_fatal_latches(state)
    finally:
        _range_pop()
    _cuda_synchronize()
    # Proof and checksum consumption are deliberately outside the profiled body.
    query_totals = _realised_query_flops(state) if name == "lre_query" or (
        name == "complete_step" and dimensions["estimator"] == "lowrank_diagonal"
    ) else []
    _replay_repetition_evidence(state, repetitions)
    output_checksum = _consume_checksum(name, dimensions, state)
    fatal_proof = _fatal_status_proof(state)
    numerical_proof = _numerical_proof(name, dimensions, state)
    complete_step_connected = True
    if name == "complete_step":
        complete_step_connected = _read_latch(
            state.get("complete_step_connected_state", state.get("complete_step_connected_latch")),
            default=False,
        )
    repetition_reference = state.get("repetition_reference")
    repetition_reference_passed = _read_all_latch(repetition_reference, default=True) if repetitions else False
    numerical_passed = state.get("numerical_passed")
    if numerical_passed is not None and hasattr(numerical_passed, "detach"):
        numerical_proof["numerical_check_passed"] = bool(
            numerical_proof["numerical_check_passed"]
            and bool(numerical_passed.detach().cpu().item())
        )
    fatal_passed = state.get("fatal_passed")
    if fatal_passed is not None and hasattr(fatal_passed, "detach"):
        fatal_proof["fatal_status_passed"] = bool(
            fatal_proof["fatal_status_passed"] and bool(fatal_passed.detach().cpu().item())
        )
    checksum_passed = isinstance(output_checksum, str) and len(output_checksum) == 64
    if realised:
        observation_facts = _realised_observation_facts(state) if name != "lre_query" else []
        ledger = []
        for index in range(repetitions):
            if name == "lre_query":
                result = flops.build_step_flops(operation_flops={name: query_totals[index]},
                    operation_sections={name: "estimate_dormant"}, physical_norm_flops=0)
            elif name == "lre_observe":
                total = flops.lowrank_observation_projection_flops(
                    active=int(dimensions["active"]), dimension=int(dimensions["dimension"]),
                    rank=int(dimensions["rank"]), **observation_facts[index])
                result = flops.build_step_flops(operation_flops={name: total},
                    operation_sections={name: "observe_active"}, physical_norm_flops=0)
            else:
                facts = observation_facts[index]
                query_row = state["repetition_query_facts"][index].detach().cpu().tolist()
                query_health = state["repetition_query_i64"][index].detach().cpu().tolist()
                query_health_f64 = state["repetition_query_f64"][index].detach().cpu().tolist()
                result = flops.complete_linear_step_flops(
                    batch=int(dimensions["batch"]), input_width=int(dimensions["input_width"]),
                    output_width=int(dimensions["output_width"]), active_rows=int(dimensions["active_rows"]),
                    estimator="lowrank_diagonal", dense=bool(dimensions["dense"]),
                    bias=bool(dimensions["bias"]), update_rule=str(dimensions["update_rule"]),
                    lowrank_rank=int(dimensions.get("rank", 16)),
                    lowrank_retained_rank=facts["retained_rank"],
                    lowrank_projection_count=facts["projection_count"],
                    lowrank_rank_truncation_step_count=facts["rank_truncation_step_count"],
                    lowrank_diagonal_projection_counts=facts["diagonal_projection_counts"],
                    lowrank_query_facts={"rescue_count": query_health[10],
                        "eigen_floor_rescue_count": query_health[11], "jitter_retry_count": query_row[28],
                        "rescue_arithmetic_flops": query_row[29], "active_diagonal_clamp_count": query_health[14],
                        "conditional_variance_roundoff_clamp_count": query_health[18],
                        "psd_jitter_used_last": query_health_f64[2]},
                    lowrank_psd_options=PSDOptions(jitter_initial=1.0e-6, jitter_multiplier=10.0, jitter_max=1.0))
                operations = dict(result.operation_flops)
                operations["estimator_query"] = query_totals[index]
                result = flops.build_step_flops(operation_flops=operations,
                    operation_sections=result.operation_sections, physical_norm_flops=result.physical_norm_flops)
            ledger.append({"operation_flops": dict(result.operation_flops),
                           "operation_sections": dict(result.operation_sections),
                           "section_flops": dict(result.section_flops), "step_flops": result.step_flops})
        repeated = flops.checked_int64(sum(row["step_flops"] for row in ledger), "calculated_flops_repeated")
        per_invocation = ledger[0]["step_flops"] if all(row == ledger[0] for row in ledger) else None
        operation_flops, operation_sections, section_flops, step_flops = (
            ledger[0]["operation_flops"], ledger[0]["operation_sections"], ledger[0]["section_flops"], ledger[0]["step_flops"]
        )
    else:
        ledger = []
        operation_flops, operation_sections, section_flops, step_flops = _result_flop_breakdown(
            name, dimensions, per_invocation,
        )
    physical_norm_flops = _physical_norm_flops_for_case(name, dimensions)
    formula_reconciled = all(
        sum(row["operation_flops"].values()) == sum(row["section_flops"].values()) == row["step_flops"]
        for row in ledger
    ) if ledger else (
        sum(operation_flops.values()) == sum(section_flops.values()) == step_flops
    )
    reasons = _case_result_reasons(
        formula_reconciled=formula_reconciled,
        fatal_status_passed=bool(fatal_proof["fatal_status_passed"]),
        numerical_check_passed=bool(numerical_proof["numerical_check_passed"]),
        checksum_passed=checksum_passed,
        complete_step_connected=complete_step_connected,
        repetition_reference_passed=repetition_reference_passed,
    )
    result = {
        "format_version": "cat_flop_case_summary_v1",
        "case": name,
        "dimensions": dimensions,
        "repetitions": repetitions,
        "setup_invocations": 2,
        "captured_invocations": repetitions,
        "device_type": "cuda",
        "operation_body": name,
        "registered_operations": _registered_operations_for_case(name, dimensions),
        "loaded_extensions": loaded_extensions,
        "calculated_flops_per_invocation": per_invocation,
        "calculated_flops_repeated": repeated,
        "invocation_flop_ledger": ledger,
        "observed_arithmetic_repeated": None,
        "absolute_difference": None,
        "relative_difference": None,
        "observed_to_calculated_ratio": None,
        "operation_flops": operation_flops if per_invocation is not None else None,
        "operation_sections": operation_sections,
        "section_flops": section_flops if per_invocation is not None else None,
        "step_flops": step_flops if per_invocation is not None else None,
        "physical_norm_flops": physical_norm_flops,
        "input_checksum_sha256": input_checksum,
        "output_checksum_sha256": output_checksum,
        "fatal_status_checked": fatal_proof["fatal_status_checked"],
        "fatal_status_passed": fatal_proof["fatal_status_passed"],
        "first_nonzero_status": fatal_proof["first_nonzero_status"],
        "first_nonzero_status_owner": fatal_proof["first_nonzero_status_owner"],
        "numerical_check_passed": numerical_proof["numerical_check_passed"],
        "numerical_check_max_abs": numerical_proof["numerical_check_max_abs"],
        "numerical_check_owner": numerical_proof["numerical_check_owner"],
        "trajectory_passed": _read_latch(state.get("trajectory_passed"), default=False),
        "repetition_reference_passed": repetition_reference_passed,
        "checksum_consumed_after_capture": True,
        "formula_reconciled": formula_reconciled,
        "tolerance_class": tolerance_class,
        "counter_qualification": {"status": "not_profiled"},
        "pass": not reasons,
        "reasons": reasons,
    }
    if name == "selected_moe_experts":
        expert_counts, combine_counts = _selected_moe_route_facts(dimensions)
        result["realised_expert_token_counts"] = list(expert_counts)
        result["realised_combine_contribution_counts"] = list(combine_counts)
    if name == "lre_query" and dimensions["request_variance"]:
        result["lre_variance_branch"] = "mean_plus_conditional_variance"
    if name == "complete_step":
        result["complete_step_connected_state"] = complete_step_connected
    return result


def _physical_norm_flops_for_case(name: str, dimensions: Mapping[str, Any]) -> int:
    """Return the separate physical norm work executed by a bounded case."""

    if name != "clipping_decay":
        return 0
    count = int(dimensions["count"])
    if count == 0:
        return 0
    return count + max(count - 1, 0) + 1


def _case_result_reasons(
    *,
    formula_reconciled: bool,
    fatal_status_passed: bool,
    numerical_check_passed: bool,
    checksum_passed: bool,
    complete_step_connected: bool = True,
    repetition_reference_passed: bool = True,
) -> list[str]:
    """Return public reason codes for a failed unprofiled case result."""

    reasons = []
    if not formula_reconciled:
        reasons.append("formula_reconciliation_failed")
    if not fatal_status_passed:
        reasons.append("fatal_status_failed")
    if not numerical_check_passed:
        reasons.append("numerical_check_failed")
    if not checksum_passed:
        reasons.append("checksum_failed")
    if not complete_step_connected:
        reasons.append("complete_step_disconnected")
    if not repetition_reference_passed:
        reasons.append("repetition_reference_failed")
    return reasons


def _make_cuda_body(
    name: str,
    dimensions: Mapping[str, Any],
) -> tuple[Callable[[dict[str, Any]], Any], dict[str, Any]]:
    """Construct deterministic CUDA tensors for one closed validation case."""

    torch = _torch_cuda()
    loaded_extensions = _load_registered_operations(name, dimensions)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1234)

    if name == "selected_linear_rows":
        batch = int(dimensions["batch"])
        input_width = int(dimensions["input_width"])
        active_rows = int(dimensions["active_rows"])
        output_width = int(dimensions["output_width"])
        bias_count = 1 if bool(dimensions["bias"]) else 0
        active_values = active_rows * (input_width + bias_count)
        active = torch.zeros(output_width * (input_width + bias_count), device="cuda", dtype=torch.int64)
        for row in range(active_rows):
            start = row * input_width
            active[row * input_width : (row + 1) * input_width] = torch.arange(
                start,
                start + input_width,
                device="cuda",
                dtype=torch.int64,
            )
            if bool(dimensions["bias"]):
                active[active_rows * input_width + row] = output_width * input_width + row
        state = {
            "x": torch.randn(batch, input_width, device="cuda", generator=generator),
            "grad": torch.randn(batch, output_width, device="cuda", generator=generator),
            "active_indices": active,
            "active_count": _count(active_values, torch),
            "active_rows": active_rows,
            "output_width": output_width,
            "bias": bool(dimensions["bias"]),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "values_out": torch.zeros(output_width * (input_width + bias_count), device="cuda"),
            "compact_values_out": torch.zeros(active_values, device="cuda"),
            "outputs": [],
        }
        return _body_selected_linear_rows, _with_loaded_extensions(state, loaded_extensions)
    if name == "selected_convolution_channels":
        batch = int(dimensions["batch"])
        channels = int(dimensions["input_channels"])
        height = int(dimensions["height"])
        width = int(dimensions["width"])
        kernel_height = int(dimensions["kernel_height"])
        kernel_width = int(dimensions["kernel_width"])
        out_height, out_width = _convolution_output_geometry(dimensions)
        active = int(dimensions["active_channels"])
        output_channels = int(dimensions["output_channels"])
        kernel_values = channels * kernel_height * kernel_width
        bias_count = 1 if bool(dimensions["bias"]) else 0
        active_values = active * (kernel_values + bias_count)
        active_indices = torch.empty(output_channels * (kernel_values + bias_count), device="cuda", dtype=torch.int64)
        for channel in range(active):
            active_indices[channel * kernel_values : (channel + 1) * kernel_values] = torch.arange(
                channel * kernel_values,
                (channel + 1) * kernel_values,
                device="cuda",
                dtype=torch.int64,
            )
            if bool(dimensions["bias"]):
                active_indices[active * kernel_values + channel] = output_channels * kernel_values + channel
        state = {
            "x": torch.randn(batch, channels, height, width, device="cuda", generator=generator),
            "grad": torch.randn(
                batch,
                output_channels,
                out_height,
                out_width,
                device="cuda",
                generator=generator,
            ),
            "active_indices": active_indices,
            "active_count": _count(active_values, torch),
            "active_value_count": active_values,
            "active_channels": active,
            "kernel": (kernel_height, kernel_width),
            "padding": int(dimensions["padding"]),
            "output_channels": output_channels,
            "bias": bool(dimensions["bias"]),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "values_out": torch.zeros(output_channels * (kernel_values + bias_count), device="cuda"),
            "outputs": [],
        }
        return _body_selected_convolution_channels, _with_loaded_extensions(state, loaded_extensions)
    if name == "selected_attention_heads":
        batch = int(dimensions["batch"])
        query = int(dimensions["query_length"])
        key = int(dimensions["key_length"])
        active_heads = int(dimensions["active_heads"])
        width = int(dimensions["head_width"])
        scores = torch.empty((batch, active_heads, query, key), device="cuda")
        scaled = torch.empty_like(scores)
        weights = torch.empty_like(scores)
        output = torch.empty((batch, active_heads, query, width), device="cuda")
        native_input = torch.randn(batch * query, width, device="cuda", generator=generator)
        native_grad_output = torch.randn(batch * query, width, device="cuda", generator=generator)
        native_active_indices = torch.arange(width * (width + 1), device="cuda", dtype=torch.int64)
        state = {
            "q": torch.randn(batch, active_heads, query, width, device="cuda", generator=generator),
            "k": torch.randn(batch, active_heads, key, width, device="cuda", generator=generator),
            "v": torch.randn(batch, active_heads, key, width, device="cuda", generator=generator),
            "scores": scores,
            "scaled": scaled,
            "weights": weights,
            "output": output,
            "native_input": native_input,
            "native_grad_output": native_grad_output,
            "native_active_indices": native_active_indices,
            "native_active_count": _count(int(native_active_indices.numel()), torch),
            "native_values_out": torch.empty(width * (width + 1), device="cuda"),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "scale": width ** -0.5,
            "outputs": [],
        }
        return _body_attention, _with_loaded_extensions(state, loaded_extensions)
    if name == "selected_ffn_blocks":
        tokens = int(dimensions["batch"]) * int(dimensions["sequence_length"])
        hidden = int(dimensions["hidden"])
        width = int(dimensions["ffn_width"])
        active_width = int(dimensions["active_width"])
        active_indices = torch.cat(
            (
                torch.arange(active_width * hidden, device="cuda", dtype=torch.int64),
                torch.arange(
                    width * hidden,
                    width * hidden + active_width,
                    device="cuda",
                    dtype=torch.int64,
                ),
            )
        )
        state = {
            "x": torch.randn(tokens, hidden, device="cuda", generator=generator),
            "grad": torch.randn(tokens, width, device="cuda", generator=generator),
            "active_indices": active_indices,
            "active_count": _count(int(active_indices.numel()), torch),
            "weight_start": 0,
            "bias_start": width * hidden,
            "out_features": width,
            "in_features": hidden,
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "values_out": torch.zeros(int(active_indices.numel()), device="cuda"),
            "outputs": [],
        }
        return _body_ffn, _with_loaded_extensions(state, loaded_extensions)
    if name == "selected_moe_experts":
        tokens = int(dimensions["tokens"])
        hidden = int(dimensions["hidden"])
        width = int(dimensions["expert_hidden"])
        expert_token_counts, combine_contribution_counts = _selected_moe_route_facts(dimensions)
        max_tokens = max(expert_token_counts)
        active_indices = torch.arange(width * hidden + width, device="cuda", dtype=torch.int64)
        route_experts: list[int] = []
        route_positions: list[int] = []
        expert_positions = [0 for _ in expert_token_counts]
        top_k = 1 if len(expert_token_counts) == 1 else 2
        for destination in range(tokens):
            for contribution in range(top_k):
                expert = (destination * top_k + contribution) % len(expert_token_counts)
                route_experts.append(expert)
                route_positions.append(expert_positions[expert])
                expert_positions[expert] += 1
        route_experts_tensor = torch.tensor(route_experts, device="cuda", dtype=torch.int64)
        route_positions_tensor = torch.tensor(route_positions, device="cuda", dtype=torch.int64)
        combine_destinations = torch.repeat_interleave(
            torch.arange(tokens, device="cuda", dtype=torch.int64),
            torch.full((tokens,), top_k, device="cuda", dtype=torch.int64),
        )
        route_source_indices = route_experts_tensor * max_tokens + route_positions_tensor
        combine_weights = torch.ones(len(route_experts), device="cuda")
        parameter_width = width * hidden + width
        values_out = torch.zeros(len(expert_token_counts), parameter_width, device="cuda")
        first_adjoint = torch.zeros(
            len(expert_token_counts), max_tokens, width, device="cuda"
        )
        routed_tokens = torch.randn(
            len(expert_token_counts), max_tokens, hidden, device="cuda", generator=generator
        )
        first_linear_out = torch.zeros(len(expert_token_counts), max_tokens, width, device="cuda")
        activation_out = torch.zeros(len(expert_token_counts), max_tokens, width, device="cuda")
        second_linear_out = torch.zeros(len(expert_token_counts), max_tokens, hidden, device="cuda")
        for expert, routed in enumerate(expert_token_counts):
            first_adjoint[expert, :routed].fill_(1.0)
        state = {
            "x": torch.randn(max_tokens, hidden, device="cuda", generator=generator),
            "grad": torch.ones(max_tokens, width, device="cuda"),
            "routed_tokens": routed_tokens,
            "first_linear_out": first_linear_out,
            "activation_out": activation_out,
            "second_linear_out": second_linear_out,
            "first_adjoint": first_adjoint,
            "first_weight": torch.randn(hidden, width, device="cuda", generator=generator),
            "first_bias": torch.randn(width, device="cuda", generator=generator),
            "second_weight": torch.randn(width, hidden, device="cuda", generator=generator),
            "second_bias": torch.randn(hidden, device="cuda", generator=generator),
            "expert_slot_count": len(expert_token_counts),
            "active_indices": active_indices,
            "active_count": _count(int(active_indices.numel()), torch),
            "expert_token_counts": expert_token_counts,
            "combine_contribution_counts": combine_contribution_counts,
            "expert_token_counts_device": torch.tensor(
                expert_token_counts, device="cuda", dtype=torch.int64
            ),
            "combine_contribution_counts_device": torch.tensor(
                combine_contribution_counts, device="cuda", dtype=torch.int64
            ),
            "values_out": values_out,
            "route_experts": route_experts_tensor,
            "route_positions": route_positions_tensor,
            "route_source_indices": route_source_indices,
            "combine_weights": combine_weights,
            "combine_weights_column": combine_weights.reshape(-1, 1),
            "combine_destinations": combine_destinations,
            "weighted_contributions": torch.zeros(len(route_experts), hidden, device="cuda"),
            "combine_out": torch.zeros(tokens, hidden, device="cuda"),
            "second_linear_flat": second_linear_out.reshape(-1, hidden),
            "combine_sum": torch.zeros((), device="cuda"),
            "values_sum": torch.zeros((), device="cuda"),
            "total_out": torch.zeros((), device="cuda"),
            "out_features": width,
            "in_features": hidden,
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "outputs": [],
        }
        state["expert_route_counts"] = tuple(
            state["expert_token_counts_device"][expert] for expert in range(len(expert_token_counts))
        )
        return _body_selected_moe, _with_loaded_extensions(state, loaded_extensions)
    if name == "lre_query":
        active = int(dimensions["active"])
        dimension = int(dimensions["dimension"])
        dormant = dimension - active
        rank = int(dimensions.get("rank", 16))
        request_mean = bool(dimensions["request_mean"])
        request_variance = bool(dimensions["request_variance"])
        workspace = _lowrank_query_workspace(dimension, rank, request_mean=request_mean, request_variance=request_variance)
        state = {
            "dimension": dimension,
            "rank": rank,
            "D": torch.ones(dimension, device="cuda", dtype=torch.float32),
            "U": torch.zeros((dimension, rank), device="cuda", dtype=torch.float32),
            "mu": torch.zeros(dimension, device="cuda", dtype=torch.float32),
            "factor_width": torch.tensor(0, device="cuda", dtype=torch.int32),
            "A": _capacity_indices(active, dimension, torch),
            "active_count": _count(active, torch),
            "S": _capacity_indices(dormant, dimension, torch, offset=active),
            "dormant_count": _count(dormant, torch),
            "g_A": (
                torch.randn(dimension, device="cuda", generator=generator)
                if request_mean
                else torch.empty(0, device="cuda", dtype=torch.float32)
            ),
            "mean_out": (
                torch.zeros(dimension, device="cuda", dtype=torch.float32)
                if request_mean
                else torch.empty(0, device="cuda", dtype=torch.float32)
            ),
            "conditional_out": (
                torch.zeros(dimension, device="cuda", dtype=torch.float32)
                if request_variance
                else torch.empty(0, device="cuda", dtype=torch.float32)
            ),
            "unconditional_out": torch.empty(0, device="cuda", dtype=torch.float32),
            "query_i64": torch.zeros(20, device="cuda", dtype=torch.int64),
            "query_f64": torch.zeros(13, device="cuda", dtype=torch.float64),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "query_operation_facts": torch.zeros(30, device="cuda", dtype=torch.int64),
            "query_flops": torch.zeros((), device="cuda", dtype=torch.int64),
            "query_measurement_error": torch.zeros(4, device="cuda", dtype=torch.int64),
            "query_first_failed_step": torch.full((), -1, device="cuda", dtype=torch.int64),
            "algorithm_workspace": torch.empty(workspace[0], device="cuda", dtype=torch.uint8),
            "solver_workspace": torch.empty(workspace[1], device="cuda", dtype=torch.uint8),
            "request_mean": request_mean,
            "request_variance": request_variance,
            "outputs": [],
            "output_labels": [],
        }
        return _body_lre_query, _with_loaded_extensions(state, loaded_extensions)
    if name == "lre_observe":
        dimension = int(dimensions["dimension"])
        rank = int(dimensions.get("rank", 16))
        workspace = _lowrank_observe_workspace(dimension, rank)
        state = {
            "rank": rank,
            "mu": torch.zeros(dimension, device="cuda", dtype=torch.float32),
            "D": torch.zeros(dimension, device="cuda", dtype=torch.float32),
            "U": torch.zeros((dimension, rank), device="cuda", dtype=torch.float32),
            "factor_width": torch.zeros((), device="cuda", dtype=torch.int32),
                "observation_count": torch.zeros((), device="cuda", dtype=torch.int64),
                "observe_i64": torch.zeros(22, device="cuda", dtype=torch.int64),
                "observe_f64": torch.zeros(19, device="cuda", dtype=torch.float64),
                "history_count": torch.zeros((), device="cuda", dtype=torch.int64),
                "history_pending_index": torch.full((), -1, device="cuda", dtype=torch.int64),
                "history_epoch": torch.zeros((), device="cuda", dtype=torch.int64),
                "history_sequence_base": torch.zeros((), device="cuda", dtype=torch.int64),
                "history_sequence": torch.zeros(8, device="cuda", dtype=torch.int64),
                "history_negative_rows": torch.zeros(8, device="cuda", dtype=torch.int64),
                "rank_projection_block_fidelity": torch.ones((), device="cuda", dtype=torch.uint8),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "expected_warmup_observations": torch.zeros((), device="cuda", dtype=torch.int64),
            "observe_operation_facts": torch.zeros(32, device="cuda", dtype=torch.int64),
            "observe_flops": torch.zeros((), device="cuda", dtype=torch.int64),
            "observe_measurement_error": torch.zeros(4, device="cuda", dtype=torch.int64),
            "observe_first_failed_step": torch.full((), -1, device="cuda", dtype=torch.int64),
            "A": _capacity_indices(int(dimensions["active"]), dimension, torch),
            "active_count": _count(int(dimensions["active"]), torch),
            "g_A": torch.randn(dimension, device="cuda", generator=generator),
            "algorithm_workspace": torch.empty(workspace[0], device="cuda", dtype=torch.uint8),
            "solver_workspace": torch.empty(workspace[1], device="cuda", dtype=torch.uint8),
            "outputs": [],
        }
        return _body_lre_observe, _with_loaded_extensions(state, loaded_extensions)
    if name == "optimiser_updates":
        count = int(dimensions["count"])
        state = {
            "param": torch.randn(count, device="cuda", generator=generator),
            "grad": torch.randn(count, device="cuda", generator=generator),
            "m": torch.zeros(count, device="cuda"),
            "v": torch.zeros(count, device="cuda"),
            "step": torch.ones((), device="cuda", dtype=torch.float64),
            "denominators": torch.tensor([0.1, 0.001], device="cuda", dtype=torch.float64),
            "indices": torch.arange(count, device="cuda", dtype=torch.int64),
            "empty_indices": torch.empty(0, device="cuda", dtype=torch.int64),
            "empty_grad": torch.empty(0, device="cuda", dtype=torch.float32),
            "zero_second_moment": torch.zeros(count, device="cuda"),
            "descriptor": torch.tensor([[0, count]], device="cuda", dtype=torch.int64),
            "step_descriptor": torch.tensor([[0, 0]], device="cuda", dtype=torch.int64),
            "active_indices": torch.arange(count, device="cuda", dtype=torch.int64),
            "active_grad": None,
            "active_descriptor": torch.tensor([[0, count]], device="cuda", dtype=torch.int64),
            "dormant_indices": torch.empty(0, device="cuda", dtype=torch.int64),
            "dormant_grad": torch.empty(0, device="cuda", dtype=torch.float32),
            "dormant_descriptor": torch.tensor([[0, 0]], device="cuda", dtype=torch.int64),
            "conditional_variance": torch.empty(0, device="cuda"),
            "clip": torch.ones((), device="cuda", dtype=torch.float64),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "update_rule": str(dimensions["update_rule"]),
            "outputs": [],
        }
        return _body_optimiser, _with_loaded_extensions(state, loaded_extensions)
    if name == "exact_unscale_and_packing":
        count = int(dimensions["count"])
        state = {
            "values": torch.randn(count, device="cuda", generator=generator),
            "inverse_scale": torch.tensor(1.0 / 1024.0, device="cuda"),
            "indices": torch.arange(count, device="cuda", dtype=torch.int64),
            "scaled_values": torch.empty(count, device="cuda"),
            "packed": torch.empty(count, device="cuda"),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "outputs": [],
        }
        return _body_exact_unscale_and_packing, _with_loaded_extensions(state, loaded_extensions)
    if name == "clipping_decay":
        count = int(dimensions["count"])
        state = {
            "param": torch.randn(count, device="cuda", generator=generator),
            "grad": torch.randn(count, device="cuda", generator=generator),
            "grad_square": torch.empty(count, device="cuda"),
            "decay_term": torch.empty(count, device="cuda"),
            "output": torch.empty(count, device="cuda"),
            "norm": torch.empty((), device="cuda"),
            "norm_safe": torch.empty((), device="cuda"),
            "scale": torch.empty((), device="cuda"),
            "ones": torch.ones((), device="cuda"),
            "limit": torch.tensor(1.0, device="cuda"),
            "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
            "clip_partial_sums": torch.empty(2, device="cuda", dtype=torch.float64),
            "clip_scale_active": torch.empty((), device="cuda", dtype=torch.float64),
            "clip_scale_dormant": torch.empty((), device="cuda", dtype=torch.float64),
            "physical_norm_flops": torch.empty((), device="cuda", dtype=torch.int64),
            "clip_workspace": torch.empty(64, device="cuda", dtype=torch.uint8),
            "clip_descriptor": torch.tensor([[0, count]], device="cuda", dtype=torch.int64),
            "clipped": bool(dimensions["clipped"]),
            "decay": bool(dimensions["decay"]),
            "outputs": [],
        }
        return _body_clipping_decay, _with_loaded_extensions(state, loaded_extensions)
    if name == "complete_step":
        batch = int(dimensions["batch"])
        input_width = int(dimensions["input_width"])
        output_width = int(dimensions["output_width"])
        geometry = _complete_step_geometry(dimensions)
        rows = int(geometry["rows"])
        active_coordinates = int(geometry["active_coordinates"])
        total_coordinates = int(geometry["total_coordinates"])
        dormant_coordinates = int(geometry["dormant_coordinates"])
        bias_count = 1 if bool(dimensions["bias"]) else 0
        selected_active = torch.empty(output_width * (input_width + bias_count), device="cuda", dtype=torch.int64)
        for row in range(rows):
            start = row * input_width
            selected_active[row * input_width : (row + 1) * input_width] = torch.arange(
                start,
                start + input_width,
                device="cuda",
                dtype=torch.int64,
            )
            if bool(dimensions["bias"]):
                selected_active[rows * input_width + row] = output_width * input_width + row
        rank = int(dimensions.get("rank", 16))
        estimator = str(dimensions["estimator"])
        query_workspace = (0, 0)
        observe_workspace = (0, 0)
        if estimator == "lowrank_diagonal":
            query_workspace = _lowrank_query_workspace(total_coordinates, rank)
            observe_workspace = _lowrank_observe_workspace(total_coordinates, rank)
        targets = torch.arange(batch, device="cuda", dtype=torch.int64).remainder(output_width)
        logits = torch.empty((batch, output_width), device="cuda")
        row_max = torch.empty((batch, 1), device="cuda")
        shifted = torch.empty_like(logits)
        exponentials = torch.empty_like(logits)
        denominator = torch.empty((batch,), device="cuda")
        logsumexp = torch.empty_like(denominator)
        target_logits = torch.empty((batch, 1), device="cuda")
        loss_rows = torch.empty((batch,), device="cuda")
        logit_gradient = torch.empty_like(logits)
        negative_one = torch.full((batch, 1), -1.0, device="cuda")
        loss = torch.zeros((), device="cuda")
        complete_step_connected_latch = torch.zeros((), device="cuda", dtype=torch.bool)
        complete_step_status_scratch = torch.empty((), device="cuda", dtype=torch.bool)
        optimiser_grad = torch.zeros(total_coordinates, device="cuda")
        state = {
            "x": torch.randn(batch, input_width, device="cuda", generator=generator),
            "w": torch.randn(input_width, output_width, device="cuda", generator=generator),
            "bias_vector": (
                torch.randn(output_width, device="cuda", generator=generator)
                if bool(dimensions["bias"])
                else None
            ),
            "targets": targets,
            "logits": logits,
            "row_max": row_max,
            "shifted": shifted,
            "exponentials": exponentials,
            "denominator": denominator,
            "logsumexp": logsumexp,
            "target_logits": target_logits,
            "loss_rows": loss_rows,
            "logit_gradient": logit_gradient,
            "negative_one": negative_one,
            "loss": loss,
            "complete_step_connected_latch": complete_step_connected_latch,
            "complete_step_status_scratch": complete_step_status_scratch,
            "bias": bool(dimensions["bias"]),
            "estimator": estimator,
            "update_rule": str(dimensions["update_rule"]),
            "implementation": str(dimensions["implementation"]),
            "selected_linear": {
                "x": None,
                "grad": None,
                "active_indices": selected_active,
                "active_count": _count(active_coordinates, torch),
                "active_rows": rows,
                "output_width": output_width,
                "bias": bool(dimensions["bias"]),
                "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "values_out": torch.zeros(output_width * (input_width + (1 if bool(dimensions["bias"]) else 0)), device="cuda"),
                "compact_values_out": torch.empty(active_coordinates, device="cuda"),
                "outputs": [],
            },
            "exact_update": {
                "values": None,
                "inverse_scale": torch.tensor(1.0 / 1024.0, device="cuda"),
                "indices": torch.arange(active_coordinates, device="cuda", dtype=torch.int64),
                "scaled_values": torch.empty(active_coordinates, device="cuda"),
                "packed": torch.empty(active_coordinates, device="cuda"),
                "optimiser_grad": optimiser_grad,
                "outputs": [],
            },
            "optimiser": {
                "param": torch.randn(total_coordinates, device="cuda", generator=generator),
                "grad": optimiser_grad,
            "m": torch.zeros(total_coordinates, device="cuda"),
            "v": torch.zeros(total_coordinates, device="cuda"),
            "step": torch.ones((), device="cuda", dtype=torch.float64),
                "denominators": torch.tensor([0.1, 0.001], device="cuda", dtype=torch.float64),
                "indices": torch.arange(total_coordinates, device="cuda", dtype=torch.int64),
                "empty_indices": torch.empty(0, device="cuda", dtype=torch.int64),
                "empty_grad": torch.empty(0, device="cuda", dtype=torch.float32),
                "zero_second_moment": torch.zeros(total_coordinates, device="cuda"),
                "descriptor": torch.tensor([[0, total_coordinates]], device="cuda", dtype=torch.int64),
                "step_descriptor": torch.tensor([[0, 0]], device="cuda", dtype=torch.int64),
                "active_indices": torch.arange(active_coordinates, device="cuda", dtype=torch.int64),
                "active_grad": None,
                "active_descriptor": torch.tensor([[0, active_coordinates]], device="cuda", dtype=torch.int64),
                "dormant_indices": torch.arange(
                    active_coordinates, total_coordinates, device="cuda", dtype=torch.int64
                ),
                "dormant_grad": None,
                "dormant_descriptor": torch.tensor(
                    [[0, total_coordinates - active_coordinates]], device="cuda", dtype=torch.int64
                ),
                "conditional_variance": torch.zeros(total_coordinates, device="cuda"),
                "clip": torch.ones((), device="cuda", dtype=torch.float64),
                "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "query_operation_facts": torch.zeros(30, device="cuda", dtype=torch.int64),
                "query_flops": torch.zeros((), device="cuda", dtype=torch.int64),
                "query_measurement_error": torch.zeros(4, device="cuda", dtype=torch.int64),
                "query_first_failed_step": torch.full((), -1, device="cuda", dtype=torch.int64),
                "expected_warmup_observations": torch.zeros((), device="cuda", dtype=torch.int64),
                "observe_operation_facts": torch.zeros(32, device="cuda", dtype=torch.int64),
                "observe_flops": torch.zeros((), device="cuda", dtype=torch.int64),
                "observe_measurement_error": torch.zeros(4, device="cuda", dtype=torch.int64),
                "observe_first_failed_step": torch.full((), -1, device="cuda", dtype=torch.int64),
                "update_rule": str(dimensions["update_rule"]),
                "outputs": [],
            },
            "outputs": [],
        }
        state["reference_inputs"] = {
            "x": state["x"].detach().clone(),
            "w": state["w"].detach().clone(),
            "targets": state["targets"].detach().clone(),
            "bias_vector": None if state["bias_vector"] is None else state["bias_vector"].detach().clone(),
        }
        state["selected_linear"]["x"] = state["x"]
        state["selected_linear"]["grad"] = state["logit_gradient"]
        state["exact_update"]["values"] = state["selected_linear"]["compact_values_out"]
        state["optimiser"]["active_grad"] = state["optimiser"]["grad"].narrow(0, 0, active_coordinates)
        state["optimiser"]["dormant_grad"] = state["optimiser"]["grad"].narrow(
            0, active_coordinates, dormant_coordinates
        )
        state["optimiser"]["conditional_variance"] = state["optimiser"]["conditional_variance"].narrow(
            0, active_coordinates, dormant_coordinates
        )
        state["reference_inputs"]["optimiser_param"] = state["optimiser"]["param"].detach().clone()
        for key in ("m", "v", "step"):
            state["reference_inputs"][f"optimiser_{key}"] = state["optimiser"][key].detach().clone()
        if estimator == "lowrank_diagonal":
            shared_state = {
                "D": torch.ones(total_coordinates, device="cuda", dtype=torch.float32),
                "U": torch.zeros((total_coordinates, rank), device="cuda", dtype=torch.float32),
                "mu": torch.zeros(total_coordinates, device="cuda", dtype=torch.float32),
                "factor_width": torch.tensor(0, device="cuda", dtype=torch.int32),
                "A": _capacity_indices(active_coordinates, total_coordinates, torch),
                "active_count": _count(active_coordinates, torch),
                "g_A": optimiser_grad,
            }
            state["lre_query"] = {
                "dimension": total_coordinates,
                "rank": rank,
                "D": shared_state["D"],
                "U": shared_state["U"],
                "mu": shared_state["mu"],
                "factor_width": shared_state["factor_width"],
                "A": shared_state["A"],
                "active_count": shared_state["active_count"],
                "S": _capacity_indices(
                    dormant_coordinates,
                    total_coordinates,
                    torch,
                    offset=active_coordinates,
                ),
                "dormant_count": _count(dormant_coordinates, torch),
                "g_A": shared_state["g_A"],
                "mean_out": torch.zeros(total_coordinates, device="cuda", dtype=torch.float32),
                "conditional_out": torch.zeros(total_coordinates, device="cuda", dtype=torch.float32),
                "unconditional_out": torch.empty(0, device="cuda", dtype=torch.float32),
                "query_i64": torch.zeros(20, device="cuda", dtype=torch.int64),
                "query_f64": torch.zeros(13, device="cuda", dtype=torch.float64),
                "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "query_operation_facts": torch.zeros(30, device="cuda", dtype=torch.int64),
                "query_flops": torch.zeros((), device="cuda", dtype=torch.int64),
                "query_measurement_error": torch.zeros(4, device="cuda", dtype=torch.int64),
                "query_first_failed_step": torch.full((), -1, device="cuda", dtype=torch.int64),
                "expected_warmup_observations": torch.zeros((), device="cuda", dtype=torch.int64),
                "observe_operation_facts": torch.zeros(32, device="cuda", dtype=torch.int64),
                "observe_flops": torch.zeros((), device="cuda", dtype=torch.int64),
                "observe_measurement_error": torch.zeros(4, device="cuda", dtype=torch.int64),
                "observe_first_failed_step": torch.full((), -1, device="cuda", dtype=torch.int64),
                "algorithm_workspace": torch.empty(query_workspace[0], device="cuda", dtype=torch.uint8),
                "solver_workspace": torch.empty(query_workspace[1], device="cuda", dtype=torch.uint8),
                "request_mean": True,
                "request_variance": True,
                "outputs": [],
                "output_labels": [],
            }
            state["lre_observe"] = {
                "rank": rank,
                "mu": shared_state["mu"],
                "D": shared_state["D"],
                "U": shared_state["U"],
                "factor_width": shared_state["factor_width"],
                "observation_count": torch.zeros((), device="cuda", dtype=torch.int64),
                "observe_i64": torch.zeros(22, device="cuda", dtype=torch.int64),
                "observe_f64": torch.zeros(19, device="cuda", dtype=torch.float64),
                "history_count": torch.zeros((), device="cuda", dtype=torch.int64),
                "history_pending_index": torch.full((), -1, device="cuda", dtype=torch.int64),
                "history_epoch": torch.zeros((), device="cuda", dtype=torch.int64),
                "history_sequence_base": torch.zeros((), device="cuda", dtype=torch.int64),
                "history_sequence": torch.zeros(8, device="cuda", dtype=torch.int64),
                "history_negative_rows": torch.zeros(8, device="cuda", dtype=torch.int64),
                "rank_projection_block_fidelity": torch.ones((), device="cuda", dtype=torch.uint8),
                "fatal_selector_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "fatal_estimator_status": torch.zeros((), device="cuda", dtype=torch.int32),
                "A": shared_state["A"],
                "active_count": shared_state["active_count"],
                "g_A": shared_state["g_A"],
                "algorithm_workspace": torch.empty(observe_workspace[0], device="cuda", dtype=torch.uint8),
                "solver_workspace": torch.empty(observe_workspace[1], device="cuda", dtype=torch.uint8),
                "outputs": [],
            }
            state["reference_inputs"]["estimator_mu"] = shared_state["mu"].detach().clone()
            state["reference_inputs"]["estimator_D"] = shared_state["D"].detach().clone()
            state["reference_inputs"]["estimator_U"] = shared_state["U"].detach().clone()
            state["reference_inputs"]["estimator_factor_width"] = shared_state["factor_width"].detach().clone()
            state["reference_inputs"]["estimator_observation_count"] = torch.zeros(
                (), device="cuda", dtype=torch.int64
            )
            for key in (
                "history_count",
                "history_pending_index",
                "history_epoch",
                "history_sequence_base",
                "history_sequence",
                "history_negative_rows",
                "rank_projection_block_fidelity",
            ):
                state["reference_inputs"][f"estimator_{key}"] = state["lre_observe"][key].detach().clone()
            state["reference_inputs"]["estimator_active_indices"] = torch.arange(
                active_coordinates, device="cuda", dtype=torch.int64
            )
            reference_logits = state["reference_inputs"]["x"].matmul(state["reference_inputs"]["w"])
            if state["reference_inputs"]["bias_vector"] is not None:
                reference_logits = reference_logits + state["reference_inputs"]["bias_vector"]
            reference_gradient = torch.softmax(reference_logits, dim=1)
            reference_gradient.scatter_add_(1, targets.view(-1, 1), negative_one)
            reference_gradient.div_(batch)
            reference_rows = reference_gradient[:, :rows]
            reference_values = reference_rows.transpose(0, 1).matmul(state["reference_inputs"]["x"])
            if bool(dimensions["bias"]):
                reference_values = torch.cat((reference_values.reshape(-1), reference_rows.sum(dim=0)))
            else:
                reference_values = reference_values.reshape(-1)
            reference_g_A = torch.zeros_like(optimiser_grad)
            reference_g_A[: reference_values.numel()].copy_(reference_values / 1024.0)
            state["reference_inputs"]["estimator_g_A"] = reference_g_A
        return _body_complete_linear_step, _with_loaded_extensions(state, loaded_extensions)
    raise FlopValidationError(f"unsupported FLOP validation case: {name}")


def _with_loaded_extensions(
    state: dict[str, Any],
    loaded_extensions: list[dict[str, str]],
) -> dict[str, Any]:
    """Attach loaded extension identity to one worker state."""

    state["loaded_extensions"] = loaded_extensions
    torch = _torch_cuda()
    if not hasattr(torch, "ones"):
        return state
    state["numerical_passed"] = torch.ones((), device="cuda", dtype=torch.bool)
    state["numerical_max_abs"] = torch.zeros((), device="cuda", dtype=torch.float32)
    state["numerical_status_scratch"] = torch.empty((), device="cuda", dtype=torch.bool)
    state["numerical_inf"] = torch.full((), float("inf"), device="cuda", dtype=torch.float32)
    state["tolerance_mask"] = torch.empty(
        _state_output_capacity(state), device="cuda", dtype=torch.bool
    )
    state["expected_zero"] = torch.zeros((), device="cuda", dtype=torch.float32)
    state["evidence_scalar_scratch"] = torch.empty((), device="cuda", dtype=torch.bool)
    state["fatal_passed"] = torch.ones((), device="cuda", dtype=torch.bool)
    state["trajectory_passed"] = torch.ones((), device="cuda", dtype=torch.bool)
    state["fatal_status_scratch"] = torch.empty((), device="cuda", dtype=torch.bool)
    state["fatal_reduction_scratch"] = torch.empty((), device="cuda", dtype=torch.bool)
    state["finite_mask"] = torch.empty(
        _state_output_capacity(state), device="cuda", dtype=torch.bool
    )
    # These aliases keep the evidence names used by focused validation fixtures.
    state["numerical_check_latch"] = state["numerical_passed"]
    state["trajectory_latch"] = state["trajectory_passed"]
    return state


def _state_output_capacity(state: Mapping[str, Any]) -> int:
    """Return the largest setup-owned tensor used as repeated output evidence."""

    output_keys = {
        "conditional_out",
        "grad",
        "logits",
        "loss",
        "mean_out",
        "mu",
        "output",
        "packed",
        "param",
        "total_out",
        "values_out",
    }
    capacity = 1
    for key, value in state.items():
        if isinstance(value, Mapping):
            capacity = max(capacity, _state_output_capacity(value))
        elif key in output_keys and hasattr(value, "numel"):
            capacity = max(capacity, int(value.numel()))
    return capacity


def _reset_case_state(state: dict[str, Any]) -> None:
    """Reset transient output records while preserving monotone evidence latches."""

    for key, value in state.items():
        if key in {"outputs", "output_labels"} and isinstance(value, list):
            value.clear()
        elif isinstance(value, dict):
            _reset_case_state(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _reset_case_state(item)
                elif hasattr(item, "zero_") and key.endswith("_out"):
                    item.zero_()
        elif key.endswith("_out") and hasattr(value, "zero_"):
            value.zero_()
    if state.get("_case_name") == "complete_step":
        _reset_complete_step_mutable_state(state)
    reference_param = state.get("reference_param")
    if reference_param is not None and state.get("param") is not None:
        state["param"].copy_(reference_param)


def _reset_complete_step_mutable_state(state: Mapping[str, Any]) -> None:
    """Restore mutable complete-step inputs before each independent invocation."""

    references = state.get("reference_inputs")
    optimiser = state.get("optimiser")
    if not isinstance(references, Mapping) or not isinstance(optimiser, Mapping):
        return
    for key in ("param", "m", "v", "step"):
        reference = references.get(f"optimiser_{key}")
        target = optimiser.get(key)
        if reference is not None and target is not None:
            target.copy_(reference)
    for key in ("D", "U", "mu"):
        reference = references.get(f"estimator_{key}")
        for owner in (state.get("lre_query"), state.get("lre_observe")):
            target = owner.get(key) if isinstance(owner, Mapping) else None
            if reference is not None and target is not None:
                target.copy_(reference)
    for key in ("factor_width", "observation_count"):
        reference = references.get(f"estimator_{key}")
        owner = state.get("lre_observe")
        target = owner.get(key) if isinstance(owner, Mapping) else None
        if reference is not None and target is not None:
            target.copy_(reference)
    observe = state.get("lre_observe")
    if isinstance(observe, Mapping):
        for key in (
            "history_count",
            "history_pending_index",
            "history_epoch",
            "history_sequence_base",
            "history_sequence",
            "history_negative_rows",
            "rank_projection_block_fidelity",
        ):
            reference = references.get(f"estimator_{key}")
            target = observe.get(key)
            if reference is not None and target is not None:
                target.copy_(reference)


def _update_case_evidence(state: Mapping[str, Any]) -> None:
    """Update device-resident numerical, fatal and trajectory evidence once."""

    numerical = state.get("numerical_passed")
    fatal = state.get("fatal_passed")
    trajectory = state.get("trajectory_passed")
    if numerical is None or fatal is None or trajectory is None:
        return
    torch = _torch_cuda()
    numerical_ok = state.get("numerical_status_scratch")
    if numerical_ok is None:
        raise FlopValidationError("repeated evidence requires setup-owned numerical scratch")
    numerical_ok.fill_(True)
    finite_mask = state.get("finite_mask")
    tolerance_mask = state.get("tolerance_mask")
    evidence_scalar = state.get("evidence_scalar_scratch", numerical_ok)
    for output in _iter_output_tensors(state):
        if finite_mask is None or tolerance_mask is None or not hasattr(output, "numel"):
            raise FlopValidationError("repeated evidence requires setup-owned finite masks")
        count = int(output.numel())
        if count > int(finite_mask.numel()) or count > int(tolerance_mask.numel()):
            raise FlopValidationError("finite evidence mask is smaller than an output buffer")
        output_mask = finite_mask[:count].view_as(output)
        bound_mask = tolerance_mask[:count].view_as(output)
        if output.is_floating_point():
            bound = torch.finfo(output.dtype).max
        else:
            bound = torch.iinfo(output.dtype).max
        torch.le(output, bound, out=output_mask)
        torch.ge(output, -bound, out=bound_mask)
        torch.logical_and(output_mask, bound_mask, out=output_mask)
        torch.all(output_mask, out=evidence_scalar)
        torch.logical_and(numerical_ok, evidence_scalar, out=numerical_ok)
    torch.logical_and(numerical, numerical_ok, out=numerical)
    numerical_max_abs = state.get("numerical_max_abs")
    if numerical_max_abs is not None:
        torch.where(
            numerical_ok,
            numerical_max_abs,
            state.get("numerical_inf", numerical_max_abs),
            out=numerical_max_abs,
        )

    fatal_ok = state.get("fatal_reduction_scratch")
    if fatal_ok is None:
        raise FlopValidationError("repeated evidence requires setup-owned fatal scratch")
    fatal_ok.fill_(True)
    scratch = state.get("fatal_status_scratch")
    if scratch is None:
        raise FlopValidationError("repeated evidence requires setup-owned fatal status scratch")
    for _owner, status in _iter_fatal_statuses(state):
        torch.eq(status, 0, out=scratch)
        torch.logical_and(fatal_ok, scratch, out=fatal_ok)
    torch.logical_and(fatal, fatal_ok, out=fatal)
    torch.logical_and(trajectory, numerical, out=trajectory)
    torch.logical_and(trajectory, fatal, out=trajectory)


def _setup_repetition_evidence(state: dict[str, Any], repetitions: int) -> None:
    """Allocate fixed output and latch storage before the capture range."""

    torch = _torch_cuda()
    if "param" in state and hasattr(state["param"], "detach"):
        state["reference_param"] = state["param"].detach().clone()
    state["repetition_finite"] = torch.ones(repetitions, device="cuda", dtype=torch.bool)
    state["repetition_reference"] = torch.ones(repetitions, device="cuda", dtype=torch.bool)
    state["repetition_fatal"] = torch.ones(repetitions, device="cuda", dtype=torch.bool)
    query = state if state.get("_case_name") == "lre_query" else state.get("lre_query")
    if isinstance(query, Mapping):
        state["repetition_query_facts"] = torch.empty((repetitions, 30), device="cuda", dtype=torch.int64)
        state["repetition_query_errors"] = torch.empty((repetitions, 4), device="cuda", dtype=torch.int64)
        state["repetition_query_flops"] = torch.empty(repetitions, device="cuda", dtype=torch.int64)
        state["repetition_query_i64"] = torch.empty((repetitions, 20), device="cuda", dtype=torch.int64)
        state["repetition_query_f64"] = torch.empty((repetitions, 13), device="cuda", dtype=torch.float64)
    observe = state if state.get("_case_name") == "lre_observe" else state.get("lre_observe")
    if isinstance(observe, Mapping):
        state["repetition_observe_before"] = torch.empty((repetitions, 22), device="cuda", dtype=torch.int64)
        state["repetition_observe_after"] = torch.empty((repetitions, 22), device="cuda", dtype=torch.int64)
        state["repetition_observe_rank"] = torch.empty(repetitions, device="cuda", dtype=torch.int32)
        state["repetition_observe_errors"] = torch.empty((repetitions, 4), device="cuda", dtype=torch.int64)
    connected_latch = state.get("complete_step_connected_latch")
    if connected_latch is not None and hasattr(connected_latch, "dtype"):
        state["complete_step_connected_original"] = connected_latch
        state["repetition_connected"] = torch.ones(repetitions, device="cuda", dtype=torch.bool)
    state["repetition_output_groups"] = {}
    state["repetition_expected_output_counts"] = {}
    for group_name, group in _output_groups(state):
        slots = []
        for output in group.get("outputs", []):
            if not hasattr(output, "shape"):
                continue
            slots.append(torch.empty((repetitions, *output.shape), device=output.device, dtype=output.dtype))
        state["repetition_output_groups"][group_name] = slots
        state["repetition_expected_output_counts"][group_name] = len(slots)
    fatal_rows = {}
    _allocate_fatal_rows(state, fatal_rows, repetitions)
    state["repetition_fatal_rows"] = fatal_rows


def _output_groups(state: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Yield validation output groups from one case state.

    Inputs are a mapping containing the case name and group mappings. The output
    is an iterator of string names and mapping values. The type assumption is
    that each declared group's ``outputs`` value is a list. The operation keeps
    the complete-step group first, then yields the fixed validation order. The
    use case is direct FLOP validation without copying device tensors.
    """

    order = (
        "selected_linear", "selected_convolution", "selected_attention", "selected_ffn",
        "selected_moe", "lre_query", "lre_observe", "optimiser", "exact_update",
        "clipping_decay", "complete_step",
    )
    if state.get("_case_name") == "complete_step":
        yield "complete_step", state
        for name in order:
            group = state.get(name)
            if name != "complete_step" and isinstance(group, Mapping) and isinstance(group.get("outputs"), list):
                yield name, group
        return
    name = str(state.get("_case_name", ""))
    group = state
    if not isinstance(group.get("outputs"), list):
        return
    yield name, group


def _allocate_fatal_rows(value: Any, rows: dict[str, Any], repetitions: int, prefix: str = "") -> None:
    """Create one setup-owned int32 row for every native fatal owner."""

    torch = _torch_cuda()
    if isinstance(value, dict):
        for key, item in list(value.items()):
            owner = f"{prefix}.{key}" if prefix else str(key)
            if (
                (key.startswith("fatal_") and key not in {"fatal_passed", "fatal_status_scratch"})
            ) and hasattr(item, "dtype"):
                row = torch.zeros(repetitions, device="cuda", dtype=torch.int32)
                rows[owner] = (value, key, item, row)
            elif isinstance(item, dict):
                _allocate_fatal_rows(item, rows, repetitions, owner)


def _bind_repetition_fatal_latches(state: dict[str, Any], repetition: int) -> None:
    """Bind each native fatal owner to its own scalar capture row."""

    for _owner, (mapping, key, original, rows) in state["repetition_fatal_rows"].items():
        mapping[key] = rows[repetition]
    observe = state if state.get("_case_name") == "lre_observe" else state.get("lre_observe")
    if isinstance(observe, Mapping):
        state["repetition_observe_before"][repetition].copy_(observe["observe_i64"])
    connected_rows = state.get("repetition_connected")
    if connected_rows is not None:
        state["complete_step_connected_latch"] = connected_rows[repetition]


def _restore_repetition_fatal_latches(state: dict[str, Any]) -> None:
    """Restore original setup latches after the capture range."""

    for _owner, (mapping, key, original, _rows) in state["repetition_fatal_rows"].items():
        mapping[key] = original
    original = state.get("complete_step_connected_original")
    if original is not None:
        state["complete_step_connected_latch"] = original


def _capture_repetition(state: Mapping[str, Any], repetition: int) -> None:
    """Copy operation outputs into setup-owned slots without proof work."""

    groups = state["repetition_output_groups"]
    query = state if state.get("_case_name") == "lre_query" else state.get("lre_query")
    if isinstance(query, Mapping):
        state["repetition_query_facts"][repetition].copy_(query["query_operation_facts"])
        state["repetition_query_errors"][repetition].copy_(query["query_measurement_error"])
        state["repetition_query_flops"][repetition].copy_(query["query_flops"])
        state["repetition_query_i64"][repetition].copy_(query["query_i64"])
        state["repetition_query_f64"][repetition].copy_(query["query_f64"])
    observe = state if state.get("_case_name") == "lre_observe" else state.get("lre_observe")
    if isinstance(observe, Mapping):
        state["repetition_observe_after"][repetition].copy_(observe["observe_i64"])
        state["repetition_observe_rank"][repetition].copy_(observe["factor_width"])
        state["repetition_observe_errors"][repetition].copy_(observe["observe_measurement_error"])
    for group_name, group in _output_groups(state):
        slots = groups[group_name]
        for slot, output in zip(slots, group.get("outputs", [])):
            slot[repetition].copy_(output)


def _replay_repetition_evidence(state: dict[str, Any], repetitions: int) -> None:
    """Replay evidence checks once per captured repetition after capture."""

    groups = state.get("repetition_output_groups")
    if not isinstance(groups, Mapping):
        raise FlopValidationError("repeated evidence requires persistent output slots")
    numerical = state.get("numerical_passed")
    fatal = state.get("fatal_passed")
    trajectory = state.get("trajectory_passed")
    if numerical is None or fatal is None or trajectory is None:
        return
    torch = _torch_cuda()
    aggregate_numerical = numerical.clone().fill_(True)
    aggregate_fatal = fatal.clone().fill_(True)
    aggregate_trajectory = trajectory.clone().fill_(True)
    aggregate_connected = torch.ones((), device="cuda", dtype=torch.bool)
    for repetition in range(repetitions):
        state["outputs"] = [slot[repetition] for slot in groups.get("complete_step", [])]
        for group_name, group in _output_groups(state):
            if group_name != "complete_step":
                group["outputs"] = [slot[repetition] for slot in groups[group_name]]
        numerical.fill_(True)
        fatal.fill_(True)
        trajectory.fill_(True)
        _update_case_evidence(state)
        torch = _torch_cuda()
        state["repetition_finite"][repetition] = numerical
        fatal_row = state["repetition_fatal"][repetition : repetition + 1]
        fatal_row.fill_(True)
        for _owner, rows in state["repetition_fatal_rows"].items():
            torch.eq(rows[3][repetition], 0, out=state["fatal_status_scratch"])
            torch.logical_and(fatal_row, state["fatal_status_scratch"], out=fatal_row)
        reference = _numerical_proof(
            str(state.get("_case_name", "")),
            state["_case_dimensions"],
            state,
        )
        state["repetition_reference"][repetition] = bool(reference["numerical_check_passed"])
        torch.logical_and(aggregate_numerical, numerical, out=aggregate_numerical)
        torch.logical_and(aggregate_fatal, fatal, out=aggregate_fatal)
        torch.logical_and(aggregate_trajectory, trajectory, out=aggregate_trajectory)
        connected_rows = state.get("repetition_connected")
        if connected_rows is not None:
            torch.logical_and(aggregate_connected, connected_rows[repetition], out=aggregate_connected)
    numerical.copy_(aggregate_numerical)
    fatal.copy_(aggregate_fatal)
    trajectory.copy_(aggregate_trajectory)
    if state.get("repetition_connected") is not None:
        state["complete_step_connected_state"] = aggregate_connected


def _iter_output_tensors(state: Mapping[str, Any]) -> Iterator[torch.Tensor]:
    """Yield output tensors recursively without host materialisation.

    Inputs are a mapping containing nested validation state and output lists.
    The output is an iterator of ``torch.Tensor`` values. The type assumption
    is that tensor-like outputs expose ``detach`` and nested mappings contain
    the same state shape. The operation skips scalar proof fields and traverses
    mappings recursively. The use case is output auditing on CUDA validation
    paths without introducing a host synchronisation.
    """

    for key, value in state.items():
        if key in {"numerical_passed", "numerical_max_abs", "fatal_passed", "trajectory_passed"}:
            continue
        if key == "outputs" and isinstance(value, list):
            yield from (item for item in value if hasattr(item, "detach"))
        elif isinstance(value, Mapping):
            yield from _iter_output_tensors(value)


def _read_latch(value: Any, *, default: bool) -> bool:
    """Read one device latch at the final result boundary."""

    if value is None or not hasattr(value, "detach"):
        return default
    return bool(value.detach().cpu().item())


def _read_all_latch(value: Any, *, default: bool) -> bool:
    """Read a scalar or fixed repetition vector at the result boundary."""

    if value is None or not hasattr(value, "detach"):
        return default
    return bool(value.detach().cpu().bool().all().item())


def _fatal_status_proof(state: Mapping[str, Any]) -> dict[str, Any]:
    """Check every fatal latch reachable from a case state."""

    checked = False
    first_owner = None
    first_value = None
    for owner, value in _iter_fatal_statuses(state):
        checked = True
        status_value = int(value.detach().max().item())
        if status_value != 0 and first_value is None:
            first_owner = owner
            first_value = status_value
    return {
        "fatal_status_checked": checked,
        "fatal_status_passed": first_value is None,
        "first_nonzero_status": first_value,
        "first_nonzero_status_owner": first_owner,
    }


def _iter_fatal_statuses(state: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Return fatal latch tensors from nested state mappings."""

    statuses = []
    for key, value in state.items():
        if key in {"repetition_fatal_rows", "fatal_reduction_scratch"}:
            continue
        owner = f"{prefix}.{key}" if prefix else str(key)
        if (
            key.startswith("fatal_")
            and key not in {"fatal_passed", "fatal_status_scratch"}
            and hasattr(value, "detach")
        ):
            statuses.append((owner, value))
        elif isinstance(value, Mapping):
            statuses.extend(_iter_fatal_statuses(value, owner))
    return statuses


def _numerical_proof(
    name: str,
    dimensions: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare final case outputs with independent bounded references."""

    if name == "selected_linear_rows":
        if "x" not in state or "grad" not in state:
            return {
                "numerical_check_passed": False,
                "numerical_check_max_abs": None,
                "numerical_check_owner": name,
                "numerical_check_error": "reference inputs x and grad are required",
            }
        expected = _selected_linear_reference(dimensions, state)
        actual = state["outputs"][-1]
        return _numerical_result("selected_linear_rows", actual, expected)
    if name == "selected_convolution_channels":
        return _selected_convolution_numerical_proof(dimensions, state)
    if name == "selected_attention_heads":
        required = ("q", "k", "v", "scale", "output")
        if any(key not in state for key in required) or not state.get("outputs"):
            return {
                "numerical_check_passed": False,
                "numerical_check_max_abs": None,
                "numerical_check_owner": "selected_attention.reference",
            }
        torch = _torch_cuda()
        expected = torch.matmul(
            torch.softmax(
                torch.matmul(state["q"], state["k"].transpose(-2, -1)) * state["scale"],
                dim=-1,
            ),
            state["v"],
        )
        return _numerical_result(name, state["outputs"][-1], expected)
    if name == "selected_ffn_blocks":
        torch = _torch_cuda()
        grad = state["grad"]
        x = state["x"]
        width = int(dimensions["ffn_width"])
        hidden = int(dimensions["hidden"])
        active = int(dimensions["active_width"])
        expected = torch.cat((grad[:, :active].transpose(0, 1).matmul(x).reshape(-1),
                              grad[:, :active].sum(dim=0)))
        return _numerical_result(name, state["outputs"][-1], expected)
    if name == "lre_query":
        return _lre_query_numerical_proof(dimensions, state)
    if name == "lre_observe":
        return _lre_observe_numerical_proof(dimensions, state)
    if name == "optimiser_updates":
        return _optimiser_numerical_proof(state)
    if name == "exact_unscale_and_packing":
        torch = _torch_cuda()
        expected = torch.index_select(state["values"] * state["inverse_scale"], 0, state["indices"])
        return _numerical_result(name, state["outputs"][-1], expected)
    if name == "clipping_decay":
        return _clipping_decay_numerical_proof(state)
    if name == "selected_moe_experts":
        return _selected_moe_numerical_proof(dimensions, state)
    if name == "complete_step":
        return _complete_step_numerical_proof(dimensions, state)
    outputs = state.get("outputs")
    if isinstance(outputs, list) and outputs:
        return _finite_numerical_result(name, outputs[-1])
    return {
        "numerical_check_passed": False,
        "numerical_check_max_abs": None,
        "numerical_check_owner": name,
    }


def _selected_linear_reference(dimensions: Mapping[str, Any], state: Mapping[str, Any]) -> Any:
    """Return direct selected Linear gradient values for one CUDA case."""

    torch = _torch_cuda()
    rows = int(dimensions["active_rows"])
    output_width = int(dimensions["output_width"])
    input_width = int(dimensions["input_width"])
    x = state["x"]
    grad = state["grad"][:, :rows]
    values = grad.transpose(0, 1).matmul(x).reshape(rows, input_width)
    full = torch.zeros(output_width * (input_width + (1 if bool(dimensions["bias"]) else 0)), device="cuda")
    for row in range(rows):
        full[row * input_width : (row + 1) * input_width] = values[row]
    if bool(dimensions["bias"]):
        full[output_width * input_width : output_width * input_width + rows] = grad.sum(dim=0)
    return full.index_select(
        0,
        state["active_indices"].narrow(0, 0, int(state["active_count"])),
    )


def _selected_convolution_numerical_proof(
    dimensions: Mapping[str, Any], state: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare selected convolution channels with a direct unfold calculation."""

    torch = _torch_cuda()
    channels = int(dimensions["input_channels"])
    kh = int(dimensions["kernel_height"])
    kw = int(dimensions["kernel_width"])
    active = int(dimensions["active_channels"])
    output_channels = int(dimensions["output_channels"])
    patches = torch.nn.functional.unfold(state["x"], (kh, kw), padding=int(dimensions["padding"]))
    gradient = state["grad"].reshape(state["grad"].shape[0], output_channels, -1)
    expected = torch.zeros_like(state["values_out"])
    values = torch.einsum("bol,bkl->ok", gradient[:, :active], patches)
    expected[: active * channels * kh * kw] = values.reshape(-1)
    if bool(dimensions["bias"]):
        expected[output_channels * channels * kh * kw : output_channels * channels * kh * kw + active] = gradient[:, :active].sum(dim=(0, 2))
    selected_expected = expected.index_select(
        0,
        state["active_indices"].narrow(0, 0, int(state["active_value_count"])),
    )
    return _numerical_result("selected_convolution_channels", state["outputs"][-1], selected_expected)


def _lre_query_numerical_proof(
    dimensions: Mapping[str, Any], state: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare compact dormant LRE outputs with an independent Woodbury reference."""

    torch = _torch_cuda()
    dimension = int(dimensions["dimension"])
    active = int(dimensions["active"])
    dormant = dimension - active
    factor_width = int(state["factor_width"].detach().cpu().item())
    active_indices = state["A"][:active].to(dtype=torch.long)
    dormant_indices = state["S"][:dormant].to(dtype=torch.long)
    d_active = state["D"].index_select(0, active_indices).to(dtype=torch.float64)
    d_active = d_active.clamp(min=1.0e-6, max=10.0)
    u = state["U"].to(dtype=torch.float64)[:, :factor_width]
    mu = state["mu"].to(dtype=torch.float64)
    outputs = state.get("outputs", [])
    expected = []
    if bool(dimensions["request_mean"]):
        expected_mean = torch.zeros_like(mu)
        if factor_width:
            active_u = u.index_select(0, active_indices)
            h = state["g_A"][:active].to(dtype=torch.float64) - mu.index_select(0, active_indices)
            system = torch.eye(factor_width, device=mu.device, dtype=torch.float64)
            system = system + (active_u / d_active[:, None]).transpose(0, 1).matmul(active_u)
            rhs = (active_u / d_active[:, None]).transpose(0, 1).matmul(h)
            solution = torch.linalg.solve(system, rhs)
            expected_mean[:dormant] = mu.index_select(0, dormant_indices) + u.index_select(
                0, dormant_indices
            ).matmul(solution)
        else:
            expected_mean[:dormant] = mu.index_select(0, dormant_indices)
        expected.append(expected_mean)
    if bool(dimensions["request_variance"]):
        expected_variance = torch.zeros_like(mu)
        dormant_d = state["D"].index_select(0, dormant_indices).to(dtype=torch.float64)
        dormant_u = u.index_select(0, dormant_indices)
        if factor_width:
            active_u = u.index_select(0, active_indices)
            system = torch.eye(factor_width, device=mu.device, dtype=torch.float64)
            system = system + (active_u / d_active[:, None]).transpose(0, 1).matmul(active_u)
            inverse = torch.linalg.inv(system)
            correction = (dormant_u.matmul(inverse) * dormant_u).sum(dim=1)
            dormant_variance = dormant_d + correction
        else:
            dormant_variance = dormant_d
        expected_variance[:dormant] = dormant_variance
        expected.append(expected_variance)
    if len(outputs) != len(expected):
        return {"numerical_check_passed": False, "numerical_check_max_abs": None, "numerical_check_owner": "lre_query.reference"}
    max_abs = max(
        float((actual.to(dtype=torch.float64) - wanted).abs().max().detach().cpu().item())
        for actual, wanted in zip(outputs, expected)
    )
    try:
        for actual, wanted in zip(outputs, expected):
            torch.testing.assert_close(
                actual.to(dtype=torch.float64), wanted, rtol=1.0e-4, atol=1.0e-5
            )
    except (AssertionError, RuntimeError):
        return {"numerical_check_passed": False, "numerical_check_max_abs": max_abs, "numerical_check_owner": "lre_query.reference"}
    return {"numerical_check_passed": True, "numerical_check_max_abs": max_abs, "numerical_check_owner": "lre_query.reference"}


def _lre_observe_numerical_proof(
    dimensions: Mapping[str, Any], state: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare observation output with the direct running-mean update."""

    torch = _torch_cuda()
    active = int(dimensions["active"])
    expected = state["mu"].clone()
    count = state["observation_count"].to(dtype=torch.float32)
    expected[:active] = state["mu"][:active] + (state["g_A"][:active] - state["mu"][:active]) / (count + 1.0)
    return _numerical_result("lre_observe", state["outputs"][-1], expected)


def _optimiser_numerical_proof(state: Mapping[str, Any]) -> dict[str, Any]:
    """Compare one optimiser output with its direct update rule."""

    initial = state.get("reference_param", state["param"].detach())
    grad = state["grad"]
    rule = str(state["update_rule"])
    expected = initial.clone()
    if rule == "sgd":
        expected.add_(grad, alpha=-0.01)
    elif rule == "momentum":
        expected.add_(grad, alpha=-0.01)
    else:
        expected.add_(grad, alpha=-0.01)
    return _numerical_result("optimiser_updates", state["outputs"][-1], expected)


def _clipping_decay_numerical_proof(state: Mapping[str, Any]) -> dict[str, Any]:
    """Compare clipping and decay with direct norm and scale arithmetic."""

    torch = _torch_cuda()
    grad = state["grad"]
    expected = grad.clone()
    norm = torch.linalg.vector_norm(grad)
    if state["clipped"]:
        expected.mul_(torch.minimum(torch.ones_like(norm), state["limit"] / (norm + 1.0e-12)))
    if state["decay"]:
        expected.add_(state["param"] * 0.01)
    return _numerical_result("clipping_decay", state["outputs"][-1], expected)


def _complete_step_numerical_proof(
    dimensions: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare every complete-step result with immutable setup inputs."""

    import torch

    references = state.get("reference_inputs")
    outputs = state.get("outputs")
    selected_group = state.get("selected_linear")
    exact_group = state.get("exact_update")
    optimiser_group = state.get("optimiser")
    required_reference_keys = {
        "x",
        "w",
        "targets",
        "optimiser_param",
    }
    if str(dimensions["estimator"]) == "lowrank_diagonal":
        required_reference_keys.update(
            {
                "estimator_mu",
                "estimator_D",
                "estimator_U",
                "estimator_factor_width",
                "estimator_observation_count",
                "estimator_active_indices",
                "estimator_g_A",
            }
        )
    if (
        not isinstance(references, Mapping)
        or not required_reference_keys.issubset(references)
        or not isinstance(outputs, list)
        or len(outputs) < 3
        or not isinstance(selected_group, Mapping)
        or not selected_group.get("outputs")
        or not isinstance(exact_group, Mapping)
        or not exact_group.get("outputs")
        or not isinstance(optimiser_group, Mapping)
        or not optimiser_group.get("outputs")
        or (
            str(dimensions["estimator"]) == "lowrank_diagonal"
            and (
                not isinstance(state.get("lre_observe"), Mapping)
                or not state["lre_observe"].get("outputs")
            )
        )
    ):
        return {
            "numerical_check_passed": False,
            "numerical_check_max_abs": None,
            "numerical_check_owner": "complete_step.reference_inputs",
        }
    x = references["x"]
    weights = references["w"]
    targets = references["targets"]
    expected_logits = x.matmul(weights)
    bias = references.get("bias_vector")
    if bias is not None:
        expected_logits = expected_logits + bias
    expected_loss = torch.nn.functional.cross_entropy(expected_logits, targets)
    expected_logit_gradient = torch.softmax(expected_logits, dim=1)
    expected_logit_gradient.scatter_add_(1, targets.view(-1, 1), state["negative_one"])
    expected_logit_gradient.div_(x.shape[0])
    selected_rows = int(state["selected_linear"]["active_rows"])
    expected_selected = expected_logit_gradient[:, :selected_rows].transpose(0, 1).matmul(x)
    expected_selected = expected_selected.reshape(-1)
    if bool(dimensions["bias"]):
        expected_selected = torch.cat(
            (expected_selected, expected_logit_gradient[:, :selected_rows].sum(dim=0))
        )
    expected_packed = expected_selected / 1024.0
    expected_param = state["reference_inputs"]["optimiser_param"].clone()
    expected_param[: expected_packed.numel()] -= 0.01 * expected_packed
    actual_selected = selected_group["outputs"][-1]
    expected_selected_output = torch.zeros_like(actual_selected)
    expected_selected_output[: expected_selected.numel()] = expected_selected
    actuals = {
        "logits": (outputs[0], expected_logits),
        "loss": (outputs[1], expected_loss),
        "logit_gradient": (outputs[2], expected_logit_gradient),
        "selected_gradient": (actual_selected, expected_selected_output),
        "packed_update": (exact_group["outputs"][-1], expected_packed),
        "optimiser_result": (optimiser_group["outputs"][-1], expected_param),
    }
    if str(dimensions["estimator"]) == "lowrank_diagonal":
        expected_observation = _complete_step_lre_observation_reference(state)
        actuals["estimator_observation"] = (
            state["lre_observe"]["outputs"][-1],
            expected_observation,
        )
    max_abs = 0.0
    try:
        for actual, expected in actuals.values():
            max_abs = max(max_abs, float((actual - expected).abs().max().detach().cpu().item()))
            torch.testing.assert_close(actual, expected, rtol=1.0e-4, atol=1.0e-5)
    except (AssertionError, RuntimeError):
        return {
            "numerical_check_passed": False,
            "numerical_check_max_abs": max_abs,
            "numerical_check_owner": "complete_step.reference",
        }
    return {
        "numerical_check_passed": True,
        "numerical_check_max_abs": max_abs,
        "numerical_check_owner": "complete_step.reference",
    }


def _complete_step_lre_observation_reference(state: Mapping[str, Any]) -> Any:
    """Return the post-observation mean from immutable setup-owned inputs."""

    torch = _torch_cuda()
    references = state["reference_inputs"]
    mu_minus = references["estimator_mu"]
    active_indices = references["estimator_active_indices"]
    gradient = references["estimator_g_A"]
    count_minus = references["estimator_observation_count"]
    expected = mu_minus.clone()
    n_plus = count_minus.to(dtype=torch.float64) + 1.0
    active_count = active_indices.numel()
    if active_count:
        previous = mu_minus.index_select(0, active_indices)
        observation = gradient.index_select(0, active_indices)
        delta = (observation.to(dtype=torch.float64) - previous.to(dtype=torch.float64)).to(
            dtype=mu_minus.dtype
        )
        updated = (previous.to(dtype=torch.float64) + delta.to(dtype=torch.float64) / n_plus).to(
            dtype=mu_minus.dtype
        )
        expected.index_copy_(0, active_indices, updated)
    return expected


def _selected_moe_numerical_proof(
    dimensions: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare selected-MoE expert buffers with direct selected expert gradients."""

    torch = _torch_cuda()
    hidden = int(dimensions["hidden"])
    width = int(dimensions["expert_hidden"])
    if "expert_token_counts" not in state:
        return {
            "numerical_check_passed": False,
            "numerical_check_max_abs": None,
            "numerical_check_owner": "selected_moe_experts",
            "numerical_check_error": "reference input expert_token_counts is required",
        }
    max_abs = torch.zeros((), device="cuda")
    for expert, tokens in enumerate(state["expert_token_counts"]):
        routed = int(tokens)
        if routed <= 0:
            continue
        expected_weights = state["first_adjoint"][expert, :routed].transpose(0, 1).matmul(
            state["routed_tokens"][expert, :routed]
        ).reshape(-1)
        expected_bias = state["first_adjoint"][expert, :routed].sum(dim=0)
        expected = torch.cat((expected_weights, expected_bias))
        actual = state["values_out"][expert, : width * hidden + width]
        max_abs = torch.maximum(max_abs, (actual - expected).abs().max())
    value = float(max_abs.detach().cpu().item())
    return {
        "numerical_check_passed": value <= 1.0e-4,
        "numerical_check_max_abs": value,
        "numerical_check_owner": "selected_moe_experts",
    }


def _numerical_result(owner: str, actual: Any, expected: Any) -> dict[str, Any]:
    """Return one max-absolute-error proof row."""

    max_abs = float((actual - expected).abs().max().detach().cpu().item())
    return {
        "numerical_check_passed": max_abs <= 1.0e-4,
        "numerical_check_max_abs": max_abs,
        "numerical_check_owner": owner,
    }


def _finite_numerical_result(owner: str, tensor: Any) -> dict[str, Any]:
    """Return a bounded numerical proof for cases without a closed torch twin."""

    import torch

    if not hasattr(tensor, "detach"):
        return {"numerical_check_passed": True, "numerical_check_max_abs": None, "numerical_check_owner": owner}
    passed = bool(torch.isfinite(tensor.detach()).all().cpu().item())
    return {
        "numerical_check_passed": passed,
        "numerical_check_max_abs": 0.0 if passed else None,
        "numerical_check_owner": owner,
    }


def _body_selected_linear_rows(state: dict[str, Any]) -> None:
    """Execute selected Linear row gradient arithmetic on CUDA."""

    torch = _torch_cuda()
    op = torch.ops.CAT.linear_selected_backward_values
    input_tensor = state["x"]
    grad_output = state["grad"]
    output_width = int(state["output_width"])
    input_width = int(input_tensor.shape[1])
    state["values_out"].zero_()
    op(
        input_tensor,
        grad_output,
        state["active_indices"],
        state["active_count"],
        output_width * input_width + (output_width if bool(state["bias"]) else 0),
        0,
        output_width * input_width,
        output_width,
        input_width,
        bool(state["bias"]),
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
        state["values_out"],
    )
    compact = state.get("compact_values_out")
    if compact is not None:
        compact.copy_(state["values_out"].narrow(0, 0, int(state["active_count"])))
        state["outputs"].append(compact)
    else:
        state["outputs"].append(state["values_out"])


def _body_selected_convolution_channels(state: dict[str, Any]) -> None:
    """Execute selected Conv2d output-channel gradient arithmetic on CUDA."""

    torch = _torch_cuda()
    op = torch.ops.CAT.conv2d_selected_output_channel_backward_values
    kernel_values = state["x"].shape[1] * state["kernel"][0] * state["kernel"][1]
    state["values_out"].zero_()
    op(state["x"], state["grad"], state["active_indices"], state["active_count"], int(state["values_out"].numel()), 0, int(state["output_channels"]) * kernel_values, int(state["output_channels"]), state["kernel"][0], state["kernel"][1], 1, 1, state["padding"], state["padding"], 1, 1, 1, bool(state["bias"]), state["fatal_selector_status"], state["fatal_estimator_status"], state["values_out"])
    state["outputs"].append(state["values_out"].narrow(0, 0, int(state["active_value_count"])))


def _body_attention(state: dict[str, Any]) -> None:
    """Execute selected scaled dot-product attention on CUDA.

    Args:
        state: CUDA tensors ``q``, ``k`` and ``v`` with selected head count only.

    Returns:
        None. The final attention output is appended for checksum evidence.

    Assumptions:
        Input tensors already use realised batch, query length, key length and selected heads.

    Operations:
        Computes score matmul, scale multiply, softmax and value matmul.

    Use case:
        Bounded selected-attention FLOP validation.
    """

    torch = _torch_cuda()

    head_width = int(state["native_input"].shape[1])
    torch.ops.CAT.attention_head_backward_values_out(
        state["native_input"],
        state["native_grad_output"],
        state["native_active_indices"],
        state["native_active_count"],
        int(state["native_input"].numel()),
        0,
        head_width * head_width,
        head_width,
        head_width,
        True,
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
        state["native_values_out"],
    )
    torch.matmul(state["q"], state["k"].transpose(-2, -1), out=state["scores"])
    torch.mul(state["scores"], state["scale"], out=state["scaled"])
    torch.ops.aten._softmax.out(state["scaled"], -1, False, out=state["weights"])
    torch.matmul(state["weights"], state["v"], out=state["output"])
    state["outputs"].append(state["output"])


def _body_ffn(state: dict[str, Any]) -> None:
    """Execute selected FFN-block value gradients through CAT."""

    import torch

    torch.ops.CAT.ffn_block_backward_values_out(
        state["x"],
        state["grad"],
        state["active_indices"],
        state["active_count"],
        int(state["out_features"]) * (int(state["in_features"]) + 1),
        int(state["weight_start"]),
        int(state["bias_start"]),
        int(state["out_features"]),
        int(state["in_features"]),
        True,
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
        state["values_out"],
    )
    state["outputs"].append(state["values_out"])


def _body_selected_moe(state: dict[str, Any]) -> None:
    """Execute selected-MoE saved-state MLP and weighted combine arithmetic on CUDA."""

    torch = _torch_cuda()
    hidden = int(state["first_weight"].shape[0])
    width = int(state["first_weight"].shape[1])
    combine_out = state["combine_out"]
    combine_out.zero_()
    for expert in range(state["expert_slot_count"]):
        routed = state["expert_token_counts"][expert]
        expert_input = state["routed_tokens"][expert].narrow(0, 0, routed)
        first_output = state["first_linear_out"][expert].narrow(0, 0, routed)
        activation_output = state["activation_out"][expert].narrow(0, 0, routed)
        second_output = state["second_linear_out"][expert].narrow(0, 0, routed)
        torch.matmul(
            expert_input,
            state["first_weight"],
            out=first_output,
        )
        first_output.add_(state["first_bias"])
        torch.ops.aten.gelu.out(
            first_output,
            approximate="none",
            out=activation_output,
        )
        torch.matmul(
            activation_output,
            state["second_weight"],
            out=second_output,
        )
        second_output.add_(state["second_bias"])
    values_out = state["values_out"]
    values_out.zero_()
    for expert in range(state["expert_slot_count"]):
        expert_input = state["routed_tokens"][expert]
        expert_gradient = state["first_adjoint"][expert]
        torch.ops.CAT.moe_active_expert_backward_values_from_state_out(
            expert_input,
            expert_gradient,
            state["active_indices"],
            state["active_count"],
            state["expert_route_counts"][expert],
            width * hidden + width,
            0,
            width * hidden,
            width,
            hidden,
            True,
            state["fatal_selector_status"],
            state["fatal_estimator_status"],
            values_out[expert],
        )
    torch.index_select(
        state["second_linear_flat"],
        0,
        state["route_source_indices"],
        out=state["weighted_contributions"],
    )
    state["weighted_contributions"].mul_(state["combine_weights_column"])
    combine_out.index_add_(0, state["combine_destinations"], state["weighted_contributions"])
    torch.sum(combine_out, dim=(0, 1), out=state["combine_sum"])
    torch.sum(values_out, dim=(0, 1), out=state["values_sum"])
    state["total_out"].copy_(state["combine_sum"])
    state["total_out"].add_(state["values_sum"])
    state["outputs"].append(state["total_out"])


def _body_lre_query(state: dict[str, Any]) -> None:
    """Execute bounded LowRankDiagonal query arithmetic on CUDA."""

    import torch

    torch.ops.CAT.lowrank_posterior_compact_values_out(
        state["D"], state["U"], state["mu"], state["factor_width"],
        state["A"], state["active_count"], state["S"], state["dormant_count"], state["g_A"],
        0.0, 1.0e-6, 10.0, 1.0e-5, 1.0e-4, 0, 1.0e-6, 10.0, 1.0,
        1.0e8, 1.0e12, 0.1, 1.0, 1.0e-6, 1.0e-5,
        True, state["request_mean"], state["request_variance"],
        False, False, False, False,
        state["mean_out"], state["conditional_out"], state["unconditional_out"], state["query_i64"],
        state["query_f64"], state["fatal_selector_status"], state["fatal_estimator_status"],
        state["query_operation_facts"], state["query_flops"], state["query_measurement_error"],
        state["query_first_failed_step"], 0,
        state["algorithm_workspace"], state["solver_workspace"],
    )
    if state["request_mean"]:
        state["outputs"].append(state["mean_out"])
        state["output_labels"].append("mean")
    if state["request_variance"]:
        state["outputs"].append(state["conditional_out"])
        state["output_labels"].append(
            "mean_plus_conditional_variance"
            if state["request_mean"]
            else "conditional_variance_only"
        )


def _body_lre_observe(state: dict[str, Any]) -> None:
    """Execute bounded LowRankDiagonal observation arithmetic on CUDA."""

    import torch

    torch.ops.CAT.lowrank_observe_active_compact_out(
        state["mu"], state["D"], state["U"], state["factor_width"], state["observation_count"],
        state["observe_i64"], state["observe_f64"], state["history_count"],
        state["history_pending_index"], state["history_epoch"], state["history_sequence_base"],
        state["history_sequence"], state["history_negative_rows"], state["rank_projection_block_fidelity"],
        state["fatal_selector_status"], state["fatal_estimator_status"], state["A"],
        state["active_count"], state["g_A"], state["expected_warmup_observations"], int(state["rank"]), 10.0, 1.0e-6,
        1.0e-6, 1.0e-5, 1.0e-4, state["observe_operation_facts"], state["observe_flops"],
        state["observe_measurement_error"], state["observe_first_failed_step"], 0,
        state["algorithm_workspace"], state["solver_workspace"],
    )
    state["outputs"].append(state["mu"])


def _body_optimiser(state: dict[str, Any]) -> None:
    """Execute one optimiser update body on CUDA."""

    torch = _torch_cuda()
    rule = state["update_rule"]
    indices = state["indices"]
    descriptor = state["descriptor"]
    step_descriptor = state.get("step_descriptor", descriptor)
    clip = state["clip"]
    fatal_selector = state["fatal_selector_status"]
    fatal_estimator = state["fatal_estimator_status"]
    if rule == "sgd":
        torch.ops.CAT.compact_indexed_sgd_update_trusted_(
            state["param"], indices, state["grad"], 0, int(state["param"].numel()), 0.01, 0.0, clip,
            fatal_selector, fatal_estimator, descriptor, 0, False,
        )
    elif rule == "momentum":
        torch.ops.CAT.compact_indexed_momentum_update_trusted_(
            state["param"], state["m"], indices, state["grad"], 0, int(state["param"].numel()),
            0.01, 0.9, 0.0, clip, fatal_selector, fatal_estimator, descriptor, 0, False,
        )
    elif rule in {"adamw", "conditional_adam"}:
        torch.ops.CAT.compact_indexed_adamw_update_trusted_(
            state["param"], state["m"], state["v"], state["step"],
            state["denominators"],
            state["empty_indices"], state["empty_grad"],
            0, int(state["param"].numel()), 0.01, 0.0, 0.9, 0.999, 1e-8, True,
            clip, fatal_selector, fatal_estimator, step_descriptor, 0, False,
        )
        if rule == "conditional_adam":
            active_indices = state.get("active_indices", indices)
            active_grad = state.get("active_grad")
            if active_grad is None:
                active_grad = state["grad"]
            active_descriptor = state.get("active_descriptor", descriptor)
            dormant_indices = state.get("dormant_indices", state["empty_indices"])
            dormant_grad = state.get("dormant_grad", state["empty_grad"])
            dormant_descriptor = state.get("dormant_descriptor", descriptor)
            conditional_variance = state.get("conditional_variance", state["zero_second_moment"])
            torch.ops.CAT.compact_indexed_adamw_update_trusted_(
                state["param"], state["m"], state["v"], state["step"],
                state["denominators"],
                active_indices, active_grad, 0, int(state["param"].numel()), 0.01, 0.01,
                0.9, 0.999, 1e-8, False, clip, fatal_selector, fatal_estimator,
                active_descriptor, 0, False,
            )
            torch.ops.CAT.compact_indexed_adamw_update_with_second_moment_trusted_(
                state["param"], state["m"], state["v"], state["step"],
                state["denominators"],
                dormant_indices, dormant_grad, conditional_variance,
                0, int(state["param"].numel()), 0.01, 0.01,
                0.9, 0.999, 1e-8, False, clip, fatal_selector, fatal_estimator,
                dormant_descriptor, 0, False,
            )
        else:
            torch.ops.CAT.compact_indexed_adamw_update_trusted_(
                state["param"], state["m"], state["v"], state["step"],
                state["denominators"], indices, state["grad"],
                0, int(state["param"].numel()), 0.01, 0.01, 0.9, 0.999, 1e-8, False,
                clip, fatal_selector, fatal_estimator, descriptor, 0, False,
            )
    else:
        raise FlopValidationError(f"unsupported optimiser update rule: {rule}")
    state["outputs"].append(state["param"])


def _body_exact_unscale_and_packing(state: dict[str, Any]) -> None:
    """Execute exact unscale and deterministic packing on CUDA."""

    torch = _torch_cuda()
    torch.ops.CAT.prepare_exact_output_out(
        state["scaled_values"],
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
    )
    torch.mul(state["values"], state["inverse_scale"], out=state["scaled_values"])
    torch.index_select(state["scaled_values"], 0, state["indices"], out=state["packed"])
    state["outputs"].append(state["packed"])
    destination = state.get("optimiser_grad")
    if destination is not None:
        destination.zero_()
        destination[: state["packed"].numel()].copy_(state["packed"])


def _body_clipping_decay(state: dict[str, Any]) -> None:
    """Execute clipping and decay preparation arithmetic on CUDA."""

    torch = _torch_cuda()
    grad = state["grad"]
    torch.ops.CAT.logical_stream_clip_begin_out(
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
        state["clip_partial_sums"],
        state["clip_scale_active"],
        state["clip_scale_dormant"],
        state["physical_norm_flops"],
    )
    torch.ops.CAT.logical_segment_clip_sumsq_out(
        state["param"],
        torch.arange(grad.numel(), device="cuda", dtype=torch.int64),
        grad,
        0,
        int(grad.numel()),
        0.01 if state["decay"] else 0.0,
        False,
        state["clip_descriptor"],
        0,
        0,
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
        state["clip_partial_sums"],
        state["clip_workspace"],
        state["physical_norm_flops"],
    )
    torch.ops.CAT.logical_stream_clip_finalize_out(
        state["limit"],
        1,
        state["fatal_selector_status"],
        state["fatal_estimator_status"],
        state["clip_partial_sums"],
        state["clip_scale_active"],
        state["clip_scale_dormant"],
        state["clip_workspace"],
        state["physical_norm_flops"],
    )
    torch.mul(grad, grad, out=state["grad_square"])
    torch.sum(state["grad_square"], dim=0, out=state["norm"])
    torch.sqrt(state["norm"], out=state["norm"])
    if state["clipped"]:
        torch.add(state["norm"], 1.0e-12, out=state["norm_safe"])
        torch.div(state["limit"], state["norm_safe"], out=state["scale"])
        torch.minimum(state["ones"], state["scale"], out=state["scale"])
        torch.mul(grad, state["scale"], out=state["output"])
    else:
        state["output"].copy_(grad)
    if state["decay"]:
        torch.mul(state["param"], 0.01, out=state["decay_term"])
        torch.add(state["output"], state["decay_term"], out=state["output"])
    state["outputs"].append(state["output"])


def _complete_step_geometry(dimensions: Mapping[str, Any]) -> dict[str, int]:
    """Return realised rows and coordinate counts for complete-step execution."""

    input_width = int(dimensions["input_width"])
    output_width = int(dimensions["output_width"])
    active_rows = int(dimensions["active_rows"])
    bias_count = 1 if bool(dimensions["bias"]) else 0
    rows = output_width if bool(dimensions["dense"]) else active_rows
    row_width = input_width + bias_count
    active_coordinates = rows * row_width
    total_coordinates = output_width * row_width
    return {
        "rows": rows,
        "active_coordinates": active_coordinates,
        "total_coordinates": total_coordinates,
        "dormant_coordinates": total_coordinates - active_coordinates,
    }


def _body_complete_forward_and_loss(state: dict[str, Any]) -> None:
    """Execute stable cross-entropy from setup-owned logits and targets."""

    torch = _torch_cuda()
    torch.matmul(state["x"], state["w"], out=state["logits"])
    logits = state["logits"]
    if state["bias_vector"] is not None:
        logits.add_(state["bias_vector"])
    torch.amax(logits, dim=1, keepdim=True, out=state["row_max"])
    torch.sub(logits, state["row_max"], out=state["shifted"])
    torch.exp(state["shifted"], out=state["exponentials"])
    torch.sum(state["exponentials"], dim=1, out=state["denominator"])
    torch.log(state["denominator"], out=state["logsumexp"])
    state["logsumexp"].add_(state["row_max"].view(-1))
    torch.gather(logits, 1, state["targets"].view(-1, 1), out=state["target_logits"])
    torch.sub(state["logsumexp"], state["target_logits"].view(-1), out=state["loss_rows"])
    state["loss"].copy_(state["loss_rows"].mean())
    torch.div(state["exponentials"], state["denominator"].view(-1, 1), out=state["logit_gradient"])
    state["logit_gradient"].scatter_add_(1, state["targets"].view(-1, 1), state["negative_one"])
    state["logit_gradient"].mul_(1.0 / state["x"].shape[0])
    state["outputs"].append(logits)
    state["outputs"].append(state["loss"])
    state["outputs"].append(state["logit_gradient"])


def _body_complete_torch_selected_linear(state: dict[str, Any]) -> None:
    """Execute bounded selected Linear gradient arithmetic through torch."""

    torch = _torch_cuda()
    selected = state["selected_linear"]
    rows = int(selected["active_rows"])
    x = selected["x"]
    grad = selected["grad"][:, :rows]
    values = grad.transpose(0, 1).matmul(x)
    if selected["bias"]:
        values = torch.cat((values.reshape(-1), grad.sum(dim=0)))
    else:
        values = values.reshape(-1)
    selected["values_out"].index_copy_(
        0,
        selected["active_indices"].narrow(0, 0, values.numel()),
        values.reshape(-1),
    )
    torch.index_select(
        selected["values_out"],
        0,
        selected["active_indices"].narrow(0, 0, values.numel()),
        out=selected["compact_values_out"],
    )
    selected["outputs"].append(selected["compact_values_out"])


def _body_complete_linear_step(state: dict[str, Any]) -> None:
    """Execute a bounded complete Linear step body on CUDA."""

    _body_complete_forward_and_loss(state)
    if state["implementation"] == "torch":
        _body_complete_torch_selected_linear(state)
    elif state["implementation"] in {"native", "cat"}:
        _body_selected_linear_rows(state["selected_linear"])
    else:
        raise FlopValidationError(
            f"unsupported complete-step implementation: {state['implementation']!r}"
        )
    _body_exact_unscale_and_packing(state["exact_update"])
    if state["estimator"] == "lowrank_diagonal":
        _body_lre_query(state["lre_query"])
    elif state["estimator"] != "zero":
        raise FlopValidationError(f"unsupported complete-step estimator: {state['estimator']!r}")
    _body_optimiser(state["optimiser"])
    if state["estimator"] == "lowrank_diagonal":
        _body_lre_observe(state["lre_observe"])
    latch = state.get("complete_step_connected_latch")
    scratch = state.get("complete_step_status_scratch")
    if latch is not None and scratch is not None:
        latch.fill_(True)
        torch = _torch_cuda()
        for _owner, status in _iter_fatal_statuses(state):
            torch.eq(status, 0, out=scratch)
            torch.logical_and(latch, scratch, out=latch)
    if "_case_name" not in state:
        _append_complete_step_output(state, 0)


def _append_complete_step_output(state: dict[str, Any], start: int) -> None:
    """Append one checksum tensor that consumes all complete-step outputs."""

    torch = _torch_cuda()
    total = torch.zeros((), device="cuda")
    for output in state["outputs"][start:]:
        total = total + output.float().sum()
    for key in ("selected_linear", "exact_update", "optimiser", "lre_query", "lre_observe"):
        component = state.get(key)
        if isinstance(component, Mapping) and component.get("outputs"):
            total = total + component["outputs"][-1].float().sum()
    state["outputs"].append(total)


def _registered_operations_for_case(name: str, dimensions: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the registered operations required by one bounded case."""

    if name == "selected_linear_rows":
        return ("linear_selected_backward_values",)
    if name == "selected_convolution_channels":
        return ("conv2d_selected_output_channel_backward_values",)
    if name == "selected_attention_heads":
        return ("attention_head_backward_values_out",)
    if name == "selected_ffn_blocks":
        return ("ffn_block_backward_values_out",)
    if name == "selected_moe_experts":
        return ("moe_active_expert_backward_values_from_state_out",)
    if name == "lre_query":
        return ("lowrank_posterior_compact_values_out",)
    if name == "lre_observe":
        return ("lowrank_observe_active_compact_out",)
    if name == "optimiser_updates":
        return _update_operations(str(dimensions["update_rule"]))
    if name == "exact_unscale_and_packing":
        return ("prepare_exact_output_out",)
    if name == "clipping_decay":
        return (
            "logical_stream_clip_begin_out",
            "logical_segment_clip_sumsq_out",
            "logical_stream_clip_finalize_out",
        )
    if name == "complete_step":
        operations: list[str] = []
        if str(dimensions["implementation"]) in {"native", "cat"}:
            operations.append("linear_selected_backward_values")
        if str(dimensions["estimator"]) == "lowrank_diagonal":
            operations.append("lowrank_posterior_compact_values_out")
        operations.extend(_update_operations(str(dimensions["update_rule"])))
        if str(dimensions["estimator"]) == "lowrank_diagonal":
            operations.append("lowrank_observe_active_compact_out")
        return tuple(dict.fromkeys(operations))
    raise FlopValidationError(f"unsupported FLOP validation case: {name}")


def _count(value: int, torch: Any) -> Any:
    """Return one CUDA int64 scalar count."""

    return torch.tensor(value, device="cuda", dtype=torch.int64)


def _capacity_indices(count: int, capacity: int, torch: Any, *, offset: int = 0) -> Any:
    """Return capacity-sized index tensor with a valid prefix."""

    values = torch.zeros(capacity, device="cuda", dtype=torch.int64)
    if count > 0:
        values[:count] = torch.arange(offset, offset + count, device="cuda", dtype=torch.int64)
    return values


def _lowrank_query_workspace(
    dimension: int,
    rank: int,
    *,
    request_mean: bool = True,
    request_variance: bool = True,
) -> tuple[int, int]:
    """Return low-rank query workspace byte counts."""

    from cat.kernels.build import query_workspace_sizes

    plan = query_workspace_sizes(
        "lowrank_posterior_compact_values_out",
        d=dimension,
        r_max=rank,
        device="cuda",
        write_mean=request_mean,
        write_conditional_variance=request_variance,
        write_unconditional_variance=False,
        write_conditional_trace=False,
        write_unconditional_trace=False,
        write_rb_gain=False,
    )
    return int(plan["algorithm_workspace_bytes"]), int(plan["solver_workspace_bytes"])


def _lowrank_observe_workspace(dimension: int, rank: int) -> tuple[int, int]:
    """Return low-rank observe workspace byte counts."""

    from cat.kernels.build import query_workspace_sizes

    plan = query_workspace_sizes(
        "lowrank_observe_active_compact_out",
        d=dimension,
        r_max=rank,
        device="cuda",
    )
    return int(plan["algorithm_workspace_bytes"]), int(plan["solver_workspace_bytes"])


def _update_operations(update_rule: str) -> tuple[str, ...]:
    """Return registered update operations for one closed update rule."""

    if update_rule == "sgd":
        return ("compact_indexed_sgd_update_trusted_",)
    if update_rule == "momentum":
        return ("compact_indexed_momentum_update_trusted_",)
    if update_rule == "adamw":
        return ("compact_indexed_adamw_update_trusted_",)
    if update_rule == "conditional_adam":
        return (
            "compact_indexed_adamw_update_trusted_",
            "compact_indexed_adamw_update_with_second_moment_trusted_",
        )
    raise FlopValidationError(f"unsupported optimiser update rule: {update_rule}")


def _load_registered_operations(name: str, dimensions: Mapping[str, Any]) -> list[dict[str, str]]:
    """Load CAT native extension and return loaded binary identity."""

    required = _registered_operations_for_case(name, dimensions)
    if not required:
        return []
    try:
        from cat.kernels.build import ensure_lowrank_extension_loaded
        from cat.kernels.loader import inspect_extension_identity
        from cat.kernels.registration import require_registered_ops

        binary = ensure_lowrank_extension_loaded()
        identity = inspect_extension_identity(binary)
        require_registered_ops(required)
    except Exception as exc:
        raise FlopValidationError(
            "FLOP validation requires registered CAT operations: "
            + ", ".join(f"torch.ops.CAT.{op}" for op in required)
            + f"; setup failed with {type(exc).__name__}: {exc}"
        ) from exc
    return [{"binary_path": str(identity.binary_path), "sha256": identity.binary_sha256}]


def _consume_checksum(name: str, dimensions: Mapping[str, Any], state: Mapping[str, Any]) -> str:
    """Hash every captured tensor, preserving its full type and shape."""

    groups = state.get("repetition_output_groups")
    if not isinstance(groups, Mapping):
        raise FlopValidationError("CUDA operation body produced no persistent output slots")
    expected_counts = state.get("repetition_expected_output_counts", {})
    digest = hashlib.sha256()
    digest.update(json.dumps({"case": name, "dimensions": dict(dimensions)}, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    global_slot = 0
    records = []
    for group_name, _group in _output_groups(state):
        slots = groups.get(group_name)
        if not isinstance(slots, list) or len(slots) != expected_counts.get(group_name, -1):
            raise FlopValidationError(f"FLOP validation output slot inventory changed for {group_name}")
        for repetition, slot in enumerate(groups.get(group_name, ())):
            for tensor_index in range(int(slot.shape[0])):
                tensor = slot[tensor_index].detach().cpu().contiguous()
                metadata = {
                    "group": group_name,
                    "repetition": repetition,
                    "global_slot": global_slot,
                    "tensor_ordinal": tensor_index,
                    "dtype": str(tensor.dtype),
                    "rank": tensor.ndim,
                    "shape": tuple(int(item) for item in tensor.shape),
                }
                digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                digest.update(tensor.numpy().tobytes())
                records.append(metadata)
                global_slot += 1
    if not records:
        raise FlopValidationError("FLOP validation emitted no output slots")
    state["checksum_records"] = records
    return digest.hexdigest()


def _complete_step_checksum_tensor(state: Mapping[str, Any]) -> Any:
    """Return one after-capture tensor that consumes complete-step outputs."""

    torch = _torch_cuda()
    total = torch.zeros((), device="cuda")
    for output in state.get("outputs", []):
        total = total + output.float().sum()
    for key in ("selected_linear", "exact_update", "optimiser", "lre_query", "lre_observe"):
        component = state.get(key)
        if isinstance(component, Mapping) and component.get("outputs"):
            total = total + component["outputs"][-1].float().sum()
    return total


def _input_checksum(name: str, dimensions: Mapping[str, Any], state: Mapping[str, Any]) -> str:
    """Return a stable checksum of deterministic CUDA inputs.

    Args:
        name: Closed FLOP validation case name.
        dimensions: Validated case dimension mapping.
        state: CUDA state produced for the case body.

    Returns:
        Lowercase SHA-256 digest.

    Assumptions:
        ``outputs`` and ``loaded_extensions`` are evidence side channels.

    Operations:
        Hashes dimensions, scalar controls, and tensor bytes before capture.

    Use case:
        Prove profiled and unprofiled runs used the same deterministic input.
    """

    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {"case": name, "dimensions": dict(dimensions)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    non_input_state = {
        "evidence_scalar_scratch",
        "expected_zero",
        "fatal_passed",
        "fatal_reduction_scratch",
        "fatal_status_scratch",
        "finite_mask",
        "numerical_check_latch",
        "numerical_inf",
        "numerical_max_abs",
        "numerical_passed",
        "numerical_status_scratch",
        "tolerance_mask",
        "trajectory_latch",
        "trajectory_passed",
    }
    for key in sorted(state):
        if key in {"outputs", "loaded_extensions"} | non_input_state or key.endswith("_out"):
            continue
        digest.update(key.encode("utf-8"))
        digest.update(_checksum_value(state[key]))
    return digest.hexdigest()


def _checksum_value(value: Any) -> bytes:
    """Return stable bytes for one checksum input value."""

    if isinstance(value, float) and not math.isfinite(value):
        raise FlopValidationError("checksum input float must be finite")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if isinstance(value, (list, tuple)):
        payload = [_checksum_value(item).hex() for item in value]
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise FlopValidationError("checksum mapping keys must be strings")
        payload = {key: _checksum_value(item).hex() for key, item in sorted(value.items())}
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach().cpu().contiguous()
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(tensor.isfinite().all().item()):
            raise FlopValidationError("checksum tensor values must be finite")
        payload = {
            "dtype": str(tensor.dtype),
            "shape": tuple(int(item) for item in tensor.shape),
            "values": tensor.numpy().tobytes().hex(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raise FlopValidationError(f"unsupported checksum input value: {type(value).__name__}")


def _torch_cuda() -> Any:
    """Import torch and require one CUDA device."""

    try:
        import torch
    except ImportError as exc:
        raise FlopValidationError("FLOP validation requires torch with CUDA") from exc
    if not torch.cuda.is_available():
        raise FlopValidationError("FLOP validation requires CUDA; CPU fallback is unsupported")
    return torch


def _cuda_synchronize() -> None:
    """Synchronise at validation boundaries only."""

    _torch_cuda().cuda.current_stream().synchronize()


def _range_push(name: str) -> None:
    """Open the profiler capture range."""

    torch = _torch_cuda()
    if not hasattr(torch.cuda, "nvtx"):
        raise FlopValidationError("CUDA NVTX support is required for FLOP validation")
    torch.cuda.nvtx.range_push(name)


def _range_pop() -> None:
    """Close the profiler capture range."""

    _torch_cuda().cuda.nvtx.range_pop()


def _flops_for_case(name: str, dimensions: Mapping[str, Any]) -> tuple[int, str]:
    """Dispatch one closed case name to its direct formula."""

    if name == "selected_linear_rows":
        return (
            flops.selected_linear_row_gradient_flops(
                batch=int(dimensions["batch"]),
                input_width=int(dimensions["input_width"]),
                active_rows=int(dimensions["active_rows"]),
                bias=bool(dimensions["bias"]),
            ),
            "custom",
        )
    if name == "selected_convolution_channels":
        out_height, out_width = _convolution_output_geometry(dimensions)
        return (
            flops.conv2d_selected_output_channel_gradient_flops(
                batch=int(dimensions["batch"]),
                input_channels=int(dimensions["input_channels"]),
                height=out_height,
                width=out_width,
                kernel_height=int(dimensions["kernel_height"]),
                kernel_width=int(dimensions["kernel_width"]),
                active_channels=int(dimensions["active_channels"]),
                bias=bool(dimensions["bias"]),
            ),
            "custom",
        )
    if name == "selected_attention_heads":
        return (
            flops.attention_flops(
                batch=int(dimensions["batch"]),
                query_length=int(dimensions["query_length"]),
                key_length=int(dimensions["key_length"]),
                heads=int(dimensions["active_heads"]),
                head_width=int(dimensions["head_width"]),
            ),
            "custom",
        )
    if name == "selected_ffn_blocks":
        return (
            flops.selected_graph_value_gradient_flops(
                samples=int(dimensions["batch"]) * int(dimensions["sequence_length"]),
                in_features=int(dimensions["hidden"]),
                active_rows=int(dimensions["active_width"]),
            ),
            "custom",
        )
    if name == "selected_moe_experts":
        expert_counts, combine_counts = _selected_moe_route_facts(dimensions)
        return (
            flops.moe_expert_flops(
                expert_token_counts=expert_counts,
                combine_contribution_counts=combine_counts,
                hidden=int(dimensions["hidden"]),
                expert_hidden=int(dimensions["expert_hidden"]),
            ),
            "vendor",
        )
    if name == "lre_query":
        active = int(dimensions["active"])
        dormant = int(dimensions["dimension"]) - active
        rank = int(dimensions["rank"])
        request_mean = bool(dimensions["request_mean"])
        request_variance = bool(dimensions["request_variance"])
        query_flops = flops.lowrank_conditional_query_flops(
            active=active,
            dormant=dormant,
            rank=rank,
            request_mean=request_mean,
            request_conditional_variance=request_variance,
        )
        return (query_flops, "solver")
    if name == "lre_observe":
        return (
            flops.lowrank_observation_projection_flops(
                active=int(dimensions["active"]),
                dimension=int(dimensions["dimension"]),
                rank=int(dimensions["rank"]),
            ),
            "solver",
        )
    if name == "optimiser_updates":
        update_rule = str(dimensions["update_rule"])
        split = flops.optimiser_section_flops(
            active_coordinates=int(dimensions["count"]),
            dormant_coordinates=0,
            dormant_semantics="none",
            update_rule=update_rule,  # type: ignore[arg-type]
            adam_group_count=1 if update_rule in {"adamw", "conditional_adam"} else 0,
        )
        return (
            sum(split.values()),
            "custom",
        )
    if name == "exact_unscale_and_packing":
        return (
            flops.exact_unscale_and_packing_flops(
                count=int(dimensions["count"]),
            ),
            "custom",
        )
    if name == "clipping_decay":
        return (
            flops.clipping_decay_flops(
                count=int(dimensions["count"]),
                clipped=bool(dimensions["clipped"]),
                decay=bool(dimensions["decay"]),
            ),
            "custom",
        )
    if name == "complete_step":
        result = flops.complete_linear_step_flops(
            batch=int(dimensions["batch"]),
            input_width=int(dimensions["input_width"]),
            output_width=int(dimensions["output_width"]),
            active_rows=int(dimensions["active_rows"]),
            estimator=str(dimensions["estimator"]),  # type: ignore[arg-type]
            dense=bool(dimensions["dense"]),
            bias=bool(dimensions["bias"]),
            update_rule=str(dimensions["update_rule"]),  # type: ignore[arg-type]
            lowrank_rank=int(
                dimensions.get(
                    "rank",
                    16 if str(dimensions["estimator"]) == "lowrank_diagonal" else 0,
            )
        ),
        )
        return (result.step_flops, "custom")
    raise FlopValidationError(f"unsupported FLOP validation case: {name}")


def _operation_section(name: str) -> str:
    """Return the canonical owner section for one validation case operation."""

    if name in {
        "selected_linear_rows",
        "selected_convolution_channels",
        "selected_attention_heads",
        "selected_ffn_blocks",
        "selected_moe_experts",
    }:
        return "exact_values"
    elif name == "lre_query":
        return "estimate_dormant"
    elif name == "lre_observe":
        return "observe_active"
    elif name == "optimiser_updates":
        return "apply_update"
    elif name == "clipping_decay":
        return "optimizer_state"
    elif name == "exact_unscale_and_packing":
        return "prepare_exact_values"
    raise FlopValidationError(f"unsupported FLOP validation case: {name}")


def _result_flop_breakdown(
    name: str,
    dimensions: Mapping[str, Any],
    per_invocation: int,
) -> tuple[dict[str, int], dict[str, str], dict[str, int], int]:
    """Return operation, owner, section, and step totals for one case result."""

    if name != "complete_step":
        result = flops.build_step_flops(
            operation_flops={name: per_invocation},
            operation_sections={name: _operation_section(name)},
            physical_norm_flops=0,
        )
        section_flops = {
            section: value
            for section, value in result.section_flops.items()
            if value > 0
        }
        return dict(result.operation_flops), dict(result.operation_sections), section_flops, result.step_flops
    result = flops.complete_linear_step_flops(
        batch=int(dimensions["batch"]),
        input_width=int(dimensions["input_width"]),
        output_width=int(dimensions["output_width"]),
        active_rows=int(dimensions["active_rows"]),
        estimator=str(dimensions["estimator"]),  # type: ignore[arg-type]
        dense=bool(dimensions["dense"]),
        bias=bool(dimensions["bias"]),
        update_rule=str(dimensions["update_rule"]),  # type: ignore[arg-type]
        lowrank_rank=int(
            dimensions.get(
                "rank",
                16 if str(dimensions["estimator"]) == "lowrank_diagonal" else 0,
        )
    ),
    )
    return (
        dict(result.operation_flops),
        dict(result.operation_sections),
        dict(result.section_flops),
        result.step_flops,
    )
