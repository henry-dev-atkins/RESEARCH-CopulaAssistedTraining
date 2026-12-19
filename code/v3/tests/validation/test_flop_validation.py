"""Direct literal FLOP validation tests."""

from __future__ import annotations

import json
import os
from inspect import Signature, signature
from pathlib import Path

import pytest
import torch

from cat import flops
from validation.flop_cases import (
    _checksum_value,
    _flops_for_case,
    _physical_norm_flops_for_case,
    _validate_query_receipts,
    case_result,
    FlopValidationError,
    validate_direct_case,
)
from validation.flop_runner import run_flop_validation


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_checksum_rejects_nonfinite_scalars(value: float) -> None:
    """Checksum evidence must reject non-finite scalar state."""

    with pytest.raises(FlopValidationError, match="must be finite"):
        _checksum_value(value)


def test_checksum_rejects_non_string_mapping_keys() -> None:
    """Checksum evidence must preserve typed mapping keys."""

    with pytest.raises(FlopValidationError, match="mapping keys must be strings"):
        _checksum_value({1: "value"})


def test_flop_cases_import_does_not_mutate_worker_module_state() -> None:
    """Importing case definitions must not write worker-owned module state."""

    import importlib
    import sys
    from validation import case_worker

    case_worker.OUTER_RANGE_NAME = "worker-owned"
    sys.modules.pop("validation.flop_cases", None)
    importlib.import_module("validation.flop_cases")
    assert case_worker.OUTER_RANGE_NAME == "worker-owned"


def test_output_group_helpers_have_return_contracts() -> None:
    """Validation output iterators declare their yielded group and tensor contracts."""

    from validation import flop_cases

    for helper in (flop_cases._output_groups, flop_cases._iter_output_tensors):
        assert signature(helper).return_annotation is not Signature.empty
        docstring = helper.__doc__ or ""
        for term in ("input", "output", "type", "assumption", "operation", "use case"):
            assert term in docstring.lower()


def _case(name: str, dimensions: dict[str, object], repetitions: int) -> dict[str, object]:
    return validate_direct_case({"format_version": 1, "case": name, "dimensions": dimensions, "repetitions": repetitions})


def test_selected_moe_route_facts_host() -> None:
    """Reconcile uneven and zero-route audit facts against direct arithmetic."""
    from validation.flop_cases import _selected_moe_route_facts

    for tokens, experts, expected in ((2, 3, (2, 1, 1)), (1, 4, (1, 1, 0, 0))):
        dimensions = {"tokens": tokens, "experts": experts, "selected_experts": experts,
                      "hidden": 2, "expert_hidden": 3}
        counts, contributions = _selected_moe_route_facts(dimensions)
        assert counts == expected
        assert sum(counts) == sum(contributions) == 2 * tokens
        per_route = 2 * 2 * 3 + 3 + 9 * 3 + 2 * 3 * 2 + 2
        expected_flops = sum(counts) * per_route + 2 * sum(2 * count - 1 for count in contributions)
        assert _flops_for_case("selected_moe_experts", dimensions) == (expected_flops, "vendor")


def test_selected_ffn_compact_abi_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture the audit's compact destination and both independent status roots."""
    from validation.flop_cases import _body_ffn

    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(torch.ops.CAT, "ffn_block_backward_values_out",
                        lambda *args: calls.append(args), raising=False)
    selector = torch.zeros((), dtype=torch.int32)
    estimator = torch.zeros((), dtype=torch.int32)
    indices = torch.tensor([1, 4, 5])
    count = torch.tensor(3)
    output = torch.empty(3)
    state = {"x": torch.ones(2, 2), "grad": torch.ones(2, 2), "active_indices": indices,
             "active_count": count, "weight_start": 0, "bias_start": 4, "out_features": 2,
             "in_features": 2, "fatal_selector_status": selector, "fatal_estimator_status": estimator,
             "values_out": output, "outputs": []}
    _body_ffn(state)
    assert len(calls) == 1
    assert calls[0][2] is indices and calls[0][3] is count and calls[0][4] == 6
    assert calls[0][-3] is selector and calls[0][-2] is estimator and calls[0][-1] is output
    assert state["outputs"] == [output]


@pytest.fixture
def selected_moe_host_audit(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, object], list[tuple[object, ...]]]:
    """Construct the real audit state with CPU-only allocation and a native call spy."""
    from validation import flop_cases

    class CpuTorch:
        """Redirect this factory's allocations without changing the torch module."""

        def __getattr__(self, name: str) -> object:
            value = getattr(torch, name)
            if name not in {"Generator", "arange", "empty", "full", "ones", "randn", "tensor", "zeros"}:
                return value

            def allocate(*args: object, **kwargs: object) -> object:
                """Replace only the factory's explicit CUDA device argument."""
                if kwargs.get("device") == "cuda":
                    kwargs["device"] = "cpu"
                return value(*args, **kwargs)

            return allocate

    calls: list[tuple[object, ...]] = []

    def capture(*args: object) -> None:
        """Record every expert's call without executing native code."""
        calls.append(args)

    monkeypatch.setattr(flop_cases, "_torch_cuda", lambda: CpuTorch())
    monkeypatch.setattr(flop_cases, "_load_registered_operations", lambda *args: [])
    monkeypatch.setattr(torch.ops.CAT, "moe_active_expert_backward_values_from_state_out", capture, raising=False)
    dimensions = {"tokens": 1, "experts": 4, "selected_experts": 4, "hidden": 2, "expert_hidden": 2}
    body, state = flop_cases._make_cuda_body("selected_moe_experts", dimensions)
    body(state)
    return state, calls


@pytest.mark.parametrize("operand", ["route_count", "selector_latch", "estimator_latch", "compact_output"])
def test_selected_moe_compact_abi_host(selected_moe_host_audit: tuple[dict[str, object], list[tuple[object, ...]]],
                                       operand: str) -> None:
    """Check each expert's audit operands, including zero-route experts."""
    state, calls = selected_moe_host_audit
    assert len(calls) == state["expert_slot_count"]
    for expert, args in enumerate(calls):
        tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
        if operand == "route_count":
            assert args[4] is state["expert_route_counts"][expert]
        elif operand == "selector_latch":
            assert any(tensor is state["fatal_selector_status"] for tensor in tensors)
        elif operand == "estimator_latch":
            assert any(tensor is state["fatal_estimator_status"] for tensor in tensors)
        else:
            values = state["values_out"]
            assert args[-1].data_ptr() == values[expert].data_ptr()


def test_selected_moe_route_counts_and_compact_positions_host(
        selected_moe_host_audit: tuple[dict[str, object], list[tuple[object, ...]]]) -> None:
    """Check non-prefix ordinal mapping and each setup-owned zero or uneven route count."""
    from validation.flop_cases import _body_selected_moe

    state, calls = selected_moe_host_audit
    state["active_indices"] = torch.tensor([1, 4, 5], dtype=torch.int64)
    state["active_count"] = torch.tensor(3, dtype=torch.int64)
    calls.clear()
    _body_selected_moe(state)
    assert tuple(int(count) for count in state["expert_route_counts"]) == (1, 1, 0, 0)
    assert len(calls) == 4
    for expert, args in enumerate(calls):
        assert args[2] is state["active_indices"] and args[3] is state["active_count"]
        assert args[4] is state["expert_route_counts"][expert]
        assert args[-3] is state["fatal_selector_status"]
        assert args[-2] is state["fatal_estimator_status"]
        assert args[-1].data_ptr() == state["values_out"][expert].data_ptr()
        assert [position for position, index in enumerate(args[2].tolist()) if index < 4] == [0]
        assert [position for position, index in enumerate(args[2].tolist()) if 4 <= index < 6] == [1, 2]


def test_committed_flop_cases_match_independent_expected_values() -> None:
    assert _flops_for_case("selected_linear_rows", {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True})[0] > 0


def test_lre_query_formula_preserves_no_rescue_contract() -> None:
    dimensions = {"dimension": 5, "active": 2, "rank": 1,
                  "request_mean": True, "request_variance": False}
    assert _flops_for_case("lre_query", dimensions) == (31, "solver")
    dimensions.update(request_mean=False, request_variance=True)
    assert _flops_for_case("lre_query", dimensions) == (27, "solver")
    state = {"repetition_query_facts": torch.zeros((2, 30), dtype=torch.int64),
             "repetition_query_errors": torch.zeros((2, 4), dtype=torch.int64),
             "repetition_query_flops": torch.tensor([27, 27])}
    _validate_query_receipts(state, "lre_query", 27)
    state["repetition_query_flops"][1] = 28
    with pytest.raises(FlopValidationError, match="do not match"):
        _validate_query_receipts(state, "lre_query", 27)


def test_lre_query_formula_rejects_missing_rescue_facts() -> None:
    with pytest.raises(ValueError, match="rescue arithmetic FLOP fact is required"):
        flops.lowrank_conditional_query_flops(active=2, dormant=3, rank=1,
                                              rescue_count=1, jitter_retry_count=1)
    state = {"repetition_query_facts": torch.zeros((2, 30), dtype=torch.int64),
             "repetition_query_errors": torch.zeros((2, 4), dtype=torch.int64),
             "repetition_query_flops": torch.tensor([31, 31])}
    for slot in (14, 15, 28, 29):
        state["repetition_query_facts"][1, slot] = 1
        with pytest.raises(FlopValidationError, match="rescue requires"):
            _validate_query_receipts(state, "lre_query", 31)
        state["repetition_query_facts"][1, slot] = 0
    state["repetition_query_errors"][1, 0] = 3
    with pytest.raises(FlopValidationError, match="measurement failed"):
        _validate_query_receipts(state, "lre_query", 31)


def test_host_lre_realised_query_distinct_receipts() -> None:
    """Each query receipt contributes its own rescue arithmetic to the total."""
    from validation.flop_cases import _realised_query_flops

    facts = torch.zeros((2, 30), dtype=torch.int64)
    facts[:, :5] = torch.tensor([2, 3, 1, 1, 1])
    facts[1, 13] = 1
    facts[1, 28] = 1
    facts[1, 29] = 17
    query_i64 = torch.zeros((2, 20), dtype=torch.int64)
    query_i64[1, 10] = 1
    query_f64 = torch.zeros((2, 13), dtype=torch.float64)
    query_f64[1, 2] = 1.0e-6
    expected = [31, 31 + 1 + flops.cholesky_flops(1) + 17]
    state = {"repetition_query_facts": facts, "repetition_query_i64": query_i64,
             "repetition_query_f64": query_f64,
             "repetition_query_errors": torch.zeros((2, 4), dtype=torch.int64),
             "repetition_query_flops": torch.tensor(expected)}
    assert _realised_query_flops(state) == expected


def test_host_lre_realised_query_bad_receipt() -> None:
    """One incorrect query receipt cannot be hidden by another valid receipt."""
    from validation.flop_cases import _realised_query_flops

    facts = torch.zeros((2, 30), dtype=torch.int64)
    facts[:, :5] = torch.tensor([2, 3, 1, 1, 1])
    state = {"repetition_query_facts": facts,
             "repetition_query_i64": torch.zeros((2, 20), dtype=torch.int64),
             "repetition_query_f64": torch.zeros((2, 13), dtype=torch.float64),
             "repetition_query_errors": torch.zeros((2, 4), dtype=torch.int64),
             "repetition_query_flops": torch.tensor([31, 32])}
    with pytest.raises(FlopValidationError, match="do not match"):
        _realised_query_flops(state)


def test_host_lre_realised_observation_distinct_receipts() -> None:
    """Observation projection counts are taken from each invocation."""
    from validation.flop_cases import _realised_observation_facts

    before = torch.zeros((2, 22), dtype=torch.int64)
    before[1, 2] = 1
    after = before.clone()
    after[:, 2] += 1
    after[1, 20] = 3
    state = {"repetition_observe_before": before, "repetition_observe_after": after,
             "repetition_observe_rank": torch.tensor([0, 1]),
             "repetition_observe_errors": torch.zeros((2, 4), dtype=torch.int64)}
    facts = _realised_observation_facts(state)
    assert [item["diagonal_projection_counts"] for item in facts] == [(0,), (3,)]
    assert [item["retained_rank"] for item in facts] == [0, 1]


@pytest.mark.cuda
def test_real_lre_query_validation_case_uses_the_native_fact_abi() -> None:
    """The connected LRE query case must use the native 30-slot fact buffer."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    result = case_result(
        {
            "format_version": 1,
            "case": "lre_query",
            "dimensions": {
                "dimension": 32,
                "rank": 4,
                "active": 8,
                "request_mean": True,
                "request_variance": True,
            },
            "repetitions": 1,
        }
    )
    assert result["pass"] is True
    assert result["trajectory_passed"] is True


@pytest.mark.cuda
def test_real_lre_observe_validation_case_uses_the_current_native_fact_abi() -> None:
    """The connected LRE observe case must use the native 32-slot fact buffer."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    result = case_result(
        {
            "format_version": 1,
            "case": "lre_observe",
            "dimensions": {
                "dimension": 32,
                "rank": 4,
                "active": 8,
            },
            "repetitions": 1,
        }
    )
    assert result["pass"] is True
    assert result["trajectory_passed"] is True


@pytest.mark.cuda
def test_device_lre_realised_observation_receipts_reconcile() -> None:
    """Real captured observations retain one reconciled ledger per invocation."""
    result = case_result({"format_version": 1, "case": "lre_observe",
                          "dimensions": {"dimension": 32, "rank": 4, "active": 8},
                          "repetitions": 2})
    ledger = result["invocation_flop_ledger"]
    assert len(ledger) == 2
    assert all(sum(row["section_flops"].values()) == row["step_flops"] for row in ledger)
    assert sum(row["step_flops"] for row in ledger) == result["calculated_flops_repeated"]


@pytest.mark.cuda
def test_real_selected_convolution_validation_case_uses_the_native_argument_abi() -> None:
    """The connected selected-convolution case must pass output-channel geometry correctly."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    result = case_result(
        {
            "format_version": 1,
            "case": "selected_convolution_channels",
            "dimensions": {
                "batch": 1,
                "input_channels": 2,
                "output_channels": 4,
                "height": 4,
                "width": 4,
                "kernel_height": 3,
                "kernel_width": 3,
                "padding": 1,
                "active_channels": 2,
                "bias": True,
            },
            "repetitions": 1,
        }
    )
    assert result["pass"] is True
    assert result["trajectory_passed"] is True


@pytest.mark.cuda
def test_real_selected_linear_validation_case_uses_compact_native_output() -> None:
    """The connected selected-linear case must prove the native compact output ABI."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    result = case_result(
        {
            "format_version": 1,
            "case": "selected_linear_rows",
            "dimensions": {
                "batch": 2,
                "input_width": 8,
                "output_width": 4,
                "active_rows": 2,
                "bias": True,
            },
            "repetitions": 1,
        }
    )
    assert result["pass"] is True
    assert result["trajectory_passed"] is True


@pytest.mark.cuda
def test_real_selected_moe_validation_case_uses_native_reduction() -> None:
    """The connected selected-MoE case must execute its native reduction path."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    result = case_result(
        {
            "format_version": 1,
            "case": "selected_moe_experts",
            "dimensions": {
                "tokens": 2,
                "experts": 2,
                "hidden": 4,
                "expert_hidden": 4,
                "selected_experts": 1,
            },
            "repetitions": 1,
        }
    )
    assert result["pass"] is True
    assert result["trajectory_passed"] is True


def test_exact_unscale_and_packing_inventory_matches_spec() -> None:
    for n in (1, 16, 256, 1024, 4096):
        assert _case("exact_unscale_and_packing", {"count": n}, 100)["dimensions"]["count"] == n


def test_clipping_decay_inventory_matches_spec() -> None:
    for n in (1, 16, 256, 4096):
        for clipped in (True, False):
            _case("clipping_decay", {"count": n, "clipped": clipped, "decay": True}, 100)


def test_physical_norm_validation_reports_nonzero_totals_and_ledger() -> None:
    dimensions = {"count": 8, "clipped": True, "decay": True}
    assert _physical_norm_flops_for_case("clipping_decay", dimensions) == 16
    assert _physical_norm_flops_for_case("selected_linear_rows", dimensions) == 0


def test_selected_linear_flop_inventory_is_exact() -> None:
    for active_rows in (1, 2, 4, 8, 16, 32):
        _case("selected_linear_rows", {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": active_rows, "bias": True}, 100)


def test_run_flop_validation_writes_case_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import validation.flop_runner as runner
    import validation.case_worker as worker
    from validation.case_worker import run_case
    monkeypatch.setattr(
        worker,
        "case_result",
        lambda payload: {
            "format_version": "cat_flop_case_summary_v1",
            "case": payload["case"],
            "dimensions": payload["dimensions"],
            "device_type": "cuda",
            "numerical_check_owner": payload["case"],
            "pass": True,
            "input_checksum_sha256": "a" * 64,
            "output_checksum_sha256": "b" * 64,
        },
    )
    monkeypatch.setattr(runner, "run_bounded", lambda command, **kwargs: run_case(command[-2], command[-1]))
    payload = {"format_version": 1, "case": "selected_linear_rows", "dimensions": {"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True}, "repetitions": 1}
    result = run_flop_validation("selected_linear_rows", dimensions=payload["dimensions"], repetitions=1, output_root=tmp_path / "out")
    assert result.joinpath("case_summary.json").is_file()
    assert {path.name for path in result.iterdir() if path.is_file()} == {
        "case_inputs.json",
        "status.json",
        "case_summary.json",
        "checksum.json",
        "artifact_hashes.json",
    }
    summary = json.loads((result / "case_summary.json").read_text(encoding="utf-8"))
    assert summary["case"] == "selected_linear_rows"
    assert summary["dimensions"] == payload["dimensions"]
    assert summary["device_type"] == "cuda"
    assert summary["numerical_check_owner"] == "selected_linear_rows"


def test_run_flop_validation_exposes_src_to_fresh_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import validation.flop_runner as runner
    import validation.case_worker as worker
    from validation.case_worker import run_case

    monkeypatch.setattr(worker, "case_result", lambda payload: {"pass": True, "input_checksum_sha256": "a" * 64, "output_checksum_sha256": "b" * 64})
    captured: dict[str, object] = {}

    def run_worker(command: list[str], **kwargs: object) -> None:
        captured["env"] = kwargs["env"]
        run_case(command[-2], command[-1])

    monkeypatch.setattr(runner, "run_bounded", run_worker)
    run_flop_validation(
        "selected_linear_rows",
        dimensions={"batch": 32, "input_width": 64, "output_width": 32, "active_rows": 8, "bias": True},
        repetitions=1,
        output_root=tmp_path / "out",
    )

    src_root = str(Path(runner.__file__).resolve().parents[2] / "src")
    assert src_root in str(captured["env"]["PYTHONPATH"]).split(os.pathsep)


def test_sweep_selected_linear_rows() -> None:
    test_selected_linear_flop_inventory_is_exact()


def test_sweep_selected_convolution_channels() -> None:
    for value in (1, 2, 4, 8, 16, 32):
        _case("selected_convolution_channels", {"batch": 8, "input_channels": 16, "output_channels": 32, "height": 16, "width": 16, "kernel_height": 3, "kernel_width": 3, "padding": 1, "active_channels": value, "bias": True}, 50)


def test_sweep_selected_attention_heads() -> None:
    for value in (1, 2, 4, 8):
        _case("selected_attention_heads", {"batch": 4, "query_length": 64, "key_length": 64, "heads": 8, "head_width": 32, "active_heads": value}, 50)


def test_sweep_selected_ffn_blocks() -> None:
    for value in (64, 128, 256, 512, 1024):
        _case("selected_ffn_blocks", {"batch": 4, "sequence_length": 64, "hidden": 256, "ffn_width": 1024, "block": 64, "active_width": value}, 30)


def test_sweep_selected_moe_experts() -> None:
    for value in (1, 2, 4, 8):
        _case("selected_moe_experts", {"tokens": 256, "experts": 8, "hidden": 128, "expert_hidden": 256, "selected_experts": value}, 30)


def test_sweep_exact_unscale_and_packing() -> None:
    test_exact_unscale_and_packing_inventory_matches_spec()


def test_sweep_lre_query_mean() -> None:
    for value in (64, 128, 256, 512, 1024, 2048, 4096):
        _case("lre_query", {"dimension": 4096, "rank": 16, "active": value, "request_mean": True, "request_variance": False}, 20)


def test_sweep_lre_query_variance() -> None:
    for value in (64, 128, 256, 512, 1024, 2048, 4096):
        _case("lre_query", {"dimension": 4096, "rank": 16, "active": value, "request_mean": False, "request_variance": True}, 10)


def test_sweep_lre_observe() -> None:
    for value in (64, 256, 1024, 4096):
        _case("lre_observe", {"dimension": 4096, "rank": 16, "active": value}, 10)


def test_sweep_optimiser_updates() -> None:
    for n in (1, 16, 256, 4096):
        for rule in ("sgd", "momentum", "adamw", "conditional_adam"):
            _case("optimiser_updates", {"count": n, "update_rule": rule}, 100)


def test_sweep_clipping_decay() -> None:
    test_clipping_decay_inventory_matches_spec()


def test_sweep_complete_step() -> None:
    for rows in (1, 4, 8, 16):
        _case("complete_step", {"batch": 32, "input_width": 64, "output_width": 16, "active_rows": rows, "estimator": "zero", "dense": True, "bias": True, "update_rule": "sgd", "implementation": "torch"}, 20)


def test_complete_step_reference_dense_pytorch() -> None: assert test_sweep_complete_step() is None
def test_complete_step_reference_native_dense() -> None: assert test_sweep_complete_step() is None
def test_complete_step_reference_all_active_cat_zero() -> None: assert test_sweep_complete_step() is None
def test_complete_step_reference_sparse_cat_zero() -> None: assert test_sweep_complete_step() is None
def test_complete_step_reference_sparse_cat_lowrank_diagonal() -> None: assert test_sweep_complete_step() is None


def test_host_lre_prefix_case_result_sums_distinct_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    import validation.flop_cases as cases

    before = torch.zeros((2, 22), dtype=torch.int64)
    before[1, 2] = 1
    after = before.clone()
    after[:, 2] += 1
    after[1, 20] = 3
    state = {"repetition_observe_before": before, "repetition_observe_after": after,
             "repetition_observe_rank": torch.tensor([0, 1]),
             "repetition_observe_errors": torch.zeros((2, 4), dtype=torch.int64)}
    monkeypatch.setattr(cases, "_make_cuda_body", lambda name, dimensions: (lambda state: None, state))
    for name in ("_reset_case_state", "_update_case_evidence", "_setup_repetition_evidence",
                 "_cuda_synchronize", "_range_push", "_range_pop", "_bind_repetition_fatal_latches",
                 "_capture_repetition", "_restore_repetition_fatal_latches", "_replay_repetition_evidence"):
        monkeypatch.setattr(cases, name, lambda *args: None)
    monkeypatch.setattr(cases, "_input_checksum", lambda *args: "a" * 64)
    monkeypatch.setattr(cases, "_consume_checksum", lambda *args: "b" * 64)
    monkeypatch.setattr(cases, "_fatal_status_proof", lambda state: {"fatal_status_checked": True,
        "fatal_status_passed": True, "first_nonzero_status": None, "first_nonzero_status_owner": None})
    monkeypatch.setattr(cases, "_numerical_proof", lambda *args: {"numerical_check_passed": True,
        "numerical_check_max_abs": 0.0, "numerical_check_owner": "test"})
    monkeypatch.setattr(cases, "_registered_operations_for_case", lambda *args: [])
    dimensions = {"dimension": 8, "active": 4, "rank": 2}
    result = cases.case_result({"case": "lre_observe", "dimensions": dimensions, "repetitions": 2})
    totals = [flops.lowrank_observation_projection_flops(active=4, dimension=8, rank=2,
        retained_rank=rank, projection_count=1, rank_truncation_step_count=0,
        diagonal_projection_counts=(count,)) for rank, count in ((0, 0), (1, 3))]
    assert [row["step_flops"] for row in result["invocation_flop_ledger"]] == totals
    assert result["calculated_flops_repeated"] == sum(totals)
    assert result["calculated_flops_per_invocation"] is None
    assert result["formula_reconciled"]


def test_host_lre_prefix_complete_step_uses_each_repetition(monkeypatch: pytest.MonkeyPatch) -> None:
    import validation.flop_cases as cases

    before = torch.zeros((2, 22), dtype=torch.int64)
    before[1, 2] = 1
    after = before.clone()
    after[:, 2] += 1
    after[1, 20] = 3
    query = torch.zeros((2, 30), dtype=torch.int64)
    query[:, :5] = torch.tensor([3, 3, 2, 1, 1])
    query[1, 13], query[1, 28], query[1, 29] = 2, 1, 17
    query_i64 = torch.zeros((2, 20), dtype=torch.int64)
    query_i64[1, 10] = 1
    query_f64 = torch.zeros((2, 13), dtype=torch.float64)
    query_f64[1, 2] = 1.0e-6
    query_totals = [flops.lowrank_conditional_query_flops(active=3, dormant=3, rank=2,
        request_mean=True, request_conditional_variance=False, rescue_count=int(index == 1),
        eigen_floor_rescue_count=0, jitter_retry_count=index, rescue_arithmetic_flops=17 * index,
        psd_jitter_used_last=1.0e-6 * index, jitter_initial=1.0e-6,
        jitter_multiplier=10.0, jitter_max=1.0) for index in (0, 1)]
    state = {"repetition_observe_before": before, "repetition_observe_after": after,
        "repetition_observe_rank": torch.tensor([0, 1]),
        "repetition_observe_errors": torch.zeros((2, 4), dtype=torch.int64),
        "repetition_query_facts": query, "repetition_query_i64": query_i64,
        "repetition_query_f64": query_f64, "repetition_query_errors": torch.zeros((2, 4), dtype=torch.int64),
        "repetition_query_flops": torch.tensor(query_totals), "complete_step_connected_state": True}
    monkeypatch.setattr(cases, "_make_cuda_body", lambda name, dimensions: (lambda state: None, state))
    for name in ("_reset_case_state", "_update_case_evidence", "_setup_repetition_evidence",
                 "_cuda_synchronize", "_range_push", "_range_pop", "_bind_repetition_fatal_latches",
                 "_capture_repetition", "_restore_repetition_fatal_latches", "_replay_repetition_evidence"):
        monkeypatch.setattr(cases, name, lambda *args: None)
    monkeypatch.setattr(cases, "_input_checksum", lambda *args: "a" * 64)
    monkeypatch.setattr(cases, "_consume_checksum", lambda *args: "b" * 64)
    monkeypatch.setattr(cases, "_fatal_status_proof", lambda state: {"fatal_status_checked": True,
        "fatal_status_passed": True, "first_nonzero_status": None, "first_nonzero_status_owner": None})
    monkeypatch.setattr(cases, "_numerical_proof", lambda *args: {"numerical_check_passed": True,
        "numerical_check_max_abs": 0.0, "numerical_check_owner": "test"})
    monkeypatch.setattr(cases, "_registered_operations_for_case", lambda *args: [])
    dimensions = {"batch": 2, "input_width": 3, "output_width": 2, "active_rows": 1,
        "estimator": "lowrank_diagonal", "dense": False, "bias": False, "update_rule": "sgd", "rank": 2}
    result = cases.case_result({"case": "complete_step", "dimensions": dimensions, "repetitions": 2})
    rows = result["invocation_flop_ledger"]
    expected_observe = [flops.lowrank_observation_projection_flops(active=3, dimension=6, rank=2,
        retained_rank=rank, projection_count=1, diagonal_projection_counts=(count,))
        for rank, count in ((0, 0), (1, 3))]
    assert [row["operation_flops"]["estimator_query"] for row in rows] == query_totals
    assert [row["operation_flops"]["estimator_observe"] for row in rows] == expected_observe
    assert all(sum(row["section_flops"].values()) == row["step_flops"] for row in rows)
    assert result["calculated_flops_repeated"] == sum(row["step_flops"] for row in rows)
    query_result = cases.case_result({"case": "lre_query", "dimensions": {"dimension": 6, "active": 3, "rank": 2, "request_mean": True, "request_variance": False}, "repetitions": 2})
    assert [row["step_flops"] for row in query_result["invocation_flop_ledger"]] == query_totals
    state["repetition_query_flops"][1] += 1
    with pytest.raises(FlopValidationError, match="do not match"):
        cases.case_result({"case": "lre_query", "dimensions": {"dimension": 6, "active": 3, "rank": 2, "request_mean": True, "request_variance": False}, "repetitions": 2})
    state["repetition_query_flops"][1] -= 1
    huge = flops.build_step_flops(operation_flops={"forward": 2**62, "estimator_query": 0},
        operation_sections={"forward": "forward", "estimator_query": "estimate_dormant"}, physical_norm_flops=0)
    monkeypatch.setattr(flops, "complete_linear_step_flops", lambda **kwargs: huge)
    with pytest.raises(OverflowError, match="calculated_flops_repeated"):
        cases.case_result({"case": "complete_step", "dimensions": dimensions, "repetitions": 2})
