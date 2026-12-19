"""SparseUpdateApplier native indexed application lifecycle tests."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import pytest
import torch


from cat.common import CATConfigurationError
from cat.options import ConstantSchedule, OptimizerOptions
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops
from cat.optimisers.base import SparseUpdateApplier
from cat.optimisers.adamw import AdamWOptimiser
from cat.optimisers.conditional_adam import ConditionalAdamOptimiser
from cat.optimisers.sgd import SGDOptimiser


pytestmark = pytest.mark.cuda
_OPS = (
    "compact_indexed_sgd_update_trusted_",
    "compact_indexed_momentum_update_trusted_",
    "compact_indexed_adamw_update_trusted_",
    "compact_indexed_adamw_update_with_second_moment_trusted_",
)
_CONTRACT_RECORDS = {
    "sgd": Path("temp/ws008b_native_sgd_contract/contract.json"),
    "momentum": Path("temp/ws008b_native_momentum_contract/contract.json"),
    "adamw": Path("temp/ws008b_native_adamw_contract/contract.json"),
    "conditional_adam": Path("temp/ws008b_native_conditional_adam_contract/contract.json"),
}
_LATCH_CODES = {
    "sgd": {"bounds": 301, "span": 303},
    "momentum": {"bounds": 311, "span": 313},
    "adamw": {"bounds": 322, "span": 324},
    "conditional_adam": {"bounds": 332, "span": 334},
}


def _load() -> None:
    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    require_registered_ops(_OPS)


def _params() -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    return (
        torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")),
        torch.nn.Parameter(torch.tensor([10.0, 20.0], dtype=torch.float32, device="cuda")),
    )


def _training(update_rule: str, **overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "update_rule": update_rule,
        "learning_rate": 0.1,
        "weight_decay": 0.0,
        "grad_clip_norm": 0.0,
    }
    cfg.update(overrides)
    return cfg


def _optimizer(update_rule: str) -> dict[str, object]:
    cfg: dict[str, object] = {
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "grad_clip_scope": "none",
    }
    if update_rule == "momentum":
        cfg["momentum"] = 0.9
    if update_rule in {"adamw", "conditional_adam"}:
        cfg.update(
            {
                "beta1": 0.9,
                "beta2": 0.99,
                "eps": 1.0e-8,
                "adam_bias_correction": True,
            }
        )
    return cfg


def _latch(value: int = 0) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int32, device="cuda")


def _applier(
    update_rule: str,
    *,
    selector_status: int = 0,
    estimator_status: int = 0,
) -> tuple[SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser, torch.nn.Parameter, torch.nn.Parameter]:
    p0, p1 = _params()
    cls = {
        "sgd": SGDOptimiser,
        "momentum": SGDOptimiser,
        "adamw": AdamWOptimiser,
        "conditional_adam": ConditionalAdamOptimiser,
    }[update_rule]
    options = _optimizer(update_rule)
    typed_options = OptimizerOptions(
        rule=update_rule,
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode=str(options["weight_decay_mode"]),
        weight_decay_scope=str(options["weight_decay_scope"]),
        grad_clip_norm=0.0,
        grad_clip_scope=str(options["grad_clip_scope"]),
        momentum=float(options["momentum"]) if "momentum" in options else None,
        beta1=float(options["beta1"]) if "beta1" in options else None,
        beta2=float(options["beta2"]) if "beta2" in options else None,
        eps=float(options["eps"]) if "eps" in options else None,
        lr_schedule=ConstantSchedule(),
    )
    applier = cls(
        (("p0", p0), ("p1", p1)),
        _training(update_rule),
        typed_options,
        {"p0": (0, 3), "p1": (3, 5)},
        decay_parameter_membership=(False, False),
        fatal_selector_status=_latch(selector_status),
        fatal_estimator_status=_latch(estimator_status),
    )
    return applier, p0, p1


def _descriptor(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64, device="cuda")


def _indices(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _values(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def _apply_exact(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    applier.apply_global_native_indexed(indices, torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device), values, source="exact", semantics=None if "exact" == "exact" else semantics, **kwargs)

def _apply_dormant(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    applier.apply_global_native_indexed(indices, torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device), values, source="estimated", semantics=None if "estimated" == "exact" else semantics, **kwargs)


def _contract_values(indices: torch.Tensor) -> torch.Tensor:
    return _values([2.0, 0.0, -4.0, 2.0, 0.0]).index_select(0, indices)


def _conditional_variance(indices: torch.Tensor) -> torch.Tensor:
    return _values([0.0, 0.0, 0.0, 5.0, 0.0]).index_select(0, indices)


def _prepare(
    applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser,
    step: int = 0,
    *,
    active_segment_descriptor: torch.Tensor | None = None,
    dormant_segment_descriptor: torch.Tensor | None = None,
) -> None:
    _load()
    applier._prepare_logical_step(
        step,
        10,
        None,
        active_segment_descriptor=active_segment_descriptor,
        dormant_segment_descriptor=dormant_segment_descriptor,
    )


def _finish(applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser) -> None:
    applier._finish_logical_step()


def _complete_remaining_calls(applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser) -> None:
    del applier


def _snapshot(
    applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser,
    p0: torch.nn.Parameter,
    p1: torch.nn.Parameter,
) -> dict[str, tuple[torch.Tensor, ...]]:
    return {
        "parameters": (p0.detach().clone(), p1.detach().clone()),
        "momentum": tuple(buffer.detach().clone() for buffer in getattr(applier, "momentum_buffers", ())),
        "first": tuple(buffer.detach().clone() for buffer in getattr(applier, "first_moments", ())),
        "second": tuple(buffer.detach().clone() for buffer in getattr(applier, "second_moments", ())),
        "steps": tuple(step.detach().clone() for step in getattr(applier, "adam_steps", ())),
    }


def _assert_snapshot_unchanged(
    before: dict[str, tuple[torch.Tensor, ...]],
    applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser,
    p0: torch.nn.Parameter,
    p1: torch.nn.Parameter,
) -> None:
    after = _snapshot(applier, p0, p1)
    assert after.keys() == before.keys()
    for key in before:
        assert len(after[key]) == len(before[key])
        for actual, expected in zip(after[key], before[key], strict=True):
            torch.testing.assert_close(actual, expected)


def _apply_rule_update(
    applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser,
    update_rule: str,
    *,
    indices: torch.Tensor,
    descriptor: torch.Tensor,
    segment_id: int,
) -> None:
    source = "exact"
    conditional_variance = None
    if update_rule == "conditional_adam":
        source = "estimated"
        conditional_variance = _conditional_variance(indices)
    if source == "estimated":
        _apply_dormant(
            applier, indices, _contract_values(indices), "estimated",
            conditional_variance=conditional_variance,
            segment_descriptor=descriptor,
            segment_id=segment_id,
        )
    else:
        _apply_exact(
            applier, indices, _contract_values(indices),
            conditional_variance=conditional_variance,
            segment_descriptor=descriptor,
            segment_id=segment_id,
        )


def _valid_update_summary(update_rule: str) -> dict[str, object]:
    applier, p0, p1 = _applier(update_rule)
    if update_rule == "conditional_adam":
        descriptor = _descriptor([[0, 0], [0, 1]])
        _prepare(applier, dormant_segment_descriptor=descriptor)
        _apply_rule_update(
            applier,
            update_rule,
            indices=_indices([3]),
            descriptor=descriptor,
            segment_id=1,
        )
    else:
        descriptor = _descriptor([[0, 2], [0, 0]])
        _prepare(applier, active_segment_descriptor=descriptor)
        _apply_rule_update(
            applier,
            update_rule,
            indices=_indices([0, 2]),
            descriptor=descriptor,
            segment_id=0,
        )
    _finish(applier)
    torch.cuda.synchronize()

    if update_rule == "sgd":
        torch.testing.assert_close(p0, _values([0.8, 2.0, 3.4]))
        expected = p0.detach().cpu().tolist()
    elif update_rule == "momentum":
        torch.testing.assert_close(p0, _values([0.8, 2.0, 3.4]))
        torch.testing.assert_close(applier.momentum_buffers[0], _values([2.0, 0.0, -4.0]))
        expected = p0.detach().cpu().tolist()
    elif update_rule == "adamw":
        torch.testing.assert_close(p0, _values([0.9, 2.0, 3.1]), atol=1.0e-6, rtol=1.0e-6)
        assert applier.adam_steps[0].item() == pytest.approx(1.0)
        expected = p0.detach().cpu().tolist()
    else:
        torch.testing.assert_close(p1, _values([9.933333, 20.0]), atol=1.0e-5, rtol=1.0e-6)
        torch.testing.assert_close(applier.second_moments[1], _values([0.09, 0.0]))
        assert applier.adam_steps[1].item() == pytest.approx(1.0)
        expected = p1.detach().cpu().tolist()
    assert int(applier.fatal_selector_status.cpu()) == 0
    assert int(applier.fatal_estimator_status.cpu()) == 0
    return {"parameter_values": expected, "selector_latch": 0, "estimator_latch": 0}


def _assert_latched_without_mutation(
    update_rule: str,
    *,
    descriptor: torch.Tensor,
    indices: torch.Tensor,
    segment_id: int,
    expected_latch: int,
) -> int:
    applier, p0, p1 = _applier(update_rule)
    if update_rule == "conditional_adam":
        _prepare(applier, dormant_segment_descriptor=descriptor)
    else:
        _prepare(applier, active_segment_descriptor=descriptor)
    before = _snapshot(applier, p0, p1)
    _apply_rule_update(
        applier,
        update_rule,
        indices=indices,
        descriptor=descriptor,
        segment_id=segment_id,
    )
    _finish(applier)
    torch.cuda.synchronize()

    latch = int(applier.fatal_estimator_status.cpu())
    assert latch == expected_latch
    _assert_snapshot_unchanged(before, applier, p0, p1)
    return latch


def _assert_pre_set_latch_noop(update_rule: str, *, selector_status: int, estimator_status: int) -> bool:
    applier, p0, p1 = _applier(
        update_rule,
        selector_status=selector_status,
        estimator_status=estimator_status,
    )
    before = _snapshot(applier, p0, p1)
    descriptor = _descriptor([[0, 1], [0, 0]])
    if update_rule == "conditional_adam":
        _prepare(applier, dormant_segment_descriptor=descriptor)
    else:
        _prepare(applier, active_segment_descriptor=descriptor)
    _apply_rule_update(
        applier,
        update_rule,
        indices=_indices([0]),
        descriptor=descriptor,
        segment_id=0,
    )
    _finish(applier)
    torch.cuda.synchronize()

    assert int(applier.fatal_selector_status.cpu()) == selector_status
    assert int(applier.fatal_estimator_status.cpu()) == estimator_status
    _assert_snapshot_unchanged(before, applier, p0, p1)
    return True


def _assert_native_indexed_contract(update_rule: str) -> None:
    codes = _LATCH_CODES[update_rule]
    valid = _valid_update_summary(update_rule)
    bounds_latch = _assert_latched_without_mutation(
        update_rule,
        descriptor=_descriptor([[1, 1], [0, 0]])
        if update_rule != "conditional_adam"
        else _descriptor([[0, 0], [1, 1]]),
        indices=_indices([0 if update_rule != "conditional_adam" else 3]),
        segment_id=0 if update_rule != "conditional_adam" else 1,
        expected_latch=codes["bounds"],
    )
    span_latch = _assert_latched_without_mutation(
        update_rule,
        descriptor=_descriptor([[0, 1], [1, 0]]),
        indices=_indices([3]),
        segment_id=0,
        expected_latch=codes["span"],
    )
    selector_noop = _assert_pre_set_latch_noop(update_rule, selector_status=7, estimator_status=0)
    estimator_noop = _assert_pre_set_latch_noop(update_rule, selector_status=0, estimator_status=8)
    record = {
        "status": "passed",
        "update_rule": update_rule,
        "valid_update": valid,
        "descriptor_offset_count_latch": bounds_latch,
        "span_membership_latch": span_latch,
        "fatal_selector_latch_noop": selector_noop,
        "fatal_estimator_latch_noop": estimator_noop,
        "bounded_input_sizes": {
            "managed_coordinates": 5,
            "parameter_count": 2,
            "selected_index_capacity": 2,
            "value_capacity": 5,
        },
        "synchronisation": "torch.cuda.synchronize passed",
        "device_name": torch.cuda.get_device_name(),
    }
    path = _CONTRACT_RECORDS[update_rule]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def test_native_application_requires_prepared_logical_step() -> None:
    applier, _, _ = _applier("sgd")

    with pytest.raises(CATConfigurationError, match="prepared logical step"):
        _apply_exact(applier, _indices([0]), _values([1.0]), segment_descriptor=_descriptor([[0, 1], [1, 0]]), segment_id=0)


def test_native_application_source_has_no_host_descriptor_count_read() -> None:
    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)

    assert ".cpu().item()" not in source
    removed_helper = "_segment_descriptor" + "_count"
    assert removed_helper not in source


def test_no_old_compact_ambiguous_native_operation_names() -> None:
    """Native sparse application uses explicit compact value object names."""

    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)
    banned = (
        "estimated_" + "values",
        "dormant_" + "indices",
        "value_" + "semantics",
        "active_" + "values=",
    )

    assert not [term for term in banned if term in source]


def test_native_application_rejects_descriptor_row_count_mismatch_before_launch() -> None:
    for descriptor in (_descriptor([[0, 1]]), _descriptor([[0, 1], [1, 0], [0, 0]])):
        applier, p0, _ = _applier("sgd")
        before = p0.detach().clone()

        _prepare(applier, active_segment_descriptor=_descriptor([[0, 1], [0, 0]]))
        with pytest.raises(CATConfigurationError, match=r"\[managed_parameters, 2\]"):
            _apply_exact(applier, _indices([0]), _values([0.5]), segment_descriptor=descriptor, segment_id=0)

        torch.testing.assert_close(p0, before)
        assert applier._logical_step is not None


def test_native_application_rejects_exact_logical_zero_before_launch() -> None:
    applier, p0, p1 = _applier("sgd")
    before = (p0.detach().clone(), p1.detach().clone())
    descriptor = _descriptor([[0, 1], [0, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    with pytest.raises(CATConfigurationError, match="Exact sparse updates require values"):
        applier.apply_global_native_indexed(
            _indices([0]), torch.tensor(1, dtype=torch.int64, device="cuda"), None,
            source="exact", semantics=None,
            conditional_variance=None,
            segment_descriptor=descriptor,
            segment_id=0,
        )

    torch.testing.assert_close(p0, before[0])
    torch.testing.assert_close(p1, before[1])
    assert applier._logical_step is not None


def test_native_application_does_not_keep_a_duplicate_call_ledger() -> None:
    applier, p0, _ = _applier("sgd")
    descriptor = _descriptor([[0, 1], [0, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([1.0]), segment_descriptor=descriptor, segment_id=0)
    after_first = p0.detach().clone()
    _apply_exact(applier, _indices([0]), _values([9.0]), segment_descriptor=descriptor, segment_id=0)
    assert not torch.equal(p0, after_first)
    _finish(applier)


def test_native_application_rejects_wrong_source_descriptor_before_launch() -> None:
    applier, p0, _ = _applier("sgd")
    active_descriptor = _descriptor([[0, 1], [0, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    before = p0.detach().clone()

    _prepare(
        applier,
        active_segment_descriptor=active_descriptor,
        dormant_segment_descriptor=dormant_descriptor,
    )
    with pytest.raises(CATConfigurationError, match="prepared source alias"):
        _apply_exact(applier, _indices([0]), _values([1.0]), segment_descriptor=dormant_descriptor, segment_id=0)

    torch.testing.assert_close(p0, before)
    assert applier._logical_step is not None


def test_native_sgd_materialised_matches_tensor_route() -> None:
    applier, p0, p1 = _applier("sgd")
    descriptor = _descriptor([[0, 2], [0, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0, 2, 3, 4, 1]), _values([0.5, 1.0, 99.0, 99.0, 99.0]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)
    torch.cuda.synchronize()

    assert p0.detach().tolist() == pytest.approx([0.95, 2.0, 2.9])
    assert p1.detach().tolist() == pytest.approx([10.0, 20.0])


def test_descriptor_latches_invalid_dynamic_rows_without_host_validation() -> None:
    applier, p0, _ = _applier("sgd")
    before = p0.detach().clone()
    descriptor = _descriptor([[1, 5], [0, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([0.5]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)
    torch.cuda.synchronize()

    assert int(applier.fatal_estimator_status.cpu()) == 301
    torch.testing.assert_close(p0, before)


def test_native_sgd_indexed_contract_covers_valid_bounds_span_and_fatal_latch() -> None:
    _assert_native_indexed_contract("sgd")


def test_native_momentum_logical_zero_decays_state_without_materialised_zero_vector() -> None:
    applier, p0, _ = _applier("momentum")
    descriptor = _descriptor([[0, 1], [0, 0]])

    _prepare(applier, 0, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([2.0]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)
    _prepare(applier, 1, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, _indices([0]), None, "logical_zero", segment_descriptor=descriptor, segment_id=0)
    _finish(applier)
    torch.cuda.synchronize()

    assert applier.momentum_buffers[0].detach().tolist() == pytest.approx([1.8, 0.0, 0.0])
    assert p0.detach().tolist() == pytest.approx([0.62, 2.0, 3.0])


def test_native_momentum_indexed_contract_covers_valid_bounds_span_and_fatal_latch() -> None:
    _assert_native_indexed_contract("momentum")


def test_native_adam_active_and_dormant_chunks_share_one_prepared_step() -> None:
    applier, p0, _ = _applier("adamw")
    active_descriptor = _descriptor([[0, 1], [0, 0]])
    dormant_descriptor = _descriptor([[1, 1], [0, 0]])

    _prepare(
        applier,
        active_segment_descriptor=active_descriptor,
        dormant_segment_descriptor=dormant_descriptor,
    )
    _apply_exact(applier, _indices([0, 2]), _values([2.0, -4.0]), segment_descriptor=active_descriptor, segment_id=0)
    _apply_dormant(applier, _indices([0, 2]), _values([2.0, -4.0]), "estimated", segment_descriptor=dormant_descriptor, segment_id=0)
    _finish(applier)
    torch.cuda.synchronize()

    assert applier.adam_steps[0].item() == pytest.approx(1.0)
    assert applier.adam_steps[1].item() == pytest.approx(1.0)
    assert p0.detach().tolist() == pytest.approx([0.9, 2.0, 3.1], abs=1.0e-6)


def test_native_adamw_indexed_contract_covers_valid_bounds_span_and_fatal_latch() -> None:
    _assert_native_indexed_contract("adamw")


def test_native_conditional_adam_routes_estimated_variance_to_second_moment_op() -> None:
    applier, _, p1 = _applier("conditional_adam")
    descriptor = _descriptor([[0, 0], [0, 1]])

    _prepare(applier, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, _indices([3]), _values([2.0]), "estimated", conditional_variance=_values([5.0]), segment_descriptor=descriptor, segment_id=1)
    _finish(applier)
    torch.cuda.synchronize()

    assert applier.second_moments[1].detach().tolist() == pytest.approx([0.09, 0.0])
    assert p1[0].item() == pytest.approx(9.933333, abs=1.0e-5)


def test_native_conditional_adam_indexed_contract_covers_valid_bounds_span_and_fatal_latch() -> None:
    _assert_native_indexed_contract("conditional_adam")


def test_native_adam_prepare_and_application_noop_under_fatal_latch() -> None:
    applier, p0, _ = _applier("adamw", selector_status=1)
    before = p0.detach().clone()
    descriptor = _descriptor([[0, 1], [0, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([5.0]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)
    torch.cuda.synchronize()

    assert applier.adam_steps[0].item() == pytest.approx(0.0)
    torch.testing.assert_close(p0, before)


def test_logical_step_preparation_rejects_reentry_without_lifecycle_ledger() -> None:
    applier, _, _ = _applier("adamw")

    _prepare(applier, active_segment_descriptor=_descriptor([[0, 0], [0, 0]]))
    with pytest.raises(CATConfigurationError, match="already prepared"):
        applier._prepare_logical_step(1, 10, None)
    assert applier._logical_step is not None
    applier._logical_step.adam_steps_prepared[0] = False
    with pytest.raises(CATConfigurationError, match="incomplete"):
        _finish(applier)
