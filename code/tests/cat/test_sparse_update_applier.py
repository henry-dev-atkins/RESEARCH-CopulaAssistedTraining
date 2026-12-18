"""Sparse SGD-family update applier behaviour tests."""

from __future__ import annotations

import os
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.workloads._reference import _ParameterEntry, _Geometry
from cat.common import CATConfigurationError
from cat.options import ConstantSchedule, OptimizerOptions
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops
from cat.optimisers.sgd import SGDOptimiser
from cat.optimisers.base import SparseUpdateApplier


pytestmark = pytest.mark.cuda
_OPS = (
    "compact_indexed_sgd_update_trusted_",
    "compact_indexed_momentum_update_trusted_",
)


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


def _optimizer(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "grad_clip_scope": "none",
    }
    cfg.update(overrides)
    return cfg


def _flat_offsets() -> dict[str, tuple[int, int]]:
    return {"p0": (0, 3), "p1": (3, 5)}


def _parameter_map() -> _Geometry:
    entries = (
        _entry("p0", 0, 3, param_id=0),
        _entry("p1", 3, 5, param_id=1),
    )
    return _Geometry(
        entries=entries,
        units=(),
        total_coordinates=5,
        trainable_indices=tuple(range(5)),
        forced_indices=(),
        candidate_indices=tuple(range(5)),
    )


def _entry(name: str, start: int, stop: int, *, param_id: int) -> _ParameterEntry:
    """Return one explicit CUDA test-map entry."""

    return _ParameterEntry(
        name=name,
        param_id=param_id,
        storage_id=f"storage_{param_id}",
        offset_start=start,
        offset_end=stop,
        shape=(stop - start,),
        dtype=torch.float32,
        device=torch.device("cuda"),
        requires_grad=True,
        frozen=False,
        cat_managed=True,
        forced_active=False,
        family="test",
        parameter_group="test",
        aliases=(),
    )


def _latch(value: int = 0) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int32, device="cuda")


def test_sparse_update_finite_value_guard_is_device_side() -> None:
    """Sparse update values use the current asynchronous device-side finite guard."""

    source = inspect.getsource(SparseUpdateApplier._validate_update_tensor)
    assert "torch._assert_async(torch.isfinite(tensor).all())" in source


def _applier(
    *,
    update_rule: str = "sgd",
    training: dict[str, object] | None = None,
    optimizer: dict[str, object] | None = None,
    selector_status: int = 0,
    estimator_status: int = 0,
    flat_offsets: object | None = None,
    decay_parameter_membership: tuple[bool, bool] = (False, False),
) -> tuple[SGDOptimiser, torch.nn.Parameter, torch.nn.Parameter]:
    p0, p1 = _params()
    training_cfg = training or _training(update_rule)
    optimizer_cfg = optimizer or _optimizer(momentum=0.9) if update_rule == "momentum" else optimizer or _optimizer()
    typed_optimizer = OptimizerOptions(
        rule=update_rule,
        learning_rate=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
        weight_decay_mode=str(optimizer_cfg.get("weight_decay_mode", "none")),
        weight_decay_scope=str(optimizer_cfg.get("weight_decay_scope", "none")),
        grad_clip_norm=float(training_cfg["grad_clip_norm"]),
        grad_clip_scope=str(optimizer_cfg.get("grad_clip_scope", "none")),
        momentum=float(optimizer_cfg["momentum"]) if "momentum" in optimizer_cfg else None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=ConstantSchedule(),
    )
    applier = SGDOptimiser(
        (("p0", p0), ("p1", p1)),
        training_cfg,
        typed_optimizer,
        flat_offsets or _flat_offsets(),
        decay_parameter_membership=decay_parameter_membership,
        fatal_selector_status=_latch(selector_status),
        fatal_estimator_status=_latch(estimator_status),
    )
    return applier, p0, p1


@pytest.mark.parametrize(
    ("scope", "membership", "expected_active", "expected_dormant"),
    (
        ("active_only", (True, True), (0.2, 0.2), (0.0, 0.0)),
        ("exact_plus_estimated_stream", (True, True), (0.2, 0.2), (0.2, 0.2)),
        ("all_trainable", (True, True), (0.2, 0.2), (0.2, 0.2)),
        ("declared_parameter_group", (True, False), (0.2, 0.0), (0.2, 0.0)),
    ),
)
def test_sgd_positive_decay_scopes_resolve_per_stream_and_position(
    scope: str,
    membership: tuple[bool, bool],
    expected_active: tuple[float, float],
    expected_dormant: tuple[float, float],
) -> None:
    """SGD resolves every positive scope by stream and parameter position."""

    applier, _, _ = _applier(
        training=_training("sgd", weight_decay=0.2),
        optimizer=_optimizer(weight_decay_mode="coupled", weight_decay_scope=scope),
        decay_parameter_membership=membership,
    )

    assert tuple(applier._decay_coefficient(index, "exact") for index in range(2)) == expected_active
    assert tuple(applier._decay_coefficient(index, "estimated") for index in range(2)) == expected_dormant


@pytest.mark.parametrize("update_rule", ("sgd", "momentum"))
def test_coupled_decay_is_captured_before_real_clipped_update(update_rule: str) -> None:
    """Coupled decay contributes to the native clip norm before the SGD-family update."""

    applier, p0, _ = _applier(
        update_rule=update_rule,
        training=_training(
            update_rule,
            weight_decay=0.5,
            grad_clip_norm=0.5,
        ),
        optimizer=_optimizer(
            **({"momentum": 0.9} if update_rule == "momentum" else {}),
            weight_decay_mode="coupled",
            weight_decay_scope="active_only",
            grad_clip_scope="exact_only",
        ),
        decay_parameter_membership=(True, True),
    )
    assert applier._clipper is not None
    assert applier._clipper.active_decay_coefficients == (0.5, 0.5)
    assert applier._clipper.dormant_decay_coefficients == (0.0, 0.0)

    descriptor = _descriptor([[0, 2], [0, 0]])
    indices = _indices([0, 1])
    values = _values([1.0, 1.0])
    active_values = _values([1.0, 1.0, 0.0, 0.0, 0.0])
    _load()
    applier._prepare_logical_step(
        0,
        10,
        None,
        active_indices=indices,
        active_values=active_values,
        active_segment_descriptor=descriptor,
    )
    assert applier._logical_step is not None
    assert applier._logical_step.clip_scale_active.item() == pytest.approx(0.2)
    _apply_exact(applier, indices, values, segment_descriptor=descriptor, segment_id=0)
    _apply_exact_noop(applier, descriptor, 1)
    _finish(applier)

    assert p0.detach().tolist() == pytest.approx([0.97, 1.96, 3.0])
    if update_rule == "momentum":
        assert applier.momentum_buffers[0].detach().tolist() == pytest.approx([0.3, 0.4, 0.0])


def _descriptor(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64, device="cuda")


def _indices(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _values(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def _apply_exact(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    applier.apply_global_native_indexed(indices, torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device), values, source="exact", semantics=None if "exact" == "exact" else semantics, **kwargs)

def _prepare(
    applier: SGDOptimiser,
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


def _finish(applier: SGDOptimiser) -> None:
    applier._finish_logical_step()


def _apply_exact_noop(applier: SGDOptimiser, descriptor: torch.Tensor, segment_id: int) -> None:
    _apply_exact(applier, _indices([]), _values([]), segment_descriptor=descriptor, segment_id=segment_id)


def _apply_estimated_noop(applier: SGDOptimiser, descriptor: torch.Tensor, segment_id: int) -> None:
    _apply_dormant(applier, _indices([]), None, "logical_zero", segment_descriptor=descriptor, segment_id=segment_id)


def test_sgd_materialised_exact_updates_only_selected_coordinates() -> None:
    applier, p0, p1 = _applier()
    descriptor = _descriptor([[0, 2], [2, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0, 2, 3, 4, 1]), _values([0.5, 1.0, 99.0, 99.0, 99.0]), segment_descriptor=descriptor, segment_id=0)
    _apply_exact_noop(applier, descriptor, 1)
    _finish(applier)

    assert p0.detach().tolist() == pytest.approx([0.95, 2.0, 2.9])
    assert p1.detach().tolist() == pytest.approx([10.0, 20.0])
    assert p0.grad is None
    assert p1.grad is None


def test_indexed_sparse_application_does_not_allocate_a_full_update_vector() -> None:
    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)

    assert "torch.cat" not in source
    assert "torch.stack" not in source
    assert "torch.zeros_like" not in source
    assert "full_update" not in source


def test_indexed_sparse_application_does_not_scan_global_indices_per_parameter() -> None:
    """Indexed application passes one counted segment to a native parameter-local kernel."""

    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)
    assert "compact_indexed_sgd_update_trusted_" in source
    assert "global_indices" in source
    assert "parameter_records" not in source
    assert "torch.arange" not in source
    assert "for parameter" not in source


def test_native_indexed_application_is_outside_autograd() -> None:
    """CAT owns parameter mutation and must not expose its in-place kernel to autograd."""

    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)

    assert "@torch.no_grad()" in source


def test_native_update_uses_segment_position_for_compact_operands() -> None:
    source = (Path(__file__).parents[2] / "src" / "cat" / "kernels" / "cuda" / "optimisation.cu").read_text()

    assert "const long long global = global_indices[offset + pos];" in source
    assert "update[offset + pos]" in source
    assert "update[global]" not in source
    assert "conditional_variance[global]" not in source


def test_logical_zero_kernels_use_scalar_zero_without_allocating_dormant_values() -> None:
    source = (Path(__file__).parents[2] / "src" / "cat" / "kernels" / "cuda" / "optimisation.cu").read_text()

    assert "const double z = logical_zero ? 0.0" in source
    assert "const double z_raw = logical_zero ? 0.0" in source
    assert "torch::zeros" not in source
    assert "at::zeros" not in source


def test_sgd_logical_zero_estimated_stream_is_noop_without_state_decay_or_clipping() -> None:
    applier, p0, p1 = _applier()
    before = (p0.detach().clone(), p1.detach().clone())
    descriptor = _descriptor([[0, 2], [2, 0]])

    _prepare(applier, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, _indices([0, 2]), None, "logical_zero", segment_descriptor=descriptor, segment_id=0)
    _apply_estimated_noop(applier, descriptor, 1)
    _finish(applier)

    torch.testing.assert_close(p0, before[0])
    torch.testing.assert_close(p1, before[1])


def test_momentum_logical_zero_decays_state_and_moves_dormant_coordinate() -> None:
    applier, p0, _ = _applier(update_rule="momentum")
    descriptor = _descriptor([[0, 1], [0, 0]])

    _prepare(applier, 0, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([2.0]), segment_descriptor=descriptor, segment_id=0)
    _apply_exact_noop(applier, descriptor, 1)
    _finish(applier)
    _prepare(applier, 1, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, _indices([0]), None, "logical_zero", segment_descriptor=descriptor, segment_id=0)
    _apply_estimated_noop(applier, descriptor, 1)
    _finish(applier)

    assert applier.momentum_buffers[0].detach().tolist() == pytest.approx([1.8, 0.0, 0.0])
    assert p0.detach().tolist() == pytest.approx([0.62, 2.0, 3.0])


def test_momentum_update_source_matches_declared_equation() -> None:
    source = Path("src/cat/optimisers/base.py").read_text(encoding="utf-8")
    assert 'if update_rule == "momentum":' in source
    assert "next_buffer = previous.mul(float(getattr(self, \"momentum\"))).add(z)" in source
    assert "parameter_flat.index_add_(0, local_indices, next_buffer, alpha=-learning_rate)" in source


def test_logical_zero_keeps_momentum_decay_clipping_and_coupled_weight_decay_active() -> None:
    applier, p0, _ = _applier(
        update_rule="momentum",
        training=_training("momentum", weight_decay=0.5, grad_clip_norm=0.25),
        optimizer=_optimizer(
            momentum=0.9,
            weight_decay_mode="coupled",
            weight_decay_scope="exact_plus_estimated_stream",
            grad_clip_scope="exact_plus_estimated_stream",
        ),
        decay_parameter_membership=(True, True),
    )
    descriptor = _descriptor([[0, 1], [0, 0]])
    active_descriptor = _descriptor([[0, 0], [0, 0]])
    _load()
    applier._prepare_logical_step(
        0,
        10,
        SimpleNamespace(values=None, semantics="logical_zero"),
        active_indices=_indices([]),
        active_values=_values([]),
        active_segment_descriptor=active_descriptor,
        dormant_indices=_indices([0]),
        dormant_segment_descriptor=descriptor,
    )
    assert applier._logical_step is not None
    assert applier._logical_step.clip_scale_dormant.item() < 1.0
    _apply_exact_noop(applier, active_descriptor, 0)
    _apply_exact_noop(applier, active_descriptor, 1)
    _apply_dormant(applier, _indices([0]), None, "logical_zero", segment_descriptor=descriptor, segment_id=0)
    _apply_estimated_noop(applier, descriptor, 1)
    _finish(applier)

    assert applier.momentum_buffers[0][0].item() == pytest.approx(0.25)
    assert p0[0].item() == pytest.approx(0.975)


def test_estimated_compact_values_are_addressed_by_prefix_position() -> None:
    applier, p0, p1 = _applier()
    descriptor = _descriptor([[0, 0], [0, 2]])

    _prepare(applier, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, _indices([3, 4]), _values([2.0, 4.0]), "estimated", segment_descriptor=descriptor, segment_id=1)
    _apply_estimated_noop(applier, descriptor, 0)
    _finish(applier)

    assert p0.detach().tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert p1.detach().tolist() == pytest.approx([9.8, 19.6])


def test_estimated_compact_values_preserve_prefix_positions_across_parameters() -> None:
    """One dormant prefix can address selected coordinates in two parameters."""

    applier, p0, p1 = _applier()
    descriptor = _descriptor([[0, 1], [1, 1]])
    indices = _indices([0, 4])
    values = _values([2.0, 4.0])

    _prepare(applier, dormant_segment_descriptor=descriptor)
    _apply_dormant(
        applier,
        indices,
        values,
        "estimated",
        segment_descriptor=descriptor,
        segment_id=0,
    )
    _apply_dormant(
        applier,
        indices,
        values,
        "estimated",
        segment_descriptor=descriptor,
        segment_id=1,
    )
    _finish(applier)

    assert p0.detach().tolist() == pytest.approx([0.8, 2.0, 3.0])
    assert p1.detach().tolist() == pytest.approx([10.0, 19.6])


def test_parameter_map_like_flat_offsets_are_accepted() -> None:
    applier, _, _ = _applier(flat_offsets=_parameter_map())

    assert tuple(record.name for record in applier.parameter_records) == ("p0", "p1")


def _apply_dormant(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    applier.apply_global_native_indexed(indices, torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device), values, source="estimated", semantics=None if "estimated" == "exact" else semantics, **kwargs)

def test_invalid_compact_source_shape_fails_loudly() -> None:
    applier, _, _ = _applier()
    indices = _indices([0])
    descriptor = _descriptor([[0, 1], [0, 0]])
    values = _values([1.0, 0.0, 0.0, 0.0, 0.0])

    _prepare(applier, active_segment_descriptor=descriptor, dormant_segment_descriptor=descriptor)
    with pytest.raises(CATConfigurationError, match="require values"):
        applier.apply_global_native_indexed(
            indices, torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device), None,
            source="exact", semantics=None,
            segment_descriptor=descriptor,
            segment_id=0,
        )
    _apply_dormant(applier, indices, None, "logical_zero", segment_descriptor=descriptor, segment_id=0)
    with pytest.raises(CATConfigurationError, match="equal capacity"):
        _apply_exact(applier, indices, values, segment_descriptor=descriptor, segment_id=0)
    with pytest.raises(CATConfigurationError, match="conditional variance"):
        _apply_dormant(applier, indices, values, "estimated", conditional_variance=values, segment_descriptor=descriptor, segment_id=0)
    assert applier._logical_step is not None


def test_sgd_rejects_descriptor_row_count_mismatch_before_launch() -> None:
    """Reject active descriptor tables that do not match the managed parameter table."""

    for descriptor in (_descriptor([[0, 1]]), _descriptor([[0, 1], [1, 0], [0, 0]])):
        applier, p0, _ = _applier()
        before = p0.detach().clone()
        prepared_descriptor = _descriptor([[0, 1], [1, 0]])

        _prepare(applier, active_segment_descriptor=prepared_descriptor)
        with pytest.raises(CATConfigurationError, match=r"\[managed_parameters, 2\]"):
            _apply_exact(applier, _indices([0]), _values([0.5]), segment_descriptor=descriptor, segment_id=0)

        torch.testing.assert_close(p0, before)
        assert applier._logical_step is not None


def test_sgd_finish_closes_prepared_operands_without_call_ledger() -> None:
    applier, _, _ = _applier()
    active_descriptor = _descriptor([[0, 1], [1, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])

    _prepare(
        applier,
        active_segment_descriptor=active_descriptor,
        dormant_segment_descriptor=dormant_descriptor,
    )
    _apply_exact(applier, _indices([0]), _values([1.0]), segment_descriptor=active_descriptor, segment_id=0)
    _apply_exact_noop(applier, active_descriptor, 1)

    _finish(applier)
    assert applier._logical_step is None


def test_sgd_does_not_keep_a_duplicate_call_ledger() -> None:
    applier, p0, _ = _applier()
    descriptor = _descriptor([[0, 1], [1, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([1.0]), segment_descriptor=descriptor, segment_id=0)
    after_first = p0.detach().clone()
    _apply_exact(applier, _indices([0]), _values([9.0]), segment_descriptor=descriptor, segment_id=0)
    assert not torch.equal(p0, after_first)
    _finish(applier)


def test_sgd_rejects_wrong_source_descriptor_before_mutation() -> None:
    applier, p0, _ = _applier()
    active_descriptor = _descriptor([[0, 1], [1, 0]])
    dormant_descriptor = _descriptor([[1, 0], [0, 1]])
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


def test_fatal_latch_noops_without_mutation() -> None:
    applier, p0, _ = _applier(selector_status=1)
    before = p0.detach().clone()
    descriptor = _descriptor([[0, 1], [1, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([5.0]), segment_descriptor=descriptor, segment_id=0)
    _apply_exact_noop(applier, descriptor, 1)
    _finish(applier)

    torch.testing.assert_close(p0, before)


@pytest.mark.parametrize("update_rule", ["sgd", "momentum"])
def test_full_active_exact_matches_descriptor_counted_sgd_family(update_rule: str) -> None:
    sparse, sparse_p0, sparse_p1 = _applier(update_rule=update_rule)
    full, full_p0, full_p1 = _applier(update_rule=update_rule)
    values = _values([0.5, 1.0, 1.5, -1.0, 2.0])
    indices = _indices([0, 1, 2, 3, 4])
    descriptor = _descriptor([[0, 3], [3, 2]])

    _prepare(sparse, active_segment_descriptor=descriptor)
    for segment_id in range(2):
        _apply_exact(sparse, indices, values, segment_descriptor=descriptor, segment_id=segment_id)
    _finish(sparse)
    full._apply_full_active_exact(values, completed_optimizer_steps=0, planned_optimizer_steps=10)

    torch.testing.assert_close(full_p0, sparse_p0)
    torch.testing.assert_close(full_p1, sparse_p1)
    if update_rule == "momentum":
        torch.testing.assert_close(full.momentum_buffers[0], sparse.momentum_buffers[0])
        torch.testing.assert_close(full.momentum_buffers[1], sparse.momentum_buffers[1])


def test_full_active_exact_honours_fatal_latch_without_mutation() -> None:
    applier, p0, p1 = _applier(selector_status=1)
    before = (p0.detach().clone(), p1.detach().clone())

    applier._apply_full_active_exact(
        _values([5.0, 4.0, 3.0, 2.0, 1.0]),
        completed_optimizer_steps=0,
        planned_optimizer_steps=10,
    )

    torch.testing.assert_close(p0, before[0])
    torch.testing.assert_close(p1, before[1])


def test_unsupported_current_slice_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="beta1"):
        _applier(update_rule="adamw")
    with pytest.raises(ValueError, match="weight_decay_mode"):
        _applier(training=_training("sgd", weight_decay=0.1))
    with pytest.raises(ValueError, match="momentum"):
        _applier(optimizer=_optimizer(momentum=0.9))


def test_logical_step_has_no_host_application_ledger() -> None:
    source = inspect.getsource(SparseUpdateApplier)

    assert "application_calls" not in source
    assert "expected_sources" not in source
    assert "already applied" not in source
    assert "Sparse logical step application is incomplete" not in source
    assert "_prepare_logical_step" in source
    assert "_finish_logical_step" in source
