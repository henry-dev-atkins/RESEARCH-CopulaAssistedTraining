"""Native logical-stream clipping behaviour tests."""

from __future__ import annotations

import os
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


from cat.common import CATConfigurationError
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops
from cat.optimisers.adamw import AdamWOptimiser
from cat.optimisers.base import SparseUpdateApplier
from cat.optimisers.conditional_adam import ConditionalAdamOptimiser
from cat.optimisers.clipping import ClipPreparationContext, LogicalStreamClipper
from cat.optimisers.sgd import SGDOptimiser
from cat.options import ConstantSchedule, OptimizerOptions
from cat.step import CATStep
from experiments.config import (
    LearningRateScheduleConfig,
    OptimizerConfig,
    PrecisionConfig,
    TrainingConfig,
)


pytestmark = pytest.mark.cuda
_OPS = (
    "logical_stream_clip_begin_out",
    "logical_segment_clip_sumsq_out",
    "logical_stream_clip_finalize_out",
    "compact_indexed_sgd_update_trusted_",
    "compact_indexed_adamw_update_trusted_",
    "compact_indexed_adamw_update_with_second_moment_trusted_",
)


def _load() -> None:
    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    require_registered_ops(_OPS)


def test_clipping_is_private_update_preparation() -> None:
    """Clipping has no public CAT lifecycle or optimiser application entry point."""

    optimiser_source = inspect.getsource(SparseUpdateApplier)
    assert "self._prepare_clip_scales" in optimiser_source
    assert not hasattr(SparseUpdateApplier, "prepare_clip_scales")
    assert not any(name.startswith("clip") for name in dir(CATStep))


def test_native_updates_receive_setup_resolved_decay_scalars() -> None:
    """The native update dispatcher passes resolved coefficients and never infers groups."""

    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed)
    assert "effective_weight_decay = self._decay_coefficient" in source
    assert source.count("effective_weight_decay") >= 5
    assert "decay_parameter_membership" not in source


def test_clip_reduction_uses_fp64_norm_and_scale_math() -> None:
    """The native clipping reduction keeps norm, predicate and scale arithmetic in FP64."""

    source = Path("src/cat/kernels/cuda/optimisation.cu").read_text(encoding="utf-8")
    assert "double norm = sqrt(sum)" in source
    assert "double scale = grad_clip_norm / (norm + 1.0e-12)" in source
    assert "isfinite(norm)" in source


def test_clip_segment_reduction_preserves_parallel_fixed_tree() -> None:
    """The segment clip kernel must parallelise leaves without changing tree order."""

    source = Path("src/cat/kernels/cuda/optimisation.cu").read_text(encoding="utf-8")
    segment = source[source.index("__global__ void segment_sumsq_kernel") : source.index("__global__ void clip_finalize_kernel")]
    assert "for (long long leaf = threadIdx.x; leaf < padded_count; leaf += blockDim.x)" in segment
    assert segment.count("__syncthreads();") >= 2
    assert "if (threadIdx.x != 0)" not in segment


def test_reference_clip_reduction_matches_declared_scope_formulas() -> None:
    """The dense reference path preserves the specified FP64 clipping formulas."""

    source = Path("src/experiments/workloads/_reference.py").read_text(encoding="utf-8")
    assert "torch.linalg.vector_norm(\n                span.parameter.grad, ord=2, dtype=torch.float64, out=partial_norms[index]" in source
    assert "torch.linalg.vector_norm(partial_norms, ord=2, dtype=torch.float64, out=total_norm)" in source
    assert "torch.lt(total_norm, float(\"inf\"), out=finite_flag)" in source
    assert "torch.reciprocal(total_norm, out=clip_scale)" in source
    assert "clip_scale.clamp_(max=1.0)" in source
    assert 'if str(optimizer_options.grad_clip_scope) not in {"exact_only", "exact_plus_estimated_stream"}' in source


def _params() -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    return (
        torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cuda")),
        torch.nn.Parameter(torch.tensor([10.0, 20.0], dtype=torch.float32, device="cuda")),
    )


def _training(update_rule: str, *, clip_norm: float = 0.0) -> dict[str, object]:
    return {
        "update_rule": update_rule,
        "learning_rate": 0.1,
        "weight_decay": 0.0,
        "grad_clip_norm": clip_norm,
    }


def _optimizer(update_rule: str, *, clip_norm: float, scope: str = "none") -> OptimizerOptions:
    return OptimizerOptions(
        rule=update_rule,
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=clip_norm,
        grad_clip_scope=scope,
        momentum=None,
        beta1=0.9 if update_rule in {"adamw", "conditional_adam"} else None,
        beta2=0.99 if update_rule in {"adamw", "conditional_adam"} else None,
        eps=1.0e-8 if update_rule in {"adamw", "conditional_adam"} else None,
        lr_schedule=ConstantSchedule(),
    )


def _latch(value: int = 0) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int32, device="cuda")


def _descriptor(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64, device="cuda")


def _indices(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _values(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def _apply_exact(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    applier.apply_global_native_indexed(
        SimpleNamespace(global_indices=indices,
                        count_device=torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device),
                        values=values, semantics="materialised"),
        source="exact", semantics=None, **kwargs)

def _apply_dormant(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    applier.apply_global_native_indexed(
        SimpleNamespace(global_indices=indices,
                        count_device=torch.tensor(indices.numel(), dtype=torch.int64, device=indices.device),
                        values=values, semantics=semantics),
        source="estimated", semantics=semantics, **kwargs)

def _applier(
    update_rule: str, *, clip_norm: float, scope: str
) -> tuple[SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser, torch.nn.Parameter, torch.nn.Parameter]:
    p0, p1 = _params()
    optimiser_cls = {
        "sgd": SGDOptimiser,
        "adamw": AdamWOptimiser,
        "conditional_adam": ConditionalAdamOptimiser,
    }[update_rule]
    applier = optimiser_cls(
        (("p0", p0), ("p1", p1)),
        _training(update_rule, clip_norm=clip_norm),
        _optimizer(update_rule, clip_norm=clip_norm, scope=scope),
        {"p0": (0, 3), "p1": (3, 5)},
        decay_parameter_membership=(False, False),
        fatal_selector_status=_latch(),
        fatal_estimator_status=_latch(),
    )
    return applier, p0, p1


def _apply_exact_noop(applier: SGDOptimiser | AdamWOptimiser | ConditionalAdamOptimiser, segment_id: int) -> None:
    """Apply one required zero-row exact call for a managed segment."""

    descriptor = applier._logical_step.source_descriptors["exact"]
    _apply_exact(
        applier, _indices([]), _values([]),
        segment_descriptor=descriptor,
        segment_id=segment_id,
    )


def _apply_estimated_noop(applier: SGDOptimiser | AdamWOptimiser, segment_id: int) -> None:
    """Apply one required zero-row dormant call for SGD or AdamW."""

    descriptor = applier._logical_step.source_descriptors["estimated"]
    _apply_dormant(
        applier, _indices([]), None, "logical_zero",
        segment_descriptor=descriptor,
        segment_id=segment_id,
    )


def _apply_conditional_estimated_noop(applier: ConditionalAdamOptimiser, segment_id: int) -> None:
    """Apply one zero-row ConditionalAdam dormant call with variance."""

    descriptor = applier._logical_step.source_descriptors["estimated"]
    _apply_dormant(
        applier, _indices([]), _values([]), "estimated",
        conditional_variance=_values([]),
        segment_descriptor=descriptor,
        segment_id=segment_id,
    )


def test_zero_clip_keeps_unit_scale_without_clip_context() -> None:
    applier, _, _ = _applier("sgd", clip_norm=0.0, scope="none")
    descriptor = _descriptor([[0, 0], [0, 0]])

    assert applier._clipper is None
    assert not hasattr(applier, "clip_partial_sums")
    applier._prepare_logical_step(0, 10, None, active_segment_descriptor=descriptor)

    assert applier._logical_step is not None
    assert applier._logical_step.clip_scale_active.data_ptr() == applier._unit_clip_scale.data_ptr()
    assert applier._logical_step.clip_scale_dormant.data_ptr() == applier._unit_clip_scale.data_ptr()


def test_positive_clip_allocates_padded_fp64_tree_workspace() -> None:
    """Reserve enough setup-owned storage for segment and outer reductions."""

    applier, _, _ = _applier("sgd", clip_norm=1.0, scope="exact_only")

    assert applier._clipper is not None
    assert applier._clipper.clip_partial_sums.shape == (4,)
    assert applier._clipper.clip_partial_sums.dtype is torch.float64
    assert applier._clipper.clip_scale_active.dtype is torch.float64
    assert applier._clipper.clip_scale_dormant.dtype is torch.float64
    assert applier._clipper.workspace.dtype is torch.uint8
    assert applier._clipper.workspace.numel() == 4 * torch.finfo(torch.float64).bits // 8


def test_clip_partial_slots_pad_outer_tree_and_zero_excluded_dormancy() -> None:
    """The 2P partial vector keeps dormant slots zero and pads the outer tree."""

    _load()
    parameters = tuple(
        torch.nn.Parameter(torch.tensor([value], dtype=torch.float32, device="cuda"))
        for value in (1.0, 2.0, 3.0)
    )
    records = tuple(
        SimpleNamespace(parameter=parameter, flat_start=index, flat_stop=index + 1)
        for index, parameter in enumerate(parameters)
    )
    clipper = LogicalStreamClipper(
        records,
        clip_norm=10.0,
        scope="exact_only",
        fatal_selector_status=_latch(),
        fatal_estimator_status=_latch(),
    )
    clipper.prepare(
        ClipPreparationContext(
            active_indices=torch.arange(3, dtype=torch.int64, device="cuda"),
            active_segment_descriptor=torch.tensor(
                [[0, 1], [1, 1], [2, 1]], dtype=torch.int64, device="cuda"
            ),
            dormant_indices=None,
            dormant_segment_descriptor=None,
        ),
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="cuda"),
        None,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(
        clipper.clip_partial_sums,
        torch.tensor([1.0, 0.0, 4.0, 0.0, 9.0, 0.0], dtype=torch.float64, device="cuda"),
    )
    assert clipper.workspace.numel() == 8 * torch.finfo(torch.float64).bits // 8


def test_exact_only_native_clip_scales_active_stream_and_leaves_dormant_unit() -> None:
    _load()
    applier, p0, _ = _applier("sgd", clip_norm=2.5, scope="exact_only")
    active_indices = _indices([0, 2])
    active_values = _values([3.0, 4.0])
    active_descriptor = _descriptor([[0, 2], [0, 0]])
    before_values = active_values.detach().clone()

    applier._prepare_logical_step(
        0,
        10,
        None,
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=active_descriptor,
    )
    assert applier._logical_step is not None
    torch.cuda.synchronize()

    assert applier._logical_step.clip_scale_active.item() == pytest.approx(0.5)
    assert applier._logical_step.clip_scale_dormant.item() == pytest.approx(1.0)
    torch.testing.assert_close(
        applier._clipper.clip_partial_sums,
        torch.tensor([25.0, 0.0, 0.0, 0.0], dtype=torch.float64, device="cuda"),
    )
    torch.testing.assert_close(active_values, before_values)
    _apply_exact(applier, active_indices, _values([3.0, 4.0]),
        segment_descriptor=active_descriptor,
        segment_id=0,
    )
    applier._finish_logical_step()
    torch.cuda.synchronize()

    assert p0.detach().tolist() == pytest.approx([0.85, 2.0, 2.8])


def test_logical_zero_dormant_clip_skips_indices_values_and_parameter_reads() -> None:
    """Zero dormant clipping returns an exact zero partial without dormant data reads."""

    _load()
    applier, p0, p1 = _applier("sgd", clip_norm=1.0, scope="exact_plus_estimated_stream")
    active_indices = _indices([0])
    active_values = _values([1.0])
    dormant_indices = _indices([999])
    active_descriptor = _descriptor([[0, 1], [0, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    estimate = SimpleNamespace(values=None, semantics="logical_zero")

    applier._prepare_logical_step(
        0,
        10,
        estimate,
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=active_descriptor,
        dormant_indices=dormant_indices,
        dormant_segment_descriptor=dormant_descriptor,
    )
    torch.cuda.synchronize()

    assert int(applier.fatal_selector_status.item()) == 0
    assert int(applier.fatal_estimator_status.item()) == 0
    torch.testing.assert_close(
        applier._clipper.clip_partial_sums[1],
        torch.tensor(0.0, dtype=torch.float64, device="cuda"),
    )
    torch.testing.assert_close(p1, torch.tensor([10.0, 20.0], device="cuda"))
    applier._logical_step = None
    del p0, active_values


def test_native_update_processes_only_the_selected_counted_segment() -> None:
    """A counted update for one parameter cannot mutate the other parameter segment."""

    _load()
    applier, p0, p1 = _applier("sgd", clip_norm=0.0, scope="none")
    descriptor = _descriptor([[0, 0], [0, 1]])
    active_indices = _indices([3])
    active_values = _values([2.0])
    before_p0 = p0.detach().clone()
    before_p1 = p1.detach().clone()
    before_values = active_values.detach().clone()

    applier._prepare_logical_step(
        0,
        1,
        SimpleNamespace(values=None, semantics="estimated"),
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=descriptor,
    )
    _apply_exact(
        applier,
        active_indices,
        active_values,
        segment_descriptor=descriptor,
        segment_id=1,
    )
    applier._finish_logical_step()
    torch.cuda.synchronize()

    torch.testing.assert_close(p0, before_p0)
    torch.testing.assert_close(p1[1:], before_p1[1:])
    torch.testing.assert_close(active_values, before_values)
    assert float(p1[0].item()) == pytest.approx(float(before_p1[0].item()) - 0.2)


def test_clip_preparation_does_not_mutate_inputs_or_parameters() -> None:
    """Scale preparation leaves source values, estimates and parameters unchanged."""

    _load()
    applier, p0, p1 = _applier("sgd", clip_norm=6.5, scope="exact_plus_estimated_stream")
    active_indices = _indices([0, 2])
    dormant_indices = _indices([3])
    active_values = _values([3.0, 4.0])
    dormant_values = _values([12.0])
    active_descriptor = _descriptor([[0, 2], [0, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    estimate = SimpleNamespace(values=dormant_values, semantics="estimated")
    before = (p0.detach().clone(), p1.detach().clone(), active_values.clone(), dormant_values.clone())

    applier._prepare_logical_step(
        0,
        10,
        estimate,
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=active_descriptor,
        dormant_indices=dormant_indices,
        dormant_segment_descriptor=dormant_descriptor,
    )
    torch.cuda.synchronize()

    for actual, expected in zip(
        (p0, p1, active_values, dormant_values), before, strict=True
    ):
        torch.testing.assert_close(actual, expected)
    applier._logical_step = None


def test_exact_plus_estimated_stream_uses_one_scale_for_active_and_dormant() -> None:
    _load()
    applier, p0, p1 = _applier("sgd", clip_norm=6.5, scope="exact_plus_estimated_stream")
    active_indices = _indices([0, 2])
    dormant_indices = _indices([3])
    active_values = _values([3.0, 4.0])
    dormant_values = _values([12.0])
    active_descriptor = _descriptor([[0, 2], [0, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    estimate = SimpleNamespace(
        values=dormant_values,
        semantics="estimated",
    )

    applier._prepare_logical_step(
        0,
        10,
        estimate,
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=active_descriptor,
        dormant_indices=dormant_indices,
        dormant_segment_descriptor=dormant_descriptor,
    )
    assert applier._logical_step is not None
    torch.cuda.synchronize()

    assert applier._logical_step.clip_scale_active.item() == pytest.approx(0.5)
    assert applier._logical_step.clip_scale_dormant.item() == pytest.approx(0.5)
    _apply_exact(applier, active_indices, active_values,
        segment_descriptor=active_descriptor,
        segment_id=0,
    )
    _apply_exact_noop(applier, 1)
    _apply_dormant(applier, dormant_indices, dormant_values, "estimated",
        segment_descriptor=dormant_descriptor,
        segment_id=1,
    )
    _apply_estimated_noop(applier, 0)
    applier._finish_logical_step()
    torch.cuda.synchronize()

    assert p0.detach().tolist() == pytest.approx([0.85, 2.0, 2.8])
    assert p1.detach().tolist() == pytest.approx([9.4, 20.0])


@pytest.mark.parametrize(
    ("update_rule", "scope"),
    (
        ("sgd", "exact_only"),
        ("adamw", "exact_only"),
        ("conditional_adam", "exact_plus_estimated_stream"),
    ),
)
def test_positive_clip_requires_native_context(update_rule: str, scope: str) -> None:
    _load()
    applier, _, _ = _applier(update_rule, clip_norm=1.0, scope=scope)
    with pytest.raises(CATConfigurationError, match="requires active indices"):
        applier._prepare_logical_step(0, 10, None)


@pytest.mark.parametrize(
    ("update_rule", "scope"),
    (
        ("sgd", "exact_only"),
        ("adamw", "exact_only"),
        ("conditional_adam", "exact_plus_estimated_stream"),
    ),
)
def test_positive_clip_is_reachable_through_normal_optimiser_constructors(
    update_rule: str, scope: str
) -> None:
    _load()
    applier, _, _ = _applier(update_rule, clip_norm=1.0, scope=scope)
    active_indices = _indices([] if scope == "exact_plus_estimated_stream" else [0])
    active_values = _values([1.0, 0.0, 0.0, 0.0, 0.0])
    active_compact_values = _values([] if scope == "exact_plus_estimated_stream" else [1.0])
    active_descriptor = _descriptor([[0, active_indices.numel()], [active_indices.numel(), 0]])
    estimate = None
    dormant_indices = None
    dormant_descriptor = None
    if scope == "exact_plus_estimated_stream":
        dormant_indices = _indices([3])
        estimate = SimpleNamespace(values=_values([1.0]), semantics="estimated")
        dormant_descriptor = _descriptor([[0, 0], [0, 1]])

    applier._prepare_logical_step(
        0,
        10,
        estimate,
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=active_descriptor,
        dormant_indices=dormant_indices,
        dormant_segment_descriptor=dormant_descriptor,
    )
    torch.cuda.synchronize()

    assert applier._logical_step is not None
    assert applier._logical_step.clip_scale_active.item() <= 1.0
    if update_rule == "conditional_adam":
        _apply_exact_noop(applier, 0)
        _apply_exact_noop(applier, 1)
        _apply_conditional_estimated_noop(applier, 0)
        _apply_conditional_estimated_noop(applier, 1)
    else:
        _apply_exact(applier, active_indices, active_compact_values,
            segment_descriptor=active_descriptor,
            segment_id=0,
        )
        _apply_exact_noop(applier, 1)
    applier._finish_logical_step()


def test_apply_global_uses_native_clipped_path() -> None:
    _load()
    applier, p0, _ = _applier("sgd", clip_norm=1.0, scope="exact_only")
    indices = _indices([0])
    values = _values([5.0, 0.0, 0.0, 0.0, 0.0])
    descriptor = _descriptor([[0, 1], [1, 0]])
    applier._prepare_logical_step(
        0,
        10,
        None,
        active_indices=indices,
        active_values=values,
        active_segment_descriptor=descriptor,
    )

    _apply_exact(applier, indices, _values([5.0]), segment_descriptor=descriptor, segment_id=0)
    _apply_exact_noop(applier, 1)
    applier._finish_logical_step()
    torch.cuda.synchronize()

    assert p0.detach().tolist() == pytest.approx([0.9, 2.0, 3.0])


def test_nonfinite_clip_input_sets_status_9_and_later_native_updates_noop() -> None:
    _load()
    applier, p0, _ = _applier("adamw", clip_norm=1.0, scope="exact_only")
    before = p0.detach().clone()
    descriptor = _descriptor([[0, 1], [1, 0]])

    applier._prepare_logical_step(
        0,
        10,
        None,
        active_indices=_indices([0]),
        active_values=_values([float("inf"), 0.0, 0.0, 0.0, 0.0]),
        active_segment_descriptor=descriptor,
    )
    torch.cuda.synchronize()

    assert applier.fatal_estimator_status.item() == 9
    assert applier.adam_steps[0].item() == pytest.approx(0.0)
    _apply_exact(applier, _indices([0]), _values([5.0]),
        segment_descriptor=descriptor,
        segment_id=0,
    )
    _apply_exact_noop(applier, 1)
    applier._finish_logical_step()
    torch.cuda.synchronize()

    torch.testing.assert_close(p0, before)


def test_native_clip_physical_norm_flops_non_power_of_two_segments() -> None:
    _load()
    selector_status = _latch()
    estimator_status = _latch()
    partial_sums = torch.empty(6, dtype=torch.float64, device="cuda")
    scale_active = torch.ones((), dtype=torch.float64, device="cuda")
    scale_dormant = torch.ones((), dtype=torch.float64, device="cuda")
    physical_norm_flops = torch.zeros((), dtype=torch.int64, device="cuda")
    workspace = torch.empty(8 * 8, dtype=torch.uint8, device="cuda")
    torch.ops.CAT.logical_stream_clip_begin_out(
        selector_status, estimator_status, partial_sums, scale_active, scale_dormant,
        physical_norm_flops,
    )
    parameter = torch.arange(8, dtype=torch.float32, device="cuda")
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    before = values.clone()
    for slot, count in ((0, 3), (2, 5), (4, 0)):
        descriptor = _descriptor([[0, count]])
        torch.ops.CAT.logical_segment_clip_sumsq_out(
            parameter, _indices(list(range(count))), values[:count], 0, 8, 0.0, False,
            descriptor, 0, slot, selector_status, estimator_status, partial_sums,
            workspace, physical_norm_flops,
        )
    torch.ops.CAT.logical_stream_clip_finalize_out(
        1.0, 2, selector_status, estimator_status, partial_sums, scale_active,
        scale_dormant, workspace, physical_norm_flops,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert physical_norm_flops.item() == 26
    torch.testing.assert_close(values, before)


def test_native_clip_zero_width_has_zero_physical_norm_flops() -> None:
    _load()
    selector_status = _latch()
    estimator_status = _latch()
    partial_sums = torch.empty(2, dtype=torch.float64, device="cuda")
    scale_active = torch.zeros((), dtype=torch.float64, device="cuda")
    scale_dormant = torch.zeros((), dtype=torch.float64, device="cuda")
    physical_norm_flops = torch.zeros((), dtype=torch.int64, device="cuda")
    workspace = torch.empty(2 * 8, dtype=torch.uint8, device="cuda")
    torch.ops.CAT.logical_stream_clip_begin_out(
        selector_status, estimator_status, partial_sums, scale_active, scale_dormant,
        physical_norm_flops,
    )
    torch.ops.CAT.logical_segment_clip_sumsq_out(
        torch.ones(1, dtype=torch.float32, device="cuda"), _indices([]), _values([]),
        0, 1, 0.0, False, _descriptor([[0, 0]]), 0, 0, selector_status,
        estimator_status, partial_sums, workspace, physical_norm_flops,
    )
    torch.ops.CAT.logical_stream_clip_finalize_out(
        1.0, 1, selector_status, estimator_status, partial_sums, scale_active,
        scale_dormant, workspace, physical_norm_flops,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert physical_norm_flops.item() == 0
    assert scale_active.item() == 1.0
    assert scale_dormant.item() == 1.0


def test_conditional_adam_scales_dormant_update_and_variance_second_moment() -> None:
    _load()
    applier, _, p1 = _applier("conditional_adam", clip_norm=1.0, scope="exact_plus_estimated_stream")
    values = _values([0.0, 0.0, 0.0, 2.0, 0.0])
    dormant_indices = _indices([3])
    dormant_values = _values([2.0])
    dormant_variance = _values([5.0])
    before_dormant_values = dormant_values.detach().clone()
    before_dormant_variance = dormant_variance.detach().clone()
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    active_descriptor = _descriptor([[0, 0], [0, 0]])
    estimate = SimpleNamespace(
        values=dormant_values,
        semantics="estimated",
    )

    applier._prepare_logical_step(
        0,
        10,
        estimate,
        active_indices=_indices([]),
        active_values=values,
        active_segment_descriptor=active_descriptor,
        dormant_indices=dormant_indices,
        dormant_segment_descriptor=dormant_descriptor,
    )
    _apply_exact_noop(applier, 0)
    _apply_exact_noop(applier, 1)
    _apply_conditional_estimated_noop(applier, 0)
    _apply_dormant(applier, dormant_indices, dormant_values, "estimated",
        conditional_variance=dormant_variance,
        segment_descriptor=dormant_descriptor,
        segment_id=1,
    )
    applier._finish_logical_step()
    torch.cuda.synchronize()

    torch.testing.assert_close(dormant_values, before_dormant_values)
    torch.testing.assert_close(dormant_variance, before_dormant_variance)
    expected_scale = 0.5
    expected_second = 0.01 * expected_scale * expected_scale * (2.0 * 2.0 + 5.0)
    assert applier.second_moments[1][0].item() == pytest.approx(expected_second)
    assert p1[0].item() == pytest.approx(9.933333, abs=1.0e-5)


def test_native_full_control_exact_plus_clipping_has_no_dormant_source(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Real dense-control preparation clips identity values without dormant calls."""
    from experiments.workloads._reference import (
        _baseline_geometry, apply_native_full_control, build_native_full_control_state)
    _load()
    model = torch.nn.Linear(3, 4, device="cuda")
    schedule = LearningRateScheduleConfig(kind="constant")
    config = SimpleNamespace(
        training=TrainingConfig(
            epochs=1,
            max_steps=2,
            validation_max_batches=1,
            loss="cross_entropy",
            allow_tf32=False,
            deterministic_algorithms=True,
            precision=PrecisionConfig(policy="fp32"),
            snapshot_role="none",
            snapshot_epochs=None,
            update_rule="sgd",
            rule="sgd",
            learning_rate=0.1,
            weight_decay=0.0,
            grad_clip_norm=0.7,
            lr_schedule=schedule,
        ),
        optimizer=OptimizerConfig(
            rule="sgd",
            learning_rate=0.1,
            weight_decay=0.0,
            grad_clip_norm=0.7,
            grad_clip_scope="exact_plus_estimated_stream",
            weight_decay_mode="none",
            weight_decay_scope="none",
            lr_schedule=schedule,
        ),
        use_case=SimpleNamespace(name="linear", protocol_id="linear"),
    )
    geometry = _baseline_geometry(model, config, model_name="linear")
    state = build_native_full_control_state(config, model, geometry)
    exact = torch.linspace(-2., 3., 16, device="cuda")
    before = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    original = state.optimizer_applier._prepare_logical_step
    sources = []

    def prepare(*args: Any, **kwargs: Any) -> None:
        """Observe source declarations after real preparation."""
        original(*args, **kwargs)
        sources.append(tuple(state.optimizer_applier._logical_step.source_descriptors))

    monkeypatch.setattr(state.optimizer_applier, "_prepare_logical_step", prepare)
    apply_native_full_control(state, exact, completed_optimizer_steps=0, planned_optimizer_steps=2)
    torch.cuda.synchronize()
    scale = torch.minimum(torch.ones((), device="cuda", dtype=torch.float64),
                          0.7 / (exact.double().square().sum().sqrt() + 1.e-12))
    after = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    torch.testing.assert_close(after, before - 0.1 * (exact.double() * scale).float())
    torch.testing.assert_close(state.optimizer_applier._clipper.clip_scale_active, scale)
    torch.testing.assert_close(state.optimizer_applier._clipper.clip_scale_dormant, scale)
    assert sources == [("exact",)]
    assert state.optimizer_applier._logical_step is None
    assert state.fatal_estimator_status.item() == 0


@pytest.mark.parametrize("offset,count", [(0, 2), (5, 0), (-1, 1), (0, 3),
                                          (2**63-1, 2), (1, 2**63-1), (4, 2)])
@pytest.mark.parametrize("preset", [0, 7])
def test_native_clip_parameter_workspace_rejects_oversized_segment(
        offset: int, count: int, preset: int) -> None:
    """Parameter-local workspace admits valid counts and rejects overflow before writes."""
    _load()
    indices = _indices([3, 4, -999, -999, -999])
    values = _values([3., 4., float("nan"), float("nan"), float("nan")])
    partial = torch.full((2,), 23., dtype=torch.float64, device="cuda")
    workspace = torch.full((16,), 91, dtype=torch.uint8, device="cuda")
    flops = torch.full((), 19, dtype=torch.int64, device="cuda")
    status = _latch(preset)
    torch.ops.CAT.logical_segment_clip_sumsq_out(
        _values([1., 2.]), indices, values, 3, 5, 0., False,
        _descriptor([[offset, count]]), 0, 0, _latch(), status, partial, workspace, flops)
    torch.cuda.synchronize()
    valid = (offset, count) in ((0, 2), (5, 0))
    assert status.item() == (preset or (0 if valid else 9))
    if preset or not valid:
        assert partial.tolist() == [23., 23.]
        assert workspace.tolist() == [91] * 16
        assert flops.item() == 19
    else:
        assert partial.tolist() == [25. if count else 0., 23.]
    with pytest.raises(RuntimeError, match="workspace"):
        torch.ops.CAT.logical_segment_clip_sumsq_out(
            _values([1., 2.]), indices, values, 3, 5, 0., False,
            _descriptor([[0, 2]]), 0, 0, _latch(), _latch(), partial, workspace[:8], flops)
