"""Sparse Adam-family update applier behaviour tests."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


from cat.common import CATConfigurationError
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops
from cat.optimisers.adamw import AdamWOptimiser
from cat.optimisers.conditional_adam import ConditionalAdamOptimiser
from cat.options import ConstantSchedule, OptimizerOptions


pytestmark = pytest.mark.cuda


def test_adam_scalar_setup_has_no_coordinate_descriptor() -> None:
    """Construction owns contiguous time storage without coordinate descriptors."""
    applier, _, _ = _adamw()
    assert not hasattr(applier, "_adam_step_descriptors")
    assert applier._adam_step_vector.shape == (2,)
    assert applier._adam_step_vector.dtype == torch.float64
    assert applier._adam_denominators.shape == (2, 2)
    assert all(step.untyped_storage().data_ptr() == applier._adam_step_vector.untyped_storage().data_ptr()
               for step in applier.adam_steps)
    assert [step.storage_offset() for step in applier.adam_steps] == [0, 1]
    assert torch.equal(applier._adam_step_vector, torch.zeros_like(applier._adam_step_vector))


_OPS = (
    "compact_indexed_adamw_update_trusted_",
    "compact_indexed_adamw_update_with_second_moment_trusted_",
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


def _optimizer(**overrides: object) -> OptimizerOptions:
    values: dict[str, object] = {
        "rule": "adamw",
        "learning_rate": 0.1,
        "weight_decay": 0.0,
        "weight_decay_mode": "none",
        "weight_decay_scope": "none",
        "grad_clip_norm": 0.0,
        "grad_clip_scope": "none",
        "momentum": None,
        "beta1": 0.9,
        "beta2": 0.99,
        "eps": 1.0e-8,
        "lr_schedule": ConstantSchedule(),
    }
    values.update(overrides)
    return OptimizerOptions(**values)


def _latch(value: int = 0) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int32, device="cuda")


def _adamw(
    *,
    training: dict[str, object] | None = None,
    optimizer: dict[str, object] | None = None,
    selector_status: int = 0,
    decay_parameter_membership: tuple[bool, bool] = (False, False),
) -> tuple[AdamWOptimiser, torch.nn.Parameter, torch.nn.Parameter]:
    p0, p1 = _params()
    return (
        AdamWOptimiser(
            (("p0", p0), ("p1", p1)),
            training or _training("adamw"),
            optimizer or _optimizer(),
            {"p0": (0, 3), "p1": (3, 5)},
            decay_parameter_membership=decay_parameter_membership,
            parameter_group_records=tuple(
                (name, float(member))
                for name, member in zip(("p0", "p1"), decay_parameter_membership, strict=True)
            ),
            fatal_selector_status=_latch(selector_status),
            fatal_estimator_status=_latch(),
        ),
        p0,
        p1,
    )


def _conditional_adam(
    *,
    training: dict[str, object] | None = None,
    optimizer: dict[str, object] | None = None,
) -> tuple[ConditionalAdamOptimiser, torch.nn.Parameter, torch.nn.Parameter]:
    p0, p1 = _params()
    return (
        ConditionalAdamOptimiser(
            (("p0", p0), ("p1", p1)),
            training or _training("conditional_adam"),
            optimizer or _optimizer(rule="conditional_adam"),
            {"p0": (0, 3), "p1": (3, 5)},
            decay_parameter_membership=(False, False),
            parameter_group_records=(("p0", 0.0), ("p1", 0.0)),
            fatal_selector_status=_latch(),
            fatal_estimator_status=_latch(),
        ),
        p0,
        p1,
    )


def _descriptor(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64, device="cuda")


def _indices(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _values(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def _apply_exact(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    descriptor = kwargs["segment_descriptor"]
    count = int(descriptor[:, 1].sum().item())
    applier.apply_global_native_indexed(
        SimpleNamespace(global_indices=indices, count_device=torch.tensor(count, dtype=torch.int64, device=indices.device), values=values, semantics="materialised"),
        source="exact", semantics=None, **kwargs)

def _apply_dormant(applier: Any, indices: torch.Tensor, values: torch.Tensor | None, semantics: str = "estimated", **kwargs: Any) -> None:
    descriptor = kwargs["segment_descriptor"]
    count = int(descriptor[:, 1].sum().item())
    applier.apply_global_native_indexed(
        SimpleNamespace(global_indices=indices, count_device=torch.tensor(count, dtype=torch.int64, device=indices.device), values=values, semantics=semantics),
        source="estimated", semantics=semantics, **kwargs)


def _prepare(
    applier: AdamWOptimiser | ConditionalAdamOptimiser,
    step: int = 0,
    *,
    estimate_result: object | None = None,
    active_indices: torch.Tensor | None = None,
    active_values: torch.Tensor | None = None,
    active_segment_descriptor: torch.Tensor | None = None,
    dormant_indices: torch.Tensor | None = None,
    dormant_segment_descriptor: torch.Tensor | None = None,
) -> None:
    _load()
    applier._prepare_logical_step(
        step,
        10,
        estimate_result,
        active_indices=active_indices,
        active_values=active_values,
        active_segment_descriptor=active_segment_descriptor,
        dormant_indices=dormant_indices,
        dormant_segment_descriptor=dormant_segment_descriptor,
    )


def _finish(applier: AdamWOptimiser | ConditionalAdamOptimiser) -> None:
    applier._finish_logical_step()


def _complete_remaining_calls(applier: AdamWOptimiser | ConditionalAdamOptimiser) -> None:
    del applier


@pytest.mark.parametrize("rule", ("adamw", "conditional_adam"))
@pytest.mark.parametrize("membership", ((True, False, True), (False, False, False), (True, True, True)))
def test_grouped_applier_uses_persistent_parameter_rows(rule: str, membership: tuple[bool, ...]) -> None:
    """Actual Adam appliers prepare fixed group rows and consume them in exact updates."""
    _load()
    parameters = tuple(torch.nn.Parameter(_values([1.])) for _ in membership)
    optimiser_type = AdamWOptimiser if rule == "adamw" else ConditionalAdamOptimiser
    applier = optimiser_type(
        tuple((f"p{i}", parameter) for i, parameter in enumerate(parameters)),
            _training(rule), _optimizer(rule=rule), {f"p{i}": (i, i + 1) for i in range(3)},
        decay_parameter_membership=membership,
        parameter_group_records=tuple((f"p{i}", float(member)) for i, member in enumerate(membership)),
        fatal_selector_status=_latch(), fatal_estimator_status=_latch(),
    )
    descriptors = _descriptor([[0, 1], [1, 1], [2, 1]])
    _prepare(applier, active_segment_descriptor=descriptors)
    rows = applier._adam_denominators
    assert tuple(rows.shape) == (3, 2) and rows.dtype == torch.float64
    assert applier._adam_group_count == len(set(membership))
    assert set(applier._adam_group_membership.tolist()) == set(range(applier._adam_group_count))
    indices, values = _indices([0, 1, 2]), _values([2., 2., 2.])
    for parameter_id in range(3):
        _apply_exact(applier, indices, values, segment_descriptor=descriptors, segment_id=parameter_id)
    _finish(applier)
    assert applier._adam_denominators is rows
    torch.testing.assert_close(rows, torch.tensor([[.1, .01]] * 3, dtype=torch.float64, device="cuda"))
    for parameter in parameters:
        assert parameter.item() == pytest.approx(.9)
    assert applier.fatal_estimator_status.item() == 0


def test_adamw_materialised_exact_matches_first_step_adam_algebra() -> None:
    applier, p0, p1 = _adamw()
    descriptor = _descriptor([[0, 2], [0, 0]])
    _prepare(applier, active_segment_descriptor=descriptor)

    _apply_exact(applier, _indices([0, 2]), _values([2.0, -4.0]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)

    assert applier.adam_steps[0].item() == pytest.approx(1.0)
    assert applier.adam_steps[1].item() == pytest.approx(1.0)
    assert applier.first_moments[0].detach().tolist() == pytest.approx([0.2, 0.0, -0.4])
    assert applier.second_moments[0].detach().tolist() == pytest.approx([0.04, 0.0, 0.16])
    assert p0.detach().tolist() == pytest.approx([0.9, 2.0, 3.1], abs=1.0e-6)
    assert p1.detach().tolist() == pytest.approx([10.0, 20.0])


def test_adamw_segmented_rule_step_uses_shared_bias_correction() -> None:
    """Separate parameter segments use the same logical Adam step algebra."""

    applier, p0, p1 = _adamw()
    descriptor = _descriptor([[0, 1], [1, 1]])
    _prepare(applier, active_segment_descriptor=descriptor)

    _apply_exact(
        applier,
        _indices([0, 3]),
        _values([2.0, -4.0]),
        segment_descriptor=descriptor,
        segment_id=0,
    )
    _apply_exact(
        applier,
        _indices([0, 3]),
        _values([2.0, -4.0]),
        segment_descriptor=descriptor,
        segment_id=1,
    )
    _finish(applier)

    # m_hat is [2, -4] and v_hat is [4, 16] after first-step correction.
    assert p0.detach().tolist() == pytest.approx([0.9, 2.0, 3.0], abs=1.0e-6)
    assert p1.detach().tolist() == pytest.approx([10.0 + 0.1, 20.0], abs=1.0e-6)
    assert applier.adam_steps[0].item() == pytest.approx(1.0)
    assert applier.adam_steps[1].item() == pytest.approx(1.0)


def test_adamw_positive_decoupled_decay_stays_outside_clipping() -> None:
    """AdamW clips gradients alone and applies configured decay in its update route."""

    applier, p0, _ = _adamw(
        training=_training(
            "adamw",
            weight_decay=0.5,
            grad_clip_norm=0.5,
        ),
        optimizer=_optimizer(
                weight_decay=0.5,
                grad_clip_norm=0.5,
            weight_decay_mode="decoupled",
            weight_decay_scope="active_only",
            grad_clip_scope="exact_only",
        ),
        decay_parameter_membership=(True, True),
    )
    assert applier._clipper is not None
    assert applier._clipper.active_decay_coefficients == (0.0, 0.0)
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
    assert applier._logical_step.clip_scale_active.item() == pytest.approx(0.5 / (2.0 ** 0.5))
    _apply_exact(applier, indices, values, segment_descriptor=descriptor, segment_id=0)
    _finish(applier)

    assert p0.detach().tolist() == pytest.approx([0.85, 1.8, 3.0], abs=1.0e-6)


def test_adam_requires_source_descriptors_before_prepare() -> None:
    """Preparation rejects a transaction without an exact or dormant source."""
    applier, _, _ = _adamw()
    _load()
    with pytest.raises(CATConfigurationError, match="source descriptor"):
        applier._prepare_logical_step(0, 10, None)
    assert applier._logical_step is None


def test_adam_time_native_rejects_invalid_storage() -> None:
    """The scalar preparer validates real persistent state before mutation."""
    applier, _, _ = _adamw()
    _load()
    invalid = (
        torch.zeros(2, dtype=torch.float32, device="cuda"),
        torch.zeros((2, 1), dtype=torch.float64, device="cuda"),
        torch.zeros(2, dtype=torch.float64),
        torch.zeros(4, dtype=torch.float64, device="cuda")[::2],
    )
    for steps in invalid:
        with pytest.raises(RuntimeError):
            torch.ops.CAT.adam_prepare_step_(steps, applier._adam_group_membership,
                applier._adam_group_count, applier.beta1, applier.beta2,
                applier._adam_denominators, 0, applier.fatal_selector_status,
                applier.fatal_estimator_status)
    assert torch.count_nonzero(applier._adam_step_vector).item() == 0


@pytest.mark.parametrize("factory", [_adamw, _conditional_adam])
def test_adam_family_rejects_descriptor_row_count_mismatch_before_launch(
    factory: Callable[
        [],
        tuple[AdamWOptimiser | ConditionalAdamOptimiser, torch.nn.Parameter, torch.nn.Parameter],
    ],
) -> None:
    """Reject Adam-family descriptor tables before parameter mutation."""

    for descriptor in (_descriptor([[0, 1]]), _descriptor([[0, 1], [1, 0], [0, 0]])):
        applier, p0, _ = factory()
        before = p0.detach().clone()

        _prepare(applier, active_segment_descriptor=_descriptor([[0, 1], [0, 0]]))
        prepared_steps = tuple(step.detach().clone() for step in applier.adam_steps)
        with pytest.raises(CATConfigurationError, match=r"\[managed_parameters, 2\]"):
            _apply_exact(applier, _indices([0]), _values([0.5]), segment_descriptor=descriptor, segment_id=0)

        torch.testing.assert_close(p0, before)
        torch.testing.assert_close(applier.adam_steps[0], prepared_steps[0])
        torch.testing.assert_close(applier.adam_steps[1], prepared_steps[1])
        assert applier._logical_step is not None


@pytest.mark.parametrize("factory", [_adamw, _conditional_adam])
def test_adam_family_does_not_keep_a_duplicate_call_ledger(
    factory: Callable[
        [],
        tuple[AdamWOptimiser | ConditionalAdamOptimiser, torch.nn.Parameter, torch.nn.Parameter],
    ],
) -> None:
    applier, p0, p1 = factory()
    source = "estimated" if isinstance(applier, ConditionalAdamOptimiser) else "exact"
    descriptor = _descriptor([[0, 1], [0, 0]])
    compact_indices = _indices([0])
    compact_values = _values([1.0])
    duplicate_indices = _indices([0])
    duplicate_values = _values([9.0])
    conditional_variance = None
    if isinstance(applier, ConditionalAdamOptimiser):
        compact_values = _values([1.0])
        duplicate_values = _values([9.0])
        conditional_variance = _values([0.0])
        _prepare(applier, dormant_segment_descriptor=descriptor)
    else:
        _prepare(applier, active_segment_descriptor=descriptor)

    ( _apply_dormant if source == "estimated" else _apply_exact)(
        applier, compact_indices, compact_values, "estimated" if source == "estimated" else None,
        conditional_variance=conditional_variance,
        segment_descriptor=descriptor,
        segment_id=0,
    )
    before_duplicate = (
        p0.detach().clone(),
        p1.detach().clone(),
        tuple(step.detach().clone() for step in applier.adam_steps),
    )
    ( _apply_dormant if source == "estimated" else _apply_exact)(
        applier, duplicate_indices, duplicate_values, "estimated" if source == "estimated" else None,
        conditional_variance=conditional_variance,
        segment_descriptor=descriptor,
        segment_id=0,
    )

    assert not torch.equal(p0, before_duplicate[0]) or not torch.equal(p1, before_duplicate[1])
    torch.testing.assert_close(applier.adam_steps[0], before_duplicate[2][0])
    torch.testing.assert_close(applier.adam_steps[1], before_duplicate[2][1])
    _finish(applier)


@pytest.mark.parametrize("factory", [_adamw, _conditional_adam])
def test_adam_family_rejects_wrong_source_descriptor_before_mutation(
    factory: Callable[
        [],
        tuple[AdamWOptimiser | ConditionalAdamOptimiser, torch.nn.Parameter, torch.nn.Parameter],
    ],
) -> None:
    applier, p0, p1 = factory()
    active_descriptor = _descriptor([[0, 1], [0, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    _prepare(
        applier,
        active_segment_descriptor=active_descriptor,
        dormant_segment_descriptor=dormant_descriptor,
    )
    before = (
        p0.detach().clone(),
        p1.detach().clone(),
        tuple(step.detach().clone() for step in applier.adam_steps),
    )
    with pytest.raises(CATConfigurationError, match="prepared source alias"):
        _apply_exact(applier, _indices([0]), _values([1.0]), segment_descriptor=dormant_descriptor, segment_id=0)

    torch.testing.assert_close(p0, before[0])
    torch.testing.assert_close(p1, before[1])
    torch.testing.assert_close(applier.adam_steps[0], before[2][0])
    torch.testing.assert_close(applier.adam_steps[1], before[2][1])
    assert applier._logical_step is not None


def test_adam_preparation_preserves_constructor_storage() -> None:
    """A logical update changes time values without replacing scalar storage."""
    applier, _, _ = _adamw()
    steps, denominators = applier._adam_step_vector, applier._adam_denominators
    _prepare(applier, active_segment_descriptor=_descriptor([[0, 0], [0, 0]]))
    _finish(applier)
    assert applier._adam_step_vector is steps
    assert applier._adam_denominators is denominators
    assert steps.tolist() == [1.0, 1.0]


def test_adamw_active_and_dormant_chunks_share_one_prepared_step() -> None:
    applier, p0, _ = _adamw()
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

    assert applier.adam_steps[0].item() == pytest.approx(1.0)
    assert applier.first_moments[0].detach().tolist() == pytest.approx([0.2, 0.0, -0.4])
    assert applier.second_moments[0].detach().tolist() == pytest.approx([0.04, 0.0, 0.16])
    torch.testing.assert_close(
        applier.first_moments[0] / applier._adam_denominators[0, 0],
        _values([2.0, 0.0, -4.0]),
    )
    torch.testing.assert_close(
        applier.second_moments[0] / applier._adam_denominators[0, 1],
        _values([4.0, 0.0, 16.0]),
    )
    assert p0.detach().tolist() == pytest.approx([0.9, 2.0, 3.1], abs=1.0e-6)


def test_adam_update_source_matches_declared_moment_and_bias_equations() -> None:
    source = Path("src/cat/optimisers/base.py").read_text(encoding="utf-8")
    assert 'if update_rule in {"adamw", "conditional_adam"}:' in source
    assert "next_first = previous_first.mul(beta1).add(z, alpha=1.0 - beta1)" in source
    assert "next_second = previous_second.mul(beta2).add(second_input, alpha=1.0 - beta2)" in source
    assert "bias_first = next_first / (1.0 - beta1 ** step)" in source
    assert "bias_second = next_second / (1.0 - beta2 ** step)" in source
    assert "rule_step = bias_first / (bias_second.sqrt() + float(getattr(self, \"eps\")))" in source


def test_adamw_logical_zero_ages_moments_and_can_move_coordinate() -> None:
    applier, p0, _ = _adamw()
    descriptor = _descriptor([[0, 1], [0, 0]])
    _prepare(applier, 0, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([2.0]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)
    after_first = p0.detach().clone()

    _prepare(applier, 1, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, _indices([0]), None, "logical_zero", segment_descriptor=descriptor, segment_id=0)
    _finish(applier)

    assert applier.adam_steps[0].item() == pytest.approx(2.0)
    assert applier.first_moments[0][0].item() == pytest.approx(0.18)
    assert applier.second_moments[0][0].item() == pytest.approx(0.0396)
    assert p0[0].item() < after_first[0].item()


def test_conditional_adam_adds_dormant_conditional_variance_to_second_moment() -> None:
    applier, _, p1 = _conditional_adam()
    descriptor = _descriptor([[0, 0], [0, 1]])
    _prepare(applier, dormant_segment_descriptor=descriptor)

    _apply_dormant(applier, _indices([3]), _values([2.0]), "estimated", conditional_variance=_values([5.0]), segment_descriptor=descriptor, segment_id=1)
    _finish(applier)

    assert applier.second_moments[1].detach().tolist() == pytest.approx([0.09, 0.0])
    assert p1[0].item() == pytest.approx(9.933333, abs=1.0e-5)


def test_conditional_adam_clipping_scales_mean_and_conditional_variance_squared() -> None:
    applier, _, p1 = _conditional_adam(
        training=_training("conditional_adam", grad_clip_norm=1.0),
            optimizer=_optimizer(grad_clip_norm=1.0, grad_clip_scope="exact_plus_estimated_stream", rule="conditional_adam"),
    )
    active_descriptor = _descriptor([[0, 0], [0, 0]])
    dormant_descriptor = _descriptor([[0, 0], [0, 1]])
    estimate = SimpleNamespace(values=_values([2.0]), semantics="estimated")
    _prepare(
        applier,
        estimate_result=estimate,
        active_indices=_indices([]),
        active_values=_values([]),
        active_segment_descriptor=active_descriptor,
        dormant_indices=_indices([3]),
        dormant_segment_descriptor=dormant_descriptor,
    )

    _apply_exact(applier, _indices([]), _values([]), segment_descriptor=active_descriptor, segment_id=0)
    _apply_exact(applier, _indices([]), _values([]), segment_descriptor=active_descriptor, segment_id=1)
    _apply_dormant(
        applier,
        _indices([3]),
        _values([2.0]),
        "estimated",
        conditional_variance=_values([5.0]),
        segment_descriptor=dormant_descriptor,
        segment_id=1,
    )
    _finish(applier)

    assert applier._logical_step is None
    assert p1[0].item() < 10.0
    assert applier.second_moments[1][0].item() == pytest.approx(0.0225, abs=1.0e-6)


def test_conditional_adam_empty_dormant_branch_noops_without_variance() -> None:
    adamw, adamw_p0, adamw_p1 = _adamw()
    conditional, conditional_p0, conditional_p1 = _conditional_adam()

    for applier in (adamw, conditional):
        active_descriptor = _descriptor([[0, 3], [3, 2]])
        _prepare(applier, active_segment_descriptor=active_descriptor)
        shared_indices = _indices([0, 1, 2, 3, 4])
        shared_values = _values([2.0, -1.0, 4.0, 5.0, -3.0])
        _apply_exact(applier, shared_indices, shared_values, segment_descriptor=active_descriptor, segment_id=0)
        _apply_exact(applier, shared_indices, shared_values, segment_descriptor=active_descriptor, segment_id=1)

    _finish(adamw)
    _finish(conditional)

    torch.testing.assert_close(conditional_p0, adamw_p0)
    torch.testing.assert_close(conditional_p1, adamw_p1)
    torch.testing.assert_close(conditional.first_moments[0], adamw.first_moments[0])
    torch.testing.assert_close(conditional.first_moments[1], adamw.first_moments[1])
    torch.testing.assert_close(conditional.second_moments[0], adamw.second_moments[0])
    torch.testing.assert_close(conditional.second_moments[1], adamw.second_moments[1])


def test_conditional_adam_zero_count_estimated_source_accepts_capacity_backed_variance() -> None:
    applier, p0, p1 = _conditional_adam()
    descriptor = _descriptor([[0, 0], [0, 0]])
    indices = _indices([2_000_000, -2_000_000])
    values = _values([float("nan"), float("nan")])
    variance = _values([float("nan"), float("nan")])
    before = (
        p0.detach().clone(),
        p1.detach().clone(),
        tuple(moment.detach().clone() for moment in applier.first_moments),
        tuple(moment.detach().clone() for moment in applier.second_moments),
        applier.fatal_selector_status.detach().clone(),
        applier.fatal_estimator_status.detach().clone(),
    )

    _prepare(applier, dormant_segment_descriptor=descriptor)
    _apply_dormant(applier, indices, values, "estimated", conditional_variance=variance, segment_descriptor=descriptor, segment_id=0)
    _finish(applier)

    torch.testing.assert_close(p0, before[0])
    torch.testing.assert_close(p1, before[1])
    torch.testing.assert_close(applier.first_moments[0], before[2][0])
    torch.testing.assert_close(applier.first_moments[1], before[2][1])
    torch.testing.assert_close(applier.second_moments[0], before[3][0])
    torch.testing.assert_close(applier.second_moments[1], before[3][1])
    torch.testing.assert_close(applier.fatal_selector_status, before[4])
    torch.testing.assert_close(applier.fatal_estimator_status, before[5])

    rejecting, _, _ = _conditional_adam()
    _prepare(rejecting, dormant_segment_descriptor=descriptor)
    with pytest.raises(CATConfigurationError, match="require conditional variance"):
        _apply_dormant(rejecting, indices, values, "estimated", segment_descriptor=descriptor, segment_id=0)


def test_conditional_adam_rejects_missing_variance_and_logical_zero() -> None:
    applier, _, _ = _conditional_adam()
    indices = _indices([3])
    descriptor = _descriptor([[0, 0], [0, 1]])

    _prepare(applier, dormant_segment_descriptor=descriptor)
    with pytest.raises(CATConfigurationError, match="require conditional variance"):
        _apply_dormant(applier, indices, _values([2.0]), "estimated", segment_descriptor=descriptor, segment_id=1)
    assert applier._logical_step is not None
    applier._logical_step = None
    _prepare(applier, 1, dormant_segment_descriptor=descriptor)
    with pytest.raises(CATConfigurationError, match="logical-Zero"):
        _apply_dormant(applier, indices, None, "logical_zero", segment_descriptor=descriptor, segment_id=1)
    assert applier._logical_step is not None


def test_adam_family_rejects_unsupported_current_slice_configuration() -> None:
    _adamw(training=_training("adamw", weight_decay=0.1), optimizer=_optimizer(
        weight_decay=0.1, weight_decay_mode="decoupled", weight_decay_scope="active_only"
    ))
    with pytest.raises(ValueError, match="momentum"):
        _adamw(optimizer=_optimizer(momentum=0.9))


def test_adam_family_fatal_latch_blocks_step_and_mutation() -> None:
    applier, p0, _ = _adamw(selector_status=7)
    before = p0.detach().clone()
    descriptor = _descriptor([[0, 1], [0, 0]])

    _prepare(applier, active_segment_descriptor=descriptor)
    _apply_exact(applier, _indices([0]), _values([5.0]), segment_descriptor=descriptor, segment_id=0)
    _finish(applier)

    assert applier.adam_steps[0].item() == pytest.approx(0.0)
    torch.testing.assert_close(p0, before)
