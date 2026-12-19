"""Native descriptor-counted optimiser update tests."""

from __future__ import annotations

import os

import pytest
import torch

from cat.options import ConstantSchedule, OptimizerOptions
from cat.optimisers.sgd import SGDOptimiser
from cat.kernels.build import ensure_lowrank_extension_loaded
from cat.kernels.registration import require_registered_ops


pytestmark = pytest.mark.cuda

_OPS = (
    "adam_prepare_step_",
    "compact_indexed_sgd_update_trusted_",
    "compact_indexed_momentum_update_trusted_",
    "compact_indexed_adamw_update_trusted_",
    "compact_indexed_adamw_update_with_second_moment_trusted_",
)


def _load() -> None:
    ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    require_registered_ops(_OPS)


def _descriptor(rows: list[list[int]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64, device="cuda")


def _indices(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _values(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def _denominators(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64, device="cuda")


def _status() -> torch.Tensor:
    return torch.zeros((), dtype=torch.int32, device="cuda")


def _clip_one() -> torch.Tensor:
    return torch.ones((), dtype=torch.float64, device="cuda")


def _optimizer_options(*, grad_clip_norm: float = 0.0, grad_clip_scope: str = "none") -> OptimizerOptions:
    """Build the current typed SGD options used by the native update tests."""

    return OptimizerOptions(
        rule="sgd",
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=grad_clip_norm,
        grad_clip_scope=grad_clip_scope,
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=ConstantSchedule(),
    )


@pytest.mark.parametrize("ordinal", (0, 7, 2**53 - 1))
def test_adam_preparation_distributes_three_group_pairs(ordinal: int) -> None:
    """Three actual groups share their pairs across persistent FP64 parameter rows."""
    _load()
    steps = torch.full((6,), float(ordinal), dtype=torch.float64, device="cuda")
    groups = _indices([2, 0, 1, 2, 1, 0])
    denominators = torch.full((6, 2), -17., dtype=torch.float64, device="cuda")
    selector, estimator = _status(), _status()
    torch.ops.CAT.adam_prepare_step_(steps, groups, 3, .9, .99, denominators,
                                     ordinal, selector, estimator)
    assert selector.item() == estimator.item() == 0
    assert steps.tolist() == [float(ordinal + 1)] * 6
    expected = _denominators([1. - .9 ** (ordinal + 1), 1. - .99 ** (ordinal + 1)])
    torch.testing.assert_close(denominators, expected.expand(6, 2))


def test_adam_preparation_keeps_shared_group_members_on_one_successful_count() -> None:
    """One preparation advances each member once and writes one pair per shared group."""
    _load()
    steps = torch.zeros(4, dtype=torch.float64, device="cuda")
    groups = _indices([0, 1, 0, 1])
    denominators = torch.full((4, 2), -1.0, dtype=torch.float64, device="cuda")
    selector, estimator = _status(), _status()

    torch.ops.CAT.adam_prepare_step_(
        steps, groups, 2, .9, .99, denominators, 0, selector, estimator
    )
    torch.cuda.synchronize()

    assert steps.tolist() == [1.0, 1.0, 1.0, 1.0]
    torch.testing.assert_close(denominators[0], denominators[2])
    torch.testing.assert_close(denominators[1], denominators[3])


def test_adam_preparation_has_no_fabricated_coordinate_update_inputs() -> None:
    """Adam time preparation receives only scalar step and group metadata."""
    _load()
    source = torch.ops.CAT.adam_prepare_step_.__doc__ or ""
    assert "descriptor" not in source.lower()
    assert "indices" not in source.lower()


@pytest.mark.parametrize("case", ("stale", "fractional", "nan", "infinite", "negative_group",
                                  "large_group", "selector_latch", "estimator_latch"))
def test_adam_preparation_failure_preserves_all_state(case: str) -> None:
    """Invalid prior metadata and preset latches preserve step and denominator bytes."""
    _load()
    steps = torch.full((6,), 2., dtype=torch.float64, device="cuda")
    groups = _indices([0, 1, 2, 0, 1, 2])
    denominators = torch.arange(12, dtype=torch.float64, device="cuda").reshape(6, 2)
    selector, estimator = _status(), _status()
    if case in {"stale", "fractional", "nan", "infinite"}:
        steps[-1] = {"stale": 1., "fractional": 2.5, "nan": float("nan"),
                     "infinite": float("inf")}[case]
    elif case in {"negative_group", "large_group"}:
        groups[-1] = -1 if case == "negative_group" else 3
    elif case == "selector_latch":
        selector.fill_(17)
    else:
        estimator.fill_(19)
    before = [tensor.view(torch.uint8).clone() for tensor in (steps, denominators)]
    torch.ops.CAT.adam_prepare_step_(steps, groups, 3, .9, .99, denominators, 2,
                                     selector, estimator)
    for tensor, snapshot in zip((steps, denominators), before, strict=True):
        assert torch.equal(tensor.view(torch.uint8), snapshot)
    assert estimator.item() == (0 if case == "selector_latch" else 19 if case == "estimator_latch" else 320)


def test_native_sgd_materialised_matches_coordinate_addressed_tensor_rule() -> None:
    _load()
    param = _values([1.0, 2.0, 3.0])
    selector_status = _status()
    estimator_status = _status()

    torch.ops.CAT.compact_indexed_sgd_update_trusted_(
        param,
        _indices([0, 2]),
        _values([0.5, 1.0]),
        0,
        3,
        0.1,
        0.0,
        _clip_one(),
        selector_status,
        estimator_status,
        _descriptor([[0, 2]]),
        0,
        False,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert param.tolist() == pytest.approx([0.95, 2.0, 2.9])


def test_native_momentum_logical_zero_decays_state_and_moves_coordinate() -> None:
    _load()
    param = _values([1.0, 2.0, 3.0])
    momentum_buf = torch.zeros_like(param)
    selector_status = _status()
    estimator_status = _status()
    descriptor = _descriptor([[0, 1]])

    torch.ops.CAT.compact_indexed_momentum_update_trusted_(
        param,
        momentum_buf,
        _indices([0]),
        _values([2.0]),
        0,
        3,
        0.1,
        0.9,
        0.0,
        _clip_one(),
        selector_status,
        estimator_status,
        descriptor,
        0,
        False,
    )
    torch.ops.CAT.compact_indexed_momentum_update_trusted_(
        param,
        momentum_buf,
        _indices([0]),
        torch.empty(0, dtype=torch.float32, device="cuda"),
        0,
        3,
        0.1,
        0.9,
        0.0,
        _clip_one(),
        selector_status,
        estimator_status,
        descriptor,
        0,
        True,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert momentum_buf.tolist() == pytest.approx([1.8, 0.0, 0.0])
    assert param.tolist() == pytest.approx([0.62, 2.0, 3.0])


def test_native_adamw_materialised_matches_first_step() -> None:
    _load()
    param = _values([1.0, 2.0, 3.0])
    exp_avg = torch.zeros_like(param)
    exp_avg_sq = torch.zeros_like(param)
    step = torch.ones((), dtype=torch.float64, device="cuda")
    denominators = _denominators([0.1, 0.01])
    selector_status = _status()
    estimator_status = _status()

    torch.ops.CAT.compact_indexed_adamw_update_trusted_(
        param,
        exp_avg,
        exp_avg_sq,
        step,
        denominators,
        _indices([0, 2]),
        _values([2.0, -4.0]),
        0,
        3,
        0.1,
        0.0,
        0.9,
        0.99,
        1.0e-8,
        _clip_one(),
        selector_status,
        estimator_status,
        _descriptor([[0, 2]]),
        0,
        False,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert step.item() == pytest.approx(1.0)
    assert exp_avg.tolist() == pytest.approx([0.2, 0.0, -0.4])
    assert exp_avg_sq.tolist() == pytest.approx([0.04, 0.0, 0.16])
    assert param.tolist() == pytest.approx([0.9, 2.0, 3.1], abs=1.0e-6)


def test_native_conditional_adam_adds_variance_to_second_moment() -> None:
    _load()
    param = _values([10.0, 20.0])
    exp_avg = torch.zeros_like(param)
    exp_avg_sq = torch.zeros_like(param)
    step = torch.ones((), dtype=torch.float64, device="cuda")
    denominators = _denominators([0.1, 0.01])
    selector_status = _status()
    estimator_status = _status()

    torch.ops.CAT.compact_indexed_adamw_update_with_second_moment_trusted_(
        param,
        exp_avg,
        exp_avg_sq,
        step,
        denominators,
        _indices([3]),
        _values([2.0]),
        _values([5.0]),
        3,
        5,
        0.1,
        0.0,
        0.9,
        0.99,
        1.0e-8,
        _clip_one(),
        selector_status,
        estimator_status,
        _descriptor([[0, 1]]),
        0,
        False,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert exp_avg_sq.tolist() == pytest.approx([0.09, 0.0])
    assert param[0].item() == pytest.approx(9.933333, abs=1.0e-5)


def test_native_conditional_adam_exact_path_uses_standard_adam_op() -> None:
    _load()
    param = _values([1.0, 2.0, 3.0])
    exp_avg = torch.zeros_like(param)
    exp_avg_sq = torch.zeros_like(param)
    step = torch.ones((), dtype=torch.float64, device="cuda")
    denominators = _denominators([0.1, 0.01])
    selector_status = _status()
    estimator_status = _status()

    torch.ops.CAT.compact_indexed_adamw_update_trusted_(
        param,
        exp_avg,
        exp_avg_sq,
        step,
        denominators,
        _indices([0, 2]),
        _values([2.0, -4.0]),
        0,
        3,
        0.1,
        0.0,
        0.9,
        0.99,
        1.0e-8,
        _clip_one(),
        selector_status,
        estimator_status,
        _descriptor([[0, 2]]),
        0,
        False,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert exp_avg.tolist() == pytest.approx([0.2, 0.0, -0.4])
    assert exp_avg_sq.tolist() == pytest.approx([0.04, 0.0, 0.16])
    assert param.tolist() == pytest.approx([0.9, 2.0, 3.1], abs=1.0e-6)


def test_native_update_noops_under_fatal_latch() -> None:
    _load()
    param = _values([1.0, 2.0, 3.0])
    selector_status = torch.tensor(1, dtype=torch.int32, device="cuda")
    estimator_status = _status()

    torch.ops.CAT.compact_indexed_sgd_update_trusted_(
        param,
        _indices([0]),
        _values([5.0]),
        0,
        3,
        0.1,
        0.0,
        _clip_one(),
        selector_status,
        estimator_status,
        _descriptor([[0, 1]]),
        0,
        False,
    )
    torch.cuda.synchronize()

    assert estimator_status.item() == 0
    assert param.tolist() == pytest.approx([1.0, 2.0, 3.0])


def test_full_active_sgd_uses_native_latches_without_host_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _load()
    parameter = torch.nn.Parameter(_values([1.0, 2.0, 3.0]))
    selector_status = _status()
    estimator_status = _status()
    optimiser = SGDOptimiser(
        (("w", parameter),),
        {"update_rule": "sgd", "grad_clip_norm": 0.0},
        _optimizer_options(),
        {"w": (0, 3)},
        decay_parameter_membership=(False,),
        fatal_selector_status=selector_status,
        fatal_estimator_status=estimator_status,
    )

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("full-active SGD must not read fatal latches on the host")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        optimiser._apply_full_active_exact(
            _values([0.5, 1.0, -1.5]),
            completed_optimizer_steps=0,
            planned_optimizer_steps=1,
        )
        selector_status.fill_(1)
        optimiser._apply_full_active_exact(
            _values([10.0, 10.0, 10.0]),
            completed_optimizer_steps=0,
            planned_optimizer_steps=1,
        )

    torch.cuda.synchronize()
    assert parameter.detach().tolist() == pytest.approx([0.95, 1.9, 3.15])


def test_full_active_exact_update_applies_positive_clipping() -> None:
    _load()
    parameter = torch.nn.Parameter(_values([1.0, 2.0, 3.0]))
    optimiser = SGDOptimiser(
        (("w", parameter),),
        {"update_rule": "sgd", "grad_clip_norm": 1.0},
        _optimizer_options(grad_clip_norm=1.0, grad_clip_scope="exact_only"),
        {"w": (0, 3)},
        decay_parameter_membership=(False,),
        fatal_selector_status=_status(),
        fatal_estimator_status=_status(),
    )

    optimiser._apply_full_active_exact(
        _values([3.0, 4.0, 0.0]),
        completed_optimizer_steps=0,
        planned_optimizer_steps=1,
    )

    torch.cuda.synchronize()
    assert parameter.detach().tolist() == pytest.approx([0.94, 1.92, 3.0])
