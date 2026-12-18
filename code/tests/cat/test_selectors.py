"""Selector buffer and deterministic partition behaviour."""

from __future__ import annotations

import inspect
import os
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from cat.coordinates import _Entry, _Geometry, _NaturalUnit
from cat.common import CATConfigurationError, derive_seed
from cat.kernels import build
from cat.selectors.base import (
    SelectorDiagnostics,
    SelectorEngine,
    resolve_coordinate_budget,
)


def test_selector_seed_is_stateless_and_cat_step_advances_only_after_success() -> None:
    """Selection derives a child seed without RNG state and commits the next step after the transaction."""

    from cat.step import CATStep

    selector_source = inspect.getsource(SelectorEngine._selector_seed)
    step_source = inspect.getsource(CATStep.step)
    assert "derive_seed" in selector_source
    assert "random" not in selector_source
    assert step_source.index("self._next_submitted_step = global_step + 1") < step_source.index(
        "except BaseException as primary_error:"
    )
    assert step_source.count("self._next_submitted_step = global_step + 1") == 1


@pytest.mark.parametrize("family", ("linear", "resnet"))
def test_real_cyclic_geometry_wraps_without_allocation(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real ten-row and eighteen-component models retain cyclic law across long ordinals."""
    from cat.coordinates import _prepare_geometry
    from cat.index_domain import index_tensor
    from experiments.workloads.mnist import MNISTLinear
    from experiments.workloads.cifar10 import CIFAR10ResNet18
    _load_native()
    model = (MNISTLinear() if family == "linear" else CIFAR10ResNet18()).cuda()
    geometry = _prepare_geometry(model, next(model.parameters()).device,
                                 selector_unit="linear_row" if family == "linear" else "resnet_natural_component")
    device = geometry.active_indices.device
    engine = SelectorEngine(
        geometry=geometry, root_seed=123, active_ratio=None, active_count=1, warmup_steps=2,
        selector_name="cyclic", fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=geometry.active_indices, dormant_indices_buffer=geometry.dormant_indices,
        active_count_device=geometry.active_count, dormant_count_device=geometry.dormant_count)
    units = tuple(unit for unit in geometry.units if not unit.forced_active and unit.sparsify_enabled)
    assert len(units) == (10 if family == "linear" else 18)
    if family == "resnet":
        assert sum(unit.family == "resnet_basic_block" for unit in units) == 8
        assert sum(unit.family == "linear_row" for unit in units) == 10
    pointers = (geometry.active_indices.data_ptr(), geometry.dormant_indices.data_ptr(),
                geometry.active_count.data_ptr(), geometry.dormant_count.data_ptr())
    engine.select(_VarianceEstimator(), 0)
    assert geometry.active_count.item() == len(geometry.trainable_indices)
    start = derive_seed(123, "selector", 0) % len(units)
    def forbidden(*args, **kwargs):
        raise AssertionError("Cyclic publication must not allocate or transfer counts")
    for ordinal in (0, 9, 10, 17, 18, 255, 256, 2048):
        with monkeypatch.context() as guard:
            for name in ("empty", "zeros", "tensor", "randperm", "empty_like"):
                guard.setattr(torch, name, forbidden)
            for name in ("cpu", "item", "tolist", "__bool__"):
                guard.setattr(torch.Tensor, name, forbidden)
            engine.select(_VarianceEstimator(), ordinal + 2)
        unit = units[(start + ordinal) % len(units)]
        expected = torch.cat((index_tensor(geometry.forced_indices, device=device),
                              index_tensor(unit.flat_indices, device=device))).sort().values
        count = int(geometry.active_count.item())
        assert count == len(geometry.forced_indices) + unit.coordinate_cost
        assert torch.equal(geometry.active_indices[:count], expected)
        assert geometry.dormant_count.item() == len(geometry.trainable_indices) - count
        assert engine._native_whole_unit_overshoot.item() == unit.coordinate_cost - 1
    assert pointers == (geometry.active_indices.data_ptr(), geometry.dormant_indices.data_ptr(),
                        geometry.active_count.data_ptr(), geometry.dormant_count.data_ptr())
    if family == "linear":
        visits = [0] * 10
        for ordinal in range(256):
            engine.select(_VarianceEstimator(), ordinal + 2)
            visits[int(engine.native_selected_unit_mask.argmax().item())] += 1
        assert set(visits) == {25, 26}
    with pytest.raises(CATConfigurationError, match="ten linear rows"):
        SelectorEngine(geometry=_native_map(), root_seed=1, active_ratio=None, active_count=1,
            warmup_steps=0, selector_name="cyclic",
            fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
            fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
            active_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
            dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
            active_count_device=torch.zeros((), dtype=torch.int64, device=device),
            dormant_count_device=torch.zeros((), dtype=torch.int64, device=device))


class _VarianceEstimator:
    def __init__(self, values: torch.Tensor | None = None) -> None:
        self.values = values

    def variance(self) -> torch.Tensor | None:
        return self.values


@pytest.mark.cuda
@pytest.mark.parametrize("strategy", ("random", "random_sparse_architectural"))
def test_non_variance_selectors_do_not_consume_estimator_variance_mass(strategy: str) -> None:
    """Random selector routes remain valid without estimator variance scores."""

    _load_native()
    engine = _flat_engine(strategy) if strategy == "random" else _engine(strategy)
    engine.select(_VarianceEstimator(None), 0)

    assert torch.count_nonzero(engine._native_zero_variance).item() == 0
    assert engine._last_diagnostics.requested_variance_mass_device.item() == 0.0
    assert engine._last_diagnostics.selected_variance_mass_device.item() == 0.0


def test_native_metadata_packs_strides_without_expanding_python_coordinates() -> None:
    """Native arrays keep component order while candidate IDs use global order."""
    from cat.index_domain import _CompactIndexDomain as CompactIndexDomain

    source = inspect.getsource(SelectorEngine._prepare_native_metadata)
    assert "parameter_map" not in source
    assert ".cpu()" not in source
    assert ".tolist()" not in source

    class RangeOnly(CompactIndexDomain):
        """Reject boxed iteration during the range-packing setup proof."""
        def __iter__(self):
            raise AssertionError("native metadata expanded a compact coordinate domain")

    units = (_NaturalUnit("even", "linear_row", 0, 5, RangeOnly(((0, 5, 2),)), 3),
             _NaturalUnit("odd", "linear_row", 1, 6, RangeOnly(((1, 6, 2),)), 3))
    geometry = _geometry((_entry("w", 0, 8),), units, 8, range(8), (6, 7), range(6))
    assert not hasattr(geometry, "parameter_map")
    assert not hasattr(geometry, "map_digest")
    engine = object.__new__(SelectorEngine)
    engine.geometry = geometry
    engine.selector_name = "random_sparse_architectural"
    engine.schedule = None
    engine.root_seed = 3
    engine._prepare_native_metadata(device=torch.device("cuda:0"))
    assert engine._native_unit_indices.tolist() == [0, 2, 4, 1, 3, 5]
    assert engine._native_unit_offsets.tolist() == [0, 3, 6]
    assert engine._native_unit_costs.tolist() == [3, 3]
    assert engine._native_candidate_unit_ids.tolist() == [0, 1, 0, 1, 0, 1]


def test_native_metadata_rejects_two_component_owners_for_one_scalar() -> None:
    units = (
        _NaturalUnit("left", "component", 1, 2, (1,), 1),
        _NaturalUnit("right", "component", 1, 3, (1, 2), 2),
    )
    geometry = _geometry((_entry("w", 0, 4),), units, 4, range(4), (), range(1, 4))
    engine = object.__new__(SelectorEngine)
    engine.geometry = geometry
    engine.selector_name = "random_sparse_architectural"
    engine.schedule = None
    engine.root_seed = 3

    with pytest.raises(CATConfigurationError, match="must be disjoint"):
        engine._prepare_native_metadata(device=torch.device("cuda:0"))


def _geometry(entries, units, total, trainable, forced, candidate) -> _Geometry:
    return _Geometry(
        parameters=(), entries=tuple(entries), units=tuple(units),
        offsets=tuple((entry.flat_start, entry.flat_stop) for entry in entries),
        total=total, total_coordinates=total,
        trainable_indices=tuple(trainable), forced_indices=tuple(forced),
        candidate_indices=tuple(candidate),
        active_indices=torch.empty(total, dtype=torch.int64),
        active_count=torch.zeros((), dtype=torch.int64),
        dormant_indices=torch.empty(total, dtype=torch.int64),
        dormant_count=torch.zeros((), dtype=torch.int64),
        exact_values=torch.empty(total),
    )


def _map() -> _Geometry:
    entry = _entry("w", 0, 8)
    units = (
        _NaturalUnit("u0", "linear_row", 1, 2, (1,), 1, (), False, True),
        _NaturalUnit("u1", "linear_row", 2, 5, (2, 3, 4), 3, (), False, True),
        _NaturalUnit("u2", "linear_row", 5, 8, (5, 6, 7), 3, (), False, True),
    )
    return _geometry((entry,), units, 8, range(8), (0,), range(1, 8))


def _native_map() -> _Geometry:
    entry = _entry("w", 0, 8)
    units = (
        _NaturalUnit("u0", "linear_row", 0, 3, (0, 1, 2), 3, (), False, True),
        _NaturalUnit("u1", "linear_row", 3, 6, (3, 4, 5), 3, (), False, True),
        _NaturalUnit("u2", "linear_row", 6, 8, (6, 7), 2, (), False, True),
    )
    return _geometry((entry,), units, 8, range(8), (), range(8))


def _cyclic_map() -> _Geometry:
    """Ten equal linear rows define the supported cyclic construction law."""
    units = tuple(_NaturalUnit(f"u{i}", "linear_row", 3*i, 3*i+3,
                               tuple(range(3*i, 3*i+3)), 3) for i in range(10))
    return _geometry((_entry("w", 0, 30),), units, 30, range(30), (), range(30))


def _native_forced_map() -> _Geometry:
    entry = _entry("w", 0, 8)
    units = (
        _NaturalUnit("u0", "linear_row", 1, 4, (1, 2, 3), 3, (), False, True),
        _NaturalUnit("u1", "linear_row", 4, 8, (4, 5, 6, 7), 4, (), False, True),
    )
    return _geometry((entry,), units, 8, range(8), (0,), range(1, 8))


def _native_interleaved_forced_map() -> _Geometry:
    entry = _entry("w", 0, 8)
    units = (
        _NaturalUnit("u0", "linear_row", 5, 8, (5, 7), 2, (), False, True),
    )
    return _geometry((entry,), units, 8, range(8), (0, 1, 2, 3, 4, 6), (5, 7))


def _density_map() -> _Geometry:
    entry = _entry("w", 0, 5)
    units = (
        _NaturalUnit("wide", "linear_row", 0, 3, (0, 1, 2), 3, (), False, True),
        _NaturalUnit("narrow", "linear_row", 3, 5, (3, 4), 2, (), False, True),
    )
    return _geometry((entry,), units, 5, range(5), (), range(5))


def _entry(name: str, start: int, stop: int) -> _Entry:
    """Return one explicit CPU test-map entry."""

    return _Entry(
        name=name,
        param_id=0,
        offset_start=start,
        offset_end=stop,
        shape=(stop - start,),
        dtype=torch.float32,
        device=torch.device("cuda"),
        requires_grad=True,
        forced_active=False,
        family="model",
        parameter_group="test",
    )


def _budget_geometry(candidate: tuple[int, ...] = (0, 1, 2, 3)) -> _Geometry:
    """Return a coordinate map for isolated budget-resolution tests."""

    entry = _entry("w", 0, len(candidate))
    return _geometry((entry,), (), len(candidate), candidate, (), candidate)


@pytest.mark.parametrize(
    ("active_ratio", "active_count", "step", "warmup_steps", "expected"),
    (
        (0.25, None, 2, 2, 1),
        (0.25, None, 0, 2, 4),
        (1.0, None, None, 0, 4),
        (None, 1, None, 0, 1),
        (None, 4, None, 0, 4),
    ),
)
def test_resolve_coordinate_budget_accepts_one_optional_budget(
    active_ratio: float | None,
    active_count: int | None,
    step: int | None,
    warmup_steps: int,
    expected: int,
) -> None:
    """Resolve ratio and count budgets against candidate coordinates."""

    assert (
        resolve_coordinate_budget(
            _budget_geometry(),
            active_ratio,
            active_count,
            step=step,
            warmup_steps=warmup_steps,
        )
        == expected
    )


def test_resolve_coordinate_budget_accepts_ratio_rounding_and_rejects_missing_pair() -> None:
    """Ceiling ratio budgets and exactly-one presence are enforced."""

    assert resolve_coordinate_budget(_budget_geometry(), 0.25, None) == 1
    for ratio, count in ((None, None), (0.25, 1)):
        with pytest.raises(CATConfigurationError, match="specify exactly one active budget"):
            resolve_coordinate_budget(_budget_geometry(), ratio, count)


def test_active_count_is_resolved_in_flat_coordinate_units() -> None:
    """An explicit active count is measured against flat candidate coordinates."""

    geometry = _geometry(
        (_entry("w", 0, 8),),
        (
            _NaturalUnit("wide", "linear_row", 0, 5, tuple(range(5)), 5),
            _NaturalUnit("narrow", "linear_row", 5, 8, (5, 6, 7), 3),
        ),
        8,
        range(8),
        (),
        range(8),
    )

    assert resolve_coordinate_budget(geometry, None, 3) == 3
    assert resolve_coordinate_budget(geometry, 0.5, None) == 4


@pytest.mark.parametrize("value", (0.0, -0.1, 1.1, float("nan"), float("inf"), True, "0.25"))
def test_resolve_coordinate_budget_rejects_invalid_ratios(value: object) -> None:
    """Reject non-real, Boolean, non-finite, and out-of-range ratios."""

    with pytest.raises(
        CATConfigurationError,
        match=r"active_ratio must be finite and in \(0, 1\]",
    ):
        resolve_coordinate_budget(_budget_geometry(), value, None)


@pytest.mark.parametrize("value", (0, -1, 5, 1.0, True, "1"))
def test_resolve_coordinate_budget_rejects_invalid_counts(value: object) -> None:
    """Reject zero, negative, oversized, Boolean, and non-integer counts."""

    with pytest.raises(CATConfigurationError, match="active_count must be an integer"):
        resolve_coordinate_budget(_budget_geometry(), None, value)


def test_resolve_coordinate_budget_validates_domain_and_warmup_before_bypass() -> None:
    """Validate candidate domain, budget, and warm-up before returning full warm-up budget."""

    with pytest.raises(CATConfigurationError) as domain_error:
        resolve_coordinate_budget(_budget_geometry(()), 0.25, None)
    assert str(domain_error.value) == "the candidate domain must be nonempty"
    with pytest.raises(CATConfigurationError, match="active_ratio must be finite"):
        resolve_coordinate_budget(_budget_geometry(), 0.0, None, step=0, warmup_steps=2)
    with pytest.raises(CATConfigurationError, match="warmup_steps must be a non-negative integer"):
        resolve_coordinate_budget(_budget_geometry(), 0.25, None, step=0, warmup_steps=-1)


def _engine(
    strategy,
    *,
    active_ratio: float | None = 0.25,
    active_count: int | None = None,
    schedule: str | None = None,
    geometry: _Geometry | None = None,
) -> SelectorEngine:
    device = torch.device("cuda")
    return SelectorEngine(
        geometry=_map() if geometry is None else geometry,
        root_seed=123,
        selector_name=strategy,
        active_ratio=active_ratio,
        active_count=active_count,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        schedule=schedule,
    )


def _density_engine(strategy) -> SelectorEngine:
    device = torch.device("cuda")
    return SelectorEngine(
        geometry=_density_map(),
        root_seed=123,
        selector_name=strategy,
        active_ratio=None,
        active_count=2,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(5, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(5, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
    )


def _flat_engine(strategy) -> SelectorEngine:
    """Return a selector engine with only flat candidate coordinates."""

    device = torch.device("cuda")
    entry = _entry("w", 0, 5)
    parameter_map = _geometry((entry,), (), 5, range(5), (), range(5))
    return SelectorEngine(
        geometry=parameter_map,
        root_seed=123,
        selector_name=strategy,
        active_ratio=None,
        active_count=2,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(5, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(5, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
    )


def _native_engine(*, active_count: int) -> SelectorEngine:
    device = torch.device("cuda")
    return SelectorEngine(
        geometry=_native_map(),
        root_seed=123,
        active_ratio=None,
        active_count=active_count,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name="random_sparse_architectural",
    )


def _native_forced_engine(*, active_count: int) -> SelectorEngine:
    device = torch.device("cuda")
    return SelectorEngine(
        geometry=_native_forced_map(),
        root_seed=123,
        active_ratio=None,
        active_count=active_count,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name="random_sparse_architectural",
    )


def _warmup_engine(
    *, active_count: int, warmup_steps: int, selector_name: str = "random_sparse_architectural"
) -> SelectorEngine:
    """Return a selector engine configured for route-decision tests."""

    device = torch.device("cuda")
    if selector_name == "cyclic":
        geometry = _cyclic_map()
    elif selector_name == "random":
        geometry = _geometry((_entry("w", 0, 5),), (), 5, range(5), (), range(5))
    else:
        geometry = _native_map()
    return SelectorEngine(
        geometry=geometry,
        root_seed=123,
        active_ratio=None,
        active_count=active_count,
        warmup_steps=warmup_steps,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(geometry.total_coordinates, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(geometry.total_coordinates, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name=selector_name,
    )


def _load_native() -> None:
    build.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )


@pytest.mark.cuda
@pytest.mark.parametrize("failed_latch", ["selector", "estimator"])
def test_cuda_failure_latch_counts_clear_stale_prefixes(failed_latch: str) -> None:
    """A prior route failure clears both published counts without replacing its latch."""
    _load_native()
    engine = _native_engine(active_count=4)
    engine.active_count_device.fill_(7)
    engine.dormant_count_device.fill_(7)
    latch = (engine.fatal_selector_status if failed_latch == "selector"
             else engine.fatal_estimator_status)
    latch.fill_(9)
    engine.select(_VarianceEstimator(), 0)
    assert latch.item() == 9
    assert engine.active_count_device.item() == 7
    assert engine.dormant_count_device.item() == 7


def _prefix(buffer: torch.Tensor, count: torch.Tensor) -> list[int]:
    torch.cuda.synchronize()
    return buffer[: int(count.item())].cpu().tolist()


def _selected_unit_ids(parameter_map: _Geometry, active_prefix: list[int]) -> tuple[str, ...]:
    active = set(active_prefix)
    return tuple(unit.unit_id for unit in parameter_map.units if set(unit.flat_indices) <= active)


def _splitmix64(value: int) -> int:
    """Return the local unsigned 64-bit SplitMix64 value used by the native selector."""

    value = (value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return (value ^ (value >> 31)) & ((1 << 64) - 1)


def _native_key(selector_seed: int, unit: int, child_code: int = 0) -> int:
    """Return the native selector ranking key from a derived selector seed."""

    state = _splitmix64(int(selector_seed) ^ int(child_code))
    return _splitmix64(state ^ int(unit))


def _expected_native_active(
    *,
    mode: int,
    root_seed: int,
    counters: tuple[int, ...],
    budget: int,
    cyclic_step: int = 0,
    variance: tuple[float, ...] | None = None,
) -> list[int]:
    """Return selected coordinates from the direct native selector reference."""

    units = (
        tuple((index,) for index in range(5))
        if mode == 1
        else tuple(unit.flat_indices for unit in (_cyclic_map() if mode == 5 else _native_map()).units)
    )
    if mode == 0:
        return list(range(8))
    if mode == 3 or mode == 4:
        assert variance is not None
        densities = [
            sum(variance[index] for index in coordinates) / len(coordinates)
            for coordinates in units
        ]
        reverse = mode == 3
        order = sorted(range(len(units)), key=lambda index: densities[index], reverse=reverse)
    elif mode == 5:
        offset = derive_seed(root_seed, "selector", 0) % len(units)
        order = sorted(
            range(len(units)),
            key=lambda index: (index - offset - cyclic_step + len(units) + len(units)) % len(units),
        )
    else:
        selector_seed = derive_seed(root_seed, "selector", *counters)
        order = sorted(range(len(units)), key=lambda index: (_native_key(selector_seed, index), index))

    selected: list[int] = []
    cost = 0
    for unit_index in order:
        if cost >= budget:
            break
        unit = units[unit_index]
        selected.extend(unit)
        cost += len(unit)
    return sorted(selected)


def test_architectural_selector_source_declares_deterministic_whole_unit_route() -> None:
    """All selector execution uses the native seeded whole-unit publisher."""
    route_source = inspect.getsource(SelectorEngine._select_native)
    assert "self._selector_seed(step)" in route_source
    assert "selector_select_out" in route_source
    assert "self._native_unit_costs" in route_source
    for forbidden in (".cpu(", ".tolist(", ".item(", "publish_partition"):
        assert forbidden not in route_source


def test_variance_selector_consumes_committed_estimator_marginals() -> None:
    """Variance-ranked selection must pass the estimator's committed variance buffer directly."""

    source = inspect.getsource(SelectorEngine._select_native)
    assert "variance = estimator._variance()" in source
    call = source[source.index("native_op(") :]
    assert "variance," in call
    assert "estimator.variance_at" not in source
    assert "signed_core_workspace" not in source
    assert "observation_workspace" not in source
    assert "raw_marginal" not in source
    assert "conditional_variance" not in source
    assert "dormant_truth" not in source
    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    assert "const bool variance_scored = selector_mode == 3 || selector_mode == 4;" in kernel
    assert "const double value = static_cast<double>(variance[coordinate]);" in kernel
    assert "__global__ void reduce_variance_mass_blocks_kernel" in kernel
    assert "__global__ void finalise_variance_mass_kernel" in kernel
    assert "requested += value;" not in kernel[kernel.index("__global__ void selector_kernel"):]


def test_variance_scores_are_parallelised_before_parallel_unit_ranking() -> None:
    """Variance scores and deterministic unit ranking both use parallel CUDA phases."""

    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    score = kernel.index("__global__ void score_variance_units_kernel")
    selector = kernel.index("__global__ void selector_kernel")
    launch = kernel.index("score_variance_units_kernel<<<")
    selector_launch = kernel.index("selector_kernel<<<")
    assert score < selector
    assert launch < selector_launch
    score_kernel = kernel[score:selector]
    assert "const long long unit = blockIdx.x * blockDim.x + threadIdx.x;" in score_kernel
    assert "for (long long position = begin; position < end; ++position)" in score_kernel
    assert "unit_scores[unit] = aggregate_value / static_cast<double>(unit_costs[unit]);" in score_kernel
    assert "__global__ void merge_selector_order_kernel" in kernel
    assert "merge_selector_order_kernel<<<" in kernel
    selector_kernel = kernel[selector:]
    assert "if (variance_scored) {" in selector_kernel
    assert "operation_counts[0] += 1;" in selector_kernel
    assert "for (long long left = 0; left < unit_count; ++left)" not in selector_kernel


def test_non_variance_selection_counts_unit_cost_without_coordinate_rescan() -> None:
    """Random unit selection uses validated unit costs instead of rereading coordinates."""

    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    select_unit = kernel[kernel.index("__device__ bool select_unit"):kernel.index("__global__ void initialise_selector_counts_kernel")]
    assert "operation_counts[3] += unit_costs[unit];" in select_unit
    assert "if (!variance_scored)" in select_unit


def test_seeded_selector_validates_unit_coordinates_before_serial_ranking() -> None:
    """Seeded CAT modes validate coordinates without rescanning them serially."""

    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    validator = kernel[kernel.index("__global__ void validate_unit_indices_kernel"):]
    assert validator.index("validate_unit_indices_kernel<<<") < validator.index("selector_kernel<<<")
    selector_start = kernel.index("__global__ void selector_kernel")
    selector_end = kernel.index("__global__ void validate_sparse_inputs_kernel")
    selector = kernel[selector_start:selector_end]
    assert "for (long long position = begin; position < end; ++position)" not in selector
    assert "scores are unused" in selector


def test_native_selector_classifies_ordered_partition_in_one_coordinate_scan() -> None:
    """Sparse selection must publish the ordered partition through parallel kernels."""

    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    selector_start = kernel.index("__global__ void selector_kernel")
    selector_end = kernel.index("__global__ void", selector_start + 1)
    selector = kernel[selector_start:selector_end]
    assert "Sparse coordinate publication is performed by the parallel kernels below." in selector
    assert "dormant_out[dormant_count++] = coordinate;" not in selector
    assert "__global__ void mark_sparse_candidates_kernel" in kernel
    assert "__global__ void block_exclusive_scan_kernel" in kernel
    assert "__global__ void write_sparse_active_kernel" in kernel


def test_counted_partition_uses_parallel_ordered_publication() -> None:
    """Federated sparse publication must parallelise the full-domain partition without changing order."""

    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    assert "__global__ void validate_counted_partition_kernel" in kernel
    assert "__global__ void partition_counted_outputs_kernel" in kernel
    assert "const long long dormant_position = ordinal - selected_before;" in kernel
    assert "publish_counted_partition_kernel<<<1, 1" not in kernel


def test_sparse_selector_fuses_partition_suffix_publication() -> None:
    """Sparse publication must avoid serial initialisation and a second suffix launch."""

    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    selector_start = kernel.index("__global__ void selector_kernel")
    selector_end = kernel.index("__global__ void validate_sparse_inputs_kernel")
    selector = kernel[selector_start:selector_end]
    assert "for (long long index = 0; index < trainable_count; ++index)" not in selector
    launch = kernel[kernel.index("void launch_publish_counted_partition_out("):]
    assert launch.count("clear_counted_partition_suffix_kernel<<<") == 0
    assert "const long long dormant_total = total - count;" in kernel


def test_counted_partition_validation_bounds_precede_prefix_reads() -> None:
    """Bounds validation must finish before parallel counted-prefix validation."""
    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    launch = kernel[kernel.index("void launch_publish_counted_partition_out("):]
    assert launch.index("validate_counted_partition_bounds_kernel<<<") < launch.index(
        "validate_counted_partition_kernel<<<"
    )
    assert "atomicAdd(reinterpret_cast<unsigned long long*>(validation_scratch), 0ULL)" in kernel
    assert "atomicOr(reinterpret_cast<unsigned long long*>(validation_scratch), 1ULL)" in kernel
    assert "finalize_counted_partition_validation_kernel<<<" in launch


def test_counted_partition_checks_complete_managed_domain() -> None:
    """Validate every trainable ordinal and the final managed parameter stop."""
    kernel = Path("src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    start = kernel.index("__global__ void validate_counted_partition_kernel(")
    end = kernel.index("__global__ void finalize_counted_partition_validation_kernel(", start)
    validation = kernel[start:end]
    assert "stops[parameters - 1] == total" in validation
    assert "coordinate == ordinal" in validation


def test_counted_partition_scratch_alignment_is_checked() -> None:
    """Check the scratch address after operand validation and before launch."""
    source = Path("src/cat/kernels/cpp/selection.cpp").read_text(encoding="utf-8")
    start = source.index("void publish_counted_partition_out(")
    end = source.index("void selected_mean_energy_fraction_out(", start)
    publication = source[start:end]
    alignment = publication.index("reinterpret_cast<std::uintptr_t>(validation_scratch.data_ptr())")
    assert publication.index("require_no_overlap(outputs[i], outputs[j]") < alignment
    assert alignment < publication.index("launch_publish_counted_partition_out(")
    assert "% alignof(unsigned long long) == 0" in publication[alignment:]
    assert '"validation_scratch must be aligned' in publication[alignment:]


def test_selection_boundary_has_no_current_dormant_exact_input() -> None:
    """Selection receives setup domains and committed scores, never current dormant truth."""

    from cat import step as cat_step_module

    selector_source = inspect.getsource(SelectorEngine._select_native)
    step_source = inspect.getsource(cat_step_module.CATStep._select)
    for source in (selector_source, step_source):
        assert "exact_values" not in source
        assert "exact_active" not in source
        assert "dormant_truth" not in source


def test_selector_returns_existing_buffer_tuple_without_coordinate_description() -> None:
    """The selector ABI returns four existing aliases and creates no result object."""

    source = inspect.getsource(SelectorEngine.select)
    native_source = inspect.getsource(SelectorEngine._select_native)
    assert "-> tuple[Any, Any, Any, Any]" in source
    assert "return self._select_native" in source
    assert "SelectorResult" not in source + native_source
    assert "CoordinateDescription" not in source + native_source
    assert "torch.empty" not in source
    assert "torch.zeros" not in source


def test_native_selector_has_no_post_selection_domain_rebuild_operations() -> None:
    """The native selector publishes persistent buffers without rebuilding coordinate domains."""

    source = inspect.getsource(SelectorEngine._select_native)
    for forbidden in (
        "torch.cat",
        "torch.concat",
        "torch.sort",
        "torch.split",
        "torch.unique",
        "torch.nonzero",
        "torch.isin",
        ".sort(",
        ".unique(",
        ".nonzero(",
        ".isin(",
    ):
        assert forbidden not in source


def test_native_selector_has_no_per_step_host_reads_or_cuda_event_queries() -> None:
    """The native selector keeps counts, scores, ranks, status, and timing on device."""

    source = inspect.getsource(SelectorEngine._select_native)
    for forbidden in (
        ".cpu(",
        ".item(",
        ".tolist(",
        ".numpy(",
        "torch.cuda.synchronize",
        "cudaEvent",
        "Event(",
        "record_event",
    ):
        assert forbidden not in source


def test_native_selector_step_uses_setup_owned_workspaces_only() -> None:
    """Per-step selection has no CAT workspace allocation or protocol-transfer construction."""

    source = inspect.getsource(SelectorEngine._select_native)
    for forbidden in (
        "torch.empty(",
        "torch.zeros(",
        "torch.tensor(",
        "torch.stack(",
        "torch.cat(",
        "non_blocking=True",
    ):
        assert forbidden not in source
    for owned in (
        "self._native_unit_scores",
        "self._native_unit_keys",
        "self._native_unit_order",
        "self._native_selected_unit_mask",
        "self._native_scan_block_offsets",
        "self._native_scan_block_sums",
        "self.active_indices_buffer",
        "self.dormant_indices_buffer",
    ):
        assert owned in source


def test_cat_selection_uses_one_setup_owned_selector_route() -> None:
    """CAT execution delegates selection to setup-owned schedule or selector buffers."""
    from cat import step as cat_step_module

    step_source = inspect.getsource(cat_step_module.CATStep._select)
    selector_source = inspect.getsource(SelectorEngine.select)
    native_source = inspect.getsource(SelectorEngine._select_native)

    assert "self._cat_selection_schedule_device" in step_source
    assert "return select(self._estimator, step)" in step_source
    assert "SelectorEngine(" not in step_source
    assert "return self._select_native" in selector_source
    for name in (
        "self.trainable_indices_tensor",
        "self.forced_indices_tensor",
        "self.candidate_indices_tensor",
        "self.active_indices_buffer",
        "self.dormant_indices_buffer",
    ):
        assert name in native_source


def test_selector_publication_uses_one_shared_canonical_function() -> None:
    """Persistent canonical domains feed the sole ordinary publisher."""
    setup_source = inspect.getsource(SelectorEngine.__post_init__)
    publish_source = inspect.getsource(SelectorEngine._select_native)
    for name in ("candidate_indices_tensor", "forced_indices_tensor", "trainable_indices_tensor"):
        assert name in setup_source
        assert name in publish_source
    assert "active_indices_buffer" in publish_source
    assert "dormant_indices_buffer" in publish_source


def test_selector_diagnostics_has_no_full_active_or_python_count_ratio_fields() -> None:
    names = {field.name for field in fields(SelectorDiagnostics)}
    forbidden = {
        "is_full_active",
        "active_count",
        "dormant_count",
        "active_ratio",
        "dormant_ratio",
        "functional_active_ratio",
    }

    assert names.isdisjoint(forbidden)


def test_selector_diagnostics_declares_variance_score_semantics() -> None:
    """Variance-ranked selectors publish the declared score interpretation."""
    diagnostics = SelectorDiagnostics(
        active_count_device=torch.zeros((), dtype=torch.int64),
        dormant_count_device=torch.zeros((), dtype=torch.int64),
        requested_candidate_count=1,
        forced_active_count=0,
        selector_score_semantics="marginal_variance_heuristic",
    )

    assert diagnostics.selector_score_semantics == "marginal_variance_heuristic"


@pytest.mark.cuda
def test_variance_ranked_selector_publishes_score_semantics() -> None:
    """The native max-variance route carries its declared score meaning."""
    _load_native()
    engine = _engine("max_var")
    engine.select(_VarianceEstimator(torch.ones(8, device="cuda")), 0)

    assert engine._last_diagnostics.selector_score_semantics == "marginal_variance_heuristic"


def test_selector_source_has_no_native_coordinate_mask() -> None:
    source = inspect.getsource(SelectorEngine)

    assert "_native_coordinate_mask" not in source


def test_selector_select_out_schema_has_direct_operation_counts_without_coordinate_mask() -> None:
    schema = (Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8"))

    assert '"selector_select_out(' in schema
    assert "operation_counts" in schema
    assert "coordinate_mask" not in schema


def test_selector_select_out_schema_has_no_dropout_membership_payload() -> None:
    schema = (Path("src/cat/kernels/cpp/bindings.cpp").read_text(encoding="utf-8"))

    assert '"selector_select_out(' in schema
    assert "selector_seed" in schema
    assert "cyclic_step" in schema
    assert "root_seed" not in schema
    assert "counter0" not in schema
    assert "counter1" not in schema
    assert "counter_count" not in schema

    required = (
        "parameter_starts",
        "parameter_stops",
        "active_parameter_descriptors",
        "dormant_parameter_descriptors",
        "active_owner_descriptors",
        "dormant_owner_descriptors",
        "active_forced_gradient_descriptors",
        "dormant_forced_gradient_descriptors",
        "active_exact_pack_descriptors",
        "dormant_exact_pack_descriptors",
        "active_schedule_digest_state",
    )

    for name in required:
        assert name in schema
    for obsolete in (
        "dropout_full_element_counts",
        "dropout_unit_element_counts",
        "dropout_site_count_modes",
        "dropout_site_membership_offsets",
        "dropout_site_membership_unit_indices",
        "dropout_element_counts",
    ):
        assert obsolete not in schema


def test_native_selector_modes_include_cyclic_as_mode_five() -> None:
    import cat.selectors.base as selector_base

    assert selector_base._NATIVE_SELECTOR_MODES == {
        "random": 1,
        "random_sparse_architectural": 2,
        "max_var": 3,
        "min_var": 4,
        "cyclic": 5,
    }


def test_selector_execution_uses_a_closed_literal_mode_surface() -> None:
    import cat.selectors.base as selector_base

    execution_source = inspect.getsource(selector_base.SelectorEngine)
    budget_source = inspect.getsource(selector_base.resolve_coordinate_budget)
    assert selector_base._NATIVE_SELECTOR_MODES == {
        "random": 1,
        "random_sparse_architectural": 2,
        "max_var": 3,
        "min_var": 4,
        "cyclic": 5,
    }
    assert all(
        token not in execution_source.lower() + budget_source.lower()
        for token in ("registry", "condition discovery", "generated grid", "outcome-dependent")
    )


def test_all_supported_surfaces_share_one_selector_engine() -> None:
    """Reject per-model selector classes in the selector package."""

    import re

    names = {
        match.group(1)
        for path in Path("src/cat/selectors").glob("*.py")
        for match in re.finditer(r"^class (\w*Selector\w*)\b", path.read_text(encoding="utf-8"), re.MULTILINE)
    }
    assert names == {"SelectorDiagnostics", "SelectorEngine"}


@pytest.mark.cuda
def test_cyclic_selector_uses_zero_counter_seed_and_warmup_relative_step() -> None:
    """The cyclic reference selects the seeded unit after the warmup prefix."""

    _load_native()
    engine = _warmup_engine(active_count=3, warmup_steps=4, selector_name="cyclic")
    active, active_count, _, _ = engine.select(_VarianceEstimator(), 6)

    expected_offset = derive_seed(123, "selector", 0) % 10
    expected_unit = (expected_offset + 2) % 10
    expected_indices = tuple(_cyclic_map().units[expected_unit].flat_indices)
    assert _prefix(active, active_count) == sorted(expected_indices)


@pytest.mark.cuda
def test_native_selector_publishes_forced_and_selected_coordinates_sorted() -> None:
    """Native active output is one sorted prefix containing forced coordinates."""

    _load_native()
    engine = _native_forced_engine(active_count=3)
    active, active_count, _, _ = engine.select(_VarianceEstimator(), 0)

    published = _prefix(active, active_count)
    assert published == sorted(published)
    assert len(published) == len(set(published))
    assert published == [0, 4, 5, 6, 7]
    assert 0 in published
    assert engine.native_selected_unit_mask.detach().cpu().tolist() == [0.0, 1.0]
    dormant_count = engine.dormant_count_device
    dormant_published = _prefix(engine.dormant_indices_buffer, dormant_count)
    assert dormant_published == [1, 2, 3]
    assert len(dormant_published) == len(set(dormant_published))
    assert int(active_count.item()) == 5
    assert int(dormant_count.item()) == 3
    assert torch.equal(active[5:], torch.full((3,), -1, dtype=torch.int64, device=active.device))
    assert torch.equal(
        engine.dormant_indices_buffer[3:],
        torch.full((5,), -1, dtype=torch.int64, device=active.device),
    )


@pytest.mark.cuda
def test_native_selector_accepts_candidates_before_later_forced_coordinates() -> None:
    """Native sparse validation distinguishes a later forced ID from a candidate ID."""

    _load_native()
    engine = SelectorEngine(
        geometry=_native_interleaved_forced_map(),
        root_seed=123,
        active_ratio=None,
        active_count=1,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        active_indices_buffer=torch.empty(8, dtype=torch.int64, device="cuda"),
        dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device="cuda"),
        active_count_device=torch.zeros((), dtype=torch.int64, device="cuda"),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device="cuda"),
        selector_name="random_sparse_architectural",
    )

    active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), 0)

    assert int(engine.fatal_selector_status.item()) == 0
    assert _prefix(active, active_count) == list(range(8))
    assert _prefix(dormant, dormant_count) == []


@pytest.mark.cuda
def test_native_aggregate_selection_expands_units_before_return() -> None:
    """Returned coordinates equal the forced set plus every selected natural unit."""

    _load_native()
    engine = _native_engine(active_count=4)
    active, active_count, _, _ = engine.select(_VarianceEstimator(), 0)
    torch.cuda.synchronize()
    selected_units = [
        unit
        for unit, selected in zip(
            engine.geometry.units,
            engine.native_selected_unit_mask.detach().cpu().tolist(),
            strict=True,
        )
        if selected != 0.0
    ]
    expected = sorted(
        {*engine.geometry.forced_indices, *(index for unit in selected_units for index in unit.flat_indices)}
    )
    assert active[: int(active_count.item())].detach().cpu().tolist() == expected


@pytest.mark.cuda
def test_cyclic_selector_accepts_resnet_natural_component_order() -> None:
    """The cyclic reference accepts the eight-block and ten-row ResNet cycle."""

    device = torch.device("cuda")
    entry = _entry("w", 0, 18)
    units = tuple(
        _NaturalUnit(
            f"u{index}",
            "resnet_basic_block" if index < 8 else "linear_row",
            index,
            index + 1,
            (index,),
            1,
            (),
            False,
            True,
        )
        for index in range(18)
    )
    engine = SelectorEngine(
        geometry=_geometry((entry,), units, 18, range(18), (), range(18)),
        root_seed=123,
        selector_name="cyclic",
        active_ratio=None,
        active_count=1,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(18, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(18, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
    )

    active, active_count, _, _ = engine.select(_VarianceEstimator(), 0)

    expected_offset = derive_seed(123, "selector", 0) % 18
    expected_indices = engine.geometry.units[expected_offset].flat_indices
    assert _prefix(active, active_count) == sorted(expected_indices)


@pytest.mark.cuda
def test_selector_route_decision_marks_warmup_full_active() -> None:
    engine = _warmup_engine(active_count=2, warmup_steps=2)

    assert engine.selection_is_full_active(0) is True
    assert engine.selection_is_full_active(1) is True
    assert engine.selection_is_full_active(2) is False


@pytest.mark.cuda
def test_random_architectural_schedule_is_estimator_independent_across_warmup() -> None:
    """The same seeded CAT schedule is used for Zero and learned estimator inputs."""

    _load_native()
    left = _warmup_engine(active_count=2, warmup_steps=256)
    right = _warmup_engine(active_count=2, warmup_steps=256)
    scores = _VarianceEstimator(torch.arange(8, dtype=torch.float32, device="cuda"))
    for step in (0, 255, 256, 257):
        left_active, left_count, _, _ = left.select(_VarianceEstimator(None), step)
        right_active, right_count, _, _ = right.select(scores, step)
        assert _prefix(left_active, left_count) == _prefix(right_active, right_count)


@pytest.mark.cuda
def test_selector_route_decision_marks_steady_state_full_active_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _load_native()
    engine = _warmup_engine(active_count=8, warmup_steps=0)

    assert engine.selection_is_full_active(0) is True

    def reject_selector_seed(_step: int) -> int:
        raise AssertionError("all-active selector bypass must not derive a selector seed")

    class RejectVariance:
        def variance(self) -> torch.Tensor:
            raise AssertionError("all-active selector bypass must not read variance scores")

    monkeypatch.setattr(engine, "_selector_seed", reject_selector_seed)
    active, active_count, dormant, dormant_count = engine.select(RejectVariance(), 0)
    assert int(active_count.item()) == 8
    assert int(dormant_count.item()) == 0
    assert _prefix(active, active_count) == list(range(8))
    assert int(dormant_count.item()) == 0
    assert dormant.numel() == 8
    assert engine._last_diagnostics.selector_bypassed_reason == "all_active_budget"
    assert engine._last_diagnostics.selector_score_semantics is None


@pytest.mark.cuda
def test_all_active_selection_uses_cat_owned_bypass_without_native_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-active CAT budget reuses setup-owned full-domain storage."""

    _load_native()
    engine = _warmup_engine(active_count=8, warmup_steps=2)

    def reject_native_scan(**_kwargs: Any) -> Any:
        raise AssertionError("all-active CAT selection must not launch the scan kernel")

    monkeypatch.setattr(engine, "_select_native", reject_native_scan)
    active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), 0)

    assert int(active_count.item()) == 8
    assert int(dormant_count.item()) == 0
    assert _prefix(active, active_count) == list(range(8))
    assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
    assert engine._last_diagnostics.selector_bypassed_reason == "cat_warmup"


@pytest.mark.cuda
def test_variance_selector_all_active_bypass_does_not_query_unfitted_variance() -> None:
    """An all-active max-var control bypasses covariance scoring with zero warmup."""

    _load_native()
    engine = _warmup_engine(active_count=8, warmup_steps=0, selector_name="max_var")

    class RejectVariance:
        def variance(self) -> torch.Tensor:
            raise AssertionError("all-active max-var bypass must not query variance")

    _, active_count, _, dormant_count = engine.select(RejectVariance(), 0)
    assert int(active_count.item()) == 8
    assert int(dormant_count.item()) == 0
    assert engine._last_diagnostics.selector_bypassed_reason == "all_active_budget"


@pytest.mark.cuda
def test_variance_selector_all_active_ignores_fitted_scores() -> None:
    """A full max-var CAT budget remains a score-free all-active bypass."""

    _load_native()
    engine = _warmup_engine(active_count=8, warmup_steps=0, selector_name="max_var")

    class RejectVariance:
        variance_score_available = True

        def variance(self) -> torch.Tensor:
            raise AssertionError("all-active max-var bypass must not query variance")

    _, active_count, _, dormant_count = engine.select(RejectVariance(), 0)
    assert int(active_count.item()) == 8
    assert int(dormant_count.item()) == 0
    assert engine._last_diagnostics.selector_bypassed_reason == "all_active_budget"


@pytest.mark.cuda
def test_selector_route_decision_marks_steady_state_partial_budget() -> None:
    engine = _warmup_engine(active_count=4, warmup_steps=0)

    assert engine.selection_is_full_active(0) is False


@pytest.mark.cuda
def test_random_selector_reuses_buffers_and_partitions_domain() -> None:
    _load_native()
    engine = _flat_engine("random")
    active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), 3)
    assert active.data_ptr() == engine.active_indices_buffer.data_ptr()
    assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
    active_prefix = _prefix(active, active_count)
    dormant_prefix = _prefix(dormant, dormant_count)
    diagnostics = engine._last_diagnostics
    assert active_prefix
    assert len(active_prefix) == len(set(active_prefix))
    assert sorted(active_prefix + dormant_prefix) == list(range(5))
    assert diagnostics.requested_candidate_count == 2


@pytest.mark.cuda
def test_random_selector_rejects_natural_aggregate_units() -> None:
    with pytest.raises(CATConfigurationError, match="flat_parameter"):
        _engine("random")


@pytest.mark.cuda
def test_architectural_selector_uses_whole_unit_overshoot() -> None:
    engine = _engine("random_sparse_architectural", active_ratio=None, active_count=2)
    _load_native()
    _, active_count, _, _ = engine.select(_VarianceEstimator(), 0)
    diagnostics = engine._last_diagnostics
    active_prefix = _prefix(engine.active_indices_buffer, active_count)
    selected_unit_ids = _selected_unit_ids(engine.geometry, active_prefix)
    assert active_prefix[0] == 0
    assert len(active_prefix) >= engine.active_count + len(engine.geometry.forced_indices) + 1
    assert int(diagnostics.whole_unit_overshoot_device.item()) >= 1
    assert selected_unit_ids


@pytest.mark.cuda
def test_architectural_random_draws_declared_units_without_subset_repair() -> None:
    """Architectural random selection publishes a union of declared units only."""

    _load_native()
    engine = _native_engine(active_count=4)
    active, active_count, _, _ = engine.select(_VarianceEstimator(), 0)
    diagnostics = engine._last_diagnostics
    selected = {
        unit.unit_id
        for unit, flag in zip(
            engine.geometry.units,
            diagnostics.selected_unit_mask_device.detach().cpu().tolist(),
            strict=True,
        )
        if flag != 0.0
    }
    declared = {unit.unit_id for unit in engine.geometry.units}
    expected_coordinates = sorted(
        index
        for unit in engine.geometry.units
        if unit.unit_id in selected
        for index in unit.flat_indices
    )
    assert selected
    assert selected <= declared
    assert active[: int(active_count.item())].detach().cpu().tolist() == expected_coordinates


@pytest.mark.cuda
def test_graph_closed_aggregate_selection_never_publishes_a_partial_unit() -> None:
    """Every selected aggregate contributes all of its declared coordinates."""

    _load_native()
    engine = _native_engine(active_count=4)
    active, active_count, _, _ = engine.select(_VarianceEstimator(), 0)
    published = set(active[: int(active_count.item())].detach().cpu().tolist())
    selected_units = {
        unit.unit_id
        for unit, flag in zip(
            engine.geometry.units,
            engine.native_selected_unit_mask.detach().cpu().tolist(),
            strict=True,
        )
        if flag != 0.0
    }

    for unit in engine.geometry.units:
        coordinates = set(unit.flat_indices)
        if unit.unit_id in selected_units:
            assert coordinates <= published
        else:
            assert not coordinates & published


@pytest.mark.cuda
def test_aggregate_selection_is_available_only_for_declared_graph_units() -> None:
    """Aggregate selection accepts graph-closed units and rejects a unitless surface."""

    _load_native()
    engine = _native_engine(active_count=4)
    active, count, _, _ = engine.select(_VarianceEstimator(), 0)
    assert int(count.item()) >= 4
    assert engine.geometry.units
    assert active[: int(count.item())].numel() >= len(engine.geometry.forced_indices)

    with pytest.raises(CATConfigurationError, match="no eligible natural units"):
        _flat_engine("random_sparse_architectural")


@pytest.mark.cuda
def test_native_aggregate_report_matches_device_selected_mask_and_overshoot() -> None:
    _load_native()
    engine = _native_engine(active_count=4)
    _, _, _, _ = engine.select(_VarianceEstimator(), 0)
    diagnostics = engine._last_diagnostics
    torch.cuda.synchronize()

    device_mask = tuple(
        float(value)
        for value in diagnostics.selected_unit_mask_device.detach().cpu().tolist()
    )
    device_overshoot = int(diagnostics.whole_unit_overshoot_device.detach().cpu().item())
    expected_ids = tuple(
        unit_id
        for unit_id, selected in zip(diagnostics.unit_ids, device_mask, strict=True)
        if selected != 0.0
    )

    assert diagnostics.selected_unit_mask == ()
    assert diagnostics.aggregate_ids_selected == ()
    assert diagnostics.selected_unit_ids == ()
    assert diagnostics.whole_unit_overshoot_count == 0
    assert diagnostics.whole_unit_overshoot == 0
    assert diagnostics.whole_unit_overshoot_reason == "native_deferred"
    assert diagnostics.unit_ids == ("u0", "u1", "u2")
    assert expected_ids
    assert device_overshoot > 0


@pytest.mark.cuda
def test_native_aggregate_report_keeps_device_facts_without_host_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _load_native()
    engine = _native_engine(active_count=4)

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("native aggregate selector facts must stay on CUDA during the step")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), 0)
        diagnostics = engine._last_diagnostics

        assert active.data_ptr() == engine.active_indices_buffer.data_ptr()
        assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
        assert diagnostics.selected_unit_mask == ()
        assert diagnostics.aggregate_ids_selected == ()
        assert diagnostics.selected_unit_mask_device.data_ptr() == engine.native_selected_unit_mask.data_ptr()
        assert diagnostics.whole_unit_overshoot_device.is_cuda


@pytest.mark.cuda
def test_native_selector_no_host_transfer_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    _load_native()
    engine = _native_engine(active_count=4)
    aliases = None

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("native selector must not synchronise or transfer to host")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        for step in range(2):
            active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), step)
            diagnostics = engine._last_diagnostics
            current = (
                active.data_ptr(),
                dormant.data_ptr(),
                active_count.data_ptr(),
                dormant_count.data_ptr(),
                diagnostics.selected_unit_mask_device.data_ptr(),
                diagnostics.requested_variance_mass_device.data_ptr(),
                diagnostics.selected_variance_mass_device.data_ptr(),
                diagnostics.whole_unit_overshoot_device.data_ptr(),
            )
            aliases = current if aliases is None else aliases
            assert current == aliases
            assert diagnostics.selected_unit_mask == ()
            assert diagnostics.aggregate_ids_selected == ()
            assert diagnostics.whole_unit_overshoot == 0
            assert diagnostics.whole_unit_overshoot_reason == "native_deferred"


@pytest.mark.cuda
def test_native_schedule_digest_changes_with_realised_active_prefix() -> None:
    """Native digest evidence includes realised selected coordinates."""

    _load_native()
    device = torch.device("cuda")
    first = SelectorEngine(
        geometry=_native_map(),
        root_seed=123,
        active_ratio=None,
        active_count=3,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name="max_var",
    )
    second = SelectorEngine(
        geometry=_native_map(),
        root_seed=123,
        active_ratio=None,
        active_count=3,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(8, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name="max_var",
    )

    first.select(_VarianceEstimator(torch.tensor([9, 9, 9, 1, 1, 1, 0, 0], dtype=torch.float32, device="cuda")), 0)
    second.select(_VarianceEstimator(torch.tensor([1, 1, 1, 9, 9, 9, 0, 0], dtype=torch.float32, device="cuda")), 0)
    torch.cuda.synchronize()

    assert _prefix(first.active_indices_buffer, first.active_count_device) != _prefix(
        second.active_indices_buffer,
        second.active_count_device,
    )
    assert first.active_schedule_digest() != second.active_schedule_digest()


@pytest.mark.cuda
def test_native_schedule_digest_is_stable_for_equal_realised_schedule() -> None:
    """Native digest evidence is deterministic for identical selector steps."""

    _load_native()
    first = _native_engine(active_count=3)
    second = _native_engine(active_count=3)

    first.select(_VarianceEstimator(), 0)
    second.select(_VarianceEstimator(), 0)
    torch.cuda.synchronize()

    assert _prefix(first.active_indices_buffer, first.active_count_device) == _prefix(
        second.active_indices_buffer,
        second.active_count_device,
    )
    assert first.active_schedule_digest() == second.active_schedule_digest()


@pytest.mark.cuda
def test_native_schedule_digest_ignores_poisoned_capacity_suffixes() -> None:
    """Native digest evidence reads valid prefixes only."""

    _load_native()
    first = _native_engine(active_count=3)
    second = _native_engine(active_count=3)

    first.active_indices_buffer.fill_(111)
    first.dormant_indices_buffer.fill_(222)
    second.active_indices_buffer.fill_(333)
    second.dormant_indices_buffer.fill_(444)
    first.select(_VarianceEstimator(), 0)
    second.select(_VarianceEstimator(), 0)
    torch.cuda.synchronize()

    assert first.active_schedule_digest() == second.active_schedule_digest()


@pytest.mark.cuda
def test_native_cyclic_selector_uses_mode_five() -> None:
    _load_native()
    device = torch.device("cuda")
    geometry = _cyclic_map()
    engine = SelectorEngine(
        geometry=geometry,
        root_seed=123,
        active_ratio=None,
        active_count=3,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(geometry.total_coordinates, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(geometry.total_coordinates, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name="cyclic",
    )

    engine.set_selection_context(seed_counters=(1, 0), warmup_step=1)
    active, active_count, _, _ = engine.select(_VarianceEstimator(), 1)
    active_prefix = _prefix(active, active_count)

    assert active_prefix == _expected_native_active(
        mode=5,
        root_seed=engine.root_seed,
        counters=(),
        budget=3,
        cyclic_step=1,
    )


@pytest.mark.cuda
def test_native_selector_accepts_unsigned_counter_above_signed_int64() -> None:
    """Python derives the selector child seed before native execution."""

    _load_native()
    engine = _native_engine(active_count=3)
    counter = 2**63
    engine.set_selection_context(seed_counters=(counter,), warmup_step=0)

    active, active_count, _, _ = engine.select(_VarianceEstimator(), 0)
    active_prefix = _prefix(active, active_count)

    assert active_prefix == _expected_native_active(
        mode=2,
        root_seed=engine.root_seed,
        counters=(counter,),
        budget=3,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("selector_name", "strategy", "mode", "variance"),
    (
        ("all_active", "random_sparse_architectural", 0, None),
        ("random", "random_sparse_architectural", 1, None),
        ("random_sparse_architectural", "random_sparse_architectural", 2, None),
        ("max_var", "max_var", 3, (1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 2.0, 2.0)),
        ("min_var", "min_var", 4, (9.0, 9.0, 9.0, 1.0, 1.0, 1.0, 2.0, 2.0)),
        ("cyclic", "cyclic", 5, None),
    ),
)
def test_native_selector_all_modes_match_cat_seed_reference(
    selector_name: str,
    strategy,
    mode: int,
    variance: tuple[float, ...] | None,
) -> None:
    """Each native selector mode consumes the CAT_SEED selector child stream."""

    _load_native()
    device = torch.device("cuda")
    if selector_name == "cyclic":
        geometry = _cyclic_map()
    elif selector_name == "random":
        geometry = _geometry((_entry("w", 0, 5),), (), 5, range(5), (), range(5))
    else:
        geometry = _native_map()
    engine = SelectorEngine(
        geometry=geometry,
        root_seed=123,
        active_ratio=None,
        active_count=8 if mode == 0 else 3,
        warmup_steps=0,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device=device),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device=device),
        active_indices_buffer=torch.empty(geometry.total_coordinates, dtype=torch.int64, device=device),
        dormant_indices_buffer=torch.empty(geometry.total_coordinates, dtype=torch.int64, device=device),
        active_count_device=torch.zeros((), dtype=torch.int64, device=device),
        dormant_count_device=torch.zeros((), dtype=torch.int64, device=device),
        selector_name="random_sparse_architectural" if mode == 0 else selector_name,
    )
    engine.set_selection_context(seed_counters=(7,), warmup_step=0)
    variance_tensor = (
        torch.tensor(variance, dtype=torch.float32, device="cuda")
        if variance is not None
        else None
    )

    active, active_count, _, _ = engine.select(_VarianceEstimator(variance_tensor), 7)
    active_prefix = _prefix(active, active_count)

    assert active_prefix == _expected_native_active(
        mode=mode,
        root_seed=engine.root_seed,
        counters=(7,),
        budget=8 if mode == 0 else 3,
        variance=variance,
    )


@pytest.mark.cuda
def test_selector_no_host_transfer_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine("random_sparse_architectural")

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("architectural selector must not synchronise or transfer to host")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "__bool__", forbidden, raising=False)
        for step in range(3):
            active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), step)
            assert active.data_ptr() == engine.active_indices_buffer.data_ptr()
            assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
            assert active_count.data_ptr() == engine.active_count_device.data_ptr()
            assert dormant_count.data_ptr() == engine.dormant_count_device.data_ptr()

    active_prefix = _prefix(engine.active_indices_buffer, engine.active_count_device)
    dormant_prefix = _prefix(engine.dormant_indices_buffer, engine.dormant_count_device)
    assert sorted(active_prefix + dormant_prefix) == list(range(8))


@pytest.mark.cuda
def test_moe_global_schedule_uses_one_architecture_permutation() -> None:
    """Global MoE selection draws one permutation across all eligible units."""

    engine = _engine("random_sparse_architectural", active_count=4, active_ratio=None, schedule="global")
    active, count, _, _ = engine.select(_VarianceEstimator(), 0)
    assert int(count.item()) >= 4
    assert active.data_ptr() == engine.active_indices_buffer.data_ptr()


@pytest.mark.cuda
def test_moe_global_schedule_partitions_selected_and_remaining_experts() -> None:
    """The global MoE schedule partitions all expert units into selected and remaining permutations."""

    _load_native()
    engine = _engine("random_sparse_architectural", active_count=4, active_ratio=None, schedule="global")
    active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), 0)
    active_prefix = _prefix(active, active_count)
    dormant_prefix = _prefix(dormant, dormant_count)
    assert len(active_prefix) >= 4
    assert len(active_prefix) + len(dormant_prefix) == 8
    assert set(active_prefix).isdisjoint(dormant_prefix)
    assert sorted(active_prefix + dormant_prefix) == list(range(8))


@pytest.mark.cuda
def test_moe_stratified_schedule_satisfies_layer_quota_before_remaining_budget() -> None:
    """Stratified MoE selection takes one unit from every layer before extra units."""

    geometry = replace(
        _map(),
        metadata={"selector_quota": {"unit_strata": ("layer:2", "layer:2", "layer:5"), "minimum_per_stratum": 1}},
    )
    engine = _engine(
        "random_sparse_architectural",
        active_count=5,
        active_ratio=None,
        schedule="stratified",
        geometry=geometry,
    )
    active, count, _, _ = engine.select(_VarianceEstimator(), 0)
    selected = set(active[: int(count.item())].cpu().tolist())
    assert selected.intersection({1, 2, 3, 4})
    assert selected.intersection({5, 6, 7})


@pytest.mark.cuda
def test_moe_stratified_ratio_075_keeps_two_units_per_decoder_stratum() -> None:
    _load_native()
    units = tuple(
        _NaturalUnit(
            f"layer:{2 if index < 4 else 5}:expert:{index % 4}",
            "expert",
            index,
            index + 1,
            (index,),
            1,
            (),
            False,
            True,
        )
        for index in range(8)
    )
    geometry = _geometry(
        (_entry("w", 0, 8),),
        units,
        8,
        range(8),
        (),
        range(8),
    )
    geometry = replace(
        geometry,
        metadata={
            "selector_quota": {
                "unit_strata": ("layer:2",) * 4 + ("layer:5",) * 4,
                "minimum_per_stratum": 2,
            }
        },
    )
    engine = _engine(
        "random_sparse_architectural",
        active_ratio=0.75,
        schedule="stratified",
        geometry=geometry,
    )
    active, count, _, _ = engine.select(_VarianceEstimator(), 0)
    selected = active[: int(count.item())].cpu().tolist()
    assert len(selected) == 6
    assert sum(index < 4 for index in selected) >= 2
    assert sum(index >= 4 for index in selected) >= 2


@pytest.mark.cuda
def test_stratified_selector_rejects_budget_below_declared_minimum() -> None:
    _load_native()
    units = tuple(
        _NaturalUnit(
            f"layer:{2 if index < 2 else 5}:expert:{index % 2}",
            "expert",
            index,
            index + 1,
            (index,),
            1,
            (),
            False,
            True,
        )
        for index in range(4)
    )
    geometry = replace(
        _geometry((_entry("w", 0, 4),), units, 4, range(4), (), range(4)),
        metadata={
            "selector_quota": {
                "unit_strata": ("layer:2", "layer:2", "layer:5", "layer:5"),
                "minimum_per_stratum": 1,
            }
        },
    )
    with pytest.raises(CATConfigurationError, match="cannot satisfy the declared structural selector quota"):
        _engine(
            "random_sparse_architectural",
            active_ratio=0.25,
            schedule="stratified",
            geometry=geometry,
        )


@pytest.mark.cuda
def test_selector_publication_no_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    _load_native()
    engine = _native_engine(active_count=2)

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("architectural selector must not allocate publication tensors per step")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch, "empty", forbidden)
        guarded.setattr(torch, "zeros", forbidden)
        guarded.setattr(torch, "tensor", forbidden)
        guarded.setattr(torch, "randperm", forbidden)
        guarded.setattr(torch, "empty_like", forbidden)
        guarded.setattr(torch, "zeros_like", forbidden, raising=False)
        for step in range(3):
            engine.select(_VarianceEstimator(), step)

    active_prefix = _prefix(engine.active_indices_buffer, engine.active_count_device)
    assert _selected_unit_ids(engine.geometry, active_prefix)


@pytest.mark.cuda
def test_selector_publishes_runtime_aliases() -> None:
    engine = _engine("random_sparse_architectural")
    active_ptrs: set[int] = set()
    dormant_ptrs: set[int] = set()
    active_count_ptrs: set[int] = set()
    dormant_count_ptrs: set[int] = set()

    for step in range(3):
        active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(), step)
        active_ptrs.add(active.data_ptr())
        dormant_ptrs.add(dormant.data_ptr())
        active_count_ptrs.add(active_count.data_ptr())
        dormant_count_ptrs.add(dormant_count.data_ptr())

    assert active_ptrs == {engine.active_indices_buffer.data_ptr()}
    assert dormant_ptrs == {engine.dormant_indices_buffer.data_ptr()}
    assert active_count_ptrs == {engine.active_count_device.data_ptr()}
    assert dormant_count_ptrs == {engine.dormant_count_device.data_ptr()}


@pytest.mark.cuda
def test_max_variance_requires_scores_and_selects_largest_candidates() -> None:
    engine = _engine("max_var")
    scores = torch.tensor([0.0, 1.0, 7.0, 2.0, 4.0, 5.0, 3.0, 6.0], device="cuda")
    _, active_count, _, _ = engine.select(_VarianceEstimator(scores), 1)
    diagnostics = engine._last_diagnostics
    assert _prefix(engine.active_indices_buffer, active_count) == [0, 5, 6, 7]
    assert diagnostics.selected_unit_ids == ()
    assert tuple(diagnostics.selected_unit_mask_device.cpu().tolist()) == (0.0, 0.0, 1.0)
    assert int(diagnostics.whole_unit_overshoot_device.item()) == 1
    with pytest.raises(Exception, match="requires estimator variance"):
        engine.select(_VarianceEstimator(None), 1)


@pytest.mark.cuda
def test_max_variance_aggregate_ranks_by_variance_density() -> None:
    _load_native()
    engine = _density_engine("max_var")
    scores = torch.tensor([4.0, 4.0, 4.0, 5.0, 5.0], device="cuda")
    _, active_count, _, _ = engine.select(_VarianceEstimator(scores), 1)
    diagnostics = engine._last_diagnostics

    assert _prefix(engine.active_indices_buffer, active_count) == [3, 4]
    assert diagnostics.selected_unit_ids == ()
    assert tuple(diagnostics.selected_unit_mask_device.cpu().tolist()) == (0.0, 1.0)
    assert int(diagnostics.whole_unit_overshoot_device.item()) == 0
    assert float(diagnostics.selected_variance_mass_device.item()) == 10.0
    assert int(diagnostics.operation_counts_device[0].item()) == len(engine.native_unit_ids)
    assert int(diagnostics.operation_counts_device[5].item()) == len(engine.geometry.candidate_indices)


@pytest.mark.cuda
def test_selector_diagnostics_expose_measured_native_operation_counts() -> None:
    """Selection diagnostics expose native operation facts from the executed route."""

    _load_native()
    engine = _density_engine("max_var")
    scores = torch.tensor([4.0, 4.0, 4.0, 5.0, 5.0], device="cuda")
    _, active_count, _, _ = engine.select(_VarianceEstimator(scores), 1)
    diagnostics = engine._last_diagnostics
    counts = diagnostics.operation_counts_device

    assert counts is engine._native_operation_counts
    assert int(counts[0].item()) == len(engine.native_unit_ids)
    assert 0 < int(counts[1].item()) <= len(engine.native_unit_ids) * 3
    assert int(counts[4].item()) == len(engine.geometry.candidate_indices) - int(active_count.item())
    assert int(counts[5].item()) == len(engine.geometry.candidate_indices)


@pytest.mark.cuda
def test_max_variance_aggregate_no_host_transfer_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _load_native()
    engine = _density_engine("max_var")
    scores = torch.tensor([4.0, 4.0, 4.0, 5.0, 5.0], device="cuda")

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("max-variance selector must keep step data on CUDA")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "__bool__", forbidden, raising=False)
        guarded.setattr(torch.cuda, "synchronize", forbidden)
        active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(scores), 1)
        diagnostics = engine._last_diagnostics
        assert active.data_ptr() == engine.active_indices_buffer.data_ptr()
        assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
        assert active_count.data_ptr() == engine.active_count_device.data_ptr()
        assert dormant_count.data_ptr() == engine.dormant_count_device.data_ptr()

    assert _prefix(engine.active_indices_buffer, active_count) == [3, 4]
    assert diagnostics.selected_unit_ids == ()
    assert tuple(diagnostics.selected_unit_mask_device.cpu().tolist()) == (0.0, 1.0)
    assert int(diagnostics.whole_unit_overshoot_device.item()) == 0


@pytest.mark.cuda
def test_max_variance_flat_no_host_transfer_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _flat_engine("max_var")
    scores = torch.tensor([0.0, 1.0, 7.0, 2.0, 4.0], device="cuda")

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("max-variance flat selector must keep step data on CUDA")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "__bool__", forbidden, raising=False)
        active, active_count, dormant, dormant_count = engine.select(_VarianceEstimator(scores), 1)
        assert active.data_ptr() == engine.active_indices_buffer.data_ptr()
        assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
        assert active_count.data_ptr() == engine.active_count_device.data_ptr()
        assert dormant_count.data_ptr() == engine.dormant_count_device.data_ptr()

    assert _prefix(engine.active_indices_buffer, active_count) == [2, 4]


@pytest.mark.cuda
def test_min_variance_flat_no_host_transfer_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minimum-variance selection keeps the claim-bearing path on CUDA."""

    _load_native()
    engine = _flat_engine("min_var")
    scores = torch.tensor([0.0, 1.0, 7.0, 2.0, 4.0], device="cuda")

    def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("minimum-variance selector must keep step data on CUDA")

    with monkeypatch.context() as guarded:
        guarded.setattr(torch.Tensor, "cpu", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "numpy", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "item", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "tolist", forbidden, raising=False)
        guarded.setattr(torch.Tensor, "__bool__", forbidden, raising=False)
        guarded.setattr(torch.cuda, "synchronize", forbidden)
        active, active_count, dormant, dormant_count = engine.select(
            _VarianceEstimator(scores), 1
        )
        assert active.data_ptr() == engine.active_indices_buffer.data_ptr()
        assert dormant.data_ptr() == engine.dormant_indices_buffer.data_ptr()
        assert active_count.data_ptr() == engine.active_count_device.data_ptr()
        assert dormant_count.data_ptr() == engine.dormant_count_device.data_ptr()

    assert _prefix(engine.active_indices_buffer, active_count) == [0, 1]


@pytest.mark.cuda
def test_min_variance_aggregate_ranks_by_variance_density() -> None:
    engine = _density_engine("min_var")
    scores = torch.tensor([1.0, 1.0, 5.0, 3.0, 3.0], device="cuda")
    _, active_count, _, _ = engine.select(_VarianceEstimator(scores), 1)
    diagnostics = engine._last_diagnostics

    assert _prefix(engine.active_indices_buffer, active_count) == [0, 1, 2]
    assert diagnostics.selected_unit_ids == ()
    assert tuple(diagnostics.selected_unit_mask_device.cpu().tolist()) == (1.0, 0.0)
    assert int(diagnostics.whole_unit_overshoot_device.item()) == 1
    assert float(diagnostics.selected_variance_mass_device.item()) == 7.0
