"""Declared overlapping windows use grouped schedules and persistent publication."""

from __future__ import annotations

from dataclasses import replace
import random
from pathlib import Path

import pytest
import torch

from cat.common import CATConfigurationError, derive_seed
from cat.coordinates import _prepare_geometry
from cat.selectors.base import SelectorEngine
from cat.step import CATStep, build_cat_step
from experiments.config import load_and_validate_config
from experiments.workloads._reference import build_public_cat_step, public_cat_options
from experiments.workloads.quantum import VQC252Model

pytestmark = pytest.mark.cuda
SURFACES = ("vqc", "d8_2", "d8_4")
METHODS = ("zero", "gaussian_lre", "vine_copula")
DESCRIPTORS = ("active_parameter_descriptors", "dormant_parameter_descriptors",
               "active_owner_descriptors", "dormant_owner_descriptors",
               "active_forced_gradient_descriptors", "dormant_forced_gradient_descriptors",
               "active_exact_pack_descriptors", "dormant_exact_pack_descriptors")


def _starts(surface: str) -> tuple[tuple[int, ...], int, int]:
    """Return the literal specification windows independently of CAT geometry."""
    if surface == "vqc":
        return (0, 26, 52, 78, 104, 130, 156, 182, 208, 226), 26, 252
    width = int(surface[-1])
    return tuple(range(9 - width)), width, 8


def _card(surface: str, seed: int, method: str) -> object:
    """Load an existing paper condition with its numerical and optimiser settings."""
    if surface == "vqc":
        protocol = "quantum_vqc_vine_252"
        condition = f"cat_ar0p1_{method}_random_sparse_architectural_vqc_vine_window_gradient_dense"
    else:
        protocol = "vine_d8_synthetic"
        condition = f"cat_ac{surface[-1]}_{method}_random_sparse_architectural_vine_d8_window_none_dense"
    return load_and_validate_config(Path("configs/paper-suite") / protocol / condition / f"seed{seed}/experiment.toml")


def _unexecuted(*args: object, **kwargs: object) -> None:
    """Selection-only construction must never execute acquisition callbacks."""
    raise AssertionError("Construction or selection invoked a workload callback")


def _construct(surface: str, seed: int = 0, method: str = "zero", *, wrapped: bool = False) -> tuple[CATStep, torch.nn.Module]:
    """Construct actual model and estimator owners with the unchanged paper settings."""
    config = _card(surface, seed if seed in (0, 1, 2) else 0, method)
    model = VQC252Model(root_seed=seed) if surface == "vqc" else torch.nn.Linear(8, 1, bias=False, device="cuda")
    starts, _, _ = _starts(surface)
    planned_steps = 256 + 2 * len(starts) + 3
    if wrapped:
        owner = build_public_cat_step(config=config, model=model, forward_fn=_unexecuted,
            loss_fn=_unexecuted, exact_fn=_unexecuted, planned_steps=planned_steps)
    else:
        options, selector, estimator, distribution = public_cat_options(config)
        owner = build_cat_step(model, options=replace(options, seed=seed, planned_steps=planned_steps),
            selector=selector, estimator=estimator, distribution=distribution,
            loss_fn=_unexecuted, exact_values_fn=_unexecuted)
    return owner, model


def _expected_rows(surface: str, seed: int) -> tuple[tuple[int, ...], ...]:
    """Compute the specified group permutations using only literal window starts."""
    starts, width, dimension = _starts(surface)
    sparse = []
    for group in range(3):
        order = list(starts)
        counters = (group,) if surface == "vqc" else (width, group)
        random.Random(derive_seed(seed, "selector", *counters)).shuffle(order)
        sparse.extend(tuple(range(start, start + width)) for start in order)
    return (tuple(range(dimension)),) * 256 + tuple(sparse[:2 * len(starts) + 3])


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("seed", (0, 1, 2))
@pytest.mark.parametrize("method", METHODS)
def test_window_public_construction_from_condition_cards(surface: str, seed: int, method: str) -> None:
    """Every matched condition constructs the same real window schedule and geometry."""
    owner, model = _construct(surface, seed, method)
    starts, width, dimension = _starts(surface)
    geometry = owner._geometry
    assert geometry.total_coordinates == dimension
    assert owner._options.warmup_steps == 256
    assert tuple(geometry.trainable_indices) == tuple(geometry.candidate_indices) == tuple(range(dimension))
    assert not geometry.forced_indices
    assert tuple(tuple(unit.flat_indices) for unit in geometry.units) == tuple(tuple(range(start, start + width)) for start in starts)
    assert len({unit.unit_id for unit in geometry.units}) == len(starts)
    assert tuple(name for name, _ in geometry.parameters) == tuple(name for name, _ in model.named_parameters())
    assert all(left is right for (_, left), (_, right) in zip(geometry.parameters, model.named_parameters(), strict=True))
    assert owner.selector.fatal_selector_status is owner.estimator.runtime.fatal_selector_status
    assert owner.selector.fatal_estimator_status is owner.estimator.fatal_estimator_status
    assert owner._cat_selection_schedule_host == _expected_rows(surface, seed)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("seed", (0, 1, 2, 11))
def test_window_group_permutations_match_independent_reference(surface: str, seed: int) -> None:
    """Private group shuffles preserve global RNG state and visit every window once."""
    from cat.step import _private_quantum_schedule

    owner, _ = _construct(surface, seed)
    python_state = random.getstate()
    torch_state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state().clone()
    rows = _private_quantum_schedule(owner._model, owner._options, owner.selector, owner._geometry)
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_state)
    assert rows == owner._cat_selection_schedule_host == _expected_rows(surface, seed)
    assert _construct(surface, seed)[0]._cat_selection_schedule_host == rows
    starts, width, dimension = _starts(surface)
    expected_windows = {tuple(range(start, start + width)) for start in starts}
    assert rows[:256] == (tuple(range(dimension)),) * 256
    for group in range(2):
        actual = rows[256 + group * len(starts):256 + (group + 1) * len(starts)]
        assert len(actual) == len(set(actual)) == len(starts)
        assert set(actual) == expected_windows
    assert len(rows[-3:]) == len(set(rows[-3:])) == 3


@pytest.mark.parametrize("surface", SURFACES)
def test_window_publication_uses_retained_canonical_storage(surface: str) -> None:
    """Real native publication fills counted partitions and every parameter descriptor."""
    owner, _ = _construct(surface)
    selector = owner.selector
    expected = _expected_rows(surface, 0)
    _, _, dimension = _starts(surface)
    outputs = (selector.active_indices_buffer, selector.dormant_indices_buffer,
               selector.active_count_device, selector.dormant_count_device)
    pointers = tuple(tensor.data_ptr() for tensor in outputs)
    descriptor_pointers = tuple(getattr(selector, name).data_ptr() for name in DESCRIPTORS)
    parameter_ranges = ((0, 12), (12, 252)) if surface == "vqc" else ((0, 8),)
    for step in (0, 255, *range(256, len(expected))):
        active, active_count, dormant, dormant_count = owner._select(step)
        torch.cuda.synchronize()
        assert tuple(tensor.data_ptr() for tensor in (active, dormant, active_count, dormant_count)) == pointers
        assert active.data_ptr() != owner._cat_selection_schedule_device[0][step].data_ptr()
        active_expected = expected[step]
        dormant_expected = tuple(index for index in range(dimension) if index not in active_expected)
        assert int(active_count.item()) == len(active_expected)
        assert int(dormant_count.item()) == len(dormant_expected)
        assert tuple(active[:len(active_expected)].tolist()) == active_expected
        assert tuple(dormant[:len(dormant_expected)].tolist()) == dormant_expected
        for name in DESCRIPTORS:
            indices = active_expected if name.startswith("active_") else dormant_expected
            descriptors = [[sum(index < start for index in indices),
                            sum(start <= index < stop for index in indices)]
                           for start, stop in parameter_ranges]
            assert getattr(selector, name).tolist() == descriptors
        assert tuple(getattr(selector, name).data_ptr() for name in DESCRIPTORS) == descriptor_pointers
        diagnostics = selector._last_diagnostics
        ids = tuple(unit.unit_id for unit in owner._geometry.units
                    if step < 256 or tuple(unit.flat_indices) == active_expected)
        assert diagnostics.aggregate_ids_selected == ids
        assert diagnostics.operation_counts_device is None
        assert diagnostics.selected_variance_mass_device is None
        assert selector.fatal_selector_status.item() == selector.fatal_estimator_status.item() == 0


def test_window_schedule_plain_tuple_handoff() -> None:
    """The existing workload wrapper forwards the same immutable schedule object."""
    owner, model = _construct("vqc", wrapped=True)
    rows = owner._cat_selection_schedule_host
    assert isinstance(rows, tuple) and all(isinstance(row, tuple) for row in rows)
    assert not hasattr(model, "_cat_selection_schedule_host")
    assert not hasattr(owner._model, "_cat_selection_schedule_host")
    assert rows == _expected_rows("vqc", 0)
    for step in (0, 255, 256, 265, 266, len(rows) - 1):
        active, count, _, _ = owner._select(step)
        torch.cuda.synchronize()
        assert tuple(active[:int(count.item())].tolist()) == rows[step]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("fatal_name", ("fatal_selector_status", "fatal_estimator_status"))
def test_window_publication_has_no_step_allocation_or_host_read(
    surface: str, fatal_name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scheduled publication reuses storage and obeys each persistent fatal latch."""
    owner, _ = _construct(surface)
    selector = owner.selector
    schedule = owner._cat_selection_schedule_host
    records = owner._window_schedule_diagnostics
    schedule_pointers = tuple(value.data_ptr() for value in owner._cat_selection_schedule_device)
    outputs = (selector.active_indices_buffer, selector.active_count_device,
               selector.dormant_indices_buffer, selector.dormant_count_device,
               *(getattr(selector, name) for name in DESCRIPTORS))
    pointers = tuple(value.data_ptr() for value in outputs)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Scheduled publication allocated storage or read device values on the host")

    with monkeypatch.context() as guard:
        for name in ("empty", "zeros", "ones", "full", "tensor", "arange", "randperm",
                     "empty_like", "zeros_like", "ones_like", "full_like"):
            guard.setattr(torch, name, forbidden)
        for name in ("clone", "item", "cpu", "numpy", "tolist", "__bool__"):
            guard.setattr(torch.Tensor, name, forbidden)
        for step in (0, 255, 256, 257, len(schedule) - 1):
            owner._select(step)
    torch.cuda.synchronize()
    assert tuple(selector.active_indices_buffer[:int(selector.active_count_device.item())].tolist()) == schedule[-1]
    before = tuple(value.clone() for value in outputs)
    getattr(selector, fatal_name).fill_(7)
    owner._select(256)
    torch.cuda.synchronize()
    assert all(torch.equal(left, right) for left, right in zip(before, outputs, strict=True))
    assert getattr(selector, fatal_name).item() == 7
    assert tuple(value.data_ptr() for value in outputs) == pointers
    assert owner._window_schedule_diagnostics is records
    assert tuple(value.data_ptr() for value in owner._cat_selection_schedule_device) == schedule_pointers
    assert selector._native_candidate_unit_ids is None
    assert selector._native_unit_order is None
    assert selector._native_unit_scores is None


@pytest.mark.parametrize("surface", SURFACES)
def test_window_metadata_rejects_malformed_and_preserves_disjoint_rules(surface: str) -> None:
    """Exact window admission cannot disable ordinary partition validation."""
    owner, _ = _construct(surface)
    selector = owner.selector
    geometry = owner._geometry
    first, second, *tail = geometry.units
    bad_units = (
        (first, replace(second, unit_id=first.unit_id), *tail),
        geometry.units[:-1],
        (*geometry.units, replace(first, unit_id="extra")),
        (replace(first, flat_indices=tuple(range(1, first.coordinate_cost + 1))), second, *tail),
        (replace(first, coordinate_cost=first.coordinate_cost - 1), second, *tail),
        (replace(first, forced_active=True), second, *tail),
        (replace(first, sparsify_enabled=False), second, *tail),
        (replace(first, family="linear_row"), second, *tail),
        (replace(first, flat_start=1), second, *tail),
        (replace(first, flat_stop=first.flat_stop + 1), second, *tail),
    )
    for units in bad_units:
        with pytest.raises(CATConfigurationError, match="window"):
            replace(selector, geometry=replace(geometry, units=units))
    for malformed in (
        replace(geometry, forced_indices=(0,)),
        replace(geometry, candidate_indices=tuple(range(1, geometry.total))),
        replace(geometry, trainable_indices=tuple(range(1, geometry.total))),
        replace(geometry, total_coordinates=geometry.total_coordinates + 1),
        replace(geometry, metadata={"selector_quota": {}}),
    ):
        with pytest.raises(CATConfigurationError):
            replace(selector, geometry=malformed)
    for changes in ({"active_ratio": None, "active_count": 1}, {"schedule": "stratified"},
                    {"selector_name": "random"}):
        with pytest.raises(CATConfigurationError):
            replace(selector, **changes)
    with pytest.raises(CATConfigurationError, match="CAT setup schedule"):
        selector.select(owner.estimator, 256)

    model = torch.nn.Linear(3, 2, bias=False, device="cuda")
    ordinary = _prepare_geometry(model, model.weight.device, selector_unit="linear_row")
    engine = SelectorEngine(geometry=ordinary, root_seed=0, active_ratio=None, active_count=3,
        warmup_steps=0, fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        active_indices_buffer=ordinary.active_indices, dormant_indices_buffer=ordinary.dormant_indices,
        active_count_device=ordinary.active_count, dormant_count_device=ordinary.dormant_count,
        selector_name="random_sparse_architectural", selector_unit="linear_row")
    first, second = ordinary.units
    invalid = (
        ((first, replace(second, flat_indices=first.flat_indices)), "disjoint"),
        ((first,), "exactly partition"),
        ((first, replace(second, flat_indices=(4, 5, 6))), "candidate domain"),
    )
    for units, message in invalid:
        with pytest.raises(CATConfigurationError, match=message):
            replace(engine, geometry=replace(ordinary, units=units))
    active, count, dormant, dormant_count = engine.select(owner.estimator, 0)
    torch.cuda.synchronize()
    assert count.item() == dormant_count.item() == 3
    assert set(active[:3].tolist()) | set(dormant[:3].tolist()) == set(range(6))
    assert tuple(active[:3].tolist()) in tuple(tuple(unit.flat_indices) for unit in ordinary.units)
    assert engine.fatal_selector_status.item() == engine.fatal_estimator_status.item() == 0
