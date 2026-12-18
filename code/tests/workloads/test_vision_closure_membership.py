"""Host checks for counted MNIST and Fashion closure accounting."""

from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from functools import partial

from cat.flops import PartialStepFlops, StepFlops
from cat.index_domain import compact_domain
from experiments.config import load_toml, resolve_extends, validate_resolved_config
from experiments.workloads import fashion_mnist, mnist


def _closure_host_case(name: str, compute: str, channels: tuple[int, ...]):
    """Build the real provider inputs for a host-only closure accounting check."""
    path = Path(f"configs/paper-suite/{name}/cat_ar0p5_lre_random_parameter_{compute}/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = mnist.MNISTConvNet() if name == "mnist_convnet" else fashion_mnist.FashionMNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    ids = tuple(f"conv2:conv_out_channel:{channel}" for channel in channels)
    active = len(geometry.forced_indices) + sum(unit.coordinate_cost for unit in geometry.units if unit.unit_id in ids)
    diagnostics = SimpleNamespace(
        active_count_device=active,
        dormant_count_device=geometry.total_coordinates - active,
        selected_unit_ids=ids,
        lre_observe_facts={"retained_rank": 0, "projection_count": 1,
            "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
            "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0})
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: len(channels) == 32),
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                  settings={"projection_ridge": 1e-6}))
    return config, model, geometry, runtime, SimpleNamespace(diagnostics=diagnostics)


def _closure_provider_scope(geometry):
    """Supply the explicit parameter-closure unit surface required by the provider."""
    unit_ids = tuple(
        unit.unit_id
        for unit in geometry.units
        if unit.family == "conv_out_channel" and unit.unit_id.startswith("conv2:")
    )
    return {
        "unit_ids": unit_ids,
        "component_families": tuple("conv_out_channel" for _ in unit_ids),
    }


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("compute", ["tensor", "cpp"])
@pytest.mark.parametrize("route", ["sparse", "warmup", "full_budget"])
@pytest.mark.parametrize("proof", ["valid", "missing", "invalid", "mismatched"])
def test_closure_forward_proof_dependencies(name: str, compute: str, route: str, proof: str) -> None:
    """Only proved consumed channels support selected forward and exact totals."""
    channels = (1, 7, 29) if route == "sparse" else tuple(range(32))
    config, model, geometry, runtime, selection = _closure_host_case(name, compute, channels)
    if route == "full_budget":
        config = replace(config, cat=replace(config.cat, active_ratio=1.0, active_count=None))
    facts = {"vision_closure_valid": proof != "invalid", "vision_closure_channels": len(channels)}
    if proof == "mismatched":
        facts["vision_closure_channels"] += 1
    result = mnist._vision_image_flop_provider(config=config, model=model, geometry=geometry,
        step=0, examples=1, runtime=runtime, selection=selection, estimate=None,
        flop_facts=None if proof == "missing" else facts,
        **_closure_provider_scope(geometry))
    assert result.operation_flops["vision_convnet_conv1_forward"] == 2 * 28 * 28 * 16 * 9 + 28 * 28 * 16
    assert result.operation_flops["vision_convnet_fc2_forward"] == 2 * 64 * 10 + 10
    assert result.operation_flops["vision_convnet_loss"] == 41
    assert result.operation_flops["vision_convnet_logit_backward"] == 20
    assert result.operation_flops["vision_convnet_softmax_recomputation"] == 39
    assert result.operation_sections["vision_convnet_logit_backward"] == "exact_values"
    assert result.operation_sections["vision_convnet_softmax_recomputation"] == "exact_values"
    assert result.physical_norm_flops == 0
    if proof == "valid":
        assert isinstance(result, StepFlops)
        assert result.operation_flops["vision_convnet_conv2_forward"] == 2 * len(channels) * 14 * 14 * 16 * 9 + len(channels) * 14 * 14
        assert result.operation_flops["vision_convnet_fc1_forward"] == 2 * 49 * len(channels) * 64 + 64
        assert result.operation_sections["vision_convnet_conv2_forward"] == "forward"
        assert result.step_flops == sum(result.section_flops.values())
    else:
        assert isinstance(result, PartialStepFlops)
        assert "vision_convnet_conv2_forward" not in result.operation_flops
        assert "vision_convnet_fc1_forward" not in result.operation_flops
        assert result.section_flops["forward"] is None and result.section_flops["exact_values"] is None
        assert {item[0] for item in result.missing_components} >= {
            "vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}


@pytest.mark.parametrize("failed", ["query", "observe", "both"])
@pytest.mark.parametrize("proof", [True, False])
@pytest.mark.parametrize("source", ["provider", "recorder"])
def test_closure_combined_lowrank_errors(failed: str, proof: bool, source: str,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain closure and section-specific LowRank evidence at the joined boundary."""
    from experiments.metrics.timing import _DeferredStepFlops
    from tests.experiments.test_measurement_contracts import _host_retry_recorder
    from cat.flops import LowRankFlopFactError

    config, model, geometry, runtime, selection = _closure_host_case("mnist_convnet", "tensor", (1, 7, 29))
    recorder = _host_retry_recorder(1)
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    recorder._step_activity = {0: {"realised_active_coordinate_count": selection.diagnostics.active_count_device,
        "realised_dormant_coordinate_count": geometry.total_coordinates - selection.diagnostics.active_count_device,
        "realised_forced_coordinate_count": len(geometry.forced_indices),
        "aggregate_ids_selected": selection.diagnostics.selected_unit_ids}}
    recorder._lre_observe_facts_by_step = {0: selection.diagnostics.lre_observe_facts}
    recorder._lre_query_facts_by_step = {0: selection.diagnostics.lre_query_facts}
    recorder._lre_observe_errors_by_step = {0: "observe sentinel"} if source == "recorder" and failed in ("observe", "both") else {}
    recorder._lre_query_errors_by_step = {0: "query sentinel"} if source == "recorder" and failed in ("query", "both") else {}
    original_sections = mnist._cat_estimator_sections
    def sections(**kwargs):
        """Inject each estimator calculation failure at the provider boundary."""
        part = kwargs.get("only")
        if source == "provider" and (failed == part or failed == "both"):
            raise LowRankFlopFactError(f"{part} sentinel")
        return original_sections(**kwargs)
    monkeypatch.setattr(mnist, "_cat_estimator_sections", sections)
    recorder._lre_query_required_by_step = {0: True}
    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(step=0, examples=1,
        selection=selection, estimate=None,
        step_flops_provider=partial(
            mnist._vision_image_flop_provider,
            config=config, model=model, geometry=geometry, **_closure_provider_scope(geometry),
        ),
        host_flop_facts={"vision_closure_valid": proof, "vision_closure_channels": 3})]
    recorder._materialize_deferred_calculated_step_flops([0])
    row = recorder._calculated_flop_rows[0]
    expected = {"section_flops.estimate_dormant": "query sentinel"} if failed in ("query", "both") else {}
    if failed in ("observe", "both"):
        expected["section_flops.observe_active"] = "observe sentinel"
    actual = {error["field"]: error["message"] for error in recorder._flop_measurement_errors
              if error["code"] == "missing_lowrank_flop_facts"}
    assert actual == expected
    for error in recorder._flop_measurement_errors:
        if error["code"] == "missing_lowrank_flop_facts":
            assert error == {"code": "missing_lowrank_flop_facts", "global_step": 0,
                             "field": error["field"], "expected": "complete LowRank FLOP facts",
                             "observed": None, "message": expected[error["field"]]}
    if failed == "query":
        assert row["section_flops"]["observe_active"] is not None
    if failed == "observe":
        assert row["section_flops"]["estimate_dormant"] is not None
    assert row["operation_flops"]["vision_convnet_fc2_forward"] == 1290
    assert row["section_flops"]["loss"] == 41 and row["step_flops"] is None
    if not proof:
        assert {error["field"] for error in recorder._flop_measurement_errors
                if error["code"] == "missing_flop_component"} >= {
                    "vision_parameter_closure_forward", "vision_parameter_closure_exact_values"}
    monkeypatch.setattr(mnist, "_cat_estimator_sections", original_sections)
    full_config, full_model, full_geometry, full_runtime, full_selection = _closure_host_case(
        "mnist_convnet", "tensor", tuple(range(32)))
    full_selection.diagnostics.lre_query_error = "inapplicable query sentinel"
    full_result = mnist._vision_image_flop_provider(
        config=full_config, model=full_model, geometry=full_geometry, step=0, examples=1,
        runtime=full_runtime, selection=full_selection, estimate=None,
        flop_facts={"vision_closure_valid": True, "vision_closure_channels": 32},
        **_closure_provider_scope(full_geometry))
    assert not isinstance(full_result, PartialStepFlops) or all(
        item[0] != "section_flops.estimate_dormant" for item in full_result.missing_components)
    runtime.estimator.options.name = "zero"
    selection.diagnostics.lre_query_error = "inapplicable query sentinel"
    selection.diagnostics.lre_observe_error = "inapplicable observation sentinel"
    zero_result = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry, step=0, examples=1,
        runtime=runtime, selection=selection, estimate=None,
        flop_facts={"vision_closure_valid": True, "vision_closure_channels": 3},
        **_closure_provider_scope(geometry))
    assert not isinstance(zero_result, PartialStepFlops) or all(
        not item[0].startswith("section_flops.") for item in zero_result.missing_components)


def test_counted_closure_membership() -> None:
    """Bind the real disjoint closure geometry to the private device check."""
    path = Path("configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_tensor/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    geometry = mnist._build_vision_geometry(mnist.MNISTConvNet(), config)
    def runs(indices):
        """Use the same run representation as the real coordinate binding."""
        return tuple((run.start, run.stop, run.step) for run in compact_domain(indices).runs)
    component_runs = tuple(runs(unit.flat_indices) for unit in geometry.units)
    forced_runs = runs(geometry.forced_indices)
    owners = mnist._vision_closure_coordinate_owners(geometry.total_coordinates, component_runs, forced_runs)
    expected = [-1] * geometry.total_coordinates
    for ordinal, unit in enumerate(geometry.units):
        for index in unit.flat_indices:
            expected[index] = ordinal
    assert owners.tolist() == expected
    assert len(geometry.forced_indices) == 874
    assert all(unit.coordinate_cost == 3281 for unit in geometry.units)
    with pytest.raises(ValueError):
        mnist._vision_closure_coordinate_owners(geometry.total_coordinates, component_runs, forced_runs[:-1])
    with pytest.raises(ValueError):
        mnist._vision_closure_coordinate_owners(geometry.total_coordinates, component_runs, forced_runs + (forced_runs[0],))
    def oracle(active, count, channels, consumed):
        """Check the real geometry by direct set equality, ignoring the suffix."""
        if count < 0 or count > len(active) or not channels:
            return False
        expected_set = set(geometry.forced_indices)
        for channel in channels:
            expected_set.update(geometry.units[channel].flat_indices)
        prefix = active[:count]
        return prefix == sorted(expected_set) and consumed == sorted(channels)
    def host_proof(active, count, channels, consumed):
        """Model the device proof against the setup-owned coordinate owners."""
        if count < 0 or count > len(active) or not channels or consumed != sorted(channels):
            return False
        expected_count = len(geometry.forced_indices) + sum(geometry.units[c].coordinate_cost for c in channels)
        if count != expected_count:
            return False
        prefix = active[:count]
        return all(0 <= value < geometry.total_coordinates
                   and (int(owners[value]) == -1 or int(owners[value]) in channels)
                   and (position == 0 or prefix[position - 1] < value)
                   for position, value in enumerate(prefix))
    for channels in ((1,), (1, 7, 29), tuple(range(32))):
        prefix = sorted((*geometry.forced_indices,
            *(index for channel in channels for index in geometry.units[channel].flat_indices)))
        assert oracle(prefix + [-1, 9999999], len(prefix), channels, list(channels))
        assert not oracle(prefix[1:], len(prefix) - 1, channels, list(channels))
        assert not oracle(prefix + [prefix[-1]], len(prefix) + 1, channels, list(channels))
        assert not oracle([prefix[1], prefix[0], *prefix[2:]], len(prefix), channels, list(channels))
        assert not oracle(prefix, -1, channels, list(channels))
        assert not oracle(prefix, len(prefix) + 1, channels, list(channels))
        assert not oracle(prefix, len(prefix), channels, list(reversed(channels)) + [channels[0]])
        assert not oracle(prefix, len(prefix), channels, [0] * len(channels))
        selected_coordinate = geometry.units[channels[0]].flat_indices[0]
        missing_selected = [value for value in prefix if value != selected_coordinate]
        cases = [
            (prefix + [-1, 9999999], len(prefix), list(channels)),
            (prefix[1:], len(prefix) - 1, list(channels)),
            (missing_selected, len(missing_selected), list(channels)),
            (prefix + [geometry.total_coordinates], len(prefix) + 1, list(channels)),
            (prefix + [prefix[-1]], len(prefix) + 1, list(channels)),
            ([prefix[1], prefix[0], *prefix[2:]], len(prefix), list(channels)),
            (prefix, -1, list(channels)), (prefix, len(prefix) + 1, list(channels)),
            (prefix, len(prefix), list(reversed(channels))),
            (prefix, len(prefix), [channels[0]] * len(channels)),
        ]
        for active, count, consumed in cases:
            assert host_proof(active, count, channels, consumed) == oracle(active, count, channels, consumed)


def test_counted_closure_confirmed_prefix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Only confirmed slot-owned facts reach the matching bound provider."""
    from tests.experiments.test_measurement_contracts import _host_retry_recorder

    path = Path("configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_tensor/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    model = mnist.MNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    recorder = _host_retry_recorder(3)
    recorder.result_dir = tmp_path
    recorder._vision_closure_fact_snapshots = torch.empty((3, 2), dtype=torch.int64)
    recorder._step_activity = {}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._calculated_flop_rows = []
    recorder._flushed_step_rows = {}
    recorder._training_flops = 0
    recorder._lowrank_flop_error = None
    recorder._deferred_calculated_step_flops = []
    recorder.section_flops_enabled = True
    monkeypatch.setattr(recorder, "_require_unsealed_diagnostic", lambda: None)
    monkeypatch.setattr(recorder, "_flops_applicable", lambda private: True)
    monkeypatch.setattr(recorder, "_snapshot_dormant_clip_scale_fact", lambda step, facts: None)
    monkeypatch.setattr(recorder, "_snapshot_moe_route_facts", lambda provider, step: None)
    recorder._lre_observe_fact_steps = {0, 1, 2}
    calls = []
    bound = partial(
        mnist._vision_image_flop_provider,
        config=config, model=model, geometry=geometry, **_closure_provider_scope(geometry),
    )
    def provider(**kwargs):
        """Record the joined proof and execute the actual image ledger."""
        calls.append((kwargs["step"], dict(kwargs.get("flop_facts", {}))))
        return bound(**kwargs)
    owners = torch.full((geometry.total_coordinates,), -1, dtype=torch.int64)
    for ordinal, unit in enumerate(geometry.units):
        owners[list(unit.flat_indices)] = ordinal
    state = {"closure_owners": owners,
             "closure_sizes": torch.tensor([unit.coordinate_cost for unit in geometry.units]),
             "closure_forced": len(geometry.forced_indices),
             "parameter_closure_channels": torch.empty(3, dtype=torch.int64)}
    mask = torch.zeros(len(geometry.units), dtype=torch.float32)
    indices = torch.empty(geometry.total_coordinates, dtype=torch.int64)
    count_device = torch.zeros((), dtype=torch.int64)
    def device_check(active, count, actual_owners, unit_mask, consumed, sizes, forced, output):
        """Model the device boundary without accessing CUDA."""
        prefix = active[:int(count)].tolist()
        selected = [i for i, value in enumerate(unit_mask.tolist()) if value == 1.0]
        expected = sorted((*geometry.forced_indices,
            *(i for unit in geometry.units if int(unit.unit_id.rsplit(":", 1)[1]) in selected for i in unit.flat_indices)))
        output[:] = torch.tensor((int(prefix == expected and consumed.tolist() == selected), len(selected)))
        assert actual_owners is owners and sizes is state["closure_sizes"] and forced == len(geometry.forced_indices)
    monkeypatch.setattr(torch.ops.CAT, "vision_closure_membership_out", device_check, raising=False)
    staged_provider = partial(provider, closure_state=state)
    recorder._step_slots = {0: 0, 1: 1, 3: 2}
    for step, channels in ((0, (1, 7, 29)), (1, (0, 2, 8)), (3, (3, 4, 5))):
        ids = tuple(f"conv2:conv_out_channel:{channel}" for channel in channels)
        count = len(geometry.forced_indices) + sum(unit.coordinate_cost for unit in geometry.units if unit.unit_id in ids)
        recorder._step_activity[step] = {"realised_active_coordinate_count": count,
            "realised_dormant_coordinate_count": geometry.total_coordinates - count,
            "realised_forced_coordinate_count": len(geometry.forced_indices), "aggregate_ids_selected": ids}
        recorder._lre_observe_facts_by_step[step] = {"retained_rank": 0, "projection_count": 1,
            "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)}
        recorder._lre_query_facts_by_step[step] = {"rescue_count": 0, "eigen_floor_rescue_count": 0,
            "jitter_retry_count": 0, "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
            "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
        actual = sorted((*geometry.forced_indices,
            *(i for unit in geometry.units if unit.unit_id in ids for i in unit.flat_indices)))
        indices[:count] = torch.tensor(actual)
        count_device.fill_(count)
        mask.zero_()
        mask[list(channels)] = 1
        state["parameter_closure_channels"][:] = torch.tensor(channels)
        runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda _step: False),
            estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"), settings={"projection_ridge": 1e-6}))
        selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(
            active_count_device=count_device, selected_unit_mask_device=mask))
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=runtime, selection=selection,
                                               estimate=None, step_flops_provider=staged_provider)
    indices.zero_()
    mask.zero_()
    state["parameter_closure_channels"].zero_()
    recorder._last_flushed_completed_step = 0
    recorder.execution_report_reader = None
    recorder._native_dense_report_bound = False
    recorder._device_step_activity = {}
    recorder._step_outcomes = {0: "completed", 1: "completed", 3: "failed"}
    recorder._step_activity[3]["realised_active_coordinate_count"] = 0
    recorder._pending_completed_work = {0: (1, 0), 1: (1, 0)}
    recorder._slot_steps = {0: 0, 1: 1, 2: 3}
    recorder._completed_examples = recorder._completed_tokens = 0
    released = []
    recorder._step_recorder = SimpleNamespace(release_slot=lambda slot: released.append(slot))
    monkeypatch.setattr(recorder, "_check_route_statuses", lambda step: None)
    monkeypatch.setattr(recorder, "_materialize_deferred_selected_energy_rows", lambda steps: None)
    monkeypatch.setattr(recorder, "_materialize_lre_observe_facts", lambda steps: None)
    monkeypatch.setattr(recorder, "_store_flushed_step", lambda step: None)
    recorder._flush_completed_prefix(2, synchronize=False)
    assert calls == [(0, {"vision_closure_valid": True, "vision_closure_channels": 3}),
                     (1, {"vision_closure_valid": True, "vision_closure_channels": 3})]
    assert len(recorder._calculated_flop_rows) == 2
    assert released == [0, 1] and 3 in recorder._step_slots
    assert [row.step for row in recorder._deferred_calculated_step_flops] == [3]
    recorder._step_slots[2] = 0
    recorder._slot_steps[0] = 2
    recorder._step_outcomes[2] = "completed"
    recorder._pending_completed_work[2] = (1, 0)
    recorder._step_activity[2] = dict(recorder._step_activity[1])
    recorder._lre_observe_fact_steps.add(2)
    recorder._lre_observe_facts_by_step[2] = dict(recorder._lre_observe_facts_by_step[1])
    recorder._lre_query_facts_by_step[2] = dict(recorder._lre_query_facts_by_step[1])
    channels = (0, 2, 8)
    ids = tuple(f"conv2:conv_out_channel:{channel}" for channel in channels)
    actual = sorted((*geometry.forced_indices,
        *(i for unit in geometry.units if unit.unit_id in ids for i in unit.flat_indices)))
    indices[:len(actual)] = torch.tensor(actual)
    count_device.fill_(len(actual))
    mask[list(channels)] = 1
    state["parameter_closure_channels"][:] = torch.tensor((0, 2, 9))
    selection = SimpleNamespace(active_indices=indices, diagnostics=SimpleNamespace(
        active_count_device=count_device, selected_unit_mask_device=mask))
    recorder.record_calculated_step_flops(step=2, examples=1, runtime=runtime, selection=selection,
                                           estimate=None, step_flops_provider=staged_provider)
    recorder._flush_completed_prefix(3, synchronize=False)
    assert calls[-1] == (2, {"vision_closure_valid": False, "vision_closure_channels": 3})
    assert released == [0, 1, 0]
    assert [row.step for row in recorder._deferred_calculated_step_flops] == [3]
    assert all(row["global_step"] != 3 for row in recorder._calculated_flop_rows)
    assert all(error["global_step"] != 3 for error in recorder._flop_measurement_errors)
    assert recorder._calculated_flop_rows[-1]["step_flops"] is None
    assert all(row["step_flops"] is not None for row in recorder._calculated_flop_rows[:2])


@pytest.mark.parametrize("name", ["mnist_convnet", "fashion_convnet"])
@pytest.mark.parametrize("compute", ["tensor", "cpp"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("channels,configured_full", [
    ((1,), False), ((1, 7, 29), False), (tuple(range(32)), False), (tuple(range(32)), True)])
def test_counted_closure_ledger(name: str, compute: str, batch: int,
                                channels: tuple[int, ...], configured_full: bool) -> None:
    """A proved closure uses its realised channel count for exact arithmetic."""
    path = Path(f"configs/paper-suite/{name}/cat_ar0p5_lre_random_parameter_{compute}/seed0/experiment.toml")
    config = validate_resolved_config(resolve_extends(path, load_toml(path)), source_config=path)
    if configured_full:
        config = replace(config, cat=replace(config.cat, active_ratio=1.0, active_count=None))
    torch.random.default_generator.manual_seed(431)
    model = mnist.MNISTConvNet() if name == "mnist_convnet" else fashion_mnist.FashionMNISTConvNet()
    geometry = mnist._build_vision_geometry(model, config)
    ids = tuple(f"conv2:conv_out_channel:{channel}" for channel in channels)
    count = len(geometry.forced_indices) + sum(unit.coordinate_cost for unit in geometry.units if unit.unit_id in ids)
    selected = torch.tensor(sorted((*geometry.forced_indices,
        *(index for unit in geometry.units if unit.unit_id in ids for index in unit.flat_indices))), dtype=torch.int64)
    assert selected.numel() == count
    spans = tuple((entry.name, entry.offset_start, entry.offset_end) for entry in geometry.entries)
    state = {}
    inputs = torch.randn(batch, 1, 28, 28)
    target = torch.arange(batch, dtype=torch.int64)
    logits = mnist._forward_convnet_with_parameter_closure(model, inputs, state, selected, torch.tensor(count), spans)
    state["logits"] = logits.detach()
    state["target"] = target
    assert state["parameter_closure_channels"].tolist() == list(channels)
    F.cross_entropy(logits, target).backward()
    expected = torch.cat([parameter.grad.reshape(-1) for parameter in model.parameters()])[selected]
    actual = torch.empty(count, dtype=torch.float32)
    mnist._vision_parameter_closure_selected_values(
        state=state, model=model, parameter_spans=spans, active_indices=selected,
        active_count=torch.tensor(count), values=actual,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    diagnostics = SimpleNamespace(
        active_count_device=count,
        dormant_count_device=geometry.total_coordinates - count,
        selected_unit_ids=ids,
        lre_observe_facts={"retained_rank": 0, "projection_count": 1,
                           "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)},
        lre_query_facts={"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                         "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                         "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0},
    )
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda _step: len(channels) == 32),
        estimator=SimpleNamespace(options=SimpleNamespace(name="lowrank_diagonal"),
                                  settings={"projection_ridge": 1e-6}),
    )
    result = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry, step=0, examples=batch,
        runtime=runtime, selection=SimpleNamespace(diagnostics=diagnostics), estimate=None,
        flop_facts={"vision_closure_valid": True, "vision_closure_channels": len(channels)},
        **_closure_provider_scope(geometry),
    )
    k = len(channels)
    exact = (39 * batch + 20 * batch + 2 * batch * 10 * 64 + batch * 64
             + 2 * batch * 64 * 49 * k + batch * k * 49 + batch * k * 14 * 14
             + 2 * batch * k * 14 * 14 * 16 * 9 + batch * 16 * 14 * 14
             + batch * 16 * 28 * 28 + 2 * batch * 16 * 28 * 28 * 9
             + 16 * (batch * 28 * 28 - 1) + 2 * batch * k * 14 * 14 * 16 * 9
             + k * (batch * 14 * 14 - 1) + 2 * batch * 64 * 49 * k + 64 * (batch - 1)
             + 2 * batch * 10 * 64 + 10 * (batch - 1))
    assert isinstance(result, StepFlops)
    assert result.section_flops["exact_values"] == exact
    assert result.step_flops == sum(result.section_flops.values())
    expected_operations = {
        "vision_closure_fc2_input_adjoint": 2 * batch * 10 * 64,
        "vision_closure_fc1_relu_adjoint": batch * 64,
        "vision_closure_fc1_input_adjoint": 2 * batch * 64 * 49 * k,
        "vision_closure_pool2_scatter": batch * k * 49,
        "vision_closure_conv2_relu_adjoint": batch * k * 14 * 14,
        "vision_closure_conv2_input_adjoint": 2 * batch * k * 14 * 14 * 16 * 9,
        "vision_closure_pool1_scatter": batch * 16 * 14 * 14,
        "vision_closure_conv1_relu_adjoint": batch * 16 * 28 * 28,
        "vision_closure_conv1_gradient": 2 * batch * 16 * 28 * 28 * 9 + 16 * (batch * 28 * 28 - 1),
        "vision_closure_conv2_gradient": 2 * batch * k * 14 * 14 * 16 * 9 + k * (batch * 14 * 14 - 1),
        "vision_closure_fc1_gradient": 2 * batch * 64 * 49 * k + 64 * (batch - 1),
        "vision_closure_fc2_gradient": 2 * batch * 10 * 64 + 10 * (batch - 1),
    }
    for operation, expected_value in expected_operations.items():
        assert result.operation_flops[operation] == expected_value
        assert result.operation_sections[operation] == "exact_values"
    for facts in (None, {"vision_closure_valid": False, "vision_closure_channels": k},
                  {"vision_closure_valid": True, "vision_closure_channels": k + 1}):
        partial_result = mnist._vision_image_flop_provider(
            config=config, model=model, geometry=geometry, step=0, examples=batch,
            runtime=runtime, selection=SimpleNamespace(diagnostics=diagnostics), estimate=None,
            flop_facts=facts, **_closure_provider_scope(geometry))
        assert isinstance(partial_result, PartialStepFlops)
        assert partial_result.section_flops["exact_values"] is None
    diagnostics.active_count_device = count - 1
    contradictory = mnist._vision_image_flop_provider(
        config=config, model=model, geometry=geometry, step=0, examples=batch,
        runtime=runtime, selection=SimpleNamespace(diagnostics=diagnostics), estimate=None,
        flop_facts={"vision_closure_valid": True, "vision_closure_channels": k},
        **_closure_provider_scope(geometry))
    assert isinstance(contradictory, PartialStepFlops)
    assert contradictory.section_flops["exact_values"] is None
