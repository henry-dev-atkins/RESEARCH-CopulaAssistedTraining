"""Checked partial FLOP evidence remains distinct from complete step counts."""

import pytest
import torch
from types import SimpleNamespace

from cat import flops
from experiments.measurements import UnifiedMeasurements
from experiments.metrics.timing import _DeferredStepFlops


def test_partial_flop_evidence_keeps_known_and_unknown_sections() -> None:
    evidence = flops.build_partial_step_flops(
        operation_flops={"forward_matmul": 9},
        operation_sections={"forward_matmul": "forward"},
        complete_sections=tuple(section for section in flops.FLOP_SECTION_IDS if section != "exact_values"),
        missing_components=(("backward", "exact_values", "missing input counts"),),
        physical_norm_flops=None,
    )
    assert evidence.section_flops["forward"] == 9
    assert evidence.section_flops["optimizer_state"] == 0
    assert evidence.section_flops["exact_values"] is None
    assert evidence.physical_norm_flops is None


def test_partial_flop_evidence_rejects_contradictory_completeness() -> None:
    with pytest.raises(ValueError, match="complete"):
        flops.build_partial_step_flops(
            operation_flops={}, operation_sections={}, complete_sections=("exact_values",),
            missing_components=(("backward", "exact_values", "missing input counts"),),
            physical_norm_flops=None,
        )


def test_partial_flop_evidence_rejects_unexplained_section() -> None:
    """Every incomplete section needs its own missing-component explanation."""
    with pytest.raises(ValueError, match="incomplete"):
        flops.build_partial_step_flops(
            operation_flops={}, operation_sections={},
            complete_sections=tuple(section for section in flops.FLOP_SECTION_IDS
                                    if section not in {"forward", "exact_values"}),
            missing_components=(("backward", "exact_values", "unavailable"),),
            physical_norm_flops=0,
        )


def test_partial_flop_evidence_allows_only_missing_physical_norm() -> None:
    """Keep complete logical counts when physical clipping evidence is absent."""
    evidence = flops.build_partial_step_flops(
        operation_flops={"forward_matmul": 9},
        operation_sections={"forward_matmul": "forward"},
        complete_sections=flops.FLOP_SECTION_IDS,
        missing_components=(),
        physical_norm_flops=None,
    )
    assert evidence.section_flops["forward"] == 9
    assert all(value is not None for value in evidence.section_flops.values())
    assert evidence.physical_norm_flops is None
    with pytest.raises(ValueError, match="missing"):
        flops.build_partial_step_flops(
            operation_flops={}, operation_sections={},
            complete_sections=flops.FLOP_SECTION_IDS, missing_components=(),
            physical_norm_flops=0,
        )


def test_record_physical_absence_retains_logical_step() -> None:
    """The recorder publishes a distinct physical error and complete logical counts."""
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._training_flops = 0
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    evidence = flops.PartialStepFlops(
        operation_flops={"forward_matmul": 9},
        operation_sections={"forward_matmul": "forward"},
        section_flops={section: 9 if section == "forward" else 0
                       for section in flops.FLOP_SECTION_IDS},
        missing_components=(), physical_norm_flops=None,
    )
    recorder._record_provider_step_flops(step=0, step_flops=evidence)
    assert recorder._calculated_flop_rows[0]["step_flops"] == 9
    assert recorder._calculated_flop_rows[0]["training_flops"] == 9
    assert recorder._flop_measurement_errors == [{
        "code": "missing_physical_norm_flops", "global_step": 0,
        "field": "physical_norm_flops", "expected": "complete physical norm FLOPs",
        "observed": None, "message": "physical norm FLOP facts are unavailable",
    }]


def test_deferred_optimiser_facts_preserve_presence_and_zero() -> None:
    """A reused snapshot slot must not invent absent counters or scale flags."""
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._optimiser_fact_snapshots = torch.tensor([[0, 12, 0, 99]], dtype=torch.int64)
    recorder._dormant_clip_scale_snapshots = torch.tensor([False])
    recorder._optimiser_fact_presence = {0: frozenset({"coupled_active_coordinates", "physical_norm_flops"})}
    assert recorder._materialize_optimiser_facts(0) == {
        "coupled_active_coordinates": 0, "physical_norm_flops": 99,
    }
    assert recorder._materialize_dormant_clip_scale_fact(0) is None
    recorder._optimiser_fact_presence[0] = frozenset({"decoupled_coordinates", "dormant_clip_scale_non_unit"})
    assert recorder._materialize_optimiser_facts(0) == {"decoupled_coordinates": 0}
    assert recorder._materialize_dormant_clip_scale_fact(0) is False


def test_deferred_fact_capture_reuses_slot_without_host_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture actual copies into one simulated slot and read only after the boundary."""
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._optimiser_fact_snapshots = torch.zeros((1, 4), dtype=torch.int64)
    recorder._dormant_clip_scale_snapshots = torch.zeros(1, dtype=torch.bool)
    recorder._optimiser_fact_presence = {}
    recorder._slot_for_step = lambda step: 0
    first = {"physical_norm_flops": torch.tensor(12, dtype=torch.int64),
             "dormant_clip_scale_non_unit": torch.tensor(True)}
    second = {"coupled_active_coordinates": torch.tensor(0, dtype=torch.int64)}
    def forbidden_cpu(*args: object, **kwargs: object) -> None:
        raise AssertionError("early host read")
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", forbidden_cpu)
        assert recorder._snapshot_dormant_clip_scale_fact(0, first) == 0
    assert recorder._materialize_optimiser_facts(0) == {"physical_norm_flops": 12}
    assert recorder._materialize_dormant_clip_scale_fact(0) is True
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", forbidden_cpu)
        assert recorder._snapshot_dormant_clip_scale_fact(1, second) == 0
    assert recorder._materialize_optimiser_facts(0) == {"coupled_active_coordinates": 0}
    assert recorder._materialize_dormant_clip_scale_fact(0) is None


def test_deferred_provider_receives_only_present_facts() -> None:
    """The deferred provider receives real zero and absence after materialisation."""
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._optimiser_fact_snapshots = torch.tensor([[0, 17, 42, 99]], dtype=torch.int64)
    recorder._dormant_clip_scale_snapshots = torch.tensor([False])
    recorder._optimiser_fact_presence = {0: frozenset({"coupled_active_coordinates", "dormant_clip_scale_non_unit"})}
    recorder._step_activity = {0: {"realised_active_coordinate_count": 4,
        "realised_dormant_coordinate_count": 6, "realised_forced_coordinate_count": 0}}
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    captured = []
    def provider(**kwargs: object) -> flops.PartialStepFlops:
        captured.append(kwargs["flop_facts"])
        return flops.build_partial_step_flops(
            operation_flops={"forward": 1}, operation_sections={"forward": "forward"},
            complete_sections=flops.FLOP_SECTION_IDS, missing_components=(), physical_norm_flops=None)
    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        estimate=None, step_flops_provider=provider, flop_fact_slot=0)]
    recorder._materialize_deferred_calculated_step_flops([0])
    assert captured == [{"coupled_active_coordinates": 0, "dormant_clip_scale_non_unit": False}]
    assert not recorder._deferred_calculated_step_flops
    assert recorder._calculated_flop_rows[0]["step_flops"] == 1
    assert recorder._flop_measurement_errors[0]["code"] == "missing_physical_norm_flops"


def test_deferred_provider_receives_staged_runtime() -> None:
    """Deferred publication must preserve the CAT runtime needed by estimator accounting."""
    recorder = _host_deferred_recorder()
    runtime = SimpleNamespace()
    captured = []

    def provider(**kwargs: object) -> flops.StepFlops:
        captured.append(kwargs["runtime"])
        return flops.StepFlops(
            operation_flops={"forward": 1}, operation_sections={"forward": "forward"},
            section_flops={section: (1 if section == "forward" else 0) for section in flops.FLOP_SECTION_IDS},
            step_flops=1, physical_norm_flops=0,
        )

    recorder._deferred_calculated_step_flops = [_DeferredStepFlops(
        step=0, examples=1, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        estimate=None, step_flops_provider=provider, runtime=runtime,
    )]
    recorder._materialize_deferred_calculated_step_flops([0])
    assert captured == [runtime]


def _host_deferred_recorder() -> UnifiedMeasurements:
    """Construct a recorder boundary with one reusable host snapshot slot."""
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder._require_unsealed_diagnostic = lambda: None
    recorder._flops_applicable = lambda **kwargs: True
    recorder._snapshot_lre_observe_facts = lambda **kwargs: None
    recorder._snapshot_moe_route_facts = lambda *args: None
    recorder._slot_for_step = lambda step: 0
    recorder.section_flops_enabled = True
    recorder._dormant_clip_scale_snapshots = torch.zeros(1, dtype=torch.bool)
    recorder._optimiser_fact_snapshots = torch.zeros((1, 4), dtype=torch.int64)
    recorder._optimiser_fact_presence = {}
    recorder._lre_observe_fact_steps = set()
    recorder._lre_observe_facts_by_step = {}
    recorder._lre_query_facts_by_step = {}
    recorder._step_activity = {step: {"realised_active_coordinate_count": 4,
                                     "realised_dormant_coordinate_count": 6,
                                     "realised_forced_coordinate_count": 0}
                               for step in (0, 1)}
    recorder._device_step_activity = {}
    recorder._deferred_calculated_step_flops = []
    recorder._flop_measurement_errors = []
    recorder._calculated_flop_rows = []
    recorder._training_flops = 0
    return recorder


def test_cat_staged_evidence_is_not_copied_into_deferred_row() -> None:
    """CAT evidence remains recorder-owned while a deferred row is pending."""
    recorder = _host_deferred_recorder()
    selection = SimpleNamespace(diagnostics=SimpleNamespace())
    estimate = SimpleNamespace()
    runtime = object()
    recorder._cat_evidence = {0: (selection, estimate, None)}

    def provider(**kwargs: object) -> flops.StepFlops:
        assert kwargs["runtime"] is runtime
        return flops.build_step_flops(
            operation_flops={"forward": 3},
            operation_sections={"forward": "forward"},
            physical_norm_flops=0,
        )
    recorder.workload = SimpleNamespace(step_flops=provider)

    recorder.record_calculated_step_flops(
        step=0,
        examples=1,
        runtime=runtime,
        selection=selection,
        estimate=estimate,
        step_flops_provider=provider,
    )
    deferred = recorder._deferred_calculated_step_flops[0]
    assert deferred.selection is None
    assert deferred.estimate is None
    assert deferred.step_flops_provider is None
    recorder._materialize_deferred_calculated_step_flops([0])
    assert 0 not in recorder._cat_evidence
    assert recorder._calculated_flop_rows[0]["step_flops"] == 3


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("physical", [-1, 2**63])
def test_invalid_physical_fact_provider_error_recorded(deferred: bool, physical: int) -> None:
    """Preserve the provider's checked error and the next step's evidence."""
    def provider(**kwargs: object) -> flops.StepFlops:
        return flops.build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"},
            physical_norm_flops=kwargs["flop_facts"]["physical_norm_flops"])

    with pytest.raises(flops.FlopCountError) as expected:
        provider(flop_facts={"physical_norm_flops": physical})
    recorder = _host_deferred_recorder()
    selection = (
        SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=16))
        if deferred else None
    )
    for step, value in ((0, physical), (1, 0)):
        recorder.record_calculated_step_flops(step=step, examples=1, runtime=None, selection=selection,
            step_flops_provider=provider, flop_facts={"physical_norm_flops": value})
        recorder._materialize_deferred_calculated_step_flops([step])
    assert len(recorder._flop_measurement_errors) == 1
    error = recorder._flop_measurement_errors[0]
    assert error["code"] == "invalid_provider_flop_count" and error["field"] == expected.value.field
    assert error["observed"] == physical and error["message"] == str(expected.value)
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] is None
    assert recorder._calculated_flop_rows[0]["step_flops"] is None
    assert recorder._calculated_flop_rows[1]["physical_norm_flops"] == 0
    assert recorder._calculated_flop_rows[1]["step_flops"] == 3


@pytest.mark.parametrize("deferred", [False, True])
def test_temporal_error_and_invalid_physical_fact_are_both_recorded(deferred: bool) -> None:
    """Retain independent provider and physical-count errors for one confirmed step."""
    def provider(**kwargs: object) -> object:
        raise flops.TemporalFlopFactError("temporal provider failure")

    recorder = _host_deferred_recorder()
    selection = (
        SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=16))
        if deferred else None
    )
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
        step_flops_provider=provider, flop_facts={"physical_norm_flops": -1})
    recorder._materialize_deferred_calculated_step_flops([0])
    errors = recorder._flop_measurement_errors
    assert len(errors) == 2
    assert {error["code"] for error in errors} == {"missing_temporal_flop_facts", "invalid_provider_flop_count"}
    assert any(error["message"] == "temporal provider failure" for error in errors)
    assert any(error["field"] == "physical_norm_flops" and error["observed"] == -1 for error in errors)
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] is None


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("value", [0, 7, -1, 2**63])
@pytest.mark.parametrize("provider_fails", [False, True])
@pytest.mark.parametrize("storage", [False, True])
def test_physical_integer_subclass_dispatch(deferred: bool, value: int, provider_fails: bool, storage: bool) -> None:
    """Keep checked physical subclasses across immediate and deferred dispatch."""
    class Count(int):
        """Represent a host count accepted by checked integer accounting."""

    recorder = _host_deferred_recorder()
    if not storage:
        recorder._dormant_clip_scale_snapshots = None
        recorder._optimiser_fact_snapshots = None
    seen = []
    def provider(**kwargs: object) -> flops.StepFlops:
        physical = kwargs["flop_facts"]["physical_norm_flops"]
        seen.append(physical)
        if provider_fails:
            raise flops.TemporalFlopFactError("temporal failure")
        return flops.build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"}, physical_norm_flops=physical)

    selection = SimpleNamespace(diagnostics=SimpleNamespace()) if deferred else None
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
        step_flops_provider=provider, flop_facts={"physical_norm_flops": Count(value)})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert seen == [value]
    row = recorder._calculated_flop_rows[0]
    assert row["physical_norm_flops"] == (value if 0 <= value < 2**63 else None)
    errors = recorder._flop_measurement_errors
    assert sum(error["code"] == "invalid_provider_flop_count" for error in errors) == int(value < 0 or value >= 2**63)
    assert sum(error["code"] == "missing_temporal_flop_facts" for error in errors) == int(provider_fails)
    if not provider_fails:
        recorder.record_calculated_step_flops(step=1, examples=1, runtime=None, selection=selection,
            step_flops_provider=provider, flop_facts={"physical_norm_flops": Count(0)})
        recorder._materialize_deferred_calculated_step_flops([1])
        assert recorder._calculated_flop_rows[1]["physical_norm_flops"] == 0


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("value", [-1, 2**63])
def test_invalid_integer_optimiser_facts_preserve_confirmed_evidence(deferred: bool, value: int) -> None:
    """Keep an invalid coordinate count and independent physical count."""
    class Count(int):
        """Represent a checked host integer subclass."""

    recorder = _host_deferred_recorder()
    def provider(**kwargs: object) -> object:
        flops.checked_int64(kwargs["flop_facts"]["coupled_active_coordinates"], "coupled_active_coordinates")
        return None

    selection = SimpleNamespace(diagnostics=SimpleNamespace()) if deferred else None
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
        step_flops_provider=provider, flop_facts={"coupled_active_coordinates": Count(value), "physical_norm_flops": 7})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == 7
    assert recorder._flop_measurement_errors[0]["observed"] == value


def test_device_optimiser_snapshot_copy_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the existing slot copy and no-early-read control."""
    test_deferred_fact_capture_reuses_slot_without_host_read(monkeypatch)


@pytest.mark.parametrize("storage", [False, True])
def test_boolean_optimiser_fact_is_not_a_host_count(storage: bool) -> None:
    """A boolean must not become a numeric optimiser fact."""
    recorder = _host_deferred_recorder()
    if not storage:
        recorder._dormant_clip_scale_snapshots = None
        recorder._optimiser_fact_snapshots = None
    with pytest.raises((TypeError, RuntimeError)):
        recorder._snapshot_dormant_clip_scale_fact(0, {"physical_norm_flops": True})


@pytest.mark.parametrize("error_kind", ["observe", "query"])
@pytest.mark.parametrize("physical", [None, 0, 7, -1, 2**63])
def test_unresolved_lowrank_physical_evidence(error_kind: str, physical: int | None) -> None:
    """Preserve independent physical evidence when a LowRank snapshot is invalid."""
    recorder = _host_deferred_recorder()
    recorder._lre_observe_errors_by_step = {0: "observe failure"} if error_kind == "observe" else {}
    recorder._lre_query_errors_by_step = {0: "query failure"} if error_kind == "query" else {}
    def provider(**kwargs: object) -> flops.StepFlops:
        return flops.build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"}, physical_norm_flops=0)

    facts = {} if physical is None else {"physical_norm_flops": physical}
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider, flop_facts=facts)
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == (
        physical if physical is None or 0 <= physical < 2**63 else None)
    assert any(error["message"] == f"{error_kind} failure" for error in recorder._flop_measurement_errors)
    assert sum(error["code"] == "invalid_provider_flop_count" for error in recorder._flop_measurement_errors) == int(
        physical is not None and (physical < 0 or physical >= 2**63))


@pytest.mark.parametrize("physical", [0, 7])
def test_unresolved_lowrank_device_physical_fact(monkeypatch: pytest.MonkeyPatch, physical: int) -> None:
    """Retain a staged device count only after the reporting boundary."""
    recorder = _host_deferred_recorder()
    recorder._lre_observe_errors_by_step = {0: "observe failure"}
    def provider(**kwargs: object) -> flops.StepFlops:
        return flops.build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"}, physical_norm_flops=0)
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", lambda *args: pytest.fail("early device read"))
        scoped.setattr(torch.Tensor, "item", lambda *args: pytest.fail("early device read"))
        recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
            selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider,
            flop_facts={"physical_norm_flops": torch.tensor(physical, dtype=torch.int64)})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == physical


@pytest.mark.parametrize("error_kind", ["observe", "query"])
def test_lowrank_error_inapplicable_to_zero_count(error_kind: str) -> None:
    """An unexecuted LowRank operation does not make its step unknown."""
    recorder = _host_deferred_recorder()
    recorder._lre_observe_errors_by_step = {0: "observe failure"} if error_kind == "observe" else {}
    recorder._lre_query_errors_by_step = {0: "query failure"} if error_kind == "query" else {}
    field = "realised_active_coordinate_count" if error_kind == "observe" else "realised_dormant_coordinate_count"
    recorder._step_activity[0][field] = 0
    def provider(**kwargs: object) -> flops.StepFlops:
        return flops.build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"}, physical_norm_flops=7)
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider,
        flop_facts={"physical_norm_flops": 7})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["step_flops"] == 3
    assert not recorder._flop_measurement_errors


@pytest.mark.parametrize("physical", [None, 7])
def test_unresolved_lowrank_bound_physical_conflict(physical: int | None) -> None:
    """Keep provider-bound zero and reject an independent conflicting count."""
    recorder = _host_deferred_recorder()
    recorder._lre_query_errors_by_step = {0: "query failure"}
    def provider(**kwargs: object) -> flops.StepFlops:
        return flops.build_step_flops(operation_flops={"forward": 3},
            operation_sections={"forward": "forward"}, physical_norm_flops=0)
    provider.independent_physical_norm_flops = 0
    facts = {} if physical is None else {"physical_norm_flops": physical}
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider, flop_facts=facts)
    if physical is None:
        recorder._materialize_deferred_calculated_step_flops([0])
        assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == 0
    else:
        with pytest.raises(RuntimeError, match="conflicting independent physical"):
            recorder._materialize_deferred_calculated_step_flops([0])


def test_host_optimiser_facts_survive_deferred_recording() -> None:
    """Capture host facts by value through deferred dispatch and slot reuse."""
    recorder = _host_deferred_recorder()
    observed = []

    def provider(**kwargs: object) -> flops.PartialStepFlops:
        observed.append(kwargs["flop_facts"])
        return flops.build_partial_step_flops(
            operation_flops={"forward": 1}, operation_sections={"forward": "forward"},
            complete_sections=flops.FLOP_SECTION_IDS, missing_components=(), physical_norm_flops=None)

    selection = SimpleNamespace(diagnostics=SimpleNamespace())
    first = {"physical_norm_flops": 13, "coupled_active_coordinates": 0}
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
                                          step_flops_provider=provider, flop_facts=first)
    first["physical_norm_flops"] = 99
    recorder._materialize_deferred_calculated_step_flops([0])
    second = {"decoupled_coordinates": 0}
    recorder.record_calculated_step_flops(step=1, examples=1, runtime=None, selection=selection,
                                          step_flops_provider=provider, flop_facts=second)
    recorder._materialize_deferred_calculated_step_flops([1])
    assert observed == [{"physical_norm_flops": 13, "coupled_active_coordinates": 0},
                        {"decoupled_coordinates": 0}]


def test_mixed_host_device_optimiser_facts_preserve_presence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture device-shaped facts without reading them before materialisation."""
    recorder = _host_deferred_recorder()
    observed = []

    def provider(**kwargs: object) -> flops.PartialStepFlops:
        observed.append(kwargs["flop_facts"])
        return flops.build_partial_step_flops(
            operation_flops={"forward": 1}, operation_sections={"forward": "forward"},
            complete_sections=flops.FLOP_SECTION_IDS, missing_components=(), physical_norm_flops=None)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("early device read")

    selection = SimpleNamespace(diagnostics=SimpleNamespace())
    facts = {"physical_norm_flops": torch.tensor(12, dtype=torch.int64),
             "coupled_active_coordinates": 0}
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", forbidden)
        scoped.setattr(torch.Tensor, "item", forbidden)
        recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
                                              step_flops_provider=provider, flop_facts=facts)
    recorder._materialize_deferred_calculated_step_flops([0])
    assert observed == [{"physical_norm_flops": 12, "coupled_active_coordinates": 0}]


@pytest.mark.parametrize("counter", [torch.tensor(2, dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int64)])
def test_device_optimiser_fact_rejects_wrong_dtype_or_shape(
        monkeypatch: pytest.MonkeyPatch, counter: torch.Tensor) -> None:
    """Device-shaped counts must retain the scalar int64 contract."""
    recorder = _host_deferred_recorder()
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        with pytest.raises(RuntimeError, match="physical_norm_flops must be a CUDA int64 scalar"):
            recorder.record_calculated_step_flops(
                step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
                step_flops_provider=lambda **kwargs: None, flop_facts={"physical_norm_flops": counter})


@pytest.mark.parametrize("device_operand", [False, True])
def test_failed_suffix_discards_deferred_host_facts(
        tmp_path: object, monkeypatch: pytest.MonkeyPatch, device_operand: bool) -> None:
    """Failed steps release their captured host facts without calling the provider."""
    class HostEvent:
        """Provide the recorder's host event boundary."""

        def record(self) -> None:
            """Record a host test event."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=HostEvent,
                                   synchronizer=lambda: None, elapsed_ms=lambda start, end: 0.0)
    recorder._dormant_clip_scale_snapshots = torch.zeros(1, dtype=torch.bool)
    recorder._optimiser_fact_snapshots = torch.zeros((1, 4), dtype=torch.int64)
    recorder.begin_trajectory()
    recorder.begin_step(0)
    recorder._step_activity[0] = {"realised_active_coordinate_count": 4,
                                  "realised_dormant_coordinate_count": 6,
                                  "realised_forced_coordinate_count": 0}
    class DeviceOperand:
        is_cuda = True

    facts = {"physical_norm_flops": 9}
    if device_operand:
        facts["temporal_query_flops"] = [DeviceOperand()]
    recorder.record_calculated_step_flops(
        step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        step_flops_provider=lambda **kwargs: pytest.fail("failed step provider called"), flop_facts=facts)
    if not device_operand:
        assert recorder._deferred_calculated_step_flops[0].host_flop_facts == facts
    facts["physical_norm_flops"] = 99
    assert recorder._deferred_calculated_step_flops[0].host_flop_facts["physical_norm_flops"] == 9
    recorder.end_step(0, outcome="failed")
    recorder.end_trajectory(outcome="failed")
    assert not recorder._deferred_calculated_step_flops
    assert not recorder._optimiser_fact_presence
    assert not recorder._step_slots and not recorder._slot_steps
    assert not recorder._calculated_flop_rows


@pytest.mark.parametrize("mixed", [False, True])
def test_deferred_temporal_facts_reach_linear_provider(mixed: bool) -> None:
    """Pass actual temporal counts through deferred recording to the real linear provider."""
    from functools import partial
    from experiments.config import load_and_validate_config
    from experiments.workloads.mnist import _linear_image_flop_provider, estimator_options

    config = load_and_validate_config("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    model = SimpleNamespace(linear=torch.nn.Linear(3, 4))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=estimator_options(config)))
    units = tuple(f"linear:linear_row:{row}" for row in range(4))
    recorder = _host_deferred_recorder()
    for row in recorder._step_activity.values():
        row.update(realised_active_coordinate_count=8, realised_dormant_coordinate_count=8,
                   aggregate_ids_selected=units[:2])
    provider = partial(_linear_image_flop_provider, config=config, model=model,
                       coordinate_count=16, unit_ids=units)
    selection = SimpleNamespace(diagnostics=SimpleNamespace(unit_ids=units))
    for step, query, observe in ((0, 0, 6), (1, 3, 7)):
        facts = {"temporal_query_flops": query, "temporal_observe_flops": observe}
        if mixed:
            facts["physical_norm_flops"] = 0
        recorder.record_calculated_step_flops(step=step, examples=2, runtime=runtime, selection=selection,
                                              step_flops_provider=provider, flop_facts=facts)
        facts["temporal_observe_flops"] = 999
        recorder._materialize_deferred_calculated_step_flops([step])
    assert [(row["section_flops"]["estimate_dormant"], row["section_flops"]["observe_active"])
            for row in recorder._calculated_flop_rows] == [(0, 6), (3, 7)]
    assert not recorder._flop_measurement_errors


@pytest.mark.parametrize("storage", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("scale", [False, torch.tensor(False)])
def test_dormant_scale_requires_device_with_or_without_storage(
        storage: bool, deferred: bool, scale: object) -> None:
    """A host scale must fail before immediate or deferred provider dispatch."""
    recorder = _host_deferred_recorder()
    if not storage:
        recorder._dormant_clip_scale_snapshots = None
        recorder._optimiser_fact_snapshots = None
    selection = SimpleNamespace(diagnostics=SimpleNamespace()) if deferred else None
    with pytest.raises(RuntimeError, match="dormant scale metadata"):
        recorder.record_calculated_step_flops(
            step=0, examples=1, runtime=None, selection=selection,
            step_flops_provider=lambda **kwargs: pytest.fail("invalid scale reached provider"),
            flop_facts={"dormant_clip_scale_non_unit": scale})


@pytest.mark.parametrize("bad", [None, -1, True, 1.5, 2**63])
def test_deferred_temporal_invalid_facts_keep_provider_error(bad: object) -> None:
    """Invalid temporal counts retain the real linear provider's error family."""
    from functools import partial
    from experiments.config import load_and_validate_config
    from experiments.workloads.mnist import _linear_image_flop_provider, estimator_options

    config = load_and_validate_config("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    model = SimpleNamespace(linear=torch.nn.Linear(3, 4))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False),
                              estimator=SimpleNamespace(options=estimator_options(config)))
    units = tuple(f"linear:linear_row:{row}" for row in range(4))
    recorder = _host_deferred_recorder()
    recorder._step_activity[0].update(realised_active_coordinate_count=8, realised_dormant_coordinate_count=8,
                                     aggregate_ids_selected=units[:2])
    provider = partial(_linear_image_flop_provider, config=config, model=model,
                       coordinate_count=16, unit_ids=units)
    recorder.record_calculated_step_flops(
        step=0, examples=2, runtime=runtime, selection=SimpleNamespace(diagnostics=SimpleNamespace(unit_ids=units)),
        step_flops_provider=provider, flop_facts={"temporal_query_flops": bad, "temporal_observe_flops": 6})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._flop_measurement_errors[0]["code"] == "missing_temporal_flop_facts"
    assert recorder._calculated_flop_rows[0]["step_flops"] is None


@pytest.mark.parametrize("value", [torch.tensor(1, dtype=torch.int64), torch.tensor([True, False])])
def test_dormant_scale_device_shape_and_dtype_are_checked(
        monkeypatch: pytest.MonkeyPatch, value: torch.Tensor) -> None:
    """Device-shaped scale facts must be Boolean scalars."""
    recorder = _host_deferred_recorder()
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        with pytest.raises(RuntimeError, match="CUDA boolean scalar"):
            recorder.record_calculated_step_flops(
                step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
                step_flops_provider=lambda **kwargs: None, flop_facts={"dormant_clip_scale_non_unit": value})


def test_dormant_scale_device_capture_and_missing_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A device-shaped Boolean is captured without reading and requires storage."""
    recorder = _host_deferred_recorder()
    value = torch.tensor(False)
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("early host read")
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", forbidden)
        scoped.setattr(torch.Tensor, "item", forbidden)
        recorder.record_calculated_step_flops(
            step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
            step_flops_provider=lambda **kwargs: None, flop_facts={"dormant_clip_scale_non_unit": value})
    assert recorder._materialize_dormant_clip_scale_fact(0) is False
    recorder = _host_deferred_recorder()
    recorder._dormant_clip_scale_snapshots = None
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        with pytest.raises(RuntimeError, match="requires CUDA snapshot storage"):
            recorder.record_calculated_step_flops(
                step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
                step_flops_provider=lambda **kwargs: None, flop_facts={"dormant_clip_scale_non_unit": value})


def test_device_temporal_fact_is_rejected_without_host_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported device-shaped temporal facts must not be silently dropped."""
    recorder = _host_deferred_recorder()
    value = torch.tensor(1, dtype=torch.int64)
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("early host read")
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", forbidden)
        scoped.setattr(torch.Tensor, "item", forbidden)
        recorder.record_calculated_step_flops(
            step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
            step_flops_provider=lambda **kwargs: pytest.fail("device operand reached provider"),
            flop_facts={"temporal_query_flops": value})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._flop_measurement_errors[0]["code"] == "missing_temporal_flop_facts"
    assert "device" in recorder._flop_measurement_errors[0]["message"]


@pytest.mark.parametrize("deferred", [False, True])
def test_absent_dormant_scale_is_allowed_without_storage(deferred: bool) -> None:
    """Missing scale remains absent without requiring device snapshot storage."""
    recorder = _host_deferred_recorder()
    recorder._dormant_clip_scale_snapshots = None
    recorder._optimiser_fact_snapshots = None
    selection = SimpleNamespace(diagnostics=SimpleNamespace()) if deferred else None
    seen = []
    def provider(**kwargs: object) -> None:
        seen.append(kwargs.get("flop_facts"))
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
                                          step_flops_provider=provider, flop_facts={"physical_norm_flops": 0})
    if deferred:
        recorder._materialize_deferred_calculated_step_flops([0])
    assert seen == [{"physical_norm_flops": 0}]


def test_temporal_fact_sources_cannot_conflict() -> None:
    """A manually staged temporal slot cannot overwrite a host fact."""
    recorder = _host_deferred_recorder()
    recorder._temporal_fact_slots = {0: 0}
    recorder._temporal_fact_snapshots = torch.tensor([[1, 2]], dtype=torch.int64)
    recorder.record_calculated_step_flops(
        step=0, examples=1, runtime=None, selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        step_flops_provider=lambda **kwargs: pytest.fail("conflicting facts reached provider"),
        flop_facts={"temporal_query_flops": 0, "temporal_observe_flops": 6})
    with pytest.raises(RuntimeError, match="temporal FLOP facts have conflicting sources"):
        recorder._materialize_deferred_calculated_step_flops([0])


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("field", ["temporal_query_flops", "temporal_observe_flops"])
@pytest.mark.parametrize("bad", [[1], {"count": 1}, None, -1, True, 1.5, "1", 2**63, torch.tensor(1)])
def test_temporal_provider_error_matrix_immediate_and_deferred(
        deferred: bool, field: str, bad: object) -> None:
    """Pass malformed host facts to the real provider and preserve its error."""
    from functools import partial
    from experiments.config import load_and_validate_config
    from experiments.workloads.mnist import _linear_image_flop_provider, estimator_options

    config = load_and_validate_config("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    model = SimpleNamespace(linear=torch.nn.Linear(3, 4))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: True),
                              estimator=SimpleNamespace(options=estimator_options(config)))
    units = tuple(f"linear:linear_row:{row}" for row in range(4))
    assert len(units) == model.linear.out_features
    assert model.linear.weight.numel() + model.linear.bias.numel() == 16
    provider = partial(_linear_image_flop_provider, config=config, model=model,
                       coordinate_count=16, unit_ids=units)
    selection = (
        SimpleNamespace(diagnostics=SimpleNamespace(active_count_device=16))
        if deferred else None
    )
    facts = {"temporal_query_flops": 3, "temporal_observe_flops": 6, field: bad}
    with pytest.raises(flops.TemporalFlopFactError) as expected:
        provider(step=0, examples=2, runtime=runtime, selection=selection, estimate=None, flop_facts=facts)
    recorder = _host_deferred_recorder()
    recorder._step_activity[0].update(realised_active_coordinate_count=16, realised_dormant_coordinate_count=0,
                                     aggregate_ids_selected=units)
    recorder.record_calculated_step_flops(step=0, examples=2, runtime=runtime, selection=selection,
                                          step_flops_provider=provider, flop_facts=facts)
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._flop_measurement_errors[0]["code"] == "missing_temporal_flop_facts"
    assert recorder._flop_measurement_errors[0]["message"] == str(expected.value)
    assert recorder._calculated_flop_rows[0]["step_flops"] is None


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("case", ["zero", "subclass", "maximum"])
def test_real_linear_temporal_valid_counts_match_recorder(deferred: bool, case: str) -> None:
    """Compare checked boundary facts with the actual linear provider result."""
    from functools import partial
    from experiments.config import load_and_validate_config
    from experiments.workloads.mnist import _linear_image_flop_provider, estimator_options

    class Count(int):
        """Represent a supported integer subclass."""

    value = {"zero": 0, "subclass": Count(3), "maximum": 2**63 - 1}[case]
    assert flops.checked_int64(value, "temporal_query_flops") == value
    config = load_and_validate_config("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    model = SimpleNamespace(linear=torch.nn.Linear(3, 4))
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: True),
                              estimator=SimpleNamespace(options=estimator_options(config)))
    units = tuple(f"linear:linear_row:{row}" for row in range(4))
    provider = partial(_linear_image_flop_provider, config=config, model=model,
                       coordinate_count=16, unit_ids=units)
    selection = (
        SimpleNamespace(
            active_indices=None,
            dormant_indices=None,
            diagnostics=SimpleNamespace(
                active_count_device=16,
                dormant_count_device=0,
                aggregate_ids_selected=units,
                selected_unit_ids=units,
                unit_ids=(),
                requested_candidate_count=None,
                forced_active_count=0,
            ),
        )
        if deferred else None
    )
    facts = {"temporal_query_flops": value, "temporal_observe_flops": 0}
    try:
        expected = provider(step=0, examples=2, runtime=runtime, selection=selection, estimate=None, flop_facts=facts)
    except flops.FlopCountError as error:
        expected = error
    recorder = _host_deferred_recorder()
    recorder._step_activity[0].update(realised_active_coordinate_count=16, realised_dormant_coordinate_count=0,
                                     aggregate_ids_selected=units)
    recorder.record_calculated_step_flops(step=0, examples=2, runtime=runtime, selection=selection,
                                          step_flops_provider=provider, flop_facts=facts)
    recorder._materialize_deferred_calculated_step_flops([0])
    if isinstance(expected, flops.FlopCountError):
        assert recorder._calculated_flop_rows[0]["step_flops"] is None
        assert recorder._flop_measurement_errors[0]["field"] == expected.field
        assert recorder._flop_measurement_errors[0]["observed"] == expected.observed
    elif isinstance(expected, flops.PartialStepFlops):
        row = recorder._calculated_flop_rows[0]
        assert row["operation_flops"] == expected.operation_flops
        assert row["operation_sections"] == expected.operation_sections
        assert row["section_flops"] == expected.section_flops
        expected_step_flops = (
            None if any(value is None for value in expected.section_flops.values())
            else sum(expected.section_flops.values())
        )
        assert row["step_flops"] == expected_step_flops
        assert row["physical_norm_flops"] == expected.physical_norm_flops
    else:
        assert recorder._calculated_flop_rows[0]["step_flops"] == expected.step_flops
        assert recorder._calculated_flop_rows[0]["operation_flops"] == expected.operation_flops
        assert not recorder._flop_measurement_errors


@pytest.mark.parametrize("deferred", [False, True])
def test_temporal_provider_mutable_capture_and_identity(deferred: bool) -> None:
    """Preserve the actual provider's error and the captured nested host value."""
    recorder = _host_deferred_recorder()
    seen = []

    def provider(**kwargs: object) -> object:
        value = kwargs["flop_facts"]["temporal_query_flops"]
        seen.append(value)
        raise flops.LowRankFlopFactError(f"provider saw {value['rows'][0]}")

    value = {"rows": [2]}
    selection = SimpleNamespace(diagnostics=SimpleNamespace()) if deferred else None
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None, selection=selection,
                                          step_flops_provider=provider,
                                          flop_facts={"temporal_query_flops": value})
    value["rows"][0] = 9
    recorder._materialize_deferred_calculated_step_flops([0])
    assert seen == [{"rows": [2]}]
    assert recorder._flop_measurement_errors[0]["code"] == "missing_lowrank_flop_facts"
    assert recorder._flop_measurement_errors[0]["message"] == "provider saw 2"


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_temporal_device_operand_confirmed_and_failed_prefix(deferred: bool, nested: bool) -> None:
    """Reject a device-shaped operand without losing a confirmed physical fact."""
    class DeviceOperand:
        """Stand in for device metadata without touching device storage."""
        is_cuda = True

        def item(self) -> object:
            raise AssertionError("device item read")

        def cpu(self) -> object:
            raise AssertionError("device transfer")

    recorder = _host_deferred_recorder()
    selection = SimpleNamespace(diagnostics=SimpleNamespace()) if deferred else None
    operand = DeviceOperand()
    value = {"nested": [operand]} if nested else operand
    recorder.record_completed_cat_step(step=0, examples=1, selection=selection, estimate=None,
        step_flops_provider=lambda **kwargs: pytest.fail("invalid operand reached provider"),
        flop_facts={"temporal_query_flops": value, "physical_norm_flops": 7})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert len(recorder._calculated_flop_rows) == 1
    assert recorder._calculated_flop_rows[0]["step_flops"] is None
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == 7
    assert recorder._flop_measurement_errors[0]["code"] == "missing_temporal_flop_facts"
    assert "device" in recorder._flop_measurement_errors[0]["message"]


@pytest.mark.parametrize("physical", [None, 0, 13])
def test_temporal_error_preserves_independent_physical_facts(physical: int | None) -> None:
    """Keep independently supplied physical evidence when a provider fails."""
    recorder = _host_deferred_recorder()
    facts = {"temporal_query_flops": 1}
    if physical is not None:
        facts["physical_norm_flops"] = physical

    def provider(**kwargs: object) -> object:
        raise flops.TemporalFlopFactError("temporal provider failure")

    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider, flop_facts=facts)
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == physical
    assert recorder._calculated_flop_rows[0]["step_flops"] is None
    assert recorder._flop_measurement_errors[0]["message"] == "temporal provider failure"


def test_temporal_boundary_and_integer_subclass() -> None:
    """Distinguish field validity from complete-step arithmetic."""
    class Count(int):
        """Represent an integer subclass accepted by checked accounting."""

    assert flops.checked_int64(2**63 - 1, "temporal_query_flops") == 2**63 - 1
    recorder = _host_deferred_recorder()
    seen = []
    def provider(**kwargs: object) -> object:
        seen.append(kwargs["flop_facts"]["temporal_query_flops"])
        return None
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider,
        flop_facts={"temporal_query_flops": Count(3)})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert type(seen[0]) is Count and seen[0] == 3


def test_temporal_device_physical_snapshot_survives_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the independently staged physical count only at the boundary."""
    recorder = _host_deferred_recorder()
    def provider(**kwargs: object) -> object:
        raise flops.TemporalFlopFactError("temporal failure")
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        scoped.setattr(torch.Tensor, "cpu", lambda *args: pytest.fail("early device read"))
        scoped.setattr(torch.Tensor, "item", lambda *args: pytest.fail("early device read"))
        recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
            selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider,
            flop_facts={"temporal_query_flops": 2, "physical_norm_flops": torch.tensor(13, dtype=torch.int64)})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == 13


def test_temporal_conflicting_physical_facts_fail() -> None:
    """Never silently choose between conflicting independent physical counts."""
    recorder = _host_deferred_recorder()
    def provider(**kwargs: object) -> object:
        raise flops.TemporalFlopFactError("temporal failure")
    provider.independent_physical_norm_flops = 0
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()), step_flops_provider=provider,
        flop_facts={"temporal_query_flops": 1, "physical_norm_flops": 3})
    with pytest.raises(RuntimeError, match="conflicting independent physical"):
        recorder._materialize_deferred_calculated_step_flops([0])


@pytest.mark.parametrize("placement", ["tuple", "dict_key", "dict_value", "cycle"])
def test_temporal_nested_device_and_cycle(placement: str) -> None:
    """Detect nested device-shaped operands while safely walking container cycles."""
    class DeviceOperand:
        is_cuda = True
        def cpu(self) -> object:
            pytest.fail("device transfer")
        def item(self) -> object:
            pytest.fail("device read")
    operand = DeviceOperand()
    cycle = []
    cycle.append(cycle)
    cycle.append(operand)
    values = {"tuple": (operand,), "dict_key": {operand: 1},
              "dict_value": {"value": operand}, "cycle": cycle}
    recorder = _host_deferred_recorder()
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        step_flops_provider=lambda **kwargs: pytest.fail("device operand reached provider"),
        flop_facts={"temporal_query_flops": values[placement], "physical_norm_flops": 0})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == 0
    assert "device" in recorder._flop_measurement_errors[0]["message"]


def test_temporal_opaque_capture_does_not_call_copy_hooks() -> None:
    """Report an uncopyable mutable operand without invoking its copy hooks."""
    class Opaque:
        def __deepcopy__(self, memo: object) -> object:
            pytest.fail("untrusted copy hook")
    recorder = _host_deferred_recorder()
    recorder.record_calculated_step_flops(step=0, examples=1, runtime=None,
        selection=SimpleNamespace(diagnostics=SimpleNamespace()),
        step_flops_provider=lambda **kwargs: pytest.fail("opaque operand reached provider"),
        flop_facts={"temporal_query_flops": Opaque(), "physical_norm_flops": 0})
    recorder._materialize_deferred_calculated_step_flops([0])
    assert "opaque" in recorder._flop_measurement_errors[0]["message"]
    assert recorder._calculated_flop_rows[0]["physical_norm_flops"] == 0
