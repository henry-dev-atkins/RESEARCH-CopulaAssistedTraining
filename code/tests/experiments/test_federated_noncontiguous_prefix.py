"""Host checks for joined federated client failure evidence."""

import hashlib
import json
import copy
from types import SimpleNamespace

import pytest
import torch

from cat import recording
from cat.common import CATConfigurationError
from cat.flops import StepFlops
from experiments import outputs, runner, training
from experiments.measurements import UnifiedMeasurements
from experiments.workloads import _reference, federated, scientific_snapshot_writer, checkpoint_metric_rows_from_snapshot_evidence
from tests.experiments.test_federated_subset_publication import (
    _Event, _layout, _owner_bound_callbacks_fixture, _run_dense_connected,
)


def test_federated_recorder_binding_uses_public_observe_recorder_api() -> None:
    """Route the local step to the recorder's public observe completion method."""

    estimated: list[int] = []
    observed: list[int] = []

    class Recorder:
        exact_capture_available = False

        def record_estimate_operation_succeeded(self, step: int) -> None:
            estimated.append(step)

        def record_observe_operation_succeeded(self, step: int) -> None:
            observed.append(step)

    binding = federated._FederatedRecorderBinding(Recorder(), client_id=0)
    binding.prepare(physical_step=7, client_id=0, local_step=3)

    binding.record_estimate_operation_succeeded(3)
    binding.record_observe_operation_succeeded(3)

    assert estimated == [7]
    assert observed == [7]


def test_join_retains_confirmed_steps_after_client_gap(tmp_path, monkeypatch):
    """Keep client 1's confirmed work after client 0's failed local step."""
    workload, owners = _owner_bound_callbacks_fixture(monkeypatch)
    coordinator = next(cell.cell_contents for cell in workload.record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    reports = [
        {"completed_global_step": 0, "first_failed_step": 1, "runtime_error": 7, "estimator_error": None},
        {"completed_global_step": 1, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
        {"completed_global_step": -1, "first_failed_step": 0, "runtime_error": 5, "estimator_error": 6},
        {"completed_global_step": -1, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
    ]
    for owner, report in zip(owners, reports, strict=True):
        owner.report = lambda report=report: report
        owner.selector.clear_selection_context = lambda: None
        owner.last_selection = SimpleNamespace()
        owner.last_estimate = None
    monkeypatch.setattr(recording, "_validate_layout", lambda value: None)
    sink = recording.StepRecorder(_layout(4))
    recorder = UnifiedMeasurements(tmp_path, event_capacity=4, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda a, b: 1.0)
    recorder._step_recorder = sink
    recorder.bind_execution_report(workload.federated_execution_report)
    recorder.begin_trajectory()
    coordinator._recorder = recorder
    coordinator._server_estimator = object()
    released = []
    original_release = sink.release_slot

    def release(slot):
        """Record each real slot release."""
        released.append(slot)
        return original_release(slot)

    monkeypatch.setattr(sink, "release_slot", release)
    bindings = [federated._FederatedRecorderBinding(recorder, client_id=client) for client in range(2)]

    def step_flops(*, step, **kwargs):
        sections = {name: step + 1 for name in recording.CANONICAL_SECTION_IDS}
        return StepFlops({f"test_{name}": value for name, value in sections.items()},
                         {f"test_{name}": name for name in sections}, sections, sum(sections.values()), 0)

    for physical, (client, local) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        coordinator.current_batch = SimpleNamespace(client_id=client, round_id=0, local_successful_step=local,
                                                    example_ids=(client,), client_end=False, barrier_after=False)
        coordinator.runtime = owners[client]
        coordinator._client_examples[client] = 0
        binding = bindings[client]
        binding.prepare(physical_step=physical, client_id=client, local_step=local)
        binding.begin_step(local)
        binding.capture_exact(torch.tensor([0], dtype=torch.uint32), torch.tensor(1),
                              torch.tensor([float(physical)]), local)
        for section in recording.CANONICAL_SECTION_IDS:
            binding.begin_section(section, local)
            binding.end_section(section, local, outcome="completed")
        binding.end_step(local, outcome="completed")
        recorder.record_completed_work(step=physical, examples=physical + 1)
        recorder._step_activity[physical] = {"realised_active_coordinate_count": physical + 1}
        recorder.record_calculated_step_flops(step=physical, examples=physical + 1, runtime=None,
                                              step_flops_provider=step_flops, allow_completed_step=True)
        workload.record_completed_cat_step(step=physical, recorder=recorder)
    recorder.end_trajectory(outcome="failed")
    assert sorted(recorder._flushed_step_rows) == [0, 2, 3]
    assert recorder._completed_examples == 8
    assert [recorder._step_activity[step]["realised_active_coordinate_count"] for step in (0, 2, 3)] == [1, 3, 4]
    assert [(row["global_step"], row["step_flops"]) for row in recorder._calculated_flop_rows] == [
        (0, 10), (2, 30), (3, 40)
    ]
    assert sorted(released) == [0, 1, 2, 3]
    recorder.publish_federated_failure_rows(coordinator.evidence())
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert [row["record_ordinal"] for row in rows] == [0, 2, 3]
    assert [row["realised_active_coordinate_count"] for row in rows] == [1, 3, 4]
    assert [row["step_flops"] for row in rows] == [10, 30, 40]


@pytest.mark.parametrize("case", ["valid", "missing", "malformed", "occupied_summary", "conflicting_row"])
def test_runner_preserves_primary_failure_and_client_reports(tmp_path, monkeypatch, case):
    """Keep the previous commit and actual client reports at failed publication."""
    root = tmp_path / "failed"
    reports = [
        {"completed_global_step": 1, "first_failed_step": 2, "runtime_error": 7, "estimator_error": None},
        {"completed_global_step": 0, "first_failed_step": 1, "runtime_error": None, "estimator_error": 9},
        {"completed_global_step": -1, "first_failed_step": 0, "runtime_error": 4, "estimator_error": 5},
        {"completed_global_step": -1, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
    ]

    def bind(coordinator, recorder):
        healthy = {"completed_global_step": 0, "first_failed_step": -1,
                   "runtime_error": None, "estimator_error": None}
        coordinator.live_steps = {client: SimpleNamespace(report=lambda: healthy) for client in range(4)}
        recorder.bind_execution_report(coordinator.joined_client_report)

    def setup(coordinator, _injected, _reached):
        """Supply host client reports after the first committed round."""
        original = coordinator.before_message
        def before(batch, *, global_step):
            if global_step == 3:
                coordinator.live_steps = {client: SimpleNamespace(report=lambda report=report: report)
                                          for client, report in enumerate(reports)}
                if case == "missing":
                    del coordinator.live_steps[2]
                elif case == "malformed":
                    coordinator.live_steps[2].report = lambda: {"completed_global_step": True}
                elif case == "occupied_summary":
                    (root / "summary.json").write_bytes(b'{"existing": true}\n')
                elif case == "conflicting_row":
                    (root / "steps.jsonl").write_bytes(b'{"existing": true}\n')
            return original(batch, global_step=global_step)
        monkeypatch.setattr(coordinator, "before_message", before)
    coordinator, digest, identity = _run_dense_connected(root, monkeypatch, failure_step=3,
                                                          coordinator_setup=setup, distinct_facts=True,
                                                          binding_observer=bind)
    status = outputs.load_ordinary_status(root)
    assert status.state == "failed" and status.exception_type == "RuntimeError"
    assert status.exception_message == "injected client update failure"
    assert status.completed_round == 0 and status.completed_global_step == 2
    assert status.client_local_prefix == {"0": 1, "1": 1, "2": 0, "3": 0}
    assert coordinator.completed_rounds == 1
    if case == "occupied_summary":
        assert (root / "summary.json").read_bytes() == b'{"existing": true}\n'
    elif case == "conflicting_row":
        assert (root / "steps.jsonl").read_bytes() == b'{"existing": true}\n'
    else:
        actual = json.loads((root / "summary.json").read_text())["execution_checks"]["federated_client_reports"]
        expected = [{"client_id": client, **report, "report_error": None}
                    for client, report in enumerate(reports)]
        if case in {"missing", "malformed"}:
            assert actual[2]["report_error"]
            expected[2] = {"client_id": 2, "completed_global_step": None, "first_failed_step": None,
                           "runtime_error": None, "estimator_error": None, "report_error": actual[2]["report_error"]}
        assert actual == expected
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest, expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True))


@pytest.mark.parametrize("problem", ["missing_owner", "invalid_step", "invalid_code", "duplicate_physical",
                                     "duplicate_local", "duplicate_ordinal", "mismatched_local"])
def test_join_validates_each_owner_and_mapping(monkeypatch, problem):
    """Unknown owners cannot confirm work and contradictory row identities fail."""
    workload, owners = _owner_bound_callbacks_fixture(monkeypatch)
    coordinator = next(cell.cell_contents for cell in workload.record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    reports = [{"completed_global_step": 0, "first_failed_step": -1,
                "runtime_error": None, "estimator_error": None} for _ in range(4)]
    for owner, report in zip(owners, reports, strict=True):
        owner.report = lambda report=report: report
    rows = [{"client_id": client, "local_step": 0, "global_step": 0,
             "physical_step": client, "record_ordinal": client} for client in range(4)]
    coordinator.training_step_rows = rows
    if problem == "missing_owner":
        del coordinator.live_steps[1]
    elif problem == "invalid_step":
        reports[1]["completed_global_step"] = True
    elif problem == "invalid_code":
        reports[1]["runtime_error"] = []
    elif problem == "duplicate_physical":
        rows[1]["physical_step"] = 0
    elif problem == "duplicate_local":
        rows[1]["client_id"] = 0
    elif problem == "duplicate_ordinal":
        rows[1]["record_ordinal"] = 0
    else:
        rows[1]["global_step"] = 1
    if problem in {"missing_owner", "invalid_step", "invalid_code"}:
        result = workload.federated_execution_report()
        assert result["confirmed_physical_steps"] == (0, 2, 3)
        report = result["federated_client_reports"][1]
        assert report["report_error"] and all(report[field] is None for field in
            ("completed_global_step", "first_failed_step", "runtime_error", "estimator_error"))
    else:
        with pytest.raises(CATConfigurationError, match="mapping"):
            workload.federated_execution_report()


def test_barrier_rejects_failed_client_before_replay(monkeypatch):
    """A joined client failure prevents replay and later barrier work."""
    workload, owners = _owner_bound_callbacks_fixture(monkeypatch)
    coordinator = next(cell.cell_contents for cell in workload.record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    for client, owner in enumerate(owners):
        owner.report = lambda client=client: {"completed_global_step": -1, "first_failed_step": 0 if client == 0 else -1,
                                              "runtime_error": 3 if client == 0 else None, "estimator_error": None}
    coordinator._client_parameters = {0: torch.zeros(1)}
    coordinator._pending_shadow_messages = {}
    joined = []
    class Stream:
        def synchronize(self):
            joined.append(True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **kwargs: Stream())
    monkeypatch.setattr(federated, "replay_exact_updates", lambda *args, **kwargs: pytest.fail("replay reached"))
    with pytest.raises(CATConfigurationError, match="before replay"):
        coordinator._replay_pending_shadow_messages()
    assert joined == [True]


def test_evidence_does_not_read_reports_without_join(monkeypatch):
    """A failed join must not trigger device reads during publication."""
    workload, owners = _owner_bound_callbacks_fixture(monkeypatch)
    coordinator = next(cell.cell_contents for cell in workload.record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    for owner in owners:
        owner.report = lambda: pytest.fail("report read without join")
    assert "federated_client_reports" not in coordinator.evidence()


@pytest.mark.parametrize("failure", [0, 1, -1])
def test_join_excludes_failed_or_unknown_client_suffix(monkeypatch, failure):
    """A failed client cannot confirm its failing step or an unknown suffix."""
    workload, owners = _owner_bound_callbacks_fixture(monkeypatch)
    coordinator = next(cell.cell_contents for cell in workload.record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    reports = [{"completed_global_step": 1, "first_failed_step": failure,
                "runtime_error": 7 if failure == -1 else None, "estimator_error": None}]
    reports.extend({"completed_global_step": 1, "first_failed_step": -1,
                    "runtime_error": None, "estimator_error": None} for _ in range(3))
    for owner, report in zip(owners, reports, strict=True):
        owner.report = lambda report=report: report
    coordinator.client_local_prefix = {client: 0 for client in range(4)}
    coordinator.training_step_rows = [
        {"client_id": client, "local_step": local, "global_step": local,
         "physical_step": physical, "record_ordinal": physical}
        for physical, (client, local) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1)))
    ]
    result = workload.federated_execution_report()
    expected = (0, 2, 3) if failure == 1 else (2, 3)
    assert result["confirmed_physical_steps"] == expected
    assert result["federated_client_reports"][0] == {"client_id": 0, **reports[0], "report_error": None}


def test_failed_summary_has_six_checks_and_retains_flop_errors(tmp_path):
    """Partial failed summaries retain independent errors with complete check shape."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda _start, _end: 1.0)
    errors = [
        {"code": "invalid_provider_flop_count", "global_step": 1, "field": "physical_norm_flops",
         "expected": "nonnegative int64", "observed": -1, "message": "invalid count"},
        {"code": "missing_lowrank_flop_facts", "global_step": 1, "field": "step_flops",
         "expected": "complete FLOP facts", "observed": None, "message": "observe failure"},
    ]
    recorder._flop_measurement_errors.extend(errors)
    recorder.publish_federated_failure_rows({"training_rows": (), "protocol_rows": (),
                                             "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    checks = summary["checks"]
    assert set(checks) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    assert checks["flops"]["state"] == "error" and checks["flops"]["errors"] == errors
    assert summary["flops"]["physical_norm_flops"] is None
    assert summary["flops"]["training_flops"] is None
    assert all(checks[name]["state"] == "error" and checks[name]["errors"]
               for name in ("quality", "wall_time", "gpu_time", "memory", "resources"))
    assert all(set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for check in checks.values() for error in check["errors"])


@pytest.mark.parametrize("start,end,expected", [
    (1_000_000_000, 3_500_000_000, 2.5),
    (None, 3_500_000_000, None),
    (1_000_000_000, None, None),
    (2_000_000_000, 1_000_000_000, None),
])
def test_failed_summary_uses_actual_stop_wall_time(tmp_path, start, end, expected):
    """Failed-stop wall time uses the stored endpoints only."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder._trajectory_start_ns = start
    recorder._trajectory_end_ns = end
    recorder.publish_federated_failure_rows({"training_rows": (), "protocol_rows": (),
                                             "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["training_wall_time_seconds"] == expected
    check = summary["checks"]["wall_time"]
    assert check["state"] == ("ok" if expected is not None else "error")
    assert bool(check["errors"]) == (expected is None)
    assert summary["checks"]["flops"]["state"] == "error"


def test_failed_summary_inapplicable_flops_retains_raw_errors(tmp_path):
    """Inapplicable FLOPs keep raw errors without claiming applicable totals."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder.workload = SimpleNamespace(metadata={"flops_applicable": False})
    error = {"code": "invalid_provider_flop_count", "global_step": 0,
             "field": "physical_norm_flops", "expected": "nonnegative int64",
             "observed": -1, "message": "invalid count"}
    recorder._flop_measurement_errors.append(error)
    recorder.publish_federated_failure_rows({"training_rows": (), "protocol_rows": (),
                                             "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["checks"]["flops"] == {"state": "not_applicable", "errors": []}
    assert summary["flops"]["flops_applicable"] is False
    assert summary["flops"]["measurement_errors"] == [error]
    assert all(summary["flops"][field] is None for field in
               ("training_flops", "model_training_flops", "optimizer_flops",
                "cat_estimator_flops", "physical_norm_flops"))
    outputs.finalize_ordinary_failed_result(tmp_path, status=outputs.initial_ordinary_status(),
                                            exception=RuntimeError("failed"), failure_stage="training")
    assert outputs.load_ordinary_status(tmp_path).state == "failed"
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(tmp_path, expected_digest="unused",
                                                 expected_execution_identity={}, required_artifacts=())


@pytest.mark.parametrize("missing", [False, True])
def test_failed_summary_reduces_only_confirmed_flop_facts(tmp_path, missing):
    """Keep known categories and exclude an unconfirmed physical row."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=2, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    sections = {name: 1 for name in recording.CANONICAL_SECTION_IDS}
    sections["estimate_dormant"] = None
    recorder._calculated_flop_rows = [
        {"global_step": 0, "operation_flops": {}, "operation_sections": {},
         "section_flops": sections, "step_flops": None, "physical_norm_flops": None},
        {"global_step": 1, "operation_flops": {}, "operation_sections": {},
         "section_flops": {name: 99 for name in recording.CANONICAL_SECTION_IDS},
         "step_flops": 990, "physical_norm_flops": 99},
    ]
    recorder._flop_measurement_errors.extend([
        {"code": "invalid_provider_flop_count", "global_step": 0, "field": "physical_norm_flops",
         "expected": "nonnegative int64", "observed": -1, "message": "invalid count"},
        {"code": "missing_lowrank_flop_facts", "global_step": 0, "field": "step_flops",
         "expected": "complete FLOP facts", "observed": None, "message": "missing facts"},
    ])
    recorder._step_outcomes[0] = "completed"
    recorder._flushed_step_rows[0] = {"global_step": 0, "step_gpu_ms": 10.0,
                                      "section_gpu_ms": {name: 1.0 for name in sections},
                                      "section_sum_reconciles": True}
    recorder._flushed_section_rows[0] = []
    training_rows = [{"physical_step": 0, "record_ordinal": 0}]
    if missing:
        recorder._step_outcomes[2] = "completed"
        recorder._flushed_step_rows[2] = dict(recorder._flushed_step_rows[0], global_step=2)
        recorder._flushed_section_rows[2] = []
        training_rows.append({"physical_step": 2, "record_ordinal": 1})
    recorder.publish_federated_failure_rows({
        "training_rows": training_rows,
        "protocol_rows": (), "federated_client_reports": [],
    })
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["flops"]["training_flops"] is None
    assert summary["flops"]["physical_norm_flops"] is None
    assert summary["flops"]["model_training_flops"] == (None if missing else 4)
    assert summary["flops"]["optimizer_flops"] == (None if missing else 2)
    assert summary["checks"]["flops"]["errors"] == recorder._flop_measurement_errors


def test_failed_summary_complete_applicable_flops_are_factual(tmp_path):
    """A complete confirmed FLOP measurement remains independently available."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    sections = {name: 1 for name in recording.CANONICAL_SECTION_IDS}
    recorder._calculated_flop_rows = [{
        "global_step": 0, "operation_flops": {name: 1 for name in sections},
        "operation_sections": {name: name for name in sections}, "section_flops": sections,
        "step_flops": len(sections), "physical_norm_flops": 0,
    }]
    recorder._training_flops = len(sections)
    recorder._step_outcomes[0] = "completed"
    recorder._flushed_step_rows[0] = {"global_step": 0, "step_gpu_ms": 10.0,
                                      "section_gpu_ms": {name: 1.0 for name in sections},
                                      "section_sum_reconciles": True}
    recorder._flushed_section_rows[0] = []
    recorder.publish_federated_failure_rows({
        "training_rows": ({"physical_step": 0, "record_ordinal": 0},),
        "protocol_rows": (), "federated_client_reports": [],
    })
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["checks"]["flops"] == {"state": "ok", "errors": []}
    assert summary["flops"]["training_flops"] == len(sections)
    assert summary["flops"]["physical_norm_flops"] == 0


def test_failed_summary_retains_known_flop_row_without_errors(tmp_path):
    """A missing confirmed row must not discard another confirmed row."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=3, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    sections = {name: 1 for name in recording.CANONICAL_SECTION_IDS}
    def flop_row(step, count):
        return {"global_step": step, "operation_flops": {name: count for name in sections},
                "operation_sections": {name: name for name in sections},
                "section_flops": {name: count for name in sections},
                "step_flops": len(sections) * count, "physical_norm_flops": count}
    recorder._calculated_flop_rows = [flop_row(0, 1), flop_row(2, 3)]
    for step in (0, 1):
        recorder._step_outcomes[step] = "completed"
        recorder._flushed_step_rows[step] = {"global_step": step, "step_gpu_ms": 10.0,
                                              "section_gpu_ms": {name: 1.0 for name in sections},
                                              "section_sum_reconciles": True}
        recorder._flushed_section_rows[step] = []
    recorder.publish_federated_failure_rows({
        "training_rows": [{"physical_step": step, "record_ordinal": step} for step in (0, 1)],
        "protocol_rows": (), "federated_client_reports": [],
    })
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert rows[0]["section_flops"] == sections
    assert rows[0]["step_flops"] == 10 and rows[0]["physical_norm_flops"] == 1
    assert rows[1].get("step_flops") is None
    assert summary["flops"]["training_flops"] is None
    assert summary["checks"]["flops"]["state"] == "error"
    assert summary["checks"]["flops"]["errors"]


def test_failed_summary_retains_independent_memory_facts(tmp_path, monkeypatch):
    """Joined allocator and resident observations survive unrelated failures."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder.begin_trajectory()
    recorder.end_trajectory(outcome="failed")
    recorder._update_stream_resident_bytes = 31
    recorder._update_stream_peak_resident_bytes = 47
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 101)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 202)
    recorder.publish_federated_failure_rows({"training_rows": (), "protocol_rows": (),
                                             "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["peak_cuda_allocated_bytes"] == 101
    assert summary["peak_cuda_reserved_bytes"] == 202
    assert summary["update_stream_resident_bytes"] == 31
    assert summary["update_stream_peak_resident_bytes"] == 47
    assert summary["checks"]["memory"] == {"state": "ok", "errors": []}


def test_failed_summary_allocator_failure_keeps_resident_facts(tmp_path, monkeypatch):
    """A failed allocator read must not erase separately recorded residency."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder.begin_trajectory()
    recorder.end_trajectory(outcome="failed")
    recorder._update_stream_resident_bytes = 31
    recorder._update_stream_peak_resident_bytes = 47
    def unavailable():
        raise RuntimeError("allocator unavailable")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable)
    recorder.publish_federated_failure_rows({"training_rows": (), "protocol_rows": (),
                                             "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["peak_cuda_allocated_bytes"] is None
    assert summary["peak_cuda_reserved_bytes"] is None
    assert summary["update_stream_resident_bytes"] == 31
    assert summary["update_stream_peak_resident_bytes"] == 47
    assert summary["checks"]["memory"]["state"] == "error"
    assert summary["checks"]["memory"]["errors"][0]["code"] == "cuda_peak_memory_unavailable"


@pytest.mark.parametrize("unconfirmed", [False, True])
def test_failed_summary_retains_confirmed_gpu_and_protocol_facts(tmp_path, unconfirmed):
    """A joined protocol row and confirmed timing remain independently visible."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    sections = {name: 1.0 for name in recording.CANONICAL_SECTION_IDS}
    recorder._step_outcomes[0] = "completed"
    recorder._flushed_step_rows[0] = {"global_step": 0, "step_gpu_ms": 10.0,
                                      "section_gpu_ms": sections, "section_sum_reconciles": True}
    recorder._flushed_section_rows[0] = []
    if unconfirmed:
        recorder._flushed_step_rows[1] = {"global_step": 1, "step_gpu_ms": 10.0,
                                          "section_gpu_ms": sections, "section_sum_reconciles": True}
    recorder._completed_examples = 4
    recorder._completed_tokens = 9
    recorder._trajectory_start_ns = 1_000_000_000
    recorder._trajectory_end_ns = 3_000_000_000
    protocol = {"row_type": "protocol_work", "record_ordinal": 1, "gpu_time_ms": 3.0,
                "gpu_time_error": None, "payload_bytes": 17}
    recorder.publish_federated_failure_rows({
        "training_rows": [{"physical_step": 0, "record_ordinal": 0}],
        "protocol_rows": [protocol], "federated_client_reports": [],
    })
    summary = json.loads((tmp_path / "summary.json").read_text())
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert rows[0]["step_gpu_ms"] == 10.0 and rows[1] == protocol
    assert summary["local_training_gpu_time_ms"] == 10.0
    assert summary["protocol_gpu_time_ms"] == 3.0
    assert summary["training_gpu_time_ms"] == 13.0
    assert summary["by_section_ms"] == sections
    assert summary["checks"]["gpu_time"] == {"state": "ok", "errors": []}
    assert summary["throughput_examples_per_second"] == (None if unconfirmed else 2.0)
    assert summary["throughput_tokens_per_second"] == (None if unconfirmed else 4.5)


@pytest.mark.parametrize("case", ["negative_section", "negative_step"])
def test_failed_summary_negative_gpu_observation(tmp_path, case):
    """Retain signed confirmed facts while rejecting invalid local timing."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=2, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    sections = list(recording.CANONICAL_SECTION_IDS)
    rows = []
    for step in range(2):
        values = {section: 0.0 for section in sections}
        if step == 0:
            values[sections[0]] = 11.0
            duration = 11.0
        elif case == "negative_section":
            values[sections[0]], values[sections[1]] = -1.0, 11.0
            duration = 10.0
        else:
            values[sections[0]] = -1.0
            duration = -1.0
        recorder._step_outcomes[step] = "completed"
        recorder._flushed_step_rows[step] = {"global_step": step, "step_gpu_ms": duration,
                                             "section_gpu_ms": values, "section_sum_reconciles": True}
        recorder._flushed_section_rows[step] = []
        rows.append({"physical_step": step, "record_ordinal": step})
    protocol = {"row_type": "protocol_work", "record_ordinal": 2, "gpu_time_ms": 3.0,
                "gpu_time_error": None}
    recorder.publish_federated_failure_rows({"training_rows": rows, "protocol_rows": [protocol],
                                            "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    steps = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert [row["global_step"] for row in steps[:2]] == [0, 1]
    assert steps[1]["section_gpu_ms"][sections[0]] == -1.0
    assert steps[1]["step_gpu_ms"] == (10.0 if case == "negative_section" else -1.0)
    assert summary["checks"]["gpu_time"]["state"] == "error"
    assert all(set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for error in summary["checks"]["gpu_time"]["errors"])
    assert summary["local_training_gpu_time_ms"] is None
    assert summary["training_gpu_time_ms"] is None
    assert summary["protocol_gpu_time_ms"] == 3.0
    assert set(summary["by_section_ms"]) == set(sections)
    assert summary["by_section_ms"][sections[0]] is None


def test_protocol_counter_records_nonfinite_gpu_time_as_unavailable():
    """The real counter retains completed protocol facts with JSON-safe timing errors."""
    from experiments.metrics.federated_bytes import FederatedByteCounter

    counter = FederatedByteCounter()
    phases = {"replay_models": 1.0, "aggregate_models": 1.0,
              "observe_server": 1.0, "serialize_transfer": 1.0}
    counter.record_protocol_work(round_id=0, completed_steps=2, record_ordinal=2,
                                 payload_bytes=7, replay_message_count=2, wall_time_ms=4.0,
                                 gpu_time_ms=float("nan"), gpu_time_error=None,
                                 phase_wall_time_ms=phases, phase_gpu_ms=phases)
    row = counter.protocol_work[0]
    assert row["gpu_time_ms"] is None
    assert row["gpu_time_error"]
    assert row["payload_bytes"] == 7 and row["completed_steps"] == 2
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("target", ["total", "phase"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), float("-inf"), 0.0, 1.0])
def test_protocol_counter_timing_value_matrix(target, value):
    from experiments.metrics.federated_bytes import FederatedByteCounter

    counter = FederatedByteCounter()
    phases = {name: 0.0 for name in ("replay_models", "aggregate_models", "observe_server", "serialize_transfer")}
    total = value
    phases["replay_models"] = value
    if target == "total":
        phases["replay_models"] = 0.0 if value != 1.0 else 1.0
    else:
        total = 0.0 if value != 1.0 else 1.0
    counter.record_protocol_work(round_id=0, completed_steps=1, record_ordinal=1,
                                 payload_bytes=8, replay_message_count=1, wall_time_ms=1.0,
                                 gpu_time_ms=total, gpu_time_error=None,
                                 phase_wall_time_ms={name: 0.0 for name in phases}, phase_gpu_ms=phases)
    row = counter.protocol_work[0]
    json.dumps(row, allow_nan=False)
    if value in (0.0, 1.0):
        assert row["gpu_time_error"] is None and row["gpu_time_ms"] == value
    else:
        assert row["gpu_time_ms"] is None and row["gpu_time_error"]


def test_protocol_counter_reconciliation_failure_records_error():
    from experiments.metrics.federated_bytes import FederatedByteCounter

    counter = FederatedByteCounter()
    phases = {name: 0.0 for name in ("replay_models", "aggregate_models", "observe_server", "serialize_transfer")}
    counter.record_protocol_work(round_id=0, completed_steps=1, record_ordinal=1,
                                 payload_bytes=8, replay_message_count=1, wall_time_ms=1.0,
                                 gpu_time_ms=1.0, gpu_time_error=None,
                                 phase_wall_time_ms=phases, phase_gpu_ms=phases)
    assert counter.protocol_work[0]["gpu_time_ms"] is None
    assert "unreconciled" in counter.protocol_work[0]["gpu_time_error"]


def test_failed_summary_keeps_independent_local_and_protocol_timing_errors(tmp_path):
    """Both independent timing errors survive publication of a failed prefix."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    sections = {name: 0.0 for name in recording.CANONICAL_SECTION_IDS}
    sections[recording.CANONICAL_SECTION_IDS[0]] = -1.0
    sections[recording.CANONICAL_SECTION_IDS[1]] = 11.0
    recorder._step_outcomes[0] = "completed"
    recorder._flushed_step_rows[0] = {"global_step": 0, "step_gpu_ms": 10.0,
                                     "section_gpu_ms": sections, "section_sum_reconciles": True}
    recorder._flushed_section_rows[0] = []
    recorder._successful_estimate_steps.add(0)
    recorder._estimate_outcomes[0] = "completed"
    recorder._flushed_estimate_gpu_ms[0] = -1.0
    protocol = {"row_type": "protocol_work", "record_ordinal": 1, "gpu_time_ms": None,
                "gpu_time_error": "cuda_events_unavailable"}
    recorder.publish_federated_failure_rows({"training_rows": [{"physical_step": 0, "record_ordinal": 0}],
                                            "protocol_rows": [protocol], "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    rows = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    codes = {error["code"] for error in summary["checks"]["gpu_time"]["errors"]}
    assert {"gpu_time_negative", "protocol_gpu_time_unavailable", "estimator_gpu_time_invalid"} <= codes
    assert rows[0]["global_step"] == 0 and rows[1] == protocol


@pytest.mark.parametrize("kind", ["estimate", "observe"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_failed_summary_preserves_confirmed_estimator_error(tmp_path, kind, value):
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder._step_outcomes[0] = "completed"
    recorder._flushed_step_rows[0] = {"global_step": 0, "step_gpu_ms": 10.0,
                                     "section_gpu_ms": {name: 1.0 for name in recording.CANONICAL_SECTION_IDS},
                                     "section_sum_reconciles": True}
    recorder._flushed_section_rows[0] = []
    getattr(recorder, f"_successful_{kind}_steps").add(0)
    getattr(recorder, f"_{kind}_outcomes")[0] = "completed"
    getattr(recorder, f"_flushed_{kind}_gpu_ms")[0] = value
    getattr(recorder, f"_successful_{kind}_steps").add(1)
    getattr(recorder, f"_{kind}_outcomes")[1] = "completed"
    getattr(recorder, f"_flushed_{kind}_gpu_ms")[1] = -2.0
    recorder.publish_federated_failure_rows({"training_rows": [{"physical_step": 0, "record_ordinal": 0}],
                                            "protocol_rows": [], "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text())
    expected = value if value == -1.0 else str(value)
    assert any(error["field"] == f"{kind}_gpu_ms" and error["global_step"] == 0 and error["observed"] == expected
               for error in summary["checks"]["gpu_time"]["errors"])
    assert not any(error["global_step"] == 1 for error in summary["checks"]["gpu_time"]["errors"])


@pytest.mark.parametrize("field", ["step", "section"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_failed_summary_nonfinite_timing_is_json_safe(tmp_path, field, value):
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms
    from tests.experiments.test_training_sections import _record_completed_step

    _HostEvent.counter = 0
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_HostEvent,
                                   synchronizer=lambda: None, elapsed_ms=_elapsed_ms)
    elapsed = recorder._elapsed

    def injected(start, end):
        boundaries = recorder._boundary_events[0]
        if start is boundaries[0] and end is boundaries[-1 if field == "step" else 1]:
            return value
        return elapsed(start, end)

    recorder._elapsed = injected
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.end_trajectory(outcome="failed")
    recorder.publish_federated_failure_rows({"training_rows": [{"physical_step": 0, "record_ordinal": 0}],
                                            "protocol_rows": [], "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    row = json.loads((tmp_path / "steps.jsonl").read_text(), parse_constant=lambda x: pytest.fail(x))
    assert (row["step_gpu_ms"] if field == "step" else row["section_gpu_ms"][recording.CANONICAL_SECTION_IDS[0]]) is None
    assert summary["local_training_gpu_time_ms"] is None
    assert any(error["global_step"] == 0 and error["observed"] == str(value)
               for error in summary["checks"]["gpu_time"]["errors"])


@pytest.mark.parametrize("kind", ["estimate", "observe"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_failed_estimator_event_through_recorder(tmp_path, kind, value):
    from tests.experiments.test_outputs import _HostEvent, _elapsed_ms
    from tests.experiments.test_training_sections import _record_completed_step

    _HostEvent.counter = 0
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_HostEvent,
                                   synchronizer=lambda: None, elapsed_ms=_elapsed_ms)
    elapsed = recorder._elapsed
    end_section = recorder.end_section

    def injected(start, end):
        events = getattr(recorder, f"_{kind}_events")[0]
        return value if start is events[0] and end is events[1] else elapsed(start, end)

    def finish(section, step, *, outcome):
        if section == "estimate_dormant":
            recorder.record_estimate_operation_succeeded(step)
        if section == "observe_active":
            recorder.record_observe_operation_succeeded(step)
        end_section(section, step, outcome=outcome)

    recorder._elapsed = injected
    recorder.end_section = finish
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.end_trajectory(outcome="failed")
    recorder.publish_federated_failure_rows({"training_rows": [{"physical_step": 0, "record_ordinal": 0}],
                                            "protocol_rows": [], "federated_client_reports": []})
    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    expected = value if value == -1.0 else str(value)
    assert summary["local_training_gpu_time_ms"] is not None
    assert any(error["field"] == f"{kind}_gpu_ms" and error["global_step"] == 0 and error["observed"] == expected
               for error in summary["checks"]["gpu_time"]["errors"])


def _run_connected_cat(tmp_path, monkeypatch, *, readiness, host_primary=False, nonfinite_field=None,
                       timing_value=float("nan"), protocol_case=None):
    """Run the real worker and CAT dispatch through a joined failed barrier."""
    from cat.options import ConstantSchedule, OptimizerOptions

    real_before = federated._FederatedCoordinator.before_message
    if protocol_case is not None:
        from experiments.metrics.federated_bytes import FederatedByteCounter
        from tests.experiments.test_federated_subset_publication import _protocol_timing_arguments

        record_protocol = FederatedByteCounter.record_protocol_work

        def record_timing(counter, **kwargs):
            return record_protocol(counter, **_protocol_timing_arguments(kwargs, protocol_case))

        monkeypatch.setattr(FederatedByteCounter, "record_protocol_work", record_timing)
    _owner_bound_callbacks_fixture(monkeypatch)
    class HostModelWithBuffers(federated.CIFAR10ResNet18):
        def __init__(self):
            super().__init__()
            self.register_buffer("running_mean", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("running_var", torch.ones(1, dtype=torch.float32))
            self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.int64))

    monkeypatch.setattr(federated, "CIFAR10ResNet18", HostModelWithBuffers)
    boundaries = []
    real_prepare = federated._FederatedRecorderBinding.prepare
    real_join = federated._FederatedCoordinator.joined_client_report
    real_confirm = federated._FederatedCoordinator.confirm_snapshot
    real_average = federated._average_buffers
    real_serialize = federated._serialize_batchnorm_frame

    def prepare(binding, **kwargs):
        boundaries.append(("prepare", kwargs["physical_step"], kwargs["client_id"], kwargs["local_step"]))
        return real_prepare(binding, **kwargs)

    def join(coordinator):
        cached = getattr(coordinator, "_joined_client_report", None)
        result = real_join(coordinator)
        if cached is None:
            boundaries.append(("join", tuple(result["federated_client_reports"])))
        return result

    def confirm(coordinator):
        boundaries.append(("confirm", coordinator.completed_rounds))
        return real_confirm(coordinator)

    def average(buffers, examples):
        result = real_average(buffers, examples)
        boundaries.append(("average", tuple(result)))
        return result

    def serialize(buffers, **kwargs):
        result = real_serialize(buffers, **kwargs)
        boundaries.append(("serialize", tuple(buffers), len(result)))
        return result

    monkeypatch.setattr(federated._FederatedRecorderBinding, "prepare", prepare)
    monkeypatch.setattr(federated._FederatedCoordinator, "joined_client_report", join)
    monkeypatch.setattr(federated._FederatedCoordinator, "confirm_snapshot", confirm)
    monkeypatch.setattr(federated, "_average_buffers", average)
    monkeypatch.setattr(federated, "_serialize_batchnorm_frame", serialize)
    committed = []
    def before(coordinator, batch, *, global_step):
        if batch.round_id == 1 and not committed:
            committed.append((copy.deepcopy(coordinator.counter.checkpoints),
                              federated._snapshot_completion_rows(root),
                              copy.deepcopy(coordinator.counter.protocol_work)))
        if readiness and batch.round_id == 1:
            raise RuntimeError("host readiness reached next round")
        return real_before(coordinator, batch, global_step=global_step)
    monkeypatch.setattr(federated._FederatedCoordinator, "before_message", before)
    monkeypatch.setattr(recording, "_validate_layout", lambda _layout: None)
    root = tmp_path / "result"
    root.mkdir()
    resolved = b'[use_case]\nprotocol_id = "federated_cifar10_resnet18"\n'
    outputs.write_atomic(root / "resolved.toml", resolved)
    digest = hashlib.sha256(resolved).hexdigest()
    identity = {"test": "federated-cat-host"}
    status = outputs.initial_ordinary_status()
    outputs.write_ordinary_status(root, status)
    metadata = outputs.OrdinaryTerminalMetadata(
        status=status, seed=0, device="cuda",
        provenance={"format_version": "cat_provenance_v1p8", "source_config": "host.toml",
                    "resolved_toml_sha256": digest, "execution_identity": identity},
    )
    config = SimpleNamespace(
        cat=SimpleNamespace(active_ratio=1.0, active_count=None, warmup_steps=0),
        experiment=SimpleNamespace(seed=1), training=SimpleNamespace(validation_max_batches=1),
        use_case=SimpleNamespace(protocol_id="federated_cifar10_resnet18"),
        federated=SimpleNamespace(serialization="indexed_fp32"), source_config="host.toml",
    )
    batches = []
    for physical, (round_id, client, local, start, end, barrier) in enumerate((
            (0, 0, 0, True, True, False), (0, 1, 0, True, True, True),
            (1, 0, 1, True, False, False), (1, 0, 2, False, True, False),
            (1, 1, 1, True, False, False), (1, 1, 2, False, True, True))):
        batches.append(federated.FederatedBatch(
            inputs=torch.ones((1, 1)), targets=torch.tensor([client]), example_ids=(physical,),
            client_id=client, round_id=round_id, local_successful_step=local, epoch=0,
            client_start=start, client_end=end, barrier_after=barrier, epoch_end_barrier=barrier,
        ))
    class Loader(list):
        pass
    loader = Loader(batches)
    loader.client_ids = ((0,), (1,), (2,), (3,))
    loader.steps_per_epoch = 6
    loader.barrier_steps = (2, 6)
    loader.vision_raw_data_identity = {}
    monkeypatch.setattr(federated, "_build_federated_data", lambda _config: (loader, ()))
    monkeypatch.setattr(federated, "planned_steps", lambda *_args: 6)
    monkeypatch.setattr(federated, "_federated_snapshot_schedule", lambda *_args: {2: "round_0", 6: "round_1"})
    monkeypatch.setattr(federated, "resolve_ordinary_event_capacity", lambda *_args: 6)
    monkeypatch.setattr(federated, "_model_applier_provenance", lambda model, _owner: {
        "class": type(model).__qualname__, "parameters": ["weight"], "groups": [0]})
    options = OptimizerOptions(rule="sgd", learning_rate=0.1, weight_decay=0.0,
                               weight_decay_mode="none", weight_decay_scope="none",
                               grad_clip_norm=0.0, grad_clip_scope="none", momentum=None,
                               beta1=None, beta2=None, eps=None, lr_schedule=ConstantSchedule())
    monkeypatch.setattr(_reference, "optimizer_options", lambda _config: options)
    snapshots = []

    def snapshot_factory(**kwargs):
        write = scientific_snapshot_writer(**kwargs)
        def save(**arguments):
            entry = write(**arguments)
            path = root / entry["path"]
            snapshots.append((path, path.read_bytes()))
            return entry
        return save

    monkeypatch.setattr(federated, "scientific_snapshot_writer", snapshot_factory)
    recorder = UnifiedMeasurements(root, event_capacity=6, event_factory=_Event, federated_bytes_required=True,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_args: 1.0)
    layout = _layout(6)
    recorder._step_recorder = recording.StepRecorder(layout)
    recorder._boundary_events = [[row[0], *(row[index] for index in range(2, len(row), 2))]
                                 for row in layout.boundary_events]
    recorder._estimate_events = list(layout.estimate_events)
    recorder._observe_events = list(layout.observe_events)
    assert recorder.protocol_events() == layout.protocol_events
    assert layout.release_state.tolist() == [0] * 6
    durations = {}
    for row in recorder._boundary_events:
        durations[id(row[0]), id(row[-1])] = float(len(row) - 1)
        for start, end in zip(row, row[1:]):
            durations[id(start), id(end)] = 1.0
    for start, end in (*recorder._estimate_events, *recorder._observe_events, *recorder.protocol_events()):
        durations[id(start), id(end)] = 1.0
    if nonfinite_field is not None:
        first_events = recorder._boundary_events[0]
        durations[id(first_events[0]), id(first_events[-1 if nonfinite_field in ("step", "reconcile", "combined") else 1])] = timing_value
        if nonfinite_field == "combined":
            durations[id(first_events[0]), id(first_events[1])] = timing_value

    def elapsed(start, end):
        pair = (id(start), id(end))
        if pair not in durations:
            raise AssertionError(f"unknown host elapsed event pair: {pair}")
        if not start.records or not end.records:
            raise AssertionError("host elapsed event pair was not recorded")
        return durations[pair]

    recorder.elapsed_ms = elapsed
    with pytest.raises(AssertionError, match="not recorded"):
        elapsed(recorder._boundary_events[0][0], recorder._boundary_events[0][-1])
    with pytest.raises(AssertionError, match="unknown host elapsed"):
        elapsed(recorder._boundary_events[0][0], recorder._boundary_events[1][-1])
    calls = []

    class Selector:
        def __init__(self):
            self.fatal_selector_status = torch.zeros((), dtype=torch.int32)
        def selection_is_full_active(self, _step):
            return True
        def set_selection_context(self, **_kwargs):
            return None
        def clear_selection_context(self):
            return None

    class HostOwner:
        def __init__(self, model, **kwargs):
            self.model = model
            self.recorder = kwargs["recorder"]
            self._recorder = self.recorder
            self.callbacks = kwargs
            self.selector = Selector()
            self.estimator = SimpleNamespace(fatal_estimator_status=torch.zeros((), dtype=torch.int32),
                                             options=SimpleNamespace(name="zero"))
            self.optimiser = object()
            self.options = SimpleNamespace(warmup_steps=0)
            self.last_selection = SimpleNamespace()
            self.last_estimate = None
            self.last_flop_facts = None
            self.completed = -1
            self.failed = -1
            self.error = None

        def _set_selection_context(self, **kwargs):
            return self.selector.set_selection_context(**kwargs)

        def _clear_selection_context(self):
            return self.selector.clear_selection_context()

        def _submitted_state(self):
            return self.last_selection, self.last_estimate

        def report(self):
            return {"completed_global_step": self.completed, "first_failed_step": self.failed,
                    "runtime_error": self.error, "estimator_error": None}

        def check_replay_device_failure(self, _step):
            return None

        def _check_replay_device_failure(self, step):
            return self.check_replay_device_failure(step)

        def _selection_is_full_active(self, step):
            return self.selector.selection_is_full_active(step)

        def _fatal_status_tensors(self):
            return self.selector.fatal_selector_status, self.estimator.fatal_estimator_status

        def step(self, batch, *, global_step):
            binding = self.recorder
            physical = binding._prepared[0]
            calls.append(("owner", batch.client_id, physical, global_step, binding.recorder is recorder))
            prepared = self.model._cat_prepare_batch(batch, step=global_step)
            binding.begin_step(global_step)
            active = torch.tensor([0, 1], dtype=torch.uint32)
            count = torch.tensor(2)
            prediction = self.model(prepared, active_indices=active, active_count=count,
                                    global_step=global_step, recorder=binding)
            loss = self.callbacks["loss_fn"](prediction, prepared, recorder=binding)
            exact = torch.empty(2)
            self.callbacks["exact_values_fn"](prepared, prediction, loss, active_indices=active,
                                               active_count=count, exact_out=exact,
                                               global_step=global_step, recorder=binding)
            binding.capture_exact(active, count, exact, global_step)
            for section in recording.CANONICAL_SECTION_IDS:
                binding.begin_section(section, global_step)
                binding.end_section(section, global_step, outcome="completed")
            binding.end_step(global_step, outcome="completed")
            capture = recorder.exact_capture_for_step(physical)
            assert capture.local_step == global_step
            assert capture.count.item() == 2 and capture.indices.tolist() == [0, 1]
            assert capture.values[:2].tolist() == [1.0, 1.0]
            recorder._step_activity[physical] = {"realised_active_coordinate_count": 2}
            self.completed = global_step
            if batch.round_id == 1 and batch.client_id == 0 and global_step == 2:
                self.failed, self.error = global_step, 7
            if batch.round_id == 1 and batch.client_id == 1 and global_step == 2:
                self.failed, self.error = global_step + 1, 9
                if host_primary:
                    raise RuntimeError("host primary failure")
            return SimpleNamespace(prediction=prediction, loss=loss)

    monkeypatch.setattr(_reference, "build_cat_step", lambda model, **kwargs: HostOwner(model, **kwargs))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda **_kwargs: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(federated, "replay_exact_updates", lambda *_args, **_kwargs: calls.append(("replay",)))
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_is_heldout_gradient", lambda *_args: False)
    monkeypatch.setattr(runner, "_load_bindings", lambda *_args: {})
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: metadata)
    monkeypatch.setattr(_reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_ordinary_recorder_factory", lambda *_args: lambda _model: recorder)
    built = []
    def build_workload(cfg, recorder_factory):
        workload = federated.build_federated_workload(cfg, recorder_factory=recorder_factory)
        built.append(workload)
        return workload
    monkeypatch.setattr(runner, "_build_workload", build_workload)
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *_args: {})
    monkeypatch.setattr(runner, "_training_batches", lambda *_args: batches)
    monkeypatch.setattr(runner, "_close_workload_data_loaders", lambda *_args: None)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 6)
    expected_error = RuntimeError if readiness or host_primary else CATConfigurationError
    expected_message = ("host readiness reached next round" if readiness else
                        "host primary failure" if host_primary else "before replay")
    with pytest.raises(expected_error, match=expected_message):
        runner.run_worker(resolved_toml=root / "resolved.toml", result_dir=root, evidence_mode="canonical")
    coordinator = next(cell.cell_contents for cell in built[0].record_completed_cat_step.__closure__
                       if isinstance(cell.cell_contents, federated._FederatedCoordinator))
    assert len({id(owner.recorder) for owner in coordinator.live_steps.values()}) == 4
    assert all(owner.recorder.recorder is recorder for owner in coordinator.live_steps.values())
    assert coordinator._protocol_events == layout.protocol_events
    assert len(coordinator.replay_parameter_digests) == 4
    assert len(coordinator.counter.protocol_work) == 1
    assert layout.release_state.tolist() == [0] * 6
    assert ("confirm", 1) in boundaries
    assert any(item[0] == "average" and set(item[1]) ==
               {"running_mean", "running_var", "num_batches_tracked"} for item in boundaries)
    assert any(item[0] == "serialize" and len(item[1]) == 3 and item[2] > 0 for item in boundaries)
    if protocol_case != "explicit":
        assert coordinator.counter.protocol_work[0]["gpu_time_ms"] is None
    assert recorder._flushed_step_rows[1]["section_sum_reconciles"]
    if nonfinite_field is None:
        assert recorder._flushed_step_rows[0]["section_sum_reconciles"]
    assert json.loads((root / "snapshots" / "index.json").read_text())["snapshots"][0]["checkpoint_id"] == "round_0"
    assert len(snapshots) == 1 and snapshots[0][0].read_bytes() == snapshots[0][1]
    checkpoint_bytes, completion_rows, protocol_work = committed[0]
    assert coordinator.counter.checkpoints == checkpoint_bytes
    assert coordinator.counter.protocol_work == protocol_work
    assert federated._snapshot_completion_rows(root) == completion_rows
    assert len(checkpoint_bytes) == len(completion_rows) == 1
    assert checkpoint_bytes[0]["checkpoint_id"] == completion_rows[0]["checkpoint_id"] == "round_0"
    assert checkpoint_bytes[0]["completed_rounds"] == 1 and checkpoint_bytes[0]["completed_steps"] == 2
    assert not (root / "metrics.jsonl").exists()
    quality = federated._federated_checkpoint_quality_rows(
        model=coordinator.model, evaluation_loader=[(torch.ones((1, 1)), torch.tensor([0]))],
        result_dir=root, completion_rows=completion_rows, byte_rows=checkpoint_bytes,
        validation_max_batches=1,
    )
    quality_join = checkpoint_metric_rows_from_snapshot_evidence(
        completion_rows=completion_rows, snapshot_index=federated._snapshot_index(root), quality_rows=quality)
    assert len(quality_join) == 1
    assert all(quality_join[0][key] == value for key, value in checkpoint_bytes[0].items())
    for key in ("checkpoint_id", "path", "sha256", "completed_global_step"):
        assert quality_join[0][key] == completion_rows[0][key]
    assert quality_join[0]["completed_global_step"] == 2
    assert quality_join[0]["validation_accuracy"] in (0.0, 1.0)
    assert quality_join[0]["validation_cross_entropy"] > 0
    if readiness:
        assert [item[1:4] for item in calls if item[0] == "owner"][:2] == [(0, 0, 0), (1, 1, 0)]
        assert coordinator.completed_rounds == 1
        return
    assert len([item for item in boundaries if item[0] == "join"]) >= 2
    assert [item[1:] for item in boundaries if item[0] == "prepare"] == [
        (0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 0, 2), (4, 1, 1), (5, 1, 2)]
    assert [(item[1], item[2], item[3]) for item in calls if item[0] == "owner"] == [
        (0, 0, 0), (1, 1, 0), (0, 2, 1), (0, 3, 2), (1, 4, 1), (1, 5, 2)]
    assert all(item[4] for item in calls if item[0] == "owner")
    assert len([item for item in calls if item[0] == "replay"]) == 2
    assert len(snapshots) == 1 and snapshots[0][0].read_bytes() == snapshots[0][1]
    failed = outputs.load_ordinary_status(root)
    assert failed.state == "failed" and failed.completed_round == 0
    if host_primary:
        assert failed.exception_type == "RuntimeError" and failed.exception_message == "host primary failure"
    assert failed.client_local_prefix == {"0": 1, "1": 1, "2": 0, "3": 0}
    rows = [json.loads(line, parse_constant=lambda value: pytest.fail(value))
            for line in (root / "steps.jsonl").read_text().splitlines()]
    expected_rows = [(0, 0), (1, 0), (0, 1), (1, 1)]
    if not host_primary:
        expected_rows.append((1, 2))
    assert [(row["client_id"], row["local_step"]) for row in rows if row["row_type"] == "training_step"] == expected_rows
    summary = json.loads((root / "summary.json").read_text(), parse_constant=lambda value: pytest.fail(value))
    reports = summary["execution_checks"]["federated_client_reports"]
    assert len(reports) == 4 and reports[0]["runtime_error"] == 7 and reports[1]["runtime_error"] == 9
    if nonfinite_field is not None:
        first = next(row for row in rows if row["row_type"] == "training_step")
        section = recording.CANONICAL_SECTION_IDS[0]
        errors = summary["checks"]["gpu_time"]["errors"]
        if nonfinite_field == "reconcile":
            assert first["step_gpu_ms"] == 20.0 and not first["section_sum_reconciles"]
            assert any(error["code"] == "section_sum_reconciliation_failed" and error["global_step"] == 0
                       for error in errors)
        else:
            targets = ["step_gpu_ms", f"section_gpu_ms.{section}"] if nonfinite_field == "combined" else [
                "step_gpu_ms" if nonfinite_field == "step" else f"section_gpu_ms.{section}"]
            expected = timing_value if timing_value == -1.0 else str(timing_value)
            for field in targets:
                actual = first["step_gpu_ms"] if field == "step_gpu_ms" else first["section_gpu_ms"][section]
                assert actual == -1.0 if timing_value == -1.0 else actual is None
                assert any(error["global_step"] == 0 and error["field"] == field and error["observed"] == expected
                           and set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
                           for error in errors)
    if protocol_case is not None:
        protocol = coordinator.counter.protocol_work[0]
        assert protocol["round_id"] == 0 and protocol["gpu_time_error"]
        assert [row for row in rows if row["row_type"] == "protocol_work"] == [protocol]
        assert summary["protocol_gpu_time_ms"] is None and summary["training_gpu_time_ms"] is None
        assert any(protocol["gpu_time_error"] in str(error) and
                   set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
                   for error in summary["checks"]["gpu_time"]["errors"])
    with pytest.raises(outputs.ExistingResultError):
        outputs.verify_ordinary_reusable_or_block(root, expected_digest=digest, expected_execution_identity=identity,
            required_artifacts=outputs.ordinary_required_artifacts(snapshots=True, federated_bytes=True))


def test_connected_cat_host_readiness(tmp_path, monkeypatch):
    """Prove the first host barrier and snapshot before the failure scenario."""
    _run_connected_cat(tmp_path, monkeypatch, readiness=True)


def test_connected_cat_failed_barrier_preserves_previous_commit(tmp_path, monkeypatch):
    """Retain committed evidence when the second CAT barrier fails."""
    _run_connected_cat(tmp_path, monkeypatch, readiness=False)


def test_connected_cat_host_primary_with_multiple_client_errors(tmp_path, monkeypatch):
    """Keep the host exception and independent client errors during cleanup."""
    _run_connected_cat(tmp_path, monkeypatch, readiness=False, host_primary=True)


@pytest.mark.parametrize("field", ["step", "section"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_connected_cat_failure_confirmed_timing_errors(tmp_path, monkeypatch, field, value):
    """Publish actual CAT client reports and JSON-safe timing after a host failure."""
    _run_connected_cat(tmp_path, monkeypatch, readiness=False, host_primary=True,
                       nonfinite_field=field, timing_value=value)


@pytest.mark.parametrize("field,value", [("reconcile", 20.0), ("combined", -1.0)])
def test_connected_cat_multiple_timing_errors(tmp_path, monkeypatch, field, value):
    """Retain reconciliation and simultaneous local and protocol errors."""
    _run_connected_cat(tmp_path, monkeypatch, readiness=False, host_primary=True,
                       nonfinite_field=field, timing_value=value, protocol_case="explicit")


@pytest.mark.parametrize("case", ["explicit", "unavailable", "total_negative", "total_nan", "total_inf",
                                  "total_neg_inf", "phase_negative", "phase_nan", "phase_inf",
                                  "phase_neg_inf", "reconcile"])
def test_cat_failed_committed_protocol_timing_errors(tmp_path, monkeypatch, case):
    """Keep actual committed protocol errors after a connected CAT failure."""
    _run_connected_cat(tmp_path, monkeypatch, readiness=False, host_primary=True, protocol_case=case)


@pytest.mark.parametrize("kind", ["estimate", "observe"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_failed_timing_errors_confirmed_prefix_without_reports(tmp_path, kind, value):
    """Keep confirmed estimator facts while excluding an unconfirmed suffix."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder._step_outcomes[0] = "completed"
    recorder._flushed_step_rows[0] = {"global_step": 0, "step_gpu_ms": 10.0,
        "section_gpu_ms": {name: 1.0 for name in recording.CANONICAL_SECTION_IDS},
        "section_sum_reconciles": True}
    recorder._flushed_section_rows[0] = []
    for step, observation in ((0, value), (1, -2.0)):
        getattr(recorder, f"_successful_{kind}_steps").add(step)
        getattr(recorder, f"_{kind}_outcomes")[step] = "completed"
        getattr(recorder, f"_flushed_{kind}_gpu_ms")[step] = observation
    recorder.publish_federated_failure_rows({"training_rows": [{"physical_step": 0, "record_ordinal": 0}],
                                            "protocol_rows": []})
    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    assert "federated_client_reports" not in summary.get("execution_checks", {})
    assert set(summary["checks"]) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    errors = summary["checks"]["gpu_time"]["errors"]
    expected = value if value == -1.0 else str(value)
    assert any(error["field"] == f"{kind}_gpu_ms" and error["global_step"] == 0 and error["observed"] == expected
               and set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for error in errors)
    assert not any(error["global_step"] == 1 for error in errors)


def test_failed_empty_prefix_without_reports_has_no_summary(tmp_path):
    """An empty confirmed prefix alone does not invent a failure summary."""
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, event_factory=_Event,
                                   synchronizer=lambda: None, elapsed_ms=lambda *_: 1.0)
    recorder.publish_federated_failure_rows({"training_rows": [], "protocol_rows": []})
    assert not (tmp_path / "summary.json").exists()
    assert (tmp_path / "steps.jsonl").read_text() == ""
