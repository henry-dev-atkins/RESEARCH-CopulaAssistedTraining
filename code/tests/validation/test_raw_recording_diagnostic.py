"""Host-only checks for raw recording event and slot behaviour."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import cat.recording as recording
from experiments.measurements import UnifiedMeasurements


class FakeEvent:
    """Track event records and reject elapsed-time queries."""

    def __init__(self) -> None:
        self.records = 0

    def record(self) -> None:
        self.records += 1

    def elapsed_time(self, other: Any) -> float:
        raise AssertionError("diagnostic release must not query events")


def _layout(monkeypatch: pytest.MonkeyPatch) -> recording.RecorderLayout:
    """Supply CPU storage and fake events to the real recorder bookkeeping."""

    monkeypatch.setattr(recording, "_validate_layout", lambda layout: None)
    return recording.RecorderLayout(
                                    capacity=1,
                                    device=torch.device("cpu"),
                                    stream=None,
                                    ordinal_indices=torch.arange(1, dtype=torch.int64),
                                    boundary_events=(tuple(FakeEvent() for _ in range(22)),),
                                    global_step_rows=torch.full((1,), -1, dtype=torch.int64),
                                    scalar_fields=(recording.ScalarField("train_loss", 0, torch.zeros(1)),),
                                    counted_fields=(),
                                    section_flops=torch.zeros((1, 10), dtype=torch.int64),
                                    step_flops=torch.zeros(1, dtype=torch.int64),
                                    error_rows=torch.zeros((1, 4), dtype=torch.int64),
                                    release_state=torch.zeros(1, dtype=torch.uint8),
                                    predicate_workspace=torch.empty((2, 1), dtype=torch.bool),
                                    )


def test_section_event_mode_changes_only_section_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both modes retain step and section state, including failed open sections."""

    for enabled in (True, False):
        layout = _layout(monkeypatch)
        recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
        recorder.begin_step(0)
        with pytest.raises(RuntimeError, match="order"):
            recorder.begin_section(recording.CANONICAL_SECTION_IDS[1])
        for section in recording.CANONICAL_SECTION_IDS:
            recorder.begin_section(section)
            recorder.end_section(section)
        recorder.end_step(outcome="completed")
        counts = [event.records for event in layout.boundary_events[0]]
        assert counts == [1, *([int(enabled)] * 20), 1]
        assert int(layout.release_state[0]) == recording.PENDING
        recorder.release_slot(0)

        recorder.begin_step(1)
        recorder.begin_section(recording.CANONICAL_SECTION_IDS[0])
        recorder.end_step(outcome="failed")
        counts = [event.records for event in layout.boundary_events[0]]
        assert counts[0] == counts[21] == 2
        assert counts[1] == counts[2] == 2 * int(enabled)
        assert int(layout.release_state[0]) == recording.PENDING


@pytest.mark.parametrize("enabled", [True, False])
def test_control_slot_release_after_join_without_section_queries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool) -> None:
    """Release requires a successful stream join and valid pending evidence."""

    joins: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = _layout(monkeypatch)
    recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path,
                                       event_capacity=1,
                                       event_factory=FakeEvent,
                                       synchronizer=lambda: joins.append("joined"),
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=enabled,
                                       diagnostic_only=True,
                                       )
    measurements._step_recorder = recorder
    measurements._train_loss_values = layout.scalar_fields[0].values
    measurements._started = True
    measurements.begin_step(0)
    for section in recording.CANONICAL_SECTION_IDS:
        measurements.begin_section(section, 0)
        if section == "loss":
            measurements.write_value("train_loss", torch.tensor(1.0))
        measurements.end_section(section, 0, outcome="completed")
    measurements.end_step(0, outcome="completed")

    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)
    assert int(layout.release_state[0]) == recording.PENDING
    measurements.join_diagnostic_step(0)
    assert joins == ["joined"]
    measurements.release_diagnostic_slot(0)
    assert int(layout.release_state[0]) == recording.AVAILABLE
    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)

    layout = _layout(monkeypatch)
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path, event_capacity=1, event_factory=FakeEvent,
                                       synchronizer=lambda: None,
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=enabled, diagnostic_only=True,
                                       )
    measurements._step_recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
    measurements._started = True
    measurements.begin_step(0)
    measurements.begin_section(recording.CANONICAL_SECTION_IDS[0], 0)
    measurements.end_section(recording.CANONICAL_SECTION_IDS[0], 0, outcome="failed")
    measurements.end_step(0, outcome="failed")
    failure = RuntimeError("stream join failed")

    def fail_join() -> None:
        raise failure

    measurements.synchronizer = fail_join
    with pytest.raises(RuntimeError) as caught:
        measurements.join_diagnostic_step(0)
    assert caught.value is failure
    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)
    assert int(layout.release_state[0]) == recording.PENDING


@pytest.mark.parametrize("invalid", ["missing_loss", "nonfinite_loss", "recorder_error"])
def test_control_slot_reconciliation_failure_keeps_slot_pending(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, invalid: str
        ) -> None:
    """Invalid scalar or recorder error evidence cannot release a joined slot."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = _layout(monkeypatch)
    recorder = recording.StepRecorder(layout, section_events_enabled=False)
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path,
                                       event_capacity=1,
                                       event_factory=FakeEvent,
                                       synchronizer=lambda: None,
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=False,
                                       diagnostic_only=True,
                                       )
    measurements._step_recorder = recorder
    measurements._train_loss_values = layout.scalar_fields[0].values
    measurements._started = True
    measurements.begin_step(0)
    for section in recording.CANONICAL_SECTION_IDS:
        measurements.begin_section(section, 0)
        if section == "loss" and invalid != "missing_loss":
            value = float("nan") if invalid == "nonfinite_loss" else 1.0
            measurements.write_value("train_loss", torch.tensor(value))
        measurements.end_section(section, 0, outcome="completed")
    measurements.end_step(0, outcome="completed")
    if invalid == "recorder_error":
        layout.error_rows[0, 0] = recording.INVALID_SOURCE
    measurements.join_diagnostic_step(0)
    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)
    assert int(layout.release_state[0]) == recording.PENDING


@pytest.mark.parametrize("enabled", [True, False])
def test_ordinary_recorder_rejects_diagnostic_join_and_release_without_mutation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
        ) -> None:
    """Ordinary pending rows remain available for the ordinary prefix flush."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = _layout(monkeypatch)
    joins: list[str] = []
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path,
                                       event_capacity=1,
                                       event_factory=FakeEvent,
                                       synchronizer=lambda: joins.append("joined"),
                                       elapsed_ms=lambda start, end: 1.0,
                                       section_events_enabled=enabled,
                                       )
    measurements._step_recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
    measurements._train_loss_values = layout.scalar_fields[0].values
    measurements._started = True
    measurements.begin_step(0)
    for section in recording.CANONICAL_SECTION_IDS:
        measurements.begin_section(section, 0)
        measurements.end_section(section, 0, outcome="completed")
    measurements.end_step(0, outcome="completed")
    measurements._diagnostic_joined_steps.add(0)
    before = (dict(measurements._step_slots), dict(measurements._slot_steps),
              dict(measurements._step_outcomes), set(measurements._diagnostic_joined_steps),
              layout.release_state.clone(), layout.error_rows.clone())
    for operation in (measurements.join_diagnostic_step, measurements.release_diagnostic_slot):
        with pytest.raises(RuntimeError, match="diagnostic"):
            operation(0)
        assert measurements._step_slots == before[0]
        assert measurements._slot_steps == before[1]
        assert measurements._step_outcomes == before[2]
        assert measurements._diagnostic_joined_steps == before[3]
        assert torch.equal(layout.release_state, before[4])
        assert torch.equal(layout.error_rows, before[5])
        assert joins == []
    measurements.record_completed_work(step=0, examples=0)
    measurements._flush_completed_prefix(1, synchronize=True)
    assert joins == ["joined"]
    assert measurements._last_flushed_completed_step == 1
    assert 0 in measurements._flushed_step_rows
    assert measurements._step_slots == {}
    assert int(layout.release_state[0]) == recording.AVAILABLE


@pytest.mark.parametrize("enabled", [True, False])
def test_diagnostic_finalization_is_rejected_in_both_event_modes(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
        ) -> None:
    """Diagnostic ownership prevents ordinary publication in either mode."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def make_measurements(diagnostic: bool, sections: bool) -> UnifiedMeasurements:
        return UnifiedMeasurements(result_dir=tmp_path, event_capacity=1, event_factory=FakeEvent,
                                   synchronizer=lambda: None, elapsed_ms=lambda start, end: 1.0,
                                   section_events_enabled=sections, diagnostic_only=diagnostic)

    measurements = make_measurements(True, enabled)
    measurements._ended = True
    measurements._trajectory_start_ns = 1
    measurements._trajectory_end_ns = 2
    before = (dict(measurements._step_slots), dict(measurements._step_outcomes),
              measurements._last_flushed_completed_step)
    with pytest.raises(RuntimeError, match="diagnostic"):
        measurements.finalize(terminal_metadata=object())
    assert (measurements._step_slots, measurements._step_outcomes,
            measurements._last_flushed_completed_step) == before
    assert list(tmp_path.iterdir()) == []

    ordinary = make_measurements(False, True)
    ordinary._ended = True
    ordinary._trajectory_start_ns = 1
    ordinary._trajectory_end_ns = 2
    sentinel = RuntimeError("ordinary reached event reconciliation")
    def stop_after_guards(steps: Any) -> Any:
        raise sentinel
    monkeypatch.setattr(ordinary, "_gpu_rows", stop_after_guards)
    with pytest.raises(RuntimeError) as caught:
        ordinary.finalize(terminal_metadata=object())
    assert caught.value is sentinel


def _diagnostic_measurements(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool,
                             synchronizer: Any) -> tuple[UnifiedMeasurements, recording.RecorderLayout]:
    """Create one CPU-backed diagnostic with real recorder bookkeeping."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = _layout(monkeypatch)
    measurements = UnifiedMeasurements(result_dir=tmp_path, event_capacity=1,
                                       event_factory=FakeEvent, synchronizer=synchronizer,
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=enabled, diagnostic_only=True)
    measurements._step_recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
    measurements._train_loss_values = layout.scalar_fields[0].values
    measurements._started = True
    return measurements, layout


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("join_fails", [False, True])
def test_post_join_submission_is_rejected_before_mutation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool, join_fails: bool
        ) -> None:
    """Sealed diagnostic submissions cannot mutate events, evidence or slot maps."""

    failure = RuntimeError("join failure")
    joins: list[str] = []
    def synchronize() -> None:
        joins.append("join")
        if join_fails:
            raise failure

    measurements, layout = _diagnostic_measurements(monkeypatch, tmp_path, enabled, synchronize)
    measurements.begin_step(0)
    for section in recording.CANONICAL_SECTION_IDS:
        measurements.begin_section(section, 0)
        if section == "loss":
            measurements.write_value("train_loss", torch.tensor(1.0))
        measurements.end_section(section, 0, outcome="completed")
    measurements.end_step(0, outcome="completed")
    if join_fails:
        with pytest.raises(RuntimeError) as caught:
            measurements.join_diagnostic_step(0)
        assert caught.value is failure
    else:
        measurements.join_diagnostic_step(0)
    assert joins == ["join"]
    events = tuple(measurements._boundary_events[0])
    before = ([event.records for event in events], dict(measurements._step_slots),
              dict(measurements._slot_steps), dict(measurements._step_outcomes),
              measurements._next_submitted_step, layout.release_state.clone(),
              layout.error_rows.clone(), layout.scalar_fields[0].values.clone(),
              layout.step_flops.clone(), measurements._completed_examples)
    attempts = (
        lambda: measurements.begin_step(1),
        lambda: measurements.end_step(0, outcome="failed"),
        lambda: measurements.begin_section("data_to_device", 0),
        lambda: measurements.end_section("data_to_device", 0, outcome="failed"),
        lambda: measurements.write_value("train_loss", torch.tensor(4.0)),
        lambda: measurements.record_completed_work(step=0, examples=1),
        lambda: measurements.record_calculated_step_flops(step=0, examples=0, runtime=None),
        lambda: measurements.capture_cat_step(step=0, runtime=None, selection=None),
        lambda: measurements.capture_exact(None, None, None, 0),
        lambda: measurements.stage_diagnostic_metric_row({"completed_global_step": 1}),
    )
    for attempt in attempts:
        with pytest.raises(RuntimeError, match="seal"):
            attempt()
        assert [event.records for event in events] == before[0]
        assert measurements._step_slots == before[1]
        assert measurements._slot_steps == before[2]
        assert measurements._step_outcomes == before[3]
        assert measurements._next_submitted_step == before[4]
        assert torch.equal(layout.release_state, before[5])
        assert torch.equal(layout.error_rows, before[6])
        assert torch.equal(layout.scalar_fields[0].values, before[7])
        assert torch.equal(layout.step_flops, before[8])
        assert measurements._completed_examples == before[9]
    if join_fails:
        with pytest.raises(RuntimeError):
            measurements.release_diagnostic_slot(0)
        assert int(layout.release_state[0]) == recording.PENDING
    else:
        measurements.release_diagnostic_slot(0)
        assert int(layout.release_state[0]) == recording.AVAILABLE


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("case", ["absent", "valid", "nonfinite", "latched_before_write"])
def test_failed_diagnostic_member_reconciles_after_join_without_release(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool, case: str
        ) -> None:
    """Failed evidence distinguishes attempted loss from a confirmed stored value."""

    joins: list[str] = []
    measurements, layout = _diagnostic_measurements(monkeypatch, tmp_path, enabled,
                                                     lambda: joins.append("join"))
    measurements.begin_step(0)
    measurements.begin_section("data_to_device", 0)
    if case == "latched_before_write":
        layout.error_rows[0, 0] = recording.INVALID_SOURCE
    if case != "absent":
        value = float("nan") if case == "nonfinite" else 7.0
        measurements.write_value("train_loss", torch.tensor(value))
    measurements.end_section("data_to_device", 0, outcome="failed")
    measurements.end_step(0, outcome="failed")
    with pytest.raises(RuntimeError):
        measurements.reconcile_failed_diagnostic_step(0)
    measurements.join_diagnostic_step(0)
    evidence = measurements.reconcile_failed_diagnostic_step(0)
    assert joins == ["join"]
    assert evidence["outcome"] == "failed"
    assert evidence["loss_attempted"] is (case != "absent")
    assert evidence["error_row"] == layout.error_rows[0].tolist()
    if case == "valid":
        assert evidence["loss"] == 7.0
        assert evidence["loss_finite"] is True
    elif case == "nonfinite":
        assert evidence["loss_finite"] is None
    else:
        assert evidence["loss"] is None
        assert evidence["loss_finite"] is None
    assert int(layout.release_state[0]) == recording.PENDING
    assert measurements._step_slots == {0: 0}
    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)


def test_failed_diagnostic_join_never_reads_or_releases_evidence(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path
        ) -> None:
    """A failed stream join cannot authorise failed-member reconciliation."""

    failure = RuntimeError("join failure")
    def fail_join() -> None:
        raise failure

    measurements, layout = _diagnostic_measurements(monkeypatch, tmp_path, False, fail_join)
    measurements.begin_step(0)
    measurements.begin_section("data_to_device", 0)
    measurements.end_section("data_to_device", 0, outcome="failed")
    measurements.end_step(0, outcome="failed")
    reads: list[str] = []

    class ForbiddenEvidence:
        """Fail on attempted indexing of a device evidence row."""

        def __getitem__(self, key: Any) -> Any:
            reads.append("device evidence")
            raise AssertionError("device evidence read after failed join")

    forbidden = ForbiddenEvidence()
    measurements._step_recorder._layout = replace(layout, error_rows=forbidden)
    measurements._train_loss_values = forbidden
    with pytest.raises(RuntimeError) as caught:
        measurements.join_diagnostic_step(0)
    assert caught.value is failure
    with pytest.raises(RuntimeError):
        measurements.reconcile_failed_diagnostic_step(0)
    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)
    assert reads == []
    assert measurements._step_slots == {0: 0}
    assert int(layout.release_state[0]) == recording.PENDING


@pytest.mark.parametrize("active_step", [False, True])
def test_failed_diagnostic_without_closed_pending_step_rejects_reconciliation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, active_step: bool
        ) -> None:
    """A missing or open step cannot be joined or reconciled as failed evidence."""

    joins: list[str] = []
    measurements, layout = _diagnostic_measurements(monkeypatch, tmp_path, False,
                                                     lambda: joins.append("join"))
    if active_step:
        measurements.begin_step(0)
    state = int(layout.release_state[0])
    mappings = (dict(measurements._step_slots), dict(measurements._slot_steps))
    with pytest.raises(RuntimeError):
        measurements.join_diagnostic_step(0)
    with pytest.raises(RuntimeError):
        measurements.reconcile_failed_diagnostic_step(0)
    with pytest.raises(RuntimeError):
        measurements.release_diagnostic_slot(0)
    assert joins == []
    assert int(layout.release_state[0]) == state
    assert (measurements._step_slots, measurements._slot_steps) == mappings


@pytest.mark.parametrize("join_fails", [False, True])
def test_stream_only_join_seals_before_synchronizing_without_evidence_reads(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, join_fails: bool
        ) -> None:
    """A stream-only join seals an open step before synchronising it."""

    calls: list[str] = []
    failure = RuntimeError("stream join failed")
    measurements, layout = _diagnostic_measurements(monkeypatch, tmp_path, False, lambda: None)
    measurements.begin_step(0)

    class ForbiddenEvidence:
        def __getitem__(self, key: Any) -> Any:
            raise AssertionError("stream-only join must not read device evidence")

    measurements._step_recorder._layout = replace(layout, error_rows=ForbiddenEvidence())

    def synchronize() -> None:
        assert measurements._diagnostic_sealed
        calls.append("joined")
        if join_fails:
            raise failure

    measurements.synchronizer = synchronize
    if join_fails:
        with pytest.raises(RuntimeError) as caught:
            measurements.join_diagnostic_stream()
        assert caught.value is failure
    else:
        measurements.join_diagnostic_stream()
    assert calls == ["joined"]
    assert measurements._diagnostic_sealed
    assert measurements._step_slots == {0: 0}
    assert int(layout.release_state[0]) == recording.OPEN
    with pytest.raises(RuntimeError, match="seal"):
        measurements.begin_section("data_to_device", 0)
    with pytest.raises(RuntimeError):
        measurements.reconcile_failed_diagnostic_step(0)


@pytest.mark.parametrize("enabled", [True, False])
def test_begin_diagnostic_starts_step_without_ordinary_trajectory(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
        ) -> None:
    """Start a diagnostic step without an ordinary clock or peak-memory reset."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = _layout(monkeypatch)
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path, event_capacity=1,
                                       event_factory=FakeEvent, synchronizer=lambda: None,
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=enabled, diagnostic_only=True,
                                       )
    measurements._step_recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
    measurements._train_loss_values = layout.scalar_fields[0].values

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("ordinary trajectory operation during diagnostic start")

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", forbidden)
    monkeypatch.setattr("experiments.measurements.perf_counter_ns", forbidden)
    measurements.begin_diagnostic()
    assert measurements._trajectory_start_ns is None
    assert measurements._trajectory_end_ns is None
    assert measurements.begin_step(0) == 0
    assert measurements._step_slots == {0: 0}
    assert int(layout.release_state[0]) == recording.OPEN


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("invalid", ["ordinary", "repeated", "sealed", "unbound", "wrong_stream"])
def test_begin_diagnostic_rejects_invalid_start_without_mutation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool, invalid: str
        ) -> None:
    """Invalid ownership, state or stream cannot alter recorder bookkeeping."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = _layout(monkeypatch)
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path, event_capacity=1,
                                       event_factory=FakeEvent, synchronizer=lambda: None,
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=enabled,
                                       diagnostic_only=invalid != "ordinary",
                                       )
    if invalid == "wrong_stream":
        layout = replace(layout, device=torch.device("cuda"), stream=object())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: object())
    measurements._step_recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
    measurements._train_loss_values = layout.scalar_fields[0].values
    if invalid == "unbound":
        measurements._step_recorder = None
    elif invalid == "sealed":
        measurements._diagnostic_sealed = True
    elif invalid == "repeated":
        measurements.begin_diagnostic()

    before = (measurements._started, measurements._trajectory_start_ns,
              measurements._trajectory_end_ns, measurements._diagnostic_sealed,
              dict(measurements._step_slots), dict(measurements._slot_steps),
              measurements._next_submitted_step, int(layout.release_state[0]),
              int(layout.global_step_rows[0]), [event.records for event in layout.boundary_events[0]])
    with pytest.raises(RuntimeError):
        measurements.begin_diagnostic()
    after = (measurements._started, measurements._trajectory_start_ns,
             measurements._trajectory_end_ns, measurements._diagnostic_sealed,
             dict(measurements._step_slots), dict(measurements._slot_steps),
             measurements._next_submitted_step, int(layout.release_state[0]),
             int(layout.global_step_rows[0]), [event.records for event in layout.boundary_events[0]])
    assert after == before


@pytest.mark.parametrize("enabled", [True, False])
def test_diagnostic_rejects_multiple_slots_before_start(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
        ) -> None:
    """A diagnostic recorder cannot start with more than one slot."""

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    layout = replace(
                     _layout(monkeypatch),
                     capacity=2,
                     boundary_events=tuple(tuple(FakeEvent() for _ in range(22)) for _ in range(2)),
                     global_step_rows=torch.full((2,), -1, dtype=torch.int64),
                     scalar_fields=(recording.ScalarField("train_loss", 0, torch.zeros(2)),),
                     section_flops=torch.zeros((2, 10), dtype=torch.int64),
                     step_flops=torch.zeros(2, dtype=torch.int64),
                     error_rows=torch.zeros((2, 4), dtype=torch.int64),
                     release_state=torch.zeros(2, dtype=torch.uint8),
                     )
    measurements = None
    with pytest.raises((ValueError, RuntimeError)):
        measurements = UnifiedMeasurements(
                                           result_dir=tmp_path, event_capacity=2,
                                           event_factory=FakeEvent, synchronizer=lambda: None,
                                           elapsed_ms=lambda start, end: start.elapsed_time(end),
                                           section_events_enabled=enabled, diagnostic_only=True,
                                           )
        measurements._step_recorder = recording.StepRecorder(layout, section_events_enabled=enabled)
        measurements.begin_diagnostic()
    if measurements is not None:
        assert not measurements._started
        assert measurements._trajectory_start_ns is None
        assert measurements._step_slots == {}
    assert layout.release_state.tolist() == [recording.AVAILABLE, recording.AVAILABLE]
    assert layout.global_step_rows.tolist() == [-1, -1]
    assert all(event.records == 0 for row in layout.boundary_events for event in row)


@pytest.mark.parametrize("enabled", [True, False])
def test_diagnostic_rejects_ordinary_trajectory_before_side_effects(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
        ) -> None:
    """Diagnostic ownership rejects ordinary trajectory start before any side effects."""

    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset"))
    monkeypatch.setattr("experiments.measurements.perf_counter_ns", lambda: calls.append("clock") or 1)
    measurements = UnifiedMeasurements(
                                       result_dir=tmp_path, event_capacity=1,
                                       event_factory=FakeEvent, synchronizer=lambda: None,
                                       elapsed_ms=lambda start, end: start.elapsed_time(end),
                                       section_events_enabled=enabled, diagnostic_only=True,
                                       )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError):
        measurements.begin_trajectory()
    assert calls == []
    assert not measurements._started
    assert measurements._trajectory_start_ns is None
    assert measurements._trajectory_end_ns is None


@pytest.mark.parametrize("state_kind", ["valid", "missing", "malformed", "nonzero", "membership", "gradient"])
def test_fresh_workloads_reset_closure_momentum_and_rng(
        monkeypatch: pytest.MonkeyPatch, state_kind: str
        ) -> None:
    """Fresh members check the actual update buffers before a transaction."""

    from contextlib import nullcontext
    from types import SimpleNamespace

    import experiments.training as training
    import experiments.workloads.mnist as mnist
    from validation import case_worker

    config = SimpleNamespace(optimizer=SimpleNamespace(rule="momentum"))
    model = torch.nn.Linear(784, 10)
    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    rng_state = torch.get_rng_state().clone()
    workloads: list[Any] = []
    restored: list[str] = []

    class Stream:
        """Provide the member stream without CUDA operations."""

        def synchronize(self) -> None:
            restored.append("join")

    class Recorder:
        """Provide the diagnostic-start boundary without CUDA storage."""

        def __init__(self, **kwargs: Any) -> None:
            pass

        def begin_diagnostic(self) -> None:
            restored.append("start")

    def build_workload(config: Any) -> Any:
        member = torch.nn.Linear(784, 10)
        optimiser = torch.optim.SGD(member.parameters(), lr=0.1, momentum=0.9, foreach=False, fused=False)
        for parameter in member.parameters():
            parameter.grad = torch.zeros_like(parameter)
            optimiser.state[parameter]["momentum_buffer"] = torch.zeros_like(parameter)
        optimiser.cat_parameter_gradients = tuple(parameter.grad for parameter in member.parameters())
        if workloads and state_kind == "missing":
            optimiser.state.clear()
        elif workloads and state_kind == "malformed":
            optimiser.state[member.weight]["momentum_buffer"] = torch.zeros(1)
        elif workloads and state_kind == "nonzero":
            optimiser.state[member.weight]["momentum_buffer"].fill_(1)
        elif workloads and state_kind == "membership":
            optimiser.param_groups[0]["params"].reverse()
        elif workloads and state_kind == "gradient":
            optimiser.cat_parameter_gradients = tuple(torch.zeros_like(p) for p in member.parameters())
        workload = SimpleNamespace(model=member, cat_step=None, optimiser=optimiser, bind_recorder=None)
        workloads.append(workload)
        return workload

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda state: restored.append("cuda_rng"))
    monkeypatch.setattr(torch, "set_rng_state", lambda state: restored.append("cpu_rng"))
    monkeypatch.setattr(case_worker.random, "setstate", lambda state: restored.append("python_rng"))
    monkeypatch.setattr(mnist, "build_mnist_workload", build_workload)
    monkeypatch.setattr(training, "resolve_training_step", lambda *args: object())
    monkeypatch.setattr("experiments.measurements.UnifiedMeasurements", Recorder)
    raw = case_worker._RawWorkload.__new__(case_worker._RawWorkload)
    raw.config = config
    raw.batch = (torch.zeros(32, 1, 28, 28, device="cpu"),
                 torch.zeros(32, dtype=torch.long, device="cpu"))
    raw.model_state = model_state
    raw.gradients = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
    raw.training = True
    raw.python_rng = object()
    raw.numpy_rng = np.random.get_state()
    raw.cpu_rng = rng_state
    raw.cuda_rng = []

    raw.reset()
    raw.new_recorder(True)
    first = [workloads[0].optimiser.state[p]["momentum_buffer"] for p in workloads[0].model.parameters()]
    for value in first:
        value.fill_(3)
    raw.reset()
    if state_kind != "valid":
        with pytest.raises((RuntimeError, ValueError)):
            raw.new_recorder(False)
        return
    raw.new_recorder(False)
    second = [workloads[1].optimiser.state[p]["momentum_buffer"] for p in workloads[1].model.parameters()]
    assert all(a is not b for a, b in zip(first, second, strict=True))
    assert all(torch.count_nonzero(value).item() == 0 for value in second)
    assert restored.count("python_rng") == restored.count("cpu_rng") == restored.count("cuda_rng") == 2


@pytest.mark.parametrize("failure_phase", ["acquisition", "validation", "snapshot"])
@pytest.mark.parametrize("join_fails", [False, True], ids=["joined", "join_failed"])
def test_canonical_batch_failure_preserves_primary_and_join_evidence(
        monkeypatch: pytest.MonkeyPatch, failure_phase: str, join_fails: bool
        ) -> None:
    """Canonical batch and snapshot failures retain their original exception."""

    from contextlib import nullcontext
    from types import SimpleNamespace

    import experiments.workloads._reference as reference
    import experiments.workloads.mnist as mnist
    from validation import case_worker

    calls: list[str] = []
    primary = RuntimeError(f"{failure_phase} failed")
    secondary = RuntimeError("canonical join failed")
    batch = (torch.zeros(32, 1, 28, 28, device="cpu"),
             torch.zeros(32, dtype=torch.long, device="cpu"))

    class Stream:
        """Record a fake canonical join."""

        def synchronize(self) -> None:
            calls.append("join")
            if join_fails:
                raise secondary

    class Loader:
        """Return the fixed batch or fail during acquisition."""

        def __iter__(self) -> Any:
            calls.append("acquisition")
            if failure_phase == "acquisition":
                raise primary
            return iter([batch])

    class Model(torch.nn.Module):
        """Provide CPU model shapes and an injectable snapshot failure."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(784, 10, device="cpu")

        def state_dict(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("snapshot")
            if failure_phase == "snapshot":
                raise primary
            return super().state_dict(*args, **kwargs)

    stream = Stream()
    canonical_model = Model()
    canonical = SimpleNamespace(model=canonical_model, train_loader=Loader(), cat_step=None,
                                optimiser=torch.optim.SGD(canonical_model.parameters(), lr=0.1))

    def validate(value: Any) -> None:
        calls.append("validation")
        if failure_phase == "validation":
            raise primary

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fake")
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(reference, "seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "build_mnist_workload", lambda config: canonical)
    monkeypatch.setattr(case_worker, "_require_cpu_raw_batch", validate)

    with pytest.raises(RuntimeError) as caught:
        case_worker._RawWorkload(object(), "source", config_identity={
            "base_path": "fixture.toml", "base_sha256": "fixture", "derived_sha256": "fixture"})

    assert caught.value is primary
    assert caught.value.__traceback__ is not None
    assert calls.count("join") == 1
    assert calls[-1] == "join"
    if join_fails:
        owner = getattr(primary, "_raw_diagnostic_owner", None)
        assert owner is not None
        assert owner.canonical_stream is stream
        assert owner.canonical is canonical
        assert "canonical join failed" in " ".join(getattr(primary, "__notes__", []))
        assert "unknown" in " ".join(getattr(primary, "__notes__", [])).lower()


def test_canonical_unsupported_batch_joins_before_rejection(
        monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """An unsupported batch fails after joining the canonical stream."""

    from contextlib import nullcontext
    from types import SimpleNamespace

    import experiments.workloads._reference as reference
    import experiments.workloads.mnist as mnist
    from validation import case_worker

    calls: list[str] = []

    class Stream:
        """Record the known canonical stream join."""

        def synchronize(self) -> None:
            calls.append("join")

    class Model(torch.nn.Module):
        """Reject snapshot access after an unknown producer is found."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(784, 10, device="cpu")

        def state_dict(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("snapshot read after unknown producer")

    stream = Stream()
    images = SimpleNamespace(device=SimpleNamespace(type="cuda"), shape=(32, 1, 28, 28))
    batch = (images, torch.zeros(32, dtype=torch.long, device="cpu"))
    canonical_model = Model()
    canonical = SimpleNamespace(model=canonical_model, train_loader=[batch], cat_step=None,
                                optimiser=torch.optim.SGD(canonical_model.parameters(), lr=0.1))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fake")
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(reference, "seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "build_mnist_workload", lambda config: canonical)

    with pytest.raises((RuntimeError, ValueError)) as caught:
        case_worker._RawWorkload(object(), "source", config_identity={
            "base_path": "fixture.toml", "base_sha256": "fixture", "derived_sha256": "fixture"})

    assert calls == ["join"]
    assert "requires CPU-backed image and label tensors" in str(caught.value)
    assert getattr(caught.value, "_raw_diagnostic_owner", None) is None


@pytest.mark.parametrize("cpu_batch", [True, False], ids=["cpu", "unsupported_device"])
def test_member_setup_and_batch_dependencies_precede_start_clock(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cpu_batch: bool
        ) -> None:
    """A CPU batch and member setup are ready before the private-stream clock."""

    from types import SimpleNamespace

    import experiments.training as training
    import experiments.workloads.mnist as mnist
    from validation import case_worker

    calls: list[tuple[str, Any]] = []
    active: list[Any] = [None]

    class Stream:
        """Record stream joins without CUDA."""

        def synchronize(self) -> None:
            calls.append(("join", self))

    class StreamContext:
        """Track the current fake stream and restore it on exit."""

        def __init__(self, stream: Stream) -> None:
            self.stream = stream
            self.previous = None

        def __enter__(self) -> None:
            self.previous = active[0]
            active[0] = self.stream

        def __exit__(self, *args: Any) -> None:
            active[0] = self.previous

    class Model(torch.nn.Linear):
        """Record model restoration on the fake current stream."""

        def load_state_dict(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(("model_restore", active[0]))
            return super().load_state_dict(*args, **kwargs)

    class Recorder:
        """Record binding and joins without allocating device resources."""

        def __init__(self, **kwargs: Any) -> None:
            self.mode = kwargs["section_events_enabled"]
            calls.append(("recorder", (active[0], self.mode)))

        def begin_diagnostic(self) -> None:
            calls.append(("begin", active[0]))

        def join_diagnostic_step(self, step: int) -> None:
            calls.append(("end_join", (active[0], self.mode)))

        def release_diagnostic_slot(self, step: int) -> None:
            calls.append(("release", (active[0], self.mode)))

    config = SimpleNamespace(optimizer=SimpleNamespace(rule="momentum"))
    model = Model(784, 10)
    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    rng_state = torch.get_rng_state().clone()
    images = (torch.zeros((32, 1, 28, 28)) if cpu_batch else
              SimpleNamespace(device=SimpleNamespace(type="cuda"), shape=(32, 1, 28, 28)))
    batch = (images, torch.zeros(32, dtype=torch.int64))

    def build_workload(config: Any) -> Any:
        calls.append(("build", active[0]))
        member = Model(784, 10)
        optimiser = torch.optim.SGD(member.parameters(), lr=0.1, momentum=0.9, foreach=False, fused=False)
        for parameter in member.parameters():
            parameter.grad = torch.zeros_like(parameter)
            optimiser.state[parameter]["momentum_buffer"] = torch.zeros_like(parameter)
        optimiser.cat_parameter_gradients = tuple(p.grad for p in member.parameters())
        calls.append(("buffers", active[0]))
        return SimpleNamespace(model=member, cat_step=None, bind_recorder=None, optimiser=optimiser)

    def transaction(**kwargs: Any) -> None:
        assert kwargs["batch"] is batch
        calls.append(("data_to_device", active[0]))
        calls.append(("body", active[0]))

    ticks = [0]
    def clock() -> float:
        calls.append(("clock", None))
        ticks[0] += 1
        return float(ticks[0])

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", StreamContext)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: active[0])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda state: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(mnist, "build_mnist_workload", build_workload)
    monkeypatch.setattr(training, "resolve_training_step", lambda *args: object())
    monkeypatch.setattr(training, "run_step_transaction", transaction)
    monkeypatch.setattr("experiments.measurements.UnifiedMeasurements", Recorder)
    monkeypatch.setattr(case_worker, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(case_worker, "_load_input", lambda path: {"case": "selected_linear_rows", "repetitions": 7})

    raw = case_worker._RawWorkload.__new__(case_worker._RawWorkload)
    raw.config = config
    raw.model_state = model_state
    raw.gradients = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
    raw.training = True
    raw.python_rng = case_worker.random.getstate()
    raw.numpy_rng = np.random.get_state()
    raw.cpu_rng = rng_state
    raw.cuda_rng = []
    raw.batch = batch
    raw.config_identity = {"base_path": "fixture.toml", "base_sha256": "fixture",
                           "derived_sha256": "fixture"}
    raw.source_identity = "fake-source"
    raw.device_identity = "fake-device"
    raw.body_identity = "fake-boundary"
    monkeypatch.setattr(case_worker, "_prepare_raw_workload", lambda payload: raw)

    if not cpu_batch:
        with pytest.raises((RuntimeError, ValueError)):
            case_worker.run_raw_case(tmp_path / "input.json", tmp_path / "out")
        assert not any(name in {"clock", "body", "data_to_device"} for name, _ in calls)
        return

    assert all(value.device.type == "cpu" for value in batch)
    case_worker.run_raw_case(tmp_path / "input.json", tmp_path / "out")
    builds = [index for index, item in enumerate(calls) if item[0] == "build"]
    assert len(builds) == 18
    modes = []
    for ordinal, start in enumerate(builds):
        stop = builds[ordinal + 1] if ordinal + 1 < len(builds) else len(calls)
        events = calls[start:stop]
        member_stream = events[0][1]
        assert member_stream is not None
        assert ("model_restore", member_stream) in events
        assert ("buffers", member_stream) in events
        assert ("begin", member_stream) in events
        recorder = next(value for name, value in events if name == "recorder")
        assert recorder[0] is member_stream
        modes.append(recorder[1])
        pre_join = next(index for index, item in enumerate(events) if item == ("join", member_stream))
        assert ("data_to_device", member_stream) in events
        body = next(index for index, item in enumerate(events) if item == ("body", member_stream))
        assert pre_join < body
        if ordinal >= 4:
            clock_index = next(index for index, item in enumerate(events) if item[0] == "clock")
            assert pre_join < clock_index < body
    assert modes[:4].count(True) == modes[:4].count(False) == 2
    assert set(modes[4:]) == {True, False}
