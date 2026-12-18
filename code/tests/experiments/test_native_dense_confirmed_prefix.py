"""CPU boundary tests for native dense confirmed-prefix evidence."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.recording import CANONICAL_SECTION_IDS
from experiments.training import _run_section, run_training
from experiments.workloads._reference import NativeFullControlState
from tests.experiments.test_training_sections import (
    _record_completed_step, _recorder, _terminal_metadata, _Workload,
)


@pytest.mark.parametrize("previously_flushed", [False, True])
def test_temporal_loss_failure_retains_only_joined_confirmed_prefix(
        tmp_path: Path, previously_flushed: bool,
        ) -> None:
    """A joined native failure preserves earlier rows and excludes its suffix."""
    recorder = _recorder(tmp_path, event_capacity=3)
    joins: list[str] = []
    recorder.synchronizer = lambda: joins.append("join")

    def report() -> dict[str, int | None]:
        assert joins
        return {"completed_global_step": 1, "first_failed_step": 1,
                "runtime_error": 9, "estimator_error": None}

    recorder.bind_execution_report(report)
    recorder.begin_trajectory()
    for step in range(3):
        recorder.begin_step(step)
        recorder.write_value("train_loss", torch.tensor(float(step + 1)))
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=1, tokens=0)
        if step == 0 and previously_flushed:
            recorder._flush_completed_prefix(1, synchronize=True)

    with pytest.raises(RuntimeError, match="failed|confirmed"):
        recorder.materialize_temporal_losses(0, 3)
    assert recorder._last_flushed_completed_step == 1
    assert set(recorder._flushed_step_rows) == {0}
    assert recorder._completed_examples == 1


def test_native_commit_follows_recorder_capture() -> None:
    events: list[str] = []
    control = SimpleNamespace(commit=lambda step: events.append(f"commit {step}"))
    workload = SimpleNamespace(native_control=control, step_flops=None)
    recorder = SimpleNamespace(
        begin_section=lambda *args: events.append("begin"),
        end_section=lambda *args, **kwargs: events.append("end"),
        record_calculated_step_flops=lambda **kwargs: events.append("flops"),
        record_language_activity=lambda *args, **kwargs: events.append("activity"),
    )
    state = SimpleNamespace(
        workload=workload, batch=None, resolved_step=SimpleNamespace(runtime=None),
        selection=None, estimate=None, update_result=None, step_flops_provider=None,
        native_control=control,
    )
    _run_section(recorder, "observe_active", 0, lambda state: None, state)
    assert events == ["begin", "flops", "activity", "commit 0", "end"]


def test_failure_cleanup_intersects_device_and_host_prefix(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.synchronizer = lambda: None
    recorder.bind_native_dense_report(lambda: {
        "completed_global_step": 2, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    for step in range(2):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed" if step == 0 else "failed")
        if step == 0:
            recorder.record_completed_work(step=step, examples=1, tokens=0)
    recorder.end_trajectory(outcome="failed")
    assert recorder._last_flushed_completed_step == 1
    assert recorder._completed_examples == 1


@pytest.mark.parametrize("latch", ["fatal_selector_status", "fatal_estimator_status"])
def test_native_control_uses_distinct_latches_and_reports_prefix(monkeypatch, latch: str) -> None:
    state = NativeFullControlState(
        all_indices=torch.arange(1), all_count_device=torch.tensor(1),
        fatal_selector_status=torch.zeros((), dtype=torch.int32),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32),
        completed_step_device=torch.tensor(-1), first_failed_step_device=torch.tensor(-1),
        active_segment_descriptor=torch.zeros((1, 2), dtype=torch.int64),
        dormant_segment_descriptor=torch.zeros((1, 2), dtype=torch.int64),
        optimizer_applier=None,
    )

    def commit(runtime, estimator, completed, failed, step):
        if runtime.item() or estimator.item():
            if failed.item() == -1:
                failed.fill_(step)
        elif failed.item() == -1:
            completed.fill_(step)

    monkeypatch.setattr(torch.ops.CAT, "commit_cat_step_out", commit, raising=False)
    state.commit(0)
    getattr(state, latch).fill_(7)
    state.commit(1)
    state.commit(2)
    report = state.report()
    assert report["completed_global_step"] == 1
    assert report["first_failed_step"] == 1
    assert report["runtime_error"] == (7 if latch == "fatal_selector_status" else None)
    assert report["estimator_error"] == (7 if latch == "fatal_estimator_status" else None)


def test_training_binds_native_report_before_join(tmp_path: Path) -> None:
    events: list[str] = []
    workload = _Workload(planned_steps=1)
    control = SimpleNamespace(
        commit=lambda step: events.append("commit"),
        report=lambda: {"completed_global_step": 1, "first_failed_step": -1,
                        "runtime_error": None, "estimator_error": None},
    )
    workload.native_control = control
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.synchronizer = lambda: events.append("join")
    run_training(workload=workload, batches=[0], recorder=recorder, planned_steps=1,
                 terminal_metadata=_terminal_metadata())
    assert recorder._native_dense_report_bound
    assert events.index("commit") < events.index("join")


def test_snapshot_boundary_rejects_unconfirmed_native_step(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.synchronizer = lambda: None
    recorder.bind_native_dense_report(lambda: {
        "completed_global_step": 0, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    recorder.begin_step(0)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, 0)
        recorder.end_section(section, 0, outcome="completed")
    recorder.end_step(0, outcome="completed")
    recorder.record_completed_work(step=0, examples=1, tokens=0)
    with pytest.raises(RuntimeError, match="confirmed"):
        recorder.snapshot_boundary()


@pytest.mark.parametrize("after_commit", [False, True])
def test_training_failure_keeps_only_host_successful_prefix(
        tmp_path: Path, after_commit: bool,
        ) -> None:
    joins: list[str] = []
    committed: list[int] = []
    workload = _Workload(planned_steps=2, fail_step=None if after_commit else 1)

    def report():
        assert joins
        return {"completed_global_step": len(committed), "first_failed_step": -1,
                "runtime_error": None, "estimator_error": None}

    workload.native_control = SimpleNamespace(commit=committed.append, report=report)
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.synchronizer = lambda: joins.append("join")
    if after_commit:
        original = recorder.record_completed_work

        def record_work(*, step, examples, tokens):
            if step == 1:
                raise RuntimeError("intentional work capture failure")
            original(step=step, examples=examples, tokens=tokens)

        recorder.record_completed_work = record_work
    with pytest.raises(RuntimeError, match="intentional"):
        run_training(workload=workload, batches=[0, 1], recorder=recorder, planned_steps=2)
    assert recorder._native_dense_confirmed == 1
    assert recorder._last_flushed_completed_step == 1
    assert set(recorder._flushed_step_rows) == {0}
    assert len(committed) == (2 if after_commit else 1)


@pytest.mark.parametrize("failure_step,latch", [(0, "runtime_error"), (1, "estimator_error")])
def test_training_deferred_failure_excludes_snapshot_and_suffix(
        tmp_path: Path, failure_step: int, latch: str,
        ) -> None:
    submitted: list[int] = []
    joins: list[str] = []
    snapshots: list[int] = []
    evaluations: list[int] = []
    workload = _Workload(planned_steps=3)
    workload.evaluator = lambda: evaluations.append(1)

    def report():
        assert joins
        return {"completed_global_step": failure_step, "first_failed_step": failure_step,
                "runtime_error": 9 if latch == "runtime_error" else None,
                "estimator_error": 9 if latch == "estimator_error" else None}

    workload.native_control = SimpleNamespace(commit=submitted.append, report=report)
    recorder = _recorder(tmp_path, event_capacity=3)
    recorder.synchronizer = lambda: joins.append("join")
    with pytest.raises(RuntimeError, match="failed|confirmed"):
        run_training(workload=workload, batches=[0, 1, 2], recorder=recorder,
                     planned_steps=3, terminal_metadata=_terminal_metadata(),
                     snapshot_after_steps={3: "final"},
                     snapshot_writer=lambda **kwargs: snapshots.append(kwargs["global_step"]))
    assert submitted == [0, 1, 2]
    assert recorder._native_dense_confirmed == failure_step
    assert set(recorder._flushed_step_rows) == set(range(failure_step))
    assert not snapshots
    assert not evaluations


def test_failed_join_never_reads_native_report(tmp_path: Path) -> None:
    reads: list[int] = []
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_native_dense_report(lambda: reads.append(1))

    def fail_join():
        raise RuntimeError("join failed")

    recorder.synchronizer = fail_join
    recorder.begin_trajectory()
    with pytest.raises(RuntimeError, match="join failed"):
        recorder.end_trajectory(outcome="failed")
    assert reads == []
    assert recorder._native_dense_confirmed is None


@pytest.mark.parametrize("confirmed", [0, 2, None])
@pytest.mark.parametrize("route_failure", [False, True])
def test_worker_failure_uses_only_joined_native_evidence(
        monkeypatch, tmp_path: Path, confirmed: int | None, route_failure: bool,
        ) -> None:
    import experiments.measurements as measurements
    import experiments.runner as runner
    import experiments.training as training
    import experiments.workloads._reference as reference
    from experiments.outputs import initial_ordinary_status, load_ordinary_status
    from tests.experiments.test_runner import BASELINE, _training, _use_case

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    config = SimpleNamespace(raw={}, source_config=BASELINE,
                             experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=_use_case("moe_wikitext2"),
                                 training=_training(max_steps=3, epochs=1), cat=None)
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: SimpleNamespace(
        status=status, seed=7, device="cuda", provenance={}))
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *_args: {})
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(reference, "seed_process", lambda *_args: None)
    workload = SimpleNamespace(metadata={}, train_loader=[object()], model=SimpleNamespace(),
                               _model_provenance={"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]})
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 3)
    recorder = SimpleNamespace(_native_dense_confirmed=confirmed, _native_dense_report_bound=True)
    monkeypatch.setattr(measurements, "UnifiedMeasurements", lambda *_args, **_kwargs: recorder)
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 3)

    def fail_training(**_kwargs):
        if route_failure:
            raise measurements.MoERouteFailure(2, 0, 105)
        raise RuntimeError("native failure")

    monkeypatch.setattr(training, "run_training", fail_training)
    with pytest.raises(RuntimeError, match="native failure|MoE routing failed"):
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                          source_config=config.source_config)
    persisted = load_ordinary_status(result)
    assert persisted.state == "failed"
    assert persisted.completed_global_step == (confirmed - 1 if confirmed is not None else -1)
    assert not (result / "cat_execution_report.json").exists()


def test_snapshot_join_confirms_before_later_cleanup_failure(tmp_path: Path) -> None:
    """A later failed join cannot erase an already confirmed snapshot prefix."""
    recorder = _recorder(tmp_path, event_capacity=1)
    recorder.bind_native_dense_report(lambda: {
        "completed_global_step": 1, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.snapshot_boundary()
    assert recorder._native_dense_confirmed == 1
    assert recorder._last_flushed_completed_step == 0

    def fail_join() -> None:
        raise RuntimeError("cleanup join failed")

    recorder.synchronizer = fail_join
    with pytest.raises(RuntimeError, match="cleanup join failed"):
        recorder.end_trajectory(outcome="failed")
    assert recorder._native_dense_confirmed == 1


@pytest.mark.parametrize("boundary", ["snapshot", "metric", "temporal", "ring"])
def test_publication_rejects_device_commit_without_host_work(tmp_path: Path, boundary: str) -> None:
    """A device commit alone cannot publish a host-failed step."""
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.bind_native_dense_report(lambda: {
        "completed_global_step": 2, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1, record_work=False)
    with pytest.raises(RuntimeError, match="confirmed|incomplete|work"):
        if boundary == "snapshot":
            recorder.snapshot_boundary()
        elif boundary == "final":
            recorder.end_trajectory(outcome="completed")
        elif boundary == "metric":
            recorder.record_diagnostic_metric_row({"completed_global_step": 2})
        elif boundary == "temporal":
            recorder.materialize_temporal_losses(0, 2)
        else:
            recorder._flush_completed_prefix(2, synchronize=True)
    assert recorder._native_dense_confirmed == 1
    assert 1 not in recorder._flushed_step_rows
    assert not recorder._diagnostic_metric_rows
    if boundary in {"temporal", "ring"}:
        assert recorder._last_flushed_completed_step == 1


def test_snapshot_completion_rejects_device_only_suffix(tmp_path: Path) -> None:
    """A supplied snapshot cannot be recorded for an unconfirmed host suffix."""
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.bind_native_dense_report(lambda: {
        "completed_global_step": 2, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1, record_work=False)
    snapshot = tmp_path / "snapshots" / "candidate.pt"
    snapshot.parent.mkdir()
    snapshot.write_bytes(b"candidate")
    entry = {"source_result": "result", "producer_result": "result",
             "resolved_toml_sha256": "a" * 64, "epoch": 1, "step": 2,
             "snapshot_epoch": 1, "completed_optimizer_steps": 2,
             "path": "snapshots/candidate.pt", "byte_length": 9,
             "sha256": hashlib.sha256(b"candidate").hexdigest(), "model_state_sha256": "b" * 64}
    with pytest.raises(RuntimeError, match="confirmed"):
        recorder.record_snapshot_completion(
            entry, completed_global_step=2, checkpoint_id="epoch_1",
            cumulative_training_wall_time_seconds=1.0,
            checkpoint_artifact_completion_elapsed_seconds=0.0, runtime=None,
        )
    assert recorder._native_dense_confirmed == 1
    assert not recorder._diagnostic_metric_rows
    assert not (tmp_path / "snapshots" / "index.json").exists()


def test_route_failure_limits_native_confirmation_before_publication(tmp_path: Path) -> None:
    """A joined route failure limits even a larger native device prefix."""
    recorder = _recorder(tmp_path, event_capacity=2)
    recorder.bind_native_dense_report(lambda: {
        "completed_global_step": 2, "first_failed_step": -1,
        "runtime_error": None, "estimator_error": None,
    })
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    _record_completed_step(recorder, 1)
    recorder._language_activity_rows.append({
        "global_step": 1, "routing_status": [torch.tensor(105)],
    })
    with pytest.raises(RuntimeError, match="routing failed"):
        recorder.snapshot_boundary()
    assert recorder._native_dense_confirmed == 1
    assert recorder._last_flushed_completed_step == 1
    assert 1 not in recorder._flushed_step_rows


@pytest.mark.parametrize("bad_report", [
    None,
    {"completed_global_step": 1},
    {"completed_global_step": True, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": -1, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": 1, "first_failed_step": True, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": 1, "first_failed_step": -2, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": 1, "first_failed_step": -1, "runtime_error": "bad", "estimator_error": None},
    {"completed_global_step": 1, "first_failed_step": 1, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": 2, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": 0, "first_failed_step": -1, "runtime_error": None, "estimator_error": None},
    {"completed_global_step": 1, "first_failed_step": 0, "runtime_error": 9, "estimator_error": None},
])
def test_malformed_native_report_never_replaces_joined_confirmation(tmp_path: Path, bad_report: object) -> None:
    """A malformed report is not trustworthy completion evidence."""
    recorder = _recorder(tmp_path, event_capacity=1)
    report = {"value": {"completed_global_step": 1, "first_failed_step": -1,
                        "runtime_error": None, "estimator_error": None}}
    recorder.bind_native_dense_report(lambda: report["value"])
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.snapshot_boundary()
    report["value"] = bad_report
    with pytest.raises((RuntimeError, TypeError, AttributeError)):
        recorder.snapshot_boundary()
    assert recorder._native_dense_confirmed == 1


def test_native_report_exception_keeps_previous_confirmation(tmp_path: Path) -> None:
    """A later report exception leaves the earlier joined prefix intact."""
    recorder = _recorder(tmp_path, event_capacity=1)
    reads = 0

    def report():
        nonlocal reads
        reads += 1
        if reads > 3:
            raise RuntimeError("native report failed")
        return {"completed_global_step": 1, "first_failed_step": -1,
                "runtime_error": None, "estimator_error": None}

    recorder.bind_native_dense_report(report)
    recorder.begin_trajectory()
    _record_completed_step(recorder, 0)
    recorder.snapshot_boundary()
    with pytest.raises(RuntimeError, match="native report failed"):
        recorder.snapshot_boundary()
    assert recorder._native_dense_confirmed == 1


@pytest.mark.parametrize("failure_at", ["writer", "retention", "final"])
def test_worker_keeps_snapshot_prefix_when_cleanup_join_fails(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_at: str,
        ) -> None:
    """Real worker and recorder retain a joined prefix after a later failure."""
    import experiments.measurements as measurements
    import experiments.runner as runner
    import experiments.training as training
    import experiments.workloads._reference as reference
    from experiments.outputs import initial_ordinary_status, load_ordinary_status
    from tests.experiments.test_runner import BASELINE, _training, _use_case
    from tests.experiments.test_training_sections import _Event

    result = tmp_path / "result"
    result.mkdir()
    resolved = result / "resolved.toml"
    resolved.write_text('schema_version = "1.1"\n', encoding="utf-8")
    status = initial_ordinary_status()
    config = SimpleNamespace(raw={}, source_config=BASELINE,
                             experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=_use_case("moe_wikitext2"),
                             training=_training(max_steps=2, epochs=1), cat=None)
    monkeypatch.setattr(runner, "_verify_worker_resolved_input", lambda *_args: status)
    monkeypatch.setattr(runner, "load_toml", lambda *_args: {})
    monkeypatch.setattr(runner, "validate_resolved_config", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(runner, "_ordinary_terminal_metadata", lambda *_args: _terminal_metadata())
    monkeypatch.setattr(runner, "_ordinary_rng_record", lambda *_args: {})
    monkeypatch.setattr(runner, "_preflight_native_cuda_runtime", lambda *_args: None)
    monkeypatch.setattr(runner, "_preflight_lowrank_memory_fit", lambda *_args: None)
    monkeypatch.setattr(reference, "seed_process", lambda *_args: None)
    monkeypatch.setattr(runner, "_ordinary_event_capacity", lambda *_args: 2)
    monkeypatch.setattr(runner, "_training_batches", lambda *_args: [0, 1])
    monkeypatch.setattr(training, "_planned_optimizer_steps", lambda *_args: 2)
    workload = _Workload(planned_steps=2)
    workload._model_provenance = {"class": "SimpleNamespace", "parameters": [{}], "groups": [{}]}
    committed: list[int] = []
    workload.native_control = SimpleNamespace(
        commit=committed.append,
        report=lambda: {"completed_global_step": len(committed), "first_failed_step": -1,
                        "runtime_error": None, "estimator_error": None},
    )
    evaluations: list[int] = []
    workload.evaluator = lambda: evaluations.append(1)
    workload.snapshot_after_steps = {2 if failure_at == "final" else 1: "checkpoint"}

    def writer(**_kwargs):
        if failure_at in {"writer", "final"}:
            raise RuntimeError(f"snapshot {failure_at} failed")
        candidate = result / "snapshots" / "confirmed.pt"
        candidate.parent.mkdir()
        candidate.write_bytes(b"confirmed")
        return {"source_result": "result", "producer_result": "result",
                "resolved_toml_sha256": "a" * 64, "epoch": 1, "step": 1,
                "snapshot_epoch": 1, "completed_optimizer_steps": 1,
                "path": "snapshots/confirmed.pt", "byte_length": 9,
                "sha256": hashlib.sha256(b"confirmed").hexdigest(), "model_state_sha256": "b" * 64}

    workload.snapshot_writer = writer
    monkeypatch.setattr(runner, "_build_workload", lambda *_args, **_kwargs: workload)
    joins: list[int] = []
    recorders: list[measurements.UnifiedMeasurements] = []

    def join() -> None:
        joins.append(1)
        if len(joins) > (2 if failure_at == "retention" else 1):
            raise RuntimeError("cleanup join failed")

    class TestMeasurements(measurements.UnifiedMeasurements):
        """Use CPU timing doubles with the real recorder implementation."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, event_factory=_Event, synchronizer=join,
                             elapsed_ms=lambda _start, _end: 1.0)
            recorders.append(self)

        def _store_flushed_step(self, step):
            if failure_at == "retention":
                raise RuntimeError("snapshot retention failed")
            return super()._store_flushed_step(step)

    monkeypatch.setattr(measurements, "UnifiedMeasurements", TestMeasurements)
    with pytest.raises(RuntimeError, match=f"snapshot {failure_at} failed") as exc:
        runner.run_worker(resolved_toml=resolved, result_dir=result, evidence_mode="canonical",
                          source_config=config.source_config)
    recorder = recorders[0]
    if failure_at != "final":
        assert any("cleanup join failed" in note for note in exc.value.__notes__)
    assert load_ordinary_status(result).completed_global_step == (1 if failure_at == "final" else 0)
    assert recorder._last_flushed_completed_step == (2 if failure_at == "final" else 0)
    assert committed == ([0, 1] if failure_at == "final" else [0])
    assert not evaluations
    assert not (result / "cat_execution_report.json").exists()
    assert not (result / "snapshots" / "index.json").exists()
    assert not (result / "snapshots" / "suffix.pt").exists()
