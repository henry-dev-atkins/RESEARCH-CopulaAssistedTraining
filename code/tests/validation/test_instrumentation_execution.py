"""Host-only raw recording loop and publication tests."""

import hashlib
import json
import sys
from contextlib import nullcontext
from itertools import chain, cycle, repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from validation import case_worker


def test_raw_recorder_uses_public_diagnostic_outcome_boundary() -> None:
    """Require the raw worker adapter to use only the recorder public API."""

    class PublicRecorder:
        """Expose the recorder outcome through its supported public method."""

        def closed_diagnostic_step_outcome(self, step: int) -> str | None:
            """Return the public outcome for the requested diagnostic step."""

            assert step == 0
            return "failed"

    raw_recorder = case_worker._RawRecorder(PublicRecorder(), stream=None)

    assert raw_recorder.closed_step_outcome(0) == "failed"


class FakeRecorder:
    """Record one diagnostic member's join and reconciliation calls."""

    def __init__(self, owner: "FakeWorkload", mode: bool) -> None:
        self.owner = owner
        self.mode = mode
        self.outcome: str | None = None

    def closed_diagnostic_step_outcome(self, step: int) -> str | None:
        """Return the fake closed step outcome without reading device evidence."""

        assert step == 0
        return self.outcome

    def closed_step_outcome(self, step: int) -> str | None:
        """Expose the raw-worker adapter surface used by this fake workload."""

        return self.closed_diagnostic_step_outcome(step)

    def seal_diagnostic(self) -> None:
        """Seal the fake diagnostic recorder through its public boundary."""

        self.owner.calls.append(("seal", self.mode))

    def join_diagnostic_step(self, step: int) -> None:
        assert step == 0
        self.owner.calls.append(("end_join", self.mode))

    def release_diagnostic_slot(self, step: int) -> None:
        assert step == 0
        self.owner.calls.append(("release", self.mode))

    def reconcile_failed_diagnostic_step(self, step: int) -> dict[str, Any]:
        assert step == 0
        self.owner.calls.append(("failed_evidence", self.mode))
        return {"outcome": "failed", "error_row": [0, -1, 0, 0],
                "loss_attempted": False, "loss": None, "loss_finite": None}


class FakeWorkload:
    """Provide fixed identities, state reset and fake transaction boundaries."""

    def __init__(self, failure: BaseException | None = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.failure = failure
        self.members = 0
        self.state = 0
        self.source_identity = "fake-base-config-and-derived-32"
        self.config_identity = {"base_path": "fake-config", "base_sha256": "fake-base",
                                "derived_sha256": "fake-derived"}
        self.device_identity = "fake-device-0"
        self.body_identity = "experiments.training._run_step_transaction"

    def reset(self) -> None:
        self.calls.append(("reset", self.members))
        self.state = 0

    def new_recorder(self, section_events_enabled: bool) -> FakeRecorder:
        self.calls.append(("recorder", section_events_enabled))
        return FakeRecorder(self, section_events_enabled)

    def synchronize(self) -> None:
        self.calls.append(("pre_join", self.members))

    def run_step(self, recorder: FakeRecorder) -> None:
        self.calls.append(("body", recorder.mode))
        assert self.state == 0
        self.state = 1
        self.members += 1
        if self.failure is not None and self.members == 7:
            recorder.outcome = "failed"
            raise self.failure
        recorder.outcome = "completed"


def _input(path: Path) -> None:
    """Write the supported closed raw input to the isolated temporary directory."""

    path.write_text(json.dumps({"format_version": 1, "case": "selected_linear_rows",
                                "dimensions": {"batch": 32, "input_width": 784,
                                               "output_width": 10, "active_rows": 10,
                                               "bias": True}, "repetitions": 7}), encoding="utf-8")


def _fake_raw_boundaries(monkeypatch: pytest.MonkeyPatch, workload: FakeWorkload) -> None:
    """Replace workload, clock and legacy direct-case boundaries before execution."""

    def prepare(payload: dict[str, Any]) -> FakeWorkload:
        assert payload["repetitions"] == 7
        return workload

    def forbidden_direct_case(payload: dict[str, Any]) -> None:
        raise AssertionError("raw recording must not call the direct FLOP case")

    ticks = cycle(float(value) for value in range(100))
    def clock() -> float:
        value = next(ticks)
        workload.calls.append(("clock", value))
        return value

    monkeypatch.setattr(case_worker, "_prepare_raw_workload", prepare, raising=False)
    monkeypatch.setattr(case_worker, "case_result", forbidden_direct_case)
    monkeypatch.setattr(case_worker, "time", SimpleNamespace(perf_counter=clock))


def test_worker_writes_fixed_outputs_and_alternating_timed_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The raw loop resets all 18 members and records actual alternating modes."""

    workload = FakeWorkload()
    _fake_raw_boundaries(monkeypatch, workload)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    case_worker.run_raw_case(input_path, root)
    rows = [json.loads(line) for line in (root / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert len(rows) == 14
    modes = [True, False, False, True, True, False, False, True,
             True, False, False, True, True, False]
    assert [mode for name, mode in workload.calls if name == "body"][4:] == modes
    warmups = [mode for name, mode in workload.calls if name == "body"][:4]
    assert warmups.count(True) == warmups.count(False) == 2
    assert len([name for name, _ in workload.calls if name == "reset"]) == 18
    body_indices = [index for index, item in enumerate(workload.calls) if item[0] == "body"]
    for index in body_indices:
        start = max(position for position in range(index) if workload.calls[position][0] == "reset")
        assert [name for name, _ in workload.calls[start:index]].count("reset") == 1
        assert any(name == "pre_join" for name, _ in workload.calls[start:index])
    for index in body_indices[4:]:
        assert workload.calls[index - 1][0] == "clock"
        assert [name for name, _ in workload.calls[index + 1:index + 4]] == ["end_join", "clock", "release"]
    assert [row["mode"] for row in rows] == ["instrumented" if mode else "control" for mode in modes]
    assert [row["pair_index"] for row in rows] == [index // 2 for index in range(14)]
    assert [row["member_ordinal"] for row in rows] == [index % 2 for index in range(14)]
    assert all(row["body_identity"] == workload.body_identity and row["step_count"] == 1 for row in rows)
    assert all(row["source_identity"] == workload.source_identity for row in rows)
    assert all(row["device_identity"] == workload.device_identity for row in rows)
    assert all(row["host_seconds"] == 1.0 and row["error"] is None for row in rows)
    assert summary["untimed_executions"] == 4
    assert summary["timed_pairs"] == 7
    assert {path.name for path in root.iterdir()} == {
        "case_inputs.json", "status.json", "summary.json", "pairs.jsonl", "artifact_hashes.json"}
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "completed"


def test_raw_success_status_published_after_hashes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """The completed status is published last and matches the saved inventory."""

    workload = FakeWorkload()
    _fake_raw_boundaries(monkeypatch, workload)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    writes: list[str] = []
    original_json = case_worker.write_json_atomic
    original_atomic = case_worker.write_atomic

    def observed_json(path: Path, value: Any) -> Any:
        result = original_json(path, value)
        writes.append(path.name)
        return result

    def observed_atomic(path: Path, data: bytes) -> Any:
        if path == root / "pairs.jsonl":
            assert not path.exists()
            writes.append(path.name)
            return original_atomic(path, data)
        assert path == root / "status.json"
        assert not path.exists()
        assert (root / "artifact_hashes.json").is_file()
        result = original_atomic(path, data)
        writes.append(path.name)
        return result

    monkeypatch.setattr(case_worker, "write_json_atomic", observed_json)
    monkeypatch.setattr(case_worker, "write_atomic", observed_atomic)
    assert case_worker.run_raw_case(input_path, root) == root
    assert writes == ["case_inputs.json", "pairs.jsonl", "summary.json",
                      "artifact_hashes.json", "status.json"]
    assert {path.name for path in root.iterdir()} == {
        "case_inputs.json", "pairs.jsonl", "summary.json", "artifact_hashes.json", "status.json"}
    status_bytes = (root / "status.json").read_bytes()
    status = json.loads(status_bytes)
    assert status["state"] == "completed" and status["pass"] is True
    assert status_bytes == json.dumps(status, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    inventory = json.loads((root / "artifact_hashes.json").read_bytes())
    rows = inventory["artifacts"]
    expected = {"case_inputs.json", "pairs.jsonl", "summary.json", "status.json"}
    assert len(rows) == len(expected)
    assert {row["path"] for row in rows} == expected
    for row in rows:
        data = (root / row["path"]).read_bytes()
        assert row["byte_length"] == len(data)
        assert row["sha256"] == hashlib.sha256(data).hexdigest()


def test_raw_member_failure_preserves_prior_rows_and_primary_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed measured member preserves prior rows and its original exception."""

    primary = RuntimeError("transaction failure")
    workload = FakeWorkload(primary)
    _fake_raw_boundaries(monkeypatch, workload)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    rows = [json.loads(line) for line in (root / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert [row["pair_index"] for row in rows] == [0, 0, 1]
    assert rows[0]["error"] is None and rows[1]["error"] is None
    assert "transaction failure" in rows[2]["error"]
    assert rows[2]["mode"] == "control"
    assert ("failed_evidence", False) in workload.calls
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"
    if (root / "summary.json").exists():
        assert not json.loads((root / "summary.json").read_text(encoding="utf-8"))["pass"]


class FaultRecorder(FakeRecorder):
    """Inject one failure at a selected measured member's recorder boundary."""

    def join_diagnostic_step(self, step: int) -> None:
        super().join_diagnostic_step(step)
        if self.owner.members == 7 and self.owner.join_error is not None:
            raise self.owner.join_error

    def release_diagnostic_slot(self, step: int) -> None:
        super().release_diagnostic_slot(step)
        if self.owner.members == 7 and self.owner.release_error is not None:
            raise self.owner.release_error


class FaultWorkload(FakeWorkload):
    """Provide independent transaction, join and release failures."""

    def __init__(self, *, failure: BaseException | None = None,
                 join_error: BaseException | None = None,
                 release_error: BaseException | None = None) -> None:
        super().__init__(failure)
        self.join_error = join_error
        self.release_error = release_error

    def new_recorder(self, section_events_enabled: bool) -> FaultRecorder:
        self.calls.append(("recorder", section_events_enabled))
        return FaultRecorder(self, section_events_enabled)


class FakeStream:
    """Record finite stream joins and optionally raise a configured failure."""

    def __init__(self, calls: list[tuple[str, Any]], error: BaseException | None = None) -> None:
        self.calls = calls
        self.error = error

    def synchronize(self) -> None:
        self.calls.append(("stream_join", self))
        if self.error is not None:
            raise self.error


def _exception_retains(primary: BaseException, target: Any) -> bool:
    """Check direct and owner-held references without depending on an owner name."""

    pending = list(vars(primary).values())
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if value is target:
            return True
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set)):
            pending.extend(value)
        elif hasattr(value, "__dict__") and not isinstance(value, BaseException):
            pending.extend(vars(value).values())
    return False


def _failure_rows(root: Path) -> list[dict[str, Any]]:
    """Read the two preceding successful members and the failed member."""

    rows = [json.loads(line) for line in (root / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert [row["pair_index"] for row in rows] == [0, 0, 1]
    assert rows[0]["error"] is None and rows[1]["error"] is None
    assert rows[2]["error"] is not None
    return rows


def test_raw_closed_failed_step_join_failure_preserves_primary(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A failed join cannot produce device evidence or release."""

    primary = RuntimeError("transaction failure")
    join_error = RuntimeError("failed step join failure")
    workload = FaultWorkload(failure=primary, join_error=join_error)
    _fake_raw_boundaries(monkeypatch, workload)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    rows = _failure_rows(root)
    assert "transaction failure" in rows[2]["error"]
    assert any("failed step join failure" in note for note in rows[2]["secondary_errors"])
    assert "failed_evidence" not in rows[2]
    assert workload.calls[-1] == ("end_join", False)
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


@pytest.mark.parametrize("failure_kind", ["zero_duration", "nonfinite_duration", "release"])
def test_raw_completed_step_failure_does_not_reconcile_as_failed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_kind: str
        ) -> None:
    """A completed step with a timing or release error is not a failed step."""

    release_error = RuntimeError("release failure")
    workload = FaultWorkload(release_error=release_error if failure_kind == "release" else None)
    _fake_raw_boundaries(monkeypatch, workload)
    if failure_kind != "release":
        last = float("nan") if failure_kind == "nonfinite_duration" else 4.0
        ticks = chain([0.0, 1.0, 2.0, 3.0, 4.0, last], repeat(last))
        monkeypatch.setattr(case_worker.time, "perf_counter", lambda: next(ticks))
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises((RuntimeError, ValueError)) as caught:
        case_worker.run_raw_case(input_path, root)
    if failure_kind == "release":
        assert caught.value is release_error
    rows = _failure_rows(root)
    assert "failed_evidence" not in rows[2]
    assert not any(name == "failed_evidence" for name, _ in workload.calls)
    expected_releases = 7 if failure_kind == "release" else 6
    assert sum(name == "release" for name, _ in workload.calls) == expected_releases
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


def test_raw_failed_join_never_reads_evidence_or_releases(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A failed join remains primary and cannot authorise evidence reads."""

    primary = RuntimeError("join failure")
    workload = FaultWorkload(join_error=primary)
    _fake_raw_boundaries(monkeypatch, workload)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    rows = _failure_rows(root)
    assert "join failure" in rows[2]["error"]
    assert "failed_evidence" not in rows[2]
    assert workload.calls[-1] == ("end_join", False)
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"


def test_raw_publication_failure_preserves_primary_and_prior_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A failed status write remains secondary to the transaction exception."""

    primary = RuntimeError("transaction failure")
    publication = OSError("status publication failure")
    workload = FaultWorkload(failure=primary)
    _fake_raw_boundaries(monkeypatch, workload)
    write_bytes = case_worker.write_atomic

    def fail_status(path: Path, payload: bytes) -> None:
        if path.name == "status.json":
            raise publication
        write_bytes(path, payload)

    monkeypatch.setattr(case_worker, "write_atomic", fail_status)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    notes = BaseException.__getattribute__(primary, "__notes__")
    assert any("status publication failure" in note for note in notes)
    rows = _failure_rows(root)
    assert "transaction failure" in rows[2]["error"]
    assert not (root / "status.json").exists()
    assert not json.loads((root / "summary.json").read_text(encoding="utf-8"))["pass"]


@pytest.mark.parametrize("join_fails", [False, True])
def test_raw_failure_without_closed_pending_step_joins_stream(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, join_fails: bool
        ) -> None:
    """A missing closed step requires a sealed stream join without evidence reads."""

    primary = RuntimeError("body before step close")
    join_error = RuntimeError("stream join failed")
    workload = FaultWorkload(failure=primary)
    stream = FakeStream(workload.calls, join_error if join_fails else None)

    class NoPendingRecorder(FakeRecorder):
        def closed_step_outcome(self, step: int) -> None:
            assert step == 0
            return None

        def join_diagnostic_step(self, step: int) -> None:
            raise AssertionError("no closed pending step")

        def join_diagnostic_stream(self) -> None:
            self.owner.calls.append(("seal", self.mode))
            stream.synchronize()

        def reconcile_failed_diagnostic_step(self, step: int) -> dict[str, Any]:
            raise AssertionError("no device evidence may be read")

        def release_diagnostic_slot(self, step: int) -> None:
            raise AssertionError("no pending slot may be released")

    def make_recorder(mode: bool) -> FakeRecorder:
        if workload.members == 6:
            return NoPendingRecorder(workload, mode)
        return FakeRecorder(workload, mode)

    _fake_raw_boundaries(monkeypatch, workload)
    monkeypatch.setattr(workload, "new_recorder", make_recorder)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    row = _failure_rows(root)[2]
    assert workload.calls[-2:] == [("seal", False), ("stream_join", stream)]
    assert row["step_outcome"] == "no_closed_pending_step"
    assert "failed_evidence" not in row
    assert row["stream_join"] == ("unknown" if join_fails else "completed")
    if join_fails:
        assert any("stream join failed" in note for note in primary.__notes__)


@pytest.mark.parametrize("failure_kind", ["end_clock", "zero_duration", "negative_duration",
                                          "nonfinite_duration", "positive_infinity", "negative_infinity",
                                          "release"])
def test_raw_completed_step_later_failures_remain_distinct(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_kind: str
        ) -> None:
    """A completed step remains completed after timing or release fails."""

    primary = RuntimeError(failure_kind)
    workload = FaultWorkload(release_error=primary if failure_kind == "release" else None)
    _fake_raw_boundaries(monkeypatch, workload)
    if failure_kind != "release":
        ticks = iter([0.0, 1.0, 2.0, 3.0, 4.0])
        def clock() -> float:
            value = next(ticks, None)
            if value is not None:
                return value
            if failure_kind == "end_clock":
                raise primary
            return {"zero_duration": 4.0, "negative_duration": 3.0,
                    "nonfinite_duration": float("nan"), "positive_infinity": float("inf"),
                    "negative_infinity": float("-inf")}[failure_kind]
        monkeypatch.setattr(case_worker.time, "perf_counter", clock)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises((RuntimeError, ValueError)) as caught:
        case_worker.run_raw_case(input_path, root)
    if failure_kind in {"end_clock", "release"}:
        assert caught.value is primary
    row = _failure_rows(root)[2]
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    strict_rows = [json.loads(line, parse_constant=reject_constant)
                   for line in (root / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert strict_rows[2] == row
    for name in ("case_inputs.json", "summary.json", "status.json", "artifact_hashes.json"):
        json.loads((root / name).read_text(encoding="utf-8"), parse_constant=reject_constant)
    assert row["step_outcome"] == "completed"
    assert row["failure_phase"] == ("release" if failure_kind == "release"
                                    else "end_clock" if failure_kind == "end_clock"
                                    else "duration_validation")
    assert "failed_evidence" not in row
    assert not any(name == "failed_evidence" for name, _ in workload.calls)
    assert sum(name == "release" for name, _ in workload.calls) == (7 if failure_kind == "release" else 6)
    if failure_kind == "release":
        assert row["release_outcome"] == "unknown"
    if failure_kind == "zero_duration":
        assert row["host_seconds"] == 0.0
    elif failure_kind == "negative_duration":
        assert row["host_seconds"] == -1.0
    elif failure_kind in {"nonfinite_duration", "positive_infinity", "negative_infinity"}:
        assert row["host_seconds"] is None
        assert row["duration_error"] == {"nonfinite_duration": "nan", "positive_infinity": "+inf",
                                         "negative_infinity": "-inf"}[failure_kind]


@pytest.mark.parametrize("scenario", ["body_summary", "body_status", "success_summary_status"])
def test_raw_publication_failure_preserves_primary_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
        ) -> None:
    """Publication errors never replace an earlier member or publication error."""

    body_error = RuntimeError("member failed")
    publication = OSError("summary publication failed")
    status_error = OSError("failure status failed")
    workload = FaultWorkload(failure=body_error if scenario.startswith("body_") else None)
    _fake_raw_boundaries(monkeypatch, workload)
    real_write = case_worker.write_json_atomic
    real_write_bytes = case_worker.write_atomic
    attempted: list[str] = []

    def fail_publication(path: Path, payload: Any) -> None:
        attempted.append(path.name)
        if (path.name == "summary.json" and scenario != "body_status"
                and attempted.count("summary.json") == 1):
            raise publication
        real_write(path, payload)

    def fail_status(path: Path, payload: bytes) -> None:
        attempted.append(path.name)
        if (path.name == "status.json" and json.loads(payload)["state"] == "failed"
                and scenario != "body_summary"):
            raise status_error
        real_write_bytes(path, payload)

    monkeypatch.setattr(case_worker, "write_json_atomic", fail_publication)
    monkeypatch.setattr(case_worker, "write_atomic", fail_status)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises((RuntimeError, OSError)) as caught:
        case_worker.run_raw_case(input_path, root)
    expected = body_error if scenario.startswith("body_") else publication
    assert caught.value is expected
    expected_secondary = "summary publication failed" if scenario == "body_summary" else "failure status failed"
    assert any(expected_secondary in note for note in expected.__notes__)
    assert "summary.json" in attempted
    if scenario != "body_summary":
        assert "status.json" in attempted
    if (root / "status.json").exists():
        assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] != "completed"


@pytest.mark.parametrize("phase", ["setup", "pre_join"])
def test_raw_setup_failure_retains_owner_on_unknown_join(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
        ) -> None:
    """A failed setup or pre-join keeps acquired resources on the primary error."""

    primary = RuntimeError(f"{phase} failure")
    secondary = RuntimeError("cleanup join failure")
    workload = FaultWorkload()
    stream = FakeStream(workload.calls, secondary if phase == "setup" else primary)
    workload.stream = stream
    _fake_raw_boundaries(monkeypatch, workload)
    if phase == "setup":
        def reset() -> None:
            workload.calls.append(("setup_submission", stream))
            raise primary
        def synchronize() -> None:
            stream.synchronize()
        monkeypatch.setattr(workload, "reset", reset)
    else:
        def synchronize() -> None:
            stream.synchronize()
    monkeypatch.setattr(workload, "synchronize", synchronize)
    input_path = tmp_path / "input.json"
    _input(input_path)
    with pytest.raises(RuntimeError) as caught:
        case_worker.run_raw_case(input_path, tmp_path / "out")
    assert caught.value is primary
    assert _exception_retains(primary, workload)
    assert _exception_retains(primary, stream)
    assert workload.stream is stream
    assert sum(name == "stream_join" for name, _ in workload.calls) == 1
    assert not any(name in {"body", "release", "failed_evidence"} for name, _ in workload.calls)
    if phase == "setup":
        assert any("cleanup join failure" in note for note in primary.__notes__)


def test_raw_instrumentation_uses_bounded_case_worker(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """Raw instrumentation delegates CUDA ownership to one bounded fresh worker."""

    from validation import instrumentation

    captured: dict[str, Any] = {}

    def worker(command: list[str], **kwargs: Any) -> None:
        captured.update(command=command, kwargs=kwargs)
        root = Path(command[command.index("--raw") - 1])
        for name in ("case_inputs.json", "status.json", "summary.json", "pairs.jsonl", "artifact_hashes.json"):
            (root / name).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(instrumentation, "run_bounded", worker)
    summary = instrumentation.run_raw_instrumentation(
        instrumentation.RAW_CASE,
        dimensions=instrumentation.RAW_DIMENSIONS.copy(),
        repetitions=7,
        output_root=tmp_path / "out",
    )

    command = captured["command"]
    assert command[1:4] == ["-m", "validation.case_worker", str((tmp_path / "out" / "worker_input.json").resolve())]
    assert command[-1] == "--raw"
    assert captured["kwargs"]["check"] is True
    assert captured["kwargs"]["timeout_seconds"] == instrumentation.DEFAULT_INSTRUMENTATION_WORKER_TIMEOUT_SECONDS
    assert summary.name == "summary.json"


@pytest.mark.parametrize("phase", ["construction", "canonical_join"])
def test_raw_canonical_failure_retains_owner_on_unknown_join(
        monkeypatch: pytest.MonkeyPatch, phase: str
        ) -> None:
    """Canonical setup retains its acquired resources when stream completion is unknown."""

    from experiments.workloads import _reference, mnist

    primary = RuntimeError(f"canonical {phase} failure")
    secondary = RuntimeError("canonical cleanup join failure")
    calls: list[tuple[str, Any]] = []
    stream = FakeStream(calls, secondary if phase == "construction" else primary)
    cuda = SimpleNamespace(current_device=lambda: 0, get_device_name=lambda device: "fake",
                           Stream=lambda: stream, stream=lambda selected: nullcontext())
    monkeypatch.setattr(_reference, "seed_process", lambda config: None)

    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.device = SimpleNamespace(type="cpu")

        def flatten(self, start: int) -> "FakeTensor":
            assert start == 1
            return FakeTensor((32, 784))

        def detach(self) -> "FakeTensor":
            return self

        def clone(self) -> "FakeTensor":
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, Tensor=FakeTensor))
    model = SimpleNamespace(
        linear=SimpleNamespace(weight=FakeTensor((10, 784)), bias=FakeTensor((10,))),
        state_dict=lambda: {"weight": FakeTensor((10, 784))},
        named_parameters=lambda: [], training=True,
    )
    canonical = SimpleNamespace(cat_step=None, optimiser=None, model=model,
                                train_loader=[(FakeTensor((32, 1, 28, 28)), FakeTensor((32,)))])

    def build(config: Any) -> Any:
        calls.append(("canonical_submission", stream))
        if phase == "construction":
            raise primary
        return canonical

    monkeypatch.setattr(mnist, "build_mnist_workload", build)
    with pytest.raises(RuntimeError) as caught:
        case_worker._RawWorkload(object(), {"source": "fake"}, config_identity={"base_path": "fake"})
    assert caught.value is primary
    assert _exception_retains(primary, stream)
    if phase == "canonical_join":
        assert _exception_retains(primary, canonical)
    else:
        assert any("canonical cleanup join failure" in note for note in primary.__notes__)
    assert [name for name, _ in calls] == ["canonical_submission", "stream_join"]


def test_raw_hash_failure_cannot_publish_completed_status(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """Hash failure and failed failure-status publication cannot leave completion."""

    primary = OSError("hash publication failure")
    secondary = OSError("failed status publication failure")
    workload = FakeWorkload()
    _fake_raw_boundaries(monkeypatch, workload)
    write_bytes = case_worker.write_atomic
    write_hashes = case_worker._write_hashes
    status_attempts: list[str] = []
    hash_attempts = 0

    def fail_hashes(root: Path, *, status_bytes: bytes | None = None) -> None:
        nonlocal hash_attempts
        hash_attempts += 1
        if hash_attempts == 1:
            raise primary
        write_hashes(root, status_bytes=status_bytes)

    def fail_failed_status(path: Path, payload: bytes) -> None:
        if path.name == "status.json":
            state = json.loads(payload)["state"]
            status_attempts.append(state)
            if state == "failed":
                raise secondary
        write_bytes(path, payload)

    monkeypatch.setattr(case_worker, "_write_hashes", fail_hashes)
    monkeypatch.setattr(case_worker, "write_atomic", fail_failed_status)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(OSError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    assert "failed" in status_attempts
    assert any("failed status publication failure" in note for note in primary.__notes__)
    status_path = root / "status.json"
    assert not status_path.exists() or json.loads(status_path.read_text(encoding="utf-8"))["state"] != "completed"


@pytest.mark.parametrize("replace", [False, True])
def test_raw_status_error_after_replace_reports_unknown(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace: bool
        ) -> None:
    """A final status write error preserves uncertain publication and its files."""

    from experiments.outputs import write_atomic

    primary = OSError("final status write failed")
    workload = FakeWorkload()
    _fake_raw_boundaries(monkeypatch, workload)
    root = tmp_path / "out"
    input_path = tmp_path / "input.json"
    _input(input_path)
    writes: list[str] = []
    saved: dict[str, bytes] = {}
    write_json = case_worker.write_json_atomic

    def observed_json(path: Path, payload: Any) -> Any:
        writes.append(path.name)
        return write_json(path, payload)

    def fail_status_write(path: Path, payload: bytes) -> Any:
        path = Path(path)
        writes.append(path.name)
        if path.name != "status.json":
            return write_atomic(path, payload)
        assert json.loads(payload)["state"] == "completed"
        saved["status"] = payload
        saved["hashes"] = (root / "artifact_hashes.json").read_bytes()
        if replace:
            path.write_bytes(payload)
        raise primary

    monkeypatch.setattr(case_worker, "write_json_atomic", observed_json)
    monkeypatch.setattr(case_worker, "write_atomic", fail_status_write, raising=False)
    with pytest.raises(OSError) as caught:
        case_worker.run_raw_case(input_path, root)
    assert caught.value is primary
    assert any("unknown" in note.lower() and "status" in note.lower()
               for note in getattr(primary, "__notes__", []))
    assert writes[-1] == "status.json"
    assert writes.count("status.json") == 1
    assert (root / "artifact_hashes.json").read_bytes() == saved["hashes"]
    status_path = root / "status.json"
    if replace:
        assert status_path.read_bytes() == saved["status"]
        assert json.loads(status_path.read_bytes())["state"] == "completed"
    else:
        assert not status_path.exists()


def test_raw_source_and_config_identities_are_distinct(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """Actual source identities and both config identities are recorded separately."""

    from experiments import config, outputs

    source_path = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    base_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    resolved = config.load_toml(source_path)
    derived = {**resolved, "data": {**resolved["data"], "batch_size": 32}}
    derived_digest = hashlib.sha256(json.dumps(derived, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    python_digest = "1" * 64
    native_digest = "2" * 64
    patterns_seen: list[tuple[str, ...]] = []
    constructed: list[FakeWorkload] = []

    def hash_tree(root: Path, patterns: Any) -> str:
        patterns_seen.append(tuple(patterns))
        return python_digest if any(".py" in pattern for pattern in patterns) else native_digest

    def construct(*args: Any, **kwargs: Any) -> FakeWorkload:
        workload = FakeWorkload()
        workload.source_identity = args[1]
        workload.config_identity = kwargs["config_identity"]
        constructed.append(workload)
        return workload

    monkeypatch.setattr(outputs, "_hash_tree", hash_tree)
    monkeypatch.setattr(case_worker, "_RawWorkload", construct)
    monkeypatch.setattr(case_worker, "time", SimpleNamespace(perf_counter=cycle([0.0, 1.0]).__next__))
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    case_worker.run_raw_case(input_path, root)
    assert len(constructed) == 1
    evidence = (root / "pairs.jsonl").read_text(encoding="utf-8") + (root / "summary.json").read_text(encoding="utf-8")
    for digest in (base_digest, derived_digest, python_digest, native_digest):
        assert digest in evidence
    assert any("src/**/*.py" in patterns for patterns in patterns_seen)
    assert any(any(pattern.endswith(".cu") for pattern in patterns) for patterns in patterns_seen)


def test_raw_numpy_rng_restored_after_member_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Canonical NumPy state is restored after each member and recorder construction."""

    import numpy as np
    import torch
    import experiments.training as training
    import experiments.workloads._reference as reference
    import experiments.workloads.mnist as mnist
    import experiments.measurements as measurements

    rng = {"value": 7}
    calls: list[str] = []

    def consume(label: str) -> None:
        rng["value"] += 1
        calls.append(label)

    def get_state() -> int:
        calls.append("capture")
        return rng["value"]

    def set_state(value: int) -> None:
        rng["value"] = value
        calls.append("restore")

    class Stream:
        def synchronize(self) -> None:
            pass

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(784, 10)

    def build(config: Any) -> Any:
        consume("workload")
        model = Model()
        optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, foreach=False, fused=False)
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
            optimiser.state[parameter]["momentum_buffer"] = torch.zeros_like(parameter)
        optimiser.cat_parameter_gradients = tuple(p.grad for p in model.parameters())
        return SimpleNamespace(model=model, cat_step=None, optimiser=optimiser, bind_recorder=None,
                               train_loader=[(torch.zeros((32, 1, 28, 28)), torch.zeros(32))])

    class Recorder:
        def __init__(self, **kwargs: Any) -> None:
            consume("recorder")

        def begin_diagnostic(self) -> None:
            pass

    monkeypatch.setattr(np.random, "get_state", get_state)
    monkeypatch.setattr(np.random, "set_state", set_state)
    monkeypatch.setattr(reference, "seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "build_mnist_workload", build)
    monkeypatch.setattr(training, "resolve_training_step", lambda *args: object())
    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fake")
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda state: None)
    raw = case_worker._RawWorkload(object(), {"source": "fake"}, config_identity={"base_path": "fake"})
    canonical_state = rng["value"]
    assert calls[-1] == "capture"
    for mode in (True, False):
        raw.reset()
        raw.new_recorder(mode)
        assert rng["value"] == canonical_state
        assert calls[-3:] == ["workload", "recorder", "restore"]
        consume("transaction")


def test_raw_missing_required_source_fails_before_member(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A nonempty source hash cannot hide a missing transaction source file."""

    from experiments import config, outputs

    missing = Path(case_worker.__file__).resolve().parents[1] / "experiments" / "training.py"
    original_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: False if path == missing else original_is_file(path))
    monkeypatch.setattr(outputs, "_hash_tree", lambda root, patterns: "a" * 64)
    resolved = {"data": {"batch_size": 256, "num_workers": 0}}
    monkeypatch.setattr(config, "load_toml", lambda source: resolved)
    monkeypatch.setattr(config, "resolve_extends", lambda source, data: data)
    monkeypatch.setattr(config, "validate_resolved_config", lambda data, source_config: SimpleNamespace(
        data=SimpleNamespace(num_workers=0), cat=None))
    constructed: list[bool] = []

    def construct(*args: Any, **kwargs: Any) -> FakeWorkload:
        constructed.append(True)
        return FakeWorkload()

    monkeypatch.setattr(case_worker, "_RawWorkload", construct)
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError, match="(?i)(source|identity)"):
        case_worker.run_raw_case(input_path, root)
    assert not constructed
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"
    assert not (root / "pairs.jsonl").read_text(encoding="utf-8").strip()


@pytest.mark.parametrize("domain", ["python", "numpy", "torch_cpu", "cuda"])
def test_raw_rng_restore_mismatch_fails_before_timing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, domain: str
        ) -> None:
    """A silently incorrect RNG restore blocks the member before timing or body."""

    import numpy as np
    import torch
    import experiments.training as training
    import experiments.workloads.mnist as mnist
    import experiments.measurements as measurements

    states: dict[str, Any] = {
        "python": (3, (1, 2, 3), None),
        "numpy": ("MT19937", np.array([1, 2], dtype=np.uint32), 0, 0, 0.0),
        "torch_cpu": torch.tensor([1, 2], dtype=torch.uint8),
        "cuda": [torch.tensor([3, 4], dtype=torch.uint8)],
    }
    different: dict[str, Any] = {
        "python": (3, (1, 2, 4), None),
        "numpy": ("MT19937", np.array([1, 3], dtype=np.uint32), 0, 0, 0.0),
        "torch_cpu": torch.tensor([1, 3], dtype=torch.uint8),
        "cuda": [torch.tensor([3, 5], dtype=torch.uint8)],
    }
    current = dict(states)
    restores: list[str] = []

    def restore(name: str, value: Any) -> None:
        restores.append(name)
        current[name] = different[name] if name == domain else value

    monkeypatch.setattr(case_worker, "random", SimpleNamespace(
        getstate=lambda: current["python"], setstate=lambda value: restore("python", value)))
    monkeypatch.setattr(np.random, "get_state", lambda: current["numpy"])
    monkeypatch.setattr(np.random, "set_state", lambda value: restore("numpy", value))
    monkeypatch.setattr(torch, "get_rng_state", lambda: current["torch_cpu"])
    monkeypatch.setattr(torch, "set_rng_state", lambda value: restore("torch_cpu", value))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: current["cuda"])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda value: restore("cuda", value))

    class Stream:
        def synchronize(self) -> None:
            pass

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(7850))

    def build(config: Any) -> Any:
        model = Model()
        optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, foreach=False, fused=False)
        model.parameter.grad = torch.zeros_like(model.parameter)
        optimiser.state[model.parameter]["momentum_buffer"] = torch.zeros_like(model.parameter)
        optimiser.cat_parameter_gradients = (model.parameter.grad,)
        return SimpleNamespace(model=model, cat_step=None, optimiser=optimiser, bind_recorder=None)

    class Recorder:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def begin_diagnostic(self) -> None:
            pass

        def seal_diagnostic(self) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(mnist, "build_mnist_workload", build)
    monkeypatch.setattr(training, "resolve_training_step", lambda *args: object())
    monkeypatch.setattr(measurements, "UnifiedMeasurements", Recorder)
    raw = case_worker._RawWorkload.__new__(case_worker._RawWorkload)
    raw.config = object()
    raw.batch = (torch.zeros((32, 1, 28, 28)), torch.zeros(32))
    raw.model_state = {"parameter": torch.zeros(7850)}
    raw.gradients = {"parameter": torch.zeros(7850)}
    raw.training = True
    raw.python_rng = states["python"]
    raw.numpy_rng = states["numpy"]
    raw.cpu_rng = states["torch_cpu"]
    raw.cuda_rng = states["cuda"]
    raw.source_identity = {"source": "fake"}
    raw.config_identity = {"base_path": "fake"}
    raw.body_identity = "fake-body"
    raw.device_identity = "fake-device"
    body_calls: list[bool] = []
    clock_calls: list[bool] = []
    monkeypatch.setattr(raw, "run_step", lambda recorder: body_calls.append(True))
    monkeypatch.setattr(case_worker, "_prepare_raw_workload", lambda payload: raw)
    monkeypatch.setattr(case_worker, "time", SimpleNamespace(perf_counter=lambda: clock_calls.append(True) or 0.0))
    input_path = tmp_path / "input.json"
    _input(input_path)
    root = tmp_path / "out"
    with pytest.raises(RuntimeError, match="(?i)(rng|random)"):
        case_worker.run_raw_case(input_path, root)
    assert domain in restores
    assert not body_calls and not clock_calls
    assert json.loads((root / "status.json").read_text(encoding="utf-8"))["state"] == "failed"
