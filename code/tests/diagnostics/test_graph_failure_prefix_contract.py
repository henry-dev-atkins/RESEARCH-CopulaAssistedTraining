"""Host-only checks for graph failure-prefix publication and inspection."""

import builtins
import copy
import importlib.util
import io
import json
import math
import os
import socket
import subprocess
import tomllib
from pathlib import Path

import pytest
import torch

from diagnostics import graph_scaling as graph
from experiments.outputs import _os_path

_spec = importlib.util.spec_from_file_location("graph_prefix_test_helpers", Path(__file__).with_name("test_graph_scaling.py"))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
graph_host_boundaries = _helpers.graph_host_boundaries


@pytest.fixture(autouse=True)
def graph_host_release_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow host-only graph fixtures to exercise contracts on development profiles."""

    prepared_identity = {
        "binary_path": str(Path.cwd() / "temp" / "graph_host_fixture.pyd"),
        "binary_sha256": "1" * 64,
        "manifest_sha256": "2" * 64,
        "source_digest": "3" * 64,
        "toolchain_digest": "4" * 64,
        "build_identity_digest": "5" * 64,
    }
    monkeypatch.setattr(graph, "_graph_prepared_identity", lambda: dict(prepared_identity))
    monkeypatch.setattr(_helpers.graph_scaling, "_graph_prepared_identity", lambda: dict(prepared_identity))
    monkeypatch.setattr(graph, "_graph_gpu_identity", lambda: {})
    monkeypatch.setattr(graph, "_graph_gpu_environment_identity", lambda: {})


@pytest.fixture
def graph_host_forbidden_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the imported graph harness on host-only boundaries."""

    def forbidden(*args: object, **kwargs: object) -> None:
        """Reject external work during host boundary checks."""

        raise AssertionError("graph host test reached a forbidden boundary")

    helper_graph = _helpers.graph_scaling
    prepared_identity = {
        "binary_path": str(Path.cwd() / "temp" / "graph_host_fixture.pyd"),
        "binary_sha256": "1" * 64,
        "manifest_sha256": "2" * 64,
        "source_digest": "3" * 64,
        "toolchain_digest": "4" * 64,
        "build_identity_digest": "5" * 64,
    }
    for module in (graph, helper_graph):
        monkeypatch.setattr(module, "collect_source_identity", lambda **_kwargs: {
            "git_commit": "test-revision", "python_sources_sha256": "a" * 64,
        })
        monkeypatch.setattr(module, "_graph_prepared_identity", lambda: dict(prepared_identity))
        monkeypatch.setattr(module, "_graph_gpu_identity", lambda: {})
        monkeypatch.setattr(module, "_graph_gpu_environment_identity", lambda: {})
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(torch.ops, "load_library", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


@pytest.mark.parametrize("route", ["training", "publication", "parent"])
@pytest.mark.parametrize("boundary", ["late_rows", "status_read", "status_decode", "status_validate",
                                        "rows_validation_read", "rows_decode", "rows_validate",
                                        "rows_materialise_read"])
def test_comparison_input_failure_boundary(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                           monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str,
                                           boundary: str) -> None:
    """A late confirmed-row read failure is unavailable rather than invalid summary evidence."""
    _, state, result = graph_host_boundaries
    verifier = graph._verify_graph_failure_summary
    rows = graph._read_committed_graph_rows
    inside = False
    reached = False
    verifier_called = False
    status_reads = 0
    row_reads = 0
    active = False
    primary = RuntimeError("primary injected failure")
    saved: dict[str, object] = {}

    def read_rows(*args: object, **kwargs: object) -> object:
        assert not inside, "verifier reopened committed rows"
        return rows(*args, **kwargs)

    def verify(*args: object, **kwargs: object) -> object:
        nonlocal inside, verifier_called, reached
        verifier_called = True
        if boundary == "late_rows":
            reached = True
        inside = True
        try:
            return verifier(*args, **kwargs)
        finally:
            inside = False

    monkeypatch.setattr(graph, "_read_committed_graph_rows", read_rows)
    monkeypatch.setattr(graph, "_verify_graph_failure_summary", verify)
    original_read = Path.read_text
    original_open = builtins.open
    original_loads = json.loads
    original_status_validate = graph._validate_graph_status_payload
    original_row_validate = graph._validate_graph_row

    def read(path: Path, *args: object, **kwargs: object) -> str:
        nonlocal reached, status_reads
        assert not (inside and path.name in {"status.json", "steps.jsonl"}), "verifier reopened comparison inputs"
        if active and not verifier_called and path.name == "status.json":
            status_reads += 1
        if active and not reached and path.name == "status.json" and boundary in {"status_read", "status_decode"}:
            reached = True
            if boundary == "status_read":
                raise RuntimeError("input inspection failed")
            return "{"
        return original_read(path, *args, **kwargs)

    def open_file(path: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        nonlocal reached, row_reads
        if inside and isinstance(path, (str, os.PathLike)):
            assert Path(path).name != "steps.jsonl", "verifier reopened committed rows"
        if (active and not verifier_called and isinstance(path, (str, os.PathLike))
                and Path(path).name == "steps.jsonl" and mode in {"r", "rb"}):
            row_reads += 1
        if (active and not reached and isinstance(path, (str, os.PathLike)) and Path(path).name == "steps.jsonl" and
                boundary in {"rows_validation_read", "rows_materialise_read"} and mode == "rb"):
            reached = True
            raise RuntimeError("input inspection failed")
        return original_open(path, mode, *args, **kwargs)

    def loads(value: object, *args: object, **kwargs: object) -> object:
        nonlocal reached
        if active and not reached and boundary == "rows_decode" and isinstance(value, bytes) and value.startswith(b"{"):
            reached = True
            raise json.JSONDecodeError("input inspection failed", "{", 1)
        return original_loads(value, *args, **kwargs)

    def validate_status(*args: object, **kwargs: object) -> object:
        nonlocal reached
        if active and not reached and boundary == "status_validate":
            reached = True
            raise RuntimeError("input inspection failed")
        return original_status_validate(*args, **kwargs)

    def validate_row(*args: object, **kwargs: object) -> object:
        nonlocal reached
        if active and not reached and boundary == "rows_validate":
            reached = True
            raise RuntimeError("input inspection failed")
        return original_row_validate(*args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(builtins, "open", open_file)
    monkeypatch.setattr(json, "loads", loads)
    monkeypatch.setattr(graph, "_validate_graph_status_payload", validate_status)
    monkeypatch.setattr(graph, "_validate_graph_row", validate_row)
    if route == "parent":
        _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
        def launch(**kwargs: object) -> None:
            nonlocal active
            directory = kwargs["result_dir"]
            _helpers._write_fake_graph_worker_result(directory, kwargs["source_config"], kwargs["resolved_sha256"])
            status_path = Path(_os_path(directory / "status.json"))
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status.update(state="failed", failure_stage="output", exception_type="RuntimeError",
                          exception_message="primary injected failure")
            status_path.write_text(json.dumps(status), encoding="utf-8")
            summary_path = Path(_os_path(directory / "summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            graph._write_artifact_hashes(directory)
            saved.update(path=summary_path, contents=summary_path.read_bytes())
            active = True
            raise primary
        monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
        with pytest.raises(RuntimeError) as caught:
            graph.run_graph_scaling(config, output)
    else:
        resolved, config = _worker_config(result, monkeypatch)
        path = Path(_os_path(result / "summary.json"))
        if route == "training":
            primary.graph_failure_stage = "training"
            primary.graph_elapsed_seconds = 1.0
            if not boundary.startswith("rows_"):
                value = graph._graph_prefix_summary(config, result, primary)
                path.write_text(json.dumps(value), encoding="utf-8")
                saved.update(path=path, contents=path.read_bytes())
            original_step = graph._selected_step
            original_harness = graph._run_harness
            step_calls = 0
            def step(*args: object, **kwargs: object) -> object:
                nonlocal active, step_calls
                step_calls += 1
                if boundary.startswith("rows_") and step_calls == 1:
                    return original_step(*args, **kwargs)
                if not boundary.startswith("rows_"):
                    active = True
                raise primary
            def failed_harness(*args: object, **kwargs: object) -> object:
                nonlocal active
                try:
                    return original_harness(*args, **kwargs)
                except RuntimeError as error:
                    assert error is primary
                    if boundary.startswith("rows_"):
                        value = graph._graph_prefix_summary(config, result, primary)
                        path.write_text(json.dumps(value), encoding="utf-8")
                        saved.update(path=path, contents=path.read_bytes())
                    active = True
                    raise
            monkeypatch.setattr(graph, "_selected_step", step)
            if boundary.startswith("rows_"):
                monkeypatch.setattr(graph, "_run_harness", failed_harness)
        else:
            harness = graph._run_harness
            def completed(*args: object, **kwargs: object) -> object:
                nonlocal active
                value = harness(*args, **kwargs)
                path.write_text(json.dumps(value["summary"]), encoding="utf-8")
                saved.update(path=path, contents=path.read_bytes())
                active = True
                return value
            monkeypatch.setattr(graph, "_run_harness", completed)
        with pytest.raises((RuntimeError, graph.ExistingResultError)) as caught:
            _run_worker(resolved, result)
    if route != "publication":
        assert caught.value is primary
    if route == "training":
        assert state["joins"] == 2
    assert reached and saved["path"].read_bytes() == saved["contents"]
    if boundary == "late_rows":
        assert verifier_called
        assert status_reads == 1 and row_reads == (0 if route == "training" else 1)
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    if boundary == "late_rows":
        assert "verified" in notes if route == "parent" else ("matching" in notes or "conflicting" in notes)
    else:
        assert "unavailable" in notes
        assert "input inspection failed" in notes or boundary == "status_decode"
    assert "summary invalid" not in notes and "summary: invalid" not in notes


@pytest.mark.parametrize("route,boundary", [
    (route, boundary) for route in ("training", "publication", "parent")
    for boundary in ("existence", "read", "decode", "schema", "semantic")
] + [(route, boundary) for route in ("training", "publication") for boundary in ("matching", "conflicting")]
  + [("training", "comparison_derive")])
def test_existing_summary_failure_boundary(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                           monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                           route: str, boundary: str) -> None:
    """An existence-probe failure is unavailable even for an unexpected exception type."""
    _, _, result = graph_host_boundaries
    original_probe = graph._path_is_file
    original_read = Path.read_bytes
    original_prefix = graph._graph_prefix_summary
    primary = RuntimeError("primary execution failure")
    reached = False
    active = False
    probes = 0
    saved: dict[str, object] = {}

    def prepare(path: Path, summary: dict[str, object]) -> None:
        nonlocal reached
        summary = copy.deepcopy(summary)
        if boundary == "semantic":
            summary["completed_steps"] = 999
        elif boundary == "conflicting":
            if route == "training":
                summary["checks"]["wall_time"]["errors"][0]["observed"] = 2.0
            else:
                summary["wall_time_seconds"] = 99.0
        contents = (b"\xff" if boundary == "utf8" else b"{" if boundary == "decode" else b"{}" if boundary == "schema"
                    else json.dumps(summary).encode("utf-8"))
        path.write_bytes(contents)
        saved.update(path=path, contents=contents)
        if boundary in {"utf8", "decode", "schema", "semantic", "matching", "conflicting"}:
            reached = True

    def probe(candidate: Path) -> bool:
        nonlocal reached, probes
        if active and candidate.name == "summary.json":
            probes += 1
        if (active and not reached and boundary == "existence" and candidate.name == "summary.json"
                and (route != "publication" or probes > 1)):
            reached = True
            raise RuntimeError("existence probe failed")
        return original_probe(candidate)
    def read(candidate: Path, *args: object, **kwargs: object) -> bytes:
        nonlocal reached
        if active and not reached and boundary == "read" and candidate.name == "summary.json":
            reached = True
            raise RuntimeError("summary read failed")
        return original_read(candidate, *args, **kwargs)
    def prefix(*args: object, **kwargs: object) -> object:
        nonlocal reached
        if active and not reached and boundary == "comparison_derive":
            reached = True
            raise RuntimeError("comparison derivation failed")
        return original_prefix(*args, **kwargs)
    def step(*_args: object, **_kwargs: object) -> None:
        nonlocal active
        active = True
        raise primary
    monkeypatch.setattr(graph, "_path_is_file", probe)
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(graph, "_graph_prefix_summary", prefix)
    if route == "parent":
        _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
        def launch(**kwargs: object) -> None:
            nonlocal active
            directory = kwargs["result_dir"]
            _helpers._write_fake_graph_worker_result(directory, kwargs["source_config"], kwargs["resolved_sha256"])
            status_path = Path(_os_path(directory / "status.json"))
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status.update(state="failed", failure_stage="output", exception_type="RuntimeError",
                          exception_message=str(primary))
            status_path.write_text(json.dumps(status), encoding="utf-8")
            path = Path(_os_path(directory / "summary.json"))
            summary = json.loads(path.read_text(encoding="utf-8"))
            summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
            prepare(path, summary)
            graph._write_artifact_hashes(directory)
            active = True
            raise primary
        monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
        with pytest.raises(RuntimeError) as caught:
            graph.run_graph_scaling(config, output)
    else:
        resolved, config = _worker_config(result, monkeypatch)
        path = Path(_os_path(result / "summary.json"))
        if route == "training":
            primary.graph_failure_stage = "training"
            primary.graph_elapsed_seconds = 1.0
            prepare(path, original_prefix(config, result, primary))
            clock = graph.time.perf_counter
            calls = 0
            def measured_clock() -> float:
                nonlocal calls
                calls += 1
                clock()
                return 0.0 if calls == 1 else 1.0
            monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
            monkeypatch.setattr(graph, "_selected_step", step)
        else:
            harness = graph._run_harness
            def completed(*args: object, **kwargs: object) -> object:
                nonlocal active
                value = harness(*args, **kwargs)
                original_summary = copy.deepcopy(value["summary"])
                prepare(path, value["summary"])
                assert value["summary"] == original_summary
                if boundary == "conflicting":
                    assert json.loads(saved["contents"]) != original_summary
                active = True
                return value
            monkeypatch.setattr(graph, "_run_harness", completed)
        with pytest.raises((RuntimeError, graph.ExistingResultError)) as caught:
            _run_worker(resolved, result)
    if route != "publication":
        assert caught.value is primary
    assert reached and saved["path"].read_bytes() == saved["contents"]
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    if boundary == "utf8":
        assert saved["contents"] == b"\xff"
        classifications = [note.lower() for note in getattr(caught.value, "__notes__", [])
                           if note.lower().startswith(("graph existing summary", "graph failure summary:"))]
        expected = "graph failure summary: invalid:" if route == "parent" else "graph existing summary invalid:"
        assert any(note.startswith(expected) for note in classifications), classifications
        assert not any("summary: unavailable" in note or "summary comparison unavailable" in note
                       for note in classifications)
    elif boundary in {"existence", "read", "comparison_derive"}:
        assert "unavailable" in notes
        assert {"existence": "existence probe failed", "read": "summary read failed",
                "comparison_derive": "comparison derivation failed"}[boundary] in notes
    else:
        assert ("invalid" if boundary in {"utf8", "decode", "schema", "semantic"} else boundary) in notes
    if route == "parent":
        assert "inventory: verified" in notes


@pytest.mark.parametrize("route,boundary", [(route, boundary)
    for route in ("training", "publication", "parent") for boundary in ("utf8", "decode", "read")]
    + [(route, "matching") for route in ("training", "publication")])
def test_summary_invalid_utf8_classification(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                             monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                             route: str, boundary: str) -> None:
    """Classify real invalid bytes separately from read errors on each host route."""
    test_existing_summary_failure_boundary(graph_host_boundaries, monkeypatch, tmp_path, route, boundary)


@pytest.mark.parametrize("route", ["training", "publication"])
def test_absent_summary_uses_validated_rows(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                            monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """Reject a changed second read when materialising the confirmed failure prefix."""
    _, _, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    primary = OSError("primary failure")
    original_open = builtins.open
    atomic = graph.write_json_atomic
    selected = graph._selected_step
    active = False
    acquisitions = []
    replacements = []
    totals = []
    steps = 0

    def step(*args: object, **kwargs: object) -> object:
        nonlocal steps
        steps += 1
        if route == "training" and steps == 2:
            raise primary
        return selected(*args, **kwargs)

    harness = graph._run_harness
    def run(*args: object, **kwargs: object) -> object:
        nonlocal active
        try:
            return harness(*args, **kwargs)
        except OSError as error:
            assert error is primary
            active = True
            raise

    def write(path: Path, payload: object) -> None:
        nonlocal active
        if path.name == "summary.json" and route == "publication" and not active:
            active = True
            raise primary
        if path.name == "summary.json" and active:
            active = False
        atomic(path, payload)

    def open_file(path: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        if active and isinstance(path, (str, os.PathLike)) and Path(path).name == "steps.jsonl" and mode in {"rb", "r"}:
            acquisitions.append(mode)
            if len(acquisitions) == 1:
                with original_open(path, encoding="utf-8") as stream:
                    lines = stream.readlines()
                original_rows = [json.loads(line) for line in lines]
                row = json.loads(lines[0])
                original_total = row["cuda_complete_step_ms"]
                row["cuda_complete_step_ms"] += 2.0
                section = next(iter(row["section_gpu_ms"]))
                row["section_gpu_ms"][section] += 2.0
                row["measurement_facts"]["gpu_time"]["cuda_complete_step_ms"] += 2.0
                row["measurement_facts"]["gpu_time"][f"section_gpu_ms.{section}"] += 2.0
                graph._validate_graph_row(row, 0, "graph_closed")
                assert row["cuda_complete_step_ms"] == original_total + 2.0
                lines[0] = json.dumps(row) + "\n"
                replacement_rows = [json.loads(line) for line in lines]
                totals.append((sum(item["cuda_complete_step_ms"] for item in original_rows),
                               sum(item["cuda_complete_step_ms"] for item in replacement_rows)))
                replacements.append("".join(lines))
            elif len(acquisitions) == 2:
                replacement = replacements[0]
                return io.BytesIO(replacement.encode("utf-8")) if mode == "rb" else io.StringIO(replacement)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(graph, "_selected_step", step)
    monkeypatch.setattr(graph, "_run_harness", run)
    monkeypatch.setattr(graph, "write_json_atomic", write)
    monkeypatch.setattr(builtins, "open", open_file)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is primary
    assert len(replacements) == 1
    assert acquisitions == ["rb"], f"unvalidated second acquisition consumed: {acquisitions}"
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert summary["completed_steps"] == (1 if route == "training" else 2)
    assert totals == ([(4.0, 6.0)] if route == "training" else [(8.0, 10.0)])
    assert summary["cuda_complete_step_ms_total"] == totals[0][0]
    assert summary["cuda_complete_step_ms_total"] != totals[0][1]
    assert status["completed_global_step"] == (0 if route == "training" else 1)
    assert status["failure_stage"] == ("training" if route == "training" else "output")


@pytest.mark.parametrize("case", ["zero", "invalid", "missing", "incomplete", "ordinal", "algorithm",
                                  "suffix_valid", "suffix_malformed"])
def test_captured_prefix_controls(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                  monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Use only captured, complete and validated rows within the confirmed boundary."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    primary = OSError("training failed")
    selected = graph._selected_step
    harness = graph._run_harness
    original_open = builtins.open
    active = False
    opens = []
    steps = 0
    status_before = None

    def step(*args: object, **kwargs: object) -> object:
        nonlocal steps
        steps += 1
        if steps == (1 if case == "zero" else 2):
            raise primary
        return selected(*args, **kwargs)

    def run(*args: object, **kwargs: object) -> object:
        nonlocal active, status_before
        try:
            return harness(*args, **kwargs)
        except OSError as error:
            assert error is primary
            status_before = Path(_os_path(result / "status.json")).read_bytes()
            active = True
            raise

    def open_file(path: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        if active and isinstance(path, (str, os.PathLike)) and Path(path).name == "steps.jsonl" and mode == "rb":
            opens.append(mode)
            if len(opens) == 1:
                with original_open(path, "rb") as stream:
                    first = stream.readline()
                row = json.loads(first)
                if case == "invalid":
                    row["loss"] = -1
                elif case == "ordinal":
                    row["step"] = 7
                elif case == "algorithm":
                    row["algorithm"] = "wrong"
                if case == "missing":
                    return io.BytesIO(b"")
                if case == "incomplete":
                    return io.BytesIO(first.rstrip(b"\n"))
                first = json.dumps(row).encode() + b"\n"
                suffix = (first if case == "suffix_valid" else b"{broken\n" if case == "suffix_malformed" else b"")
                return io.BytesIO(first + suffix)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(graph, "_selected_step", step)
    monkeypatch.setattr(graph, "_run_harness", run)
    monkeypatch.setattr(builtins, "open", open_file)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is primary and status_before is not None
    status_bytes = Path(_os_path(result / "status.json")).read_bytes()
    expected_status = json.loads(status_before)
    expected_status.update(state="failed", failure_stage="training", failed_section=None,
                           exception_type="OSError", exception_message="training failed")
    assert status_bytes == json.dumps(expected_status, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    status = json.loads(status_bytes)
    assert status["completed_global_step"] == (-1 if case == "zero" else 0)
    assert status["failure_stage"] == "training"
    summary_path = Path(_os_path(result / "summary.json"))
    if case in {"invalid", "missing", "incomplete", "ordinal", "algorithm"}:
        assert not summary_path.exists()
        notes = " ".join(primary.__notes__).lower()
        assert "prefix summary failed" in notes
        expected_error = {"invalid": "loss must be finite", "missing": "missing or incomplete",
                          "incomplete": "missing or incomplete", "ordinal": "step values must be contiguous",
                          "algorithm": "algorithm is invalid"}[case]
        assert expected_error in notes
    else:
        summary = json.loads(summary_path.read_bytes())
        assert summary["completed_steps"] == (0 if case == "zero" else 1)
        assert summary["cuda_complete_step_ms_total"] == (None if case == "zero" else 4.0)
    if case == "zero":
        assert opens == [] and Path(_os_path(result / "steps.jsonl")).read_bytes() == b""
        absent = result / "zero_without_steps"
        absent.mkdir()
        (absent / "status.json").write_bytes(status_before)
        assert not (absent / "steps.jsonl").exists()
        captured_status, captured_rows = graph._graph_failure_inputs(absent, config.algorithm)
        assert captured_status["completed_global_step"] == -1 and captured_rows == []
        assert opens == [] and not (absent / "steps.jsonl").exists()
    else:
        assert opens
        status_capture, rows = graph._graph_failure_inputs(result, config.algorithm)
        assert status_capture["completed_global_step"] == 0 and len(rows) == 1


@pytest.mark.parametrize(
    "route,boundary",
    [(route, boundary) for route in ("training", "publication")
     for boundary in ("prefix_status", "prefix_rows", "prefix_flops", "prefix_wall", "prefix_build",
                      "serialise", "write_before", "write_after", "failed_status")
     if not (route == "publication" and boundary == "prefix_flops")],
)
def test_absent_summary_construction_failure_boundary(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                                      monkeypatch: pytest.MonkeyPatch, route: str,
                                                      boundary: str) -> None:
    """Absent-summary construction errors are reporting errors, not invalid saved summaries."""
    _, _, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    primary = OSError("primary failure")
    atomic = graph.write_json_atomic
    reached = False
    active = False
    saved = None
    original = {}

    def fail_once(name: str, *args: object, **kwargs: object) -> object:
        nonlocal reached
        if active and not reached:
            if name != "_graph_empty_prefix_error" or args[0] == "flops":
                reached = True
                raise RuntimeError("prefix construction failed")
        return original[name](*args, **kwargs)

    names = {"prefix_status": "_graph_failure_status", "prefix_rows": "_read_committed_graph_rows",
             "prefix_wall": "_graph_wall_result", "prefix_build": "_graph_prefix_summary",
             "prefix_flops": "_graph_empty_prefix_error" if route == "training" else "_graph_flop_error"}
    if boundary in names:
        name = names[boundary]
        original[name] = getattr(graph, name)
        monkeypatch.setattr(graph, name, lambda *args, **kwargs: fail_once(name, *args, **kwargs))
    dumps = json.dumps

    def serialise(value: object, *args: object, **kwargs: object) -> str:
        nonlocal reached
        if active and not reached and boundary == "serialise" and isinstance(value, dict) and value.get(
                "format_version") == "cat_graph_scaling_summary_v1":
            reached = True
            raise RuntimeError("prefix construction failed")
        return dumps(value, *args, **kwargs)

    def write(path: Path, payload: object) -> None:
        nonlocal active, reached, saved
        if path.name == "summary.json" and route == "publication" and not active:
            active = True
            raise primary
        if (active and boundary == "failed_status" and path.name == "status.json"
                and payload.get("state") == "failed"):
            reached = True
            raise RuntimeError("failed status publication failed")
        if path.name == "summary.json" and active and not reached and boundary in {"write_before", "write_after"}:
            reached = True
            if boundary == "write_after":
                atomic(path, payload)
                saved = Path(_os_path(path)).read_bytes()
            raise RuntimeError("prefix construction failed")
        atomic(path, payload)
        if active and boundary == "failed_status" and path.name == "summary.json":
            saved = Path(_os_path(path)).read_bytes()

    def step(*_args: object, **_kwargs: object) -> None:
        nonlocal active
        active = True
        raise primary

    monkeypatch.setattr(graph, "write_json_atomic", write)
    monkeypatch.setattr(json, "dumps", serialise)
    if route == "training":
        monkeypatch.setattr(graph, "_selected_step", step)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is primary and reached
    path = Path(_os_path(result / "summary.json"))
    assert path.read_bytes() == saved if saved is not None else not path.exists()
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["completed_global_step"] == (-1 if route == "training" else 1)
    if boundary == "failed_status":
        assert status["state"] == "running"
        notes = " ".join(primary.__notes__).lower()
        assert "status finalisation failed" in notes and "failed status publication failed" in notes
        return
    assert status["failure_stage"] == ("training" if route == "training" else "output")
    notes = " ".join(primary.__notes__).lower()
    assert "prefix construction failed" in notes and "prefix summary failed" in notes
    assert "existing summary invalid" not in notes


@pytest.mark.parametrize("route,persistent", [("training", False), ("publication", False),
                                             ("parent", False), ("parent", True)])
def test_unreadable_summary_availability(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                         monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str,
                                         persistent: bool) -> None:
    """Report an existing unreadable summary without changing its bytes or the primary error."""
    _, _, result = graph_host_boundaries
    read_bytes = Path.read_bytes
    active = False
    denied = 0
    saved: dict[str, object] = {}
    primary = RuntimeError("primary failure")

    def read(path: Path, *args: object, **kwargs: object) -> bytes:
        """Deny only summary reads after the fixture publishes its bytes."""
        nonlocal denied
        if active and path == saved.get("path") and (persistent or denied == 0):
            denied += 1
            raise PermissionError("summary access denied")
        return read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", read)
    if route == "parent":
        _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
        def launch(**kwargs: object) -> None:
            """Publish a valid failed result without starting a process."""
            nonlocal active
            directory = kwargs["result_dir"]
            _helpers._write_fake_graph_worker_result(directory, kwargs["source_config"], kwargs["resolved_sha256"])
            status_path = Path(_os_path(directory / "status.json"))
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status.update(state="failed", failure_stage="output", exception_type="RuntimeError",
                          exception_message="primary failure")
            status_path.write_text(json.dumps(status), encoding="utf-8")
            summary_path = Path(_os_path(directory / "summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            graph._write_artifact_hashes(directory)
            saved.update(path=summary_path, contents=summary_path.read_bytes())
            active = True
            raise primary
        monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
        with pytest.raises(RuntimeError) as caught:
            graph.run_graph_scaling(config, output)
    else:
        resolved, _ = _worker_config(result, monkeypatch)
        summary_path = Path(_os_path(result / "summary.json"))
        if route == "training":
            summary_path.write_bytes(b"{}")
            saved.update(path=summary_path, contents=summary_path.read_bytes())
            def fail_step(*_args: object, **_kwargs: object) -> None:
                """Fail the real worker after starting its interval."""
                nonlocal active
                active = True
                raise primary
            monkeypatch.setattr(graph, "_selected_step", fail_step)
        else:
            harness = graph._run_harness
            def completed(*args: object, **kwargs: object) -> object:
                """Publish an existing summary after the joined harness."""
                nonlocal active
                value = harness(*args, **kwargs)
                summary_path.write_text(json.dumps(value["summary"]), encoding="utf-8")
                saved.update(path=summary_path, contents=summary_path.read_bytes())
                active = True
                return value
            monkeypatch.setattr(graph, "_run_harness", completed)
        with pytest.raises((RuntimeError, graph.ExistingResultError)) as caught:
            _run_worker(resolved, result)
    active = False
    assert denied >= (2 if persistent else 1)
    if route != "publication":
        assert caught.value is primary
    assert saved["path"].read_bytes() == saved["contents"]
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    assert "unavailable" in notes and "summary access denied" in notes
    if route == "parent":
        if persistent:
            assert "summary: unavailable" in notes and "inventory: unavailable" in notes
            assert notes.count("summary access denied") >= 2
        else:
            assert denied == 1 and "summary: unavailable" in notes and "inventory: verified" in notes


@pytest.mark.parametrize("route", ["training", "publication"])
def test_summary_comparison_unavailable_status(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                               monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """An invalid status needed for comparison does not make summary bytes invalid."""
    _, _, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    status = graph._graph_failure_status
    primary = RuntimeError("primary training error")
    summary_path = Path(_os_path(result / "summary.json"))
    original_harness = graph._run_harness
    contents = b"{}"
    active = False
    reached = False

    def fail_status(*args: object, **kwargs: object) -> object:
        nonlocal reached
        if active and not reached:
            reached = True
            raise graph.ExistingResultError("status comparison unavailable")
        return status(*args, **kwargs)

    def fail_step(*_args: object, **_kwargs: object) -> None:
        nonlocal active
        active = True
        raise primary

    def completed(*args: object, **kwargs: object) -> object:
        nonlocal active, contents
        value = original_harness(*args, **kwargs)
        contents = json.dumps(value["summary"]).encode("utf-8")
        summary_path.write_bytes(contents)
        active = True
        return value

    if route == "training":
        summary_path.write_bytes(contents)
        monkeypatch.setattr(graph, "_selected_step", fail_step)
    else:
        monkeypatch.setattr(graph, "_run_harness", completed)
    monkeypatch.setattr(graph, "_graph_failure_status", fail_status)
    with pytest.raises((RuntimeError, graph.ExistingResultError)) as caught:
        _run_worker(resolved, result)
    if route == "training":
        assert caught.value is primary
    assert reached and summary_path.read_bytes() == contents
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    assert "summary" in notes and "unavailable" in notes and "status comparison unavailable" in notes
    assert "summary invalid" not in notes


@pytest.mark.parametrize("boundary", ["summary_before", "summary_after", "existing_exact", "existing_different",
                                       "existing_malformed", "existing_unreadable", "identity", "status", "inventory"])
@pytest.mark.parametrize("elapsed", [1.0, 0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_publication_failure_retains_joined_elapsed(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                                    monkeypatch: pytest.MonkeyPatch, boundary: str,
                                                    elapsed: float) -> None:
    """Keep raw joined time on each real worker publication error."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    monkeypatch.setattr(graph, "collect_source_identity", lambda **_kwargs: {
        "git_commit": "fixture", "git_dirty_state_digest": "a" * 64,
        "python_sources_sha256": "b" * 64, "native_sources_sha256": None})
    clock = graph.time.perf_counter
    atomic = graph.write_json_atomic
    write_json = graph._write_json
    harness = graph._run_harness
    read_text = Path.read_text
    primary = OSError("publication failure")
    calls = 0
    injected = False
    saved: bytes | None = None
    summary_path = Path(_os_path(result / "summary.json"))

    def measured_clock() -> float:
        nonlocal calls
        calls += 1
        clock()
        return 0.0 if calls == 1 else elapsed

    def completed(*args: object, **kwargs: object) -> object:
        nonlocal saved
        value = harness(*args, **kwargs)
        if boundary.startswith("existing_"):
            document = value["summary"]
            if boundary == "existing_different":
                document = dict(document, wall_time_seconds=99.0)
            saved = b"{" if boundary == "existing_malformed" else json.dumps(document).encode("utf-8")
            summary_path.write_bytes(saved)
        return value

    def write_atomic(path: Path, payload: object) -> None:
        nonlocal injected, saved
        hit = (boundary.startswith("summary_") and path.name == "summary.json") or (
                boundary == "status" and path.name == "status.json" and payload["state"] == "completed")
        if hit and not injected:
            injected = True
            if boundary == "summary_after":
                atomic(path, payload)
                saved = Path(_os_path(path)).read_bytes()
            raise primary
        atomic(path, payload)

    def direct_write(path: Path, payload: object) -> None:
        nonlocal injected
        if ((boundary == "identity" and path.name == "graph_identity.json") or
                (boundary == "inventory" and path.name == "artifact_hashes.json")):
            injected = True
            raise primary
        write_json(path, payload)

    def read(path: Path, *args: object, **kwargs: object) -> str:
        if boundary == "existing_unreadable" and saved is not None and path.name == "summary.json":
            raise PermissionError("summary access denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    monkeypatch.setattr(graph, "_run_harness", completed)
    monkeypatch.setattr(graph, "write_json_atomic", write_atomic)
    monkeypatch.setattr(graph, "_write_json", direct_write)
    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises((OSError, graph.ExistingResultError)) as caught:
        _run_worker(resolved, result)
    if not boundary.startswith("existing_"):
        assert caught.value is primary and injected
    assert calls == 2 and state["joins"] == 2
    assert caught.value.graph_failure_stage == "output"
    raw = caught.value.graph_elapsed_seconds
    assert math.isnan(raw) if math.isnan(elapsed) else raw == elapsed
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["completed_global_step"] == 1
    if saved is not None:
        assert summary_path.read_bytes() == saved
    if boundary == "summary_before":
        graph._verify_graph_failure_output(result_dir=result, config=config)


def _worker_config(result: Path, monkeypatch: pytest.MonkeyPatch, steps: int = 2,
                   algorithm: str = "graph_closed") -> tuple[Path, object]:
    """Prepare the real worker input in the fixture-owned result directory."""
    document = tomllib.loads((_helpers.FIXTURE_ROOT / "graph_closed.toml").read_text(encoding="utf-8"))
    document["graph_scaling"]["steps"] = steps
    document["graph_scaling"]["algorithm"] = algorithm
    resolved = result / "resolved.toml"
    Path(_os_path(resolved)).write_text(_helpers._dump_fixture(document), encoding="utf-8")
    monkeypatch.setattr(graph, "_require_cuda", lambda: None)
    return resolved, graph.load_graph_scaling_config(resolved)


def _run_worker(resolved: Path, result: Path) -> None:
    """Run the actual worker with the fixture's substituted device boundaries."""
    graph._run_graph_scaling_worker(resolved_path=resolved, result_dir=result,
                                   expected_resolved_sha256=graph._sha256_file(resolved),
                                   source_config="configs/graph.toml")


@pytest.mark.parametrize("elapsed,observed", [(1.0, 1.0), (0.0, 0.0), (-1.0, -1.0),
                                              (float("nan"), "nan"), (float("inf"), "inf"),
                                              (-float("inf"), "-inf")])
def test_zero_prefix(graph_host_boundaries: tuple[object, dict[str, object], Path],
                     monkeypatch: pytest.MonkeyPatch, elapsed: float, observed: object) -> None:
    """A first-step failure publishes zero-row checks and the raw joined clock."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    clock = graph.time.perf_counter
    calls = 0
    def measured_clock() -> float:
        """Keep fixture ordering while injecting the elapsed observation."""
        nonlocal calls
        calls += 1
        clock()
        return 0.0 if calls == 1 else elapsed
    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    failure = RuntimeError("first step failed")
    def fail_step(*_args: object, **_kwargs: object) -> None:
        """Fail before a row can be confirmed."""
        Path(_os_path(result / "steps.jsonl")).write_text('{"step":0}\n', encoding="utf-8")
        raise failure
    monkeypatch.setattr(graph, "_selected_step", fail_step)
    with pytest.raises(RuntimeError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    assert summary["completed_steps"] == 0
    assert summary["checks"]["wall_time"]["errors"][0]["observed"] == observed
    assert summary["checks"]["wall_time"]["errors"][0] == {
            "code": "prefix_wall_time_unavailable", "global_step": 0, "field": "wall_time_seconds",
            "expected": "complete successful trajectory", "observed": observed,
            "message": "Elapsed time includes an incomplete step."}
    assert summary["checks"]["gpu_time"]["errors"][0] == {
            "code": "graph_gpu_time_no_confirmed_steps", "global_step": 0, "field": "cuda_complete_step_ms",
            "expected": "at least one confirmed step", "observed": 0,
            "message": "No confirmed step GPU timing is available."}
    assert summary["checks"]["flops"]["errors"][0] == {
            "code": "graph_flops_no_confirmed_steps", "global_step": 0, "field": "calculated_flops",
            "expected": "at least one confirmed step", "observed": 0,
            "message": "No confirmed step FLOP evidence is available."}
    assert summary["cuda_complete_step_ms_total"] is None
    assert summary["cuda_complete_step_ms_mean"] is None
    assert Path(_os_path(result / "steps.jsonl")).read_text(encoding="utf-8") == '{"step":0}\n'
    graph._verify_graph_failure_output(result_dir=result, config=config)


def test_partial_prefix(graph_host_boundaries: tuple[object, dict[str, object], Path],
                        monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial prefix keeps the observed negative clock and its confirmed row."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    clock = graph.time.perf_counter
    calls = 0
    def measured_clock() -> float:
        """Inject a negative interval after the real host join."""
        nonlocal calls
        calls += 1
        clock()
        return 0.0 if calls == 1 else -1.0
    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    original = graph._selected_step
    count = 0
    def fail_second(*args: object, **kwargs: object) -> object:
        """Leave exactly one confirmed step."""
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("second step failed")
        return original(*args, **kwargs)
    monkeypatch.setattr(graph, "_selected_step", fail_second)
    with pytest.raises(RuntimeError, match="second step failed"):
        _run_worker(resolved, result)
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    assert summary["completed_steps"] == 1
    assert summary["checks"]["wall_time"]["errors"][0]["observed"] == -1.0
    assert summary["cuda_complete_step_ms_total"] == 4.0
    graph._verify_graph_failure_output(result_dir=result, config=config)


def test_full_prefix_digest_replay_failure(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """A replay failure retains the completed joined interval without invented digests."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    digest = graph._update_tensor_digest
    def fail_replay(*args: object) -> None:
        """Reject replay input digesting after row publication."""
        if len([event for event in state["events"] if event[0] == "persist"]) == 2:
            raise RuntimeError("replay failed")
        digest(*args)
    monkeypatch.setattr(graph, "_update_tensor_digest", fail_replay)
    with pytest.raises(RuntimeError, match="replay failed"):
        _run_worker(resolved, result)
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    assert summary["completed_steps"] == 2
    assert summary["summary_scope"] == "confirmed_prefix"
    assert summary["wall_time_seconds"] == 1.0
    assert summary["input_digest"] is None
    graph._verify_graph_failure_output(result_dir=result, config=config)


def test_parent_inspects_missing_failure_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The actual parent preserves its subprocess error and notes unavailable facts."""
    _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    failure = subprocess.CalledProcessError(1, ["graph-worker"])
    def fail_launch(**kwargs: object) -> None:
        """Publish failed status in the test directory without launching a process."""
        result = kwargs["result_dir"]
        status_path = Path(_os_path(result / "status.json"))
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update(state="failed", failure_stage="training", exception_type="RuntimeError",
                      exception_message="worker failed")
        status_path.write_text(json.dumps(status), encoding="utf-8")
        raise failure
    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", fail_launch)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        graph.run_graph_scaling(config, output)
    assert caught.value is failure
    notes = " ".join(getattr(failure, "__notes__", []))
    assert "summary" in notes.lower() and "unavailable" in notes.lower()
    assert "inventory" in notes.lower() and "unavailable" in notes.lower()


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("observed", [1.0, -1.0, "nan", "inf", "-inf"])
def test_completed_wall_reuse(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                              algorithm: str, observed: object) -> None:
    """Completed results retain valid and invalid joined clocks across reuse."""
    repository, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    config_path = repository / config
    document = tomllib.loads(config_path.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_path.write_text(_helpers._dump_fixture(document), encoding="utf-8")
    calls = []
    def launch(command: list[str], **_kwargs: object) -> object:
        """Create a host result and replace only its wall observation."""
        calls.append(command)
        result, source_config, expected_sha256 = _helpers._fake_worker_inputs(command)
        _helpers._write_fake_graph_worker_result(result, source_config, expected_sha256, algorithm=algorithm)
        path = Path(_os_path(result / "summary.json"))
        summary = json.loads(path.read_text(encoding="utf-8"))
        if observed != 1.0:
            summary["wall_time_seconds"] = None
            summary["checks"]["wall_time"] = {"state": "error", "errors": [{
                "code": "graph_wall_time_invalid", "global_step": 0, "field": "wall_time_seconds",
                "expected": "finite non-negative elapsed seconds", "observed": observed,
                "message": "Graph wall time is invalid."}]}
        path.write_text(json.dumps(summary), encoding="utf-8")
        graph._write_artifact_hashes(result)
        return None
    monkeypatch.setattr(graph, "run_bounded", launch)
    result = graph.run_graph_scaling(config, output)
    assert graph.run_graph_scaling(config, output) == result
    assert len(calls) == 1


@pytest.mark.parametrize("summary_state", ["valid", "invalid"])
@pytest.mark.parametrize("inventory_state", ["valid", "malformed", "stale"])
def test_parent_independent_inspection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                       summary_state: str, inventory_state: str) -> None:
    """The parent inspects summary and inventory independently without changing bytes."""
    _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    failure = subprocess.CalledProcessError(1, ["graph-worker"])
    before = {}
    def launch(**kwargs: object) -> None:
        """Publish a failed host result with independently varied artifacts."""
        result = kwargs["result_dir"]
        _helpers._write_fake_graph_worker_result(result, kwargs["source_config"], kwargs["resolved_sha256"])
        status_path = Path(_os_path(result / "status.json"))
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update(state="failed", failure_stage="output", exception_type="OSError", exception_message="failure")
        status_path.write_text(json.dumps(status), encoding="utf-8")
        summary_path = Path(_os_path(result / "summary.json"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        if summary_state == "invalid":
            summary_path.write_text("{}", encoding="utf-8")
        graph._write_artifact_hashes(result)
        inventory = Path(_os_path(result / "artifact_hashes.json"))
        if inventory_state == "malformed":
            inventory.write_text("{", encoding="utf-8")
        elif inventory_state == "stale":
            Path(_os_path(result / "graph_identity.json")).write_text("{}", encoding="utf-8")
        before.update({p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()})
        raise failure
    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        graph.run_graph_scaling(config, output)
    assert caught.value is failure
    notes = " ".join(failure.__notes__).lower()
    assert f"summary: {'verified' if summary_state == 'valid' else 'invalid'}" in notes
    assert f"inventory: {'verified' if inventory_state == 'valid' else 'invalid'}" in notes
    result = next((graph.REPO_ROOT / output).iterdir())
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before
    with pytest.raises(graph.ExistingResultError):
        graph.run_graph_scaling(config, output)


@pytest.mark.parametrize("summary_state", ["valid", "invalid", "absent"])
@pytest.mark.parametrize("inventory_state", ["valid", "malformed", "stale", "absent"])
def test_parent_summary_inventory_cross(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                        summary_state: str, inventory_state: str) -> None:
    """Inspect each independently produced parent-visible artifact without deleting files."""
    _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    failure = subprocess.CalledProcessError(1, ["graph-worker"])
    before: dict[Path, bytes] = {}

    def launch(**kwargs: object) -> None:
        """Create the selected artifact set using a separate fixture-owned seed."""
        result = kwargs["result_dir"]
        seed = tmp_path / "seed"
        seed.mkdir()
        Path(_os_path(seed / "resolved.toml")).write_bytes(Path(_os_path(result / "resolved.toml")).read_bytes())
        _helpers._write_fake_graph_worker_result(seed, kwargs["source_config"], kwargs["resolved_sha256"])
        for name in ("steps.jsonl", "graph_identity.json"):
            Path(_os_path(result / name)).write_bytes(Path(_os_path(seed / name)).read_bytes())
        status_path = Path(_os_path(result / "status.json"))
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update(state="failed", completed_global_step=0, failure_stage="output",
                      exception_type="OSError", exception_message="failure")
        status_path.write_text(json.dumps(status), encoding="utf-8")
        if summary_state != "absent":
            summary = json.loads(Path(_os_path(seed / "summary.json")).read_text(encoding="utf-8"))
            summary["checks"]["quality"] = {"state": "not_applicable", "errors": []}
            Path(_os_path(result / "summary.json")).write_text(
                    json.dumps(summary if summary_state == "valid" else {}), encoding="utf-8")
        if inventory_state in {"valid", "stale"}:
            graph._write_artifact_hashes(result)
            if inventory_state == "stale":
                Path(_os_path(result / "graph_identity.json")).write_text("{}", encoding="utf-8")
        elif inventory_state == "malformed":
            Path(_os_path(result / "artifact_hashes.json")).write_text("{", encoding="utf-8")
        before.update({p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()})
        raise failure

    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        graph.run_graph_scaling(config, output)
    assert caught.value is failure
    notes = " ".join(failure.__notes__).lower()
    summary_outcome = {"valid": "verified", "invalid": "invalid", "absent": "unavailable"}[summary_state]
    inventory_outcome = {"valid": "verified", "malformed": "invalid", "stale": "invalid",
                         "absent": "unavailable"}[inventory_state]
    assert f"summary: {summary_outcome}" in notes
    assert f"inventory: {inventory_outcome}" in notes
    result = next((graph.REPO_ROOT / output).iterdir())
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before
    with pytest.raises(graph.ExistingResultError):
        graph.run_graph_scaling(config, output)


@pytest.mark.parametrize("boundary", ["invalid", "missing", "unreadable", "cleanup"])
def test_parent_untrusted_status_prevents_inspection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                    boundary: str) -> None:
    """Keep the parent error and output bytes when status cannot authorise inspection."""
    _, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    failure = (graph.BoundedSubprocessCleanupError("cleanup failed") if boundary == "cleanup"
               else subprocess.CalledProcessError(1, ["graph-worker"]))
    atomic = graph.write_json_atomic
    read_text = Path.read_text
    state = {"launched": False, "inspections": 0, "status_reads": 0}
    before: dict[Path, bytes] = {}

    def write_atomic(path: Path, payload: object) -> None:
        """Suppress only the fixture's initial status creation for the missing case."""
        if boundary == "missing" and path.name == "status.json" and payload["state"] == "running":
            return
        atomic(path, payload)

    def read(path: Path, *args: object, **kwargs: object) -> str:
        """Inject an unreadable status after the worker error."""
        if boundary == "unreadable" and state["launched"] and path.name == "status.json":
            raise OSError("status unreadable")
        return read_text(path, *args, **kwargs)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        """Detect any forbidden summary or inventory validation."""
        state["inspections"] += 1
        raise AssertionError("unexpected artifact inspection")

    original_state = graph._status_state
    def status_state(*args: object, **kwargs: object) -> object:
        """Detect status inspection after a cleanup exception."""
        state["status_reads"] += 1
        return original_state(*args, **kwargs)

    def launch(**kwargs: object) -> None:
        """Leave actual output files for the parent error path."""
        result = kwargs["result_dir"]
        if boundary == "invalid":
            Path(_os_path(result / "status.json")).write_text("{", encoding="utf-8")
        Path(_os_path(result / "summary.json")).write_bytes(b"summary")
        Path(_os_path(result / "artifact_hashes.json")).write_bytes(b"inventory")
        before.update({p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()})
        state["launched"] = True
        raise failure

    monkeypatch.setattr(graph, "write_json_atomic", write_atomic)
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(graph, "_verify_graph_failure_summary", forbidden)
    monkeypatch.setattr(graph, "_verify_artifact_hashes", forbidden)
    monkeypatch.setattr(graph, "_status_state", status_state)
    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
    with pytest.raises(type(failure)) as caught:
        graph.run_graph_scaling(config, output)
    assert caught.value is failure and state["inspections"] == 0
    if boundary == "cleanup":
        assert state["status_reads"] == 0
    else:
        assert "status inspection failed" in " ".join(failure.__notes__).lower()
    result = next((graph.REPO_ROOT / output).iterdir())
    assert {p.relative_to(result): p.read_bytes() for p in result.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("elapsed,observed", [(1.0, 1.0), (0.0, 0.0), (-1.0, -1.0),
                                               (float("nan"), "nan"), (float("inf"), "inf"),
                                               (-float("inf"), "-inf")])
def test_real_host_joined_clock_reuse(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                      monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str,
                                      elapsed: float, observed: object) -> None:
    """Run each real harness route and reuse its published joined-clock facts."""
    _, state, _ = graph_host_boundaries
    repository, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    config_path = repository / config
    document = tomllib.loads(config_path.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_path.write_text(_helpers._dump_fixture(document), encoding="utf-8")
    monkeypatch.setattr(graph, "_require_cuda", lambda: None)
    clock = graph.time.perf_counter
    clock_calls = 0
    launches = 0

    def measured_clock() -> float:
        """Keep the host event phase and inject the actual joined observation."""
        nonlocal clock_calls
        clock_calls += 1
        clock()
        return 0.0 if clock_calls == 1 else elapsed

    def launch(**kwargs: object) -> None:
        """Run the actual worker in process with the substituted device boundaries."""
        nonlocal launches
        launches += 1
        graph._run_graph_scaling_worker(resolved_path=kwargs["resolved_path"], result_dir=kwargs["result_dir"],
                expected_resolved_sha256=kwargs["resolved_sha256"], source_config=kwargs["source_config"])

    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
    result = graph.run_graph_scaling(config, output)
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    assert state["joins"] == 2 and clock_calls == 2 and launches == 1
    assert summary["summary_scope"] == "complete" and summary["completed_steps"] == 1
    assert summary["cuda_complete_step_ms_total"] == 4.0
    assert summary["checks"]["flops"]["state"] == "ok"
    assert all(summary[key] is not None for key in ("input_digest", "target_digest", "active_schedule_digest",
                                                     "final_parameter_digest"))
    if elapsed >= 0.0 and elapsed != float("inf"):
        assert summary["wall_time_seconds"] == observed
        assert summary["checks"]["wall_time"] == {"state": "ok", "errors": []}
    else:
        assert summary["wall_time_seconds"] is None
        assert summary["checks"]["wall_time"] == {"state": "error", "errors": [{
                "code": "graph_wall_time_invalid", "global_step": 0, "field": "wall_time_seconds",
                "expected": "finite non-negative elapsed seconds", "observed": observed,
                "message": "Graph wall time is invalid."}]}
    assert graph.run_graph_scaling(config, output) == result and launches == 1


@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
@pytest.mark.parametrize("clock_failure", [False, True])
def test_stop_clock_failure_completed_public_reuse(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, algorithm: str, clock_failure: bool) -> None:
    """A missing stop observation leaves completed graph evidence reusable."""
    _, state, _ = graph_host_boundaries
    repository, config, output = _helpers._graph_scaling_test_repo(monkeypatch, tmp_path)
    config_path = repository / config
    document = tomllib.loads(config_path.read_text(encoding="utf-8"))
    document["graph_scaling"]["algorithm"] = algorithm
    config_path.write_text(_helpers._dump_fixture(document), encoding="utf-8")
    monkeypatch.setattr(graph, "_require_cuda", lambda: None)
    clock = graph.time.perf_counter
    calls = 0
    launches = 0

    def measured_clock() -> float:
        """Raise only after the host fixture has recorded the final join."""
        nonlocal calls
        calls += 1
        value = clock()
        if calls == 2 and clock_failure:
            assert state["joins"] == 2
            raise OSError("stop clock failed")
        return value

    def launch(**kwargs: object) -> None:
        """Execute the real worker with the host device fixture."""
        nonlocal launches
        launches += 1
        graph._run_graph_scaling_worker(resolved_path=kwargs["resolved_path"], result_dir=kwargs["result_dir"],
                expected_resolved_sha256=kwargs["resolved_sha256"], source_config=kwargs["source_config"])

    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    monkeypatch.setattr(graph, "_launch_graph_scaling_worker", launch)
    result = graph.run_graph_scaling(config, output)
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(_os_path(result / "steps.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert state["joins"] == 2 and calls == 2 and launches == 1
    assert status["state"] == "completed" and status["completed_global_step"] == 0
    assert all(status[key] is None for key in ("failure_stage", "failed_section", "exception_type", "exception_message"))
    assert len(rows) == 1 and rows[0]["step"] == 0
    assert summary["summary_scope"] == "complete" and summary["completed_steps"] == 1
    assert summary["cuda_complete_step_ms_total"] == 4.0 and rows[0]["cuda_complete_step_ms"] == 4.0
    assert summary["checks"]["gpu_time"] == {"state": "ok", "errors": []}
    assert summary["checks"]["flops"] == {"state": "ok", "errors": []}
    assert type(rows[0]["step_flops"]) is int and summary["calculated_flops"] == rows[0]["step_flops"]
    assert all(summary[key] is not None for key in ("input_digest", "target_digest", "active_schedule_digest",
                                                    "final_parameter_digest"))
    if clock_failure:
        assert summary["wall_time_seconds"] is None
        assert summary["checks"]["wall_time"] == {"state": "error", "errors": [{
            "code": "prefix_wall_time_unavailable", "global_step": 1, "field": "wall_time_seconds",
            "expected": "complete successful trajectory", "observed": None,
            "message": "Elapsed interval was unavailable."}]}
    else:
        assert summary["wall_time_seconds"] == 1.0
        assert summary["checks"]["wall_time"] == {"state": "ok", "errors": []}
    graph._verify_artifact_hashes(result, {"resolved.toml", "steps.jsonl", "summary.json", "status.json",
                                          "graph_identity.json", "artifact_hashes.json"})
    before = {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()}
    assert graph.run_graph_scaling(config, output) == result and launches == 1
    assert before == {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()}


@pytest.mark.parametrize("boundary,after", [(boundary, after)
    for boundary in ("summary", "identity", "status", "inventory") for after in (False, True)]
    + [("identity", "partial"), ("inventory", "partial")])
def test_worker_publication_failure(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                    monkeypatch: pytest.MonkeyPatch, boundary: str, after: bool | str) -> None:
    """Publication errors preserve the original exception and actual summary bytes."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    monkeypatch.setattr(graph, "collect_source_identity", lambda **_kwargs: {
        "git_commit": "fixture", "git_dirty_state_digest": "a" * 64,
        "python_sources_sha256": "b" * 64, "native_sources_sha256": None})
    original_atomic = graph.write_json_atomic
    original_json = graph._write_json
    failure = OSError("publication failed")
    captured = {}
    def atomic(path: Path, payload: object) -> None:
        """Inject a single failure around summary or completed status replacement."""
        hit = (boundary == "summary" and path.name == "summary.json") or (
            boundary == "status" and path.name == "status.json" and payload["state"] == "completed")
        if hit and not captured.get("injected"):
            captured["injected"] = True
            if after is True:
                original_atomic(path, payload)
                captured["bytes"] = Path(_os_path(path)).read_bytes()
            raise failure
        original_atomic(path, payload)
    def write_json(path: Path, payload: object) -> None:
        """Inject identity or inventory write failure before or after the write."""
        hit = (boundary == "identity" and path.name == "graph_identity.json") or (
            boundary == "inventory" and path.name == "artifact_hashes.json")
        if hit:
            if after == "partial":
                Path(_os_path(path)).write_text('{"partial":', encoding="utf-8")
                captured["bytes"] = Path(_os_path(path)).read_bytes()
            elif after:
                original_json(path, payload)
                captured["bytes"] = Path(_os_path(path)).read_bytes()
            raise failure
        original_json(path, payload)
    monkeypatch.setattr(graph, "write_json_atomic", atomic)
    monkeypatch.setattr(graph, "_write_json", write_json)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["completed_global_step"] == 1
    summary_path = Path(_os_path(result / "summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["completed_steps"] == 2
    assert summary["wall_time_seconds"] == 1.0
    if boundary == "summary" and after is True:
        assert summary_path.read_bytes() == captured["bytes"]
    if boundary in {"identity", "inventory"} and after:
        name = "graph_identity.json" if boundary == "identity" else "artifact_hashes.json"
        assert Path(_os_path(result / name)).read_bytes() == captured["bytes"]
    if boundary != "inventory":
        graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("existing", ["exact", "different", "malformed"])
def test_output_publication_existing_summary(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                             monkeypatch: pytest.MonkeyPatch, existing: str) -> None:
    """Compare existing output summary bytes with the completed in-memory facts."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    harness = graph._run_harness
    written = b""
    def run_and_publish(*args: object, **kwargs: object) -> object:
        """Place a fixture-owned competing summary after the real joined harness."""
        nonlocal written
        value = harness(*args, **kwargs)
        document = value["summary"]
        if existing == "different":
            document = dict(document, wall_time_seconds=99.0)
        written = b"{" if existing == "malformed" else json.dumps(document).encode("utf-8")
        Path(_os_path(result / "summary.json")).write_bytes(written)
        return value
    monkeypatch.setattr(graph, "_run_harness", run_and_publish)
    with pytest.raises(graph.ExistingResultError, match="already exists") as caught:
        _run_worker(resolved, result)
    assert written and Path(_os_path(result / "summary.json")).read_bytes() == written
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "output"
    assert status["completed_global_step"] == 1
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    if existing == "exact":
        assert "prefix summary failed" not in notes
        graph._verify_graph_failure_output(result_dir=result, config=config)
    else:
        assert "prefix summary failed" in notes
    if existing == "malformed":
        assert "existing summary invalid" in notes and "jsondecodeerror" in notes
        assert any("prefix summary failed" in note.lower() and "jsondecodeerror" in note.lower()
                   for note in caught.value.__notes__)
    with pytest.raises(graph.ExistingResultError):
        graph._verify_graph_scaling_worker_result(result_dir=result,
                expected_resolved_sha256=graph._sha256_file(resolved))


@pytest.mark.parametrize("boundary", ["summary", "identity", "status", "inventory"])
def test_output_publication_secondary_failures(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                               monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    """Keep publication errors primary when both reporting and failed status fail."""
    _, _, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    monkeypatch.setattr(graph, "collect_source_identity", lambda **_kwargs: {
        "git_commit": "fixture", "git_dirty_state_digest": "a" * 64,
        "python_sources_sha256": "b" * 64, "native_sources_sha256": None})
    original_atomic = graph.write_json_atomic
    original_json = graph._write_json
    read_bytes = Path.read_bytes
    failure = OSError("primary publication failure")
    state = {"primary": False, "report": False, "status": False}
    status_before = None

    def atomic(path: Path, payload: object) -> None:
        """Fail primary publication and any later summary or failed-status write."""
        nonlocal status_before
        if path.name == "status.json" and payload["state"] == "failed":
            state["status"] = True
            status_before = Path(_os_path(path)).read_bytes()
            raise OSError("secondary status failure")
        primary = (boundary == "summary" and path.name == "summary.json") or (
                boundary == "status" and path.name == "status.json" and payload["state"] == "completed")
        if primary and not state["primary"]:
            state["primary"] = True
            raise failure
        if state["primary"] and path.name == "summary.json":
            state["report"] = True
            raise OSError("secondary summary failure")
        original_atomic(path, payload)

    def write_json(path: Path, payload: object) -> None:
        """Fail the selected direct publication after the actual summary exists."""
        if ((boundary == "identity" and path.name == "graph_identity.json") or
                (boundary == "inventory" and path.name == "artifact_hashes.json")):
            state["primary"] = True
            raise failure
        original_json(path, payload)

    def read(path: Path, *args: object, **kwargs: object) -> bytes:
        """Fail reading an existing summary only after the primary failure."""
        if state["primary"] and path.name == "summary.json":
            state["report"] = True
            raise OSError("secondary summary failure")
        return read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(graph, "write_json_atomic", atomic)
    monkeypatch.setattr(graph, "_write_json", write_json)
    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and all(state.values())
    assert failure.graph_failure_stage == "output" and failure.graph_elapsed_seconds == 1.0
    assert Path(_os_path(result / "status.json")).read_bytes() == status_before
    notes = " ".join(failure.__notes__).lower()
    assert "secondary summary failure" in notes and "secondary status failure" in notes
    summary_path = Path(_os_path(result / "summary.json"))
    assert summary_path.is_file() == (boundary != "summary")


@pytest.mark.parametrize("field,value", [("code", "wrong"), ("global_step", 3),
                                         ("field", "other"), ("expected", "other"),
                                         ("observed", True), ("observed", "NaN"),
                                         ("observed", float("nan")), ("message", "other")])
def test_wall_error_mutations(graph_host_boundaries: tuple[object, dict[str, object], Path],
                              monkeypatch: pytest.MonkeyPatch, field: str, value: object) -> None:
    """The failed reader rejects changed wall facts and invalid raw encodings."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    failure = RuntimeError("first step failed")
    def fail_step(*_args: object, **_kwargs: object) -> None:
        """Leave an empty joined prefix."""
        raise failure
    monkeypatch.setattr(graph, "_selected_step", fail_step)
    with pytest.raises(RuntimeError):
        _run_worker(resolved, result)
    path = Path(_os_path(result / "summary.json"))
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["checks"]["wall_time"]["errors"][0][field] = value
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(graph.ExistingResultError):
        graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("saved_available,fresh_available,damage,outcome", [
    (True, False, "none", "matching"),
    (False, True, "none", "matching"),
    (False, False, "none", "matching"),
    (True, True, "none", "matching"),
    (False, True, "wall", "conflicting"),
    (False, True, "availability_type", "invalid"),
])
def test_training_summary_availability_observations(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch, saved_available: bool, fresh_available: bool,
        damage: str, outcome: str) -> None:
    """Compare saved and fresh host observations after a joined training failure."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    failure = RuntimeError("first step failed")
    harness = graph._run_harness
    compare = graph._compare_graph_failure_summary
    observations: list[tuple[str, bool]] = []
    phase = "setup"
    written = b""
    compared = False

    def available() -> bool:
        """Return the test-local observation for the active boundary."""
        value = saved_available if phase == "saved" else fresh_available
        observations.append((phase, value))
        return value

    def fail_step(*_args: object, **_kwargs: object) -> None:
        """Stop the first step before it becomes a confirmed row."""
        raise failure

    def run_and_save(*args: object, **kwargs: object) -> object:
        """Write an observed prefix after the actual harness joins."""
        nonlocal phase, written
        try:
            return harness(*args, **kwargs)
        except RuntimeError as caught:
            assert caught is failure and caught.graph_join_succeeded
            phase = "saved"
            summary = graph._graph_prefix_summary(config, result, caught)
            assert summary["execution_checks"]["cuda_available"] is saved_available
            if damage == "wall":
                summary["checks"]["wall_time"]["errors"][0]["observed"] = 2.0
            elif damage == "availability_type":
                summary["execution_checks"]["cuda_available"] = 0
            written = json.dumps(summary).encode("utf-8")
            summary_path.write_bytes(written)
            phase = "fresh"
            raise

    def compare_spy(*args: object, **kwargs: object) -> None:
        """Call the real worker comparison and record that it was reached."""
        nonlocal compared
        compared = True
        compare(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", available)
    monkeypatch.setattr(graph, "_selected_step", fail_step)
    monkeypatch.setattr(graph, "_run_harness", run_and_save)
    monkeypatch.setattr(graph, "_compare_graph_failure_summary", compare_spy)
    with pytest.raises(RuntimeError, match="first step failed") as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and compared
    assert ("saved", saved_available) in observations
    assert ("fresh", fresh_available) in observations
    assert summary_path.read_bytes() == written
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "training"
    assert status["completed_global_step"] == -1
    notes = " ".join(getattr(failure, "__notes__", [])).lower()
    assert f"existing summary {outcome}" in notes


@pytest.mark.parametrize("case,outcome", [("matching", "matching"), ("different", "conflicting"),
                                          ("invalid", "invalid")])
def test_publication_summary_availability_comparison(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch, case: str, outcome: str) -> None:
    """Compare publication bytes against the original completed harness facts."""
    _, _, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    harness = graph._run_harness
    compare = graph._compare_graph_failure_summary
    written = b""
    expected_available: bool | None = None
    compared = False

    def run_and_save(*args: object, **kwargs: object) -> object:
        """Save a fixture-owned competing summary after the real harness joins."""
        nonlocal written, expected_available
        value = harness(*args, **kwargs)
        document = copy.deepcopy(value["summary"])
        expected_available = document["execution_checks"]["cuda_available"]
        assert type(expected_available) is bool
        if case == "different":
            document["execution_checks"]["cuda_available"] = not expected_available
        elif case == "invalid":
            document["execution_checks"]["cuda_available"] = 0
        written = json.dumps(document).encode("utf-8")
        summary_path.write_bytes(written)
        return value

    def compare_spy(*args: object, **kwargs: object) -> None:
        """Check that the worker supplies the original summary to the real comparison."""
        nonlocal compared
        compared = True
        assert kwargs["expected"]["execution_checks"]["cuda_available"] is expected_available
        compare(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(graph, "_run_harness", run_and_save)
    monkeypatch.setattr(graph, "_compare_graph_failure_summary", compare_spy)
    with pytest.raises(graph.ExistingResultError, match="summary already exists") as caught:
        _run_worker(resolved, result)
    assert compared and expected_available is False
    assert summary_path.read_bytes() == written
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "output"
    assert status["completed_global_step"] == 1
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    assert f"existing summary {outcome}" in notes


@pytest.mark.parametrize("case", ["malformed", "wrong_schema", "match", "different", "unreadable", "uncomparable"])
def test_training_preserves_existing_summary(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                              monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """An unexpected summary remains unchanged and is noted on the primary failure."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    failure = RuntimeError("first step failed")
    expected = {
        "format_version": "cat_graph_scaling_summary_v1", "algorithm": config.algorithm,
        "steps": 2, "batch_size": config.batch_size, "active_fraction": config.active_fraction,
        "selected_expert_count": 2, "expert_count": 16, "summary_scope": "confirmed_prefix",
        "completed_steps": 0, "wall_time_seconds": None, "cuda_complete_step_ms_total": None,
        "cuda_complete_step_ms_mean": None, "calculated_flops": None, "input_digest": None,
        "target_digest": None, "active_schedule_digest": None, "final_parameter_digest": None,
        "checks": {
            "quality": {"state": "not_applicable", "errors": []},
            "wall_time": {"state": "error", "errors": [{"code": "prefix_wall_time_unavailable",
                "global_step": 0, "field": "wall_time_seconds", "expected": "complete successful trajectory",
                "observed": 1.0, "message": "Elapsed time includes an incomplete step."}]},
            "gpu_time": {"state": "error", "errors": [{"code": "graph_gpu_time_no_confirmed_steps",
                "global_step": 0, "field": "cuda_complete_step_ms", "expected": "at least one confirmed step",
                "observed": 0, "message": "No confirmed step GPU timing is available."}]},
            "flops": {"state": "error", "errors": [{"code": "graph_flops_no_confirmed_steps",
                "global_step": 0, "field": "calculated_flops", "expected": "at least one confirmed step",
                "observed": 0, "message": "No confirmed step FLOP evidence is available."}]},
            "memory": {"state": "not_applicable", "errors": []},
            "resources": {"state": "not_applicable", "errors": []}},
        "execution_checks": {"format_version": "cat_graph_scaling_checks_v1", "cuda_required": True,
            "cuda_available": False, "device": "cuda", "uses_ordinary_training": False,
            "uses_cat_estimator_state": False, "mask_after_backward_is_negative_control": False,
            "flops_follow_selected_experts": True, "dense_forward_backward_flops": False}}
    if case == "different":
        expected["checks"]["wall_time"]["errors"][0]["observed"] = 2.0
    contents = b"{" if case == "malformed" else b"{}" if case == "wrong_schema" else json.dumps(expected).encode()
    if case == "unreadable":
        read_bytes = Path.read_bytes
        reached = False
        def blocked_read(path: Path, *args: object, **kwargs: object) -> bytes:
            """Fail reads only for the newly created summary."""
            nonlocal reached
            if path == summary_path and not reached:
                reached = True
                raise OSError("summary read denied")
            return read_bytes(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_bytes", blocked_read)
    elif case == "uncomparable":
        def unavailable(*_args: object, **_kwargs: object) -> object:
            """Make construction of expected facts fail explicitly."""
            raise OSError("facts unavailable")
        monkeypatch.setattr(graph, "_graph_prefix_summary", unavailable)
    def fail_step(*_args: object, **_kwargs: object) -> None:
        """Place conflicting test-owned bytes before the worker handles failure."""
        summary_path.write_bytes(contents)
        raise failure
    monkeypatch.setattr(graph, "_selected_step", fail_step)
    with pytest.raises(RuntimeError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure
    if case == "unreadable":
        assert reached
    assert summary_path.read_bytes() == contents
    notes = " ".join(getattr(failure, "__notes__", [])).lower()
    assert "summary" in notes
    assert {"match": "matching", "different": "conflict", "malformed": "invalid",
            "wrong_schema": "invalid", "unreadable": "unavailable", "uncomparable": "unavailable"}[case] in notes


@pytest.mark.parametrize("position,training", [(1, False), (2, False), (3, False), (1, True), (2, True)])
@pytest.mark.parametrize("boundary", ["partial", "write", "flush", "fsync", "status_before", "status_after"])
def test_row_persistence_matrix(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                monkeypatch: pytest.MonkeyPatch, position: int, training: bool, boundary: str) -> None:
    """Retain only rows confirmed across each real persistence boundary."""
    _, _, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch, steps=3)
    failure = OSError("row persistence failed")
    training_failure = RuntimeError("later training failure")
    original_step = graph._selected_step
    step_count = 0
    def fail_third(*args: object, **kwargs: object) -> object:
        """Leave two completed steps before the training failure."""
        nonlocal step_count
        step_count += 1
        if step_count == 3:
            raise training_failure
        return original_step(*args, **kwargs)
    if training:
        monkeypatch.setattr(graph, "_selected_step", fail_third)
    original_open = Path.open
    original_fsync = graph.os.fsync
    original_atomic = graph.write_json_atomic
    state = {"lines": [], "fd": None, "injected": False}
    steps_path = Path(_os_path(result / "steps.jsonl"))

    class Stream:
        """Inject failures while keeping the real JSONL stream and flushes."""
        def __init__(self, wrapped: object) -> None:
            self.wrapped = wrapped
        def __enter__(self) -> object:
            self.wrapped.__enter__()
            return self
        def __exit__(self, *args: object) -> object:
            return self.wrapped.__exit__(*args)
        def write(self, line: str) -> int:
            state["lines"].append(line)
            if len(state["lines"]) == position and boundary in {"partial", "write"}:
                state["injected"] = True
                if boundary == "partial":
                    self.wrapped.write(line[:20])
                raise failure
            return self.wrapped.write(line)
        def flush(self) -> None:
            self.wrapped.flush()
            if len(state["lines"]) == position and boundary == "flush":
                state["injected"] = True
                raise failure
        def fileno(self) -> int:
            state["fd"] = self.wrapped.fileno()
            return state["fd"]

    def open_file(path: Path, *args: object, **kwargs: object) -> object:
        """Wrap only the new test result's append stream."""
        wrapped = original_open(path, *args, **kwargs)
        return Stream(wrapped) if path == steps_path and args and args[0] == "a" else wrapped

    def fsync(fd: int) -> None:
        """Fail the row fsync at the selected step."""
        if boundary == "fsync" and len(state["lines"]) == position and fd == state["fd"] and not state["injected"]:
            state["injected"] = True
            raise failure
        original_fsync(fd)

    def atomic(path: Path, payload: object) -> None:
        """Fail before or after the selected running-status replacement."""
        hit = (boundary in {"status_before", "status_after"} and path.name == "status.json"
               and payload["state"] == "running" and payload["completed_global_step"] == position - 1)
        if hit and not state["injected"]:
            state["injected"] = True
            if boundary == "status_after":
                original_atomic(path, payload)
            raise failure
        original_atomic(path, payload)

    monkeypatch.setattr(Path, "open", open_file)
    monkeypatch.setattr(graph.os, "fsync", fsync)
    monkeypatch.setattr(graph, "write_json_atomic", atomic)
    with pytest.raises(RuntimeError if training else OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is (training_failure if training else failure) and state["injected"]
    if training:
        assert step_count == 3
        assert "row persistence failed" in " ".join(caught.value.__notes__)
    expected_lines = state["lines"][:position - 1]
    if boundary == "partial":
        expected_lines = expected_lines + [state["lines"][-1][:20]]
    elif boundary not in {"write"}:
        expected_lines = state["lines"]
    expected_bytes = "".join(expected_lines).replace("\n", os.linesep).encode("utf-8")
    assert steps_path.read_bytes() == expected_bytes
    confirmed = position if boundary == "status_after" else position - 1
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["completed_global_step"] == confirmed - 1
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    assert summary["completed_steps"] == confirmed
    assert summary["cuda_complete_step_ms_total"] == (4.0 * confirmed if confirmed else None)
    assert len(summary["checks"]["flops"]["errors"]) == (0 if confirmed else 1)
    if confirmed < 3:
        assert summary["checks"]["wall_time"]["errors"][0] == {
                "code": "prefix_wall_time_unavailable", "global_step": confirmed, "field": "wall_time_seconds",
                "expected": "complete successful trajectory", "observed": 1.0,
                "message": ("Elapsed time includes an incomplete step." if training else
                            "The joined interval covers more work than the persisted prefix.")}
    else:
        assert summary["wall_time_seconds"] == 1.0
    graph._verify_graph_failure_output(result_dir=result, config=config)
    with pytest.raises(graph.ExistingResultError):
        graph._verify_graph_scaling_worker_result(result_dir=result,
                expected_resolved_sha256=graph._sha256_file(resolved))


@pytest.mark.parametrize("boundary", ["before", "after", "persistent"])
@pytest.mark.parametrize("summary_failure", [False, True])
@pytest.mark.parametrize("clock_failure", [False, True])
def test_failed_status_publication(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                   monkeypatch: pytest.MonkeyPatch, boundary: str, summary_failure: bool,
                                   clock_failure: bool) -> None:
    """Keep the actual status and primary exception when failed-status writing fails."""
    _, _, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    failure = RuntimeError("training failed")
    status_error = OSError("failed status publication")
    summary_error = OSError("summary publication")
    original_atomic = graph.write_json_atomic
    original_clock = graph.time.perf_counter
    clock_calls = 0
    before_status = Path(_os_path(result / "status.json")).read_bytes()
    state = {"status_attempts": 0, "summary_attempts": 0, "after_bytes": None}

    def fail_step(*_args: object, **_kwargs: object) -> None:
        """Fail before the first step completes."""
        raise failure

    def clock() -> float:
        """Fail the stop read only after the host fixture's successful final join."""
        nonlocal clock_calls
        clock_calls += 1
        value = original_clock()
        if clock_failure and clock_calls == 2:
            raise OSError("joined clock publication failure")
        return value

    def atomic(path: Path, payload: object) -> None:
        """Fail only the selected test-owned output writes."""
        if path.name == "summary.json" and summary_failure:
            state["summary_attempts"] += 1
            raise summary_error
        if path.name == "status.json" and payload["state"] == "failed":
            state["status_attempts"] += 1
            if boundary == "after":
                original_atomic(path, payload)
                state["after_bytes"] = Path(_os_path(path)).read_bytes()
            raise status_error
        original_atomic(path, payload)

    monkeypatch.setattr(graph, "_selected_step", fail_step)
    monkeypatch.setattr(graph, "write_json_atomic", atomic)
    monkeypatch.setattr(graph.time, "perf_counter", clock)
    with pytest.raises(RuntimeError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and state["status_attempts"] == 1
    assert state["summary_attempts"] == int(summary_failure)
    status_bytes = Path(_os_path(result / "status.json")).read_bytes()
    assert status_bytes == (state["after_bytes"] if boundary == "after" else before_status)
    status = json.loads(status_bytes)
    assert status["state"] == ("failed" if boundary == "after" else "running")
    assert status["completed_global_step"] == -1
    notes = " ".join(failure.__notes__)
    assert "failed status publication" in notes
    assert clock_calls == 2
    if clock_failure:
        assert "joined clock publication failure" in notes
    if summary_failure:
        assert "summary publication" in notes
    else:
        assert Path(_os_path(result / "summary.json")).is_file()
        if clock_failure:
            summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
            assert summary["checks"]["wall_time"]["errors"][0]["observed"] is None


@pytest.mark.parametrize("failure_stage", ["setup", "join"])
def test_unjoined_existing_summary(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                  monkeypatch: pytest.MonkeyPatch, failure_stage: str) -> None:
    """Keep existing summary bytes unverified when no joined observation exists."""
    _, state, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    summary_path.write_bytes(b"existing summary")
    if failure_stage == "setup":
        primary = RuntimeError("setup failed")
        def fail_setup() -> None:
            """Fail before the interval begins."""
            raise primary
        monkeypatch.setattr(graph, "_require_cuda", fail_setup)
    else:
        state["fail_join"] = True
        primary = None
    with pytest.raises(RuntimeError) as caught:
        _run_worker(resolved, result)
    if primary is not None:
        assert caught.value is primary
    assert summary_path.read_bytes() == b"existing summary"
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["completed_global_step"] == -1
    assert status["failure_stage"] == ("setup" if failure_stage == "setup" else "training")
    assert not Path(_os_path(result / "steps.jsonl")).exists()
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    assert "summary" in notes and ("unverified" in notes or "unavailable" in notes)


@pytest.mark.parametrize("boundary", ["cuda", "model", "memory", "allocation", "initial_join", "clock",
                                      "final_join", "training_then_join"])
@pytest.mark.parametrize("existing", [False, True])
def test_setup_and_join_failure_boundaries(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                           monkeypatch: pytest.MonkeyPatch, boundary: str, existing: bool) -> None:
    """Report pre-clock and unjoined failures without reading or inventing summary facts."""
    _, state, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    if existing:
        summary_path.write_bytes(b"prior summary")
    primary = RuntimeError("injected boundary failure")
    reached = []
    read_text = Path.read_text

    def fail(*_args: object, **_kwargs: object) -> None:
        """Inject the selected host boundary failure."""
        reached.append(boundary)
        raise primary

    def reject_summary_read(path: Path, *args: object, **kwargs: object) -> str:
        """Ensure an unjoined summary is never interpreted as verified."""
        if path == summary_path:
            raise AssertionError("unjoined summary was read")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", reject_summary_read)
    if boundary == "cuda":
        monkeypatch.setattr(graph, "_require_cuda", fail)
    elif boundary == "model":
        monkeypatch.setattr(graph, "_SixteenExpertModel", fail)
    elif boundary == "memory":
        def no_memory() -> tuple[int, int]:
            """Make the real memory preflight reject the requested snapshots."""
            reached.append(boundary)
            return (0, 0)
        monkeypatch.setattr(torch.cuda, "mem_get_info", no_memory)
    elif boundary == "allocation":
        monkeypatch.setattr(graph, "_GraphSnapshots", fail)
    elif boundary == "initial_join":
        class Stream:
            """Fail the initial host stream synchronisation."""
            def synchronize(self) -> None:
                fail()
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream())
    elif boundary == "clock":
        monkeypatch.setattr(graph.time, "perf_counter", fail)
    else:
        state["fail_join"] = True
        if boundary == "training_then_join":
            monkeypatch.setattr(graph, "_selected_step", fail)

    with pytest.raises(RuntimeError) as caught:
        _run_worker(resolved, result)
    if boundary in {"cuda", "model", "clock", "training_then_join"}:
        assert caught.value is primary
    elif boundary in {"allocation", "initial_join"}:
        assert caught.value.__cause__ is primary
    if boundary not in {"memory", "final_join"}:
        assert reached == [boundary]
    elif boundary == "memory":
        assert reached == [boundary] and "preflight" in str(caught.value)
    else:
        assert state["joins"] == 2
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["completed_global_step"] == -1
    assert status["failure_stage"] == ("training" if boundary in {"final_join", "training_then_join"} else "setup")
    assert not Path(_os_path(result / "steps.jsonl")).exists()
    assert not hasattr(caught.value, "graph_elapsed_seconds")
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    if existing:
        assert summary_path.read_bytes() == b"prior summary"
        assert "summary" in notes and ("unverified" in notes or "unavailable" in notes)
    else:
        assert not summary_path.exists()
    if boundary == "training_then_join":
        assert "join failed" in notes


def test_joined_prefix_reader_failure(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """A post-join prefix-reader failure keeps the joined clock and output stage."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    original_read = graph._read_committed_graph_rows
    failure = OSError("joined prefix read failed")
    attempts = 0
    def fail_once(*args: object, **kwargs: object) -> object:
        """Fail the first read after all rows have actually been persisted."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            assert sum(event[0] == "persist" for event in state["events"]) == 2
            raise failure
        return original_read(*args, **kwargs)
    monkeypatch.setattr(graph, "_read_committed_graph_rows", fail_once)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and attempts >= 1
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "output"
    assert status["completed_global_step"] == 1
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    assert summary["completed_steps"] == 2 and summary["wall_time_seconds"] == 1.0
    graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("training,existing,flush_failure", [(False, False, False), (False, True, False),
                                                             (True, False, False), (True, True, False),
                                                             (True, False, True)])
def test_joined_clock_failure_contract(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                       monkeypatch: pytest.MonkeyPatch, training: bool, existing: bool,
                                       flush_failure: bool) -> None:
    """A joined stop-clock error retains completed rows and the first exception."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    if existing:
        summary_path.write_bytes(b"{}")
    clock = graph.time.perf_counter
    calls = 0
    clock_error = OSError("stop clock failed")
    training_error = RuntimeError("training failed")
    output_error = OSError("output failed")
    original_step = graph._selected_step
    steps = 0
    def measured_clock() -> float:
        """Fail only the stop read after the actual substituted final join."""
        nonlocal calls
        calls += 1
        value = clock()
        if calls == 2:
            assert state["joins"] == 2
            raise clock_error
        return value
    def fail_second(*args: object, **kwargs: object) -> object:
        """Keep the first step before a training error."""
        nonlocal steps
        steps += 1
        if steps == 2:
            raise training_error
        return original_step(*args, **kwargs)
    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    if training:
        monkeypatch.setattr(graph, "_selected_step", fail_second)
    if flush_failure or (existing and not training):
        original_persist = graph._persist_graph_step
        def fail_flush(*args: object) -> None:
            """Fail after one real status-confirmed row."""
            original_persist(*args)
            if flush_failure:
                raise OSError("flush failed")
            if sum(event[0] == "persist" for event in state["events"]) == 2:
                raise output_error
        monkeypatch.setattr(graph, "_persist_graph_step", fail_flush)
    if not training and not existing:
        _run_worker(resolved, result)
        status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert calls == 2 and state["joins"] == 2
        assert status["state"] == "completed" and status["completed_global_step"] == 1
        assert summary["wall_time_seconds"] is None
        assert summary["checks"]["wall_time"]["errors"][0]["observed"] is None
        return
    with pytest.raises(RuntimeError if training else OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is (training_error if training else output_error)
    assert calls == 2 and state["joins"] == 2
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == ("training" if training else "output")
    assert status["completed_global_step"] == (0 if training else 1)
    notes = " ".join(getattr(caught.value, "__notes__", [])).lower()
    if training:
        assert "stop clock failed" in notes
    if flush_failure:
        assert "flush failed" in notes
    if existing:
        assert summary_path.read_bytes() == b"{}" and "summary" in notes
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["completed_steps"] == (1 if training else 2)
        assert summary["wall_time_seconds"] is None
        assert summary["checks"]["wall_time"]["errors"][0]["observed"] is None
        graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("case", ["match", "different", "invalid", "unavailable"])
def test_missing_clock_existing_summary_comparison(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                                   monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Compare or preserve existing summary bytes after a joined clock failure."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    clock = graph.time.perf_counter
    persist = graph._persist_graph_step
    read = graph._graph_failure_rows
    calls = 0
    created = False
    reached = False
    contents = b""
    clock_failure = OSError("stop clock failed")
    failure = OSError("post-join output failed")

    def measured_clock() -> float:
        """Fail the real host stop boundary after a successful join."""
        nonlocal calls
        calls += 1
        value = clock()
        if calls == 2:
            raise clock_failure
        return value

    def committed(*args: object) -> None:
        """Create a competing summary after both actual rows are confirmed."""
        nonlocal created, contents
        persist(*args)
        if sum(event[0] == "persist" for event in state["events"]) == 2:
            observation = OSError("observation")
            observation.graph_failure_stage = "output"
            observation.graph_elapsed_seconds = 2.0 if case == "different" else None
            expected = graph._graph_prefix_summary(config, result, observation)
            contents = b"{" if case == "invalid" else json.dumps(expected).encode("utf-8")
            summary_path.write_bytes(contents)
            created = True
            raise failure

    def rows(*args: object, **kwargs: object) -> object:
        """Keep comparison unavailable when the actual row reader fails."""
        nonlocal reached
        if created and case == "unavailable":
            reached = True
            raise OSError("comparison reader unavailable")
        return read(*args, **kwargs)

    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    monkeypatch.setattr(graph, "_persist_graph_step", committed)
    monkeypatch.setattr(graph, "_graph_failure_rows", rows)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and created and calls == 2 and state["joins"] == 2
    assert summary_path.read_bytes() == contents
    notes = " ".join(failure.__notes__).lower()
    assert {"match": "matching", "different": "conflicting", "invalid": "invalid",
            "unavailable": "unavailable"}[case] in notes
    if case == "unavailable":
        assert reached and "comparison reader unavailable" in notes
        assert "summary invalid" not in notes
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "output"
    assert status["completed_global_step"] == 1
    if case == "match":
        graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("boundary", ["reader", "replay", "summary"])
@pytest.mark.parametrize("existing", [False, True])
def test_post_join_lifecycle_escapes(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                     monkeypatch: pytest.MonkeyPatch, boundary: str, existing: bool) -> None:
    """A post-join escape retains output stage and raw time for reporting."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    if existing:
        summary_path.write_bytes(b"{}")
    failure = OSError("post-join injected failure")
    targets = {"reader": "_read_committed_graph_rows",
               "replay": "_update_tensor_digest", "summary": "_graph_wall_result"}
    name = targets[boundary]
    original = getattr(graph, name)
    calls = 0
    def fail_once(*args: object, **kwargs: object) -> object:
        """Inject only after both actual rows are confirmed."""
        nonlocal calls
        if sum(event[0] == "persist" for event in state["events"]) == 2:
            calls += 1
            if calls == 1:
                raise failure
        return original(*args, **kwargs)
    monkeypatch.setattr(graph, name, fail_once)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and calls >= 1 and state["joins"] == 2
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "failed" and status["failure_stage"] == "output"
    assert status["completed_global_step"] == 1
    if existing:
        assert summary_path.read_bytes() == b"{}"
        assert "summary" in " ".join(getattr(failure, "__notes__", [])).lower()
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["completed_steps"] == 2 and summary["wall_time_seconds"] == 1.0
        graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("existing", [False, True])
def test_persistent_post_join_reader_failure(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                             monkeypatch: pytest.MonkeyPatch, existing: bool) -> None:
    """Keep actual output when both reporting and status validation cannot read rows."""
    _, state, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    if existing:
        summary_path.write_bytes(b"existing summary")
    failure = OSError("persistent row reader failure")
    original_prefix = graph._committed_graph_prefix
    original_rows = graph._graph_failure_rows
    activated = False
    comparison_reached = False

    def fail_reader(*_args: object, **_kwargs: object) -> None:
        """Fail after both real rows have been confirmed."""
        nonlocal activated
        assert sum(event[0] == "persist" for event in state["events"]) == 2
        activated = True
        raise failure

    def fail_boundary(*args: object, **kwargs: object) -> object:
        """Make the same stored boundary unreadable during failed-status publication."""
        if activated:
            raise OSError("persistent status boundary failure")
        return original_prefix(*args, **kwargs)

    def fail_comparison(*args: object, **kwargs: object) -> object:
        """Fail the comparison read after the original row-reader error."""
        nonlocal comparison_reached
        if existing and activated:
            comparison_reached = True
            raise OSError("persistent comparison row failure")
        return original_rows(*args, **kwargs)

    monkeypatch.setattr(graph, "_read_committed_graph_rows", fail_reader)
    monkeypatch.setattr(graph, "_committed_graph_prefix", fail_boundary)
    monkeypatch.setattr(graph, "_graph_failure_rows", fail_comparison)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and activated and state["joins"] == 2
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["state"] == "running" and status["completed_global_step"] == 1
    notes = " ".join(failure.__notes__).lower()
    assert "persistent status boundary failure" in notes
    if existing:
        assert comparison_reached and "persistent comparison row failure" in notes
        assert "unavailable" in notes and "summary invalid" not in notes
        assert summary_path.read_bytes() == b"existing summary"
    else:
        assert "persistent row reader failure" in notes
        assert not summary_path.exists()


@pytest.mark.parametrize("elapsed,observed", [(-1.0, -1.0), (float("nan"), "nan"),
                                               (float("inf"), "inf"), (-float("inf"), "-inf")])
@pytest.mark.parametrize("boundary", ["reader", "replay"])
@pytest.mark.parametrize("algorithm", ["full_backward", "mask_after_backward", "graph_closed"])
def test_post_join_invalid_clock(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                 monkeypatch: pytest.MonkeyPatch, elapsed: float, observed: object,
                                 boundary: str, algorithm: str) -> None:
    """Retain the raw invalid joined clock across later reader and replay errors."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch, algorithm=algorithm)
    clock = graph.time.perf_counter
    clock_calls = 0
    def measured_clock() -> float:
        nonlocal clock_calls
        clock_calls += 1
        clock()
        return 0.0 if clock_calls == 1 else elapsed
    monkeypatch.setattr(graph.time, "perf_counter", measured_clock)
    name = "_read_committed_graph_rows" if boundary == "reader" else "_update_tensor_digest"
    original = getattr(graph, name)
    failure = OSError("post-join invalid clock escape")
    injected = False
    def fail_once(*args: object, **kwargs: object) -> object:
        nonlocal injected
        if not injected and sum(event[0] == "persist" for event in state["events"]) == 2:
            injected = True
            raise failure
        return original(*args, **kwargs)
    monkeypatch.setattr(graph, name, fail_once)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and injected and clock_calls == 2
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["failure_stage"] == "output" and status["completed_global_step"] == 1
    summary = json.loads(Path(_os_path(result / "summary.json")).read_text(encoding="utf-8"))
    error = summary["checks"]["wall_time"]["errors"][0]
    assert error["code"] == "graph_wall_time_invalid" and error["observed"] == observed
    assert summary["wall_time_seconds"] is None and summary["completed_steps"] == 2
    assert error == {"code": "graph_wall_time_invalid", "global_step": 1, "field": "wall_time_seconds",
                     "expected": "finite non-negative elapsed seconds", "observed": observed,
                     "message": "Graph wall time is invalid."}
    assert summary["checks"]["gpu_time"]["state"] == "ok"
    assert summary["checks"]["flops"]["state"] == "ok"
    assert summary["input_digest"] is None and summary["active_schedule_digest"] is None
    graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("existing", [False, True])
def test_post_join_timing_derivation_failure(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                             monkeypatch: pytest.MonkeyPatch, existing: bool) -> None:
    """Retain joined facts when deriving the invalid GPU timing check fails once."""
    _, state, result = graph_host_boundaries
    resolved, config = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    if existing:
        summary_path.write_bytes(b"{}")
    event_factory = torch.cuda.Event
    created = 0
    def event(**kwargs: object) -> object:
        """Return a real host fixture event with an invalid first reading."""
        nonlocal created
        item = event_factory(**kwargs)
        created += 1
        if created == 1:
            item.elapsed_time = lambda _end: -1.0
        return item
    monkeypatch.setattr(torch.cuda, "Event", event)
    original_read = graph._read_committed_graph_rows
    original_error = graph._graph_timing_error
    failure = OSError("timing derivation failed")
    ready = False
    injected = False
    def read(*args: object, **kwargs: object) -> object:
        """Mark the post-join reader after actual row persistence."""
        nonlocal ready
        rows = original_read(*args, **kwargs)
        ready = True
        return rows
    def timing_error(*args: object, **kwargs: object) -> object:
        """Fail once in the post-join timing-check derivation."""
        nonlocal injected
        if ready and not injected:
            injected = True
            raise failure
        return original_error(*args, **kwargs)
    monkeypatch.setattr(graph, "_read_committed_graph_rows", read)
    monkeypatch.setattr(graph, "_graph_timing_error", timing_error)
    with pytest.raises(OSError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and injected and state["joins"] == 2
    status = json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    assert status["failure_stage"] == "output" and status["completed_global_step"] == 1
    if existing:
        assert summary_path.read_bytes() == b"{}"
        assert "summary" in " ".join(failure.__notes__).lower()
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["wall_time_seconds"] == 1.0 and summary["completed_steps"] == 2
        assert summary["checks"]["gpu_time"]["errors"][0]["observed"]["cuda_complete_step_ms"] == -1.0
        assert summary["checks"]["flops"]["state"] == "ok"
        assert summary["cuda_complete_step_ms_total"] is None
        assert summary["cuda_complete_step_ms_mean"] is None
        graph._verify_graph_failure_output(result_dir=result, config=config)


@pytest.mark.parametrize("stage", ["setup", "join"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("boundary", ["before", "after", "persistent"])
def test_unjoined_failed_status_publication(graph_host_boundaries: tuple[object, dict[str, object], Path],
                                            monkeypatch: pytest.MonkeyPatch, stage: str, existing: bool,
                                            boundary: str) -> None:
    """Preserve unjoined facts if the failed-status write itself fails."""
    _, state, result = graph_host_boundaries
    resolved, _ = _worker_config(result, monkeypatch)
    summary_path = Path(_os_path(result / "summary.json"))
    if existing:
        summary_path.write_bytes(b"existing summary")
    status_path = Path(_os_path(result / "status.json"))
    initial = status_path.read_bytes()
    failure = RuntimeError("unjoined primary")
    atomic = graph.write_json_atomic
    original_stream = torch.cuda.current_stream
    writes = 0
    after_bytes = None

    def model() -> None:
        """Fail before the interval starts."""
        raise failure

    class Stream:
        """Fail the final host join after preserving the initial join."""
        def synchronize(self) -> None:
            original_stream().synchronize()
            if state["joins"] == 2:
                raise failure

    def write(path: Path, payload: object) -> None:
        """Fail around the actual failed-status replacement."""
        nonlocal writes, after_bytes
        if path.name == "status.json" and payload["state"] == "failed":
            writes += 1
            if boundary == "after":
                atomic(path, payload)
                after_bytes = Path(_os_path(path)).read_bytes()
            raise OSError("failed status write")
        atomic(path, payload)

    if stage == "setup":
        monkeypatch.setattr(graph, "_SixteenExpertModel", model)
    else:
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream())
    monkeypatch.setattr(graph, "write_json_atomic", write)
    with pytest.raises(RuntimeError) as caught:
        _run_worker(resolved, result)
    assert caught.value is failure and writes == 1
    assert status_path.read_bytes() == (after_bytes if boundary == "after" else initial)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["completed_global_step"] == -1
    assert status["state"] == ("failed" if boundary == "after" else "running")
    if boundary == "after":
        assert status["failure_stage"] == ("setup" if stage == "setup" else "training")
    notes = " ".join(failure.__notes__).lower()
    assert "failed status write" in notes
    if existing:
        assert summary_path.read_bytes() == b"existing summary" and "unavailable" in notes
    else:
        assert not summary_path.exists()
