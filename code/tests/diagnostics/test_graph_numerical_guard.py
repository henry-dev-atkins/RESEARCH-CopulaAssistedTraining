"""Host boundary checks for graph numerical-failure publication."""

import importlib.util
import json
import socket
import subprocess
from pathlib import Path

import pytest
import torch

from diagnostics import graph_scaling as graph

_spec = importlib.util.spec_from_file_location(
        "graph_guard_test_helpers", Path(__file__).with_name("test_graph_scaling.py")
        )
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
graph_host_boundaries = _helpers.graph_host_boundaries
graph_host_forbidden_boundaries = _helpers.graph_host_forbidden_boundaries


@pytest.fixture(autouse=True)
def forbid_external_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject network, subprocess, native loading and CUDA initialisation."""
    def forbidden(*args: object, **kwargs: object) -> None:
        """Fail if this host test reaches an external boundary."""
        raise AssertionError("host guard test reached a forbidden boundary")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(torch.ops, "load_library", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


@pytest.mark.parametrize("failure_step", [0, 1])
def test_device_failure_publishes_only_joined_confirmed_prefix(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch, failure_step: int,
        ) -> None:
    """A device failure excludes its step and queued suffix after the join."""
    config, state, result_dir = graph_host_boundaries

    def read_guard(*args: object, **kwargs: object) -> tuple[int, int, str]:
        """Return a simulated joined device latch for the host boundary."""
        assert state["joins"] == 2
        return failure_step - 1, failure_step, "non-finite gradient"

    monkeypatch.setattr(graph, "_read_graph_guard", read_guard, raising=False)
    with pytest.raises(RuntimeError, match="non-finite gradient"):
        graph._run_harness(config, result_dir)
    rows_path = result_dir / "steps.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.exists() else []
    assert [row["step"] for row in rows] == list(range(failure_step))
    status = json.loads((result_dir / "status.json").read_text(encoding="utf-8"))
    assert status["completed_global_step"] == failure_step - 1


def test_failed_join_never_reads_device_latch(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A failed join leaves the latch unread and the persisted prefix unchanged."""
    config, state, result_dir = graph_host_boundaries
    state["fail_join"] = True

    def forbidden_read(*args: object, **kwargs: object) -> None:
        """Reject reads of unjoined device state."""
        raise AssertionError("device latch read after failed join")

    monkeypatch.setattr(graph, "_read_graph_guard", forbidden_read, raising=False)
    with pytest.raises(RuntimeError, match="injected final join failure"):
        graph._run_harness(config, result_dir)
    assert not (result_dir / "steps.jsonl").exists()
    status = json.loads((result_dir / "status.json").read_text(encoding="utf-8"))
    assert status["completed_global_step"] == -1


def test_host_failure_after_guard_preserves_submitted_prefix(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A host failure after a device update excludes its unsubmitted step."""
    config, state, result_dir = graph_host_boundaries
    original = graph._selected_step
    calls = 0

    def fail_after_update(*args: object, **kwargs: object) -> object:
        """Raise after the second step has queued its guarded update."""
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == 2:
            raise RuntimeError("injected host failure after update")
        return result

    monkeypatch.setattr(graph, "_selected_step", fail_after_update)
    with pytest.raises(RuntimeError, match="injected host failure after update"):
        graph._run_harness(config, result_dir)
    rows = [json.loads(line) for line in (result_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [0]
    assert state["joins"] == 2


def test_numerical_failure_remains_primary_when_persistence_fails(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A secondary output failure does not replace the device failure."""
    config, _, result_dir = graph_host_boundaries
    monkeypatch.setattr(graph, "_read_graph_guard", lambda *_args: (0, 1, "non-finite gradient"))

    def fail_persistence(*args: object, **kwargs: object) -> None:
        """Inject an output failure during confirmed-prefix persistence."""
        raise OSError("injected persistence failure")

    monkeypatch.setattr(graph, "_persist_graph_step", fail_persistence)
    with pytest.raises(RuntimeError, match="non-finite gradient") as caught:
        graph._run_harness(config, result_dir)
    assert any("injected persistence failure" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("difference", [-1, 0])
def test_preflight_accounts_for_guard_storage(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch, difference: int,
        ) -> None:
    """Preflight includes model-sized FP32 scratch and three int32 scalars."""
    config, state, result_dir = graph_host_boundaries
    parameters = tuple(graph._SixteenExpertModel().parameters())
    candidate_bytes = 4 * sum(parameter.numel() for parameter in parameters)
    assert candidate_bytes == 1_060_864
    required = (config.steps * (4 + 2 * candidate_bytes)
                + 4 * config.batch_size * (64 + 64) + candidate_bytes + 12)
    available = required + difference
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (available, available))
    if difference < 0:
        with pytest.raises(RuntimeError, match=f"requires {required} bytes"):
            graph._run_harness(config, result_dir)
        assert state["phase"] == "setup"
    else:
        assert graph._run_harness(config, result_dir)["summary"]["completed_steps"] == 2


def test_partial_persistence_keeps_only_durable_prefix(
        graph_host_boundaries: tuple[object, dict[str, object], Path],
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A second-row failure leaves the first durable row and status intact."""
    config, _, result_dir = graph_host_boundaries
    persist = graph._persist_graph_step
    count = 0

    def fail_second(*args: object, **kwargs: object) -> None:
        """Fail before persisting the second confirmed row."""
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("second row failed")
        persist(*args, **kwargs)

    monkeypatch.setattr(graph, "_persist_graph_step", fail_second)
    with pytest.raises(OSError, match="second row failed"):
        graph._run_harness(config, result_dir)
    rows = [json.loads(line) for line in (result_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in rows] == [0]
    assert json.loads((result_dir / "status.json").read_text(encoding="utf-8"))["completed_global_step"] == 0
