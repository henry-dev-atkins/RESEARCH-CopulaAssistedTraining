"""Host check for direct FLOP worker paths across working directories."""

import json
import subprocess
from pathlib import Path

import pytest

from validation import case_worker, flop_runner
from experiments import subprocess_control


def test_timeout_publishes_failed_case_inventory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A timed-out worker leaves the declared failed-case evidence set."""

    def timeout(*_args: object, **_kwargs: object) -> None:
        raise subprocess_control.BoundedSubprocessTimeout(
            role="direct FLOP worker",
            timeout_seconds=2.0,
        )

    monkeypatch.setattr(flop_runner, "run_bounded", timeout)
    with pytest.raises(flop_runner.FlopValidationError, match="timed out"):
        flop_runner.run_flop_validation(
            "selected_linear_rows",
            dimensions={"batch": 2, "input_width": 4, "output_width": 3, "active_rows": 1, "bias": True},
            repetitions=1,
            output_root=tmp_path / "timeout_result",
            timeout_seconds=2.0,
        )

    root = tmp_path / "timeout_result"
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["pass"] is False
    assert summary["pass"] is False
    assert "timeout" in status["error"].lower()
    assert {path.name for path in root.iterdir() if path.is_file()} == {
        "case_inputs.json", "status.json", "case_summary.json", "checksum.json", "artifact_hashes.json"
    }
    assert not (root / "worker_input.json").exists()


def test_relative_output_reaches_worker_from_subdirectory(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """The worker reads the caller's reserved input after changing directory."""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(case_worker, "case_result", lambda payload: {
        "pass": True,
        "input_checksum_sha256": "a" * 64,
        "output_checksum_sha256": "b" * 64,
    })

    def run_worker(command: list[str], **kwargs: object) -> None:
        with monkeypatch.context() as worker_context:
            worker_context.chdir(kwargs["cwd"])
            case_worker.run_case(command[-2], command[-1])

    monkeypatch.setattr(flop_runner, "run_bounded", run_worker)
    result = flop_runner.run_flop_validation(
        "selected_linear_rows",
        dimensions={"batch": 32, "input_width": 64, "output_width": 32,
                    "active_rows": 8, "bias": True},
        repetitions=1,
        output_root=Path("result"),
    )
    assert result == Path("result")
    assert (tmp_path / result / "case_summary.json").is_file()


def test_real_child_reads_relative_output_and_exits_on_cuda_failure(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """A fresh worker writes failure evidence in the caller's directory."""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    processes = []
    open_process = subprocess_control._open_process

    def track_process(*args: object, **kwargs: object) -> object:
        process, guard = open_process(*args, **kwargs)
        processes.append(process)
        return process, guard

    monkeypatch.setattr(subprocess_control, "_open_process", track_process)
    dimensions = {"batch": 32, "input_width": 64, "output_width": 32,
                  "active_rows": 8, "bias": True}
    with pytest.raises(subprocess.CalledProcessError):
        flop_runner.run_flop_validation(
            "selected_linear_rows", dimensions=dimensions, repetitions=1,
            output_root=Path("real_result"),
        )

    root = tmp_path / "real_result"
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    inputs = json.loads((root / "case_inputs.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["pass"] is False
    assert "FLOP validation requires CUDA" in status["error"]
    assert inputs["dimensions"] == dimensions
    assert (root / "artifact_hashes.json").is_file()
    assert (root / "worker_input.json").is_file()
    summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
    checksum = json.loads((root / "checksum.json").read_text(encoding="utf-8"))
    assert summary["pass"] is False
    assert summary["failure"]["type"] == "FlopValidationError"
    assert checksum["output_checksum_sha256"] is None
    assert checksum["consumed_after_capture"] is False
    assert len(processes) == 1
    assert processes[0].poll() is not None
