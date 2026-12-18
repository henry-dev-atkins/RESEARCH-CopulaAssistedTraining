"""Direct raw instrumentation for one closed workload case."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiments.outputs import reserve_result_directory
from experiments.subprocess_control import BoundedSubprocessTimeout, run_bounded

DEFAULT_INSTRUMENTATION_WORKER_TIMEOUT_SECONDS = 300.0
RAW_CASE = "mnist_linear__baseline_torch"
RAW_DIMENSIONS = {"batch": 32, "input_width": 784, "output_width": 10, "active_rows": 10, "bias": True}


class InstrumentationConfigError(ValueError):
    """Raised when direct instrumentation input is invalid."""


def run_raw_instrumentation(
    case_name: str,
    *,
    dimensions: dict[str, object],
    repetitions: int,
    output_root: str | Path,
    timeout_seconds: float = DEFAULT_INSTRUMENTATION_WORKER_TIMEOUT_SECONDS,
) -> Path:
    """Run raw alternating timed pairs and return ``summary.json``."""
    if case_name != RAW_CASE or dimensions != RAW_DIMENSIONS:
        raise InstrumentationConfigError("only the closed MNIST linear case is supported")
    if repetitions != 7:
        raise InstrumentationConfigError("raw instrumentation requires exactly seven repetitions")
    root = Path(output_root)
    if root.exists():
        raise InstrumentationConfigError("output_root must be absent")
    root = reserve_result_directory(root)
    payload = {"format_version": 1, "case": "selected_linear_rows", "dimensions": {"batch": 32, "input_width": 784, "output_width": 10, "active_rows": 10, "bias": True}, "repetitions": repetitions}
    input_path = root / "worker_input.json"
    input_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    try:
        repository_root = Path(__file__).resolve().parents[2]
        source_root = repository_root / "src"
        environment = dict(os.environ)
        existing_pythonpath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            str(source_root)
            if not existing_pythonpath
            else os.pathsep.join((str(source_root), existing_pythonpath))
        )
        run_bounded(
            [
                sys.executable,
                "-m",
                "validation.case_worker",
                str(input_path.resolve()),
                str(root.resolve()),
                "--raw",
            ],
            role="raw instrumentation worker",
            cwd=repository_root,
            env=environment,
            check=True,
            timeout_seconds=timeout_seconds,
        )
    except BoundedSubprocessTimeout as exc:
        raise InstrumentationConfigError(str(exc)) from exc
    except subprocess.CalledProcessError as exc:
        raise InstrumentationConfigError(
            f"raw instrumentation worker failed with exit code {exc.returncode}"
        ) from exc
    input_path.unlink(missing_ok=True)
    required = {"case_inputs.json", "status.json", "summary.json", "pairs.jsonl", "artifact_hashes.json"}
    actual = {path.name for path in root.iterdir() if path.is_file()}
    if actual != required:
        raise InstrumentationConfigError(f"raw output set is invalid: {sorted(actual)}")
    return root / "summary.json"
