"""Public direct FLOP validation entrypoint."""

from __future__ import annotations

import json
import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Any

from experiments.outputs import reserve_result_directory, write_json_atomic
from experiments.subprocess_control import BoundedSubprocessTimeout, run_bounded

from .flop_cases import FlopValidationError, validate_direct_case

DEFAULT_FLOP_WORKER_TIMEOUT_SECONDS = 300.0


def _write_artifact_hashes(root: Path) -> None:
    """Write the bounded hash inventory for a failed direct case."""

    artifacts = []
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.name == "artifact_hashes.json":
            continue
        data = path.read_bytes()
        artifacts.append({
            "path": path.name,
            "byte_length": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    write_json_atomic(root / "artifact_hashes.json", {
        "format_version": "cat_validation_artifact_hashes_v2",
        "artifacts": artifacts,
    })


def run_flop_validation(
    case_name: str,
    *,
    dimensions: dict[str, object],
    repetitions: int,
    output_root: str | Path,
    timeout_seconds: float = DEFAULT_FLOP_WORKER_TIMEOUT_SECONDS,
) -> Path:
    """Run one direct FLOP case in a fresh process and return its directory."""
    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    payload = validate_direct_case({"format_version": 1, "case": case_name, "dimensions": dimensions, "repetitions": repetitions})
    return _run_worker(payload, output_root, timeout_seconds)


def _run_worker(payload: dict[str, Any], output_root: str | Path, timeout_seconds: float) -> Path:
    """Write one input payload, run the worker, and validate its output set."""
    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    root = Path(output_root)
    if root.exists():
        raise FlopValidationError("output_root must be absent")
    root = reserve_result_directory(root)
    input_path = root / "worker_input.json"
    write_json_atomic(input_path, payload)
    try:
        repo_root = Path(__file__).resolve().parents[2]
        src_root = repo_root / "src"
        env = dict(os.environ)
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(src_root) if not existing_pythonpath else os.pathsep.join((str(src_root), existing_pythonpath))
        run_bounded(
            [sys.executable, "-m", "validation.case_worker", str(input_path.resolve()), str(root.resolve())],
            role="direct FLOP worker",
            cwd=repo_root,
            env=env,
            check=True,
            timeout_seconds=timeout_seconds,
        )
    except BoundedSubprocessTimeout as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        write_json_atomic(root / "case_inputs.json", payload)
        write_json_atomic(root / "case_summary.json", {
            "format_version": "cat_flop_case_summary_v1",
            "case": payload["case"],
            "dimensions": payload["dimensions"],
            "repetitions": payload["repetitions"],
            "device_type": "cuda",
            "pass": False,
            "failure": failure,
        })
        input_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        write_json_atomic(root / "checksum.json", {
            "input_checksum_sha256": input_digest,
            "output_checksum_sha256": None,
            "consumed_after_capture": False,
        })
        status = {
            "state": "failed",
            "pass": False,
            "device": "cuda",
            "elapsed_seconds": float(timeout_seconds),
            "error": f"{type(exc).__name__}: {exc}",
        }
        write_json_atomic(root / "status.json", status)
        _write_artifact_hashes(root)
        input_path.unlink(missing_ok=True)
        raise FlopValidationError(str(exc)) from exc
    input_path.unlink(missing_ok=True)
    required = {"case_inputs.json", "status.json", "case_summary.json", "checksum.json", "artifact_hashes.json"}
    actual = {path.name for path in root.iterdir() if path.is_file()}
    if actual != required:
        raise FlopValidationError(f"worker output set is invalid: {sorted(actual)}")
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if (
        not isinstance(status, dict)
        or set(status) != {"state", "pass", "device", "elapsed_seconds"}
        or status.get("state") != "completed"
        or type(status.get("pass")) is not bool
        or status.get("device") != "cuda"
        or type(status.get("elapsed_seconds")) is not float
        or not math.isfinite(status["elapsed_seconds"])
        or status["elapsed_seconds"] < 0.0
    ):
        raise FlopValidationError(f"worker failed: {status}")
    summary = json.loads((root / "case_summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or type(summary.get("pass")) is not bool:
        raise FlopValidationError("worker summary has no Boolean pass field")
    if summary["pass"] is not status["pass"]:
        raise FlopValidationError("worker status and summary pass fields disagree")
    return root
