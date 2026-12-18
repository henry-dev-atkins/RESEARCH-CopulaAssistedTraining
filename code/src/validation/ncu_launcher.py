"""Direct Nsight Compute launcher for one JSON validation case."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from experiments.outputs import reserve_result_directory, write_atomic, write_json_atomic
from experiments.subprocess_control import BoundedSubprocessCleanupError, BoundedSubprocessTimeout, run_bounded

from .flop_cases import FlopValidationError, validate_direct_case
from .ncu_postprocess import update_case_summary_from_ncu, write_ncu_artifact_hashes

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NCU_TIMEOUT_SECONDS = 300.0
REQUIRED_NCU_VERSION = "2026.4.1.0"
OUTER_RANGE_NAME = "CAT_FLOP_CASE"
ARITHMETIC_COUNTERS = (
    "sm__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "sm__sass_thread_inst_executed_op_fmul_pred_on.sum",
)
COUNTER_WEIGHTS = {
    ARITHMETIC_COUNTERS[0]: 1,
    ARITHMETIC_COUNTERS[1]: 2,
    ARITHMETIC_COUNTERS[2]: 1,
}


class NCUValidationError(RuntimeError):
    """Raised when one direct NCU case cannot produce factual evidence."""


def profile_flop_validation(
    case_name: str,
    *,
    dimensions: dict[str, object],
    repetitions: int,
    output_root: str | Path,
    timeout_seconds: float = DEFAULT_NCU_TIMEOUT_SECONDS,
) -> Path:
    """Run one validated JSON case under the fixed arithmetic NCU profile."""

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()

    payload = validate_direct_case(
        {
            "format_version": 1,
            "case": case_name,
            "dimensions": dimensions,
            "repetitions": repetitions,
        }
    )
    ncu = _resolve_ncu_executable()
    target = _cuda_identity()
    root = Path(output_root)
    if root.exists():
        raise NCUValidationError("NCU output_root must be absent")
    root = reserve_result_directory(root)
    profiler = root / "profiler" / "ncu"
    profiler.mkdir(parents=True, exist_ok=True)
    input_path = root / "case_input.json"
    write_json_atomic(input_path, payload)
    report = profiler / "report.ncu-rep"
    raw_export = profiler / "raw_export.csv"
    command = [
        ncu,
        "--config-file",
        "off",
        "--metrics",
        ",".join(ARITHMETIC_COUNTERS),
        "--target-processes",
        "all",
        "--nvtx",
        "--nvtx-include",
        f"{OUTER_RANGE_NAME}/",
        "--export",
        str(report),
        "--force-overwrite",
        sys.executable,
        "-m",
        "validation.case_worker",
        str(input_path),
        str(root),
    ]
    environment = dict(os.environ)
    source = str((REPO_ROOT / "src").resolve())
    environment["PYTHONPATH"] = source if not environment.get("PYTHONPATH") else os.pathsep.join((source, environment["PYTHONPATH"]))
    try:
        completed = run_bounded(
            command,
            role="NCU direct FLOP case",
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
            timeout_seconds=timeout_seconds,
        )
        write_atomic(profiler / "stdout.log", completed.stdout.encode("utf-8"))
        write_atomic(profiler / "stderr.log", completed.stderr.encode("utf-8"))
        if completed.returncode != 0:
            raise NCUValidationError(f"NCU process failed with exit code {completed.returncode}")
        if not report.is_file():
            raise NCUValidationError(f"NCU report is missing: {report}")
        export_command = [ncu, "--import", str(report), "--csv", "--page", "raw"]
        exported = run_bounded(
            export_command,
            role="NCU arithmetic export",
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout_seconds=timeout_seconds,
        )
        write_atomic(raw_export, exported.stdout.encode("utf-8"))
        write_atomic(profiler / "export_stderr.log", exported.stderr.encode("utf-8"))
        if exported.returncode != 0:
            raise NCUValidationError(f"NCU raw export failed with exit code {exported.returncode}")
        if not raw_export.is_file():
            raise NCUValidationError(f"NCU raw export is missing: {raw_export}")
        summary = update_case_summary_from_ncu(
            root,
            arithmetic_counters=ARITHMETIC_COUNTERS,
            counter_weights=COUNTER_WEIGHTS,
        )
        write_json_atomic(
            profiler / "provenance.json",
            {
                "format_version": "cat_ncu_direct_provenance_v1",
                "command": command,
                "export_command": export_command,
                "tool": {"path": ncu},
                "gpu": target,
                "case": payload,
                "counters": list(ARITHMETIC_COUNTERS),
                "weights": COUNTER_WEIGHTS,
                "capture_range_identity": OUTER_RANGE_NAME,
                "counter_status": summary.get("counter_qualification"),
            },
        )
        write_ncu_artifact_hashes(profiler)
        input_path.unlink(missing_ok=True)
        status_path = root / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status["pass"] = summary["pass"]
        write_json_atomic(status_path, status)
        _write_completed_hashes(root)
        return root
    except BoundedSubprocessCleanupError as exc:
        try:
            _write_failed_status(root, payload, exc)
        except Exception as reporting_error:
            exc.add_note(f"NCU failure publication failed: {reporting_error!r}")
        raise NCUValidationError(str(exc)) from exc
    except BoundedSubprocessTimeout as exc:
        try:
            _write_failed_status(root, payload, exc)
        except Exception as reporting_error:
            exc.add_note(f"NCU failure publication failed: {reporting_error!r}")
        raise NCUValidationError(str(exc)) from exc
    except Exception as exc:
        try:
            _write_failed_status(root, payload, exc)
        except Exception as reporting_error:
            exc.add_note(f"NCU failure publication failed: {reporting_error!r}")
        raise


def _resolve_ncu_executable() -> str:
    """Return the available NCU executable or raise a factual error."""

    executable = shutil.which("ncu") or shutil.which("ncu.bat")
    if executable is None:
        raise NCUValidationError("Nsight Compute executable was not found on PATH")
    try:
        version = subprocess.run([executable, "--version"], capture_output=True, text=True, check=False)
    except OSError as exc:
        raise NCUValidationError("Nsight Compute version probe failed") from exc
    match = re.search(r"Version\s+([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)(?:\s|\(|$)", version.stdout + version.stderr)
    if version.returncode != 0 or match is None or match.group(1) != REQUIRED_NCU_VERSION:
        raise NCUValidationError(f"Nsight Compute version does not match required {REQUIRED_NCU_VERSION}")
    return executable


def _cuda_identity() -> dict[str, str]:
    """Return the active CUDA device identity required by NCU profiling."""

    try:
        import torch
    except ImportError as exc:
        raise NCUValidationError("CUDA GPU is required for NCU validation") from exc
    if not torch.cuda.is_available():
        raise NCUValidationError("CUDA GPU is required for NCU validation")
    index = int(torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(index)
    return {"name": str(torch.cuda.get_device_name(index)), "compute_capability": f"{major}.{minor}"}


def _write_failed_status(root: Path, payload: dict[str, Any], error: BaseException) -> None:
    """Write a factual failed status and hashes for a reserved NCU root."""

    write_json_atomic(
        root / "status.json",
        {
            "format_version": "cat_ncu_audit_v1",
            "state": "failed",
            "pass": False,
            "device": "cuda",
            "case": payload["case"],
            "repetitions": payload["repetitions"],
            "error": f"{type(error).__name__}: {error}",
        },
    )
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "artifact_hashes.json":
            data = path.read_bytes()
            rows.append({"path": path.relative_to(root).as_posix(), "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    write_json_atomic(root / "artifact_hashes.json", {"format_version": "cat_ncu_hashes_v1", "artifacts": rows})


def _write_completed_hashes(root: Path) -> None:
    """Refresh the worker's root inventory after final audit publication."""

    rows = []
    for path in sorted(root.iterdir()):
        if path.name == "artifact_hashes.json" or not path.is_file():
            continue
        data = path.read_bytes()
        rows.append({"path": path.name, "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    write_json_atomic(root / "artifact_hashes.json", {"format_version": "cat_validation_artifact_hashes_v2", "artifacts": rows})


def _write_unavailable_status(output_root: str | Path, payload: dict[str, Any], reason: str) -> None:
    """Write an unavailable NCU result without calling unprofiled validation."""

    root = Path(output_root)
    if root.exists():
        raise NCUValidationError("NCU output_root must be absent")
    root = reserve_result_directory(root)
    write_json_atomic(root / "case_inputs.json", payload)
    write_json_atomic(root / "status.json", {"format_version": "cat_ncu_audit_v1", "state": "unavailable", "pass": None, "device": "cuda", "case": payload["case"], "repetitions": payload["repetitions"], "reason": reason})
    write_json_atomic(
        root / "case_summary.json",
        {
            "format_version": "cat_ncu_case_summary_v1",
            "state": "unavailable",
            "pass": None,
            "counter_qualification": {"state": "unavailable", "reason": reason},
        },
    )
    rows = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "artifact_hashes.json":
            data = path.read_bytes()
            rows.append({"path": path.name, "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    write_json_atomic(root / "artifact_hashes.json", {"format_version": "cat_ncu_hashes_v1", "artifacts": rows})


def main(argv: Sequence[str] | None = None) -> int:
    """Parse and run one literal JSON NCU case."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--dimensions-json", required=True)
    parser.add_argument("--repetitions", required=True, type=int)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args(argv)
    try:
        dimensions = json.loads(args.dimensions_json)
        if not isinstance(dimensions, dict):
            raise ValueError("dimensions-json must contain an object")
        payload = validate_direct_case({"format_version": 1, "case": args.case_name, "dimensions": dimensions, "repetitions": args.repetitions})
        try:
            _resolve_ncu_executable()
        except NCUValidationError as exc:
            _write_unavailable_status(args.output_root, payload, str(exc))
            return 0
        profile_flop_validation(args.case_name, dimensions=dimensions, repetitions=args.repetitions, output_root=args.output_root)
    except (ValueError, json.JSONDecodeError, FlopValidationError, NCUValidationError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
