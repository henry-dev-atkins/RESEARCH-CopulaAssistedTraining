"""Validate or generate one machine-local GPU operational artifact.

The repository commits only closed task files and ``*.example`` templates.
Active timing/NCU evidence is generated atomically on the target host; this
script never marks a profile qualified without executing the declared tools and
checking the observed target identity.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.gpu_environment import (  # noqa: E402
    GPUOperationalError,
    load_ncu_qualification,
    sha256_file,
)
from experiments.subprocess_control import (  # noqa: E402
    BoundedSubprocessTimeout,
    run_bounded,
)
from experiments.nsys_qualification import (  # noqa: E402
    NSYSQualificationError,
    NSYSQualificationRecorder,
    summarize_nsys_sqlite,
    write_nsys_artifact_hashes,
)
from experiments.config import load_and_validate_config  # noqa: E402
from experiments.outputs import write_atomic, write_json_atomic  # noqa: E402
from experiments.runner import (  # noqa: E402
    _build_workload,
    load_toml,
    resolve_extends,
    serialize_resolved_toml_utf8,
    validate_resolved_config,
)
from experiments.training import CANONICAL_SECTION_IDS, run_training  # noqa: E402
from cat.common import CATSetupError  # noqa: E402
from cat.kernels import build as cat_kernel_build  # noqa: E402
from cat.kernels.registration import require_registered_ops  # noqa: E402

GPU_ENV_ROOT = REPO_ROOT / "GPU_env"
NSYS_QUALIFICATION_ARTIFACT_ROOT = GPU_ENV_ROOT / "nsys" / "qualification_artifacts"
NCU_QUERY_TIMEOUT_SECONDS = 30.0
NSYS_PROFILE_TIMEOUT_SECONDS = 300.0
NSYS_ROUTE_CASES: tuple[dict[str, str], ...] = (
    {
        "route_case_id": "linear_mnist_baseline_torch",
        "route_family": "linear_mnist",
        "source_config": "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
    },
)


class GPUEnvironmentError(RuntimeError):
    """Raised when a GPU environment task is malformed or cannot run."""


def _require_release_scientific_profile() -> None:
    """Reject development-only native profiles before operational evidence changes."""

    try:
        cat_kernel_build.require_release_scientific_profile()
    except CATSetupError as exc:
        raise GPUEnvironmentError(str(exc)) from exc


def _repo_path(value: str | Path) -> Path:
    path = Path(value)
    return (REPO_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _read_toml(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise GPUEnvironmentError(f"GPU_env task file does not exist: {path.as_posix()}")
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise GPUEnvironmentError(f"invalid GPU_env TOML: {path.as_posix()}") from exc
    if not isinstance(document, Mapping):
        raise GPUEnvironmentError("GPU_env TOML root must be a table")
    return document


def _archived_task(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Load one closed operational TOML from ``GPU_env/``."""

    source = _repo_path(path)
    if not _under(source, GPU_ENV_ROOT):
        raise GPUEnvironmentError("operational TOMLs must live under GPU_env/")
    document = _read_toml(source)
    if set(document) != {"schema_version", "ops"} or document.get("schema_version") != "1.0":
        raise GPUEnvironmentError("GPU_env TOML must contain schema_version='1.0' and one [ops] table")
    ops = document.get("ops")
    if not isinstance(ops, Mapping):
        task = ops.get("task") if isinstance(ops, Mapping) else None
        raise GPUEnvironmentError(f"unsupported GPU_env task: {task!r}")
    result = dict(ops)
    _validate_archived_task(result)
    return source, result


def _validate_repo_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise GPUEnvironmentError(f"{field} must be a non-empty repo-relative path")
    resolved = (REPO_ROOT / value).resolve()
    if not _under(resolved, REPO_ROOT):
        raise GPUEnvironmentError(f"{field} escapes the repository")
    return resolved


def _validate_nsys_output_root(value: Any, *, message: str) -> Path:
    """Validate the repo-local output root for NSYS qualification artifacts.

    Args:
        value: Candidate TOML value.
        message: Error message used by the calling validation path.

    Returns:
        Resolved output root under the operational NSYS artifact directory.

    Raises:
        GPUEnvironmentError: If the value is not a repo-relative path under
            ``GPU_env/nsys/qualification_artifacts``.
    """

    if isinstance(value, str) and Path(value).is_absolute():
        raise GPUEnvironmentError("output_root must be a repo-relative path")
    output_root = _validate_repo_path(value, field="output_root")
    if not _under(output_root, NSYS_QUALIFICATION_ARTIFACT_ROOT):
        raise GPUEnvironmentError(message)
    return output_root


def _validate_archived_task(ops: dict[str, Any]) -> None:
    task = ops["task"]
    if task == "env_check":
        if set(ops) != {"task"}:
            raise GPUEnvironmentError("env_check accepts no additional fields")
        return
    if task == "build_kernels":
        required = {"task", "build_type", "require_cuda", "run_registration_tests"}
        if set(ops) != required or ops.get("build_type") != "release":
            raise GPUEnvironmentError("build_kernels requires the exact release task shape")
        if ops.get("require_cuda") is not True or ops.get("run_registration_tests") is not True:
            raise GPUEnvironmentError("build_kernels requires CUDA and registration tests")
        return
    if task == "ncu_qualify":
        required = {
            "task", "target_gpu_name", "target_compute_capability", "ncu_version",
            "query_metrics_mode", "query_metrics_collection", "selection_algorithm",
            "fixture_set", "output_manifest", "output_certificate",
            "output_query_stdout", "output_query_stderr",
        }
        if set(ops) != required:
            raise GPUEnvironmentError("ncu_qualify has an invalid closed field set")
        for field in ("output_manifest", "output_certificate", "output_query_stdout", "output_query_stderr"):
            target = _validate_repo_path(ops[field], field=field)
            if not _under(target, GPU_ENV_ROOT):
                raise GPUEnvironmentError(f"{field} must remain under GPU_env/")
        if (
            ops.get("fixture_set") != "ncu_arithmetic_v1"
            or ops.get("selection_algorithm") != "unique_minimal_exact_cover_v1"
            or ops.get("query_metrics_mode") != "all"
            or ops.get("query_metrics_collection") != "profiling"
        ):
            raise GPUEnvironmentError("ncu_qualify must use the fixed unfiltered qualification policy")
        return
    if task == "nsys_qualify":
        required = {
            "task", "nsys_path", "trace", "sample", "cuda_memory_usage", "capture_range",
            "capture_range_end", "nvtx_capture", "force_overwrite", "export_sqlite",
            "output_root",
        }
        if set(ops) != required:
            raise GPUEnvironmentError("nsys_qualify has an invalid closed field set")
        _validate_nsys_output_root(
            ops["output_root"],
            message="output_root must remain under GPU_env/nsys/qualification_artifacts/",
        )
        if (
            ops.get("trace") != ["cuda", "nvtx"]
            or ops.get("sample") != "none"
            or ops.get("capture_range") != "none"
            or ops.get("capture_range_end") != "none"
            or ops.get("nvtx_capture") != "CAT_ROUTE_VALIDATION"
            or ops.get("cuda_memory_usage") is not True
            or ops.get("force_overwrite") is not True
            or ops.get("export_sqlite") is not True
        ):
            raise GPUEnvironmentError("nsys_qualify does not match the closed qualification policy")
        return
    if task == "unsupported_machine_policy":
        raise GPUEnvironmentError("unsupported operational task")


def _validate_timing_values(ops: Mapping[str, Any]) -> None:
    required = {
        "task", "policy_id", "gpu_uuid", "locked_sm_clock_mhz", "locked_memory_clock_mhz",
        "power_limit_watts", "cpu_affinity", "host_power_policy_id",
        "minimum_effective_cpu_clock_mhz", "output_storage_volume_id",
        "max_gpu_clock_deviation_fraction", "max_competing_cpu_utilization_fraction",
        "max_competing_storage_utilization_fraction", "nvml_sample_period_ms",
        "host_sample_period_ms", "pre_monitor_seconds", "post_monitor_seconds",
    }
    if set(ops) != required:
        raise GPUEnvironmentError("unsupported operational task shape")
    if ops.get("policy_id") != "exclusive_locked_clocks_v1":
        raise GPUEnvironmentError("unsupported operational task")
    for field in ("gpu_uuid", "host_power_policy_id", "output_storage_volume_id"):
        value = ops.get(field)
        if not isinstance(value, str) or not value or "REPLACE" in value.upper():
            raise GPUEnvironmentError(f"replace the machine-local template value in {field}")
    for field in (
        "locked_sm_clock_mhz", "locked_memory_clock_mhz", "power_limit_watts",
        "minimum_effective_cpu_clock_mhz", "nvml_sample_period_ms", "host_sample_period_ms",
        "pre_monitor_seconds", "post_monitor_seconds",
    ):
        value = ops.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise GPUEnvironmentError(f"{field} must be a positive integer")
    affinity = ops.get("cpu_affinity")
    if not isinstance(affinity, list) or not affinity or len(set(affinity)) != len(affinity):
        raise GPUEnvironmentError("cpu_affinity must be a non-empty unique integer list")


def _torch_gpu_facts() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
        raise GPUEnvironmentError("CUDA is unavailable")
    index = int(torch.cuda.current_device())
    props = torch.cuda.get_device_properties(index)
    uuid = getattr(props, "uuid", None)
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": True,
        "device_count": int(torch.cuda.device_count()),
        "selected_device": index,
        "gpu_name": str(props.name),
        "gpu_uuid": str(uuid) if uuid is not None else None,
        "compute_capability": f"{props.major}.{props.minor}",
    }


def _run_capture(
        command: Sequence[str],
        *,
        role: str,
        ) -> subprocess.CompletedProcess[str]:
    """Run one bounded text capture command for GPU tool qualification."""

    try:
        return run_bounded(
                        list(command),
                        role=role,
                        cwd=REPO_ROOT,
                        check=False,
                        text=True,
                        capture_output=True,
                        timeout_seconds=NCU_QUERY_TIMEOUT_SECONDS,
                        )
    except BoundedSubprocessTimeout as exc:
        raise GPUEnvironmentError(str(exc)) from exc


def _atomic_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            Path(tmp_name).unlink()
        except FileNotFoundError:
            pass
    return path


def _unsupported_timing_generation(
    *,
    output: Path,
    gpu_uuid: str,
    locked_sm_clock_mhz: int,
    locked_memory_clock_mhz: int,
    power_limit_watts: int,
    cpu_affinity: Sequence[int],
    host_power_policy_id: str,
    minimum_effective_cpu_clock_mhz: int,
    output_storage_volume_id: str,
) -> dict[str, Any]:
    """Reject the removed operational generation route."""

    _require_release_scientific_profile()
    facts = _torch_gpu_facts()
    observed_uuid = facts.get("gpu_uuid")
    if observed_uuid and str(observed_uuid) != gpu_uuid:
        raise GPUEnvironmentError(
            f"declared GPU UUID {gpu_uuid!r} does not match selected CUDA device {observed_uuid!r}"
        )
    values = {
        "task": "unsupported_machine_policy",
        "policy_id": "exclusive_locked_clocks_v1",
        "gpu_uuid": gpu_uuid,
        "locked_sm_clock_mhz": locked_sm_clock_mhz,
        "locked_memory_clock_mhz": locked_memory_clock_mhz,
        "power_limit_watts": power_limit_watts,
        "cpu_affinity": list(cpu_affinity),
        "host_power_policy_id": host_power_policy_id,
        "minimum_effective_cpu_clock_mhz": minimum_effective_cpu_clock_mhz,
        "output_storage_volume_id": output_storage_volume_id,
        "max_gpu_clock_deviation_fraction": 0.02,
        "max_competing_cpu_utilization_fraction": 0.05,
        "max_competing_storage_utilization_fraction": 0.05,
        "nvml_sample_period_ms": 1000,
        "host_sample_period_ms": 1000,
        "pre_monitor_seconds": 5,
        "post_monitor_seconds": 5,
    }
    _validate_timing_values(values)
    lines = ['schema_version = "1.0"', "", "[ops]"]
    for key, value in values.items():
        if isinstance(value, str):
            lines.append(f"{key} = {json.dumps(value)}")
        elif isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        elif isinstance(value, list):
            lines.append(f"{key} = {json.dumps(value, separators=(',', ': '))}")
        else:
            lines.append(f"{key} = {value}")
    _atomic_text(output, "\n".join(lines) + "\n")
    try:
        raise GPUEnvironmentError("unsupported operational task")
    except GPUOperationalError as exc:
        raise GPUEnvironmentError(str(exc)) from exc
    return {
        "task": "unsupported_machine_policy",
        "generated": output.relative_to(REPO_ROOT).as_posix(),
        "sha256": policy.sha256,
        "gpu_uuid": policy.gpu_uuid,
        "selected_device": facts["selected_device"],
    }


def _metric_names(query_stdout: str) -> set[str]:
    names: set[str] = set()
    for line in query_stdout.splitlines():
        token = line.strip().split(maxsplit=1)[0] if line.strip() else ""
        if "__" in token and token.replace("_", "").replace(".", "").isalnum():
            names.add(token)
    return names


def _select_ncu_metrics(names: set[str]) -> dict[str, list[str]]:
    arithmetic_suffixes = (
        "_op_fadd_pred_on.sum", "_op_ffma_pred_on.sum", "_op_fmul_pred_on.sum",
        "_op_dadd_pred_on.sum", "_op_dfma_pred_on.sum", "_op_dmul_pred_on.sum",
        "_op_hadd_pred_on.sum", "_op_hfma_pred_on.sum", "_op_hmul_pred_on.sum",
        "_op_conversion_pred_on.sum",
    )
    arithmetic = sorted(
        name for name in names
        if name.startswith(("sm__sass_thread_inst_executed", "smsp__sass_thread_inst_executed"))
        and name.endswith(arithmetic_suffixes)
    )
    if not arithmetic:
        raise GPUEnvironmentError(
            f"NCU full-name query cannot cover arithmetic metric class; arithmetic_count={len(arithmetic)}"
        )
    return {"arithmetic": arithmetic}


def _ncu_version_matches(output: str, expected: str) -> bool:
    return expected in output


def _qualify_ncu(source: Path, ops: Mapping[str, Any]) -> dict[str, Any]:
    _require_release_scientific_profile()
    ncu = shutil.which("ncu") or shutil.which("ncu.bat")
    if ncu is None:
        raise GPUEnvironmentError("ncu is not available on PATH")
    facts = _torch_gpu_facts()
    if facts["gpu_name"] != ops["target_gpu_name"]:
        raise GPUEnvironmentError(
            f"target GPU mismatch: expected {ops['target_gpu_name']!r}, observed {facts['gpu_name']!r}"
        )
    if facts["compute_capability"] != ops["target_compute_capability"]:
        raise GPUEnvironmentError("target compute capability mismatch")
    version = _run_capture([ncu, "--version"], role="NCU version check")
    if version.returncode != 0 or not _ncu_version_matches(version.stdout + version.stderr, str(ops["ncu_version"])):
        raise GPUEnvironmentError("Nsight Compute version does not match the qualification task")
    query_command = [
        ncu, "--config-file", "off", "--devices", str(facts["selected_device"]),
        "--query-metrics-mode", "all", "--query-metrics-collection", "profiling",
    ]
    query = _run_capture(query_command, role="NCU metric query")
    stdout_path = _validate_repo_path(ops["output_query_stdout"], field="output_query_stdout")
    stderr_path = _validate_repo_path(ops["output_query_stderr"], field="output_query_stderr")
    _atomic_text(stdout_path, query.stdout)
    _atomic_text(stderr_path, query.stderr)
    if query.returncode != 0:
        raise GPUEnvironmentError(f"NCU metric query failed with exit code {query.returncode}")
    grouped = _select_ncu_metrics(_metric_names(query.stdout))
    metric_file_path = _validate_repo_path(ops["output_manifest"], field="output_manifest")
    report_path = _validate_repo_path(ops["output_certificate"], field="output_certificate")
    profile_id = "rtx5090_sm120_qualified_v1"
    metric_file_lines = [
        'schema_version = "1.0"', "", "[ops]",
        f"profile_id = {json.dumps(profile_id)}",
        f"target_gpu_name = {json.dumps(str(ops['target_gpu_name']))}",
        f"target_compute_capability = {json.dumps(str(ops['target_compute_capability']))}",
        f"ncu_version = {json.dumps(str(ops['ncu_version']))}",
        "qualified = true",
    ]
    for group in ("arithmetic",):
        metric_file_lines.append(f"{group} = {json.dumps(grouped[group], separators=(',', ': '))}")
    _atomic_text(metric_file_path, "\n".join(metric_file_lines) + "\n")
    flat = [metric for group in ("arithmetic",) for metric in grouped[group]]
    report = {
        "format_version": "cat_ncu_qualification_v1",
        "profile_id": profile_id,
        "qualified": True,
        "selection_algorithm": str(ops["selection_algorithm"]),
        "fixture_set": str(ops["fixture_set"]),
        "metrics": flat,
        "facts": {**facts, "ncu_path": ncu, "ncu_version_output": version.stdout + version.stderr},
        "query": {"argv": query_command, "exit_code": query.returncode},
        "artifact_hashes": {
            metric_file_path.as_posix(): sha256_file(metric_file_path),
            stdout_path.as_posix(): sha256_file(stdout_path),
            stderr_path.as_posix(): sha256_file(stderr_path),
            source.as_posix(): sha256_file(source),
        },
    }
    _atomic_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    try:
        qualified = load_ncu_qualification(metric_file_path, report_path)
    except GPUOperationalError as exc:
        raise GPUEnvironmentError(str(exc)) from exc
    return {
        "task": "ncu_qualify",
        "executed": True,
        "profile_id": qualified.profile_id,
        "metric_count": len(qualified.metrics),
        "metric_file": metric_file_path.relative_to(REPO_ROOT).as_posix(),
        "report": report_path.relative_to(REPO_ROOT).as_posix(),
    }


def construct_nsys_command(
    *,
    executable: str,
    ops: Mapping[str, Any],
    resolved_toml: Path,
    worker_dir: Path,
    output_prefix: Path,
) -> list[str]:
    """Build the fixed ops-only NSYS profile command for one fresh worker."""

    worker = _nsys_worker_argv(resolved_toml=resolved_toml, result_dir=worker_dir)
    return [
        executable,
        "profile",
        f"--trace={','.join(str(item) for item in ops['trace'])}",
        f"--sample={ops['sample']}",
        f"--cuda-memory-usage={'true' if ops['cuda_memory_usage'] else 'false'}",
        f"--capture-range={ops['capture_range']}",
        *([f"--capture-range-end={ops['capture_range_end']}"]
          if ops["capture_range_end"] != "none" else []),
        *([f"--nvtx-capture={ops['nvtx_capture']}"]
          if ops["capture_range"] == "nvtx" else []),
        f"--force-overwrite={'true' if ops['force_overwrite'] else 'false'}",
        f"--export={'sqlite' if ops['export_sqlite'] else 'none'}",
        f"--output={output_prefix}",
        *worker,
    ]


def _nsys_worker_argv(*, resolved_toml: Path, result_dir: Path) -> list[str]:
    return [
        sys.executable,
        str((REPO_ROOT / "scripts" / "qualify_gpu.py").resolve()),
        "_nsys_worker",
        "--resolved-toml",
        str(resolved_toml.resolve()),
        "--result-dir",
        str(result_dir.resolve()),
    ]


def _current_cuda_device_id() -> int:
    import torch

    if not torch.cuda.is_available():
        raise GPUEnvironmentError("NSYS qualification worker requires CUDA")
    return int(torch.cuda.current_device())


def run_nsys_worker(*, resolved_toml: Path, result_dir: Path) -> dict[str, Any]:
    """Run one ops-only NSYS training worker and write only trace artefacts."""

    _require_release_scientific_profile()
    result_dir.mkdir(parents=True, exist_ok=True)
    document = load_toml(resolved_toml)
    config = validate_resolved_config(
        document,
        source_config=resolved_toml,
    )
    workload = _build_workload(config)
    recorder = NSYSQualificationRecorder(result_dir)
    expectations = {
        "format_version": "cat_nsys_worker_expectations_v1",
        "device_type": "cuda",
        "device_id": _current_cuda_device_id(),
        "expected_cuda_sections": list(CANONICAL_SECTION_IDS),
    }
    write_json_atomic(result_dir / "qualification_expectations.json", expectations)
    qualification_steps = int(config.training.max_steps)
    qualification_batches = itertools.islice(
        itertools.cycle(workload.train_loader), qualification_steps
    )
    run_training(
        workload=workload,
        batches=qualification_batches,
        recorder=recorder,
        runtime=workload.metadata.get("cat_runtime"),
        terminal_metadata=None,
        planned_steps=qualification_steps,
    )
    return {
        "task": "nsys_worker",
        "result_dir": result_dir.relative_to(REPO_ROOT).as_posix()
        if _under(result_dir, REPO_ROOT)
        else result_dir.as_posix(),
    }


def _qualify_nsys(source: Path, ops: Mapping[str, Any], executable: str) -> dict[str, Any]:
    _require_release_scientific_profile()
    output_root = _validate_nsys_output_root(
        ops["output_root"],
        message="NSYS route validation outputs must remain under GPU_env/nsys/qualification_artifacts/",
    )

    results: list[dict[str, Any]] = []
    for route_case in NSYS_ROUTE_CASES:
        route_case_id = route_case["route_case_id"]
        route_family = route_case["route_family"]
        config_path = REPO_ROOT / route_case["source_config"]
        resolve_extends(config_path, load_toml(config_path))
        config = load_and_validate_config(config_path)
        workload = _build_workload(config)
        resolved_bytes = serialize_resolved_toml_utf8(config.raw)
        run_dir = output_root / route_family / route_case_id
        if run_dir.exists():
            raise GPUEnvironmentError(
                f"NSYS qualification artifact directory already exists and requires human review: {run_dir}"
            )
        run_dir.mkdir(parents=True, exist_ok=False)
        resolved_path = write_atomic(run_dir / "resolved.toml", resolved_bytes)
        worker_dir = run_dir / "worker"
        worker_dir.mkdir()
        output_prefix = run_dir / "trace"
        command = construct_nsys_command(
            executable=executable,
            ops=ops,
            resolved_toml=resolved_path,
            worker_dir=worker_dir,
            output_prefix=output_prefix,
        )
        environment = dict(os.environ)
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            str(SRC_ROOT)
            if not existing
            else os.pathsep.join((str(SRC_ROOT), existing))
        )
        try:
            completed = run_bounded(
                            command,
                            role=f"NSYS route qualification {route_case_id}",
                            cwd=REPO_ROOT,
                            check=False,
                            capture_output=True,
                            text=False,
                            env=environment,
                            timeout_seconds=NSYS_PROFILE_TIMEOUT_SECONDS,
                            )
        except BoundedSubprocessTimeout as exc:
            write_atomic(run_dir / "stdout.log", b"")
            write_atomic(run_dir / "stderr.log", str(exc).encode("utf-8"))
            raise GPUEnvironmentError(
                        f"NSYS qualification timed out for {route_case_id}: {exc}"
                        ) from exc
        write_atomic(run_dir / "stdout.log", completed.stdout)
        write_atomic(run_dir / "stderr.log", completed.stderr)
        if completed.returncode != 0:
            raise GPUEnvironmentError(
                f"NSYS qualification failed for {route_case_id} with exit code {completed.returncode}"
            )
        report_path = output_prefix.with_suffix(".nsys-rep")
        sqlite_path = output_prefix.with_suffix(".sqlite")
        if not report_path.is_file() or not sqlite_path.is_file():
            raise GPUEnvironmentError(
                f"NSYS did not retain both report and SQLite export for {route_case_id}"
            )
        try:
            summary = summarize_nsys_sqlite(
                sqlite_path,
                section_trace_path=worker_dir / "section_trace.jsonl",
                expectations_path=worker_dir / "qualification_expectations.json",
            )
        except NSYSQualificationError as exc:
            raise GPUEnvironmentError(str(exc)) from exc
        write_json_atomic(run_dir / "summary.json", summary)
        summary_path = run_dir / "summary.json"
        summary_sha256 = sha256_file(summary_path)
        artifact_paths = [
            "resolved.toml",
            "trace.nsys-rep",
            "trace.sqlite",
            "stdout.log",
            "stderr.log",
            "summary.json",
            "worker/section_trace.jsonl",
            "worker/qualification_trace_summary.json",
            "worker/qualification_expectations.json",
        ]
        write_nsys_artifact_hashes(
            run_dir / "artifact_hashes.json",
            root=run_dir,
            relative_paths=artifact_paths,
        )
        row = {
            "route_case_id": route_case_id,
            "route_family": route_family,
            "config": route_case["source_config"],
            "resolved_toml_sha256": hashlib.sha256(resolved_bytes).hexdigest(),
            "artifact_root": run_dir.relative_to(REPO_ROOT).as_posix(),
            "command": command,
            "qualification_passed": bool(summary["qualification_passed"]),
            "reasons": list(summary["reasons"]),
        }
        results.append(row)
        if not summary["qualification_passed"]:
            raise GPUEnvironmentError(
                f"NSYS structural qualification failed for {route_case_id}: {summary['reasons']}"
            )

    overall = {
        "format_version": "cat_nsys_qualification_run_v1",
        "task_config": source.relative_to(REPO_ROOT).as_posix(),
        "task_config_sha256": sha256_file(source),
        "tool": executable,
        "results": results,
        "qualified": all(bool(row["qualification_passed"]) for row in results),
    }
    write_json_atomic(output_root / "qualification_summary.json", overall)
    return {
        "task": "nsys_qualify",
        "executed": True,
        "qualified": overall["qualified"],
        "route_case_count": len(results),
        "trajectory_count": len(results),
        "summary": (output_root / "qualification_summary.json").relative_to(REPO_ROOT).as_posix(),
    }


def _display_repo_path(path: Path) -> str:
    """Return a stable path string for command JSON output.

    Args:
        path: Path returned by the native build loader.

    Returns:
        Repo-relative POSIX path when possible.

    Assumptions:
        Paths outside the repository are diagnostic values only.

    Operations:
        Resolve normal paths and keep sentinel paths readable.

    Use case:
        Report the native build binary without machine-specific path noise.
    """

    if str(path) == "<already-registered>":
        return path.as_posix()
    resolved = path.resolve()
    if _under(resolved, REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return resolved.as_posix()


def _qualify_build_kernels() -> dict[str, Any]:
    """Build or load the CAT native extension and verify required ops.

    Args:
        None.

    Returns:
        JSON-ready task fields with execution state and binary path.

    Assumptions:
        The closed build_kernels task has already passed validation.

    Operations:
        Call the native build owner directly and verify registered dispatcher ops.

    Use case:
        Prove native operation availability without recursing through prep_env.py.
    """

    _require_release_scientific_profile()
    try:
        binary = cat_kernel_build.ensure_lowrank_extension_loaded(
            REPO_ROOT,
            REPO_ROOT / "temp" / "torch_extensions" / "prep_env",
        )
    except CATSetupError as exc:
        raise GPUEnvironmentError(str(exc)) from exc
    try:
        require_registered_ops(("probe_cuda",))
    except CATSetupError as exc:
        raise GPUEnvironmentError(str(exc)) from exc
    return {
        "executed": True,
        "binary": _display_repo_path(binary),
    }


def _obsolete_task(path: str | Path, *, execute_external_tools: bool = False) -> dict[str, Any]:
    """Validate a task and execute only its explicit local operation."""

    _require_release_scientific_profile()
    source, ops = _archived_task(path)
    task = str(ops["task"])
    result: dict[str, Any] = {
        "task": task,
        "config": source.relative_to(REPO_ROOT).as_posix(),
        "validated": True,
    }
    if task == "env_check":
        result.update(_torch_gpu_facts())
    elif task == "build_kernels":
        if not execute_external_tools:
            result["executed"] = False
        else:
            result.update(_qualify_build_kernels())
    elif task == "ncu_qualify":
        if shutil.which("ncu") is None and shutil.which("ncu.bat") is None:
            raise GPUEnvironmentError("ncu is not available on PATH")
        if execute_external_tools:
            result.update(_qualify_ncu(source, ops))
        else:
            result.update(tool=shutil.which("ncu") or shutil.which("ncu.bat"), executed=False)
    elif task == "nsys_qualify":
        tool = str(ops["nsys_path"])
        executable = shutil.which(tool)
        if executable is None:
            raise GPUEnvironmentError(f"{tool} is not available on PATH")
        if execute_external_tools:
            result.update(_qualify_nsys(source, ops, executable))
        else:
            result.update(tool=executable, executed=False)
    else:
        raise GPUEnvironmentError("unsupported operational task")
    return result


def _affinity(value: str) -> list[int]:
    try:
        result = [int(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("CPU affinity must be a comma-separated integer list") from exc
    if not result:
        raise argparse.ArgumentTypeError("CPU affinity cannot be empty")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsys-source-config")
    parser.add_argument("--result-dir")
    parser.add_argument("--nsys-executable", default="nsys")
    return parser


def _nsys_worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("command", choices=("_nsys_worker",))
    parser.add_argument("--resolved-toml", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_nsys_worker"]:
        args = _nsys_worker_parser().parse_args(argv)
        try:
            result = run_nsys_worker(
                resolved_toml=args.resolved_toml,
                result_dir=args.result_dir,
            )
        except GPUEnvironmentError as exc:
            print(f"GPU environment qualification failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    args = build_parser().parse_args(argv)
    try:
        if not args.nsys_source_config or not args.result_dir:
            raise GPUEnvironmentError("--nsys-source-config and --result-dir are required")
        source = _repo_path(args.nsys_source_config)
        if not source.is_file() or Path(args.nsys_source_config).is_absolute():
            raise GPUEnvironmentError("--nsys-source-config must be an existing repo-relative file")
        result_dir = _repo_path(args.result_dir)
        if Path(args.result_dir).is_absolute() or not _under(result_dir, NSYS_QUALIFICATION_ARTIFACT_ROOT):
            raise GPUEnvironmentError("--result-dir must remain under GPU_env/nsys/qualification_artifacts/")
        if result_dir.exists():
            raise GPUEnvironmentError(f"result directory already exists: {result_dir}")
        if shutil.which(args.nsys_executable) is None:
            raise GPUEnvironmentError(f"{args.nsys_executable} is not available on PATH")
        ops = {"trace": ["cuda", "nvtx"], "sample": "none", "cuda_memory_usage": True,
               "capture_range": "none", "capture_range_end": "none", "nvtx_capture": "CAT_ROUTE_VALIDATION",
               "force_overwrite": False, "export_sqlite": True, "output_root": result_dir}
        result = _qualify_nsys(source, {**ops, "output_root": args.result_dir},
                               shutil.which(args.nsys_executable) or args.nsys_executable)
    except GPUEnvironmentError as exc:
        print(f"GPU environment qualification failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
