"""One-TOML experiment parser, literal protocol support authority, and worker runner."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import struct
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, Mapping, Sequence

from cat.common import (
    CATConfigurationError,
    CATSetupError,
    derive_seed,
)
from .outputs import (
    DiagnosticResultStatus,
    DiagnosticTerminalMetadata,
    ExistingResultError,
    OrdinaryResultStatus,
    OrdinaryTerminalMetadata,
    _load_status_payload,
    _normal_path_text,
    _os_path,
    _path_is_file,
    _strict_identity_value,
    _validate_diagnostic_status_payload,
    _validate_ordinary_status_payload,
    contained_heldout_snapshot,
    collect_ordinary_execution_identity,
    diagnostic_required_artifacts,
    finalize_diagnostic_completed_result,
    finalize_diagnostic_failed_result,
    finalize_ordinary_failed_result,
    initial_diagnostic_status,
    initial_ordinary_status,
    heldout_index_entry,
    heldout_producer_evidence,
    heldout_sha256,
    load_diagnostic_status,
    load_ordinary_status,
    ordinary_required_artifacts,
    reserve_result_directory,
    result_path,
    sha256_file,
    validate_notebook_output_root,
    verify_diagnostic_reusable_or_block,
    verify_ordinary_reusable_or_block,
    write_atomic,
    write_diagnostic_status,
    write_ordinary_status,
    write_json_atomic,
)
from .errors import DataError, EvidenceIntegrityError
from . import outputs as output_contract
from .metrics.evidence import learned_estimator_evidence_applicable
from .subprocess_control import (
    BoundedSubprocessCleanupError,
    BoundedSubprocessSetupError,
    BoundedSubprocessTimeout,
    run_bounded,
)


from .config import (
    ConfigError,
    ResolvedConfig,
    _SCHEDULED_SNAPSHOT_PROTOCOLS,
    _validate_scientific_repo_relative_path,
    load_toml,
    resolve_extends,
    serialize_resolved_toml_utf8,
    validate_resolved_config,
)

EvidenceMode = Literal["canonical"]
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
INPUT_BINDINGS_FILENAME = "input_bindings.json"
WORKER_IDENTITY_ROOT = REPO_ROOT / "temp" / "runner_identity"
WORKER_IDENTITY_FILENAME = "worker_identity.json"
NOTEBOOK_WORKER_TIMEOUT_ENVIRONMENT = "CAT_NOTEBOOK_WORKER_TIMEOUT_SECONDS"
_GENERATED_DENSE_BUILDER = object()


def _notebook_worker_timeout_seconds() -> float | None:
    """Read the optional timeout supplied by the notebook runner.

    Returns:
        A positive worker timeout in seconds, or ``None`` outside notebook runs.

    Raises:
        ValueError: If the notebook runner supplied a non-finite or non-positive value.
    """

    raw = os.environ.get(NOTEBOOK_WORKER_TIMEOUT_ENVIRONMENT)
    if raw is None:
        return None
    try:
        timeout = float(raw)
    except ValueError as error:
        raise ValueError(
            f"{NOTEBOOK_WORKER_TIMEOUT_ENVIRONMENT} must be a positive number"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            f"{NOTEBOOK_WORKER_TIMEOUT_ENVIRONMENT} must be a positive number"
        )
    return timeout

def worker_argv(
    *,
    resolved_toml_path: Path,
    result_dir: Path,
    evidence_mode: EvidenceMode = "canonical",
    source_config_path: Path | None = None,
    bindings_path: Path | None = None,
) -> list[str]:
    """Build the closed private worker argv for one trajectory."""

    if evidence_mode != "canonical":
        raise ValueError(f"unsupported worker evidence mode: {evidence_mode!r}")
    argv = [
        sys.executable,
        "-m",
        "experiments.runner",
        "_worker",
        "--resolved-toml",
        str(resolved_toml_path.resolve()),
        "--result-dir",
        str(result_dir.resolve()),
    ]
    return argv


def launch_fresh_worker(
    *,
    resolved_toml_path: Path,
    result_dir: Path,
    evidence_mode: EvidenceMode = "canonical",
    source_config_path: Path | None = None,
    bindings_path: Path | None = None,
    worker_timeout_seconds: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Launch the sole internal worker in a fresh process."""

    argv = worker_argv(
        resolved_toml_path=resolved_toml_path,
        result_dir=result_dir,
        evidence_mode=evidence_mode,
        source_config_path=source_config_path,
        bindings_path=bindings_path,
    )
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(SRC_ROOT) if not existing else os.pathsep.join((str(SRC_ROOT), existing))
    env["OPENBLAS_NUM_THREADS"] = "8"
    env.pop("TORCH_EXTENSIONS_DIR", None)
    return run_bounded(
        argv,
        role="ordinary experiment worker",
        cwd=REPO_ROOT,
        check=True,
        text=True,
        env=env,
        timeout_seconds=worker_timeout_seconds,
    )


def _validate_run_output_root(path: str | Path) -> Path:
    """Validate the output root for one ordinary runner call.

    Args:
        path: Notebook output root or repo-local pytest temp root.

    Returns:
        Repository-relative notebook root or absolute pytest temp root.
    """

    try:
        return validate_notebook_output_root(path, repo_root=REPO_ROOT)
    except ValueError as notebook_error:
        raw = Path(path)
        resolved = raw.resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()
        pytest_root = (REPO_ROOT / "temp" / "tests" / "pytest_tmp_path").resolve()
        try:
            resolved.relative_to(pytest_root)
        except ValueError as temp_error:
            raise notebook_error from temp_error
        return resolved


def _is_pytest_output_root(path: Path) -> bool:
    """Return true when a runner output root is owned by repo-local pytest temp.

    Args:
        path: Validated output root.

    Returns:
        True when the path is inside ``temp/tests/pytest_tmp_path``.
    """

    resolved = path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()
    pytest_root = (REPO_ROOT / "temp" / "tests" / "pytest_tmp_path").resolve()
    try:
        resolved.relative_to(pytest_root)
    except ValueError:
        return False
    return True


def _run_result_path(output_root: Path, *, source_config: Path, resolved_toml_sha256: str) -> Path:
    """Build a runner result path without overlong pytest temp names.

    Args:
        output_root: Validated output root.
        source_config: Repository-relative source TOML path.
        resolved_toml_sha256: Resolved TOML digest.

    Returns:
        Absolute or repository-relative result path.
    """

    if _is_pytest_output_root(output_root):
        return output_root / f"{source_config.stem}__{resolved_toml_sha256[:16]}"
    return result_path(
        output_root,
        source_config=source_config,
        resolved_toml_sha256=resolved_toml_sha256,
    )


def _ordinary_required_artifacts_for_config(
    config: ResolvedConfig,
    *,
    extra: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return the strict ordinary artefact contract for one resolved config.

    Args:
        config: Resolved ordinary experiment config. The use-case protocol ID
            selects protocol-specific required artefacts.
        extra: Extra runner-owned artefact paths to require for this invocation.

    Returns:
        De-duplicated repository-relative artefact paths required for reuse and
        fresh worker completion.
    """

    protocol_id = config.use_case.protocol_id
    byte_requirements = _ordinary_protocol_byte_requirements(protocol_id)
    protocol_artifacts: tuple[str, ...]
    training = getattr(config, "training", None)
    if protocol_id == "synthetic_heavy_tail_copula":
        from .workloads.synthetic import configured_steps, heavy_tail_snapshot_schedule

        planned_steps = configured_steps(config)
        protocol_artifacts = tuple(
            f"snapshots/evaluation_{role}_step_{step:012d}.pt"
            for step, role in heavy_tail_snapshot_schedule(planned_steps).items()
        )
    elif (
        protocol_id == "heldout_linear_mnist"
        and training is not None
        and getattr(training, "snapshot_role", None) == "heldout_gradient_producer"
    ):
        snapshot_epochs = tuple(int(epoch) for epoch in config.training.snapshot_epochs or ())
        protocol_artifacts = (
            "snapshots/",
            "snapshots/index.json",
            *(
                f"snapshots/epoch_{epoch:03d}.pt"
                for epoch in snapshot_epochs
            ),
        )
    else:
        protocol_artifacts = ()
    quantum_required = getattr(config, "quantum", None) is not None
    quantum_artifacts = ("shots/summary.json",) if quantum_required else ()
    from .workloads import is_vision_epoch_config, vision_config_steps_per_epoch, vision_planned_steps

    vision_snapshots = True
    if is_vision_epoch_config(config):
        epoch_steps = vision_config_steps_per_epoch(config)
        vision_snapshots = vision_planned_steps(config, epoch_steps) >= epoch_steps
    return tuple(dict.fromkeys([
        *ordinary_required_artifacts(
            snapshots=(
                protocol_id in _SCHEDULED_SNAPSHOT_PROTOCOLS
                and vision_snapshots
                and (protocol_id != "synthetic_heavy_tail_copula"
                     or planned_steps >= 256)
            ),
            language_activity=_ordinary_language_activity_required(protocol_id),
            shots=quantum_required,
            **byte_requirements,
        ),
        *protocol_artifacts,
        *quantum_artifacts,
        *extra,
    ]))


def _learned_estimator_evidence_required(config: ResolvedConfig) -> bool:
    """Return true when one ordinary config requires learned estimator roots.

    Args:
        config: Resolved ordinary experiment config.

    Returns:
        True only for CAT configs with an applicable learned estimator name.

    Assumptions:
        CAT estimator names are stored in the resolved CAT estimator record.

    Operations:
        Reads the estimator name only when CAT is present.

    Use case:
        Fresh runs and reuse checks share the learned evidence contract.
    """

    cat_config = getattr(config, "cat", None)
    if cat_config is None:
        return False
    estimator_config = getattr(cat_config, "estimator", None)
    if not isinstance(estimator_config, Mapping):
        return False
    return learned_estimator_evidence_applicable(estimator_config.get("name"))


def _ordinary_language_activity_required(protocol_id: str) -> bool:
    """Return true when an ordinary protocol must write language activity."""

    return protocol_id in {"transformer_wikitext2", "moe_wikitext2"}


def _ordinary_protocol_byte_requirements(protocol_id: str) -> dict[str, bool]:
    """Return byte artefact flags owned by exact ordinary protocol IDs.

    Args:
        protocol_id: Resolved ordinary protocol identifier.

    Returns:
        Keyword flags for ``ordinary_required_artifacts`` and
        ``UnifiedMeasurements`` construction.

    Assumptions:
        Only the two spec-named protocol families require byte summaries.

    Operations:
        Compares the exact protocol ID against the two byte-evidence contracts.

    Use case:
        Reuse and fresh finalisation share one runner-owned mapping.
    """

    return {
        "embedding_bytes": protocol_id == "movielens_dlrm",
        "federated_bytes": protocol_id == "federated_cifar10_resnet18",
    }


def _ordinary_event_capacity(config: Any, workload: Any) -> int:
    """Return the largest ordinary timing span between configured boundaries."""

    from .training import _planned_optimizer_steps

    planned_steps = _planned_optimizer_steps(config, workload)
    cat_config = getattr(config, "cat", None)
    if cat_config is None or getattr(cat_config, "enabled", True) is False:
        return max(1, planned_steps)
    boundaries: set[int] = {0, planned_steps}
    for step in getattr(workload, "snapshot_after_steps", {}).keys():
        boundary = int(step)
        if 0 < boundary <= planned_steps:
            boundaries.add(boundary)
    diagnostic = getattr(config, "diagnostic", None)
    training = getattr(config, "training", None)
    max_steps = int(getattr(training, "max_steps", 0) or 0)
    if (
        diagnostic is not None
        and diagnostic.kind == "linear_mnist_temporal_fill"
        and max_steps == 0
    ):
        try:
            epoch_steps = int(len(workload.train_loader))
        except (TypeError, AttributeError) as exc:
            raise ValueError("temporal-fill event capacity requires a sized train_loader") from exc
        if epoch_steps <= 0:
            raise ValueError("temporal-fill event capacity requires a non-empty train_loader")
        for boundary in range(epoch_steps, planned_steps + 1, epoch_steps):
            boundaries.add(boundary)
    ordered = sorted(boundaries)
    from experiments.measurements import ORDINARY_EVENT_RING_MAX_STEPS

    return min(
        ORDINARY_EVENT_RING_MAX_STEPS,
        max(after - before for before, after in zip(ordered, ordered[1:])),
    )


def _vision_resolved_path(path: Path, *, allow_missing: bool = True) -> Path:
    """Resolve existing path components and fail on inaccessible or dangling links."""

    candidate = Path(os.path.abspath(path))
    missing: list[str] = []
    while True:
        text = str(candidate)
        if os.name == "nt" and not text.startswith("\\\\?\\"):
            text = "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text
        try:
            os.lstat(text)
        except FileNotFoundError:
            if not allow_missing or candidate == candidate.parent:
                raise
            missing.append(candidate.name)
            candidate = candidate.parent
            continue
        resolved = Path(_normal_path_text(os.path.realpath(text, strict=True)))
        return resolved.joinpath(*reversed(missing))


def _preflight_vision_result_containment(root: Path, *, required_artifacts: Sequence[str]) -> None:
    """Reject escaped paths before ordinary result verification reads artefacts."""

    try:
        root = Path(os.path.abspath(root))
        anchored = _vision_resolved_path(root.parent, allow_missing=False) / root.name
        if _vision_resolved_path(root, allow_missing=False) != anchored:
            raise ExistingResultError("vision result root is not its reserved directory")

        snapshot_root = _vision_resolved_path(root / "snapshots")
        if not snapshot_root.is_relative_to(anchored):
            raise ExistingResultError("vision snapshot directory escapes its result directory")

        def contained(relative: str, *, snapshots: bool = False) -> Path:
            """Return the contained result for the supplied inputs."""
            if not isinstance(relative, str) or not relative:
                raise ExistingResultError("vision artefact path is invalid")
            windows = PureWindowsPath(relative)
            posix = PurePosixPath(relative)
            if windows.drive or windows.root or posix.root or ".." in windows.parts or ".." in posix.parts:
                raise ExistingResultError("vision artefact path is invalid")
            path = root.joinpath(*windows.parts)
            resolved = _vision_resolved_path(path)
            if not resolved.is_relative_to(anchored):
                raise ExistingResultError("vision artefact escapes its result directory")
            if snapshots and not resolved.is_relative_to(snapshot_root):
                raise ExistingResultError("vision snapshot escapes its snapshot directory")
            return path

        for relative in ("status.json", "resolved.toml", "provenance.json", "metrics.jsonl", "snapshots"):
            contained(relative)
        for relative in required_artifacts:
            contained(relative.rstrip("/"))
        def walk_error(error: OSError) -> None:
            """Return the walk error result for the supplied inputs."""
            raise error
        for current, directories, files in os.walk(_os_path(root), followlinks=False, onerror=walk_error):
            for name in (*directories, *files):
                path = Path(_normal_path_text(current)) / name
                relative = path.relative_to(root).as_posix()
                contained(relative, snapshots=relative.startswith("snapshots/"))
        with open(_os_path(root / "provenance.json"), encoding="utf-8") as stream:
            provenance = json.load(stream)
        if not isinstance(provenance, dict):
            raise ExistingResultError("vision provenance is invalid")
        index_path = contained("snapshots/index.json", snapshots=True)
        if _path_is_file(index_path):
            with open(_os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream)
            if not isinstance(index, dict) or not isinstance(index.get("snapshots"), list):
                raise ExistingResultError("vision snapshot index is invalid")
            for row in index["snapshots"]:
                if not isinstance(row, dict):
                    raise ExistingResultError("vision snapshot index has invalid rows")
                contained(row.get("path"), snapshots=True)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise ExistingResultError("vision result containment cannot be verified") from exc


def _validate_vision_snapshot_index(root: Path, *, config: Any, resolved_digest: str) -> None:
    """Validate vision checkpoint evidence against the resolved epoch schedule."""

    from .workloads import vision_config_steps_per_epoch, vision_planned_steps

    epoch_steps = vision_config_steps_per_epoch(config)
    planned = vision_planned_steps(config, epoch_steps)
    expected = [(step, f"epoch_{step // epoch_steps}")
                for step in range(epoch_steps, planned + 1, epoch_steps)]
    status = load_ordinary_status(root)
    if status.state != "completed" or status.completed_global_step != planned - 1:
        raise ExistingResultError("vision completed prefix does not match the plan")
    index_path = root / "snapshots" / "index.json"
    if not _path_is_file(index_path) and not expected:
        rows = []
    else:
        try:
            with open(_os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream)
        except (OSError, ValueError) as exc:
            raise ExistingResultError("vision snapshot index is missing or malformed") from exc
        if not isinstance(index, dict) or index.get("format") != "cat_snapshot_index":
            raise ExistingResultError("vision snapshot index has an invalid format")
        rows = index.get("snapshots")
        if not isinstance(rows, list):
            raise ExistingResultError("vision snapshot index has invalid rows")
    if len(rows) != len(expected):
        raise ExistingResultError("vision snapshot index does not match the required schedule")
    try:
        with open(_os_path(root / "metrics.jsonl"), encoding="utf-8") as stream:
            metrics = [json.loads(line) for line in stream]
    except (OSError, ValueError) as exc:
        raise ExistingResultError("vision checkpoint metrics are missing or malformed") from exc
    if any(not isinstance(row, dict) for row in metrics):
        raise ExistingResultError("vision checkpoint metrics have invalid rows")
    checkpoint_rows = [row for row in metrics if row.get("row_type") == "checkpoint"]
    if len(checkpoint_rows) != len(expected):
        raise ExistingResultError("vision checkpoint metrics do not match the required schedule")
    checkpoints = checkpoint_rows
    try:
        with open(_os_path(root / "summary.json"), encoding="utf-8") as stream:
            summary = json.load(stream)
        terminal = summary["final_quality"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ExistingResultError("vision terminal quality is missing or malformed") from exc
    snapshot_only_fields = (
        "checkpoint_id", "path", "sha256", "snapshot_epoch",
        "completed_optimizer_steps", "name", "step", "epoch", "producer_result",
        "producer_config", "producer_resolved_toml_sha256", "path", "byte_length",
        "sha256", "estimator_state_sha256", "evaluation_role",
        "source_result", "runtime_state_sha256",
    )
    if (not isinstance(terminal, dict) or terminal.get("completed_global_step") != planned
            or type(terminal.get("completed_global_step")) is not int
            or any(key in terminal for key in snapshot_only_fields)
            or ("model_state_sha256" in terminal and (
                not isinstance(terminal["model_state_sha256"], str)
                or len(terminal["model_state_sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in terminal["model_state_sha256"])))):
        raise ExistingResultError("vision terminal checkpoint metric is invalid")
    try:
        check = summary["checks"]["quality"]
        state, errors = check["state"], check["errors"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ExistingResultError("vision quality check is missing or malformed") from exc
    error_fields = {"code", "global_step", "field", "expected", "observed", "message"}
    if (state not in ("ok", "error") or not isinstance(errors, list)
            or any(not isinstance(error, dict) or set(error) != error_fields for error in errors)
            or any(not isinstance(error["field"], str) for error in errors)
            or (state == "ok") != (not errors)):
        raise ExistingResultError("vision quality check is invalid")
    quality_values = []
    for quality, completed_step in zip(checkpoints + [terminal],
                                       [step for step, _ in expected] + [planned], strict=True):
        checkpoint_id = quality.get("checkpoint_id", "terminal")
        quality_prefix = "test" if config.use_case.protocol_id == "student_mnist49" else "validation"
        checkpoint_prefix = "" if quality is terminal else "checkpoint_"
        fields = (f"{checkpoint_prefix}{quality_prefix}_accuracy",
                  f"{checkpoint_prefix}{quality_prefix}_cross_entropy")
        for field in fields:
            if field not in quality:
                raise ExistingResultError("vision quality field is missing")
            value = quality[field]
            if value is not None:
                if (type(value) not in (int, float)
                        or (type(value) is float and not math.isfinite(value))
                        or (field.endswith("accuracy") and not 0 <= value <= 1)):
                    raise ExistingResultError("vision quality value is invalid")
            quality_values.append((checkpoint_id, field, value, completed_step - 1))
    for checkpoint_id, field, value, step in quality_values:
        possible = False
        for error in errors:
            observed = error["observed"]
            identity = observed.get("checkpoint_id") if isinstance(observed, dict) else None
            if identity != checkpoint_id or error["field"] != field:
                continue
            if value is not None:
                raise ExistingResultError("vision quality error contradicts its value")
            if type(error["global_step"]) is not int or error["global_step"] != step:
                continue
            raw = observed.get("raw")
            if error["code"] == "nonfinite_quality" and error["expected"] == "finite":
                if not isinstance(raw, dict):
                    continue
                bits = raw.get("float64_bits")
                if (not isinstance(bits, str) or len(bits) != 16
                        or any(char not in "0123456789abcdefABCDEF" for char in bits)):
                    continue
                number = struct.unpack(">d", bytes.fromhex(bits))[0]
                classification = ("nan" if math.isnan(number) else
                                  "positive_infinity" if number == math.inf else
                                  "negative_infinity" if number == -math.inf else None)
                possible = classification is not None and raw.get("classification") == classification
            elif (error["code"] == "accuracy_out_of_range" and error["expected"] == "[0, 1]"
                  and field.endswith("accuracy") and type(raw) in (int, float)
                  and (type(raw) is int or math.isfinite(raw)) and not 0 <= raw <= 1):
                possible = True
            if possible:
                break
        if value is None and not possible:
            raise ExistingResultError("vision quality null has no relevant error")
    snapshot_root = (root / "snapshots").resolve()
    seen_paths: set[Path] = set()
    prefix = config.use_case.protocol_id
    for row, quality, (step, label) in zip(rows, checkpoints, expected, strict=True):
        if not isinstance(row, dict):
            raise ExistingResultError("vision snapshot index has invalid rows")
        epoch = step // epoch_steps
        identity = {"step": step, "epoch": epoch, "snapshot_epoch": epoch,
                    "completed_global_step": step, "completed_optimizer_steps": step,
                    "checkpoint_id": label, "name": f"{prefix}_{label}",
                    "evaluation_role": f"{prefix}_checkpoint_{label}",
                    "producer_result": root.as_posix(),
                    "producer_config": Path(config.source_config).as_posix(),
                    "producer_resolved_toml_sha256": resolved_digest}
        if any(row.get(key) != value for key, value in identity.items()):
            raise ExistingResultError("vision snapshot identity does not match the schedule")
        if any(type(row.get(key)) is not int for key in
               ("step", "epoch", "snapshot_epoch", "completed_global_step", "completed_optimizer_steps")):
            raise ExistingResultError("vision snapshot step metadata is invalid")
        relative = row.get("path")
        if not isinstance(relative, str) or not relative or row.get("path") != relative:
            raise ExistingResultError("vision snapshot path is invalid")
        path = Path(relative)
        resolved = (root / path).resolve()
        if path.is_absolute() or ".." in path.parts or not resolved.is_relative_to(snapshot_root) or resolved in seen_paths:
            raise ExistingResultError("vision snapshot path is invalid or duplicated")
        seen_paths.add(resolved)
        digest = row.get("sha256")
        if (type(row.get("byte_length")) is not int or not isinstance(digest, str)
                or row.get("sha256") != digest or not _path_is_file(resolved)
                or os.stat(_os_path(resolved)).st_size != row["byte_length"]
                or sha256_file(resolved) != digest):
            raise ExistingResultError("vision snapshot file evidence is invalid")
        for key, value in (("completed_global_step", step), ("checkpoint_id", label),
                           ("path", relative), ("sha256", digest),
                           ("cumulative_training_wall_time_seconds_at_checkpoint",
                            row.get("cumulative_training_wall_time_seconds_at_checkpoint"))):
            if value is None or quality.get(key) != value:
                raise ExistingResultError("vision checkpoint quality identity is invalid")

    if (prefix == "cifar10_kd"
            and getattr(getattr(config, "control", None), "kind", None) == "teacher_prerequisite"):
        try:
            with open(_os_path(root / "provenance.json"), encoding="utf-8") as stream:
                provenance = json.load(stream)
            if not isinstance(provenance, Mapping):
                raise ValueError("teacher provenance must be an object")
            if planned == epoch_steps * int(config.training.epochs):
                from .workloads.cifar10 import teacher_final_provenance_matches, verified_teacher_final_snapshot
                final, _ = verified_teacher_final_snapshot(config, root, planned, provenance)
                if not teacher_final_provenance_matches(provenance.get("teacher_final_snapshot"), final):
                    raise ValueError("teacher final snapshot provenance is invalid")
            elif "teacher_final_snapshot" in provenance:
                raise ValueError("partial teacher cannot publish a final snapshot")
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise ExistingResultError("teacher final snapshot evidence is invalid") from exc


def _validate_heavy_tail_snapshot_index(root: Path, *, planned_steps: int, resolved_digest: str, config: Any) -> None:
    """Check each required heavy-tail snapshot against its indexed identity."""

    from cat.optimisers.schedule import resolve_learning_rate
    from .workloads import optimizer_options
    from .workloads.synthetic import heavy_tail_snapshot_schedule

    schedule = heavy_tail_snapshot_schedule(planned_steps)
    status = load_ordinary_status(root)
    if status.state != "completed" or status.completed_global_step != planned_steps - 1:
        raise ExistingResultError("heavy-tail snapshot confirmed prefix does not match the plan")
    if not schedule:
        return
    try:
        index = json.loads((root / "snapshots/index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExistingResultError("heavy-tail snapshot index is missing or malformed") from exc
    rows = index.get("snapshots") if isinstance(index, dict) else None
    if not isinstance(index, dict) or index.get("format") != "cat_snapshot_index" or not isinstance(rows, list):
        raise ExistingResultError("heavy-tail snapshot index has an invalid format")
    if len(rows) != len(schedule):
        raise ExistingResultError("heavy-tail snapshot index does not match the required schedule")
    optimizer = optimizer_options(config)
    for row, (step, role) in zip(rows, schedule.items(), strict=True):
        expected = f"snapshots/evaluation_{role}_step_{step:012d}.pt"
        path = root / expected
        if not isinstance(row, dict) or row.get("step") != step or row.get("path") != expected:
            raise ExistingResultError("heavy-tail snapshot index has a mismatched step or path")
        if row.get("name") != f"evaluation_{role}" or row.get("evaluation_role") != f"evaluation_{role}":
            raise ExistingResultError("heavy-tail snapshot index has a mismatched evaluation identity")
        if row.get("producer_resolved_toml_sha256") != resolved_digest:
            raise ExistingResultError("heavy-tail snapshot index has a mismatched resolved digest")
        if not path.is_file() or row.get("byte_length") != path.stat().st_size or row.get("sha256") != sha256_file(path):
            raise ExistingResultError("heavy-tail snapshot file is missing or has a mismatched digest")
        expected_identity = {
                "epoch": step,
            "producer_result": root.as_posix(),
            "producer_config": Path(config.source_config).as_posix(),
            "checkpoint_id": role,
                "epoch": step,
            "completed_global_step": step,
                "step": step,
            "path": expected,
            "sha256": row["sha256"],
            "learning_rate_current": resolve_learning_rate(
                optimizer, completed_optimizer_steps=step - 1, planned_optimizer_steps=planned_steps
            ),
            "learning_rate_next": (
                resolve_learning_rate(optimizer, completed_optimizer_steps=step, planned_optimizer_steps=planned_steps)
                if step < planned_steps else None
            ),
        }
        if any(key not in row or row[key] != value for key, value in expected_identity.items()):
            raise ExistingResultError("heavy-tail snapshot completion identity does not match its prefix")
        for key in ("step", "epoch", "completed_global_step"):
            if type(row.get(key)) is not int:
                raise ExistingResultError("heavy-tail snapshot completion has an invalid step")
        if "runtime_state_sha256" not in row or not (
            row["runtime_state_sha256"] is None or isinstance(row["runtime_state_sha256"], str)
        ):
            raise ExistingResultError("heavy-tail snapshot completion has an invalid runtime digest")
        for key in ("cumulative_training_wall_time_seconds_at_checkpoint", "checkpoint_artifact_completion_elapsed_seconds"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ExistingResultError("heavy-tail snapshot completion has invalid timing")


def run_experiment(
    config_path: str | Path,
    notebook_output_root: str | Path,
    *,
    device: Literal["cuda"] = "cuda",
    artifact_bindings: Mapping[str, Mapping[str, str]] | None = None,
    worker_timeout_seconds: float | None = None,
) -> Path:
    """Validate and execute exactly one TOML in one fresh worker process."""

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    if worker_timeout_seconds is None:
        worker_timeout_seconds = _notebook_worker_timeout_seconds()
    source = _repo_relative_file(config_path)
    output_root = _validate_run_output_root(notebook_output_root)
    if device != "cuda":
        raise ConfigError(f"unsupported device {device!r}; only 'cuda' is supported")
    bindings = _validate_artifact_bindings(artifact_bindings or {})
    source_file = REPO_ROOT / source
    source_document = resolve_extends(source_file, load_toml(source_file))
    bound_document = _bind_prerequisite_artifacts(source_document, bindings)
    config = validate_resolved_config(
        bound_document,
        source_config=source,
    )
    resolved_bytes = serialize_resolved_toml_utf8(config.raw)
    digest = __import__("hashlib").sha256(resolved_bytes).hexdigest()
    destination = REPO_ROOT / _run_result_path(
        output_root,
        source_config=source,
        resolved_toml_sha256=digest,
    )
    diagnostic = _is_heldout_gradient(config)
    if diagnostic and "producer_snapshot_index" not in bindings:
        raise ConfigError(
            "heldout_gradient requires artifact_bindings['producer_snapshot_index'] with "
            "path, sha256, and producer_resolved_toml_sha256"
        )
    if diagnostic:
        binding_paths = (INPUT_BINDINGS_FILENAME,) if artifact_bindings else ()
        required = diagnostic_required_artifacts(extra=binding_paths)
        execution_identity = collect_ordinary_execution_identity(
            repo_root=REPO_ROOT,
            config=config.raw,
        )
    else:
        required = _ordinary_required_artifacts_for_config(config)
        execution_identity = collect_ordinary_execution_identity(
            repo_root=REPO_ROOT,
            config=config.raw,
        )
    if os.path.exists(_os_path(destination)):
        if diagnostic:
            result = verify_diagnostic_reusable_or_block(
                destination,
                expected_digest=digest,
                expected_execution_identity=execution_identity,
                required_artifacts=required,
                expected_result_path=destination.relative_to(REPO_ROOT).as_posix(),
            )
            try:
                stored_bindings = json.loads(
                    Path(_os_path(destination / INPUT_BINDINGS_FILENAME)).read_text(encoding="utf-8")
                )
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ExistingResultError(f"{destination}: input bindings are unreadable") from exc
            if stored_bindings != bindings:
                raise ExistingResultError(f"{destination}: input bindings do not match supplied bindings")
            _heldout_snapshot_binding(config, bindings)
            from .workloads.mnist import verify_heldout_data
            producer_binding = bindings["producer_snapshot_index"]
            index_path = REPO_ROOT / producer_binding["path"]
            _, producer_provenance, producer_config, producer_digest = heldout_producer_evidence(
                index_path, producer_binding["sha256"]
            )
            if producer_digest != producer_binding["producer_resolved_toml_sha256"]:
                raise EvidenceIntegrityError("heldout snapshot mismatch")
            verify_heldout_data(producer_config, producer_provenance)
        else:
            from .workloads import is_vision_epoch_config
            if is_vision_epoch_config(config):
                _preflight_vision_result_containment(destination, required_artifacts=required)
            result = verify_ordinary_reusable_or_block(
                destination,
                expected_digest=digest,
                expected_execution_identity=execution_identity,
                required_artifacts=required,
                expected_result_path=destination.relative_to(REPO_ROOT).as_posix(),
            )
            _verify_ordinary_vision_loaded_identity(result, config, execution_identity)
        if not diagnostic and config.use_case.protocol_id == "synthetic_heavy_tail_copula":
            from .workloads.synthetic import configured_steps

            _validate_heavy_tail_snapshot_index(
                result, planned_steps=configured_steps(config), resolved_digest=digest, config=config
            )
        if (not diagnostic and config.use_case.protocol_id == "heldout_linear_mnist"
                and getattr(config.training, "snapshot_role", None) == "heldout_gradient_producer"):
            with open(_os_path(result / "provenance.json"), encoding="utf-8") as stream:
                producer_provenance = json.load(stream)
            output_contract.validate_heldout_producer_snapshots(result, config=config, provenance=producer_provenance,
                                                 resolved_digest=digest,
                                                 completed_global_step=load_ordinary_status(result).completed_global_step)
        from .workloads import is_vision_epoch_config
        if not diagnostic and is_vision_epoch_config(config):
            _validate_vision_snapshot_index(result, config=config, resolved_digest=digest)
        return result

    reserve_result_directory(destination)
    resolved_path = write_atomic(destination / "resolved.toml", resolved_bytes)
    if sha256_file(resolved_path) != digest:
        raise RuntimeError("saved resolved.toml digest mismatch")
    bindings_path: Path | None = None
    if bindings:
        if diagnostic:
            bindings_path = write_json_atomic(destination / INPUT_BINDINGS_FILENAME, bindings)
        else:
            bindings_path = _write_private_worker_bindings(destination, bindings)
            write_json_atomic(destination / INPUT_BINDINGS_FILENAME, bindings)
    identity_path = _write_private_worker_identity(destination, source, digest)
    if diagnostic:
        write_diagnostic_status(
            destination,
            initial_diagnostic_status(),
        )
    else:
        write_ordinary_status(
            destination,
            initial_ordinary_status(),
        )
    cleanup_unknown = False
    try:
        try:
            launch_fresh_worker(
                resolved_toml_path=resolved_path,
                result_dir=destination,
                evidence_mode="canonical",
                bindings_path=bindings_path,
                worker_timeout_seconds=worker_timeout_seconds,
            )
        except BoundedSubprocessCleanupError:
            cleanup_unknown = True
            raise
        finally:
            if not cleanup_unknown:
                _remove_private_worker_identity(identity_path)
            if bindings_path is not None and not diagnostic and not cleanup_unknown and not _is_heldout_gradient(config):
                _remove_private_worker_bindings(bindings_path)
                try:
                    (destination / INPUT_BINDINGS_FILENAME).unlink()
                except FileNotFoundError:
                    pass
    except BoundedSubprocessCleanupError:
        raise
    except BoundedSubprocessSetupError as error:
        original = error.__cause__ if error.__cause__ is not None else error
        if diagnostic:
            finalize_diagnostic_failed_result(
                destination,
                status=load_diagnostic_status(destination),
                exception=original,
                failure_stage="setup",
                failed_section=None,
            )
        else:
            finalize_ordinary_failed_result(
                destination,
                status=load_ordinary_status(destination),
                exception=original,
                failure_stage="setup",
                failed_section=None,
            )
        raise
    except KeyboardInterrupt:
        interruption = InterruptedError("experiment interrupted by parent")
        completed_global_step = _confirmed_snapshot_prefix_or_none(destination, interruption)
        if diagnostic:
            finalize_diagnostic_failed_result(
                destination,
                status=load_diagnostic_status(destination),
                exception=interruption,
                failure_stage="training",
                interrupted=True,
            )
        else:
            finalize_ordinary_failed_result(
                destination,
                status=load_ordinary_status(destination),
                exception=interruption,
                failure_stage="training",
                completed_global_step=completed_global_step,
                interrupted=True,
            )
        raise
    except BoundedSubprocessTimeout as interruption:
        completed_global_step = _confirmed_snapshot_prefix_or_none(destination, interruption)
        if diagnostic:
            finalize_diagnostic_failed_result(
                destination,
                status=load_diagnostic_status(destination),
                exception=interruption,
                failure_stage="training",
                interrupted=True,
            )
        else:
            finalize_ordinary_failed_result(
                destination,
                status=load_ordinary_status(destination),
                exception=interruption,
                failure_stage="training",
                completed_global_step=completed_global_step,
                interrupted=True,
            )
        raise
    except subprocess.CalledProcessError as error:
        # A child can exit before publishing its terminal status. Close that
        # result here so a failed run cannot remain falsely marked running.
        try:
            status = load_diagnostic_status(destination) if diagnostic else load_ordinary_status(destination)
            if status.state == "running":
                if diagnostic:
                    finalize_diagnostic_failed_result(
                        destination, status=status, exception=error,
                        failure_stage="training",
                    )
                else:
                    finalize_ordinary_failed_result(
                        destination, status=status, exception=error,
                        failure_stage="training",
                        completed_global_step=_confirmed_snapshot_prefix_or_none(destination, error),
                    )
        except BaseException as publication_error:
            error.add_note(f"terminal failure publication failed: {publication_error!r}")
        raise
    if diagnostic:
        result = verify_diagnostic_reusable_or_block(
            destination,
            expected_digest=digest,
            expected_execution_identity=execution_identity,
            required_artifacts=required,
            expected_result_path=destination.relative_to(REPO_ROOT).as_posix(),
        )
    else:
        from .workloads import is_vision_epoch_config
        if is_vision_epoch_config(config):
            _preflight_vision_result_containment(destination, required_artifacts=required)
        result = verify_ordinary_reusable_or_block(
            destination,
            expected_digest=digest,
            expected_execution_identity=execution_identity,
            required_artifacts=required,
            expected_result_path=destination.relative_to(REPO_ROOT).as_posix(),
        )
        _verify_ordinary_vision_loaded_identity(result, config, execution_identity)
    if not diagnostic and config.use_case.protocol_id == "synthetic_heavy_tail_copula":
        from .workloads.synthetic import configured_steps

        _validate_heavy_tail_snapshot_index(
            result, planned_steps=configured_steps(config), resolved_digest=digest, config=config
        )
    if (not diagnostic and config.use_case.protocol_id == "heldout_linear_mnist"
            and getattr(config.training, "snapshot_role", None) == "heldout_gradient_producer"):
        with open(_os_path(result / "provenance.json"), encoding="utf-8") as stream:
            producer_provenance = json.load(stream)
        output_contract.validate_heldout_producer_snapshots(result, config=config, provenance=producer_provenance,
                                             resolved_digest=digest,
                                             completed_global_step=load_ordinary_status(result).completed_global_step)
    from .workloads import is_vision_epoch_config
    if not diagnostic and is_vision_epoch_config(config):
        _validate_vision_snapshot_index(result, config=config, resolved_digest=digest)
    return result


def _write_private_worker_bindings(destination: Path, bindings: Mapping[str, Mapping[str, str]]) -> Path:
    """Write private worker input outside the ordinary result root.

    Args:
        destination: Reserved ordinary result directory.
        bindings: Validated prerequisite binding rows.

    Returns:
        Path to one repo-local private worker input file.

    Assumptions:
        The file is execution input only and will be removed after worker exit.

    Operations:
        Writes JSON below repo-local temp storage.

    Use case:
        Ordinary runs need worker input without adding a durable result-root file.
    """

    handoff_root = REPO_ROOT / "temp" / "runner_bindings"
    handoff_root.mkdir(parents=True, exist_ok=True)
    handoff = handoff_root / f"{destination.name}__{os.getpid()}__{time.time_ns()}.json"
    return write_json_atomic(handoff, bindings)


def _write_private_worker_identity(destination: Path, source: Path, resolved_digest: str) -> Path:
    WORKER_IDENTITY_ROOT.mkdir(parents=True, exist_ok=True)
    relative = destination.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    key = __import__("hashlib").sha256(relative.encode("utf-8")).hexdigest()
    handoff = WORKER_IDENTITY_ROOT / f"runner__{key}.json"
    source_file = REPO_ROOT / source
    source_digest = sha256_file(source_file) if source_file.is_file() else "unavailable"
    return write_json_atomic(handoff, {
        "source_config": source.as_posix(),
        "source_sha256": source_digest,
        "resolved_sha256": resolved_digest,
        "result_dir": destination.resolve().relative_to(REPO_ROOT.resolve()).as_posix(),
    })


def _remove_private_worker_identity(path: Path) -> None:
    resolved = path.resolve()
    if resolved.parent != WORKER_IDENTITY_ROOT.resolve():
        raise RuntimeError("worker identity path escaped temp/runner_identity")
    try:
        resolved.unlink()
    except FileNotFoundError:
        return


def _remove_private_worker_bindings(path: Path) -> None:
    """Remove one private worker binding file after worker exit.

    Args:
        path: Private handoff file created by ``_write_private_worker_bindings``.

    Returns:
        None.

    Assumptions:
        The path is under repo-local ``temp/runner_bindings``.

    Operations:
        Deletes the handoff file and prunes the immediate empty handoff folder.

    Use case:
        Bound ordinary runs must not leave a second durable binding ledger.
    """

    expected_root = (REPO_ROOT / "temp" / "runner_bindings").resolve()
    resolved = path.resolve()
    if resolved.parent != expected_root:
        raise RuntimeError("private worker bindings path escaped temp/runner_bindings")
    try:
        resolved.unlink()
    except FileNotFoundError:
        return
    try:
        expected_root.rmdir()
    except OSError:
        return


def _verify_worker_resolved_input(resolved_toml: Path, result_dir: Path) -> Any:
    """Implement the verify worker resolved input operation for the supplied inputs."""
    root = Path(result_dir).resolve()
    resolved = Path(resolved_toml).resolve()
    expected = (root / "resolved.toml").resolve()
    if resolved != expected:
        raise ConfigError("worker resolved_toml must be resolved.toml inside result_dir")
    payload = _load_status_payload(root)
    try:
        _validate_ordinary_status_payload(payload)
    except ExistingResultError as ordinary_error:
        if ordinary_error.__cause__ is not None:
            raise
        try:
            _validate_diagnostic_status_payload(payload)
        except ExistingResultError as diagnostic_error:
            raise ordinary_error from diagnostic_error
        return DiagnosticResultStatus(**payload)
    return OrdinaryResultStatus(**payload)


def _preflight_native_cuda_runtime(config: Any) -> None:
    """Load prepared native kernels and prove CUDA execution before model construction."""

    cat_config = getattr(config, "cat", None)
    control_config = getattr(config, "control", None)
    uses_native_cat = (
        cat_config is not None
        and getattr(cat_config, "enabled", False) is True
    )
    uses_native_control = (
        control_config is not None
        and getattr(control_config, "kind", None) == "baseline_cpp"
        and getattr(control_config, "compute_level", None) == "cpp_kernel"
    )
    if not uses_native_cat and not uses_native_control:
        return

    from cat.kernels import registration
    from cat.kernels.build import ensure_lowrank_extension_loaded

    try:
        ensure_lowrank_extension_loaded()
        registration.probe_cuda(config.experiment.device)
    except CATSetupError as exc:
        raise ConfigError(f"CAT native CUDA preflight failed: {exc}") from exc


def _preflight_lowrank_memory_fit(config: Any) -> None:
    """Reject oversized LowRank state before workload and model construction."""

    cat_config = getattr(config, "cat", None)
    if not (
        cat_config is not None
        and cat_config.enabled is True
        and cat_config.estimator.get("name") == "lowrank_diagonal"
    ):
        return
    metadata = _lowrank_memory_metadata(config)
    required_keys = {
        "protocol_id",
        "model_id",
        "parameter_count",
        "dtype_bytes",
        "metadata_source",
    }
    missing = sorted(key for key in required_keys if key not in metadata)
    if missing:
        raise CATConfigurationError(
            "LowRank memory preflight requires workload metadata: " + ", ".join(missing)
        )
    protocol_id = metadata["protocol_id"]
    model_id = metadata["model_id"]
    metadata_source = metadata["metadata_source"]
    if not isinstance(protocol_id, str) or not protocol_id:
        raise CATConfigurationError("LowRank memory preflight requires valid protocol_id metadata")
    if not isinstance(model_id, str) or not model_id:
        raise CATConfigurationError("LowRank memory preflight requires valid model_id metadata")
    if not isinstance(metadata_source, str) or not metadata_source:
        raise CATConfigurationError("LowRank memory preflight requires valid metadata_source metadata")
    parameter_count = int(metadata["parameter_count"])
    dtype_bytes = int(metadata["dtype_bytes"])
    if parameter_count <= 0:
        raise CATConfigurationError("LowRank memory preflight requires positive parameter_count metadata")
    if dtype_bytes <= 0:
        raise CATConfigurationError("LowRank memory preflight requires positive dtype_bytes metadata")
    lowrank = cat_config.estimator.get("lowrank")
    if not isinstance(lowrank, Mapping):
        raise CATConfigurationError(
            "LowRank memory preflight requires a configured lowrank table."
        )
    if "r_max" not in lowrank:
        raise CATConfigurationError(
            "LowRank memory preflight requires lowrank.r_max."
        )
    r_max = int(lowrank["r_max"])
    optimiser_state_multiplier = _optimiser_state_multiplier(getattr(config, "training", {}))
    if cat_config.active_ratio is not None:
        active_set_regime = (
            "always_all_active"
            if float(cat_config.active_ratio) == 1.0
            else "may_be_partial"
        )
    else:
        candidate_count = getattr(cat_config, "parser_known_candidate_count", None)
        if candidate_count is None:
            raise CATConfigurationError(
                "LowRank memory preflight requires parser-known candidate-count metadata for active_count."
            )
        active_set_regime = (
            "always_all_active"
            if int(cat_config.active_count) == int(candidate_count)
            else "may_be_partial"
        )
    from cat.estimators.lowrank_diagonal import estimate_lowrank_memory_capacity

    output_requests = _lowrank_memory_output_requests(config)
    estimate = estimate_lowrank_memory_capacity(
        dimension=parameter_count,
        r_max=r_max,
        dtype_bytes=dtype_bytes,
        optimiser_state_multiplier=optimiser_state_multiplier,
        active_set_regime=active_set_regime,
        **output_requests,
    )
    required_bytes = estimate.required_bytes
    budget_bytes = _cuda_device_budget_bytes(config)
    if required_bytes > budget_bytes:
        raise CATConfigurationError(
            "LowRank memory preflight failed before model construction: "
            f"required_bytes={required_bytes}, device_budget_bytes={budget_bytes}"
        )


def _lowrank_memory_output_requests(config: Any) -> dict[str, bool | int]:
    """Return the estimator storage requests resolved for one CAT action."""

    from experiments.workloads._reference import estimator_options

    lowrank = estimator_options(config).lowrank
    if lowrank is None:
        raise CATConfigurationError("Low-rank memory output requests require low-rank estimator options.")
    names = (
        "write_conditional_variance",
        "write_unconditional_variance",
        "write_conditional_trace",
        "write_unconditional_trace",
        "write_rb_gain",
    )
    return {
        **{name: bool(getattr(lowrank, name)) for name in names},
        "observation_history_capacity": int(lowrank.observation_history_capacity),
    }


def _close_workload_data_loaders(workload: Any) -> None:
    """Stop persistent data-loader workers before the fresh worker exits.

    Args:
        workload: Built workload exposing training and optional evaluation loaders.

    Returns:
        None.

    Assumptions:
        A loader may be wrapped by a workload-specific reseeding adapter. The
        wrapped PyTorch loader owns the persistent iterator.

    Operations:
        Shut down each live persistent iterator once and clear its iterator
        reference so interpreter shutdown does not wait on stale workers.

    Use case:
        Ordinary fresh workers with persistent data-loader workers.
    """

    for loader in (
        getattr(workload, "train_loader", None),
        getattr(workload, "evaluation_loader", None),
    ):
        if loader is None:
            continue
        wrapped = getattr(loader, "loader", loader)
        iterator = getattr(wrapped, "_iterator", None)
        if iterator is None:
            continue
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if not callable(shutdown):
            continue
        shutdown()
        wrapped._iterator = None


def _lowrank_memory_metadata(config: Any) -> Mapping[str, Any]:
    """Implement the lowrank memory metadata operation for the supplied inputs."""
    override = getattr(config, "lowrank_memory_metadata", None)
    if isinstance(override, Mapping):
        return override
    loader = globals().get("lowrank_memory_metadata_for_config")
    if not callable(loader):
        from experiments.workloads import lowrank_memory_metadata_for_config as loader

    metadata = loader(config)
    if is_dataclass(metadata):
        return asdict(metadata)
    if isinstance(metadata, Mapping):
        return dict(metadata)
    return dict(vars(metadata))


def _optimiser_state_multiplier(training: Any) -> int:
    """Implement the optimiser state multiplier operation for the supplied inputs."""
    update_rule = str(getattr(training, "update_rule", "sgd"))
    if update_rule in {"adam", "adamw", "conditional_adam"}:
        return 2
    if update_rule == "momentum":
        return 1
    return 0


def _cuda_device_budget_bytes(config: Any) -> int:
    """Implement the cuda device budget bytes operation for the supplied inputs."""
    try:
        import torch

        device = getattr(getattr(config, "experiment", None), "device", "cuda")
        free, total = torch.cuda.mem_get_info(device)
        del total
        if int(free) < 0:
            raise CATConfigurationError("CUDA reported a negative free device-memory budget")
        return int(free)
    except Exception as exc:
        raise CATConfigurationError(
            "LowRank memory preflight requires CUDA device budget before model construction"
        ) from exc


def run_worker(
    *,
    resolved_toml: Path,
    result_dir: Path,
    evidence_mode: EvidenceMode,
    source_config: Path | None = None,
    bindings_path: Path | None = None,
) -> None:
    """Reload one resolved TOML and execute its single measured trajectory."""

    from cat.kernels.build import require_release_scientific_profile

    require_release_scientific_profile()
    status = _verify_worker_resolved_input(resolved_toml, result_dir)
    if source_config is None:
        relative_result = Path(result_dir).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        key = __import__("hashlib").sha256(relative_result.encode("utf-8")).hexdigest()
        handoff = WORKER_IDENTITY_ROOT / f"runner__{key}.json"
        if not handoff.is_file():
            raise ConfigError("worker identity sidecar is missing")
        identity = json.loads(handoff.read_text(encoding="utf-8"))
        if identity.get("result_dir") != Path(result_dir).resolve().relative_to(REPO_ROOT.resolve()).as_posix():
            raise ConfigError("worker identity result directory mismatch")
        if identity.get("resolved_sha256") != sha256_file(resolved_toml):
            raise ConfigError("worker resolved.toml SHA-256 mismatch")
        source_config = Path(identity["source_config"])
        if identity.get("source_sha256") != sha256_file(REPO_ROOT / source_config):
            raise ConfigError("worker source config SHA-256 mismatch")
    if bindings_path is None:
        candidate = result_dir / INPUT_BINDINGS_FILENAME
        if candidate.is_file():
            bindings_path = candidate

    if evidence_mode != "canonical":
        raise ConfigError(f"unsupported worker evidence mode: {evidence_mode!r}")
    document = load_toml(resolved_toml)
    config = validate_resolved_config(
        document,
        source_config=resolved_toml if source_config is None else source_config,
    )
    if _is_heldout_gradient(config) and isinstance(status, OrdinaryResultStatus):
        status = DiagnosticResultStatus(**{
            key: value for key, value in asdict(status).items()
            if key not in {"completed_round", "client_local_prefix"}
        })
    ordinary = isinstance(status, OrdinaryResultStatus)
    bindings = _load_bindings(bindings_path)
    if _is_heldout_gradient(config):
        if ordinary:
            raise ConfigError("heldout_gradient requires direct diagnostic status")
        try:
            metadata = _diagnostic_terminal_metadata(config, result_dir, status, bindings)
            snapshot = _heldout_snapshot_binding(config, bindings)
            _run_heldout_gradient_diagnostic(
                config=config,
                result_dir=result_dir,
                metadata=metadata,
                snapshot_path=snapshot,
                index_path=REPO_ROOT / bindings["producer_snapshot_index"]["path"],
                index_sha256=bindings["producer_snapshot_index"]["sha256"],
                include_bindings=bool(bindings),
            )
        except BaseException as exc:
            try:
                _finalize_worker_failure(result_dir, status=status, exception=exc)
            except BaseException as publication_error:
                raise exc from publication_error
            raise
        return

    if not ordinary:
        raise ConfigError("only heldout_gradient may use direct diagnostic status")

    workload: Any | None = None
    recorder: Any | None = None
    execution_report_reader: Callable[[], Mapping[str, Any]] | None = None
    try:
        metadata = _ordinary_terminal_metadata(config, result_dir, status, bindings)
        if (config.use_case.protocol_id == "synthetic_heavy_tail_copula"
                and config.training.loss == "direct_generated_update"):
            _run_student_t_copula_diagnostic(
                config=config,
                result_dir=result_dir,
                metadata=metadata,
            )
        from experiments.workloads import seed_process

        seed_process(config)
        if config.cat is not None:
            _preflight_lowrank_memory_fit(config)
        _preflight_native_cuda_runtime(config)
        recorder_factory = _ordinary_recorder_factory(config, result_dir)
        workload = _build_workload(config, recorder_factory=recorder_factory)
        from .workloads import is_vision_epoch_config, vision_config_steps_per_epoch
        if is_vision_epoch_config(config):
            if len(workload.train_loader) != vision_config_steps_per_epoch(config):
                raise ConfigError("vision training loader length disagrees with resolved data")
        model = getattr(workload, "model", None)
        model_provenance = getattr(workload, "_model_provenance", None)
        if model is None or not isinstance(model_provenance, Mapping):
            raise ConfigError("ordinary model provenance requires the model and its executing update owner")
        if (model_provenance.get("class") != type(model).__qualname__
                or not model_provenance.get("parameters") or not model_provenance.get("groups")):
            raise ConfigError("ordinary model provenance disagrees with its setup owner")
        workload_metadata = getattr(workload, "metadata", {})
        data_provenance = (
            workload_metadata.get("data_provenance", {})
            if isinstance(workload_metadata, Mapping)
            else {}
        )
        data_protocol_id = (
            data_provenance.get("data_protocol_id")
            if isinstance(data_provenance, Mapping)
            else None
        )
        provenance = dict(metadata.provenance)
        provenance["model"] = dict(model_provenance)
        if config.use_case.protocol_id == "cifar10_loss_sampling":
            setup = data_provenance.get("cifar_sampling_setup") if isinstance(data_provenance, Mapping) else None
            if not isinstance(setup, Mapping):
                raise ConfigError("CIFAR sampling setup evidence is missing")
            provenance["cifar_sampling_setup"] = dict(setup)
        dataset_name = getattr(getattr(config, "data", None), "dataset", None)
        if dataset_name in {"MNIST", "FashionMNIST", "CIFAR10"}:
            loaded = workload_metadata.get("vision_raw_data_identity") if isinstance(workload_metadata, Mapping) else None
            execution = provenance.get("execution_identity")
            manifest_digest = execution.get("prepared_data_manifest_sha256") if isinstance(execution, Mapping) else None
            if dataset_name == "CIFAR10":
                raw_paths = {*(f"cifar-10-batches-py/data_batch_{index}" for index in range(1, 6)),
                             "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"}
            else:
                raw_paths = {f"{dataset_name}/raw/{name}" for name in
                             ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                              "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}
            raw = loaded.get("raw_sha256") if isinstance(loaded, Mapping) else None
            if (not isinstance(loaded, Mapping) or set(loaded) != {"dataset", "manifest_sha256", "raw_sha256"}
                    or loaded.get("dataset") != dataset_name or loaded.get("manifest_sha256") != manifest_digest
                    or not isinstance(manifest_digest, str) or len(manifest_digest) != 64
                    or any(char not in "0123456789abcdef" for char in manifest_digest)
                    or not isinstance(raw, Mapping) or set(raw) != raw_paths
                    or any(not isinstance(value, str) or len(value) != 64
                           or any(char not in "0123456789abcdef" for char in value) for value in raw.values())):
                raise ConfigError("ordinary vision loaded-data identity is missing or inconsistent")
            provenance["vision_raw_data_identity"] = dict(loaded)
        if data_protocol_id is not None:
            provenance["data_protocol_id"] = str(data_protocol_id)
        if config.use_case.protocol_id in {"bert_glue_full", "bert_glue_houlsby_peft"}:
            from .workloads.glue import GLUE_PREPARED_REQUIRED_FILES

            identity = provenance.get("execution_identity")
            manifest_digest = identity.get("prepared_data_manifest_sha256") if isinstance(identity, Mapping) else None
            try:
                manifest_bytes = (REPO_ROOT / config.data.prepared_manifest).read_bytes()
                if hashlib.sha256(manifest_bytes).hexdigest() != manifest_digest:
                    raise ConfigError("GLUE prepared-data manifest digest mismatch")
                manifest = json.loads(manifest_bytes)
            except (OSError, UnicodeError, ValueError) as exc:
                raise ConfigError("GLUE prepared-data manifest is unreadable or invalid") from exc
            entries = manifest.get("datasets") if isinstance(manifest, Mapping) else None
            glue_entries = [entry for entry in entries if isinstance(entry, Mapping) and entry.get("name") == "glue"] \
                if isinstance(entries, list) else []
            if not isinstance(manifest, Mapping) or manifest.get("format_version") != "cat_prepared_data_v1" \
                    or len(glue_entries) != 1:
                raise ConfigError("GLUE prepared-data manifest must contain one GLUE entry")
            hashes = glue_entries[0].get("sha256")
            if not isinstance(hashes, Mapping) or any(
                    not isinstance(hashes.get(path), str) or len(hashes[path]) != 64
                    or any(char not in "0123456789abcdef" for char in hashes[path])
                    for path in GLUE_PREPARED_REQUIRED_FILES):
                raise ConfigError("GLUE prepared-data manifest has invalid required file digests")
            provenance["glue_prepared_file_sha256"] = {path: hashes[path] for path in GLUE_PREPARED_REQUIRED_FILES}
        generated_laws = {
            "synthetic_gradient_variance": "variance_only",
            "synthetic_gradient_quadratic": "quadratic_rank4",
            "synthetic_gradient_toeplitz": "weak_toeplitz",
        }
        law = generated_laws.get(config.use_case.protocol_id)
        if law is not None:
            from .workloads.synthetic import configured_steps

            digests = ("generator_stream_digest", "generator_covariance_digest", "initial_parameter_state_digest")
            expected = {
                "generator_id": f"{law}_v1",
                "generator_law": law,
                "generator_stream_steps": configured_steps(config),
                "generator_stream_encoding": "cat_synthetic_stream_fp32_le_v1",
                "generator_covariance_encoding": "cat_synthetic_covariance_fp64_le_v1",
            }
            if (not isinstance(workload_metadata, Mapping)
                    or any(workload_metadata.get(key) != value for key, value in expected.items())
                    or type(workload_metadata.get("generator_stream_steps")) is not int
                    or any(not isinstance(workload_metadata.get(key), str)
                           or len(workload_metadata[key]) != 64
                           or any(char not in "0123456789abcdef" for char in workload_metadata[key])
                           for key in digests)):
                raise ConfigError("generated-gradient provenance is missing or invalid")
            provenance.update({key: workload_metadata[key] for key in (*expected, *digests)})
        if config.use_case.protocol_id == "synthetic_binary_vqc120":
            data = data_provenance.get("vqc120_data") if isinstance(data_provenance, Mapping) else None
            extrema = ("train_min", "train_max")
            digests = ("permutation_sha256", "train_transformed_sha256", "validation_transformed_sha256")
            if (not isinstance(data, Mapping)
                    or set(data) != {*extrema, *digests}
                    or any(not isinstance(data.get(key), (list, tuple))
                           or len(data[key]) != 2
                           or any(type(value) is not float or not math.isfinite(value) for value in data[key])
                           for key in extrema)
                    or any(not isinstance(data.get(key), str)
                           or len(data[key]) != 64
                           or any(char not in "0123456789abcdef" for char in data[key])
                           for key in digests)):
                raise ConfigError("VQC120 data provenance is missing or invalid")
            provenance["vqc120_data"] = dict(data)
        metadata = OrdinaryTerminalMetadata(
            status=metadata.status,
            seed=metadata.seed,
            device=metadata.device,
            provenance={**provenance, "rng": _ordinary_rng_record(config, workload)},
        )
        from .measurements import UnifiedMeasurements
        from .training import _planned_optimizer_steps, run_training

        byte_requirements = _ordinary_protocol_byte_requirements(
            config.use_case.protocol_id,
        )
        recorder = getattr(workload, "cat_recorder", None)
        cat_step_for_batch = getattr(workload, "cat_step_for_batch", None)
        if cat_step_for_batch is not None and not callable(cat_step_for_batch):
            raise TypeError("workload cat_step_for_batch must be callable when provided")
        step_flops_provider = getattr(workload, "step_flops", None)
        if step_flops_provider is not None and not callable(step_flops_provider):
            raise TypeError("workload step_flops must be callable when provided")
        if cat_step_for_batch is not None:
            recorder = getattr(recorder, "recorder", None)
        if recorder is None:
            recorder = UnifiedMeasurements(
            result_dir,
            event_capacity=_ordinary_event_capacity(config, workload),
            config=config,
            workload=workload,
            language_activity_required=_ordinary_language_activity_required(
                config.use_case.protocol_id,
            ),
            embedding_bytes_required=byte_requirements["embedding_bytes"],
            federated_bytes_required=byte_requirements["federated_bytes"],
            )
        else:
            recorder.result_dir = result_dir
            recorder.workload = workload
        if hasattr(recorder, "__dict__"):
            recorder.step_flops_provider = step_flops_provider
        bind_recorder = getattr(workload, "bind_recorder", None)
        if callable(bind_recorder):
            bind_recorder(recorder)
        try:
            run_training(
                workload=workload,
                batches=_training_batches(workload.train_loader, config),
                recorder=recorder,
                cat_step=getattr(workload, "cat_step", None),
                cat_step_for_batch=cat_step_for_batch,
                step_flops_provider=step_flops_provider,
                terminal_metadata=metadata,
                planned_steps=_planned_optimizer_steps(config, workload),
                snapshot_after_steps=getattr(workload, "snapshot_after_steps", {}),
                snapshot_writer=getattr(workload, "snapshot_writer", None),
                generated_dense=(getattr(workload, "_generated_dense_builder", None)
                                 is _GENERATED_DENSE_BUILDER and config.cat is None),
                progress_sink=lambda completed_steps: print(
                    f"progress completed_global_step={completed_steps - 1}",
                    flush=True,
                ),
            )
        except BaseException as primary_error:
            try:
                _close_workload_data_loaders(workload)
            except BaseException as cleanup_error:
                primary_error.add_note(f"data-loader cleanup failed: {cleanup_error}")
            raise
        _close_workload_data_loaders(workload)
    except BaseException as exc:
        from .measurements import MoERouteFailure

        completed_global_step: int | None = None
        execution_report: Mapping[str, Any] | None = None
        federated_evidence = getattr(workload, "federated_evidence", None)
        if callable(federated_evidence):
            try:
                evidence = federated_evidence()
                completed_global_step = evidence["completed_global_step"]
                status = replace(status, completed_round=evidence["completed_round"],
                                 client_local_prefix=evidence["client_local_prefix"])
                publish = getattr(recorder, "publish_federated_failure_rows", None)
                if callable(publish):
                    publish(
                        evidence,
                        publish_summary=(
                            "federated_client_reports" in evidence
                            or bool(evidence.get("protocol_rows"))
                        ),
                    )
            except BaseException as evidence_error:
                exc.add_note(f"could not publish federated failure evidence: {evidence_error}")
        report = (
            getattr(recorder, "execution_report_reader", None)
            if recorder is not None else None
        )
        if (callable(report) and not callable(federated_evidence)
                and not getattr(recorder, "_native_dense_report_bound", False)):
            try:
                # A CAT-only federated test double has no committed client
                # evidence. Keep its terminal ordinal valid without claiming
                # an empty federated barrier contains committed work.
                if config.use_case.protocol_id == "federated_cifar10_resnet18":
                    status = replace(status, completed_round=None, client_local_prefix=None)
                execution_report = report()
                if not isinstance(execution_report, Mapping):
                    raise TypeError("CAT execution report must be a mapping")
                last_completed = execution_report.get("completed_global_step")
                if type(last_completed) is not int or last_completed < -1:
                    raise RuntimeError(
                        "CAT execution report completed_global_step must be an integer >= -1"
                    )
                completed_global_step = (
                    last_completed + (config.use_case.protocol_id == "federated_cifar10_resnet18")
                    if last_completed >= 0
                    else -1
                )
            except BaseException as report_error:
                exc.add_note(f"could not read CAT confirmed prefix: {report_error}")
        if getattr(recorder, "_native_dense_report_bound", False):
            confirmed = recorder._native_dense_confirmed
            if confirmed is not None:
                if isinstance(exc, MoERouteFailure):
                    confirmed = min(confirmed, exc.confirmed_prefix)
                completed_global_step = confirmed - 1
        elif isinstance(exc, MoERouteFailure):
            completed_global_step = exc.confirmed_prefix - 1
        elif (recorder is not None
              and type(getattr(recorder, "_student_post_commit_guard_prefix", None)) is int
              and getattr(recorder, "_student_post_commit_guard_prefix") >= 0):
            completed_global_step = recorder._student_post_commit_guard_prefix - 1
        elif completed_global_step is None and getattr(recorder, "_generated_dense_reader", None) is not None:
            completed_global_step = recorder._generated_dense_confirmed - 1
        if (config.use_case.protocol_id == "federated_cifar10_resnet18"
                and not callable(federated_evidence)
                and callable(report)):
            observed = report().get("completed_global_step")
            if type(observed) is int and observed >= 0:
                completed_global_step = observed + 1
        if (not callable(federated_evidence) and recorder is not None
                and getattr(recorder, "_ended", False)):
            try:
                recorder.publish_ordinary_failure_rows(metadata)
            except BaseException as publication_error:
                from .training import _note_cleanup_failure
                _note_cleanup_failure(exc, "partial publication failed", publication_error)
        try:
            _finalize_worker_failure(
                result_dir,
                status=status,
                exception=exc,
                completed_global_step=completed_global_step,
                execution_report=execution_report,
            )
        except BaseException as publication_error:
            raise exc from publication_error
        raise


def _add_workload_additional_artifacts(workload: Any, artifacts: Sequence[str]) -> None:
    """Add runner-owned result files to workload artefact metadata.

    Args:
        workload: Built workload consumed by the shared training loop.
        artifacts: Result-relative file paths that already exist before
            training starts.

    Returns:
        None. The workload artefact tuple is updated in place.

    Assumptions:
        Timing finalisation validates the paths before hashing them.

    Operations:
        Merges runner-owned artefacts with workload-owned artefacts while
        preserving first occurrence order.

    Use case:
        Bound prerequisite rows must be hashed in ordinary provenance when a
        notebook supplies `artifact_bindings`.
    """

    existing = getattr(workload, "additional_artifacts", ())
    if existing is None:
        existing = ()
    if isinstance(existing, str) or not isinstance(existing, Sequence):
        raise ConfigError("workload.additional_artifacts must be a sequence of relative file paths")
    workload.additional_artifacts = tuple(dict.fromkeys([*existing, *artifacts]))


def _worker_parser() -> argparse.ArgumentParser:
    """Implement the worker parser operation for the supplied inputs."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("command", choices=("_worker",))
    parser.add_argument("--resolved-toml", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.set_defaults(evidence_mode="canonical", bindings=None, source_config=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the private worker entry point; notebooks call ``run_experiment``."""

    args = _worker_parser().parse_args(argv)
    run_worker(
        resolved_toml=args.resolved_toml,
        result_dir=args.result_dir,
        evidence_mode=args.evidence_mode,
        source_config=args.source_config,
        bindings_path=args.bindings,
    )
    return 0


def _repo_relative_file(path: str | Path) -> Path:
    """Return an existing TOML path relative to the declared scientific input roots."""

    raw = Path(path)
    resolved = raw.resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()
    try:
        relative = resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ConfigError("config path must be inside the repository") from exc
    if relative.suffix != ".toml" or not resolved.is_file():
        if resolved.is_dir():
            raise ConfigError("directory discovery is unsupported; name one .toml file")
        raise ConfigError(f"expected one existing .toml file, got: {relative.as_posix()}")
    allowed_roots = (
                    Path("configs/test-suite"),
                    Path("configs/paper-suite"),
                    Path("configs/diagnostics"),
                    )
    if not any(relative.is_relative_to(root) for root in allowed_roots):
        raise ConfigError("experiment TOMLs must be under configs/test-suite, configs/paper-suite or configs/diagnostics")
    return relative


def _validate_artifact_bindings(
    bindings: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, str]]:
    """Validate explicit notebook-supplied producer evidence bindings."""

    result: dict[str, dict[str, str]] = {}
    suffixes = {
        "producer_snapshot_index": ("snapshots", "index.json"),
        "teacher_snapshot": ("snapshots",),
    }
    for role, row in bindings.items():
        suffix = suffixes.get(role)
        if suffix is None:
            raise ConfigError(f"unsupported artifact binding role: {role!r}")
        required = {"path", "sha256", "producer_resolved_toml_sha256"}
        if set(row) != required:
            raise ConfigError(
                f"{role} requires " + ", ".join(sorted(required))
            )
        path = _validate_scientific_repo_relative_path(
            row["path"],
            f"{role}.path",
        )
        for key in sorted(required - {"path"}):
            value = row[key]
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ConfigError(f"{role}.{key} must be lowercase SHA-256")
        valid_path = (len(path.parts) >= 2 and path.parts[-2] == "snapshots"
                      if role == "teacher_snapshot" else tuple(path.parts[-len(suffix):]) == suffix)
        if not valid_path:
            raise ConfigError(
                f"{role} must be a repository-relative {'/'.join(suffix)}"
            )
        result[role] = {**dict(row), "path": path.as_posix()}
    return result


def _require_finite_json_number(value: Any, context: str) -> float:
    """Return a finite JSON number.

    Args:
        value: Candidate number.
        context: Error context.

    Returns:
        The value as a float.

    Raises:
        ConfigError: If the value is not finite.
    """

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{context} must be finite")
    return result


def _require_finite_diagnostic_document(value: Any, context: str) -> None:
    """Reject non-finite numeric values before diagnostic evidence is published."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _require_finite_diagnostic_document(item, f"{context}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_finite_diagnostic_document(item, f"{context}[{index}]")
    elif type(value) is float and not math.isfinite(value):
        raise DataError(f"{context} must be finite")


def _resolve_flop_provenance_config_path(value: Any, context: str) -> Path:
    """Resolve a FLOP NCU provenance config path."""

    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a non-empty config path")
    windows_path = PureWindowsPath(value)
    posix_path = PurePosixPath(value.replace("\\", "/"))
    if windows_path.is_absolute() or windows_path.drive or value.startswith("\\\\") or posix_path.is_absolute():
        path = Path(value)
    else:
        path = REPO_ROOT / _validate_scientific_repo_relative_path(value, context)
    if not path.is_file():
        raise ConfigError(f"FLOP validation NCU config path is missing: {path}")
    return path


def _bind_prerequisite_artifacts(
    document: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Merge exact notebook-owned prerequisite identities into one resolved config."""

    resolved = json.loads(json.dumps(document))
    protocol = resolved.get("protocol")
    is_kd_consumer = (
        isinstance(protocol, dict)
        and protocol.get("card_id") == "cifar10_kd"
        and protocol.get("objective") == "knowledge_distillation"
    )
    teacher = bindings.get("teacher_snapshot")
    if is_kd_consumer:
        if teacher is None:
            raise ConfigError(
                "knowledge_distillation requires artifact_bindings['teacher_snapshot'] "
                "with path, sha256, and producer_resolved_toml_sha256"
            )
        path = REPO_ROOT / teacher["path"]
        if not path.is_file():
            raise ConfigError("KD teacher snapshot binding is missing")
        if sha256_file(path) != teacher["sha256"]:
            raise ConfigError("KD teacher snapshot binding SHA-256 mismatch")
        producer_root = path.parent.parent
        resolved_path = producer_root / "resolved.toml"
        provenance_path = producer_root / "provenance.json"
        status_path = producer_root / "status.json"
        if not all(path.is_file() for path in (resolved_path, provenance_path, status_path)):
            raise ConfigError("KD teacher prerequisite provenance is incomplete")
        if sha256_file(resolved_path) != teacher["producer_resolved_toml_sha256"]:
            raise ConfigError("KD teacher producer resolved-TOML SHA-256 mismatch")
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError("KD teacher prerequisite provenance is malformed") from exc
        if provenance.get("resolved_toml_sha256") != teacher["producer_resolved_toml_sha256"]:
            raise ConfigError("KD teacher producer provenance digest mismatch")
        status = load_ordinary_status(producer_root)
        if status.state != "completed":
            raise ConfigError("KD teacher prerequisite is not a valid completed result")
        if provenance.get("resolved_toml_sha256") != teacher["producer_resolved_toml_sha256"]:
            raise ConfigError("KD teacher prerequisite provenance digest mismatch")
        protocol["teacher_path"] = teacher["path"]
        protocol["teacher_sha256"] = teacher["sha256"]
    elif teacher is not None:
        raise ConfigError(
            "teacher_snapshot binding is valid only for a knowledge_distillation consumer"
        )
    return resolved


def _load_bindings(path: Path | None) -> dict[str, dict[str, str]]:
    """Implement the load bindings operation for the supplied inputs."""
    if path is None:
        return {}
    try:
        with open(_os_path(path), encoding="utf-8") as stream:
            payload = json.load(stream)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ConfigError("input artifact bindings are missing or malformed") from exc
    if not isinstance(payload, dict):
        raise ConfigError("input artifact bindings must be a table")
    return _validate_artifact_bindings(payload)








def _heldout_snapshot_binding(config: Any, bindings: Mapping[str, Mapping[str, str]]) -> Path:
    """Resolve one exact snapshot from an explicitly bound, hashed producer index."""

    row = bindings.get("producer_snapshot_index")
    if row is None:
        raise DataError("heldout_gradient producer snapshot index binding is missing")
    index_path = REPO_ROOT / row["path"]
    if not _path_is_file(index_path):
        raise DataError("heldout snapshot missing")
    producer_root = index_path.parent.parent
    _, provenance, _, resolved_digest = heldout_producer_evidence(index_path, row["sha256"])
    if provenance.get("resolved_toml_sha256") != row["producer_resolved_toml_sha256"]:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if resolved_digest != row["producer_resolved_toml_sha256"]:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if provenance.get("seed") != int(config.experiment.seed):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    producer_source_config = provenance.get("source_config")
    if not isinstance(producer_source_config, str):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    epoch = int(config.diagnostic.heldout_gradient.snapshot_epoch)
    entry = heldout_index_entry(index_path, seed=int(config.experiment.seed), epoch=epoch,
                                 resolved_digest=row["producer_resolved_toml_sha256"],
                                 source_config=producer_source_config, index_sha256=row["sha256"])
    snapshot = contained_heldout_snapshot(producer_root, entry.get("path"))
    if not _path_is_file(snapshot):
        raise DataError("heldout snapshot missing")
    if os.stat(_os_path(snapshot)).st_size != entry["byte_length"] or sha256_file(snapshot) != entry["sha256"]:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    return snapshot


def _ordinary_recorder_factory(config: Any, result_dir: Path) -> Any:
    """Create the one setup-bound ordinary recorder for direct CAT builders."""

    def factory(workload: Any) -> Any:
        """Return the factory result for the supplied inputs."""
        from .measurements import UnifiedMeasurements

        protocol_id = config.use_case.protocol_id
        requirements = _ordinary_protocol_byte_requirements(protocol_id)
        planned_steps = int(getattr(workload, "_cat_planned_steps", 0))
        if planned_steps <= 0:
            planned_steps = int(config.training.max_steps)
            if planned_steps <= 0:
                planned_steps = int(config.training.epochs)
        event_capacity = int(
            getattr(workload, "_cat_event_capacity_hint", planned_steps)
        )
        return UnifiedMeasurements(
            result_dir,
            event_capacity=max(1, event_capacity),
            config=config,
            workload=workload,
            language_activity_required=_ordinary_language_activity_required(protocol_id),
            embedding_bytes_required=requirements["embedding_bytes"],
            federated_bytes_required=requirements["federated_bytes"],
        )

    return factory


def _invoke_workload_builder(
    builder: Any,
    config: Any,
    recorder_factory: Any | None,
) -> Any:
    """Call a workload builder with the optional runner-owned recorder."""

    if recorder_factory is None:
        return builder(config)
    return builder(config, recorder_factory=recorder_factory)


def _run_student_t_copula_diagnostic(*, config: Any, result_dir: Path, metadata: Any) -> None:
    """Validate ownership of the Student direct-update diagnostic boundary."""

    if config.use_case.protocol_id != "synthetic_heavy_tail_copula":
        raise ConfigError("Student diagnostic requires synthetic_heavy_tail_copula")
    if config.training.loss != "direct_generated_update":
        raise ConfigError("Student diagnostic requires direct_generated_update")


def _build_workload(config: Any, *, recorder_factory: Any | None = None) -> Any:
    """Implement the build workload operation for the supplied inputs."""
    protocol_id = config.use_case.protocol_id
    if protocol_id in {
        "mnist_linear",
        "heldout_linear_mnist",
        "student_mnist49",
        "mnist_mlp",
        "mnist_convnet",
    }:
        from .workloads.mnist import build_mnist_workload

        return _invoke_workload_builder(build_mnist_workload, config, recorder_factory)
    if protocol_id in {"fashion_linear", "fashion_mlp", "fashion_convnet"}:
        from .workloads.fashion_mnist import build_fashion_mnist_workload

        return _invoke_workload_builder(build_fashion_mnist_workload, config, recorder_factory)
    if protocol_id == "cifar10_resnet18":
        from .workloads.cifar10 import build_cifar10_workload

        return _invoke_workload_builder(build_cifar10_workload, config, recorder_factory)
    if protocol_id == "cifar10_kd":
        from .workloads.cifar10 import build_knowledge_distillation_workload

        return _invoke_workload_builder(
            build_knowledge_distillation_workload,
            config,
            recorder_factory,
        )
    if protocol_id == "cifar10_loss_sampling":
        from .workloads.cifar10 import build_loss_prioritised_sampling_workload

        return _invoke_workload_builder(
            build_loss_prioritised_sampling_workload,
            config,
            recorder_factory,
        )
    if protocol_id == "movielens_dlrm":
        from .workloads.movielens import build_movielens_workload

        return _invoke_workload_builder(build_movielens_workload, config, recorder_factory)
    if protocol_id == "transformer_wikitext2":
        from .workloads.wikitext2 import build_transformer_workload

        return _invoke_workload_builder(build_transformer_workload, config, recorder_factory)
    if protocol_id == "moe_wikitext2":
        from .workloads.wikitext2 import build_moe_workload

        return _invoke_workload_builder(build_moe_workload, config, recorder_factory)
    if protocol_id == "bert_glue_full":
        from .workloads.glue import build_bert_glue_workload

        return _invoke_workload_builder(build_bert_glue_workload, config, recorder_factory)
    if protocol_id == "bert_glue_houlsby_peft":
        from .workloads.glue import build_houlsby_peft_workload

        return _invoke_workload_builder(build_houlsby_peft_workload, config, recorder_factory)
    if protocol_id == "federated_cifar10_resnet18":
        from .workloads.federated import build_federated_workload

        return _invoke_workload_builder(build_federated_workload, config, recorder_factory)
    if protocol_id in {
        "twomoons_vqc252",
        "synthetic_binary_vqc120",
        "quantum_vqc_vine_252",
    }:
        from .workloads.quantum import build_quantum_workload

        return _invoke_workload_builder(build_quantum_workload, config, recorder_factory)
    if protocol_id in {
        "synthetic_gradient_variance",
        "synthetic_gradient_quadratic",
        "synthetic_gradient_toeplitz",
        "synthetic_heavy_tail_copula",
    }:
        from .workloads.synthetic import (
            build_generated_gradient_workload,
            build_student_t_copula_diagnostic_workload,
        )

        builder = (
            build_student_t_copula_diagnostic_workload
            if protocol_id == "synthetic_heavy_tail_copula"
            and config.training.loss == "direct_generated_update"
            else build_generated_gradient_workload
        )

        workload = _invoke_workload_builder(
            builder,
            config,
            recorder_factory,
        )
        workload._generated_dense_builder = _GENERATED_DENSE_BUILDER
        return workload
    if protocol_id == "vine_d8_synthetic":
        from .workloads.synthetic import build_vine_d8_workload

        return _invoke_workload_builder(build_vine_d8_workload, config, recorder_factory)
    raise ConfigError(
        f"unsupported executable workload: {(config.use_case.name, protocol_id)!r}"
    )


def _run_heldout_gradient_diagnostic(
    *,
    config: Any,
    result_dir: Path,
    metadata: DiagnosticTerminalMetadata,
    snapshot_path: Path,
    index_path: Path,
    index_sha256: str,
    include_bindings: bool,
) -> None:
    """Implement the run heldout gradient diagnostic operation for the supplied inputs."""
    from .workloads.mnist import evaluate_heldout_linear_mnist

    started = time.perf_counter()
    result = evaluate_heldout_linear_mnist(config, snapshot_path.as_posix(), index_path.as_posix(), index_sha256)
    _require_finite_diagnostic_document(result, "held-out diagnostic result")
    summary = dict(result["summary"])
    summary["diagnostic_elapsed_seconds"] = time.perf_counter() - started
    write_json_atomic(result_dir / "diagnostic_draw_plan.json", result["draw_plan"])
    write_json_atomic(result_dir / "heldout_active_set.json", result["active_set"])
    truth_rows = result["truth_rows"]
    truth_payload = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in truth_rows
    )
    metrics_rows = [
        {
            "metric_row_id": row["truth_row_id"],
            "result_kind": "heldout_gradient_diagnostic",
            "snapshot_epoch": summary["snapshot_epoch"],
            "estimator": summary["estimator"],
            "truth_digest": row["truth_digest"],
            "prediction_digest": row["prediction_digest"],
            "sse": row["sse"],
            "sst": row["sst"],
        }
        for row in truth_rows
    ]
    metrics_rows.append(
        {
            "metric_row_id": len(truth_rows),
            "result_kind": "heldout_gradient_diagnostic",
            **summary,
        }
    )
    metrics_payload = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in metrics_rows
    )
    write_atomic(result_dir / "diagnostic_truth.jsonl", truth_payload.encode("utf-8"))
    write_atomic(result_dir / "metrics.jsonl", metrics_payload.encode("utf-8"))
    write_json_atomic(result_dir / "diagnostic_summary.json", summary)
    required = diagnostic_required_artifacts(
        extra=(
            "diagnostic_draw_plan.json",
            "diagnostic_truth.jsonl",
            "heldout_active_set.json",
            INPUT_BINDINGS_FILENAME,
        )
        if include_bindings
        else ("diagnostic_draw_plan.json", "diagnostic_truth.jsonl", "heldout_active_set.json"),
    )
    finalize_diagnostic_completed_result(
        result_dir,
        metadata=metadata,
        required_artifacts=required,
    )


def _training_batches(train_loader: Any, config: Any) -> Any:
    """Yield the configured epoch prefix without starting another epoch."""
    from .workloads import planned_steps

    def epoch_batches() -> Any:
        """Return the epoch batches result for the supplied inputs."""
        remaining = planned_steps(config, train_loader)
        for _ in range(int(config.training.epochs)):
            for batch in train_loader:
                yield batch
                remaining -= 1
                if remaining == 0:
                    return

    return epoch_batches()


def _confirmed_snapshot_prefix_or_none(
    result_dir: Path,
    interruption: BaseException,
) -> int | None:
    """Read the last immutable confirmed prefix available after parent interruption."""

    try:
        durable = load_ordinary_status(result_dir)
        if durable.state == "running" and durable.completed_global_step >= 0:
            return durable.completed_global_step
    except ExistingResultError:
        pass
    index_path = result_dir / "snapshots" / "index.json"
    if not _path_is_file(index_path):
        return None
    try:
        with open(_os_path(index_path), encoding="utf-8") as stream:
            document = json.load(stream)
        if not isinstance(document, Mapping):
            raise ValueError("snapshot index must be an object")
        snapshots = document.get("snapshots")
        if not isinstance(snapshots, list):
            raise ValueError("snapshot index must contain a snapshots list")
        prefixes: list[int] = []
        for entry in snapshots:
            if not isinstance(entry, Mapping):
                raise ValueError("snapshot index entries must be objects")
            value = entry.get("completed_global_step", entry.get("step"))
            if type(value) is not int or value < 0:
                raise ValueError("snapshot index prefix must be a non-negative integer")
            prefixes.append(value)
        return max(prefixes, default=None)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        interruption.add_note(f"could not read confirmed snapshot prefix: {error}")
        return None


def _is_heldout_gradient(config: Any) -> bool:
    """Return whether heldout gradient holds."""
    diagnostic = getattr(config, "diagnostic", None)
    return diagnostic is not None and diagnostic.kind == "heldout_gradient"


def _diagnostic_terminal_metadata(
    config: Any,
    result_dir: Path,
    status: Any,
    bindings: Mapping[str, Mapping[str, str]],
) -> DiagnosticTerminalMetadata:
    """Implement the diagnostic terminal metadata operation for the supplied inputs."""
    identity = collect_ordinary_execution_identity(
        repo_root=REPO_ROOT,
        config=config.raw,
    )
    provenance = {
        "format_version": "cat_diagnostic_provenance_v1p8",
        "source_config": config.source_config.as_posix(),
        "source_toml_sha256": sha256_file(REPO_ROOT / config.source_config),
        "resolved_toml_sha256": sha256_file(result_dir / "resolved.toml"),
        "result_path": result_dir.relative_to(REPO_ROOT).as_posix(),
        "result_kind": "heldout_gradient_diagnostic",
        "seed": config.experiment.seed,
        "device": config.experiment.device,
        "execution_identity": identity,
        "worker_argv": list(sys.argv),
        "process_id": os.getpid(),
        "process_start_unix_ns": time.time_ns(),
        "python": {"version": sys.version, "executable": sys.executable},
        "artifact_bindings": bindings,
    }
    return DiagnosticTerminalMetadata(
        status=status,
        seed=config.experiment.seed,
        device=config.experiment.device,
        provenance=provenance,
    )


_VISION_DATASET_NAMES = {
    "MNIST": "mnist",
    "FashionMNIST": "fashion_mnist",
    "CIFAR10": "cifar10",
}


def _verify_ordinary_vision_loaded_identity(result: Path, config: Any, execution_identity: Mapping[str, Any]) -> None:
    """Recheck the prepared files against the completed loader's identity."""

    dataset_name = getattr(getattr(config, "data", None), "dataset", None)
    if dataset_name not in {"MNIST", "FashionMNIST", "CIFAR10"}:
        return
    try:
        manifest_digest = execution_identity.get("prepared_data_manifest_sha256")
        if not isinstance(manifest_digest, str) or len(manifest_digest) != 64:
            raise ValueError("missing execution manifest digest")
        if dataset_name == "CIFAR10":
            from .workloads.cifar10 import verify_cifar_raw_data
            actual = verify_cifar_raw_data(config, manifest_sha256=manifest_digest)
        else:
            from .workloads.mnist import verify_vision_raw_data
            actual = verify_vision_raw_data(config, dataset_name, manifest_sha256=manifest_digest)
        with open(_os_path(result / "provenance.json"), "rb") as stream:
            provenance = json.load(stream)
        if not isinstance(provenance, Mapping) or provenance.get("vision_raw_data_identity") != actual:
            raise ValueError("loaded-data identity mismatch")
    except (OSError, ValueError, TypeError, KeyError, CATConfigurationError) as exc:
        raise ExistingResultError(f"{result}: ordinary vision loaded-data identity is invalid") from exc


def _ordinary_vision_data_provenance(config: Any) -> Mapping[str, Any]:
    """Read prepared-data digests and the installed torchvision version."""

    data = getattr(config, "data", None)
    if data is None:
        return {}
    dataset = data.dataset
    manifest_dataset = _VISION_DATASET_NAMES.get(dataset)
    if manifest_dataset is None:
        return {}
    manifest_value = data.prepared_manifest
    if not isinstance(manifest_value, str):
        raise ConfigError("ordinary vision data.prepared_manifest is required")
    manifest_path = Path(manifest_value)
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path
    try:
        with open(_os_path(manifest_path), encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError("ordinary vision prepared-data manifest is unreadable") from exc
    entries = manifest.get("datasets") if isinstance(manifest, Mapping) else None
    if not isinstance(entries, list):
        raise ConfigError("ordinary vision prepared-data manifest datasets are invalid")
    entry = next(
        (
            candidate
            for candidate in entries or ()
            if isinstance(candidate, Mapping) and candidate.get("name") == manifest_dataset
        ),
        None,
    )
    relative_paths = entry.get("relative_paths") if isinstance(entry, Mapping) else None
    if not isinstance(relative_paths, list) or not relative_paths:
        raise ConfigError("ordinary vision prepared-data manifest lacks its provenance path")
    provenance_relative_path = relative_paths[-1]
    if not isinstance(provenance_relative_path, str):
        raise ConfigError("ordinary vision prepared-data provenance path is invalid")
    if dataset == "CIFAR10":
        raw_paths = {*(f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)),
                     "cifar-10-batches-py/test_batch", "cifar-10-batches-py/batches.meta"}
    else:
        raw_paths = {f"{dataset}/raw/{name}" for name in
                     ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
                      "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}
    expected_provenance_path = f"{dataset}/provenance.json"
    if (provenance_relative_path != expected_provenance_path
            or len(relative_paths) != len(raw_paths) + 1
            or not all(isinstance(path, str) for path in relative_paths)
            or set(relative_paths) != raw_paths | {expected_provenance_path}):
        raise ConfigError("ordinary vision prepared-data manifest paths are invalid")
    data_root = Path(data.root) if dataset != "CIFAR10" else manifest_path.parent
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    provenance_path = data_root / provenance_relative_path
    try:
        with open(_os_path(provenance_path), encoding="utf-8") as stream:
            prepared = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError("ordinary vision prepared-data provenance is unreadable") from exc
    if not isinstance(prepared, Mapping):
        raise ConfigError("ordinary vision prepared-data provenance is invalid")
    manifest_hashes = entry.get("sha256")
    if (not isinstance(manifest_hashes, Mapping)
            or set(manifest_hashes) != raw_paths | {expected_provenance_path}
            or any(not isinstance(value, str) or len(value) != 64
                   or any(char not in "0123456789abcdef" for char in value)
                   for value in manifest_hashes.values())):
        raise ConfigError("ordinary vision prepared-data manifest digests are invalid")
    torchvision_version = prepared.get("torchvision_version")
    downloaded_file_digests = prepared.get("downloaded_file_digests")
    if not isinstance(torchvision_version, str) or not torchvision_version:
        raise ConfigError("ordinary vision provenance lacks torchvision_version")
    if (prepared.get("dataset") != manifest_dataset or not isinstance(downloaded_file_digests, Mapping)
            or set(downloaded_file_digests) != raw_paths
            or any(not isinstance(value, str) or len(value) != 64
                   or any(char not in "0123456789abcdef" for char in value)
                   or value != manifest_hashes[path]
                   for path, value in downloaded_file_digests.items())):
        raise ConfigError("ordinary vision prepared-data digests or dataset identity are invalid")
    try:
        installed_version = importlib.metadata.version("torchvision")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ConfigError("ordinary vision requires an installed torchvision version") from exc
    if not isinstance(installed_version, str) or not installed_version.strip():
        raise ConfigError("ordinary vision requires a non-empty installed torchvision version")
    return {
        "downloaded_file_digests": dict(downloaded_file_digests),
        "torchvision_version": installed_version,
    }


def _ordinary_terminal_metadata(
    config: Any,
    result_dir: Path,
    status: Any,
    bindings: Mapping[str, Mapping[str, str]],
) -> OrdinaryTerminalMetadata:
    """Build provenance for one v1.8 ordinary training trajectory."""

    identity = collect_ordinary_execution_identity(
        repo_root=REPO_ROOT,
        config=config.raw,
    )
    provenance = {
        "format_version": "cat_provenance_v1p8",
        "source_config": config.source_config.as_posix(),
        "source_toml_sha256": sha256_file(REPO_ROOT / config.source_config),
        "resolved_toml_sha256": sha256_file(result_dir / "resolved.toml"),
        "result_path": result_dir.relative_to(REPO_ROOT).as_posix(),
        "trajectory_kind": "ordinary_training",
        "seed": config.experiment.seed,
        "device": config.experiment.device,
        "execution_identity": identity,
        "worker_argv": list(sys.argv),
        "process_id": os.getpid(),
        "process_start_unix_ns": time.time_ns(),
        "python": {"version": sys.version, "executable": sys.executable},
        "artifact_bindings": bindings,
        **_ordinary_vision_data_provenance(config),
    }
    return OrdinaryTerminalMetadata(
        status=status,
        seed=config.experiment.seed,
        device=config.experiment.device,
        provenance=provenance,
    )


def _ordinary_rng_record(config: Any, workload: Any) -> Mapping[str, Any]:
    """Return ordinary provenance for private RNG stream derivation.

    Args:
        config: Resolved ordinary config with experiment seed data.
        workload: Built workload that may expose used RNG child streams.

    Returns:
        A JSON-ready record of the seed ABI, root seed, seed flags, and declared
        NumPy child stream seeds.

    Assumptions:
        Workload metadata names only RNG domains that the workload can use.

    Operations:
        Convert declared child stream domains and counters into exact CAT seeds.

    Use case:
        Ordinary result provenance records reproducibility evidence.
    """

    experiment_seed = int(config.experiment.seed)
    metadata = getattr(workload, "metadata", {}) or {}
    rng_metadata = metadata.get("rng", {}) if isinstance(metadata, Mapping) else {}
    declared_streams = (
        rng_metadata.get("child_streams", ())
        if isinstance(rng_metadata, Mapping)
        else ()
    )
    declared_domains = (
        rng_metadata.get("child_stream_domains", ())
        if isinstance(rng_metadata, Mapping)
        else ()
    )
    stream_evidence: dict[str, list[Mapping[str, Any]]] = {}
    for stream in declared_streams:
        if not isinstance(stream, Mapping):
            raise ConfigError("workload RNG metadata entries must be tables")
        domain = str(stream.get("domain", ""))
        counters = tuple(int(value) for value in stream.get("counters", ()))
        if not domain:
            raise ConfigError("workload RNG metadata requires non-empty domain")
        stream_evidence.setdefault(domain, []).append(
            {
                "domain": domain,
                "counters": list(counters),
                "derived_seed": derive_seed(experiment_seed, domain, *counters),
            }
        )
    child_stream_domains = list(dict.fromkeys(
        [str(domain) for domain in declared_domains] + list(stream_evidence)
    ))
    plans = rng_metadata.get("child_stream_draw_plans") if isinstance(rng_metadata, Mapping) else None
    if plans is not None:
        if not isinstance(plans, Mapping) or set(plans) != set(child_stream_domains):
            raise ConfigError("workload RNG draw plans must match the declared domains")
        if any(not isinstance(plan, Mapping) or plan.get("status") != "planned"
               or plan.get("root_seed") != experiment_seed or plan.get("domain") != domain
               for domain, plan in plans.items()):
            raise ConfigError("workload RNG draw plans must describe the planned child domains")
        digests = {domain: _json_digest(plans[domain]) for domain in child_stream_domains}
    else:
        digests = _child_stream_state_digests(experiment_seed, child_stream_domains, stream_evidence)
    record = {
        "experiment_seed": experiment_seed,
        "python_seeded": True,
        "numpy_seeded": True,
        "torch_seeded": True,
        "cuda_seeded": True,
        "derivation_id": "CAT_SEED",
        "child_stream_domains": child_stream_domains,
        "child_stream_state_digests": digests,
    }
    if plans is not None:
        record["child_stream_draw_plans"] = dict(plans)
    return record


def _child_stream_state_digests(
    experiment_seed: int,
    child_stream_domains: Sequence[str],
    stream_evidence: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, str]:
    """Return stable replay digests for private child RNG streams.

    Inputs:
        `experiment_seed` is the ordinary run seed.
        `child_stream_domains` is the ordered domain list reported in provenance.
        `stream_evidence` maps each domain to draw-plan records.

    Outputs:
        Mapping from each domain to one lowercase SHA-256 hex digest.

    Assumptions:
        Domain-only metadata means the workload uses a deterministic draw plan.

    Operations:
        Hash a JSON-ready seed ABI payload for each child domain.

    Use case:
        Ordinary provenance proves private stream identity without raw state dumps.
    """

    digests: dict[str, str] = {}
    for domain in child_stream_domains:
        evidence = list(stream_evidence.get(domain, ()))
        payload = {
            "experiment_seed": int(experiment_seed),
            "derivation_id": "CAT_SEED",
            "bit_generator": "PCG64",
            "domain": str(domain),
            "streams": evidence,
        }
        if not evidence:
            payload["draw_plan"] = "domain_deterministic"
            payload["derived_seed"] = derive_seed(experiment_seed, str(domain))
        digests[str(domain)] = _json_digest(payload)
    return digests


def _data_order_identity(config: Any, workload: Any) -> Mapping[str, Any]:
    """Implement the data order identity operation for the supplied inputs."""
    from .training import _planned_optimizer_steps

    return {
        "seed": config.experiment.seed,
        "planned_optimizer_steps": _planned_optimizer_steps(config, workload),
        "train_loader_type": type(getattr(workload, "train_loader", None)).__qualname__,
    }


def _warmup_steps(config: Any) -> int:
    """Implement the warmup steps operation for the supplied inputs."""
    cat_config = getattr(config, "cat", None)
    if cat_config is not None:
        return int(getattr(cat_config, "warmup_steps", 0))
    return 0


def _json_digest(value: Any) -> str:
    """Implement the json digest operation for the supplied inputs."""
    payload = json.dumps(
        _jsonable_digest_value(value),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _jsonable_digest_value(value: Any) -> Any:
    """Implement the jsonable digest value operation for the supplied inputs."""
    try:
        return _strict_identity_value(value)
    except ExistingResultError as exc:
        raise ConfigError(str(exc)) from exc


def _finalize_worker_failure(
    result_dir: Path,
    *,
    status: Any,
    exception: BaseException,
    completed_global_step: int | None = None,
    execution_report: Mapping[str, Any] | None = None,
) -> None:
    """Implement the finalize worker failure operation for the supplied inputs."""
    detail = str(exception).lower()
    if "validation" in detail:
        stage = "evaluation"
    elif "cuda" in detail or "compiler" in detail or "toolkit" in detail:
        stage = "setup"
    elif "manifest" in detail or "data" in detail or "snapshot" in detail:
        stage = "data"
    elif "model" in detail:
        stage = "model"
    else:
        stage = "training"
    if isinstance(status, OrdinaryResultStatus):
        finalize_ordinary_failed_result(
            result_dir,
            status=status,
            exception=exception,
            failure_stage=stage,  # type: ignore[arg-type]
            completed_global_step=completed_global_step,
            execution_report=execution_report,
        )
    else:
        finalize_diagnostic_failed_result(
            result_dir,
            status=status,
            exception=exception,
            failure_stage=stage,  # type: ignore[arg-type]
        )


if __name__ == "__main__":
    raise SystemExit(main())
