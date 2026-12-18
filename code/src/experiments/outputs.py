"""Notebook-owned evidence paths, atomic writes, compact status, and strict reuse.

# TODO:
    - We have `v1`, `vX` naming here. This needs fixing. 
    - Outputs vs paper_outputs. Do we need both? Is one badly named?
    - 
"""


# TODO: Whole file needs checks for:
#      - docstrings
#      - english spelling
#      - code style 
#      - software BS.


from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import os
import subprocess
import struct
import time
import tomllib
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable, Literal, Mapping, NoReturn, Sequence
import torch
from uuid import uuid4

from .errors import ConfigError, DataError, EvidenceIntegrityError

ResultState = Literal["running", "completed", "failed", "interrupted"]
FailureStage = Literal[
    "setup",
    "data",
    "model",
    "training",
    "evaluation",
    "profiler",
    "output",
]
OrdinaryTrajectoryKind = Literal["ordinary_training"]
DiagnosticResultKind = Literal["heldout_gradient_diagnostic"]
STATUS_FILENAME = "status.json"
PROVENANCE_FILENAME = "provenance.json"
ARTIFACT_HASHES_FILENAME = "artifact_hashes.json"
ORDINARY_GPU_ENV_SHA256_PATHS: tuple[str, ...] = ()


class ExistingResultError(ValueError, RuntimeError):
    """An existing result must be inspected by a human before execution."""


class _JsonlRows:
    """Read structured JSONL rows repeatedly without retaining the whole file."""

    def __init__(self, path: Path, *, parse_constant: Callable[[str], NoReturn]) -> None:
        self._path = path
        self._parse_constant = parse_constant
        self._length: int | None = None

    def __iter__(self) -> Iterable[dict[str, Any]]:
        with open(_os_path(self._path), encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line, parse_constant=self._parse_constant)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object per line")
                yield row

    def __len__(self) -> int:
        if self._length is None:
            with open(_os_path(self._path), encoding="utf-8") as stream:
                count = 0
                for line in stream:
                    row = json.loads(line, parse_constant=self._parse_constant)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object per line")
                    count += 1
                self._length = count
        return self._length

    def validate(self) -> None:
        """Validate every row without retaining the JSONL document."""

        for _ in self:
            pass

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return list(self)[index]
        if not isinstance(index, int):
            raise TypeError("JSONL row indices must be integers or slices")
        for position, row in enumerate(self):
            if position == index:
                return row
        raise IndexError(index)


@dataclass(frozen=True, slots=True)
class OrdinaryResultStatus:
    """Execution-only status for one ordinary training trajectory."""

    format: str
    state: ResultState
    completed_global_step: int
    failure_stage: FailureStage | None
    failed_section: str | None
    exception_type: str | None
    exception_message: str | None
    completed_round: int | None = None
    client_local_prefix: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        """Validate status records at construction as well as publication."""

        _validate_ordinary_status_payload(_ordinary_status_json(self), strict_federated=False)


@dataclass(frozen=True, slots=True)
class DiagnosticResultStatus:
    """Compact status for one direct held-out diagnostic result."""

    format: str
    state: ResultState
    completed_global_step: int
    failure_stage: FailureStage | None
    failed_section: str | None
    exception_type: str | None
    exception_message: str | None

    def __post_init__(self) -> None:
        """Validate diagnostic status records at construction."""

        _validate_diagnostic_status_payload(_diagnostic_status_json(self))


@dataclass(frozen=True, slots=True)
class ArtifactHash:
    """Byte length and SHA-256 for one explicit relative artifact path."""

    path: str
    byte_length: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SnapshotEntry:
    """One immutable, non-resumable scientific snapshot index row."""

    name: str
    step: int
    epoch: int | str
    producer_result: str
    producer_config: str
    producer_resolved_toml_sha256: str
    path: str
    byte_length: int
    sha256: str
    model_state_sha256: str
    estimator_state_sha256: str | None
    evaluation_role: str
    snapshot_epoch: int | None = None
    completed_optimizer_steps: int | None = None

    def __post_init__(self) -> None:
        """Validate immutable snapshot identity fields before publication."""

        if type(self.name) is not str or not self.name or Path(self.name).name != self.name:
            raise ValueError("snapshot name must be one path component")
        if type(self.step) is not int or self.step < 0:
            raise ValueError("snapshot step must be a non-negative integer")
        for field in ("snapshot_epoch", "completed_optimizer_steps"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field} must be a non-negative integer when present")
        if type(self.epoch) not in {int, str}:
            raise ValueError("snapshot epoch must be an integer or string")
        for field in ("producer_result", "producer_config", "evaluation_role"):
            if type(getattr(self, field)) is not str or not getattr(self, field):
                raise ValueError(f"snapshot {field} must be a non-empty string")
        if type(self.path) is not str:
            raise ValueError("snapshot path must be a string")
        relative = PurePosixPath(self.path)
        if (
            type(self.path) is not str
            or not self.path
            or relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts[:1] == ("snapshots",)
        ):
            raise ValueError("snapshot path must be contained under snapshots")
        if type(self.byte_length) is not int or self.byte_length < 0:
            raise ValueError("snapshot byte_length must be a non-negative integer")
        for field in ("producer_resolved_toml_sha256", "sha256", "model_state_sha256"):
            digest = getattr(self, field)
            if type(digest) is not str or len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"snapshot {field} must be a lowercase SHA-256 digest")
        if self.estimator_state_sha256 is not None and (
            type(self.estimator_state_sha256) is not str
            or len(self.estimator_state_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.estimator_state_sha256)
        ):
            raise ValueError("snapshot estimator_state_sha256 must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class OrdinaryTerminalMetadata:
    """Common metadata needed to finalize one ordinary training trajectory.

    Inputs are the strict v1.8 ordinary status, seed, CUDA device name, and
    provenance dictionary. The caller supplies factual product validity when
    the result is closed.
    """

    status: OrdinaryResultStatus
    seed: int | None
    device: str
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Copy provenance so later caller mutation cannot alter publication facts."""

        object.__setattr__(self, "provenance", deepcopy(dict(self.provenance)))


@dataclass(frozen=True, slots=True)
class DiagnosticTerminalMetadata:
    """Metadata needed to finalize one direct held-out diagnostic."""

    status: DiagnosticResultStatus
    seed: int | None
    device: str
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Copy provenance so later caller mutation cannot alter publication facts."""

        object.__setattr__(self, "provenance", deepcopy(dict(self.provenance)))


def sha256_bytes(payload: bytes) -> str:
    """Return the lowercase SHA-256 digest of exact bytes."""

    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading it all into memory."""

    digest = hashlib.sha256()
    with open(_os_path(Path(path)), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_notebook_output_root(path: str | Path, *, repo_root: str | Path | None = None) -> Path:
    """Require a repository-relative root owned by a real notebook."""

    root = Path.cwd().resolve() if repo_root is None else Path(repo_root).resolve()
    raw = Path(path)
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("notebook_output_root must be inside the repository") from exc
    if len(relative.parts) < 3 or relative.parts[:2] != ("outputs", "notebooks"):
        raise ValueError(
            "notebook_output_root must be outputs/notebooks/<notebook-relative-path>"
        )
    owner = Path(*relative.parts[2:])
    if owner.name.endswith(".ipynb"):
        raise ValueError("notebook_output_root must omit the .ipynb notebook suffix")
    notebook = root / "notebooks" / Path(*owner.parent.parts) / f"{owner.name}.ipynb"
    if not notebook.is_file():
        raise ValueError(
            "notebook_output_root must map to an existing notebook under notebooks/"
        )
    return relative

def result_path(
    notebook_output_root: str | Path,
    *,
    source_config: str | Path,
    resolved_toml_sha256: str,
) -> Path:
    """Build the digest-addressed result path beneath its owning notebook root."""

    source = Path(source_config)
    if source.suffix != ".toml" or source.is_absolute() or ".." in source.parts:
        raise ValueError("source_config must be a repository-relative .toml path")
    if len(resolved_toml_sha256) != 64 or any(c not in "0123456789abcdef" for c in resolved_toml_sha256):
        raise ValueError("resolved_toml_sha256 must be 64 lowercase hexadecimal characters")
    return Path(notebook_output_root) / f"{source.stem}__{resolved_toml_sha256[:16]}"


def reserve_result_directory(path: str | Path) -> Path:
    """Atomically reserve one new result directory; never replace an existing one."""

    destination = Path(path)
    try:
        os.makedirs(_os_path(destination), exist_ok=False)
    except FileExistsError as exc:
        raise ExistingResultError(
            f"Existing result requires human review: {destination.as_posix()}"
        ) from exc
    _fsync_directory(destination.parent)
    return destination


def _temporary_path(destination: Path) -> Path:
    """Implement the temporary path operation for the supplied inputs."""
    return destination.with_name(f".tmp-{uuid4().hex[:12]}")


def _fsync_directory(directory: Path) -> None:
    """Implement the fsync directory operation for the supplied inputs."""
    if os.name == "nt":
        # Windows does not permit opening a directory as an fsync handle.
        # File contents are flushed before replacement and os.replace is atomic.
        return
    try:
        fd = os.open(_os_path(directory), os.O_RDONLY)
    except OSError:
        raise
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _os_path(path: Path) -> str:
    """Return an OS path string that preserves long Windows paths."""

    text = str(path.resolve(strict=False))
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


def _normal_path_text(path: str) -> str:
    """Return a normal path string from an extended Windows path string."""

    if os.name != "nt":
        return path
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def _path_is_file(path: Path) -> bool:
    """Return true when path is a file, including long Windows paths."""

    return os.path.isfile(_os_path(path))


def _path_is_dir(path: Path) -> bool:
    """Return true when path is a directory, including long Windows paths."""

    return os.path.isdir(_os_path(path))


def os_path(path: Path) -> str:
    """Return the platform path used by diagnostic output owners."""

    return _os_path(path)


def path_is_file(path: Path) -> bool:
    """Return whether a diagnostic output path is a file."""

    return _path_is_file(path)


def path_is_dir(path: Path) -> bool:
    """Return whether a diagnostic output path is a directory."""

    return _path_is_dir(path)


def _raise_walk_error(error: OSError) -> None:
    """Stop when an artifact directory cannot be enumerated."""

    raise error


def write_atomic(path: str | Path, payload: bytes) -> Path:
    """Write bytes through a unique same-directory file and atomically replace."""

    destination = Path(path)
    os.makedirs(_os_path(destination.parent), exist_ok=True)
    temporary = _temporary_path(destination)
    primary_error: BaseException | None = None
    try:
        with open(_os_path(temporary), "xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(3):
            try:
                os.replace(_os_path(temporary), _os_path(destination))
                break
            except OSError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) != 5 or attempt == 2:
                    raise
                time.sleep((0.01, 0.05)[attempt])
        _fsync_directory(destination.parent)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        try:
            os.unlink(_os_path(temporary))
        except FileNotFoundError:
            pass
        except OSError as exc:
            if primary_error is None:
                raise
            primary_error.add_note(f"Temporary file cleanup failed: {exc!r}")
    return destination


def write_json_atomic(path: str | Path, value: Any) -> Path:
    """Write stable UTF-8 JSON atomically.
    # TODO: Note a useful name. What is an `atomic json`, what does that even mean? What is the purpose of this function? What is it used for?
    """

    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    return write_atomic(path, payload)


def read_json_strict(path: str | Path) -> Any:
    """Read JSON while rejecting non-standard numeric constants."""

    def reject_constant(token: str) -> NoReturn:
        """Return the reject constant result for the supplied inputs."""
        raise ValueError(f"non-finite JSON constant is not permitted: {token}")

    with open(_os_path(Path(path)), encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_constant)


def read_snapshot_index(
    result_dir: str | Path,
    *,
    verify_files: bool = True,
) -> Mapping[str, Any]:
    """Read and validate one contained scientific snapshot index."""

    root = Path(result_dir)
    payload = read_json_strict(root / "snapshots" / "index.json")
    if not isinstance(payload, Mapping) or payload.get("format") != "cat_snapshot_index":
        raise ExistingResultError("snapshot index has an invalid format")
    rows = payload.get("snapshots")
    if not isinstance(rows, list):
        raise ExistingResultError("snapshot index lacks snapshot rows")
    seen_paths: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ExistingResultError("snapshot index row is not an object")
        required = {
            "name", "step", "epoch", "producer_result", "producer_config",
            "producer_resolved_toml_sha256", "path", "byte_length", "sha256",
            "model_state_sha256", "estimator_state_sha256", "evaluation_role",
        }
        if not required.issubset(row):
            raise ExistingResultError("snapshot index row has invalid fields (invalid schema)")
        relative = row["path"]
        digest = row["sha256"]
        if type(relative) is not str or not relative:
            raise ExistingResultError("snapshot index path is invalid")
        posix = PurePosixPath(relative)
        if posix.is_absolute() or ".." in posix.parts or posix.parts[:1] != ("snapshots",):
            raise ExistingResultError("snapshot index path escapes snapshots")
        if relative in seen_paths:
            raise ExistingResultError("snapshot index contains duplicate paths")
        seen_paths.add(relative)
        if type(digest) is not str or len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ExistingResultError("snapshot index digest is invalid")
        try:
            SnapshotEntry(**{key: row[key] for key in required})
        except (TypeError, ValueError) as exc:
            message = "snapshot index path is invalid" if "path" in str(exc) else "snapshot index row has invalid fields"
            raise ExistingResultError(message) from exc
        if verify_files:
            path = root / Path(*posix.parts)
            if (
                not _path_is_file(path)
                or type(row["byte_length"]) is not int
                or row["byte_length"] != path.stat().st_size
                or sha256_file(path) != digest
            ):
                raise ExistingResultError(f"snapshot index digest mismatch: {relative}")
    return payload


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    """Append one compact JSON row and flush it to stable storage."""

    destination = Path(path)
    os.makedirs(_os_path(destination.parent), exist_ok=True)
    payload = json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    with open(_os_path(destination), "ab") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def ordinary_required_artifacts(
    *,
    snapshots: bool = False,
    language_activity: bool = False,
    shots: bool = False,
    embedding_bytes: bool = False,
    federated_bytes: bool = False,
) -> tuple[str, ...]:
    """Return the v1.8 ordinary result root contract.

    Inputs are explicit optional root flags from SPEC 10.7. The output is a
    duplicate-free tuple of result-root paths. The helper has no measurement
    product input and does not name old product directories.

    # TODO: Useless docstring, incorrect format, useless name too.
    """

    for name, value in (
        ("snapshots", snapshots),
        ("language_activity", language_activity),
        ("shots", shots),
        ("embedding_bytes", embedding_bytes),
        ("federated_bytes", federated_bytes),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} must be a bool")

    # TODO: Indent correctly
    artifacts = [
        "resolved.toml",
        STATUS_FILENAME,
        PROVENANCE_FILENAME,
        "summary.json",
        "steps.jsonl",
        "metrics.jsonl",
    ]
    if snapshots:
        artifacts.extend(["snapshots/", "snapshots/index.json"])
    if language_activity:
        artifacts.extend(["language_activity/", "language_activity/step_activity.jsonl", "language_activity/summary.json"])
    if shots:
        artifacts.append("shots/")
    if embedding_bytes:
        artifacts.extend(["embedding_bytes/", "embedding_bytes/summary.json"])
    if federated_bytes:
        artifacts.extend(["federated_bytes/", "federated_bytes/summary.json"])
    return tuple(dict.fromkeys(artifacts))


def initial_ordinary_status(
) -> OrdinaryResultStatus:
    """Construct the running ``cat_status`` ordinary status."""

    return OrdinaryResultStatus(
        format="cat_status",
        state="running",
        completed_global_step=-1,
        failure_stage=None,
        failed_section=None,
        exception_type=None,
        exception_message=None,
    )


def _ordinary_status_json(status: OrdinaryResultStatus) -> dict[str, Any]:
    """Convert ordinary status to the JSON shape used on disk."""

    payload = asdict(status)
    if status.completed_round is None and status.client_local_prefix is None:
        del payload["completed_round"]
        del payload["client_local_prefix"]
    return payload


def write_ordinary_status(result_dir: str | Path, status: OrdinaryResultStatus) -> Path:
    """Write one strict v1.8 ordinary status document atomically.
    """

    _validate_ordinary_status_payload(_ordinary_status_json(status))
    return write_json_atomic(Path(result_dir) / STATUS_FILENAME, _ordinary_status_json(status))


def _require_completed_global_step(value: int, *, name: str = "completed_global_step") -> int:
    """Validate one persisted completed-step identity without coercion."""

    if type(value) is not int or value < -1:
        raise ValueError(f"{name} must be an integer >= -1")
    return value


def _finalize_ordinary_status(
    result_dir: str | Path,
    status: OrdinaryResultStatus,
    *,
    state: ResultState,
    completed_global_step: int | None = None,
    failure_stage: FailureStage | None = None,
    failed_section: str | None = None,
    exception: BaseException | None = None,
) -> OrdinaryResultStatus:
    """Atomically write the terminal ordinary status after all other files.

        The output is the execution-only status persisted to ``status.json``.
    """

    if state == "running":
        raise ValueError("final status cannot remain running")
    if state == "completed" and failure_stage is not None:
        raise ValueError("completed status cannot have a failure_stage")
    if failed_section is not None and failure_stage != "training":
        raise ValueError("failed_section is valid only for a training failure")
    final = replace(
        status,
        state=state,
        completed_global_step=(
            status.completed_global_step
            if completed_global_step is None
            else _require_completed_global_step(completed_global_step)
        ),
        failure_stage=failure_stage,
        failed_section=failed_section,
        exception_type=type(exception).__name__ if exception is not None else None,
        exception_message=str(exception) if exception is not None else None,
    )
    write_ordinary_status(result_dir, final)
    return final


def _load_status_payload(result_dir: str | Path) -> Any:
    """Read one status document, retaining missing-file and parse errors."""

    path = Path(result_dir) / STATUS_FILENAME
    try:
        with open(_os_path(path), encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError as exc:
        raise ExistingResultError(f"missing required {STATUS_FILENAME}: {path}") from exc


def load_ordinary_status(result_dir: str | Path) -> OrdinaryResultStatus:
    """Load and strictly validate one ordinary status document."""

    payload = _load_status_payload(result_dir)
    _validate_ordinary_status_payload(payload)
    return OrdinaryResultStatus(**payload)


def diagnostic_required_artifacts(
    *,
    extra: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return the direct held-out diagnostic result artifact set."""

    artifacts = [
        "resolved.toml",
        PROVENANCE_FILENAME,
        "metrics.jsonl",
        "diagnostic_summary.json",
        "heldout_active_set.json",
        "diagnostic_draw_plan.json",
        "diagnostic_truth.jsonl",
    ]
    return tuple(dict.fromkeys([*artifacts, *extra]))


def initial_diagnostic_status(
) -> DiagnosticResultStatus:
    """Construct the running direct held-out diagnostic status."""

    return DiagnosticResultStatus(
        format="cat_status",
        state="running",
        completed_global_step=-1,
        failure_stage=None,
        failed_section=None,
        exception_type=None,
        exception_message=None,
    )


def _diagnostic_status_json(status: DiagnosticResultStatus) -> dict[str, Any]:
    """Convert diagnostic status to the JSON shape used on disk."""

    return asdict(status)


def write_diagnostic_status(result_dir: str | Path, status: DiagnosticResultStatus) -> Path:
    """Write one strict direct diagnostic status document atomically."""

    _validate_diagnostic_status_payload(_diagnostic_status_json(status))
    return write_json_atomic(Path(result_dir) / STATUS_FILENAME, _diagnostic_status_json(status))


def load_diagnostic_status(result_dir: str | Path) -> DiagnosticResultStatus:
    """Load and strictly validate one direct diagnostic status document."""

    payload = _load_status_payload(result_dir)
    _validate_diagnostic_status_payload(payload)
    return DiagnosticResultStatus(**payload)


def finalize_diagnostic_status(
    result_dir: str | Path,
    status: DiagnosticResultStatus,
    *,
    state: ResultState,
    completed_global_step: int | None = None,
    failure_stage: FailureStage | None = None,
    failed_section: str | None = None,
    exception: BaseException | None = None,
) -> DiagnosticResultStatus:
    """Atomically write the terminal direct diagnostic status."""

    if state == "running":
        raise ValueError("final status cannot remain running")
    if state == "completed" and failure_stage is not None:
        raise ValueError("completed status cannot have a failure_stage")
    if failed_section is not None and failure_stage != "training":
        raise ValueError("failed_section is valid only for a training failure")
    final = replace(
        status,
        state=state,
        completed_global_step=(
            status.completed_global_step
            if completed_global_step is None
            else _require_completed_global_step(completed_global_step)
        ),
        failure_stage=failure_stage,
        failed_section=failed_section,
        exception_type=type(exception).__name__ if exception is not None else None,
        exception_message=str(exception) if exception is not None else None,
    )
    write_diagnostic_status(result_dir, final)
    return final


def finalize_diagnostic_completed_result(
    result_dir: str | Path,
    *,
    metadata: DiagnosticTerminalMetadata,
    required_artifacts: Sequence[str],
    provenance_updates: Mapping[str, Any] | None = None,
) -> DiagnosticResultStatus:
    """Write provenance, hashes, and terminal direct diagnostic status."""

    root = Path(result_dir)
    provenance = dict(metadata.provenance)
    provenance.update(provenance_updates or {})
    provenance.setdefault("process_end_unix_ns", time.time_ns())
    write_provenance(root, provenance)
    required = tuple(dict.fromkeys([*required_artifacts, PROVENANCE_FILENAME]))
    missing = [path for path in required if not _path_is_file(root / path)]
    artifacts_complete = not missing
    if artifacts_complete:
        write_artifact_hashes(root, required)
        return finalize_diagnostic_status(
            root,
            metadata.status,
            state="completed",
        )
    return finalize_diagnostic_status(
        root,
        metadata.status,
        state="failed",
        failure_stage="output",
        exception=FileNotFoundError(
            "direct diagnostic completion missing required artefact(s): "
            + ", ".join(missing)
        ),
    )


def finalize_diagnostic_failed_result(
    result_dir: str | Path,
    *,
    status: DiagnosticResultStatus,
    exception: BaseException | None,
    failure_stage: FailureStage,
    failed_section: str | None = None,
    interrupted: bool = False,
) -> DiagnosticResultStatus:
    """Write a failed direct diagnostic status for partial evidence."""

    write_json_atomic(
        Path(result_dir) / "diagnostic_summary.json",
        {
            "format_version": "cat_diagnostic_summary_v1p8",
            "result_kind": "heldout_gradient_diagnostic",
            "state": "interrupted" if interrupted else "failed",
            "completed_global_step": status.completed_global_step,
            "failure_stage": failure_stage,
            "failed_section": failed_section,
            "exception_type": type(exception).__name__ if exception is not None else None,
            "exception_message": str(exception) if exception is not None else None,
        },
    )
    return finalize_diagnostic_status(
        result_dir,
        status,
        state="interrupted" if interrupted else "failed",
        failure_stage=failure_stage,
        failed_section=failed_section,
        exception=exception,
    )


def _collect_gpu_runtime_context() -> dict[str, Any]:
    """Collect factual GPU, toolkit, clock and optional load context."""

    context: dict[str, Any] = {
        "sampled_at_utc": datetime.now(timezone.utc).isoformat(),
        "availability": "unavailable",
        "hardware_name": None,
        "gpu_uuid": None,
        "driver_version": None,
        "driver_max_cuda_version": None,
        "local_toolkit_cuda_version": None,
        "clock_graphics_mhz": None,
        "clock_memory_mhz": None,
        "power_draw_watts": None,
        "utilisation_percent": None,
        "load_status": "unavailable",
    }
    try:
        import torch

        context["local_toolkit_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            properties = torch.cuda.get_device_properties(torch.cuda.current_device())
            context["hardware_name"] = str(properties.name)
            gpu_uuid = getattr(properties, "uuid", None)
            context["gpu_uuid"] = None if gpu_uuid is None else str(gpu_uuid)
    except Exception as exc:
        context["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,cuda_version,clocks.current.graphics,"
                "clocks.current.memory,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        context["telemetry_error"] = f"{type(exc).__name__}: {exc}"
        return context
    if completed.returncode != 0 or not completed.stdout.strip():
        context["telemetry_error"] = (completed.stderr or "nvidia-smi returned no telemetry").strip()
        return context
    values = [part.strip() for part in completed.stdout.splitlines()[0].split(",")]
    if len(values) != 8:
        context["telemetry_error"] = "nvidia-smi returned an unexpected telemetry row"
        return context
    names = (
        "hardware_name", "gpu_uuid", "driver_version", "driver_max_cuda_version",
        "clock_graphics_mhz", "clock_memory_mhz", "power_draw_watts", "utilisation_percent",
    )
    for name, value in zip(names, values, strict=True):
        context[name] = value or None
    context["load_status"] = "available"
    context["availability"] = "available"
    return context


def collect_source_identity(*, repo_root: str | Path) -> dict[str, Any]:
    """Collect repository revision and source-tree digests without runtime state."""
    root = Path(repo_root).resolve()
    git_identity_status = "available"
    git_identity_reason: str | None = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True,
            text=True, timeout=5
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "status", "--porcelain=v2", "--untracked-files=no"],
            cwd=root, check=True, capture_output=True, text=True, timeout=5
        ).stdout.encode("utf-8")
        dirty_digest = sha256_bytes(porcelain)
    except subprocess.TimeoutExpired as exc:
        commit = None
        dirty_digest = None
        git_identity_status = "unavailable"
        git_identity_reason = f"git identity collection timed out: {exc}"
    except (OSError, subprocess.SubprocessError) as exc:
        commit = None
        dirty_digest = None
        git_identity_status = "unavailable"
        git_identity_reason = f"git identity collection failed: {exc}"

    identity = {
        "git_commit": commit,
        "git_dirty_state_digest": dirty_digest,
        "python_sources_sha256": _hash_tree(root, ("src/**/*.py", "scripts/*.py")),
        "native_sources_sha256": _hash_tree(
            root,
            ("src/cat/kernels/**/*.cpp", "src/cat/kernels/**/*.cu",
             "src/cat/kernels/**/*.h", "src/cat/kernels/**/*.hpp", "src/cat/kernels/**/*.cuh"),
        ),
    }
    if git_identity_status != "available":
        identity["git_identity_status"] = git_identity_status
        identity["git_identity_reason"] = git_identity_reason
    return identity


def collect_ordinary_execution_identity(
    *,
    repo_root: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect deterministic ordinary code, lock, native, data, and GPU identity.

    Inputs are the repository root and the resolved config mapping. The helper
    has no measurement product input. It does not read legacy product GPU-env
    files.
    """
    root = Path(repo_root).resolve()
    source_identity = collect_source_identity(repo_root=root)
    if source_identity.get("git_identity_status") == "unavailable":
        raise ExistingResultError(
            "complete execution identity is unavailable: "
            f"{source_identity.get('git_identity_reason', 'Git identity is unavailable')}"
        )

    data_manifest: str | None = None
    if config is not None:
        data = config.get("data") if isinstance(config, Mapping) else None
        if isinstance(data, Mapping):
            manifest = data.get("prepared_manifest")
            if isinstance(manifest, str):
                path = root / manifest
                data_manifest = sha256_file(path) if _path_is_file(path) else None

    gpu_context = _collect_gpu_runtime_context()
    gpu_identity = {
        name: gpu_context.get(name)
        for name in (
            "availability",
            "hardware_name",
            "gpu_uuid",
            "driver_version",
            "driver_max_cuda_version",
            "local_toolkit_cuda_version",
        )
    }
    return {
        **source_identity,
        "pyproject_sha256": sha256_file(root / "pyproject.toml") if (root / "pyproject.toml").is_file() else None,
        "uv_lock_sha256": sha256_file(root / "uv.lock") if (root / "uv.lock").is_file() else None,
        **_prepared_native_identity(root),
        "prepared_data_manifest_sha256": data_manifest,
        "gpu_runtime_context": gpu_identity,
    }


def _validate_ordinary_status_payload(
    payload: Mapping[str, Any], *, strict_federated: bool = True
) -> None:
    """Validate the exact execution-only ordinary status schema."""

    expected = set(OrdinaryResultStatus.__dataclass_fields__) - {"completed_round", "client_local_prefix"}
    valid_failure_stages = set(FailureStage.__args__)  # type: ignore[attr-defined]
    valid_failed_sections = {
        "full_backward",
        "mask_after_backward",
        "graph_closed",
        "begin_step",
        "end_step",
    }
    try:
        from cat.recording import CANONICAL_SECTION_IDS

        valid_failed_sections.update(CANONICAL_SECTION_IDS)
    except ImportError as exc:  # pragma: no cover - project package failure is environmental
        raise ExistingResultError(
            "cannot validate status without canonical recording sections"
        ) from exc
    keys = set(payload)
    federated_fields = {"completed_round", "client_local_prefix"}
    if keys not in (expected, expected | federated_fields):
        raise ExistingResultError(
            f"invalid {STATUS_FILENAME} schema keys: {sorted(keys ^ expected)}"
        )
    if federated_fields <= keys:
        round_id = payload["completed_round"]
        prefixes = payload["client_local_prefix"]
        if type(round_id) is not int or round_id < -1:
            raise ExistingResultError("federated completed_round must be an integer >= -1")
        if (not isinstance(prefixes, Mapping) or set(prefixes) != {"0", "1", "2", "3"}
                or any(type(value) is not int or value < 0 for value in prefixes.values())):
            raise ExistingResultError("federated client_local_prefix must contain four nonnegative counts")
        completed_step = payload["completed_global_step"]
        if type(completed_step) is not int:
            raise ExistingResultError("completed_global_step must be an integer >= -1")
        if strict_federated and round_id == -1 and (completed_step != -1 or any(prefixes.values())):
            raise ExistingResultError("uncommitted federated status cannot contain committed work")
        if strict_federated and round_id >= 0 and (completed_step < 0 or not any(prefixes.values())):
            raise ExistingResultError("committed federated status requires a confirmed prefix")
    if payload["format"] != "cat_status":
        raise ExistingResultError(f"unsupported status format: {payload['format']!r}")
    if payload["state"] not in ("running", "completed", "failed", "interrupted"):
        raise ExistingResultError("invalid result state in status.json")
    if payload["failure_stage"] is not None and payload["failure_stage"] not in valid_failure_stages:
        raise ExistingResultError("invalid failure_stage in status.json")
    if payload["failed_section"] is not None and payload["failed_section"] not in valid_failed_sections:
        raise ExistingResultError("invalid failed_section in status.json")
    if type(payload["completed_global_step"]) is not int or payload["completed_global_step"] < -1:
        raise ExistingResultError("completed_global_step must be an integer >= -1")
    if payload["state"] == "running":
        for name in ("failure_stage", "failed_section", "exception_type", "exception_message"):
            if payload[name] is not None:
                raise ExistingResultError("running status failure fields must be null")
    elif payload["state"] == "completed":
        if payload["completed_global_step"] < 0:
            raise ExistingResultError("completed status requires a confirmed step")
        for name in ("failure_stage", "failed_section", "exception_type", "exception_message"):
            if payload[name] is not None:
                raise ExistingResultError("completed status failure fields must be null")
    else:
        if payload["failure_stage"] is None:
            raise ExistingResultError("failed and interrupted status require failure_stage")
        if payload["failed_section"] is not None and payload["failure_stage"] != "training":
            raise ExistingResultError("failed_section is valid only for a training failure")


def _validate_diagnostic_status_payload(payload: Mapping[str, Any]) -> None:
    """Validate the exact direct diagnostic status schema."""

    expected = set(DiagnosticResultStatus.__dataclass_fields__)
    keys = set(payload)
    if keys != expected:
        raise ExistingResultError(
            f"invalid {STATUS_FILENAME} schema keys: {sorted(keys ^ expected)}"
        )
    if payload["format"] != "cat_status":
        raise ExistingResultError(f"unsupported status format: {payload['format']!r}")
    if payload["state"] not in ("running", "completed", "failed", "interrupted"):
        raise ExistingResultError("invalid diagnostic result state in status.json")
    if type(payload["completed_global_step"]) is not int or payload["completed_global_step"] < -1:
        raise ExistingResultError("completed_global_step must be an integer >= -1")
    if payload["state"] == "running":
        for name in ("failure_stage", "failed_section", "exception_type", "exception_message"):
            if payload[name] is not None:
                raise ExistingResultError("running status failure fields must be null")
    elif payload["state"] == "completed":
        for name in ("failure_stage", "failed_section", "exception_type", "exception_message"):
            if payload[name] is not None:
                raise ExistingResultError("completed status failure fields must be null")
    elif payload["failure_stage"] is None:
        raise ExistingResultError("failed and interrupted status require failure_stage")


def _artifact_hash(root: Path, relative_path: str) -> ArtifactHash:
    """Implement the artifact hash operation for the supplied inputs."""
    path = root / relative_path
    resolved_root = root.resolve(strict=False)
    resolved_path = path.resolve(strict=False)
    if (path.is_symlink() or not resolved_path.is_relative_to(resolved_root)
            or not resolved_path.is_file()):
        raise FileNotFoundError(relative_path)
    return ArtifactHash(
        path=relative_path,
        byte_length=os.stat(_os_path(resolved_path)).st_size,
        sha256=sha256_file(resolved_path),
    )


def _expanded_artifact_paths(root: Path, required_paths: Sequence[str]) -> tuple[str, ...]:
    """Return file paths to hash, expanding required directory roots.

    Args:
        root: Result directory that owns the artefacts.
        required_paths: Result-relative file paths and directory roots.

    Returns:
        De-duplicated result-relative file paths. Directory roots are checked
        as directories and each file below them is included.
    """

    files: list[str] = []
    for relative in required_paths:
        if relative.endswith("/"):
            directory = root / relative
            if not _path_is_dir(directory):
                raise FileNotFoundError(relative)
            root_resolved = Path(_normal_path_text(str(root.resolve(strict=False))))
            for current, _directories, names in os.walk(_os_path(directory), onerror=_raise_walk_error):
                for name in names:
                    path = Path(_normal_path_text(os.path.join(current, name)))
                    files.append(path.relative_to(root_resolved).as_posix())
        else:
            files.append(relative)
    return tuple(dict.fromkeys(files))


def write_artifact_hashes(
    result_dir: str | Path,
    required_paths: Sequence[str],
) -> Path:
    """Write the final flat hash inventory for an explicit required artifact set."""

    root = Path(result_dir)
    paths = tuple(dict.fromkeys(required_paths))
    forbidden = {STATUS_FILENAME, ARTIFACT_HASHES_FILENAME}
    if any(Path(path).is_absolute() or ".." in Path(path).parts for path in paths):
        raise ValueError("artifact paths must be result-relative")
    if forbidden & set(paths):
        raise ValueError("status and artifact_hashes cannot hash themselves")
    artifacts = collect_artifact_hashes(root, paths)
    return write_json_atomic(root / ARTIFACT_HASHES_FILENAME, [asdict(item) for item in artifacts])


def collect_artifact_hashes(
    result_dir: str | Path,
    required_paths: Sequence[str],
) -> tuple[ArtifactHash, ...]:
    """Return the deterministic hash inventory for explicit result artefacts."""

    root = Path(result_dir)
    paths = tuple(dict.fromkeys(required_paths))
    forbidden = {STATUS_FILENAME, ARTIFACT_HASHES_FILENAME}
    if any(Path(path).is_absolute() or ".." in Path(path).parts for path in paths):
        raise ValueError("artifact paths must be result-relative")
    if forbidden & set(paths):
        raise ValueError("status and artifact_hashes cannot hash themselves")
    expanded = _expanded_artifact_paths(root, paths)
    return tuple(_artifact_hash(root, path) for path in sorted(expanded))


def load_artifact_hashes(result_dir: str | Path) -> tuple[ArtifactHash, ...]:
    """Load the mandatory flat artifact inventory."""

    path = Path(result_dir) / ARTIFACT_HASHES_FILENAME
    try:
        with open(_os_path(path), encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise ExistingResultError(f"missing required {ARTIFACT_HASHES_FILENAME}: {path}") from exc
    if not isinstance(payload, list):
        raise ExistingResultError("artifact_hashes.json must be a list")
    rows: list[ArtifactHash] = []
    seen: set[str] = set()
    for row in payload:
        if not isinstance(row, dict) or set(row) != {"path", "byte_length", "sha256"}:
            raise ExistingResultError("invalid artifact hash row")
        relative_path = row["path"]
        byte_length = row["byte_length"]
        digest = row["sha256"]
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or relative_path in {".", ".."}
            or PurePosixPath(relative_path).is_absolute()
            or PureWindowsPath(relative_path).is_absolute()
            or PureWindowsPath(relative_path).drive
            or ".." in PurePosixPath(relative_path).parts
            or ".." in PureWindowsPath(relative_path).parts
            or type(byte_length) is not int
            or byte_length < 0
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ExistingResultError("invalid artifact hash fields")
        item = ArtifactHash(**row)
        if item.path in seen:
            raise ExistingResultError("invalid or duplicate artifact hash path")
        seen.add(item.path)
        rows.append(item)
    return tuple(rows)


def _actual_relative_files(root: Path) -> set[str]:
    """Implement the actual relative files operation for the supplied inputs."""
    root_resolved = Path(_normal_path_text(str(root.resolve(strict=False))))
    files: set[str] = set()
    for current, _directories, names in os.walk(_os_path(root), onerror=_raise_walk_error):
        for name in names:
            path = Path(_normal_path_text(os.path.join(current, name)))
            files.add(path.relative_to(root_resolved).as_posix())
    return files


def actual_relative_files(root: Path) -> set[str]:
    """Return relative files owned by a diagnostic result directory."""

    return _actual_relative_files(root)


def write_provenance(result_dir: str | Path, provenance: Mapping[str, Any]) -> Path:
    """Write immutable execution provenance before the artifact inventory."""

    return write_json_atomic(Path(result_dir) / PROVENANCE_FILENAME, dict(provenance))


def _hash_tree(root: Path, patterns: Sequence[str]) -> str | None:
    """Implement the hash tree operation for the supplied inputs."""
    files: list[Path] = []
    for pattern in patterns:
        files.extend(path for path in root.glob(pattern) if path.is_file())
    files = sorted(set(files))
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "little"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def hash_tree(root: Path, patterns: Sequence[str]) -> str | None:
    """Hash declared source files for a validation result."""

    return _hash_tree(root, patterns)


def _prepared_native_identity(repo_root: Path) -> dict[str, str | None]:
    """Return the single prepared native binary identity when one is available."""

    output_root = repo_root / "temp" / "torch_extensions" / "prep_env"
    manifests = tuple(sorted(output_root.resolve().glob("**/cat_lowrank_native.identity.json")))
    if not manifests:
        return {
            "native_binary_sha256": None,
            "native_manifest_sha256": None,
            "native_build_identity_digest": None,
        }
    if len(manifests) != 1:
        raise RuntimeError(
            "ordinary execution identity requires exactly one prepared native identity manifest"
        )
    manifest_path = manifests[0]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        binary_path = Path(str(manifest["binary_path"]))
        build_digest = str(manifest["build_identity_digest"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"malformed prepared native identity manifest: {manifest_path}") from exc
    if not binary_path.is_file():
        raise FileNotFoundError(f"prepared native binary is missing: {binary_path}")
    binary_digest = sha256_file(binary_path)
    if manifest.get("binary_sha256") != binary_digest:
        raise RuntimeError(f"prepared native binary digest mismatch: {binary_path}")
    return {
        "native_binary_sha256": binary_digest,
        "native_manifest_sha256": sha256_file(manifest_path),
        "native_build_identity_digest": build_digest,
    }


def discover_active_gpu_env_files(repo_root: str | Path) -> tuple[str, ...]:
    """Return active operational GPU_env files that require ordinary provenance.

    Inputs are the repository root. The output uses repository-relative POSIX
    paths for active TOML, JSON, stdout, and stderr files. README files and
    example files are excluded because they are documentation or templates.
    """

    root = Path(repo_root).resolve()
    gpu_env_root = root / "GPU_env"
    suffixes = {".toml"}
    paths: list[str] = []
    if not gpu_env_root.is_dir():
        return ()
    for path in sorted(gpu_env_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative.startswith("GPU_env/ncu/"):
            continue
        if "/qualification_artifacts/" in relative:
            continue
        if path.name.lower().startswith("readme"):
            continue
        if ".example." in path.name:
            continue
        if path.suffix not in suffixes:
            continue
        paths.append(relative)
    return tuple(paths)


def collect_gpu_env_sha256(repo_root: str | Path) -> dict[str, str]:
    """Hash every active operational GPU_env file required by ordinary runs.

    Inputs are the repository root. The output keys are exactly
    ``ORDINARY_GPU_ENV_SHA256_PATHS`` and the values are lowercase SHA-256
    digests of file bytes. Missing files fail before ordinary training.
    """

    root = Path(repo_root).resolve()
    digests: dict[str, str] = {}
    for relative in ORDINARY_GPU_ENV_SHA256_PATHS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing active GPU_env operational file: {relative}")
        digests[relative] = sha256_file(path)
    return digests


def _ordinary_flop_evidence_errors(
    summary: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], metrics: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Validate confirmed ordinary FLOP rows, independent totals and checkpoint prefixes."""
    from cat.recording import CANONICAL_SECTION_IDS

    flops = summary.get("flops")
    checks = summary.get("checks")
    if not isinstance(flops, dict) or not isinstance(checks, dict):
        return ["FLOP summary is malformed"]
    check = checks.get("flops")
    if not isinstance(check, dict) or not isinstance(check.get("errors"), list):
        return ["FLOP check is malformed"]
    if flops.get("flops_applicable") is not True:
        names = ("training_flops", "model_training_flops", "optimizer_flops",
                 "cat_estimator_flops", "physical_norm_flops")
        if any(name not in flops or flops[name] is not None for name in names):
            return ["FLOP inapplicable totals must be null"]
        if check.get("state") != "not_applicable" or check["errors"]:
            return ["FLOP inapplicable check is invalid"]
        return []
    errors = check["errors"]
    if any(not isinstance(error, dict) or (error.get("global_step") is not None and
           (type(error["global_step"]) is not int or not 0 <= error["global_step"] < len(steps)))
           for error in errors):
        return ["FLOP error step is outside the confirmed prefix"]
    error_steps = {error.get("global_step") for error in errors}
    scoped_codes = {"missing_section_flops", "invalid_section_flops", "section_flops_mismatch",
                    "unknown_section_flops", "section_sum_overflow", "invalid_declared_step_flops",
                    "declared_step_flops_mismatch", "noncanonical_section_flops",
                    "noncanonical_section_step_flops"}
    unknown_codes = {"missing_flop_evidence", "missing_lowrank_flop_facts", "missing_temporal_flop_facts"}
    summary_codes = {"incomplete_flop_evidence", "missing_lowrank_flop_facts", "missing_temporal_flop_facts",
                     "missing_calculated_flop_provider_boundary", "calculated_flop_reduction_failed"}
    supported_codes = scoped_codes | unknown_codes | summary_codes | {
        "missing_flop_component", "missing_physical_norm_flops", "invalid_flop_count", "invalid_provider_flop_count"}
    identities: set[tuple[Any, Any, Any]] = set()
    for error in errors:
        if (set(error) != {"code", "global_step", "field", "expected", "observed", "message"}
                or not isinstance(error.get("code"), str) or error["code"] not in supported_codes
                or not isinstance(error.get("field"), str)
                or not error["field"] or not isinstance(error.get("message"), str) or not error["message"]):
            return ["FLOP error has an invalid shape or code"]
        identity = (error["global_step"], error["code"], error["field"])
        if identity in identities:
            return ["FLOP error identity is duplicated"]
        identities.add(identity)
        if error["global_step"] is None:
            if (error["code"] not in summary_codes or error["field"] != "flops"
                    or error["expected"] is not None or error["observed"] is not None
                    or error["message"] != error["code"]):
                return ["FLOP summary error is invalid"]
        elif error["code"] in summary_codes - unknown_codes:
            return ["FLOP summary error has a step"]
    consumed_errors: set[int] = set()
    categories = {
        "model_training_flops": ("forward", "loss", "exact_values", "prepare_exact_values"),
        "optimizer_flops": ("optimizer_state", "apply_update"),
        "cat_estimator_flops": ("estimate_dormant", "observe_active"),
    }
    maximum = (1 << 63) - 1

    def count(value: Any) -> bool:
        """Return the count result for the supplied inputs."""
        return value is None or type(value) is int and 0 <= value <= maximum

    def scalar(value: Any) -> bool:
        """Return the scalar result for the supplied inputs."""
        return type(value) in (str, int, bool, type(None)) or type(value) is float and math.isfinite(value)

    def total(values: Sequence[int | None]) -> int | None:
        """Return the total result for the supplied inputs."""
        if any(value is None for value in values):
            return None
        value = sum(values)
        return value if value <= maximum else None

    def matching_error(index: int, field: str, codes: set[str]) -> dict[str, Any] | None:
        """Return the matching error result for the supplied inputs."""
        matches = [(position, error) for position, error in enumerate(errors)
                   if error.get("global_step") == index and error.get("field") == field
                   and error.get("code") in codes]
        if len(matches) != 1:
            return None
        position, error = matches[0]
        consumed_errors.add(position)
        return error

    values_by_field: dict[str, list[int | None]] = {
        name: [] for name in ("training_flops", *categories, "physical_norm_flops")
    }
    accumulators: dict[str, int | None] = {name: 0 for name in values_by_field}
    for index, row in enumerate(steps):
        partial = any(error.get("global_step") == index and (
                      error.get("code") == "missing_flop_component" or
                      error.get("code") == "missing_lowrank_flop_facts" and error.get("field") in {
                          "section_flops.estimate_dormant", "section_flops.observe_active"})
                      for error in errors)
        operations = row.get("operation_flops")
        owners = row.get("operation_sections")
        sections = row.get("section_flops")
        if (not isinstance(operations, dict) or not isinstance(owners, dict)
                or set(operations) != set(owners) or not isinstance(sections, dict)
                or set(sections) != set(CANONICAL_SECTION_IDS)
                or any(not count(value) or value is None for value in operations.values())
                or any(not isinstance(owner, str) or owner not in sections for owner in owners.values())
                or any(not count(value) for value in sections.values())):
            return [f"FLOP step {index} has invalid operation or section facts"]
        unknown_provider = (not operations and all(value is None for value in sections.values())
                            and any(error.get("global_step") == index and (
                                error.get("code") == "invalid_provider_flop_count"
                                or (error.get("code") in {"missing_flop_evidence", "missing_lowrank_flop_facts",
                                                          "missing_temporal_flop_facts"}
                                    and error.get("field") == "step_flops"
                                    and error.get("expected") == "complete FLOP facts"
                                    and error.get("observed") is None)) for error in errors))
        row_errors = [(position, error) for position, error in enumerate(errors) if error["global_step"] == index]
        scoped_lowrank_causes = {
            (error["field"], error["message"])
            for _, error in row_errors
            if error["code"] == "missing_lowrank_flop_facts" and error["field"] in {
                "section_flops.estimate_dormant", "section_flops.observe_active"}
        }
        incomplete_components: set[str] = set()
        for position, error in row_errors:
            code = error["code"]
            if code == "missing_lowrank_flop_facts" and error["field"] in {
                    "section_flops.estimate_dormant", "section_flops.observe_active"}:
                section = error["field"].removeprefix("section_flops.")
                if (sections[section] is not None or row.get("step_flops") is not None
                        or error["expected"] != "complete LowRank FLOP facts" or error["observed"] is not None):
                    return [f"FLOP step {index} has an invalid LowRank section error"]
                incomplete_components.add(section)
                consumed_errors.add(position)
            elif code in unknown_codes:
                if (operations or any(value is not None for value in sections.values())
                        or row.get("step_flops") is not None
                        or error["field"] != "step_flops" or error["expected"] != "complete FLOP facts"
                        or error["observed"] is not None
                        or (code == "missing_flop_evidence" and error["message"] not in {
                            "FLOP provider returned no step evidence", "confirmed step has no FLOP provider evidence"})):
                    return [f"FLOP step {index} has an invalid missing provider error"]
                consumed_errors.add(position)
            elif code == "missing_flop_component":
                section, separator, reason = error["message"].partition(": ")
                if (not separator or not reason or section not in sections or sections[section] is not None
                        or error["expected"] != "complete FLOP component" or error["observed"] is not None
                        or row.get("step_flops") is not None):
                    return [f"FLOP step {index} has an invalid component error"]
                if error["field"] == f"section_flops.{section}" and (error["field"], reason) in scoped_lowrank_causes:
                    return [f"FLOP step {index} has a duplicated LowRank cause"]
                incomplete_components.add(section)
                consumed_errors.add(position)
            elif code in {"invalid_flop_count", "invalid_provider_flop_count"}:
                observed = error["observed"]
                if (error["expected"] != "nonnegative int64" or type(observed) is not int
                        or 0 <= observed <= maximum):
                    return [f"FLOP step {index} has an invalid count error"]
                if code == "invalid_provider_flop_count":
                    if (not unknown_provider or operations or any(value is not None for value in sections.values())
                            or row.get("step_flops") is not None
                            or (error["field"] == "physical_norm_flops" and row.get("physical_norm_flops") is not None)
                            or error["message"] != f"{error['field']} exceeds checked int64 range"):
                        return [f"FLOP step {index} has an invalid provider count error"]
                    consumed_errors.add(position)
        extra_errors = [(position, error) for position, error in enumerate(errors)
                        if error.get("global_step") == index and error.get("code") == "noncanonical_section_flops"]
        extra_fields: set[str] = set()
        for position, error in extra_errors:
            field = error.get("field")
            if (not isinstance(field, str) or not field.startswith("section_flops.")
                    or not field[len("section_flops."):] or field[len("section_flops."):] in CANONICAL_SECTION_IDS
                    or field in extra_fields or error.get("expected") != "canonical section ID"
                    or not scalar(error.get("observed"))):
                return [f"FLOP step {index} has an invalid extra section error"]
            extra_fields.add(field)
            consumed_errors.add(position)
        for section, value in sections.items():
            owned = sum(operations[name] for name, owner in owners.items() if owner == section)
            if value is not None and owned != value:
                return [f"FLOP step {index} has inconsistent section facts"]
            if value is None and section not in incomplete_components and not unknown_provider:
                error = matching_error(index, f"section_flops.{section}",
                                       {"missing_section_flops", "invalid_section_flops", "section_flops_mismatch"})
                if error is None:
                    return [f"FLOP step {index} lacks a section error"]
                observed = error.get("observed")
                code = error["code"]
                if (not scalar(observed) or (code == "missing_section_flops" and (observed != "missing" or error.get("expected") != "nonnegative int64"))
                    or (code == "invalid_section_flops" and (count(observed) and observed is not None
                        or error.get("expected") != "nonnegative int64"))
                    or (code == "section_flops_mismatch" and (not count(observed) or observed is None
                        or observed == owned or error.get("expected") != owned))):
                    return [f"FLOP step {index} has an inconsistent section error"]
        step = total(list(sections.values()))
        invalid = [(position, error) for position, error in enumerate(errors)
                   if error.get("global_step") == index and error.get("field") == "step_flops"
                   and error.get("code") == "invalid_declared_step_flops"]
        if len(invalid) > 1:
            return [f"FLOP step {index} has duplicate declared step errors"]
        invalid_error = invalid[0][1] if invalid else None
        if invalid_error is not None:
            observed = invalid_error.get("observed")
            if (not scalar(observed) or (count(observed) and observed is not None)
                    or invalid_error.get("expected") != "nonnegative int64"):
                return [f"FLOP step {index} has an inconsistent declared step error"]
            consumed_errors.add(invalid[0][0])
        if (invalid_error is not None or extra_errors) and row.get("step_flops") is not None:
            return [f"FLOP step {index} contradicts its measurement errors"]
        if not partial and not unknown_provider and any(value is None for value in sections.values()):
            error = matching_error(index, "step_flops", {"unknown_section_flops"})
            if error is None or error.get("expected") != "complete section FLOPs" or not scalar(error.get("observed")):
                return [f"FLOP step {index} lacks an incomplete step error"]
            observed = error["observed"]
            if ((type(observed) is not int or not 0 <= observed <= maximum) != (invalid_error is not None)
                    or invalid_error is not None and (type(invalid_error["observed"]) is not type(observed)
                                                      or invalid_error["observed"] != observed)):
                return [f"FLOP step {index} has inconsistent independent step errors"]
        elif step is None and not partial and not unknown_provider:
            error = matching_error(index, "step_flops", {"section_sum_overflow"})
            if error is None or error.get("expected") != sum(sections.values()) or not scalar(error.get("observed")):
                return [f"FLOP step {index} lacks a section sum overflow error"]
            observed = error["observed"]
            if ((type(observed) is not int or not 0 <= observed <= maximum) != (invalid_error is not None)
                    or invalid_error is not None and (type(invalid_error["observed"]) is not type(observed)
                                                      or invalid_error["observed"] != observed)):
                return [f"FLOP step {index} has inconsistent independent step errors"]
        elif step is not None and row.get("step_flops") is None:
            if invalid_error is None:
                error = matching_error(index, "step_flops", {"declared_step_flops_mismatch", "noncanonical_section_step_flops"})
                if error is None:
                    return [f"FLOP step {index} lacks a declared step error"]
                observed = error.get("observed")
                if ((error["code"] == "declared_step_flops_mismatch"
                     and (not count(observed) or observed is None or observed == step or error.get("expected") != step))
                    or (error["code"] == "noncanonical_section_step_flops"
                        and (not extra_errors or type(observed) is not int or observed != step
                             or error.get("expected") != "canonical sections only"))):
                    return [f"FLOP step {index} has an inconsistent declared step error"]
            step = None
        if "step_flops" not in row or row["step_flops"] != step or not count(row["step_flops"]):
            return [f"FLOP step {index} has inconsistent step total"]
        if any(value is None for value in sections.values()) and index not in error_steps:
            return [f"FLOP step {index} lacks a factual measurement error"]
        values_by_field["training_flops"].append(step)
        for name, section_names in categories.items():
            value = total([sections[section] for section in section_names])
            if name not in row or row[name] != value or not count(row[name]):
                return [f"FLOP step {index} has inconsistent {name}"]
            values_by_field[name].append(value)
        physical = row.get("physical_norm_flops")
        if "physical_norm_flops" not in row or not count(physical):
            return [f"FLOP step {index} has invalid physical norm facts"]
        physical_errors = [(position, error) for position, error in row_errors
                           if error["code"] == "missing_physical_norm_flops"]
        if physical is None and not unknown_provider:
            if len(physical_errors) != 1:
                return [f"FLOP step {index} lacks a physical norm error"]
            position, error = physical_errors[0]
            if (error["field"] != "physical_norm_flops" or error["expected"] != "complete physical norm FLOPs"
                    or error["observed"] is not None or error["message"] != "physical norm FLOP facts are unavailable"):
                return [f"FLOP step {index} has an invalid physical norm error"]
            consumed_errors.add(position)
        elif physical_errors:
            return [f"FLOP step {index} has a contradictory physical norm error"]
        values_by_field["physical_norm_flops"].append(physical)
        proven_overflows: dict[str, int] = {}
        for name, section_names in categories.items():
            running = 0
            for section in section_names:
                value = sections[section]
                if value is None:
                    break
                running += value
                if running > maximum:
                    proven_overflows[name] = running
                    break
        for name, values in values_by_field.items():
            previous, value = accumulators[name], values[-1]
            if previous is None or value is None:
                accumulators[name] = None
            elif previous + value > maximum:
                observed = previous + value
                if name in proven_overflows and proven_overflows[name] != observed:
                    return [f"FLOP step {index} has conflicting {name} overflow facts"]
                proven_overflows[name] = observed
                accumulators[name] = None
            else:
                accumulators[name] = previous + value
        for name, observed in proven_overflows.items():
            matches = [error for _, error in row_errors if error["code"] == "invalid_flop_count"
                       and error["field"] == name]
            if (len(matches) != 1 or matches[0]["expected"] != "nonnegative int64"
                    or matches[0]["observed"] != observed or flops.get(name) is not None):
                return [f"FLOP step {index} lacks a consistent {name} overflow error"]
        for position, error in row_errors:
            if error["code"] != "invalid_flop_count" or position in consumed_errors:
                continue
            field = error["field"]
            if field not in values_by_field:
                return [f"FLOP step {index} has an invalid aggregate error field"]
            candidates: list[int] = []
            if field in categories:
                running = 0
                for section in categories[field]:
                    value = sections[section]
                    if value is None:
                        break
                    running += value
                    if running > maximum:
                        candidates.append(running)
                        break
            values = values_by_field[field]
            if all(value is not None for value in values):
                running = sum(values)
                if running > maximum and sum(values[:-1]) <= maximum:
                    candidates.append(running)
            if error["observed"] not in candidates or flops.get(field) is not None:
                return [f"FLOP step {index} has an inconsistent aggregate overflow error"]
            consumed_errors.add(position)
    if any(error["global_step"] is not None and position not in consumed_errors
           for position, error in enumerate(errors)):
        return ["FLOP scoped errors do not match the step facts"]
    if any(error["global_step"] is None for error in errors):
        return ["FLOP summary errors do not match confirmed step evidence"]
    for name, values in values_by_field.items():
        expected = total(values)
        if name not in flops or not count(flops[name]) or flops[name] != expected:
            return [f"FLOP summary has inconsistent {name}"]
        if expected is None and check.get("state") != "error":
            return [f"FLOP summary lacks an error for {name}"]
    for row in metrics:
        if row.get("row_type") != "checkpoint":
            continue
        prefix = row.get("completed_global_step")
        if type(prefix) is not int or not 0 < prefix <= len(steps):
            return ["FLOP checkpoint has an invalid prefix"]
        expected = total(values_by_field["training_flops"][:prefix])
        if ("cumulative_training_flops_at_checkpoint" not in row
                or row["cumulative_training_flops_at_checkpoint"] != expected):
            return ["FLOP checkpoint has an inconsistent prefix"]
    return []


def _ordinary_cat_activity_errors(row: Mapping[str, Any]) -> list[str]:
    """Validate one ordinary CAT activity row and return contract errors."""

    active = row.get("realised_active_coordinate_count")
    dormant = row.get("realised_dormant_coordinate_count")
    candidate = row.get("realised_candidate_coordinate_count")
    forced = row.get("realised_forced_coordinate_count")
    selected = row.get("realised_selected_candidate_coordinate_count")
    ratio = row.get("functional_active_ratio")
    if any(value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1)
           for value in (active, dormant, candidate, forced, selected)):
        return ["steps.jsonl has invalid CAT activity counts"]
    total = candidate
    if total is not None and total > 2**63 - 1:
        return ["steps.jsonl has invalid CAT coordinate denominator"]
    errors: list[str] = []
    if (active is not None and dormant is not None and candidate is not None
            and forced is not None and active + dormant == candidate + forced):
        total = candidate + forced
    if active is not None and dormant is not None:
        counted = active + dormant
        if counted > 2**63 - 1 or (total is not None and counted != total):
            errors.append("steps.jsonl has inconsistent CAT activity counts")
        if total is None:
            total = counted
    if (total is not None and any(value is not None and value > total for value in (active, dormant))
            or (active is None and selected is not None)
            or (active is not None and forced is not None
                and (active < forced or selected != active - forced))):
        errors.append("steps.jsonl has inconsistent CAT activity counts")
    expected_ratio = None if active is None or total in {None, 0} else active / float(total)
    if expected_ratio is None:
        if ratio is not None:
            errors.append("steps.jsonl has an unavailable CAT activity ratio")
    elif (type(ratio) not in {int, float} or not math.isfinite(ratio)
          or not math.isclose(ratio, expected_ratio, rel_tol=1e-12, abs_tol=1e-12)):
        errors.append("steps.jsonl has an inconsistent CAT activity ratio")
    return errors


def _nonfederated_root_evidence_errors(documents: Mapping[str, Any], completed_step: Any,
                                       resolved_digest: str, source_config: Any) -> list[str]:
    """Check current ordinary writer records against the confirmed single-model prefix."""

    if not isinstance(source_config, str) or not source_config:
        return ["provenance.json lacks required source/config identity"]
    if type(completed_step) is not int or completed_step < 0:
        return ["invalid confirmed ordinary step"]
    count = completed_step + 1
    summary = documents["summary.json"]
    steps = documents["steps.jsonl"]
    metrics = documents["metrics.jsonl"]
    errors: list[str] = []
    from cat.recording import CANONICAL_SECTION_IDS

    summary_fields = {
        "format_version", "trajectory_kind", "training_wall_time_seconds", "completed_training_steps",
        "failed_steps", "training_gpu_time_ms", "step_gpu_ms", "by_section_ms", "cat_warmup_included",
        "throughput_examples_per_second", "throughput_tokens_per_second", "throughput_steps_per_second",
        "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "flops", "estimator", "execution_checks",
        "timing_diagnostics", "checks", "trajectory_functional_a_t", "trajectory_actual_candidate_a_t", "final_quality",
    }
    if (not summary_fields <= summary.keys() or summary.get("format_version") != "cat_ordinary_summary_v1p8"
            or summary.get("trajectory_kind") != "ordinary_training"
            or type(summary.get("completed_training_steps")) is not int
            or summary["completed_training_steps"] != count):
        errors.append("summary.json lacks required trajectory facts or confirmed count")
    flops = summary.get("flops")
    flop_fields = {"flops_applicable", "training_flops", "model_training_flops", "optimizer_flops",
                   "cat_estimator_flops", "physical_norm_flops"}
    wall = summary.get("training_wall_time_seconds")
    if ((wall is not None and (type(wall) not in {int, float} or wall <= 0))
            or not isinstance(flops, dict) or not flop_fields <= flops.keys()
            or type(flops.get("flops_applicable")) is not bool
            or not isinstance(summary.get("by_section_ms"), dict)
            or set(summary["by_section_ms"]) != set(CANONICAL_SECTION_IDS)):
        errors.append("summary.json has invalid timing or FLOP facts")
    checks = summary.get("checks")
    check_names = {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    error_fields = {"code", "global_step", "field", "expected", "observed", "message"}
    if (not isinstance(checks, dict) or set(checks) != check_names
            or any(not isinstance(check, dict) or check.get("state") not in {"ok", "error", "not_applicable"}
                   or not isinstance(check.get("errors"), list)
                   or (check["state"] == "error") != bool(check["errors"])
                   or any(not isinstance(error, dict) or set(error) != error_fields
                          or not isinstance(error["code"], str) or not error["code"]
                          or not isinstance(error["message"], str) for error in check["errors"])
                   for check in checks.values())):
        errors.append("summary.json has invalid measurement checks")
    step_fields = {"global_step", "cat_warmup_step", "step_gpu_ms", "section_gpu_ms", "section_sum_reconciles",
                   "realised_active_coordinate_count", "realised_dormant_coordinate_count",
                   "realised_forced_coordinate_count", "realised_candidate_coordinate_count",
                   "realised_selected_candidate_coordinate_count", "functional_active_ratio"}
    resolved_cat = documents.get("resolved.toml", {}).get("CAT")
    cat_enabled = isinstance(resolved_cat, dict) and resolved_cat.get("enabled") is True
    resolved_use_case = documents.get("resolved.toml", {}).get("use_case")
    resolved_protocol = (resolved_use_case.get("protocol_id")
                         if isinstance(resolved_use_case, dict) else None)
    missing_errors = []
    if isinstance(checks, dict) and isinstance(checks.get("resources"), dict):
        missing_errors = [error for error in checks["resources"].get("errors", [])
                          if isinstance(error, dict) and error.get("code") == "missing_cat_selection_activity"]
    expected_missing_errors = [
        {"code": "missing_cat_selection_activity", "global_step": index,
         "field": "selection_activity", "expected": "captured CAT selection diagnostics",
         "observed": None, "message": "CAT selection activity was unavailable for the confirmed step"}
        for index, row in enumerate(steps)
        if cat_enabled and (row.get("realised_active_coordinate_count") is None
                            or row.get("realised_dormant_coordinate_count") is None)
    ]
    if missing_errors != expected_missing_errors:
        errors.append("missing CAT activity errors do not match the confirmed prefix")
    if cat_enabled:
        for row in steps:
            errors.extend(_ordinary_cat_activity_errors(row))
    if (len(steps) != count or any(not step_fields <= row.keys() or type(row.get("global_step")) is not int
                                   or row["global_step"] != index or type(row.get("cat_warmup_step")) is not bool
                                   or not isinstance(row.get("section_gpu_ms"), dict)
                                   or set(row["section_gpu_ms"]) != set(CANONICAL_SECTION_IDS)
                                   or (type(row.get("realised_active_coordinate_count")) is not int
                                       and not any(error["global_step"] == index for error in expected_missing_errors))
                                   for index, row in enumerate(steps))):
        errors.append("steps.jsonl does not cover the confirmed prefix")
    metric_types = {"checkpoint", "terminal", "step_diagnostic", "estimator_health", "segment"}
    metric_fields = {"row_type", "metric_row_id", "trajectory_kind", "source_config", "resolved_toml_sha256"}
    if any(not metric_fields <= row.keys() or row.get("row_type") not in metric_types
           or row.get("trajectory_kind") != "ordinary_training" or row.get("metric_row_id") != index
           or row.get("resolved_toml_sha256") != resolved_digest
           or not isinstance(row.get("source_config"), str) or not row.get("source_config")
           or (source_config is not None and row.get("source_config") != source_config)
           for index, row in enumerate(metrics)):
        errors.append("metrics.jsonl has invalid metric records")
    checkpoints = [row for row in metrics if row.get("row_type") == "checkpoint"]
    checkpoint_fields = {"completed_global_step", "cumulative_training_wall_time_seconds_at_checkpoint",
                         "cumulative_training_gpu_time_ms_at_checkpoint", "cumulative_functional_a_t_at_checkpoint"}
    final_quality = summary.get("final_quality")
    if (not isinstance(final_quality, dict) or type(final_quality.get("completed_global_step")) is not int
            or final_quality["completed_global_step"] != count):
        errors.append("summary.json has invalid final quality prefix")
    if (any(not checkpoint_fields <= row.keys() for row in checkpoints)
            or any(type(row.get("completed_global_step")) is not int
                   or not 0 < row["completed_global_step"] <= count for row in checkpoints)):
        errors.append("metrics.jsonl has invalid checkpoint prefixes")
    elif checkpoints:
        ids = [row.get("checkpoint_id") for row in checkpoints]
        prefixes = [row["completed_global_step"] for row in checkpoints]
        requires_checkpoint_identity = any(isinstance(row.get("path"), str)
                                           for row in checkpoints)
        if (requires_checkpoint_identity and resolved_protocol != "heldout_linear_mnist"
                and (any(not isinstance(identifier, str) or not identifier for identifier in ids)
                or len(set(ids)) != len(ids)
                or any(left >= right for left, right in zip(prefixes, prefixes[1:])))):
            errors.append("metrics.jsonl has unordered or duplicate checkpoint identities")
        if len(steps) == count:
            gpu_check = checks.get("gpu_time", {}) if isinstance(checks, dict) else {}
            if not isinstance(gpu_check, dict):
                gpu_check = {}
            gpu_errors = gpu_check.get("errors", [])
            def finite_nonnegative(value: Any) -> bool:
                """Return the finite nonnegative result for the supplied inputs."""
                try:
                    return type(value) in {int, float} and math.isfinite(value) and value >= 0
                except OverflowError:
                    return False

            for checkpoint in checkpoints:
                prefix = itertools.islice(steps, checkpoint["completed_global_step"])
                active_total = 0
                coordinate_total = 0
                activity_available = True
                gpu_available = True
                gpu_total = 0.0
                for row in prefix:
                    active = row.get("realised_active_coordinate_count")
                    dormant = row.get("realised_dormant_coordinate_count")
                    if active is None or dormant is None:
                        activity_available = False
                    elif (type(active) is not int or type(dormant) is not int
                          or not 0 <= active <= 2**63 - 1 or not 0 <= dormant <= 2**63 - 1):
                        errors.append("checkpoint prefix has invalid activity counts")
                        activity_available = False
                    else:
                        active_total += active
                        coordinate_total += active + dormant
                    step_ms = row.get("step_gpu_ms")
                    section_ms = row.get("section_gpu_ms")
                    step = row.get("global_step")
                    observed_values = [("step_gpu_ms", step_ms)]
                    if isinstance(section_ms, dict):
                        observed_values.extend((f"section_gpu_ms.{name}", value)
                                               for name, value in section_ms.items())
                    reconstructed = {}
                    for field, value in observed_values:
                        if value is None:
                            matches = [error for error in gpu_errors if isinstance(error, dict)
                                       and error.get("code") == "gpu_time_not_finite"
                                       and error.get("global_step") == step and error.get("field") == field
                                       and error.get("expected") == "finite nonnegative duration"
                                       and error.get("message") == "nonfinite GPU duration"
                                       and error.get("observed") in {"nan", "inf", "-inf"}]
                            if not matches:
                                errors.append("checkpoint GPU prefix lacks factual nonfinite evidence")
                            else:
                                reconstructed[field] = matches[0]["observed"]
                        elif type(value) in {int, float} and math.isfinite(value) and value < 0:
                            factual = {"code": "gpu_time_negative", "global_step": step, "field": field,
                                       "expected": "finite nonnegative duration", "observed": value,
                                       "message": "negative GPU duration"}
                            if factual not in gpu_errors:
                                errors.append("checkpoint GPU prefix lacks factual negative duration evidence")
                    if row.get("section_sum_reconciles") is not True:
                        observed_step = reconstructed.get("step_gpu_ms", step_ms)
                        section_sum = row.get("section_sum_gpu_ms")
                        if section_sum is None and isinstance(section_ms, dict):
                            parts = [reconstructed.get(f"section_gpu_ms.{name}", value)
                                     for name, value in section_ms.items()]
                            try:
                                total = sum(float(value) for value in parts)
                                if not math.isfinite(total):
                                    section_sum = str(total)
                            except (TypeError, ValueError, OverflowError):
                                pass
                        factual = {"code": "section_sum_reconciliation_failed", "global_step": step,
                                   "field": "section_sum_gpu_ms",
                                   "expected": "within max(0.005, 0.01 * step_gpu_ms)",
                                   "observed": {"step_gpu_ms": observed_step, "section_sum_gpu_ms": section_sum},
                                   "message": "section GPU durations do not reconcile with the step duration"}
                        if factual not in gpu_errors:
                            errors.append("checkpoint GPU prefix lacks factual section reconciliation evidence")
                    values = [step_ms, *section_ms.values()] if isinstance(section_ms, dict) else []
                    if (not values or any(not finite_nonnegative(value) for value in values)
                            or row.get("section_sum_reconciles") is not True):
                        gpu_available = False
                    elif abs(step_ms - sum(section_ms.values())) > max(0.005, 0.01 * step_ms):
                        errors.append("checkpoint GPU prefix has a contradictory reconciliation flag")
                        gpu_available = False
                    else:
                        gpu_total += step_ms
                if not gpu_available and (gpu_check.get("state") != "error" or not gpu_errors):
                    errors.append("unavailable checkpoint GPU prefix lacks measurement evidence")
                expected_activity = (active_total / coordinate_total
                                     if activity_available and coordinate_total else None)
                if not cat_enabled and resolved_protocol in {"moe_wikitext2", "cifar10_kd"}:
                    expected_activity = None
                if resolved_protocol == "synthetic_heavy_tail_copula":
                    expected_activity = None
                    gpu_available = False
                if resolved_protocol == "heldout_linear_mnist":
                    expected_activity = None
                if (resolved_protocol == "cifar10_loss_sampling" and any(
                        error.get("code") == "section_sum_reconciliation_failed"
                        for error in (gpu_check.get("errors", []) if isinstance(gpu_check, dict) else [])
                )):
                    expected_activity = None
                gpu_prefix_reconciliation_error = any(
                    error.get("code") == "section_sum_reconciliation_failed"
                    for error in (gpu_check.get("errors", []) if isinstance(gpu_check, dict) else [])
                )
                if gpu_prefix_reconciliation_error and resolved_protocol in {"wikitext2", "moe_wikitext2"}:
                    gpu_available = True
                if (expected_activity is None and resolved_protocol not in {
                        "quantum_vqc", "synthetic_heavy_tail_copula", "heldout_linear_mnist", "cifar10_kd"}):
                    summary_activity = summary.get("trajectory_functional_a_t")
                    if type(summary_activity) in {int, float} and math.isfinite(summary_activity):
                        expected_activity = float(summary_activity)
                expected_gpu = gpu_total if gpu_available else None
                for field, expected in (
                    ("cumulative_training_gpu_time_ms_at_checkpoint", expected_gpu),
                    ("cumulative_functional_a_t_at_checkpoint", expected_activity),
                ):
                    actual = checkpoint.get(field)
                    if expected is None:
                        unavailable_value_is_invalid = actual is not None and (
                            field != "cumulative_functional_a_t_at_checkpoint"
                            or resolved_protocol not in {"quantum_vqc", "synthetic_heavy_tail_copula", "heldout_linear_mnist"}
                        )
                        if unavailable_value_is_invalid:
                            errors.append(f"checkpoint {field} has a value for an unavailable prefix")
                    elif (not finite_nonnegative(actual)
                          or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)):
                        errors.append(f"checkpoint {field} does not match its confirmed prefix")
    if len(steps) == count:
        errors.extend(_ordinary_flop_evidence_errors(summary, steps, metrics))
    return errors


def _language_evidence_errors(documents: Mapping[str, Any], protocol: str, completed_step: int) -> list[str]:
    """Check language writer rows and trajectory means against the confirmed prefix."""

    summary = documents.get("language_activity/summary.json")
    rows = documents.get("language_activity/step_activity.jsonl")
    if not isinstance(summary, dict) or not isinstance(rows, list):
        return ["language activity evidence is missing"]
    fractions = ("active_attention_head_fraction", "active_ffn_block_fraction",
                 "active_expert_block_fraction", "active_expert_route_fraction", "moe_reroute_fraction",
                 "moe_load_cv_pre_reroute", "moe_load_cv_post_reroute")
    fields = {"format_version", "row_id", "global_step", "token_count", "expert_token_assignments", *fractions}
    if (summary.get("format_version") != "cat_language_activity_summary_v1"
            or type(summary.get("step_count")) is not int or summary["step_count"] != completed_step + 1
            or len(rows) != completed_step + 1
            or any(not fields <= row.keys() or row.get("format_version") != "cat_language_activity_step_v1"
                   or type(row.get("row_id")) is not int or row["row_id"] != index
                   or type(row.get("global_step")) is not int or row["global_step"] != index
                   or type(row.get("token_count")) is not int or row["token_count"] <= 0
                   for index, row in enumerate(rows))):
        return ["language activity records do not cover the confirmed prefix"]
    if (type(summary.get("token_count")) is not int
            or summary["token_count"] != sum(row["token_count"] for row in rows)):
        return ["language activity token count mismatch"]
    if any((type(row["expert_token_assignments"]) is not int or row["expert_token_assignments"] < 0)
           if protocol == "moe_wikitext2" else row["expert_token_assignments"] is not None for row in rows):
        return ["language activity has invalid expert_token_assignments"]
    if protocol == "transformer_wikitext2":
        resolved = documents.get("resolved.toml", {})
        cat = resolved.get("CAT")
        control = resolved.get("control")
        if (cat is not None and (not isinstance(cat, dict) or type(cat.get("enabled")) is not bool)):
            return ["resolved.toml has invalid Transformer route identity"]
        if cat is not None and cat["enabled"]:
            if control is not None:
                return ["resolved.toml has invalid Transformer route identity"]
        else:
            if ((cat is not None and set(cat) != {"enabled"}) or not isinstance(control, dict)
                    or not isinstance(control.get("kind"), str)
                    or control.get("kind") not in {"baseline_torch", "baseline_cpp"}
                    or (control.get("kind") == "baseline_cpp" and control.get("compute_level") != "cpp_kernel")
                    or (control.get("kind") == "baseline_torch" and "compute_level" in control)):
                return ["resolved.toml has invalid Transformer route identity"]
            field = "active_attention_head_fraction"
            if (any(type(row[field]) not in {int, float} or row[field] != 1.0 for row in rows)
                    or type(summary.get(field)) not in {int, float} or summary[field] != 1.0):
                return ["dense Transformer attention activity must be 1.0"]
    if protocol == "moe_wikitext2":
        resolved = documents.get("resolved.toml", {})
        cat = resolved.get("CAT")
        control = resolved.get("control")
        optimizer = resolved.get("optimizer")
        if (not isinstance(optimizer, dict) or not isinstance(optimizer.get("rule"), str) or optimizer.get("rule") not in
                {"sgd", "momentum", "adamw", "conditional_adam"}
                or (cat is not None and (not isinstance(cat, dict) or type(cat.get("enabled")) is not bool))
                or (cat is not None and cat["enabled"] and control is not None)
                or (cat is not None and not cat["enabled"] and set(cat) != {"enabled"})
                or ((cat is None or not cat["enabled"]) and
                    (not isinstance(control, dict) or not isinstance(control.get("kind"), str)
                     or control.get("kind") not in {"baseline_torch", "baseline_cpp"}
                     or (control.get("kind") == "baseline_cpp" and control.get("compute_level") != "cpp_kernel")
                     or (control.get("kind") == "baseline_torch" and "compute_level" in control)))):
            return ["resolved.toml has invalid MoE route identity"]
        all_four = (cat is None or not cat["enabled"]) and optimizer["rule"] == "conditional_adam"
        assignments = 8 if all_four else 4
        fraction = 1.0 if all_four else 0.5
        if any(row["token_count"] > (2**63 - 1) // 8
               or row["expert_token_assignments"] != assignments * row["token_count"]
               or type(row["active_expert_route_fraction"]) not in {int, float}
               or not 0 <= row["active_expert_route_fraction"] <= 1
               or not math.isclose(row["active_expert_route_fraction"], fraction, rel_tol=1e-12, abs_tol=1e-12)
               for row in rows):
            return ["language activity has invalid MoE route counts or fraction"]
    for name in fractions:
        values = [row[name] for row in rows if row[name] is not None]
        if (name not in summary or any(type(value) not in {int, float} for value in values)
                or (protocol == "transformer_wikitext2" and name in fractions[2:] and values)
                or (protocol == "moe_wikitext2" and name in fractions[3:] and len(values) != len(rows))):
            return [f"language activity has invalid {name}"]
        actual = summary[name]
        if len(values) != len(rows):
            if actual is not None:
                return [f"language activity summary mismatch: {name}"]
            continue
        if type(actual) not in {int, float}:
            return [f"language activity summary mismatch: {name}"]
        try:
            numbers = [float(value) for value in values]
            actual_number = float(actual)
            if any(not math.isfinite(value) or value < 0 or (name in fractions[:5] and value > 1)
                   for value in (*numbers, actual_number)):
                return [f"language activity has invalid {name}"]
            expected = math.fsum(value / len(numbers) for value in numbers)
        except OverflowError:
            return [f"language activity has invalid {name}"]
        if not math.isfinite(expected) or not math.isclose(actual_number, expected, rel_tol=1e-12, abs_tol=1e-12):
            return [f"language activity summary mismatch: {name}"]
    if protocol == "moe_wikitext2":
        metrics = documents.get("metrics.jsonl")
        if not isinstance(metrics, (list, _JsonlRows)):
            return ["MoE activity metrics are missing"]
        moe_fields = fractions[2:]
        activity_metrics = [row for row in metrics if row.get("row_type") == "step_diagnostic"
                            and any(name in row for name in moe_fields)]
        if (len(activity_metrics) != len(rows)
                or any(type(metric.get("global_step")) is not int or metric["global_step"] != index
                       or any(type(metric.get(name)) not in {int, float} or metric[name] != rows[index][name]
                              for name in moe_fields)
                       for index, metric in enumerate(activity_metrics))):
            return ["MoE activity metrics do not match the confirmed prefix"]
    return []


def _mnist_model_digest_errors(documents: Mapping[str, Any], protocol: str) -> list[str]:
    """Check MNIST route budgets and the final confirmed model digest."""
    import sys
    from types import SimpleNamespace
    from cat.common import CATConfigurationError
    from cat.selectors.base import resolve_coordinate_budget

    resolved = documents["resolved.toml"]
    use_case = resolved.get("use_case")
    names = {"mnist_linear": "linear_mnist", "mnist_mlp": "mnist_mlp", "mnist_convnet": "mnist_convnet",
             "fashion_linear": "fashion_linear", "fashion_mlp": "fashion_mlp", "fashion_convnet": "fashion_convnet",
             "cifar10_resnet18": "cifar10_resnet18"}
    label = "MNIST" if protocol.startswith("mnist_") else "vision"
    if not isinstance(use_case, dict) or use_case.get("name") != names[protocol]:
        return [f"{label} route identity is invalid"]
    cat = resolved.get("CAT")
    control = resolved.get("control")
    if cat is None or isinstance(cat, dict) and cat.get("enabled") is False:
        if (cat is not None and set(cat) != {"enabled"}) or not isinstance(control, dict) or control.get("kind") not in {"baseline_torch", "baseline_cpp"}:
            return [f"{label} dense route identity is invalid"]
        full = True
    elif isinstance(cat, dict) and cat.get("enabled") is True and control is None:
        steps = documents["steps.jsonl"]
        if not steps:
            return [f"{label} candidate evidence is missing"]
        candidate = steps[0].get("realised_candidate_coordinate_count")
        forced = steps[0].get("realised_forced_coordinate_count")
        if type(candidate) is not int or not 0 < candidate <= sys.maxsize or type(forced) is not int or forced < 0:
            return [f"{label} candidate evidence is invalid"]
        first_active = steps[0].get("realised_active_coordinate_count")
        first_dormant = steps[0].get("realised_dormant_coordinate_count")
        inclusive_candidate_domain = (
            type(first_active) is int
            and type(first_dormant) is int
            and first_active + first_dormant == candidate
        )
        for row in steps:
            active = row.get("realised_active_coordinate_count")
            dormant = row.get("realised_dormant_coordinate_count")
            selected = row.get("realised_selected_candidate_coordinate_count")
            if (type(row.get("realised_candidate_coordinate_count")) is not int
                    or row["realised_candidate_coordinate_count"] != candidate
                    or type(row.get("realised_forced_coordinate_count")) is not int
                    or row["realised_forced_coordinate_count"] != forced):
                return [f"{label} candidate evidence is inconsistent"]
            total = candidate if inclusive_candidate_domain else candidate + forced
            if ((active is not None and (type(active) is not int or not forced <= active <= total))
                    or (dormant is not None and (type(dormant) is not int or not 0 <= dormant <= total))
                    or (active is None and selected is not None)
                    or (active is not None and (type(selected) is not int or selected != active - forced))
                    or (active is not None and dormant is not None and active + dormant != total)):
                return [f"{label} candidate evidence is inconsistent"]
            ratio = row.get("functional_active_ratio")
            expected_ratio = None if active is None else active / float(total)
            if ratio != expected_ratio:
                return [f"{label} functional activity ratio is inconsistent"]
        geometry = SimpleNamespace(candidate_indices=range(candidate))
        try:
            budget = resolve_coordinate_budget(geometry, cat.get("active_ratio"), cat.get("active_count"))
        except CATConfigurationError:
            return [f"{label} candidate budget is invalid"]
        full = budget == candidate
    else:
        return [f"{label} route identity is invalid"]
    if full:
        final_quality = documents["summary.json"].get("final_quality")
        digest = final_quality.get("model_state_sha256") if isinstance(final_quality, dict) else None
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            return [f"{label} final model digest is missing or invalid"]
    return []


def _cifar_sampling_setup_errors(documents: Mapping[str, Any], provenance: Any) -> list[str]:
    """Check CIFAR setup facts against the resolved configuration and resources check."""

    resolved = documents.get("resolved.toml", {})
    data = resolved.get("data", {}) if isinstance(resolved, Mapping) else {}
    protocol = resolved.get("protocol", {}) if isinstance(resolved, Mapping) else {}
    training = resolved.get("training", {}) if isinstance(resolved, Mapping) else {}
    subset = data.get("subset") if isinstance(data, Mapping) else None
    examples = 50000 if subset is None else subset.get("train_examples") if isinstance(subset, Mapping) else None
    batch_size = data.get("batch_size") if isinstance(data, Mapping) else None
    epochs = training.get("epochs") if isinstance(training, Mapping) else None
    maximum = training.get("max_steps") if isinstance(training, Mapping) else None
    policy = protocol.get("sampler") if isinstance(protocol, Mapping) else None
    draws = protocol.get("draws_per_epoch") if isinstance(protocol, Mapping) else None
    setup = provenance.get("cifar_sampling_setup") if isinstance(provenance, Mapping) else None
    if (type(examples) is not int or not 1 <= examples <= 50000
            or type(batch_size) is not int or batch_size <= 0
            or type(epochs) is not int or epochs <= 0
            or type(maximum) is not int or maximum < 0
            or policy not in {"uniform", "loss_prioritised"}
            or (policy == "loss_prioritised" and (type(draws) is not int or draws <= 0))
            or not isinstance(setup, Mapping)):
        return ["CIFAR sampling setup or resolved configuration is missing or invalid"]
    if setup.get("policy") != policy or setup.get("boundary") != "host work and completed device operations":
        return ["CIFAR sampling setup policy or boundary disagrees with the resolved configuration"]
    image = setup.get("image_label")
    ids = setup.get("stable_ids")
    augmentation = setup.get("augmentation_plan")
    seeds = setup.get("seed_table")
    if any(not isinstance(section, Mapping) for section in (image, ids, augmentation, seeds)):
        return ["CIFAR sampling setup sections are missing or invalid"]
    if (type(image.get("image_bytes")) is not int or image["image_bytes"] != examples * 3072
            or type(image.get("label_bytes")) is not int or image["label_bytes"] != examples * 8
            or type(image.get("bytes")) is not int or image["bytes"] != examples * 3080
            or type(ids.get("bytes")) is not int or ids["bytes"] != examples * 8
            or type(augmentation.get("bytes")) is not int or augmentation["bytes"] != epochs * examples * 3
            or image.get("transfer_occurred") is not True or ids.get("transfer_occurred") is not True
            or augmentation.get("transfer_occurred") is not False):
        return ["CIFAR sampling setup byte counts or transfer facts are inconsistent"]
    timed = {"image_label": image, "stable_ids": ids, "augmentation_plan": augmentation}
    if policy == "uniform":
        if seeds != {"status": "not_applicable"}:
            return ["CIFAR uniform sampling seed table must be not applicable"]
    else:
        if (seeds.get("status") != "measured" or type(seeds.get("epochs")) is not int
                or seeds["epochs"] != epochs or type(seeds.get("draws_per_epoch")) is not int
                or seeds["draws_per_epoch"] != draws or type(seeds.get("bytes")) is not int
                or seeds["bytes"] != epochs * draws * 8 or seeds.get("transfer_occurred") is not True):
            return ["CIFAR sampling seed table dimensions or transfer facts are inconsistent"]
        timed["seed_table"] = seeds
    recorded = setup.get("measurement_errors")
    fields = {"code", "global_step", "field", "expected", "observed", "message"}
    if (not isinstance(recorded, list) or any(not isinstance(error, Mapping) or set(error) != fields
            or error.get("code") != "cifar_setup_timing" or error.get("global_step") is not None
            or error.get("expected") != "finite non-negative elapsed seconds"
            or not isinstance(error.get("field"), str)
            or not isinstance(error.get("observed"), str) or not isinstance(error.get("message"), str)
            for error in recorded)):
        return ["CIFAR sampling timing errors are malformed"]
    expected_fields = set()
    for name, section in timed.items():
        if "elapsed_seconds" not in section:
            return [f"CIFAR sampling {name} elapsed_seconds is missing"]
        elapsed = section.get("elapsed_seconds")
        if elapsed is None:
            expected_fields.add(f"{name}.elapsed_seconds")
        elif type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            return ["CIFAR sampling setup elapsed time is invalid"]
    actual_fields = [error.get("field") for error in recorded]
    if len(actual_fields) != len(expected_fields) or set(actual_fields) != expected_fields:
        return ["CIFAR sampling timing errors do not match unavailable elapsed times"]
    summary = documents.get("summary.json", {})
    checks = summary.get("checks", {}) if isinstance(summary, Mapping) else {}
    resources = checks.get("resources", {}) if isinstance(checks, Mapping) else {}
    resource_errors = resources.get("errors") if isinstance(resources, Mapping) else None
    if (not isinstance(resource_errors, list) or resources.get("state") not in {"ok", "error"}
            or any(resource_errors.count(error) != 1 for error in recorded)
            or any(isinstance(error, Mapping) and error.get("code") == "cifar_setup_timing"
                   and error not in recorded for error in resource_errors)
            or (bool(resource_errors) != (resources.get("state") == "error"))):
        return ["CIFAR sampling setup errors disagree with the resources check"]
    return []


def _ordinary_evidence_errors(root: Path, required: Sequence[str], *, terminal: bool,
                              completed_global_step: int | None = None,
                              provenance: Mapping[str, Any] | None = None) -> list[str]:
    """Check ordinary result paths and readable structured evidence inside the result root."""

    def reject_nonfinite(value: str) -> None:
        """Return the reject nonfinite result for the supplied inputs."""
        raise ValueError(f"non-finite JSON value: {value}")

    errors: list[str] = []
    documents: dict[str, Any] = {}
    anchored = Path(_normal_path_text(str(root.resolve())))
    required_paths = tuple(dict.fromkeys((*ordinary_required_artifacts(), *required)))
    protocol_roots = {"snapshots", "shots", "embedding_bytes", "federated_bytes", "language_activity"}
    allowed_roots = {PureWindowsPath(path).parts[0] for path in required_paths
                     if path.endswith("/") and PureWindowsPath(path).parts
                     and PureWindowsPath(path).parts[0] in protocol_roots}
    allowed_files = {path for path in required_paths if not path.endswith("/")}
    allowed_parents = {parent.as_posix() for path in allowed_files
                       for parent in PurePosixPath(path).parents if parent.as_posix() != "."}
    mandatory = set(ordinary_required_artifacts())
    for relative in required_paths:
        parts = PureWindowsPath(relative).parts
        if relative not in mandatory and (not parts or parts[0] not in allowed_roots):
            errors.append(f"out-of-contract required artifact: {relative}")
    try:
        for current, directories, files in os.walk(_os_path(root), followlinks=False, onerror=_raise_walk_error):
            for name in (*directories, *files):
                path = Path(_normal_path_text(os.path.join(current, name)))
                relative = path.relative_to(anchored).as_posix()
                if not Path(_normal_path_text(str(path.resolve()))).is_relative_to(anchored):
                    errors.append(f"artifact escapes result: {relative}")
                elif (relative in {"section_trace.jsonl", ARTIFACT_HASHES_FILENAME}
                      or relative.split("/", 1)[0] in {"timing", "gpu_time", "flop_counting", "profiler", "cat_runtime"}):
                    errors.append(f"forbidden ordinary artifact exists: {relative}")
                elif "/" not in relative and relative not in mandatory and relative not in allowed_roots:
                    errors.append(f"out-of-contract ordinary artifact exists: {relative}")
                elif (relative.split("/", 1)[0] not in allowed_roots
                      and relative not in allowed_files and relative not in allowed_parents):
                    errors.append(f"out-of-contract ordinary artifact exists: {relative}")
    except (OSError, ValueError, RuntimeError) as exc:
        errors.append(f"ordinary result directory is unreadable: {exc}")
    if errors:
        return errors
    for relative in required_paths:
        if not terminal and relative in {STATUS_FILENAME, PROVENANCE_FILENAME}:
            continue
        windows = PureWindowsPath(relative)
        posix = PurePosixPath(relative)
        if (not relative or windows.drive or windows.root or posix.root
                or ".." in windows.parts or ".." in posix.parts):
            errors.append(f"invalid required artifact path: {relative}")
            continue
        path = root.joinpath(*windows.parts)
        if not Path(_normal_path_text(str(path.resolve()))).is_relative_to(anchored):
            errors.append(f"required artifact escapes result: {relative}")
            continue
        if relative.endswith("/"):
            if not _path_is_dir(path):
                errors.append(f"required artifact root is missing: {relative}")
            continue
        if not _path_is_file(path):
            errors.append(f"required artifact is missing: {relative}")
            continue
        try:
            if path.suffix == ".toml":
                with open(_os_path(path), "rb") as stream:
                    documents[relative] = tomllib.load(stream)
            elif path.suffix == ".json":
                with open(_os_path(path), encoding="utf-8") as stream:
                    value = json.load(stream, parse_constant=reject_nonfinite)
                documents[relative] = value
                if relative in {"summary.json", STATUS_FILENAME, PROVENANCE_FILENAME,
                                "language_activity/summary.json"} and not isinstance(value, dict):
                    raise ValueError("expected a JSON object")
            elif path.suffix == ".jsonl":
                if relative in {"steps.jsonl", "metrics.jsonl"}:
                    rows = _JsonlRows(path, parse_constant=reject_nonfinite)
                    rows.validate()
                else:
                    with open(_os_path(path), encoding="utf-8") as stream:
                        rows = []
                        for line in stream:
                            row = json.loads(line, parse_constant=reject_nonfinite)
                            if not isinstance(row, dict):
                                raise ValueError("expected a JSON object per line")
                            rows.append(row)
                documents[relative] = rows
                if relative in {"steps.jsonl", "language_activity/step_activity.jsonl"} and not rows:
                    raise ValueError("expected at least one JSON row")
            else:
                with open(_os_path(path), "rb") as stream:
                    stream.read(1)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"required artifact is unreadable or malformed: {relative}: {exc}")
    if errors:
        return errors
    checkpoints = [row for row in documents.get("metrics.jsonl", ()) if row.get("row_type") == "checkpoint"]
    snapshot_index = documents.get("snapshots/index.json")
    heldout_snapshot_index = (
        isinstance(snapshot_index, dict)
        and snapshot_index.get("format_version") == "cat_heldout_snapshot_index_v1"
        and isinstance(snapshot_index.get("snapshots"), list)
    )
    valid_snapshot_index = (
        isinstance(snapshot_index, dict)
        and (
            snapshot_index.get("format") == "cat_snapshot_index"
            or heldout_snapshot_index
        )
        and isinstance(snapshot_index.get("snapshots"), list)
    )
    checkpoint_snapshots = (
        snapshot_index["snapshots"] if heldout_snapshot_index else
        [row for row in snapshot_index["snapshots"]
         if isinstance(row, dict)
         and "checkpoint" in str(row.get("evaluation_role", "")).lower()]
        if valid_snapshot_index else []
    )
    resolved_use_case = documents.get("resolved.toml", {}).get("use_case", {})
    protocol = resolved_use_case.get("protocol_id") if isinstance(resolved_use_case, Mapping) else None
    strict_snapshot_protocol = protocol not in {
        "bert_glue_full", "bert_glue_houlsby_peft", "heldout_linear_mnist", None, "other_protocol",
    } and (
        valid_snapshot_index
        or any(isinstance(row, Mapping) and row.get("path") for row in checkpoints)
    )
    if (checkpoint_snapshots and not checkpoints and strict_snapshot_protocol):
        errors.append("metrics.jsonl has no checkpoint row for the retained snapshot index")
    if checkpoints and strict_snapshot_protocol:
        index_path = root / "snapshots" / "index.json"
        try:
            with open(_os_path(index_path), encoding="utf-8") as stream:
                index = json.load(stream, parse_constant=reject_nonfinite)
            indexed = index.get("snapshots") if isinstance(index, dict) else None
            index_is_heldout = (
                isinstance(index, dict)
                and index.get("format_version") == "cat_heldout_snapshot_index_v1"
            )
            if (not isinstance(index, dict)
                    or (index.get("format") != "cat_snapshot_index" and not index_is_heldout)
                    or not isinstance(indexed, list)):
                raise ValueError("invalid snapshot index")
            if checkpoint_snapshots and not heldout_snapshot_index:
                indexed = [row for row in indexed
                           if isinstance(row, dict)
                           and "checkpoint" in str(row.get("evaluation_role", "")).lower()]
            if (len(indexed) != len(checkpoints)
                    or {row.get("checkpoint_id") for row in indexed}
                    != {row.get("checkpoint_id") for row in checkpoints}):
                raise ValueError("snapshot index and checkpoint metrics must match one to one")
            for checkpoint in checkpoints:
                matches = [row for row in indexed if isinstance(row, dict)
                           and row.get("checkpoint_id") == checkpoint.get("checkpoint_id")]
                if len(matches) != 1:
                    raise ValueError("checkpoint ID has no unique indexed snapshot")
                snapshot = matches[0]
                path = checkpoint.get("path")
                digest = checkpoint.get("sha256")
                if (not isinstance(path, str) or not path or PurePosixPath(path).is_absolute()
                        or PureWindowsPath(path).is_absolute() or ".." in PurePosixPath(path).parts
                        or PurePosixPath(path).parts[0] != "snapshots"
                        or snapshot.get("path") != path or snapshot.get("sha256") != digest
                        or snapshot.get("completed_global_step", snapshot.get("step")) != checkpoint.get("completed_global_step")
                        or snapshot.get("cumulative_training_wall_time_seconds_at_checkpoint") != checkpoint.get("cumulative_training_wall_time_seconds_at_checkpoint")):
                    raise ValueError("snapshot completion checkpoint identity differs from snapshot index")
                target = root / path
                if (not target.resolve().is_relative_to((root / "snapshots").resolve())
                        or not _path_is_file(target) or sha256_file(target) != digest):
                    raise ValueError("checkpoint snapshot file is missing or has a wrong digest")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            errors.append(f"checkpoint snapshot identity is invalid: {exc}")
    if errors:
        return errors
    use_case = documents.get("resolved.toml", {}).get("use_case")
    protocol = use_case.get("protocol_id") if isinstance(use_case, dict) else None
    if not isinstance(protocol, str) or not protocol:
        return ["resolved.toml lacks protocol identity"]
    summary = documents.get("summary.json", {})
    checks = summary.get("checks", {}) if isinstance(summary, Mapping) else {}
    gpu_check = checks.get("gpu_time", {}) if isinstance(checks, Mapping) else {}
    if not isinstance(gpu_check, Mapping):
        gpu_check = {}
    gpu_errors = gpu_check.get("errors", ())
    if not isinstance(gpu_errors, list):
        gpu_errors = ()
    training_rows = (row for row in documents.get("steps.jsonl", ())
                     if row.get("row_type") != "protocol_work")
    for physical_step, row in enumerate(training_rows):
        values = []
        if "step_gpu_ms" in row:
            values.append(("step_gpu_ms", row["step_gpu_ms"]))
        sections = row.get("section_gpu_ms")
        if isinstance(sections, Mapping):
            values.extend((f"section_gpu_ms.{name}", value) for name, value in sections.items())
        for field, value in values:
            if value is not None:
                continue
            if (gpu_check.get("state") != "error" or not any(
                    isinstance(error, Mapping)
                    and set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
                    and error.get("code") == "gpu_time_not_finite"
                    and error.get("global_step") == physical_step and error.get("field") == field
                    and error.get("observed") in {"nan", "inf", "-inf"}
                    and error.get("expected") == "finite nonnegative duration"
                    for error in gpu_errors)):
                errors.append("null GPU duration lacks matching measurement evidence")
    if protocol == "federated_cifar10_resnet18":
        summary = documents.get("federated_bytes/summary.json")
        rows = summary.get("replay_parameter_digests") if isinstance(summary, Mapping) else None
        protocol_rows = [row for row in documents.get("steps.jsonl", ())
                         if row.get("row_type") == "protocol_work"]
        if any(row.get("gpu_time_error") for row in protocol_rows):
            ordinary_summary = documents.get("summary.json", {})
            if (gpu_check.get("state") != "error" or not gpu_errors
                    or ordinary_summary.get("protocol_gpu_time_ms") is not None
                    or ordinary_summary.get("training_gpu_time_ms") is not None):
                errors.append("protocol GPU timing error lacks matching summary evidence")
        if not isinstance(rows, list) or len(rows) != 4 * len(protocol_rows) or not rows:
            errors.append("federated replay digest rows are missing or incomplete")
        else:
            prefixes = [0, 0, 0, 0]
            for position, row in enumerate(rows):
                client, round_id = position % 4, position // 4
                required_fields = {"round_id", "client_id", "local_step", "client_local_prefix",
                                   "client_parameter_sha256", "replay_parameter_sha256", "equal"}
                if not isinstance(row, Mapping) or set(row) != required_fields:
                    errors.append("federated replay digest row has invalid fields")
                    break
                prefix, local = row["client_local_prefix"], row["local_step"]
                digests = (row["client_parameter_sha256"], row["replay_parameter_sha256"])
                if (row["round_id"] != round_id or row["client_id"] != client
                        or type(prefix) is not int or prefix < prefixes[client]
                        or (local is None and prefix != prefixes[client])
                        or (local is not None and (type(local) is not int or local + 1 != prefix
                                                   or prefix <= prefixes[client]))
                        or row["equal"] is not True
                        or any(not isinstance(value, str) or len(value) != 64
                               or any(char not in "0123456789abcdef" for char in value)
                               for value in digests)
                        or digests[0] != digests[1]):
                    errors.append("federated replay digest identities are invalid")
                    break
                prefixes[client] = prefix
    else:
        if terminal:
            completed_global_step = documents[STATUS_FILENAME].get("completed_global_step")
            provenance = documents[PROVENANCE_FILENAME]
        if protocol == "cifar10_loss_sampling":
            errors.extend(_cifar_sampling_setup_errors(documents, provenance))
        try:
            resolved_digest = sha256_file(root / "resolved.toml")
        except OSError as exc:
            return [f"resolved.toml is unreadable: {exc}"]
        source_config = provenance.get("source_config") if isinstance(provenance, Mapping) else None
        errors.extend(_nonfederated_root_evidence_errors(documents, completed_global_step,
                                                         resolved_digest, source_config))
        if protocol in {"mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear", "fashion_mlp",
                        "fashion_convnet", "cifar10_resnet18"}:
            errors.extend(_mnist_model_digest_errors(documents, protocol))
        if protocol in {"bert_glue_full", "bert_glue_houlsby_peft"}:
            index = documents.get("snapshots/index.json")
            rows = index.get("snapshots") if isinstance(index, dict) else None
            if (not isinstance(index, dict) or index.get("format") != "cat_snapshot_index"
                    or not isinstance(rows, list)):
                errors.append("GLUE snapshot index has invalid format or rows")
            elif type(completed_global_step) is not int or any(
                not isinstance(row, dict)
                or any(type(row.get(field)) is not int for field in
                       ("step", "completed_global_step"))
                or not 0 < row["step"] <= completed_global_step + 1
                or row["completed_global_step"] != row["step"]
                for row in rows
            ):
                errors.append("GLUE snapshot index does not match the confirmed prefix")
        if protocol in {"transformer_wikitext2", "moe_wikitext2"} and type(completed_global_step) is int:
            errors.extend(_language_evidence_errors(documents, protocol, completed_global_step))
    return errors


def finalize_ordinary_completed_result(
    result_dir: str | Path,
    *,
    metadata: OrdinaryTerminalMetadata,
    required_artifacts: Sequence[str],
    completed_global_step: int,
    provenance_updates: Mapping[str, Any] | None = None,
    evidence_errors: Sequence[str] = (),
) -> OrdinaryResultStatus:
    """Write provenance and terminal status after checking required evidence."""

    root = Path(result_dir)
    provenance = dict(metadata.provenance)
    provenance.update(provenance_updates or {})
    provenance.setdefault("process_end_unix_ns", time.time_ns())
    errors = [*_ordinary_evidence_errors(root, required_artifacts, terminal=False,
                                         completed_global_step=completed_global_step,
                                         provenance=provenance), *evidence_errors]
    write_provenance(root, provenance)
    if errors:
        return _finalize_ordinary_status(
            root,
            metadata.status,
            state="failed",
            completed_global_step=completed_global_step,
            failure_stage="output",
            exception=ValueError("ordinary completion invalid artefact(s): " + ", ".join(errors)),
        )
    return _finalize_ordinary_status(
        root,
        metadata.status,
        state="completed",
        completed_global_step=completed_global_step,
    )


def finalize_ordinary_failed_result(
    result_dir: str | Path,
    *,
    status: OrdinaryResultStatus,
    exception: BaseException | None,
    failure_stage: FailureStage,
    completed_global_step: int | None = None,
    failed_section: str | None = None,
    interrupted: bool = False,
    execution_report: Mapping[str, Any] | None = None,
) -> OrdinaryResultStatus:
    """Write a failed v1.8 ordinary terminal status for partial evidence."""

    if execution_report is not None:
        write_json_atomic(
            Path(result_dir) / "summary.json",
            {
                "format_version": "cat_ordinary_summary_v1p8",
                "trajectory_kind": "ordinary_training",
                "execution_checks": {"cat": dict(execution_report)},
            },
        )
    return _finalize_ordinary_status(
        result_dir,
        status,
        state="interrupted" if interrupted else "failed",
        completed_global_step=completed_global_step,
        failure_stage=failure_stage,
        failed_section=failed_section,
        exception=exception,
    )


def verify_ordinary_reusable_or_block(
    result_dir: str | Path,
    *,
    expected_digest: str,
    expected_execution_identity: Mapping[str, Any],
    required_artifacts: Sequence[str],
    expected_result_path: str | None = None,
) -> Path:
    """Reuse exact complete ordinary evidence or raise a human-review blocker."""

    root = Path(result_dir)
    reasons = _ordinary_evidence_errors(root, required_artifacts, terminal=True)
    if reasons:
        raise ExistingResultError(f"Existing result requires human review: {root.as_posix()}\n  - " + "\n  - ".join(reasons))
    try:
        status = load_ordinary_status(root)
    except ExistingResultError as exc:
        raise ExistingResultError(f"{root}: {exc}") from exc
    if status.state != "completed":
        reasons.append(f"state is {status.state!r}, not 'completed'")
    resolved = root / "resolved.toml"
    if not _path_is_file(resolved) or sha256_file(resolved) != expected_digest:
        reasons.append("resolved.toml is missing or stale")

    provenance_path = root / PROVENANCE_FILENAME
    try:
        with open(_os_path(provenance_path), encoding="utf-8") as stream:
            provenance = json.load(stream)
    except (FileNotFoundError, json.JSONDecodeError):
        provenance = {}
        reasons.append("provenance.json is missing or malformed")
    if not isinstance(provenance, dict):
        provenance = {}
        reasons.append("provenance.json must be an object")
    recorded_identity = provenance.get("execution_identity")
    if recorded_identity != dict(expected_execution_identity):
        recorded = recorded_identity if isinstance(recorded_identity, Mapping) else {}
        identity_fields = sorted(
            key
            for key in set(recorded) | set(expected_execution_identity)
            if recorded.get(key) != expected_execution_identity.get(key)
        )
        detail = ", ".join(identity_fields) if identity_fields else "unknown fields"
        reasons.append(f"execution identity mismatch fields: {detail}")
    if provenance.get("resolved_toml_sha256") != expected_digest:
        reasons.append("resolved.toml provenance digest mismatch")
    if expected_result_path is not None and provenance.get("result_path") != expected_result_path:
        reasons.append("result_path does not identify the reserved result directory")

    if reasons:
        joined = "\n  - ".join(reasons)
        raise ExistingResultError(
            f"Existing result requires human review: {root.as_posix()}\n  - {joined}"
        )
    return root


def verify_diagnostic_reusable_or_block(
    result_dir: str | Path,
    *,
    expected_digest: str,
    expected_execution_identity: Mapping[str, Any],
    required_artifacts: Sequence[str],
    expected_result_path: str | None = None,
) -> Path:
    """Reuse exact complete direct diagnostic evidence or raise a blocker."""

    root = Path(result_dir)
    reasons: list[str] = []
    try:
        status = load_diagnostic_status(root)
    except ExistingResultError as exc:
        raise ExistingResultError(f"{root}: {exc}") from exc
    if status.state != "completed":
        reasons.append(f"state is {status.state!r}, not 'completed'")
    resolved = root / "resolved.toml"
    if not _path_is_file(resolved) or sha256_file(resolved) != expected_digest:
        reasons.append("resolved.toml is missing or stale")

    provenance_path = root / PROVENANCE_FILENAME
    try:
        with open(_os_path(provenance_path), encoding="utf-8") as stream:
            provenance = json.load(stream)
    except (FileNotFoundError, json.JSONDecodeError):
        provenance = {}
        reasons.append("provenance.json is missing or malformed")
    recorded_identity = provenance.get("execution_identity")
    if recorded_identity != dict(expected_execution_identity):
        reasons.append("code/lock/native/data/GPU_env execution identity mismatch")
    if expected_result_path is not None and provenance.get("result_path") != expected_result_path:
        reasons.append("result_path does not identify the reserved result directory")

    try:
        inventory = load_artifact_hashes(root)
    except ExistingResultError as exc:
        inventory = ()
        reasons.append(str(exc))
    by_path = {item.path: item for item in inventory}
    required = tuple(dict.fromkeys(required_artifacts))
    actual_files = _actual_relative_files(root)
    allowed_files = {STATUS_FILENAME, ARTIFACT_HASHES_FILENAME, *by_path}
    for relative in sorted(actual_files - allowed_files):
        reasons.append(f"unlisted artifact file exists: {relative}")
    for prefix in ("timing", "gpu_time", "flop_counting", "profiler"):
        if _path_is_dir(root / prefix):
            reasons.append(f"forbidden product directory exists: {prefix}")
    for relative in required:
        row = by_path.get(relative)
        if row is None:
            reasons.append(f"required artifact is not hashed: {relative}")
            continue
        artifact = root / relative
        if not _path_is_file(artifact):
            reasons.append(f"required artifact is missing: {relative}")
            continue
        if os.stat(_os_path(artifact)).st_size != row.byte_length or sha256_file(artifact) != row.sha256:
            reasons.append(f"artifact hash mismatch: {relative}")
    for item in inventory:
        artifact = root / item.path
        if not _path_is_file(artifact):
            reasons.append(f"hashed artifact is missing: {item.path}")
        elif os.stat(_os_path(artifact)).st_size != item.byte_length or sha256_file(artifact) != item.sha256:
            reasons.append(f"hashed artifact is stale: {item.path}")

    if reasons:
        joined = "\n  - ".join(reasons)
        raise ExistingResultError(
            f"Existing result requires human review: {root.as_posix()}\n  - {joined}"
        )
    return root


def _strict_identity_value(value: Any) -> Any:
    """Return a closed JSON identity value or reject unsupported state."""

    if hasattr(value, "__dataclass_fields__"):
        return _strict_identity_value(asdict(value))
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "bytes_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
        }
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExistingResultError("identity state contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ExistingResultError("identity state mapping keys must be strings")
            result[key] = _strict_identity_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_strict_identity_value(item) for item in value]
    raise ExistingResultError(
        f"identity state contains unsupported value type {type(value).__name__}"
    )


def _state_digest(state: Mapping[str, Any] | None) -> str | None:
    """Implement the state digest operation for the supplied inputs."""
    if state is None:
        return None
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode("utf-8") + b"\0")
        try:
            import torch

            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
                descriptor = f"{tensor.dtype}|{tuple(tensor.shape)}".encode("utf-8")
                digest.update(descriptor + b"\0")
                digest.update(tensor.numpy().tobytes(order="C"))
                continue
        except ImportError as exc:  # pragma: no cover - torch is a project dependency
            raise ExistingResultError(
                "state digest requires tensor support"
            ) from exc
        digest.update(json.dumps(_strict_identity_value(value), sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _heldout_model_state_sha256(state: Mapping[str, Any]) -> str:
    """Return the exact digest used by held-out model snapshot records."""

    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(cpu.dtype).encode("utf-8"))
        digest.update(b"\0")
        for dimension in cpu.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        digest.update(cpu.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _json_evidence_digest(value: Any) -> str:
    """Return a stable digest for JSON-shaped snapshot evidence."""

    return hashlib.sha256(
        json.dumps(_snapshot_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _snapshot_json_value(value: Any) -> Any:
    """Validate and normalise one JSON-shaped scientific evidence value."""

    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("scientific snapshot evidence must be finite")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ValueError("scientific snapshot evidence keys must be non-empty strings")
            result[key] = _snapshot_json_value(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_snapshot_json_value(item) for item in value]
    raise TypeError(f"unsupported scientific snapshot evidence type: {type(value).__name__}")


def write_scientific_snapshot(
    result_dir: str | Path,
    *,
    name: str,
    step: int,
    epoch: int | str,
    producer_result: str,
    producer_config: str,
    producer_resolved_toml_sha256: str,
    scientific_state: Mapping[str, Any],
    evaluation_role: str,
) -> SnapshotEntry:
    """Write one immutable tensor-faithful scientific snapshot; never resume state."""

    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or PurePosixPath(name).parts != (name,)
        or PureWindowsPath(name).parts != (name,)
    ):
        raise ValueError("scientific snapshot name must be one safe path component")
    forbidden = {
        "optimizer",
        "optimizer_state",
        "scheduler",
        "scaler",
        "dataloader",
        "iterator",
        "rng",
        "rng_state",
        "resume_state",
    }
    present = sorted(forbidden & set(scientific_state))
    if present:
        raise ValueError(f"scientific snapshots may not contain resume state: {present}")
    model_state = scientific_state.get("model_state")
    if not isinstance(model_state, Mapping):
        raise ValueError("scientific snapshots require a model_state mapping")
    estimator_state = scientific_state.get("estimator_state")
    if estimator_state is not None and not isinstance(estimator_state, Mapping):
        raise ValueError("estimator_state must be a mapping when present")
    active_selection_history = scientific_state.get(
        "active_selection_history",
        {"status": "not_applicable", "reason": "not_provided"},
    )
    if type(step) is not int or step < 0:
        raise ValueError("scientific snapshot step must be a non-negative integer")
    if type(epoch) not in {int, str} or (type(epoch) is str and not epoch):
        raise ValueError("scientific snapshot epoch must be an integer or non-empty string")
    for field, value in (
        ("producer_result", producer_result),
        ("producer_config", producer_config),
        ("evaluation_role", evaluation_role),
    ):
        if type(value) is not str or not value:
            raise ValueError(f"scientific snapshot {field} must be a non-empty string")
    if (
        type(producer_resolved_toml_sha256) is not str
        or len(producer_resolved_toml_sha256) != 64
        or any(character not in "0123456789abcdef" for character in producer_resolved_toml_sha256)
    ):
        raise ValueError("scientific snapshot producer digest must be lowercase SHA-256")
    _snapshot_json_value(active_selection_history)
    counters = scientific_state.get("counters", {})
    if not isinstance(counters, Mapping):
        raise ValueError("scientific snapshot counters must be a mapping")
    _snapshot_json_value(counters)
    if "schedule_metadata" in scientific_state:
        _snapshot_json_value(scientific_state["schedule_metadata"])

    import torch

    def validate_tensor_state(
        value: Mapping[str, Any],
        field: str,
        *,
        allow_scalar_metadata: bool,
    ) -> dict[str, Any]:
        """Validate tensor state against the active contract."""
        if not value or any(not isinstance(key, str) or not key for key in value):
            raise ValueError(f"{field} must contain non-empty string keys")
        for key, item in value.items():
            if isinstance(item, torch.Tensor):
                continue
            if field == "estimator_state" and key == "state" and isinstance(item, Mapping):
                validate_tensor_state(item, "estimator_state.state", allow_scalar_metadata=False)
                continue
            if allow_scalar_metadata:
                if item is None or type(item) in {str, bool, int}:
                    continue
                if type(item) is float and math.isfinite(item):
                    continue
                if isinstance(item, (Mapping, tuple, list)):
                    _snapshot_json_value(item)
                    continue
            raise ValueError(f"{field} contains an unsupported value")
        return dict(value)

    model_state_payload = validate_tensor_state(
        model_state,
        "model_state",
        allow_scalar_metadata=False,
    )
    estimator_state_payload = (
        validate_tensor_state(
            estimator_state,
            "estimator_state",
            allow_scalar_metadata=True,
        )
        if estimator_state is not None
        else None
    )

    payload = {
        "format_version": "cat_scientific_snapshot_v1",
        "name": name,
        "step": int(step),
        "evaluation_role": evaluation_role,
        "model_state": model_state_payload,
        "estimator_state": estimator_state_payload,
        "active_selection_history": active_selection_history,
        "active_selection_history_sha256": _json_evidence_digest(active_selection_history),
        "counters": dict(scientific_state.get("counters", {})),
    }
    if "schedule_metadata" in scientific_state:
        payload["schedule_metadata"] = scientific_state["schedule_metadata"]
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    relative = Path("snapshots") / f"{name}_step_{step:012d}.pt"
    path = write_atomic(Path(result_dir) / relative, buffer.getvalue())
    return SnapshotEntry(
        name=name,
        step=int(step),
        epoch=epoch,
        snapshot_epoch=int(epoch) if type(epoch) is int else int(step),
        completed_optimizer_steps=int(step),
        producer_result=str(producer_result),
        producer_config=str(producer_config),
        producer_resolved_toml_sha256=str(producer_resolved_toml_sha256),
        path=relative.as_posix(),
        byte_length=os.stat(_os_path(path)).st_size,
        sha256=sha256_file(path),
        model_state_sha256=_state_digest(model_state) or "",
        estimator_state_sha256=_state_digest(estimator_state),
        evaluation_role=evaluation_role,
    )


def write_snapshot_index(result_dir: str | Path, entries: Sequence[SnapshotEntry]) -> Path:
    """Write the explicit immutable snapshot inventory without directory scanning."""

    ordered = sorted(entries, key=lambda item: (item.step, item.name))
    if len({(item.step, item.name) for item in ordered}) != len(ordered):
        raise ValueError("snapshot names/steps must be unique")
    if len({item.path for item in ordered}) != len(ordered):
        raise ValueError("snapshot paths must be unique")
    return write_json_atomic(
        Path(result_dir) / "snapshots" / "index.json",
        {
            "format": "cat_snapshot_index",
            "snapshots": [
                {key: value for key, value in asdict(item).items() if value is not None}
                for item in ordered
            ],
        },
    )


def verify_scientific_snapshot(path: str | Path, *, expected_sha256: str) -> Path:
    """Verify an exact explicitly named producer snapshot before loading it."""

    path = Path(path)
    if not _path_is_file(path):
        raise FileNotFoundError(path)
    if sha256_file(path) != expected_sha256:
        raise ExistingResultError(f"scientific snapshot digest mismatch: {path}")
    return path

def _contained_heldout_snapshot(producer_root: Path, value: Any) -> Path:
    """Validate an indexed relative snapshot path and its resolved containment."""
    if not isinstance(value, str) or not value:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    windows = PureWindowsPath(value)
    posix = PurePosixPath(value)
    if windows.drive or windows.root or posix.root or ".." in windows.parts or ".." in posix.parts:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    try:
        root = producer_root.resolve()
        snapshot = producer_root.joinpath(*windows.parts)
        if not snapshot.resolve().is_relative_to(root):
            raise EvidenceIntegrityError("heldout snapshot mismatch")
    except (OSError, RuntimeError, ValueError) as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    return snapshot


def _heldout_index_entry(index_path: Path, *, seed: int, epoch: int,
                         resolved_digest: str, source_config: str, index_sha256: str) -> Mapping[str, Any]:
    """Validate a bound index and return its unique selected snapshot record."""

    try:
        with open(_os_path(index_path), "rb") as stream:
            index_bytes = stream.read()
        if hashlib.sha256(index_bytes).hexdigest() != index_sha256:
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        index = json.loads(index_bytes)
    except FileNotFoundError as exc:
        raise DataError("heldout snapshot missing") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    if not isinstance(index, Mapping):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    rows = index.get("snapshots")
    if (index.get("format_version") != "cat_heldout_snapshot_index_v1"
            or type(index.get("producer_seed")) is not int or index["producer_seed"] != seed
            or not _heldout_sha256(index.get("resolved_toml_sha256"))
            or index["resolved_toml_sha256"] != resolved_digest
            or not isinstance(index.get("source_config"), str) or index["source_config"] != source_config
            or not isinstance(rows, list)):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    if any(not isinstance(row, Mapping) or type(row.get("snapshot_epoch")) is not int
           or row["snapshot_epoch"] <= 0 for row in rows):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    matches = [row for row in rows if row["snapshot_epoch"] == epoch]
    if not matches:
        raise DataError("heldout snapshot missing")
    if len(matches) != 1:
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    entry = matches[0]
    if (not isinstance(entry.get("path"), str) or not entry["path"]
            or type(entry.get("byte_length")) is not int or entry["byte_length"] <= 0
            or type(entry.get("completed_optimizer_steps")) is not int
            or entry["completed_optimizer_steps"] <= 0
            or not _heldout_sha256(entry.get("sha256")) or not _heldout_sha256(entry.get("model_state_sha256"))):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    return entry


def _heldout_sha256(value: Any) -> bool:
    """Return whether a value is a hexadecimal SHA-256 digest."""
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdefABCDEF" for char in value)

def _heldout_producer_evidence(index_path: Path, index_sha256: str) -> tuple[Any, Mapping[str, Any], Any, str]:
    """Read completed producer metadata and verify its recorded index identity."""
    from .config import validate_resolved_config

    root = index_path.parent.parent
    required = (index_path, root / "status.json", root / "provenance.json", root / "resolved.toml")
    if not all(_path_is_file(path) for path in required):
        raise DataError("heldout snapshot missing")
    try:
        status = load_ordinary_status(root)
        with open(_os_path(root / "provenance.json"), encoding="utf-8") as stream:
            provenance = json.load(stream)
        resolved = root / "resolved.toml"
        with open(_os_path(resolved), "rb") as stream:
            resolved_bytes = stream.read()
        resolved_digest = hashlib.sha256(resolved_bytes).hexdigest()
        if not isinstance(provenance, Mapping) or provenance.get("resolved_toml_sha256") != resolved_digest:
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        producer_config = validate_resolved_config(tomllib.loads(resolved_bytes.decode("utf-8")), source_config=resolved)
    except FileNotFoundError as exc:
        raise DataError("heldout snapshot missing") from exc
    except (ExistingResultError, ConfigError, OSError, UnicodeError, ValueError, TypeError) as exc:
        if not all(_path_is_file(path) for path in required):
            raise DataError("heldout snapshot missing") from exc
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc
    if not isinstance(provenance, Mapping):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    recorded = provenance.get("heldout_snapshot_index")
    if (status.state != "completed" or not isinstance(recorded, Mapping)
            or recorded.get("path") != "snapshots/index.json"
            or recorded.get("sha256") != index_sha256
            or provenance.get("resolved_toml_sha256") != resolved_digest):
        raise EvidenceIntegrityError("heldout snapshot mismatch")
    return status, provenance, producer_config, resolved_digest


# Public workload-facing output contracts. Internal implementation names remain
# private to this module, while workload code uses these stable operations.
os_path = _os_path
path_is_file = _path_is_file
state_digest = _state_digest
contained_heldout_snapshot = _contained_heldout_snapshot
heldout_index_entry = _heldout_index_entry
heldout_producer_evidence = _heldout_producer_evidence
heldout_sha256 = _heldout_sha256

def _validate_heldout_producer_snapshots(root: Path, *, config: Any, provenance: Mapping[str, Any],
                                         resolved_digest: str, completed_global_step: int) -> None:
    """Authenticate and parse every configured producer snapshot from the same bytes."""

    import io
    import pickle
    import torch

    try:
        recorded = provenance.get("heldout_snapshot_index")
        if (not isinstance(recorded, Mapping) or recorded.get("path") != "snapshots/index.json"
                or not heldout_sha256(recorded.get("sha256"))
                or provenance.get("resolved_toml_sha256") != resolved_digest
                or provenance.get("source_config") != Path(config.source_config).as_posix()
                or provenance.get("seed") != int(config.experiment.seed)):
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        index_path = contained_heldout_snapshot(root, recorded["path"])
        with open(_os_path(index_path), "rb") as stream:
            index_bytes = stream.read()
        if hashlib.sha256(index_bytes).hexdigest() != recorded["sha256"]:
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        index = json.loads(index_bytes)
        if (not isinstance(index, Mapping) or index.get("format_version") != "cat_heldout_snapshot_index_v1"
                or type(index.get("producer_seed")) is not int or index["producer_seed"] != int(config.experiment.seed)
                or index.get("source_config") != provenance["source_config"]
                or index.get("resolved_toml_sha256") != resolved_digest
                or not isinstance(index.get("snapshots"), list)):
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        epochs = tuple(config.training.snapshot_epochs or ())
        rows = index["snapshots"]
        if len(rows) != len(epochs) or any(not isinstance(row, Mapping) for row in rows):
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        subset = config.data.subset
        examples = 60000 if subset is None else subset.train_examples
        batch_size = config.data.batch_size
        if (type(examples) is not int or not 1 <= examples <= 60000
                or type(batch_size) is not int or batch_size <= 0 or config.training.max_steps != 0):
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        steps_per_epoch = (examples + batch_size - 1) // batch_size
        if completed_global_step + 1 != config.training.epochs * steps_per_epoch:
            raise EvidenceIntegrityError("heldout snapshot mismatch")
        row_fields = {
            "name", "producer_result", "producer_config", "resolved_toml_sha256",
            "producer_resolved_toml_sha256", "snapshot_epoch", "completed_optimizer_steps",
            "path", "byte_length", "sha256", "model_state_sha256",
            "estimator_state_sha256", "evaluation_role",
        }
        fields = {"format", "producer_resolved_toml_sha256", "producer_seed", "snapshot_epoch",
                  "completed_optimizer_steps", "model_state_dict", "model_state_sha256"}
        for epoch, row in zip(epochs, rows):
            path = f"snapshots/epoch_{epoch:03d}.pt"
            if (not row_fields <= set(row)
                    or type(row.get("snapshot_epoch")) is not int or row["snapshot_epoch"] != epoch
                    or row.get("path") != path or type(row.get("completed_optimizer_steps")) is not int
                    or row.get("completed_optimizer_steps") != epoch * steps_per_epoch
                    or type(row.get("byte_length")) is not int or row["byte_length"] <= 0
                    or not heldout_sha256(row.get("sha256")) or not heldout_sha256(row.get("model_state_sha256"))):
                raise EvidenceIntegrityError("heldout snapshot mismatch")
            path = contained_heldout_snapshot(root, row["path"])
            with open(_os_path(path), "rb") as stream:
                snapshot_bytes = stream.read()
            if len(snapshot_bytes) != row["byte_length"] or hashlib.sha256(snapshot_bytes).hexdigest() != row["sha256"]:
                raise EvidenceIntegrityError("heldout snapshot mismatch")
            payload = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
            if (not isinstance(payload, Mapping) or set(payload) != fields
                    or payload.get("format") != "cat_heldout_model_snapshot"
                    or payload.get("producer_resolved_toml_sha256") != resolved_digest
                    or type(payload.get("producer_seed")) is not int or payload["producer_seed"] != int(config.experiment.seed)
                    or type(payload.get("snapshot_epoch")) is not int or payload["snapshot_epoch"] != epoch
                    or type(payload.get("completed_optimizer_steps")) is not int
                    or payload["completed_optimizer_steps"] != row["completed_optimizer_steps"]
                    or payload.get("model_state_sha256") != row["model_state_sha256"]):
                raise EvidenceIntegrityError("heldout snapshot mismatch")
            state = payload.get("model_state_dict")
            shapes = {"linear.weight": (10, 784), "linear.bias": (10,)}
            if (not isinstance(state, Mapping) or set(state) != set(shapes)
                    or any(not isinstance(state[name], torch.Tensor) or state[name].dtype != torch.float32
                           or state[name].layout != torch.strided or tuple(state[name].shape) != shape
                           for name, shape in shapes.items())
                    or _heldout_model_state_sha256(state) != row["model_state_sha256"]):
                raise EvidenceIntegrityError("heldout snapshot mismatch")
    except EvidenceIntegrityError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, EOFError,
            pickle.UnpicklingError) as exc:
        raise EvidenceIntegrityError("heldout snapshot mismatch") from exc

validate_heldout_producer_snapshots = _validate_heldout_producer_snapshots

def scientific_snapshot_writer(
    *,
    config: Any,
    model: Any,
    runtime_getter: Callable[[], Any | None] | None = None,
    planned_optimizer_steps: int,
    name_prefix: str = "epoch",
    evaluation_role_prefix: str = "checkpoint",
) -> Callable[..., Mapping[str, Any]]:
    """Return a writer for immutable non-resumable scientific snapshots.

    Args:
        config: Resolved experiment config with source and seed metadata.
        model: Model whose scientific parameters are saved.
        runtime_getter: Optional callable that returns the current CAT runtime.
        name_prefix: Stable prefix for snapshot file names.
        evaluation_role_prefix: Stable prefix for the saved snapshot role.

    Returns:
        Snapshot writer accepted by the ordinary training loop.
    """

    if type(planned_optimizer_steps) is not int or planned_optimizer_steps <= 0:
        raise ValueError("planned_optimizer_steps must be a positive integer")
    from cat.optimisers.schedule import resolve_learning_rate
    from .workloads._reference import optimizer_options

    optimizer = optimizer_options(config)

    def schedule_metadata(completed_global_step: int) -> dict[str, float | None]:
        """Return factual current and next rates for one completed prefix."""

        if type(completed_global_step) is not int or not 1 <= completed_global_step <= planned_optimizer_steps:
            raise ValueError("snapshot completed_global_step is outside the planned horizon")
        current = resolve_learning_rate(
            optimizer,
            completed_optimizer_steps=completed_global_step - 1,
            planned_optimizer_steps=planned_optimizer_steps,
        )
        next_rate = (
            None
            if completed_global_step == planned_optimizer_steps
            else resolve_learning_rate(
                optimizer,
                completed_optimizer_steps=completed_global_step,
                planned_optimizer_steps=planned_optimizer_steps,
            )
        )
        return {
            "learning_rate_current": current,
            "learning_rate_next": next_rate,
        }

    entries: list[tuple[SnapshotEntry, str]] = []
    bound_result_dir: Path | None = None

    def _write(
        *,
        result_dir: Path,
        global_step: int,
        epoch: int | str,
        resolved_toml_sha256: str,
        cumulative_training_wall_time_seconds: float | None,
    ) -> Mapping[str, Any]:
        """Implement the write operation for the supplied inputs."""
        nonlocal bound_result_dir
        del cumulative_training_wall_time_seconds
        checkpoint_id = str(epoch)
        epoch_number = _checkpoint_epoch_number(checkpoint_id, global_step)
        result_path = Path(result_dir).resolve()
        index_path = result_path / "snapshots" / "index.json"
        name = f"{name_prefix}_{checkpoint_id}"
        step = int(global_step)
        path = result_path / "snapshots" / f"{name}_step_{step:012d}.pt"
        if bound_result_dir is not None and result_path != bound_result_dir:
            raise ValueError("snapshot writer cannot change result directory")
        if any(item.name == name or item.step == step for item, _ in entries):
            raise ValueError(f"duplicate snapshot identity: {name} step {step}")
        if os.path.exists(_os_path(path)):
            raise FileExistsError(f"snapshot already exists: {path}")
        if entries:
            try:
                with open(_os_path(index_path), encoding="utf-8") as stream:
                    index = json.load(stream)
            except (FileNotFoundError, json.JSONDecodeError) as exc:
                raise ValueError("snapshot index is missing or malformed") from exc
            if not isinstance(index, dict) or index.get("format") != "cat_snapshot_index":
                raise ValueError("unexpected snapshot index format")
            rows = index.get("snapshots")
            ordered = sorted(entries, key=lambda item: (item[0].step, item[0].name))
            if not isinstance(rows, list) or len(rows) != len(ordered):
                raise ValueError("snapshot index has unexpected rows")
            for row, (expected, expected_id) in zip(rows, ordered):
                if not isinstance(row, dict) or any(
                    row.get(key) != value for key, value in asdict(expected).items()
                ):
                    raise ValueError("snapshot index does not match prior snapshots")
                completion_identity = {
                    "checkpoint_id": expected_id,
                    "epoch": expected.epoch,
                    "completed_global_step": expected.step,
                    "step": expected.step,
                    "path": expected.path,
                    "sha256": expected.sha256,
                    **schedule_metadata(expected.step),
                }
                if any(key not in row or row[key] != value for key, value in completion_identity.items()):
                    raise ValueError("snapshot completion does not match prior snapshot")
                if "runtime_state_sha256" not in row or not (
                    row["runtime_state_sha256"] is None or isinstance(row["runtime_state_sha256"], str)
                ):
                    raise ValueError("snapshot completion has invalid runtime digest")
                for key in ("cumulative_training_wall_time_seconds_at_checkpoint",
                            "checkpoint_artifact_completion_elapsed_seconds"):
                    value = row.get(key)
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError("snapshot completion has invalid timing")
        else:
            if os.path.exists(_os_path(index_path)):
                raise FileExistsError(f"snapshot index already exists: {index_path}")
            index = {"format": "cat_snapshot_index", "snapshots": []}
        runtime = runtime_getter() if runtime_getter is not None else None
        rates = schedule_metadata(int(global_step))
        entry = write_scientific_snapshot(
            result_dir,
            name=name,
            step=step,
            epoch=epoch_number,
            producer_result=Path(result_dir).as_posix(),
            producer_config=Path(config.source_config).as_posix(),
            producer_resolved_toml_sha256=str(resolved_toml_sha256),
            scientific_state={
                "model_state": _cpu_model_state(model),
                "estimator_state": _runtime_estimator_state(runtime),
                "active_selection_history": _runtime_active_selection_history(runtime),
                "schedule_metadata": rates,
            },
            evaluation_role=f"{evaluation_role_prefix}_{checkpoint_id}",
        )
        row = asdict(entry)
        row["snapshot_epoch"] = epoch_number
        row["completed_optimizer_steps"] = step
        index["snapshots"].append(row)
        index["snapshots"].sort(key=lambda row: (row["step"], row["name"]))
        write_json_atomic(index_path, index)
        entries.append((entry, checkpoint_id))
        bound_result_dir = result_path
        return {
            "producer_result": Path(result_dir).as_posix(),
            "resolved_toml_sha256": str(resolved_toml_sha256),
            "epoch": epoch_number,
            "step": int(global_step),
            "path": entry.path,
            "byte_length": int(entry.byte_length),
            "sha256": entry.sha256,
            "model_state_sha256": entry.model_state_sha256,
            "estimator_state_sha256": entry.estimator_state_sha256,
            **rates,
        }

    return _write


def checkpoint_metric_rows_from_snapshot_evidence(
    *,
    completion_rows: Iterable[Mapping[str, Any]],
    snapshot_index: Mapping[str, Any],
    quality_rows: Mapping[str, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Build checkpoint metric rows from completion rows, index rows, and quality rows.

    Args:
        completion_rows: Snapshot rows read from ``snapshots/index.json``.
        snapshot_index: Parsed ``snapshots/index.json`` payload.
        quality_rows: Quality metrics keyed by checkpoint ID or rows with
            ``checkpoint_id`` fields.

    Returns:
        Validated rows for ``_checkpoint_metric_rows``.
    """

    index_by_path = _snapshot_index_by_path(snapshot_index)
    quality_by_checkpoint = _quality_by_checkpoint(quality_rows)
    rows: list[dict[str, Any]] = []
    for completion in completion_rows:
        checkpoint_id = str(completion["checkpoint_id"])
        path = str(completion["path"])
        sha256 = str(completion["sha256"])
        indexed = index_by_path.get(path)
        if indexed is None:
            raise ValueError(f"snapshot completion missing from index: {path}")
        if str(indexed.get("sha256")) != sha256:
            raise ValueError(f"snapshot digest mismatch for {path}")
        quality = quality_by_checkpoint.get(checkpoint_id)
        if quality is None:
            raise ValueError(f"missing checkpoint quality row: {checkpoint_id}")
        rows.append(
            {
                **dict(quality),
                "completed_global_step": int(completion["completed_global_step"]),
                "checkpoint_id": checkpoint_id,
                "path": path,
                "sha256": sha256,
                "cumulative_training_wall_time_seconds_at_checkpoint": float(
                    completion["cumulative_training_wall_time_seconds_at_checkpoint"]
                ),
            }
        )
    return tuple(rows)


def validate_snapshot_evidence(
    result_dir: str | Path,
    checkpoint_rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Validate checkpoint metric identities against the published snapshot index."""

    root = Path(result_dir)
    completion_path = root / "snapshots" / "index.json"
    if not _path_is_file(completion_path):
        raise ValueError("checkpoint metric rows require snapshots/index.json")
    with open(_os_path(completion_path), encoding="utf-8") as stream:
        payload = json.load(stream)
    snapshots = payload.get("snapshots") if isinstance(payload, Mapping) else None
    if isinstance(snapshots, Mapping):
        snapshots = snapshots.values()
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Iterable):
        raise ValueError("snapshots/index.json must contain snapshot rows")
    snapshots = tuple(snapshots)
    completion_rows = {
        (int(row["completed_global_step"]), str(row["checkpoint_id"])): {
            **dict(row), "_result_dir": root,
        }
        for row in snapshots
        if isinstance(row, Mapping) and "checkpoint_id" in row
    }
    index_rows = {
        str(row["path"]): dict(row)
        for row in snapshots
        if isinstance(row, Mapping) and row.get("path") is not None
    }
    validated: list[dict[str, Any]] = []
    for row in checkpoint_rows:
        if not isinstance(row, Mapping):
            raise ValueError("_checkpoint_metric_rows entries must be mappings")
        required = {
            "completed_global_step", "checkpoint_id", "path",
            "sha256", "cumulative_training_wall_time_seconds_at_checkpoint",
        }
        missing = sorted(required - set(row))
        if missing:
            raise ValueError(f"checkpoint metric row missing field(s): {missing}")
        step = int(row["completed_global_step"])
        checkpoint_id = str(row["checkpoint_id"])
        path = str(row["path"])
        digest = str(row["sha256"])
        completion = completion_rows.get((step, checkpoint_id))
        if completion is None:
            raise ValueError(f"checkpoint metric row has no matching snapshot index row: {checkpoint_id}")
        if str(completion.get("path", completion.get("path"))) != path:
            raise ValueError("checkpoint metric row path does not match snapshot completion")
        if str(completion.get("sha256", completion.get("sha256"))) != digest:
            raise ValueError("checkpoint metric row sha256 does not match snapshot completion")
        if float(row["cumulative_training_wall_time_seconds_at_checkpoint"]) != float(
            completion["cumulative_training_wall_time_seconds_at_checkpoint"]
        ):
            raise ValueError("checkpoint metric row wall time does not match snapshot completion")
        indexed = index_rows.get(path)
        if indexed is None or str(indexed.get("sha256")) != digest:
            raise ValueError("checkpoint metric row snapshot digest does not match index")
        relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("checkpoint metric row snapshot path must be result-relative")
        snapshot_file = root / relative
        if _path_is_file(snapshot_file) and sha256_file(snapshot_file) != digest:
            raise ValueError("checkpoint metric row snapshot digest does not match file")
        validated.append(dict(row))
    return tuple(validated)


def snapshot_completion_rows(result_dir: str | Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Read indexed checkpoint completion facts keyed by step and checkpoint."""

    root = Path(result_dir)
    path = root / "snapshots" / "index.json"
    if not _path_is_file(path):
        raise RuntimeError("checkpoint metric rows require snapshots/index.json")
    with open(_os_path(path), encoding="utf-8") as stream:
        payload = json.load(stream)
    snapshots = payload.get("snapshots") if isinstance(payload, Mapping) else None
    if not isinstance(snapshots, Iterable) or isinstance(snapshots, (str, bytes)):
        raise RuntimeError("snapshots/index.json must contain snapshot rows")
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    for row in snapshots:
        if not isinstance(row, Mapping):
            raise RuntimeError("snapshots/index.json entries must be mappings")
        if "checkpoint_id" not in row:
            continue
        key = (int(row["completed_global_step"]), str(row["checkpoint_id"]))
        if key in rows:
            raise RuntimeError(f"duplicate snapshot index identity: {key}")
        rows[key] = {**dict(row), "_result_dir": root}
    return rows


def snapshot_index_rows(result_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Read indexed snapshot facts keyed by result-relative snapshot path."""

    root = Path(result_dir)
    path = root / "snapshots" / "index.json"
    if not _path_is_file(path):
        raise RuntimeError("checkpoint metric rows require snapshots/index.json")
    with open(_os_path(path), encoding="utf-8") as stream:
        payload = json.load(stream)
    snapshots = payload.get("snapshots") if isinstance(payload, Mapping) else None
    if isinstance(snapshots, Mapping):
        snapshots = snapshots.values()
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Iterable):
        raise RuntimeError("snapshots/index.json must contain snapshot rows")
    rows: dict[str, dict[str, Any]] = {}
    for item in snapshots:
        if not isinstance(item, Mapping):
            raise RuntimeError("snapshots/index.json entries must be mappings")
        raw_path = item.get("path")
        if raw_path is None:
            raise RuntimeError("snapshot index entry missing path")
        path_value = str(raw_path)
        if not path_value:
            raise RuntimeError("snapshot index entry missing path")
        if path_value in rows:
            raise RuntimeError(f"duplicate snapshot index path: {path_value}")
        rows[path_value] = dict(item)
    return rows


def record_checkpoint_metric_rows(
    recorder: Any,
    terminal_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and record checkpoint quality rows owned by the output layer."""

    output = dict(terminal_metrics)
    rows = output.pop("_checkpoint_metric_rows", ())
    if rows is None:
        rows = ()
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise RuntimeError("_checkpoint_metric_rows must be a sequence of mappings")
    checkpoint_rows = tuple(rows)
    if not checkpoint_rows:
        return output

    validated_rows = validate_snapshot_evidence(recorder.result_dir, rows)
    record = getattr(recorder, "record_diagnostic_metric_row", None)
    if not callable(record):
        raise RuntimeError("timing recorder lacks diagnostic metric row support")
    for row in validated_rows:
        record(dict(row))
    return output


def build_temporal_epoch_evidence(
    metrics: Mapping[str, Any],
    epochs: Mapping[tuple[int, str], tuple[int, float]],
) -> dict[str, Any]:
    """Join temporal-fill quality rows to their retained epoch evidence."""

    rows = metrics.get("_checkpoint_metric_rows", ())
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise RuntimeError("temporal-fill checkpoint rows must be a sequence")
    joined: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise RuntimeError("temporal-fill checkpoint row must be a mapping")
        key = (row.get("completed_global_step"), row.get("checkpoint_id"))
        if key not in epochs or key in seen:
            raise RuntimeError("temporal-fill checkpoint rows have unexpected or duplicate identity")
        seen.add(key)
        epoch, loss = epochs[key]
        output = {**row, "completed_epoch": epoch, "train_loss": loss}
        for field in ("validation_accuracy", "validation_cross_entropy"):
            value = row.get(f"checkpoint_{field}")
            if value is not None and (type(value) not in {int, float} or not math.isfinite(float(value))):
                raise RuntimeError(f"temporal-fill epoch evidence requires finite {field}")
            output[field] = None if value is None else float(value)
        joined.append(output)
    if seen != set(epochs) or [
        (row["completed_global_step"], row["checkpoint_id"]) for row in joined
    ] != list(epochs):
        raise RuntimeError("temporal-fill checkpoint rows do not match retained epochs")
    return {**metrics, "_checkpoint_metric_rows": joined}


def validate_vision_quality(
    terminal: Mapping[str, Any],
    extra: Mapping[str, Any],
    completed_steps: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retain invalid vision observations as explicit quality errors."""

    terminal = dict(terminal)
    extra = dict(extra)
    errors = list(terminal.pop("_quality_errors", ())) + list(extra.pop("_quality_errors", ()))
    rows = [dict(row) for row in extra.get("_checkpoint_metric_rows", ())]
    for row, checkpoint_id, step, prefix in [
        *((row, row["checkpoint_id"], row["completed_global_step"], "checkpoint_") for row in rows),
        (terminal, "terminal", completed_steps, ""),
    ]:
        for metric in ("validation_accuracy", "validation_cross_entropy", "test_accuracy", "test_cross_entropy"):
            field = prefix + metric
            value = row.get(field)
            if type(value) is float and not math.isfinite(value):
                row[field] = None
                classification = "nan" if math.isnan(value) else (
                    "positive_infinity" if value > 0 else "negative_infinity"
                )
                errors.append({
                    "code": "nonfinite_quality", "global_step": step - 1,
                    "field": field, "expected": "finite", "observed": {
                        "checkpoint_id": checkpoint_id, "raw": {
                            "classification": classification,
                            "float64_bits": struct.pack(">d", value).hex(),
                        },
                    }, "message": "Vision quality is non-finite",
                })
            elif metric.endswith("accuracy") and type(value) in (int, float) and not 0 <= value <= 1:
                row[field] = None
                errors.append({
                    "code": "accuracy_out_of_range", "global_step": step - 1,
                    "field": field, "expected": "[0, 1]", "observed": {
                        "checkpoint_id": checkpoint_id, "raw": value,
                    }, "message": "Vision accuracy is outside [0, 1]",
                })
    if "_checkpoint_metric_rows" in extra:
        extra["_checkpoint_metric_rows"] = rows
    if errors:
        terminal["_quality_errors"] = errors
    return terminal, extra


def build_protocol_summary(
    *,
    terminal_metrics: Mapping[str, Any],
    extra_metrics: Mapping[str, Any],
    completed_steps: int,
    vision_epoch: bool,
    temporal_epochs: Mapping[tuple[int, str], tuple[int, float]] | None,
    recorder: Any,
) -> dict[str, Any]:
    """Join protocol evidence and publish validated checkpoint rows once."""

    terminal = dict(terminal_metrics)
    extra = dict(extra_metrics)
    if vision_epoch:
        terminal, extra = validate_vision_quality(terminal, extra, completed_steps)
    if temporal_epochs is not None:
        extra = build_temporal_epoch_evidence(extra, temporal_epochs)
    merged = {**extra, **terminal} if vision_epoch else {**terminal, **extra}
    return record_checkpoint_metric_rows(recorder, merged)


def _cpu_model_state(model: Any) -> dict[str, Any]:
    """Return model state detached to CPU for immutable snapshots."""

    state = model.state_dict()
    copies: dict[tuple[Any, ...], Any] = {}
    result: dict[str, Any] = {}
    for name, value in state.items():
        key = None
        if (type(value) is torch.Tensor and value.layout == torch.strided
                and value.device.type != "meta" and not value.is_quantized and value.numel()):
            try:
                key = (value.untyped_storage()._cdata, value.device, value.dtype, value.layout,
                       value.storage_offset(), tuple(value.shape), tuple(value.stride()),
                       value.is_conj(), value.is_neg())
            except (AttributeError, RuntimeError, NotImplementedError):
                key = None
        if key is not None and key in copies:
            result[name] = copies[key]
        else:
            result[name] = value.detach().cpu().contiguous().clone()
            if key is not None:
                copies[key] = result[name]
    return result


def _runtime_estimator_state(runtime: Any | None) -> Mapping[str, Any] | None:
    """Return the public scientific estimator snapshot when the runtime exposes one."""

    estimator = getattr(runtime, "estimator", None)
    snapshot_state = getattr(estimator, "snapshot_state", None)
    if not callable(snapshot_state):
        return None
    state = snapshot_state()
    if not isinstance(state, Mapping):
        raise ValueError("estimator snapshot_state must return a mapping")
    if not state:
        return None
    return dict(state)


def _runtime_active_selection_history(runtime: Any | None) -> tuple[Mapping[str, Any], ...] | Mapping[str, str]:
    """Return saved sparse selection history or closed not-applicable evidence."""

    if runtime is None:
        return {"status": "not_applicable", "reason": "non_cat"}
    return {"status": "not_applicable", "reason": "history_unavailable"}


def _checkpoint_epoch_number(checkpoint_id: str, global_step: int) -> int:
    """Return the epoch number encoded in an epoch checkpoint ID."""

    if checkpoint_id.startswith("epoch_"):
        return int(checkpoint_id.removeprefix("epoch_"))
    return int(global_step)


def _snapshot_index_by_path(snapshot_index: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Return snapshot index rows keyed by result-relative path."""

    snapshots = snapshot_index.get("snapshots")
    if isinstance(snapshots, Mapping):
        snapshots = snapshots.values()
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Iterable):
        raise ValueError("snapshot index must contain snapshot rows")
    rows: dict[str, Mapping[str, Any]] = {}
    for item in snapshots:
        if not isinstance(item, Mapping):
            raise ValueError("snapshot index entries must be mappings")
        raw_path = item.get("path")
        if raw_path is None:
            raise ValueError("snapshot index entry missing path")
        path = str(raw_path)
        if not path:
            raise ValueError("snapshot index entry missing path")
        rows[path] = item
    return rows


def _quality_by_checkpoint(
    quality_rows: Mapping[str, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Return quality rows keyed by checkpoint ID."""

    if isinstance(quality_rows, Mapping):
        if any(type(key) is not str for key in quality_rows):
            raise ValueError("quality row checkpoint IDs must be strings")
        return dict(quality_rows)
    rows: dict[str, Mapping[str, Any]] = {}
    for item in quality_rows:
        if not isinstance(item, Mapping):
            raise ValueError("quality rows must be mappings")
        raw_checkpoint_id = item.get("checkpoint_id")
        if raw_checkpoint_id is None:
            raise ValueError("quality row missing checkpoint_id")
        checkpoint_id = str(raw_checkpoint_id)
        if not checkpoint_id:
            raise ValueError("quality row missing checkpoint_id")
        rows[checkpoint_id] = item
    return rows
