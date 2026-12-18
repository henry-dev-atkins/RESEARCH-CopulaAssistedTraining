"""Strict operational-policy validation for machine-local GPU evidence."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class GPUOperationalError(RuntimeError):
    """Raised when required machine-local operational evidence is absent or invalid."""


@dataclass(frozen=True)
class NCUQualification:
    """Validated target-qualified NCU metric file and report."""

    metric_file_path: Path
    report_path: Path
    profile_id: str
    metrics: tuple[str, ...]
    metric_file_sha256: str
    report_sha256: str


def sha256_file(path: Path) -> str:
    """Return the sha256 file result for the supplied inputs."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_toml(path: Path, *, label: str) -> Mapping[str, Any]:
    """Implement the load toml operation for the supplied inputs."""
    if not path.is_file():
        raise GPUOperationalError(
            f"missing generated {label}: {path.as_posix()}; run scripts/qualify_gpu.py on the target host"
        )
    try:
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise GPUOperationalError(f"invalid {label} TOML: {path.as_posix()}") from exc
    if not isinstance(payload, Mapping):
        raise GPUOperationalError(f"invalid {label} root: {path.as_posix()}")
    return payload


def _require_exact_keys(table: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    """Implement the require exact keys operation for the supplied inputs."""
    missing = sorted(expected - set(table))
    unknown = sorted(set(table) - expected)
    if missing or unknown:
        raise GPUOperationalError(
            f"{label} has invalid fields; missing={missing}, unknown={unknown}"
        )


def load_ncu_qualification(metric_file_path: Path, report_path: Path) -> NCUQualification:
    """Require a qualified profile whose report binds the exact metric file bytes."""

    manifest = _load_toml(metric_file_path, label="NCU metric manifest")
    if set(manifest) != {"schema_version", "ops"} or manifest.get("schema_version") != "1.0":
        raise GPUOperationalError("NCU manifest must contain schema_version='1.0' and [ops]")
    ops = manifest.get("ops")
    if not isinstance(ops, Mapping):
        raise GPUOperationalError("NCU manifest ops must be a table")
    _require_exact_keys(
        ops,
        {
            "profile_id",
            "target_gpu_name",
            "target_compute_capability",
            "ncu_version",
            "qualified",
            "arithmetic",
        },
        label="NCU manifest [ops]",
    )
    if ops.get("qualified") is not True:
        raise GPUOperationalError("NCU metric manifest is not qualified")
    for field in ("profile_id", "target_gpu_name", "target_compute_capability", "ncu_version"):
        value = ops.get(field)
        if type(value) is not str or not value.strip():
            raise GPUOperationalError(f"NCU manifest [ops].{field} must be a non-empty string")
    grouped: list[str] = []
    values = ops.get("arithmetic")
    if not isinstance(values, list) or not values or not all(isinstance(value, str) and value for value in values):
        raise GPUOperationalError("NCU arithmetic metrics must be a non-empty string list")
    grouped.extend(values)
    if len(grouped) != len(set(grouped)):
        raise GPUOperationalError("NCU metric manifest contains duplicate metric names")

    if not report_path.is_file():
        raise GPUOperationalError(
            f"missing generated NCU qualification report: {report_path.as_posix()}; "
            "run scripts/qualify_gpu.py on the target host"
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GPUOperationalError("invalid NCU qualification report JSON") from exc
    if not isinstance(report, Mapping):
        raise GPUOperationalError("NCU qualification report must be a JSON object")
    if report.get("format_version") != "cat_ncu_qualification_v1" or report.get("qualified") is not True:
        raise GPUOperationalError("NCU qualification report is not passing")
    profile_id = ops.get("profile_id")
    if report.get("profile_id") != profile_id:
        raise GPUOperationalError("NCU profile/report profile_id mismatch")
    if report.get("metrics") != grouped:
        raise GPUOperationalError("NCU report metric vector does not match the metric file")
    metric_file_hash = sha256_file(metric_file_path)
    hashes = report.get("artifact_hashes")
    if not isinstance(hashes, Mapping) or hashes.get(metric_file_path.as_posix()) != metric_file_hash:
        raise GPUOperationalError("NCU report does not bind the exact metric file hash")
    return NCUQualification(
        metric_file_path=metric_file_path,
        report_path=report_path,
        profile_id=str(profile_id),
        metrics=tuple(grouped),
        metric_file_sha256=metric_file_hash,
        report_sha256=sha256_file(report_path),
    )


__all__ = [
    "GPUOperationalError",
    "NCUQualification",
    "load_ncu_qualification",
    "sha256_file",
]
