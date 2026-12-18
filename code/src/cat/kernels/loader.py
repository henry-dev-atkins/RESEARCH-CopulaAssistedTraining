"""Load an already-built CAT extension without import-time CUDA work."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cat.common import CATSetupError


_IDENTITY_MANIFEST_NAME = "cat_lowrank_native.identity.json"
_LOADED_IDENTITY: tuple[Path, str] | None = None


@dataclass(frozen=True)
class ExtensionIdentity:
    """Exact native binary, source, and toolchain identity."""

    binary_path: Path
    binary_sha256: str
    source_digest: str
    toolchain_digest: str
    build_identity_digest: str
    build_identity_payload: dict[str, Any]
    toolchain_identity_payload: dict[str, Any]


def load_extension(binary_path: str | Path) -> Any:
    """Load one prebuilt extension only when native execution is requested."""

    global _LOADED_IDENTITY
    identity = inspect_extension_identity(binary_path)
    path = identity.binary_path
    requested = (path, identity.binary_sha256)
    if _LOADED_IDENTITY is not None and _LOADED_IDENTITY != requested:
        raise CATSetupError("A different CAT native binary is already loaded.")
    try:
        torch.ops.load_library(str(path))
    except (OSError, RuntimeError) as exc:
        raise CATSetupError(f"Failed to load CAT native extension {path}: {exc}") from exc
    _LOADED_IDENTITY = requested
    return torch.ops.CAT


def inspect_extension_identity(binary_path: str | Path) -> ExtensionIdentity:
    """Return the exact extension identity for provenance and reuse checks."""

    path = Path(binary_path).resolve()
    if not path.is_file():
        raise CATSetupError(f"CAT native extension binary does not exist: {path}")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    manifest = path.parent / _IDENTITY_MANIFEST_NAME
    if not manifest.is_file():
        raise CATSetupError(f"Missing CAT native extension identity manifest: {manifest}")
    manifest_payload = _read_identity_manifest(manifest)
    if manifest_payload["binary_path"] != str(path):
        raise CATSetupError(f"CAT native extension identity targets another binary: {manifest}")
    if manifest_payload["binary_sha256"] != digest:
        raise CATSetupError(f"CAT native extension binary hash does not match its manifest: {path}")
    return ExtensionIdentity(
        binary_path=path,
        binary_sha256=digest,
        source_digest=manifest_payload["source_digest"],
        toolchain_digest=manifest_payload["toolchain_digest"],
        build_identity_digest=manifest_payload["build_identity_digest"],
        build_identity_payload=manifest_payload["build_identity_payload"],
        toolchain_identity_payload=manifest_payload["toolchain_identity_payload"],
    )


def _read_identity_manifest(path: Path) -> dict[str, Any]:
    """Read and validate one native extension identity manifest."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CATSetupError(f"Malformed CAT native extension identity manifest: {path}") from exc
    if not isinstance(payload, dict):
        _raise_malformed_manifest(path)
    if payload.get("format_version") != "cat_native_extension_identity_v1":
        _raise_malformed_manifest(path)
    binary_path = payload.get("binary_path")
    if not isinstance(binary_path, str) or not Path(binary_path).is_absolute():
        _raise_malformed_manifest(path)
    binary_sha256 = _require_manifest_digest(payload, "binary_sha256", path)
    source_digest = _require_manifest_digest(payload, "source_digest", path)
    toolchain_digest = _require_manifest_digest(payload, "toolchain_digest", path)
    build_identity_digest = _require_manifest_digest(payload, "build_identity_digest", path)
    build_identity_payload = _require_manifest_object(payload, "build_identity_payload", path)
    toolchain_identity_payload = _require_manifest_object(payload, "toolchain_identity_payload", path)
    for expected, contents in (
                                (build_identity_digest, build_identity_payload),
                                (toolchain_digest, toolchain_identity_payload),
                                ):
        actual = hashlib.sha256(json.dumps(contents, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if actual != expected:
            _raise_malformed_manifest(path)
    if (build_identity_payload.get("source_digest") != source_digest
            or build_identity_payload.get("toolchain_identity") != toolchain_identity_payload):
        _raise_malformed_manifest(path)
    return {
        "binary_path": str(Path(binary_path).resolve()),
        "binary_sha256": binary_sha256,
        "source_digest": source_digest,
        "toolchain_digest": toolchain_digest,
        "build_identity_digest": build_identity_digest,
        "build_identity_payload": build_identity_payload,
        "toolchain_identity_payload": toolchain_identity_payload,
    }


def _require_manifest_digest(payload: dict[str, Any], field: str, path: Path) -> str:
    """Return one required lower-case SHA-256 digest or fail loudly."""

    value = payload.get(field)
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _raise_malformed_manifest(path)
    return value


def _require_manifest_object(payload: dict[str, Any], field: str, path: Path) -> dict[str, Any]:
    """Return one required JSON-object manifest field or fail loudly."""

    value = payload.get(field)
    if not isinstance(value, dict):
        _raise_malformed_manifest(path)
    return value


def _raise_malformed_manifest(path: Path) -> None:
    """Raise the standard malformed identity manifest error."""

    raise CATSetupError(f"Malformed CAT native extension identity manifest: {path}")
