"""Stable identity for executable source, independent of output/data directories."""
from __future__ import annotations

import hashlib
from pathlib import Path


def source_fingerprint(root: str | Path | None = None) -> str:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    files = [p for folder in ("nanochat", "scripts") for p in (root / folder).rglob("*.py")]
    if (root / "pyproject.toml").is_file():
        files.append(root / "pyproject.toml")
    if not files:
        raise ValueError(f"No executable nanochat source under {root}")
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()
