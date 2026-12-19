from __future__ import annotations

import importlib.util
import re
from pathlib import Path


ACTIVE_ROOTS = ("src", "scripts", "tests", "notebooks", "configs")


def test_root_runner_file_is_absent(repository_root: Path) -> None:
    """Inputs: repo root Path. Output: assertion that root runner is not active."""

    assert not (repository_root / "run.py").exists()


def test_root_runner_module_is_not_importable_from_repository(repository_root: Path) -> None:
    """Inputs: repo root Path. Output: assertion that the repo no longer exports root runner."""

    spec = importlib.util.find_spec("run")

    if spec is None:
        assert spec is None
    elif spec.origin is None:
        assert spec.origin is None
    else:
        assert Path(spec.origin).resolve() != (repository_root / "run.py").resolve()


def test_active_tree_has_no_root_runner_references(repository_root: Path) -> None:
    """Inputs: repo root Path. Output: assertion that active text no longer calls old runner."""

    text_patterns = (
        re.compile(r"python\s+" + re.escape("run.py")),
        re.compile(r"uv\s+run\s+python\s+" + re.escape("run.py")),
        re.compile(r"from\s+" + "run" + r"\s+import"),
        re.compile(r"import\s+" + "run" + r"\b"),
        re.compile(r"run\." + "main"),
        re.compile(r"run\." + "build_parser"),
        re.compile("_" + "run_configs"),
    )
    offenders: list[str] = []

    for root_name in ACTIVE_ROOTS:
        root = repository_root / root_name
        for path in root.rglob("*"):
            if path.is_file():
                try:
                    source = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                for pattern in text_patterns:
                    if pattern.search(source):
                        offenders.append(path.relative_to(repository_root).as_posix())
                        break

    assert offenders == []
