"""Notebook execution contract tests."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

TOML_PATTERN = re.compile(r"['\"]((?:configs|GPU_env)/[^'\"]+\.toml)['\"]")


def _source(path: Path) -> str:
    document = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in document.get("cells", [])
        if cell.get("cell_type") == "code"
    )


def test_all_notebooks_are_valid_multicell_documents(repository_root: Path) -> None:
    notebooks = sorted((repository_root / "notebooks").rglob("*.ipynb"))
    assert len(notebooks) == 30
    for path in notebooks:
        document = json.loads(path.read_text(encoding="utf-8"))
        assert len(document.get("cells", [])) >= 2


def test_notebook_toml_references_are_literal_and_exist(repository_root: Path) -> None:
    for notebook in (repository_root / "notebooks").rglob("*.ipynb"):
        for relative in TOML_PATTERN.findall(_source(notebook)):
            assert (repository_root / relative).is_file(), f"{notebook}: {relative}"


def test_experiment_notebooks_run_literal_paths_without_disabled_flags(
    repository_root: Path,
) -> None:
    experiment_notebooks = [
        *(repository_root / "notebooks" / "use_cases").glob("*.ipynb"),
        *(repository_root / "notebooks" / "studies").glob("*.ipynb"),
        repository_root / "notebooks" / "diagnostics" / "mask_after_backward.ipynb",
    ]
    assert experiment_notebooks
    for notebook in experiment_notebooks:
        source = _source(notebook)
        if "run_graph_scaling" in source:
            assert "run_experiment" not in source
        else:
            assert "run_experiment" in source
        assert "outputs/notebooks/" in source
        assert not any(
            token in source
            for token in ("RUN = False", "RUN_PRODUCERS", "RUN_DIAGNOSTICS")
        )
        assert ".rglob(" not in source
        assert ".glob(" not in source
        assert "suite_index" not in source


def test_notebooks_import_ordinary_runner_from_owner_module(repository_root: Path) -> None:
    """Ordinary notebook execution must use the runner module entrypoint."""

    for notebook in (repository_root / "notebooks").rglob("*.ipynb"):
        source = _source(notebook)
        assert "from experiments import run_experiment" not in source, notebook
        if "run_experiment(" in source:
            assert "from experiments.runner import run_experiment" in source, notebook


def test_profiler_notebook_uses_direct_profiler_inputs(repository_root: Path) -> None:
    source = _source(
        repository_root / "notebooks" / "diagnostics" / "profiler_qualification.ipynb"
    )
    assert "NSYS_SOURCE_CONFIG" in source
    assert "from scripts.qualify_gpu import main" in source
    assert "GPU_env/nsys/qualification_artifacts" in source
    assert "configs/ops" not in source
    assert "configs/monitoring" not in source
