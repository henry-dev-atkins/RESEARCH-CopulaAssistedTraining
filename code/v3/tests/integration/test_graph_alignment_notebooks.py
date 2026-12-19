"""Graph notebook inventory, output-root and status contracts."""

from __future__ import annotations

import ast
import json
import sys
import tomllib
import types
from pathlib import Path
from typing import Any, Callable

import pytest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = (
    ("notebooks/diagnostics/mask_after_backward.ipynb", "outputs/notebooks/diagnostics/mask_after_backward"),
    ("notebooks/use_cases/graph_closed_16expert.ipynb", "outputs/notebooks/use_cases/graph_closed_16expert"),
)
REFERENCE = "configs/diagnostics/graph_scaling/full_backward.toml"


def notebook_cells(path: str) -> list[str]:
    """Read code cells from a repository-relative notebook in execution order."""
    document = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return ["".join(cell.get("source", [])) for cell in document["cells"] if cell["cell_type"] == "code"]


def notebook_setup(path: str, monkeypatch: pytest.MonkeyPatch, runner: Callable[..., Any], output_root: str | None) -> tuple[dict[str, Any], str]:
    """Execute setup cells with a fake runner and return the first run loop."""
    monkeypatch.chdir(ROOT)
    if output_root is None:
        monkeypatch.delenv("CAT_NOTEBOOK_OUTPUT_ROOT", raising=False)
    else:
        monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", output_root)
    package = types.ModuleType("diagnostics")
    package.__path__ = []
    module = types.ModuleType("diagnostics.graph_scaling")
    module.run_graph_scaling = runner
    monkeypatch.setitem(sys.modules, "diagnostics", package)
    monkeypatch.setitem(sys.modules, "diagnostics.graph_scaling", module)
    namespace: dict[str, Any] = {}
    for cell in notebook_cells(path):
        if "for config_path in TOMLS" in cell:
            return namespace, cell
        exec(compile(cell, path, "exec"), namespace)
    raise AssertionError(f"no graph run loop in {path}")


@pytest.mark.parametrize("notebook,default_root", NOTEBOOKS)
def test_graph_inventory_has_exact_declared_conditions(notebook: str, default_root: str) -> None:
    """Each inventory has one reference per seed and each comparison tuple once."""
    del default_root
    assignments = [node for cell in notebook_cells(notebook) for node in ast.parse(cell).body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "TOMLS" for target in node.targets)
                   and isinstance(node.value, ast.List)]
    assert len(assignments) == 1
    paths = ast.literal_eval(assignments[0].value)
    references = [REFERENCE]
    assert all(paths.count(path) == 1 for path in references)
    assert len(paths) == len(set(paths)) == 31
    tuples = []
    reference_configs = []
    for path in paths:
        config_path = ROOT / path
        assert config_path.is_file(), path
        with config_path.open("rb") as stream:
            config = tomllib.load(stream)
        graph = config["graph_scaling"]
        if path in references:
            assert graph["algorithm"] == "full_backward"
            reference_configs.append(config)
        else:
            assert path.startswith("configs/diagnostics/graph_scaling/graph_closed_16expert/")
            tuples.append((graph["algorithm"], graph["active_fraction"], config["experiment"]["seed"]))
    assert {config["experiment"]["seed"] for config in reference_configs} == {0}
    for config in reference_configs:
        config["experiment"].pop("seed")
        config["experiment"].pop("name")
    assert len(reference_configs) == 1
    expected = {(algorithm, fraction, seed) for algorithm in ("graph_closed", "mask_after_backward")
                for fraction in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1) for seed in (0, 1, 2)}
    assert len(tuples) == len(set(tuples)) == 30
    assert set(tuples) == expected


@pytest.mark.parametrize("notebook,default_root", NOTEBOOKS)
@pytest.mark.parametrize("custom", [False, True], ids=["default", "custom"])
def test_graph_setup_preserves_selected_root(notebook: str, default_root: str, custom: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """All setup cells preserve the default or environment-selected output root."""
    selected = str(tmp_path / "selected") if custom else None
    namespace, _ = notebook_setup(notebook, monkeypatch, lambda *args: None, selected)
    assert namespace["NOTEBOOK_OUTPUT_ROOT"] == Path(selected or default_root)
    if custom:
        assert __import__("os").environ["CAT_NOTEBOOK_OUTPUT_ROOT"] == selected


@pytest.mark.parametrize("notebook,default_root", NOTEBOOKS)
def test_graph_loop_displays_each_real_status(notebook: str, default_root: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Each call uses the selected root and displays its own persisted status."""
    calls: list[tuple[str, Path]] = []
    shown: list[Any] = []
    statuses: list[dict[str, str]] = []
    summaries: list[dict[str, str]] = []
    results: list[Path] = []

    def runner(config: str, root: Path) -> Path:
        calls.append((config, root))
        result = tmp_path / f"result_{len(calls)}"
        result.mkdir()
        status = {"state": "completed", "marker": f"status_{len(calls)}"}
        (result / "status.json").write_text(json.dumps(status), encoding="utf-8")
        summary = {"marker": f"summary_{len(calls)}"}
        (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        statuses.append(status)
        summaries.append(summary)
        results.append(result)
        return result

    namespace, loop = notebook_setup(notebook, monkeypatch, runner, str(tmp_path / "output"))
    namespace["display"] = shown.append
    exec(compile(loop, notebook, "exec"), namespace)
    paths = namespace["TOMLS"]
    assert calls == [(path, Path(tmp_path / "output")) for path in paths]
    assert namespace["results"] == dict(zip(paths, results))
    assert len(shown) == len(paths)
    for path, result, status, summary, value in zip(paths, results, statuses, summaries, shown):
        assert value == {"config_path": path, "result_directory": str(result), "status": status, "summary": summary}


@pytest.mark.parametrize("notebook,default_root", NOTEBOOKS)
@pytest.mark.parametrize("failure", ["runner", "status"])
def test_graph_loop_propagates_failures(notebook: str, default_root: str, failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Runner failures and missing persisted status propagate without success display."""
    error = RuntimeError("graph runner failed")
    shown: list[Any] = []

    def runner(config: str, root: Path) -> Path:
        if failure == "runner":
            raise error
        return tmp_path / "missing_result"

    namespace, loop = notebook_setup(notebook, monkeypatch, runner, str(tmp_path / "output"))
    namespace["display"] = shown.append
    with pytest.raises(RuntimeError if failure == "runner" else FileNotFoundError) as caught:
        exec(compile(loop, notebook, "exec"), namespace)
    if failure == "runner":
        assert caught.value is error
    assert shown == []
