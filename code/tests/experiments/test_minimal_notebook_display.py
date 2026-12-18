"""Check the minimal notebook's per-result display with fake runners."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import pytest

from experiments.outputs import _os_path

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/diagnostics/minimal_end_to_end.ipynb"
ORDINARY = [f"ordinary-{index}" for index in range(5)]
GRAPH = [f"graph-{index}" for index in range(3)]


def _loop_source() -> str:
    """Read only the notebook cell that contains both run loops."""

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            and "for config_path in ORDINARY_TOMLS:" in "".join(cell["source"])
            and "for config_path in GRAPH_SCALING_TOMLS:" in "".join(cell["source"])
            ]
    assert len(cells) == 1
    return cells[0]


def _values(value: Any) -> list[Any]:
    """Return nested display values so separate and combined displays can be checked."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (list, tuple)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


def test_each_notebook_result_is_displayed_before_the_next_run(tmp_path: Path) -> None:
    """Check all eight result identities and parsed files before the next run starts."""

    displayed: list[Any] = []
    calls: list[tuple[str, str]] = []

    def check_display(config: str, result: Path, start: int) -> None:
        """Require the display since the last run to contain this result's data."""

        values = [item for output in displayed[start:] for item in _values(output)]
        assert config in values
        assert result in values or str(result) in values
        assert {"state": "completed", "config": config} in values
        assert {"metric": config} in values

    def run(config: str, output_root: Path, kind: str) -> Path:
        """Create isolated factual files and verify the preceding display."""

        nonlocal display_start
        if calls:
            check_display(calls[-1][1], tmp_path / calls[-1][1], display_start)
        display_start = len(displayed)
        assert output_root == tmp_path
        calls.append((kind, config))
        result = tmp_path / config
        result.mkdir()
        (result / "status.json").write_text(json.dumps({"state": "completed", "config": config}), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps({"metric": config}), encoding="utf-8")
        return result

    display_start = 0
    namespace = {
                "ORDINARY_TOMLS": ORDINARY,
                "GRAPH_SCALING_TOMLS": GRAPH,
                "NOTEBOOK_OUTPUT_ROOT": tmp_path,
                "run_experiment": lambda config, root: run(config, root, "ordinary"),
                "run_graph_scaling": lambda config, root: run(config, root, "graph"),
                "display": lambda *values: displayed.extend(values),
                "json": json,
                "Path": Path,
                "_os_path": _os_path,
                }
    exec(compile(_loop_source(), str(NOTEBOOK), "exec"), namespace)

    assert calls == [("ordinary", config) for config in ORDINARY] + [("graph", config) for config in GRAPH]
    check_display(calls[-1][1], tmp_path / calls[-1][1], display_start)


@pytest.mark.parametrize("filename", ("status.json", "summary.json"))
@pytest.mark.parametrize("malformed", (False, True), ids=("missing", "malformed"))
def test_notebook_result_file_errors_propagate(tmp_path: Path, filename: str, malformed: bool) -> None:
    """Missing and malformed files raise their original file or JSON error."""

    result = tmp_path / "result"
    result.mkdir()
    for name in ("status.json", "summary.json"):
        if name != filename:
            (result / name).write_text("{}", encoding="utf-8")
        elif malformed:
            (result / name).write_text("{", encoding="utf-8")

    def run(config: str, output_root: Path) -> Path:
        """Return the prepared result without starting a worker."""

        assert config == ORDINARY[0]
        assert output_root == tmp_path
        return result

    namespace = {
                "ORDINARY_TOMLS": ORDINARY,
                "GRAPH_SCALING_TOMLS": GRAPH,
                "NOTEBOOK_OUTPUT_ROOT": tmp_path,
                "run_experiment": run,
                "run_graph_scaling": run,
                "display": lambda *values: None,
                "json": json,
                "Path": Path,
                "_os_path": _os_path,
                }
    error = json.JSONDecodeError if malformed else FileNotFoundError
    with pytest.raises(error):
        exec(compile(_loop_source(), str(NOTEBOOK), "exec"), namespace)


@pytest.mark.parametrize("route", ("ordinary", "graph"))
@pytest.mark.parametrize("relative", (False, True), ids=("absolute", "relative"))
@pytest.mark.parametrize("failure", ("none", "status_missing", "status_malformed",
                                      "summary_missing", "summary_malformed"))
def test_long_result_display_and_errors(tmp_path: Path, route: str, relative: bool, failure: str) -> None:
    """Exercise real long files, identity and errors on each independent loop."""

    if os.name != "nt":
        pytest.skip("requires Windows extended-length paths")
    result = tmp_path / ("long_result_" + "a" * 140)
    os.makedirs(_os_path(result))
    assert len(str(result / "status.json")) > 260
    assert len(str(result / "summary.json")) > 260
    for filename in ("status.json", "summary.json"):
        kind = filename.removesuffix(".json")
        if failure == f"{kind}_missing":
            continue
        payload = "{" if failure == f"{kind}_malformed" else json.dumps({"file": kind})
        with open(_os_path(result / filename), "w", encoding="utf-8") as stream:
            stream.write(payload)

    returned = result.relative_to(Path.cwd()) if relative else result
    shown: list[Any] = []
    calls: list[str] = []
    configs = ["first", "second"]

    def run(config: str, root: Path) -> Path:
        """Return the chosen identity and require the preceding display."""

        assert root == tmp_path
        if calls:
            assert shown[-1] == {"config_path": "first", "result_path": returned,
                                 "status": {"file": "status"}, "summary": {"file": "summary"}}
        calls.append(config)
        return returned

    namespace = {"ORDINARY_TOMLS": configs if route == "ordinary" else [],
                 "GRAPH_SCALING_TOMLS": configs if route == "graph" else [],
                 "NOTEBOOK_OUTPUT_ROOT": tmp_path, "run_experiment": run,
                 "run_graph_scaling": run, "display": shown.append,
                 "json": json, "Path": Path, "_os_path": _os_path}
    if failure == "none":
        exec(compile(_loop_source(), str(NOTEBOOK), "exec"), namespace)
        assert calls == configs
        assert namespace["results"] == {config: returned for config in configs}
        assert shown[-1] == {"config_path": "second", "result_path": returned,
                             "status": {"file": "status"}, "summary": {"file": "summary"}}
    else:
        error = FileNotFoundError if failure.endswith("missing") else json.JSONDecodeError
        with pytest.raises(error):
            exec(compile(_loop_source(), str(NOTEBOOK), "exec"), namespace)
        assert calls == ["first"]
        assert not shown


def test_notebook_setup_imports_real_path_helper() -> None:
    """Require the notebook's setup to import the helper used by the loops."""

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    imports = [node for source in sources for node in ast.walk(ast.parse(source))
               if isinstance(node, ast.ImportFrom) and node.module == "experiments.outputs"]
    assert any(alias.name == "_os_path" and alias.asname is None for node in imports for alias in node.names)
