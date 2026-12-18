"""Host-only checks for graph notebook result display."""

import ast
import json
import os
import subprocess
from pathlib import Path
from types import CodeType
from typing import Any

import pytest
from experiments.outputs import _os_path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = (
    "notebooks/diagnostics/mask_after_backward.ipynb",
    "notebooks/use_cases/graph_closed_16expert.ipynb",
)


@pytest.mark.parametrize("notebook", NOTEBOOKS)
@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("failure", ["none", "status_missing", "status_malformed", "status_nonobject",
                                      "summary_missing", "summary_malformed", "summary_nonobject"])
def test_graph_real_long_result(notebook: str, relative: bool, failure: str, tmp_path: Path) -> None:
    """Read real long result files and retain the runner's logical path."""
    paths, loop = notebook_loop(notebook)
    calls, shown = [], []
    result = tmp_path / ("long_" + "x" * 100) / ("nested_" + "y" * 100)
    os.makedirs(_os_path(result))
    assert len(str(result / "summary.json")) > 260
    logical = result.relative_to(ROOT) if relative else result
    for name in ("status", "summary"):
        if failure == f"{name}_missing":
            continue
        content = "{" if failure == f"{name}_malformed" else "[]" if failure == f"{name}_nonobject" else json.dumps({"kind": name})
        with open(_os_path(result / f"{name}.json"), "w", encoding="utf-8") as stream:
            stream.write(content)

    def runner(config: str, root: Path) -> Path:
        assert len(shown) == len(calls)
        calls.append(config)
        return logical

    namespace = {"TOMLS": paths[:2], "NOTEBOOK_OUTPUT_ROOT": tmp_path, "run_graph_scaling": runner,
                 "display": shown.append, "json": json, "Path": Path}
    if failure == "none":
        exec(loop, namespace)
        assert namespace["results"] == dict.fromkeys(paths[:2], logical)
        assert shown == [{"config_path": config, "result_directory": str(logical),
                          "status": {"kind": "status"}, "summary": {"kind": "summary"}}
                         for config in paths[:2]]
    else:
        error = FileNotFoundError if failure.endswith("missing") else json.JSONDecodeError if failure.endswith("malformed") else ValueError
        with pytest.raises(error):
            exec(loop, namespace)
        assert calls == paths[:1] and shown == []


def notebook_loop(notebook: str) -> tuple[list[str], CodeType]:
    """Return the literal config paths and compiled loop from a notebook."""
    document = json.loads((ROOT / notebook).read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    assignments = [node for cell in cells for node in ast.parse(cell).body
                   if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "TOMLS" for target in node.targets)]
    paths = ast.literal_eval(assignments[0].value)
    loop = next(cell for cell in cells if "for config_path in TOMLS" in cell)
    return paths, compile(loop, notebook, "exec")


def write_result(result: Path, index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write distinct fake graph status and summary objects to a temporary result."""
    result.mkdir()
    status = {"state": "completed", "index": index}
    summary = {"index": index, "nested": {"value": [index, index + 1]}}
    (result / "status.json").write_text(json.dumps(status), encoding="utf-8")
    (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return status, summary


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_graph_notebooks_display_each_result_before_next_run(notebook: str, tmp_path: Path) -> None:
    """Display each complete result before invoking the next config."""
    paths, loop = notebook_loop(notebook)
    calls, shown, results = [], [], []

    def runner(config: str, root: Path) -> Path:
        """Write one fake result and require the previous display first."""
        assert len(shown) == len(calls)
        calls.append(config)
        result = tmp_path / str(len(calls))
        status, summary = write_result(result, len(calls))
        results.append((result, status, summary))
        assert root == tmp_path
        return result

    namespace = {"TOMLS": paths, "NOTEBOOK_OUTPUT_ROOT": tmp_path, "run_graph_scaling": runner,
                 "display": shown.append, "json": json, "Path": Path}
    exec(loop, namespace)
    assert calls == paths
    assert namespace["results"] == dict(zip(paths, (item[0] for item in results)))
    assert shown == [{"config_path": path, "result_directory": str(result), "status": status, "summary": summary}
                     for path, (result, status, summary) in zip(paths, results)]


@pytest.mark.parametrize("notebook", NOTEBOOKS)
@pytest.mark.parametrize("filename", ["status.json", "summary.json"])
@pytest.mark.parametrize("invalid", ["missing", "malformed", "nonobject"])
def test_graph_notebooks_reject_missing_or_malformed_results(notebook: str, filename: str, invalid: str, tmp_path: Path) -> None:
    """Stop before the next config when either result file is invalid."""
    paths, loop = notebook_loop(notebook)
    calls, shown = [], []

    def runner(config: str, root: Path) -> Path:
        """Write a result with the selected invalid or missing file."""
        calls.append(config)
        result = tmp_path / "result"
        result.mkdir()
        for name in ("status.json", "summary.json"):
            if name == filename and invalid == "missing":
                continue
            content = "{" if name == filename and invalid == "malformed" else (
                "[]" if name == filename and invalid == "nonobject" else "{}")
            (result / name).write_text(content, encoding="utf-8")
        return result

    namespace = {"TOMLS": paths, "NOTEBOOK_OUTPUT_ROOT": tmp_path, "run_graph_scaling": runner,
                 "display": shown.append, "json": json, "Path": Path}
    error = {"missing": FileNotFoundError, "malformed": json.JSONDecodeError, "nonobject": ValueError}[invalid]
    with pytest.raises(error):
        exec(loop, namespace)
    assert calls == paths[:1]
    assert shown == []


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_graph_notebooks_propagate_worker_failure(notebook: str, tmp_path: Path) -> None:
    """Keep the first display and propagate the same second-run error."""
    paths, loop = notebook_loop(notebook)
    calls, shown = [], []
    failure = subprocess.CalledProcessError(7, "fake-worker")

    def runner(config: str, root: Path) -> Path:
        """Return one fake result, then raise the controlled worker error."""
        calls.append(config)
        if len(calls) == 2:
            raise failure
        result = tmp_path / "first"
        write_result(result, 1)
        return result

    namespace = {"TOMLS": paths, "NOTEBOOK_OUTPUT_ROOT": tmp_path, "run_graph_scaling": runner,
                 "display": shown.append, "json": json, "Path": Path}
    with pytest.raises(subprocess.CalledProcessError) as caught:
        exec(loop, namespace)
    assert caught.value is failure
    assert calls == paths[:2]
    assert shown == [{"config_path": paths[0], "result_directory": str(tmp_path / "first"),
                      "status": {"state": "completed", "index": 1},
                      "summary": {"index": 1, "nested": {"value": [1, 2]}}}]
