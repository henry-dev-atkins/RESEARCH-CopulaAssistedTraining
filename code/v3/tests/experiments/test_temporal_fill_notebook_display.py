"""Check temporal-fill notebook result display without running experiments."""

from __future__ import annotations

import ast
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from experiments.outputs import ExistingResultError, OrdinaryResultStatus, _os_path


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/studies/temporal_fill.ipynb"


def _notebook_cells() -> tuple[list[str], str]:
    """Read the literal execution paths and the actual run-loop cell."""

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assignments = [node for source in sources for node in ast.parse(source).body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "EXECUTION_TOMLS"
                           for target in node.targets)]
    loops = [source for source in sources if "for config_path in EXECUTION_TOMLS:" in source]
    assert len(assignments) == len(loops) == 1
    paths = ast.literal_eval(assignments[0].value)
    assert isinstance(paths, list) and len(paths) == 18 and len(set(paths)) == 18
    return paths, loops[0]


def _status(step: int) -> dict[str, Any]:
    """Return a valid ordinary status document for a confirmed step."""

    return {"format": "cat_status", "state": "completed", "completed_global_step": step,
            "failure_stage": None, "failed_section": None,
            "exception_type": None, "exception_message": None}


def _values(value: Any) -> list[Any]:
    """Flatten displayed containers while retaining complete displayed objects."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (tuple, list)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


def _execute(paths: list[str], source: str, root: Path, run: Any, displayed: list[Any]) -> dict[str, Any]:
    """Execute only the run loop with an in-process runner and display collector."""

    namespace = {"EXECUTION_TOMLS": paths, "NOTEBOOK_OUTPUT_ROOT": root, "Path": Path,
                 "run_experiment": run, "display": lambda *values: displayed.extend(values)}
    exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    return namespace


def test_each_temporal_fill_result_is_displayed_before_next_run(tmp_path: Path) -> None:
    """Check all literal paths, real status objects and summaries in run order."""

    paths, source = _notebook_cells()
    displayed: list[Any] = []
    calls: list[str] = []
    display_start = 0

    def check_result(index: int, start: int) -> None:
        values = [item for output in displayed[start:] for item in _values(output)]
        result = tmp_path / str(index)
        assert paths[index] in values
        assert result in values or str(result) in values
        assert OrdinaryResultStatus(**_status(index)) in values
        assert {"checks": {"quality": index}, "payload": [index, "full"]} in values

    def run(config: str, output_root: Path) -> Path:
        nonlocal display_start
        index = len(calls)
        if index:
            check_result(index - 1, display_start)
        display_start = len(displayed)
        assert config == paths[index] and output_root == tmp_path
        calls.append(config)
        result = tmp_path / str(index)
        result.mkdir()
        (result / "status.json").write_text(json.dumps(_status(index)), encoding="utf-8")
        (result / "summary.json").write_text(
            json.dumps({"checks": {"quality": index}, "payload": [index, "full"]}), encoding="utf-8"
        )
        return result

    namespace = _execute(paths, source, tmp_path, run, displayed)
    assert calls == paths
    assert namespace["results"] == {config: tmp_path / str(index) for index, config in enumerate(paths)}
    check_result(17, display_start)


@pytest.mark.parametrize("case", ["status_missing", "status_malformed", "status_invalid",
                                  "summary_missing", "summary_malformed", "summary_nonobject",
                                  "checks_missing", "checks_nonobject"])
def test_temporal_fill_missing_or_malformed_result_stops_execution(tmp_path: Path, case: str) -> None:
    """Reject missing or invalid evidence without starting the next trajectory."""

    paths, source = _notebook_cells()
    result = tmp_path / "result"
    result.mkdir()
    status = result / "status.json"
    summary = result / "summary.json"
    status.write_text(json.dumps(_status(1)), encoding="utf-8")
    summary.write_text(json.dumps({"checks": {}}), encoding="utf-8")
    if case == "status_missing":
        status.unlink()
    elif case == "status_malformed":
        status.write_text("{", encoding="utf-8")
    elif case == "status_invalid":
        status.write_text("{}", encoding="utf-8")
    elif case == "summary_missing":
        summary.unlink()
    elif case == "summary_malformed":
        summary.write_text("{", encoding="utf-8")
    elif case == "summary_nonobject":
        summary.write_text("[]", encoding="utf-8")
    elif case == "checks_missing":
        summary.write_text("{}", encoding="utf-8")
    else:
        summary.write_text('{"checks": []}', encoding="utf-8")
    calls: list[str] = []

    def run(config: str, output_root: Path) -> Path:
        assert output_root == tmp_path
        calls.append(config)
        return result

    error = (ExistingResultError if case in {"status_missing", "status_invalid"} else
             json.JSONDecodeError if case.endswith("malformed") else
             FileNotFoundError if case == "summary_missing" else ValueError)
    with pytest.raises(error):
        _execute(paths, source, tmp_path, run, [])
    assert calls == paths[:1]


def test_temporal_fill_worker_failure_propagates_and_stops_execution(tmp_path: Path) -> None:
    """Retain the first display and propagate the original second-run failure."""

    paths, source = _notebook_cells()
    result = tmp_path / "result"
    result.mkdir()
    (result / "status.json").write_text(json.dumps(_status(1)), encoding="utf-8")
    summary = {"checks": {"quality": True}, "value": 7}
    (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    failure = subprocess.CalledProcessError(7, "fake-worker")
    calls: list[str] = []
    displayed: list[Any] = []

    def run(config: str, output_root: Path) -> Path:
        assert output_root == tmp_path
        calls.append(config)
        if len(calls) == 2:
            raise failure
        return result

    with pytest.raises(subprocess.CalledProcessError) as caught:
        _execute(paths, source, tmp_path, run, displayed)
    assert caught.value is failure and calls == paths[:2]
    values = [item for output in displayed for item in _values(output)]
    assert paths[0] in values and (result in values or str(result) in values)
    assert OrdinaryResultStatus(**_status(1)) in values and summary in values


def test_temporal_fill_reads_result_from_long_windows_path(tmp_path: Path) -> None:
    """The notebook reads a real result file when its Windows path exceeds 260 characters."""

    if os.name != "nt":
        pytest.skip("requires Windows extended-length paths")
    paths, source = _notebook_cells()
    result = tmp_path / ("temporal_result_" + "a" * 150)
    os.makedirs(_os_path(result))
    assert len(str(result / "summary.json")) > 260
    for name, payload in (("status.json", _status(1)), ("summary.json", {"checks": {}})):
        with open(_os_path(result / name), "w", encoding="utf-8") as stream:
            json.dump(payload, stream)
    displayed: list[Any] = []
    _execute(paths[:1], source, tmp_path, lambda config, root: result, displayed)
    assert {"checks": {}} in [item for output in displayed for item in _values(output)]
