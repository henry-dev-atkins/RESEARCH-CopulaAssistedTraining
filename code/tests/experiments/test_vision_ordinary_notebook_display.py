"""Check ordinary vision notebook result display without starting workers."""

import ast
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from experiments.outputs import ExistingResultError, OrdinaryResultStatus, _os_path


ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("mnist/linear", "SECTION_13_9_TOMLS", "results"),
    ("mnist/linear", "EXECUTION_TOMLS", "paper_results"),
    ("mnist/linear", "SWEEP_TOMLS", "sweep_results"),
    ("mnist_mlp", "TOMLS", "results"),
    ("mnist_convnet", "TOMLS", "results"),
    ("fashion_linear", "EXECUTION_TOMLS", "results"),
    ("fashion_mlp", "TOMLS", "results"),
    ("fashion_convnet", "TOMLS", "results"),
    ("student_mnist49", "TOMLS", "results"),
]


def _loop(case: tuple[str, str, str]) -> tuple[list[str], str]:
    """Read a notebook's literal config list and corresponding loop cell."""

    name, list_name, _ = case
    document = json.loads((ROOT / "notebooks/use_cases" / f"{name}.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    assignments = [node for source in sources for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(target, ast.Name) and target.id == list_name for target in node.targets)]
    loops = [source for source in sources if f"for config_path in {list_name}:" in source]
    assert len(assignments) == len(loops) == 1
    paths = ast.literal_eval(assignments[0].value)
    assert isinstance(paths, list) and len(paths) > 1 and len(paths) == len(set(paths))
    return paths, loops[0]


def _status(step: int) -> dict[str, Any]:
    """Return a valid completed ordinary status for the given step."""

    return {"format": "cat_status", "state": "completed", "completed_global_step": step,
            "failure_stage": None, "failed_section": None,
            "exception_type": None, "exception_message": None}


def _values(value: Any) -> list[Any]:
    """Flatten displayed containers while retaining their complete values."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (list, tuple)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


def _execute(case: tuple[str, str, str], paths: list[str], source: str, root: Path,
             run: Callable[[str, Path], Path], shown: list[Any],
             monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Execute one notebook loop with a fake runner and captured displays."""

    def display(*values: Any) -> None:
        """Capture displayed values in order."""

        shown.extend(values)

    monkeypatch.setattr("IPython.display.display", display)
    namespace = {case[1]: paths, "NOTEBOOK_OUTPUT_ROOT": root, "Path": Path,
                 "run_experiment": run, "display": display, "json": json}
    exec(compile(source, case[0], "exec"), namespace)
    return namespace


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("failure", ["none", "status_missing", "status_malformed", "summary_missing",
                                    "summary_malformed", "summary_nonobject", "checks_missing"])
def test_vision_notebook_real_long_result(case: tuple[str, str, str], relative: bool, failure: str,
                                          tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read real long result files without changing identity or failure behaviour."""

    if os.name != "nt":
        pytest.skip("requires Windows extended-length paths")
    paths, source = _loop(case)
    result = tmp_path / ("long_result_" + "a" * 140)
    os.makedirs(_os_path(result))
    assert len(str(result / "summary.json")) > 260
    assert result.is_relative_to(ROOT / "temp" / "tests" / "pytest_tmp_path")
    payloads = {"status": json.dumps(_status(1)), "summary": json.dumps({"checks": {"actual": 1}})}
    for kind, payload in payloads.items():
        if failure == f"{kind}_missing":
            continue
        if failure == f"{kind}_malformed":
            payload = "{"
        elif kind == "summary" and failure == "summary_nonobject":
            payload = "[]"
        elif kind == "summary" and failure == "checks_missing":
            payload = "{}"
        with open(_os_path(result / f"{kind}.json"), "w", encoding="utf-8") as stream:
            stream.write(payload)
    returned = result.relative_to(ROOT) if relative else result
    calls: list[str] = []
    shown: list[Any] = []

    def run(config: str, root: Path) -> Path:
        """Return the real result and check the previous display."""

        if calls:
            assert shown[-1]["result_dir"] == returned
            assert shown[-1]["summary"] == {"checks": {"actual": 1}}
        calls.append(config)
        return returned

    if failure == "none":
        namespace = _execute(case, paths[:2], source, tmp_path, run, shown, monkeypatch)
        assert calls == paths[:2]
        assert namespace[case[2]] == {path: returned for path in paths[:2]}
        assert shown[-1]["status"] == OrdinaryResultStatus(**_status(1))
        assert shown[-1]["result_dir"] == returned
    else:
        error = (ExistingResultError if failure == "status_missing" else
                 json.JSONDecodeError if failure.endswith("malformed") else
                 FileNotFoundError if failure == "summary_missing" else ValueError)
        with pytest.raises(error):
            _execute(case, paths[:2], source, tmp_path, run, shown, monkeypatch)
        assert calls == paths[:1] and not shown


def test_student_notebook_converts_summary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the converted Student summary before launching the next result."""

    import experiments.outputs as outputs

    case = CASES[-1]
    paths, source = _loop(case)
    results = [tmp_path / "first", tmp_path / "second"]
    for index, result in enumerate(results):
        result.mkdir()
        (result / "status.json").write_text(json.dumps(_status(index)), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps({"checks": {}, "original": index}), encoding="utf-8")
    converted = tmp_path / "converted.json"
    expected = {"checks": {}, "converted": True}
    converted.write_text(json.dumps(expected), encoding="utf-8")
    original = outputs._os_path
    seen: list[Path] = []

    def convert(path: Path) -> str:
        """Redirect only the first summary while retaining real status reads."""

        seen.append(path)
        return original(converted if path == results[0] / "summary.json" else path)

    monkeypatch.setattr(outputs, "_os_path", convert)
    calls: list[str] = []
    shown: list[Any] = []

    def run(config: str, root: Path) -> Path:
        """Return two fixture results and check the first display before the second."""

        assert root == tmp_path
        if calls:
            assert shown[-1]["status"] == OrdinaryResultStatus(**_status(0))
            assert shown[-1]["summary"] == expected
        index = len(calls)
        assert config == paths[index]
        calls.append(config)
        return results[index]

    namespace = _execute(case, paths[:2], source, tmp_path, run, shown, monkeypatch)
    assert results[0] / "summary.json" in seen
    assert calls == paths[:2]
    assert namespace[case[2]] == dict(zip(paths[:2], results))


@pytest.mark.parametrize("case", CASES)
def test_ordinary_vision_notebooks_display_each_result_before_next_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, str]) -> None:
    """Check each returned result is displayed before the next run."""

    paths, source = _loop(case)
    shown, calls = [], []
    start = 0

    def check(index: int, offset: int) -> None:
        """Check the displayed evidence for one result."""

        values = [item for output in shown[offset:] for item in _values(output)]
        result = tmp_path / str(index)
        assert paths[index] in values
        assert result in values or str(result) in values
        assert OrdinaryResultStatus(**_status(index)) in values
        assert {"checks": {"quality": index}, "payload": [index, "full"]} in values

    def run(config: str, root: Path) -> Path:
        """Create distinct result evidence for one fake run."""

        nonlocal start
        index = len(calls)
        if index:
            check(index - 1, start)
        start = len(shown)
        assert config == paths[index] and root == tmp_path
        calls.append(config)
        result = tmp_path / str(index)
        result.mkdir()
        (result / "status.json").write_text(json.dumps(_status(index)), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps(
            {"checks": {"quality": index}, "payload": [index, "full"]}), encoding="utf-8")
        return result

    namespace = _execute(case, paths, source, tmp_path, run, shown, monkeypatch)
    assert calls == paths
    assert namespace[case[2]] == {config: tmp_path / str(index) for index, config in enumerate(paths)}
    check(len(paths) - 1, start)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("failure", ["status_missing", "status_malformed", "status_invalid",
                                    "summary_missing", "summary_malformed", "summary_nonobject",
                                    "checks_missing", "checks_nonobject"])
def test_ordinary_vision_notebooks_reject_missing_or_malformed_results(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, str],
        failure: str) -> None:
    """Stop at the first result when its saved evidence is invalid."""

    paths, source = _loop(case)
    result = tmp_path / "result"
    result.mkdir()
    if failure != "status_missing":
        (result / "status.json").write_text(
            "{" if failure == "status_malformed" else "{}" if failure == "status_invalid"
            else json.dumps(_status(1)), encoding="utf-8")
    if failure != "summary_missing":
        payload = {"summary_malformed": "{", "summary_nonobject": "[]", "checks_missing": "{}",
                   "checks_nonobject": '{"checks": []}'}.get(failure, '{"checks": {}}')
        (result / "summary.json").write_text(payload, encoding="utf-8")
    calls = []

    def run(config: str, root: Path) -> Path:
        """Return the result containing the selected failure."""

        assert root == tmp_path
        calls.append(config)
        return result

    error = (ExistingResultError if failure in {"status_missing", "status_invalid"} else
             json.JSONDecodeError if failure.endswith("malformed") else
             FileNotFoundError if failure == "summary_missing" else ValueError)
    with pytest.raises(error):
        _execute(case, paths, source, tmp_path, run, [], monkeypatch)
    assert calls == paths[:1]


@pytest.mark.parametrize("case", CASES)
def test_ordinary_vision_notebooks_propagate_worker_failure(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, str]) -> None:
    """Retain the first display and propagate the second run's exception."""

    paths, source = _loop(case)
    result = tmp_path / "result"
    result.mkdir()
    (result / "status.json").write_text(json.dumps(_status(1)), encoding="utf-8")
    summary = {"checks": {"quality": True}, "value": 7}
    (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    failure = subprocess.CalledProcessError(7, "fake-worker")
    calls, shown = [], []

    def run(config: str, root: Path) -> Path:
        """Return one result and raise the original error on the next call."""

        assert root == tmp_path
        calls.append(config)
        if len(calls) == 2:
            raise failure
        return result

    with pytest.raises(subprocess.CalledProcessError) as caught:
        _execute(case, paths, source, tmp_path, run, shown, monkeypatch)
    assert caught.value is failure and calls == paths[:2]
    values = [item for output in shown for item in _values(output)]
    assert paths[0] in values and (result in values or str(result) in values)
    assert OrdinaryResultStatus(**_status(1)) in values and summary in values
