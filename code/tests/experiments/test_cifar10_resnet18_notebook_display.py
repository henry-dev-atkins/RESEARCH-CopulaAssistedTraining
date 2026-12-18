"""Check CIFAR-10 ResNet18 notebook display without starting workers."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest

from experiments.outputs import ExistingResultError, OrdinaryResultStatus
import experiments.outputs as outputs


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/use_cases/cifar10_resnet18.ipynb"


def _setup(monkeypatch: pytest.MonkeyPatch, run: Callable[..., Path],
           shown: list[Any], override: Path | None) -> tuple[dict[str, Any], str, list[str]]:
    """Execute the actual setup with a fake runner and return its loop and literal paths."""

    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = [source for source in sources if "TOMLS = [" in source]
    loops = [source for source in sources if "for config_path in EXECUTION_TOMLS:" in source]
    assert len(setup) == len(loops) == 1
    assignments = [node for node in ast.parse(setup[0]).body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "TOMLS"]
    assert len(assignments) == 1
    paths = ast.literal_eval(assignments[0].value)
    assert isinstance(paths, list) and paths and len(paths) == len(set(paths))
    runner = ModuleType("experiments.runner")
    runner.run_experiment = run
    monkeypatch.setitem(sys.modules, "experiments.runner", runner)
    if override is None:
        monkeypatch.delenv("CAT_NOTEBOOK_OUTPUT_ROOT", raising=False)
    else:
        monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(override))

    def display(*values: Any) -> None:
        """Collect displayed objects in their original order."""

        shown.extend(values)

    monkeypatch.setattr("IPython.display.display", display)
    namespace: dict[str, Any] = {"display": display}
    exec(compile(setup[0], str(NOTEBOOK), "exec"), namespace)
    return namespace, loops[0], paths


def _status(step: int) -> dict[str, Any]:
    """Return a valid completed ordinary status for the given step."""

    return {"format": "cat_status", "state": "completed", "completed_global_step": step,
            "failure_stage": None, "failed_section": None, "exception_type": None, "exception_message": None}


def _values(value: Any) -> list[Any]:
    """Flatten displayed containers while retaining complete values."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (list, tuple)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


@pytest.mark.parametrize("override", [False, True])
def test_cifar10_resnet18_displays_each_result_before_next_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool) -> None:
    """Check every config, root, status, full summary and result mapping in order."""

    shown: list[Any] = []
    calls: list[str] = []
    results: list[Path] = []
    offset = 0
    expected_root = tmp_path / "custom" if override else Path("outputs/notebooks/use_cases/cifar10_resnet18")
    namespace: dict[str, Any] = {}
    paths: list[str] = []

    def check(index: int, start: int) -> None:
        """Check evidence for the previous result before another run."""

        values = [item for output in shown[start:] for item in _values(output)]
        assert paths[index] in values
        assert results[index] in values or str(results[index]) in values
        assert OrdinaryResultStatus(**_status(index)) in values
        assert {"checks": {"quality": index}, "payload": [index, "complete"]} in values

    def run(config: str, root: Path) -> Path:
        """Return one distinct fake result after checking the prior display."""

        nonlocal offset
        index = len(calls)
        if index:
            check(index - 1, offset)
        offset = len(shown)
        assert config == paths[index] and root == expected_root
        calls.append(config)
        result = tmp_path / str(index)
        result.mkdir()
        (result / "status.json").write_text(json.dumps(_status(index)), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps(
            {"checks": {"quality": index}, "payload": [index, "complete"]}), encoding="utf-8")
        results.append(result)
        return result

    namespace, loop, paths = _setup(monkeypatch, run, shown, expected_root if override else None)
    assert namespace["TOMLS"] == paths and namespace["NOTEBOOK_OUTPUT_ROOT"] == expected_root
    exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert calls == paths
    assert namespace["results"] == dict(zip(paths, results, strict=True))
    check(len(paths) - 1, offset)


@pytest.mark.parametrize("failure", ["status_missing", "status_malformed", "status_invalid",
                                    "summary_missing", "summary_malformed", "summary_nonobject",
                                    "checks_missing", "checks_nonobject"])
def test_cifar10_resnet18_rejects_invalid_result_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Stop before the next run when result evidence is missing or invalid."""

    calls: list[str] = []

    def run(config: str, root: Path) -> Path:
        """Create one result with the selected evidence failure."""

        calls.append(config)
        result = tmp_path / str(len(calls))
        result.mkdir()
        status = result / "status.json"
        summary = result / "summary.json"
        if failure != "status_missing":
            status.write_text("{" if failure == "status_malformed" else
                              "{}" if failure == "status_invalid" else json.dumps(_status(0)), encoding="utf-8")
        if failure != "summary_missing":
            value = {"summary_malformed": "{", "summary_nonobject": "[]", "checks_missing": "{}",
                     "checks_nonobject": '{"checks": []}'}.get(failure, '{"checks": {}}')
            summary.write_text(value, encoding="utf-8")
        return result

    namespace, loop, paths = _setup(monkeypatch, run, [], tmp_path)
    error = (ExistingResultError if failure in {"status_missing", "status_invalid"} else
             json.JSONDecodeError if failure.endswith("malformed") else
             FileNotFoundError if failure == "summary_missing" else ValueError)
    with pytest.raises(error):
        exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert calls == paths[:1]


def test_cifar10_resnet18_propagates_runner_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the first display and propagate the original second-run exception."""

    calls: list[str] = []
    shown: list[Any] = []
    failure = subprocess.CalledProcessError(7, "fake-worker")
    result = tmp_path / "first"
    result.mkdir()
    (result / "status.json").write_text(json.dumps(_status(1)), encoding="utf-8")
    summary = {"checks": {"quality": True}, "payload": ["complete"]}
    (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def run(config: str, root: Path) -> Path:
        """Return the first result and raise the exact error on the second call."""

        assert root == tmp_path
        calls.append(config)
        if len(calls) == 2:
            raise failure
        return result

    namespace, loop, paths = _setup(monkeypatch, run, shown, tmp_path)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert caught.value is failure and calls == paths[:2]
    values = [item for output in shown for item in _values(output)]
    assert paths[0] in values and (result in values or str(result) in values)
    assert OrdinaryResultStatus(**_status(1)) in values and summary in values


def test_cifar10_resnet18_converts_summary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The execution cell converts the exact summary path before displaying it."""

    shown: list[Any] = []
    calls: list[str] = []
    target = tmp_path / "first" / "summary.json"
    replacement = tmp_path / "replacement.json"
    replacement.write_text('{"checks": {"marker": "converted"}}', encoding="utf-8")
    original = outputs._os_path
    converted: list[Path] = []

    def convert(path: Path) -> str:
        """Redirect only the target summary while preserving status reads."""

        if path == target:
            converted.append(path)
            return original(replacement)
        return original(path)

    def run(config: str, root: Path) -> Path:
        """Return two local result directories and verify the first display."""

        if calls:
            assert {"checks": {"marker": "converted"}} in [v for item in shown for v in _values(item)]
        result = tmp_path / ("first" if not calls else "second")
        result.mkdir()
        (result / "status.json").write_text(json.dumps(_status(len(calls))), encoding="utf-8")
        (result / "summary.json").write_text('{"checks": {"marker": "original"}}', encoding="utf-8")
        calls.append(config)
        return result

    namespace, loop, paths = _setup(monkeypatch, run, shown, tmp_path)
    namespace["EXECUTION_TOMLS"] = paths[:2]
    monkeypatch.setattr(outputs, "_os_path", convert)
    exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert calls == paths[:2] and converted == [target]


@pytest.mark.skipif(os.name != "nt", reason="Windows long-path check")
@pytest.mark.parametrize("relative", [False, True])
def test_cifar10_resnet18_real_long_summary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 relative: bool) -> None:
    """Display real long-path summary and status for absolute and relative results."""

    result = tmp_path / ("a" * 90) / ("b" * 90) / "result"
    assert len(str(result / "summary.json")) > 260
    os.makedirs(outputs._os_path(result))
    summary = {"checks": {"quality": 4}, "payload": ["complete", 4]}
    for name, value in (("status.json", _status(4)), ("summary.json", summary)):
        with open(outputs._os_path(result / name), "w", encoding="utf-8") as stream:
            json.dump(value, stream)
    shown: list[Any] = []
    returned = result.relative_to(Path.cwd()) if relative else result

    def run(config: str, root: Path) -> Path:
        """Return the real fixture path without starting a worker."""

        return returned

    namespace, loop, paths = _setup(monkeypatch, run, shown, tmp_path)
    namespace["EXECUTION_TOMLS"] = paths[:1]
    exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert shown == [{"config": paths[0], "result_dir": returned,
                      "status": OrdinaryResultStatus(**_status(4)), "summary": summary}]
