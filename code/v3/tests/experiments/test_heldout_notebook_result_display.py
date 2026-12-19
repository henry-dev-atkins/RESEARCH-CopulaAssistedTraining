"""Check held-out notebook displays and exact producer bindings on the host."""

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from experiments.outputs import DiagnosticResultStatus, ExistingResultError, OrdinaryResultStatus, _os_path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/use_cases/heldout_linear_mnist.ipynb"


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("failure", ["none", "producer_status_missing", "producer_status_malformed",
    "producer_summary_missing", "producer_summary_malformed", "producer_summary_nonobject", "producer_checks_missing",
    "provenance_missing", "provenance_malformed", "provenance_nonobject", "index_missing",
    "diagnostic_status_missing", "diagnostic_status_malformed", "diagnostic_summary_missing",
    "diagnostic_summary_malformed", "diagnostic_summary_nonobject"])
def test_heldout_real_long_result(relative: bool, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise actual notebook loops and exact producer binding on long files."""
    shown, calls = [], []
    base = tmp_path / ("long_" + "x" * 100) / ("nested_" + "y" * 100)
    producer, diagnostic = base / "producer", base / "diagnostic"
    index_bytes = b'{"real": "index bytes"}'
    for result in (producer, diagnostic):
        os.makedirs(_os_path(result))
        assert len(str(result / "status.json")) > 260
    os.makedirs(_os_path(producer / "snapshots"))
    files = {
        "producer_status": (producer / "status.json", json.dumps(_status(0))),
        "producer_summary": (producer / "summary.json", '{"checks": {"ok": true}}'),
        "provenance": (producer / "provenance.json", '{"resolved_toml_sha256": "resolved-digest"}'),
        "diagnostic_status": (diagnostic / "status.json", json.dumps(_status(1))),
        "diagnostic_summary": (diagnostic / "diagnostic_summary.json", '{"metric": 3}'),
    }
    for key, (path, content) in files.items():
        if failure == key + "_missing":
            continue
        if failure == key + "_malformed":
            content = "{"
        elif failure == key + "_nonobject":
            content = "[]"
        elif key == "producer_summary" and failure == "producer_checks_missing":
            content = "{}"
        with open(_os_path(path), "w", encoding="utf-8") as stream:
            stream.write(content)
    if failure != "index_missing":
        with open(_os_path(producer / "snapshots/index.json"), "wb") as stream:
            stream.write(index_bytes)
    logical_producer = producer.relative_to(ROOT) if relative else producer
    logical_diagnostic = diagnostic.relative_to(ROOT) if relative else diagnostic
    namespace: dict[str, Any] = {}

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        assert len(shown) == len(calls)
        calls.append(config)
        if len(calls) == 1:
            assert kwargs == {}
            return logical_producer
        assert namespace["suite_seed"](config) == namespace["suite_seed"](calls[0])
        assert kwargs == {"artifact_bindings": {"producer_snapshot_index": {
            "path": (producer / "snapshots/index.json").resolve().relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(index_bytes).hexdigest(),
            "producer_resolved_toml_sha256": "resolved-digest"}}}
        return logical_diagnostic

    namespace, loop = _setup(monkeypatch, run, tmp_path, shown)
    namespace["PRODUCER_TOMLS"] = namespace["PRODUCER_TOMLS"][:1]
    namespace["DIAGNOSTIC_TOMLS"] = [next(path for path in namespace["DIAGNOSTIC_TOMLS"] if "/seed0/" in path)]
    if failure == "none":
        exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
        assert namespace["results"] == dict(zip(calls, (logical_producer, logical_diagnostic), strict=True))
        assert shown == [{"config": calls[0], "result_dir": logical_producer, "status": OrdinaryResultStatus(**_status(0)),
                          "summary": {"checks": {"ok": True}}},
                         {"config": calls[1], "result_dir": logical_diagnostic, "status": DiagnosticResultStatus(**_status(1)),
                          "summary": {"metric": 3}}]
    else:
        error = (ExistingResultError if failure.endswith("status_missing") else
                 json.JSONDecodeError if failure.endswith("malformed") else
                 FileNotFoundError if failure.endswith("missing") and failure != "producer_checks_missing" else
                 TypeError if failure == "provenance_nonobject" else ValueError)
        with pytest.raises(error):
            exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
        assert len(calls) == (2 if failure.startswith("diagnostic_") else 1)


def _cells() -> tuple[list[str], str, str]:
    """Read the notebook's code cells, setup and actual execution cell."""

    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = [source for source in sources if "PRODUCER_TOMLS = [" in source]
    loops = [source for source in sources if "for config_path in PRODUCER_TOMLS:" in source]
    assert len(setup) == len(loops) == 1
    return sources, setup[0], loops[0]


def _setup(monkeypatch: pytest.MonkeyPatch, runner: Any, root: Path, shown: list[Any]) -> tuple[dict[str, Any], str]:
    """Execute real notebook setup with a fake runner and display collector."""

    _, setup, loop = _cells()
    module = ModuleType("experiments.runner")
    module.run_experiment = runner
    monkeypatch.setitem(sys.modules, "experiments.runner", module)
    monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(root))

    def display(*values: Any) -> None:
        """Capture the notebook's displayed objects."""

        shown.extend(values)

    monkeypatch.setattr("IPython.display.display", display)
    namespace: dict[str, Any] = {"display": display}
    exec(compile(setup, str(NOTEBOOK), "exec"), namespace)
    return namespace, loop


def _status(step: int) -> dict[str, Any]:
    """Return a valid completed result status for the requested step."""

    return {"format": "cat_status", "state": "completed", "completed_global_step": step,
            "failure_stage": None, "failed_section": None, "exception_type": None, "exception_message": None}


def _result(root: Path, index: int, producer: bool) -> Path:
    """Write fake result evidence and real index bytes for one runner return."""

    result = root / str(index)
    result.mkdir()
    (result / "status.json").write_text(json.dumps(_status(index)), encoding="utf-8")
    summary = {"checks": {"index": index}, "extra": [index, "producer"]} if producer else {
        "metric": index, "extra": [index, "diagnostic"]}
    name = "summary.json" if producer else "diagnostic_summary.json"
    (result / name).write_text(json.dumps(summary), encoding="utf-8")
    if producer:
        (result / "provenance.json").write_text(json.dumps({"resolved_toml_sha256": f"digest-{index}"}), encoding="utf-8")
        (result / "snapshots").mkdir()
        (result / "snapshots/index.json").write_bytes(f"index-{index}".encode())
    return result


def _values(value: Any) -> list[Any]:
    """Flatten displayed containers while preserving complete objects."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (tuple, list)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


def test_heldout_notebook_literal_inventory_matches_spec() -> None:
    """Verify every literal held-out path and both complete paper inventories."""

    sources, _, _ = _cells()
    lists: dict[str, list[str]] = {}
    for source in sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"TOMLS", "PRODUCER_TOMLS", "DIAGNOSTIC_TOMLS"}:
                    assert name not in lists
                    value = ast.literal_eval(node.value)
                    assert isinstance(value, list) and all(isinstance(path, str) for path in value)
                    assert len(value) == len(set(value))
                    assert all((ROOT / path).is_file() for path in value)
                    lists[name] = value
    assert lists and {"PRODUCER_TOMLS", "DIAGNOSTIC_TOMLS"} <= lists.keys()
    producer, diagnostic = lists["PRODUCER_TOMLS"], lists["DIAGNOSTIC_TOMLS"]
    assert len(producer) == 3 and len(diagnostic) == 45
    assert all(path.startswith("configs/paper-suite/") for path in producer + diagnostic)
    expected = [f"configs/paper-suite/linear_mnist/heldout_producer/seed{seed}/experiment.toml"
                for seed in range(3)]
    expected += [f"configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense/epoch_{epoch}/"
                 f"{estimator}/seed{seed}/experiment.toml"
                 for epoch in ("001", "002", "005", "009", "010")
                 for estimator in ("history_svd_ridge", "lowrank_diagonal", "zero")
                 for seed in range(3)]
    assert sorted(path for path in producer + diagnostic if path.startswith("configs/paper-suite/")) == sorted(expected)


@pytest.mark.parametrize("display_kind", ["producer", "diagnostic"])
def test_heldout_notebook_displays_producer_and_diagnostic_results_in_order(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, display_kind: str) -> None:
    """Check every display, mapping and exact same-seed producer binding."""

    calls: list[str] = []
    shown: list[Any] = []
    result_paths: list[Path] = []
    namespace: dict[str, Any] = {}
    offset = 0

    def check(index: int, start: int) -> None:
        """Check one completed display before the next run."""

        if (index < 3) != (display_kind == "producer"):
            return
        values = [item for output in shown[start:] for item in _values(output)]
        result = result_paths[index]
        assert calls[index] in values and (result in values or str(result) in values)
        status_type = OrdinaryResultStatus if index < 3 else DiagnosticResultStatus
        assert status_type(**_status(index)) in values
        summary = {"checks": {"index": index}, "extra": [index, "producer"]} if index < 3 else {
            "metric": index, "extra": [index, "diagnostic"]}
        assert summary in values

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Write one fake result and verify its supplied producer identity."""

        nonlocal offset
        index = len(calls)
        if index:
            check(index - 1, offset)
        offset = len(shown)
        assert root == tmp_path
        expected = namespace["PRODUCER_TOMLS"] + namespace["DIAGNOSTIC_TOMLS"]
        assert config == expected[index]
        if index < 3:
            assert kwargs == {}
        else:
            key = namespace["suite_seed"](config)
            producer = namespace["producer_result_by_suite_seed"][key]
            producer_index = result_paths.index(producer)
            index_path = producer / "snapshots/index.json"
            assert kwargs == {"artifact_bindings": {"producer_snapshot_index": {
                "path": index_path.resolve().relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
                "producer_resolved_toml_sha256": f"digest-{producer_index}"}}}
            assert key == namespace["suite_seed"](namespace["PRODUCER_TOMLS"][producer_index])
        calls.append(config)
        result = _result(tmp_path, index, index < 3)
        result_paths.append(result)
        return result

    namespace, loop = _setup(monkeypatch, run, tmp_path, shown)
    exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert calls == namespace["PRODUCER_TOMLS"] + namespace["DIAGNOSTIC_TOMLS"]
    assert namespace["results"] == dict(zip(calls, result_paths, strict=True))
    check(len(calls) - 1, offset)


@pytest.mark.parametrize("kind,failure", [
    (kind, failure) for kind in ("producer", "diagnostic")
    for failure in ("status_missing", "status_malformed", "status_invalid", "summary_missing",
                    "summary_malformed", "summary_nonobject", "checks_missing", "checks_nonobject")
    if kind == "producer" or not failure.startswith("checks_")
])
def test_heldout_notebook_rejects_missing_or_malformed_result_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, failure: str) -> None:
    """Aggregate invalid evidence after the current explicit phase completes."""

    calls: list[str] = []
    shown: list[Any] = []
    target = 0 if kind == "producer" else 3

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Return valid preceding results and one malformed target result."""

        index = len(calls)
        calls.append(config)
        result = _result(tmp_path, index, index < 3)
        if index == target:
            status = result / "status.json"
            summary = result / ("summary.json" if kind == "producer" else "diagnostic_summary.json")
            if failure == "status_missing":
                status.unlink()
            elif failure == "status_malformed":
                status.write_text("{", encoding="utf-8")
            elif failure == "status_invalid":
                status.write_text("{}", encoding="utf-8")
            elif failure == "summary_missing":
                summary.unlink()
            elif failure == "summary_malformed":
                summary.write_text("{", encoding="utf-8")
            elif failure == "summary_nonobject":
                summary.write_text("[]", encoding="utf-8")
            elif failure == "checks_missing":
                summary.write_text("{}", encoding="utf-8")
            else:
                summary.write_text('{"checks": []}', encoding="utf-8")
        return result

    namespace, loop = _setup(monkeypatch, run, tmp_path, shown)
    error = (ExistingResultError if failure in {"status_missing", "status_invalid"} else
             json.JSONDecodeError if failure.endswith("malformed") else
             FileNotFoundError if failure == "summary_missing" else ValueError)
    with pytest.raises(error):
        exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    expected_calls = namespace["PRODUCER_TOMLS"] if kind == "producer" else (
        namespace["PRODUCER_TOMLS"] + namespace["DIAGNOSTIC_TOMLS"]
    )
    assert calls == expected_calls


@pytest.mark.parametrize("kind", ["producer", "diagnostic"])
def test_heldout_notebook_propagates_runner_failures(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Preserve runner failure text after the current explicit phase completes."""

    calls: list[str] = []
    shown: list[Any] = []
    failure = subprocess.CalledProcessError(7, "fake-worker")
    target = 1 if kind == "producer" else 4

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Fail after one successful result of the selected kind."""

        index = len(calls)
        calls.append(config)
        if index == target:
            raise failure
        return _result(tmp_path, index, index < 3)

    namespace, loop = _setup(monkeypatch, run, tmp_path, shown)
    with pytest.raises(RuntimeError) as caught:
        exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert str(failure) in str(caught.value)
    expected_calls = namespace["PRODUCER_TOMLS"] if kind == "producer" else (
        namespace["PRODUCER_TOMLS"] + namespace["DIAGNOSTIC_TOMLS"]
    )
    assert calls == expected_calls
    values = [item for output in shown for item in _values(output)]
    assert calls[target - 1] in values
    expected = OrdinaryResultStatus if kind == "producer" else DiagnosticResultStatus
    assert expected(**_status(target - 1)) in values


@pytest.mark.parametrize("failure", ["missing_seed", "missing_index", "bad_provenance"])
def test_heldout_notebook_requires_same_seed_producer_binding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Reject absent producers and propagate errors in their binding evidence."""

    calls: list[str] = []

    def run(config: str, root: Path, **kwargs: Any) -> Path:
        """Return producer evidence and record all attempted runs."""

        calls.append(config)
        result = _result(tmp_path, len(calls) - 1, True)
        if len(calls) == 1 and failure == "missing_index":
            (result / "snapshots/index.json").unlink()
        elif len(calls) == 1 and failure == "bad_provenance":
            (result / "provenance.json").write_text("{}", encoding="utf-8")
        return result

    namespace, loop = _setup(monkeypatch, run, tmp_path, [])
    if failure == "missing_seed":
        namespace["PRODUCER_TOMLS"] = namespace["PRODUCER_TOMLS"][1:]
    error = {"missing_seed": RuntimeError, "missing_index": FileNotFoundError, "bad_provenance": KeyError}[failure]
    with pytest.raises(error):
        exec(compile(loop, str(NOTEBOOK), "exec"), namespace)
    assert calls[:len(namespace["PRODUCER_TOMLS"])] == namespace["PRODUCER_TOMLS"]
    assert set(calls).issubset(set(namespace["PRODUCER_TOMLS"] + namespace["DIAGNOSTIC_TOMLS"]))
