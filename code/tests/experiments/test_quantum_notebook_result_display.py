"""Check quantum notebook result displays without starting workers."""

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest

from experiments.outputs import ExistingResultError, OrdinaryResultStatus


ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("quantum_vqc", "TOMLS", [
        "baseline_full_parameter_shift",
        "cat_ar0p05_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p05_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar1p0_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
    ]),
    ("quantum_vqc_vine_252", "TOMLS", [
        "baseline_full_parameter_shift",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_vqc_vine_window_gradient_dense",
        "cat_ar0p1_vine_copula_random_sparse_architectural_vqc_vine_window_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_vqc_vine_window_gradient_dense",
    ]),
    ("synthetic_binary_vqc120", "EXECUTION_TOMLS", [
        "cat_all_active_lre_random_sparse_architectural_gradient_dense",
        "cat_ar0p05_lre_random_sparse_architectural_gradient_dense",
        "cat_ar0p05_zero_random_sparse_architectural_gradient_dense",
        "cat_ar0p1_lre_random_sparse_architectural_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_gradient_dense",
        "full_parameter_shift",
    ]),
]
VQC120_ORDER = [(5, 0), (0, 1), (5, 2), (0, 0), (0, 2), (1, 1),
                (1, 0), (2, 1), (1, 2), (2, 0), (2, 2), (3, 1),
                (3, 0), (4, 1), (3, 2), (4, 0), (5, 1), (4, 2)]


def _notebook(case: tuple[str, str, list[str]]) -> tuple[list[str], str, str]:
    """Read and check the literal inventory and loop of one notebook."""

    name, list_name, conditions = case
    document = json.loads((ROOT / "notebooks/use_cases" / f"{name}.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    assignments = {}
    for source in sources:
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {"TOMLS", "EXECUTION_TOMLS"}:
                        assert target.id not in assignments
                        assignments[target.id] = ast.literal_eval(node.value)
    expected = [f"configs/paper-suite/{name}/{condition}/seed{seed}/experiment.toml"
                for condition in conditions for seed in range(3)]
    assert assignments["TOMLS"] == expected
    if name == "synthetic_binary_vqc120":
        execution = [expected[condition * 3 + seed] for condition, seed in VQC120_ORDER]
        assert assignments["EXECUTION_TOMLS"] == execution
        assert len(execution) == len(set(execution)) == len(expected)
        assert set(execution) == set(expected)
    loops = [source for source in sources if f"for config_path in {list_name}:" in source]
    setups = [source for source in sources if "NOTEBOOK_OUTPUT_ROOT =" in source]
    assert len(loops) == len(setups) == 1
    return assignments[list_name], setups[0], loops[0]


def _status(step: int) -> dict[str, Any]:
    """Return a valid ordinary status for a completed fake result."""

    return {"format": "cat_status", "state": "completed", "completed_global_step": step,
            "failure_stage": None, "failed_section": None,
            "exception_type": None, "exception_message": None}


def _values(value: Any) -> list[Any]:
    """Flatten displayed containers and retain each complete container."""

    if isinstance(value, dict):
        return [value, *(item for child in value.values() for item in _values(child))]
    if isinstance(value, (list, tuple)):
        return [value, *(item for child in value for item in _values(child))]
    return [value]


def _execute(case: tuple[str, str, list[str]], paths: list[str], setup: str, source: str, root: Path,
             run: Callable[[str, Path], Path], shown: list[Any],
             monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Execute the actual loop with a fake runner and captured display."""

    def display(*values: Any) -> None:
        """Record displayed values in order."""

        shown.append(values)

    monkeypatch.setattr("IPython.display.display", display)
    runner = ModuleType("experiments.runner")
    runner.run_experiment = run
    monkeypatch.setitem(sys.modules, "experiments.runner", runner)
    monkeypatch.delenv("CAT_NOTEBOOK_OUTPUT_ROOT", raising=False)
    default_namespace = {"display": display}
    exec(compile(setup, case[0], "exec"), default_namespace)
    assert default_namespace["NOTEBOOK_OUTPUT_ROOT"] == Path(f"outputs/notebooks/use_cases/{case[0]}")
    monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(root))
    namespace = {"display": display}
    exec(compile(setup, case[0], "exec"), namespace)
    assert namespace["NOTEBOOK_OUTPUT_ROOT"] == root
    assert namespace[case[1]] == paths
    exec(compile(source, case[0], "exec"), namespace)
    return namespace


@pytest.mark.parametrize("case", CASES)
def test_quantum_display_precedes_each_next_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, list[str]]) -> None:
    """Display each result's complete evidence before starting the next run."""

    paths, setup, source = _notebook(case)
    shown, calls = [], []
    start = 0

    def check(index: int, offset: int) -> None:
        """Check the displayed evidence for the indexed result."""

        result = tmp_path / str(index)
        matches = [output for output in shown[offset:]
                   if paths[index] in _values(output)
                   and (result in _values(output) or str(result) in _values(output))
                   and OrdinaryResultStatus(**_status(index)) in _values(output)
                   and {"checks": {"quality": index}, "payload": [index, "full"]} in _values(output)]
        assert len(matches) == 1

    def run(config: str, root: Path) -> Path:
        """Write distinct temporary evidence for each fake result."""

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

    namespace = _execute(case, paths, setup, source, tmp_path, run, shown, monkeypatch)
    assert calls == paths
    assert namespace["results"] == {config: tmp_path / str(index) for index, config in enumerate(paths)}
    check(len(paths) - 1, start)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("failure", ["status_missing", "status_malformed", "status_invalid",
                                    "summary_missing", "summary_malformed", "summary_nonobject",
                                    "checks_missing", "checks_nonobject"])
def test_quantum_rejects_invalid_result_before_next_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, list[str]],
        failure: str) -> None:
    """Propagate invalid evidence without starting another trajectory."""

    paths, setup, source = _notebook(case)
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
        """Return the result containing the selected invalid evidence."""

        assert root == tmp_path
        calls.append(config)
        return result

    error = (ExistingResultError if failure in {"status_missing", "status_invalid"} else
             json.JSONDecodeError if failure.endswith("malformed") else
             FileNotFoundError if failure == "summary_missing" else ValueError)
    with pytest.raises(error):
        _execute(case, paths, setup, source, tmp_path, run, [], monkeypatch)
    assert calls == paths[:1]


@pytest.mark.parametrize("case", CASES)
def test_quantum_propagates_runner_failure_after_first_display(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, list[str]]) -> None:
    """Display the first result and preserve the second runner exception."""

    paths, setup, source = _notebook(case)
    result = tmp_path / "result"
    result.mkdir()
    (result / "status.json").write_text(json.dumps(_status(1)), encoding="utf-8")
    summary = {"checks": {"quality": True}, "value": 7}
    (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    failure = subprocess.CalledProcessError(7, "fake-worker")
    calls, shown = [], []

    def run(config: str, root: Path) -> Path:
        """Return the first result and raise on the second call."""

        assert root == tmp_path
        calls.append(config)
        if len(calls) == 2:
            raise failure
        return result

    with pytest.raises(subprocess.CalledProcessError) as caught:
        _execute(case, paths, setup, source, tmp_path, run, shown, monkeypatch)
    assert caught.value is failure and calls == paths[:2]
    matches = [output for output in shown if paths[0] in _values(output)
               and (result in _values(output) or str(result) in _values(output))
               and OrdinaryResultStatus(**_status(1)) in _values(output)
               and summary in _values(output)]
    assert len(matches) == 1
