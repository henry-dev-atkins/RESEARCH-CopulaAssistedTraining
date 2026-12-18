"""Host-only checks for the BERT GLUE notebook result display."""

import json
from pathlib import Path
from typing import Any, Callable

import pytest
from IPython import display as ipython_display

from experiments import runner
from experiments.outputs import ExistingResultError, OrdinaryResultStatus
from experiments.outputs import _finalize_ordinary_status, initial_ordinary_status


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/use_cases/bert_glue_full.ipynb"


def _expected_paths() -> tuple[list[str], list[str]]:
    """Return the captured inventory and execution order for all four tasks."""
    inventory: list[str] = []
    execution: list[str] = []
    conditions = (
        "baseline_torch", "cat_all_active_lre_random_gradient_tensor",
        "cat_ar0p1_lre_max_var_gradient_tensor", "cat_ar0p1_lre_random_gradient_tensor",
        "cat_ar0p1_zero_random_gradient_tensor", "dense_conditional_adam",
    )
    for task in ("cola", "mrpc", "rte", "sst2"):
        paths = [f"configs/paper-suite/bert_glue_full/{task}_{condition}/seed{seed}/experiment.toml"
                 for condition in conditions for seed in range(3)]
        inventory.extend(paths)
        execution.extend(paths[:1] + paths[2:14] + paths[1:2] + paths[14:])
    return inventory, execution


def _notebook_cells() -> tuple[str, str]:
    """Read the real notebook setup and sequential execution cells."""
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = next(cell for cell in cells if "EXECUTION_TOMLS =" in cell)
    execution = next(cell for cell in cells if "for config_path in EXECUTION_TOMLS" in cell)
    return setup, execution


def _execute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_runner: Callable[..., Path], shown: list[Any]) -> dict[str, Any]:
    """Execute the two notebook cells with external execution and display replaced."""
    setup, execution = _notebook_cells()
    monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(runner, "run_experiment", fake_runner)
    monkeypatch.setattr(ipython_display, "display", shown.append)
    namespace: dict[str, Any] = {"display": shown.append}
    exec(compile(setup, str(NOTEBOOK), "exec"), namespace)
    expected_inventory, expected_execution = _expected_paths()
    assert namespace["TOMLS"] == expected_inventory
    assert namespace["EXECUTION_TOMLS"] == expected_execution
    assert namespace["PRIMARY_QUALITY_METRIC_BY_TASK"] == {
        "sst2": "validation_accuracy", "rte": "validation_accuracy",
        "mrpc": "mrpc_f1", "cola": "matthews_correlation",
    }
    assert namespace["PRIMARY_QUALITY_METRIC"] == namespace["PRIMARY_QUALITY_METRIC_BY_TASK"]
    exec(compile(execution, str(NOTEBOOK), "exec"), namespace)
    return namespace


def _write_result(path: Path, index: int) -> tuple[OrdinaryResultStatus, dict[str, Any]]:
    """Create a valid ordinary status and a distinct complete summary."""
    path.mkdir()
    status = _finalize_ordinary_status(path, initial_ordinary_status(), state="completed", completed_global_step=index)
    summary = {"checks": {"quality": True}, "index": index, "details": [index, index + 1]}
    (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return status, summary


def test_bert_notebook_displays_each_result_before_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Display each actual status and summary before starting the next run."""
    calls: list[str] = []
    shown: list[Any] = []
    expected: list[dict[str, Any]] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Write the result for one invocation in its own temporary directory."""
        assert len(shown) == len(calls)
        assert root == tmp_path
        calls.append(config)
        result = tmp_path / str(len(calls))
        status, summary = _write_result(result, len(calls))
        expected.append({"config_path": config, "result_directory": str(result), "status": status, "summary": summary})
        return result

    namespace = _execute(monkeypatch, tmp_path, fake_runner, shown)
    _, expected_execution = _expected_paths()
    assert calls == expected_execution
    assert shown == expected
    assert all(isinstance(item["status"], OrdinaryResultStatus) for item in shown)
    assert namespace["results"] == {item["config_path"]: Path(item["result_directory"]) for item in expected}


@pytest.mark.parametrize("damage", ["missing_status", "malformed_status", "missing_summary", "malformed_summary", "nonobject_summary", "nonobject_checks"])
def test_bert_notebook_rejects_invalid_result_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Aggregate invalid evidence after every explicit trajectory is attempted."""
    calls: list[str] = []
    shown: list[Any] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Write one result and corrupt only its selected evidence field."""
        assert root == tmp_path
        calls.append(config)
        result = tmp_path / f"result-{len(calls)}"
        _write_result(result, 1)
        status = result / "status.json"
        summary = result / "summary.json"
        if damage == "missing_status":
            status.unlink()
        elif damage == "malformed_status":
            status.write_text("{", encoding="utf-8")
        elif damage == "missing_summary":
            summary.unlink()
        elif damage == "malformed_summary":
            summary.write_text("{", encoding="utf-8")
        elif damage == "nonobject_summary":
            summary.write_text("[]", encoding="utf-8")
        else:
            summary.write_text('{"checks": []}', encoding="utf-8")
        return result

    error = {"missing_status": ExistingResultError, "malformed_status": json.JSONDecodeError,
             "missing_summary": FileNotFoundError, "malformed_summary": json.JSONDecodeError,
             "nonobject_summary": ValueError, "nonobject_checks": ValueError}[damage]
    with pytest.raises(error):
        _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert calls == _expected_paths()[1]
    assert shown == []


def test_bert_notebook_propagates_runner_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the first display and propagate the second runner error."""
    calls: list[str] = []
    shown: list[Any] = []
    failure = RuntimeError("controlled runner failure")
    first: list[tuple[OrdinaryResultStatus, dict[str, Any]]] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Return one complete result then raise the original error."""
        assert root == tmp_path
        calls.append(config)
        if len(calls) == 2:
            raise failure
        result = tmp_path / ("first" if len(calls) == 1 else f"result-{len(calls)}")
        first.append(_write_result(result, 1))
        return result

    with pytest.raises(RuntimeError) as caught:
        _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert isinstance(caught.value, RuntimeError)
    assert str(failure) in str(caught.value)
    assert calls == _expected_paths()[1]
    assert len(shown) == len(calls) - 1
    assert shown[0] == {"config_path": calls[0], "result_directory": str(tmp_path / "first"),
                        "status": first[0][0], "summary": first[0][1]}
