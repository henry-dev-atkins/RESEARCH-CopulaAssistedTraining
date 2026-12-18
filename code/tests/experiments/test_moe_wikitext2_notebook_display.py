"""Host-only checks for the MoE WikiText-2 notebook result display."""

import json
from pathlib import Path

import pytest
from IPython import display as ipython_display

from experiments import runner
from experiments.outputs import ExistingResultError, OrdinaryResultStatus
from experiments.outputs import _finalize_ordinary_status, initial_ordinary_status


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/use_cases/moe_wikitext2.ipynb"


def _execute(monkeypatch, tmp_path, fake_runner, shown):
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = next(cell for cell in cells if "EXECUTION_TOMLS =" in cell)
    execution = next(cell for cell in cells if "for config_path in EXECUTION_TOMLS" in cell)
    monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(runner, "run_experiment", fake_runner)
    monkeypatch.setattr(ipython_display, "display", shown.append)
    namespace = {}
    exec(compile(setup, str(NOTEBOOK), "exec"), namespace)
    exec(compile(execution, str(NOTEBOOK), "exec"), namespace)
    return namespace


def _result(path, index, damage=None):
    path.mkdir()
    status = None
    if damage != "status":
        status = _finalize_ordinary_status(
            path, initial_ordinary_status(), state="completed", completed_global_step=index
        )
    summary = {"checks": {"quality": True}, "index": index}
    if damage != "summary":
        (path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return status, summary


def test_moe_displays_each_completed_result_before_next_run(tmp_path, monkeypatch):
    calls, shown, expected = [], [], []

    def fake_runner(config, root):
        assert len(shown) == len(calls)
        assert root == tmp_path
        calls.append(config)
        result = tmp_path / f"result-{len(calls)}"
        status, summary = _result(result, len(calls))
        expected.append({"config_path": config, "result_directory": str(result),
                         "status": status, "summary": summary})
        return result

    namespace = _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert calls == namespace["EXECUTION_TOMLS"]
    assert shown == expected
    assert all(isinstance(item["status"], OrdinaryResultStatus) for item in shown)
    assert namespace["results"] == {item["config_path"]: Path(item["result_directory"]) for item in expected}


@pytest.mark.parametrize("damage,error", [("status", ExistingResultError), ("summary", FileNotFoundError)])
def test_moe_missing_evidence_stops_before_next_run(tmp_path, monkeypatch, damage, error):
    calls, shown = [], []

    def fake_runner(config, root):
        assert root == tmp_path
        calls.append(config)
        result = tmp_path / f"result-{len(calls)}"
        _result(result, len(calls), damage)
        return result

    with pytest.raises(error):
        _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert len(calls) == 1
    assert shown == []
