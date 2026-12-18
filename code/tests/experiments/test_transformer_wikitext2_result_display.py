"""Host-only checks for WikiText transformer notebook result displays."""

import json
from pathlib import Path
from typing import Any

import pytest
from IPython import display as ipython_display

from experiments.outputs import ExistingResultError, _finalize_ordinary_status, initial_ordinary_status
from experiments.notebook_runs import raise_notebook_failures


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/use_cases/transformer_wikitext2.ipynb"


def _loop() -> str:
    """Read the notebook's actual sequential execution cell."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    return next(cell for cell in cells if "for config_path in EXECUTION_TOMLS:" in cell)


@pytest.mark.parametrize("missing", [None, "status.json", "summary.json"])
def test_transformer_displays_each_result_or_fails_on_missing_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str | None,
        ) -> None:
    """Show each completed result before the next call and reject missing evidence."""
    shown: list[Any] = []
    calls: list[str] = []
    expected: list[dict[str, Any]] = []
    monkeypatch.setattr(ipython_display, "display", shown.append)

    def fake_runner(config: str, root: Path) -> Path:
        """Write one isolated result and check the previous result was displayed."""
        assert root == tmp_path
        assert shown == expected
        calls.append(config)
        result = tmp_path / str(len(calls))
        result.mkdir()
        status = _finalize_ordinary_status(result, initial_ordinary_status(), state="completed", completed_global_step=len(calls))
        summary = {"checks": {"quality": {"state": "ok"}}, "index": len(calls)}
        (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        if missing:
            (result / missing).unlink()
        else:
            expected.append({"config_path": config, "result_directory": str(result), "status": status, "summary": summary})
        return result

    configs = ["first.toml", "second.toml"]
    namespace = {
        "EXECUTION_TOMLS": configs,
        "NOTEBOOK_OUTPUT_ROOT": tmp_path,
        "run_experiment": fake_runner,
        "raise_notebook_failures": raise_notebook_failures,
    }
    if missing:
        error = ExistingResultError if missing == "status.json" else FileNotFoundError
        with pytest.raises(error):
            exec(compile(_loop(), str(NOTEBOOK), "exec"), namespace)
        assert calls == configs
        assert shown == []
    else:
        exec(compile(_loop(), str(NOTEBOOK), "exec"), namespace)
        assert calls == configs
        assert shown == expected
        assert namespace["results"] == {config: tmp_path / str(index) for index, config in enumerate(configs, 1)}
