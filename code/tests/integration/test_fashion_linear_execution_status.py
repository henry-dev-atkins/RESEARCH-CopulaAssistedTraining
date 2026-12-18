"""Check Fashion linear notebook execution and status reporting."""

import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from experiments.outputs import ExistingResultError, OrdinaryResultStatus


@pytest.fixture
def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


@pytest.fixture
def notebook(repository_root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, dict, str]:
    """Execute the notebook setup with a replaceable runner and return its loop."""

    path = repository_root / "notebooks/use_cases/fashion_linear.ipynb"
    document = json.loads(path.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = [cell for cell in cells if "EXECUTION_TOMLS = [" in cell]
    loops = [cell for cell in cells if "for config_path in EXECUTION_TOMLS" in cell]
    assert len(setup) == len(loops) == 1
    runner = ModuleType("experiments.runner")
    runner.run_experiment = lambda *_args: None
    monkeypatch.setitem(sys.modules, "experiments.runner", runner)
    namespace = {}
    exec(setup[0], namespace)
    return document, namespace, loops[0]


def test_fashion_linear_count_matches_literal_inventory(notebook: tuple[dict, dict, str]) -> None:
    """The opening count describes the unique execution and inventory paths."""

    document, namespace, _ = notebook
    inventory = namespace["TOMLS"]
    execution = namespace["EXECUTION_TOMLS"]
    opening = "".join(document["cells"][0]["source"])
    assert len(inventory) == len(set(inventory)) == 63
    assert len(execution) == len(set(execution)) == 63
    assert set(execution) == set(inventory)
    assert re.search(r"\b63 currently executable one-trajectory TOMLs\b", opening)


def test_fashion_linear_displays_each_returned_status_in_order(
        notebook: tuple[dict, dict, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """Each run displays its own persisted status before the next run begins."""

    _, namespace, loop = notebook
    paths = namespace["EXECUTION_TOMLS"]
    root = namespace["NOTEBOOK_OUTPUT_ROOT"]
    events = []

    def run(config_path: str, output_root: Path) -> Path:
        """Record the run and write a distinct result status."""

        if events:
            previous = events[-1][1]
            assert previous["config"] == paths[len([event for event in events if event[0] == "run"]) - 1]
            assert isinstance(previous["status"], OrdinaryResultStatus)
            assert previous["summary"]["checks"]["config"] == previous["config"]
        events.append(("run", config_path, output_root))
        result = tmp_path / str(len(events))
        result.mkdir()
        status = {"format": "cat_status", "state": "completed", "completed_global_step": 0,
                  "failure_stage": None, "failed_section": None,
                  "exception_type": None, "exception_message": None}
        (result / "status.json").write_text(json.dumps(status), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps({"checks": {"config": config_path}}), encoding="utf-8")
        return result

    def display(status: dict) -> None:
        """Record the status displayed by the notebook."""

        events.append(("display", status))

    namespace.update(run_experiment=run, display=display)
    monkeypatch.setattr("IPython.display.display", display)
    exec(loop, namespace)
    assert [event[1] for event in events if event[0] == "run"] == paths
    for index, path in enumerate(paths):
        assert events[2 * index] == ("run", path, root)
        shown = events[2 * index + 1][1]
        assert shown["config"] == path
        assert shown["result_dir"] == namespace["results"][path]
        assert isinstance(shown["status"], OrdinaryResultStatus)
        assert shown["summary"] == {"checks": {"config": path}}
    assert list(namespace["results"]) == paths


@pytest.mark.parametrize("failure", ["runner", "missing", "invalid"])
def test_fashion_linear_propagates_run_and_status_failures(
        notebook: tuple[dict, dict, str], tmp_path: Path, failure: str
        ) -> None:
    """Runner errors and unreadable status files stop the execution loop."""

    _, namespace, loop = notebook
    calls = []

    def run(config_path: str, output_root: Path) -> Path:
        """Fail the runner or return a result with the selected status failure."""

        calls.append(config_path)
        if failure == "runner":
            raise RuntimeError("runner failed")
        if failure == "invalid":
            (tmp_path / "status.json").write_text("invalid", encoding="utf-8")
        return tmp_path

    namespace["run_experiment"] = run
    error = {"runner": RuntimeError, "missing": ExistingResultError, "invalid": json.JSONDecodeError}[failure]
    with pytest.raises(error):
        exec(loop, namespace)
    assert calls == namespace["EXECUTION_TOMLS"][:1]
