"""Check MNIST vision notebook execution and status reporting."""

import ast
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from experiments.outputs import ExistingResultError, OrdinaryResultStatus


@pytest.fixture
def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


@pytest.fixture(params=[("mnist_mlp", 60), ("mnist_convnet", 69)])
def notebook(request: pytest.FixtureRequest, repository_root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Execute each notebook's actual setup and return its execution cell."""

    name, count = request.param
    document = json.loads((repository_root / f"notebooks/use_cases/{name}.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = [cell for cell in cells if "TOMLS = [" in cell]
    loops = [cell for cell in cells if "for config_path in TOMLS" in cell]
    assert len(setup) == len(loops) == 1
    runner = ModuleType("experiments.runner")
    runner.run_experiment = lambda *_args: None
    monkeypatch.setitem(sys.modules, "experiments.runner", runner)
    monkeypatch.delenv("CAT_NOTEBOOK_OUTPUT_ROOT", raising=False)
    namespace = {}
    exec(setup[0], namespace)
    assert len(namespace["TOMLS"]) == len(set(namespace["TOMLS"])) == count
    assert namespace["NOTEBOOK_OUTPUT_ROOT"] == Path(f"outputs/notebooks/use_cases/{name}")
    return namespace, loops[0]


def test_mnist_convnet_inventory_opening_matches_literal_paths(repository_root: Path) -> None:
    """Check the stated inventory against unique literal paths and configuration files."""

    path = repository_root / "notebooks/use_cases/mnist_convnet.ipynb"
    document = json.loads(path.read_text(encoding="utf-8"))
    opening = "".join(document["cells"][0]["source"])
    sources = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    assignments = [node for source in sources for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(target, ast.Name) and target.id == "TOMLS" for target in node.targets)]
    assert len(assignments) == 1
    paths = ast.literal_eval(assignments[0].value)
    assert len(paths) == len(set(paths)) == 69
    inventory = {path.relative_to(repository_root).as_posix()
                 for path in (repository_root / "configs/paper-suite/mnist_convnet").rglob("experiment.toml")}
    assert set(paths) == inventory
    channel = "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_conv_out_channel_gradient_cpp"
    assert {f"{channel}/seed{seed}/experiment.toml" for seed in range(3)} <= set(paths)
    assert "69 paper-suite one-trajectory TOMLs. Production v0 executes 66." in opening


def test_displays_each_returned_status_before_next_run(
        notebook: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    """Display each result's persisted status in literal configuration order."""

    namespace, loop = notebook
    paths = namespace["TOMLS"]
    expected_paths = [path for path in paths if path not in namespace.get("EXCLUDED_PRODUCTION_TOMLS", [])]
    root = namespace["NOTEBOOK_OUTPUT_ROOT"]
    events = []

    def run(config_path: str, output_root: Path) -> Path:
        """Record the run and write a distinct status file."""

        if events:
            previous = events[-1][1]
            assert previous["config"] == expected_paths[len([event for event in events if event[0] == "run"]) - 1]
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
        """Record the displayed status."""

        events.append(("display", status))

    namespace.update(run_experiment=run, display=display)
    monkeypatch.setattr("IPython.display.display", display)
    exec(loop, namespace)
    assert [event[1] for event in events if event[0] == "run"] == expected_paths
    for index, path in enumerate(expected_paths):
        assert events[2 * index] == ("run", path, root)
        shown = events[2 * index + 1][1]
        assert shown["config"] == path
        assert shown["result_dir"] == namespace["results"][path]
        assert isinstance(shown["status"], OrdinaryResultStatus)
        assert shown["summary"] == {"checks": {"config": path}}
    assert list(namespace["results"]) == expected_paths


@pytest.mark.parametrize("failure", ["runner", "missing", "invalid"])
def test_propagates_runner_and_status_failures(notebook: tuple, tmp_path: Path, failure: str) -> None:
    """Stop immediately when the runner or persisted status fails."""

    namespace, loop = notebook
    calls = []

    def run(config_path: str, output_root: Path) -> Path:
        """Return a result with the selected failure or raise a runner error."""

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
    assert calls == namespace["TOMLS"][:1]
