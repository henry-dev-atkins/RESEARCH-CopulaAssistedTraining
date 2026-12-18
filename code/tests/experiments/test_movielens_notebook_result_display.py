"""Check MovieLens notebook display without launching experiment workers."""

import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest
from experiments.outputs import _os_path


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/use_cases/movielens_dlrm.ipynb"
CONDITIONS = (
    "baseline_full_update",
    "cat_ar0p125_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
    "cat_ar0p25_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
    "cat_ar0p25_zero_random_sparse_architectural_embedding_dimension_tile_none_dense",
    "cat_ar0p5_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
    "cat_ar1p0_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
)
EXPECTED = [f"configs/paper-suite/movielens_dlrm/{condition}/seed{seed}/experiment.toml"
            for condition in CONDITIONS for seed in range(3)]


def _execute(monkeypatch: pytest.MonkeyPatch, root: Path, runner: Callable[..., Path], shown: list[Any],
             convert_path: Callable[[Path], str] = _os_path) -> dict[str, Any]:
    """Execute the notebook cells with fake runner, status loader and display boundaries."""
    experiments = ModuleType("experiments")
    experiments.__path__ = []
    runner_module = ModuleType("experiments.runner")
    runner_module.run_experiment = runner
    outputs = ModuleType("experiments.outputs")
    outputs._os_path = convert_path
    outputs.load_ordinary_status = lambda result: json.loads(Path(_os_path(result / "status.json")).read_text(encoding="utf-8"))
    notebook_runs = ModuleType("experiments.notebook_runs")

    def raise_notebook_failures(failures: dict[str, str]) -> None:
        """Match the production helper's error class for the fake notebook package."""
        if not failures:
            return
        message = next(iter(failures.values()))
        if message.startswith("FileNotFoundError:"):
            raise FileNotFoundError(message)
        if message.startswith("JSONDecodeError:"):
            raise json.JSONDecodeError(message, "", 0)
        raise RuntimeError(message)

    notebook_runs.raise_notebook_failures = raise_notebook_failures
    ipython = ModuleType("IPython")
    ipython.__path__ = []
    display_module = ModuleType("IPython.display")
    display_module.display = shown.append
    for name, module in (("experiments", experiments), ("experiments.runner", runner_module),
                         ("experiments.outputs", outputs), ("experiments.notebook_runs", notebook_runs),
                         ("IPython", ipython),
                         ("IPython.display", display_module)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(root))
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    namespace: dict[str, Any] = {}
    exec(compile(next(cell for cell in cells if "TOMLS =" in cell), str(NOTEBOOK), "exec"), namespace)
    assert namespace["TOMLS"] == EXPECTED
    assert namespace["PRIMARY_QUALITY_METRIC"] == "auc"
    exec(compile(next(cell for cell in cells if "for config_path in TOMLS" in cell), str(NOTEBOOK), "exec"), namespace)
    return namespace


def test_movielens_displays_each_completed_result_before_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Display each returned result and its own factual status and summary immediately."""
    calls: list[str] = []
    shown: list[Any] = []
    expected: list[dict[str, Any]] = []

    def runner(config: str, root: Path) -> Path:
        """Create one distinct completed result under the temporary root."""
        assert root == tmp_path
        assert len(shown) == len(calls)
        calls.append(config)
        result = root / str(len(calls))
        result.mkdir()
        status = {"state": "completed", "completed_global_step": len(calls)}
        summary = {"checks": {"quality": {"state": "ok"}}, "auc": len(calls) / 20}
        (result / "status.json").write_text(json.dumps(status), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        expected.append({"config_path": config, "result_directory": str(result), "status": status, "summary": summary})
        return result

    namespace = _execute(monkeypatch, tmp_path, runner, shown)
    assert calls == EXPECTED
    assert shown == expected
    assert namespace["results"] == {row["config_path"]: Path(row["result_directory"]) for row in expected}


@pytest.mark.parametrize("missing", ["status.json", "summary.json"])
def test_movielens_missing_result_evidence_stops_execution(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    """Aggregate missing evidence after every explicit trajectory is attempted."""
    calls: list[str] = []
    shown: list[Any] = []

    def runner(config: str, root: Path) -> Path:
        """Create one result with the selected required file absent."""
        calls.append(config)
        result = root / str(len(calls))
        result.mkdir()
        for name, value in (("status.json", {"state": "completed"}), ("summary.json", {"checks": {}})):
            if name != missing:
                (result / name).write_text(json.dumps(value), encoding="utf-8")
        return result

    with pytest.raises(FileNotFoundError):
        _execute(monkeypatch, tmp_path, runner, shown)
    assert calls == EXPECTED
    assert shown == []


def test_movielens_converts_summary_path_before_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward the exact summary path and read the converted path before the next run."""
    shown: list[Any] = []
    paths: list[Path] = []
    result = tmp_path / "result"
    result.mkdir()
    (result / "status.json").write_text('{"state": "completed"}', encoding="utf-8")
    (result / "summary.json").write_text('{"checks": {}, "source": "original"}', encoding="utf-8")
    converted = tmp_path / "converted.json"
    converted.write_text('{"checks": {}, "source": "converted"}', encoding="utf-8")

    def runner(config: str, root: Path) -> Path:
        """Stop after the first result has been displayed."""
        if shown:
            raise RuntimeError("second run")
        return result

    def convert_path(path: Path) -> str:
        """Record the notebook path and redirect the summary read."""
        paths.append(path)
        return str(converted)

    with pytest.raises(RuntimeError, match="second run"):
        _execute(monkeypatch, tmp_path, runner, shown, convert_path)
    assert paths == [result / "summary.json"]
    assert shown[0]["summary"] == {"checks": {}, "source": "converted"}


def test_movielens_malformed_summary_stops_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Aggregate malformed JSON after every explicit trajectory is attempted."""
    calls: list[str] = []
    shown: list[Any] = []

    def runner(config: str, root: Path) -> Path:
        """Create a result with malformed summary evidence."""
        calls.append(config)
        result = root / "result"
        result.mkdir()
        (result / "status.json").write_text('{"state": "completed"}', encoding="utf-8")
        (result / "summary.json").write_text('{', encoding="utf-8")
        return result

    with pytest.raises(json.JSONDecodeError):
        _execute(monkeypatch, tmp_path, runner, shown)
    assert calls == EXPECTED
    assert shown == []


@pytest.mark.skipif(os.name != "nt", reason="Windows extended paths are required")
def test_movielens_displays_real_long_path_before_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read a real long-path summary and display it before starting the next run."""
    shown: list[Any] = []
    calls: list[str] = []
    result = tmp_path / ("a" * 100) / ("b" * 100) / ("c" * 100)
    summary_path = result / "summary.json"
    assert len(str(summary_path.absolute())) > 260
    os.makedirs(_os_path(result))
    Path(_os_path(result / "status.json")).write_text('{"state": "completed"}', encoding="utf-8")
    Path(_os_path(summary_path)).write_text('{"checks": {}, "value": 1}', encoding="utf-8")
    summary_path.read_text(encoding="utf-8")

    def runner(config: str, root: Path) -> Path:
        """Return the first result and verify its display before the second run."""
        calls.append(config)
        if len(calls) == 2:
            assert shown[0]["summary"] == {"checks": {}, "value": 1}
            raise RuntimeError("second run")
        return result

    with pytest.raises(RuntimeError, match="second run"):
        _execute(monkeypatch, tmp_path, runner, shown)
    assert calls == EXPECTED
