"""Executable notebook contract tests."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest


@pytest.fixture
def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _notebook_code(repository_root: Path, relative_path: str) -> str:
    document = json.loads((repository_root / relative_path).read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"])
        for cell in document["cells"]
        if cell["cell_type"] == "code"
    )


def _committed_notebooks(repository_root: Path) -> list[Path]:
    """Return committed notebook paths under the repository notebook tree."""

    return sorted((repository_root / "notebooks").rglob("*.ipynb"))


def _assignment_value(code: str, name: str) -> list[str]:
    """Extract one supported notebook list assignment from Python code."""

    values: dict[str, list[str]] = {}
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            value_node = node.value
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            value_node = node.value
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        try:
            values[target.id] = _evaluate_supported_list(value_node, values)
        except (AssertionError, KeyError, ValueError):
            if target.id == name:
                raise
            continue
        if target.id == name:
            return values[target.id]
    raise AssertionError(f"missing supported {name} assignment")


def _evaluate_supported_list(node: ast.AST | None, values: dict[str, list[str]]) -> list[str]:
    """Evaluate literal, alias, and simple integer f-string notebook lists."""

    if node is None:
        raise AssertionError("missing list assignment value")
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.List):
        value = ast.literal_eval(node)
        assert isinstance(value, list)
        assert all(isinstance(item, str) for item in value)
        return value
    if isinstance(node, ast.ListComp):
        assert len(node.generators) == 1
        generator = node.generators[0]
        assert isinstance(generator.target, ast.Name)
        items = ast.literal_eval(generator.iter)
        assert isinstance(items, tuple)
        result: list[str] = []
        for item in items:
            assert isinstance(item, int)
            result.append(_evaluate_joined_string(node.elt, generator.target.id, item))
        return result
    raise AssertionError(f"unsupported assignment value: {ast.dump(node)}")


def _evaluate_joined_string(node: ast.AST, variable: str, value: int) -> str:
    """Evaluate a simple f-string that substitutes one integer variable."""

    assert isinstance(node, ast.JoinedStr)
    parts: list[str] = []
    for part in node.values:
        if isinstance(part, ast.Constant):
            assert isinstance(part.value, str)
            parts.append(part.value)
        elif isinstance(part, ast.FormattedValue):
            assert isinstance(part.value, ast.Name)
            assert part.value.id == variable
            parts.append(str(value))
        else:
            raise AssertionError(f"unsupported f-string part: {ast.dump(part)}")
    return "".join(parts)


def _literal_assignment(code: str, name: str) -> list[str]:
    """Extract one literal list assignment from notebook code."""

    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            value_node = node.value
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            value_node = node.value
        else:
            continue
        if value_node is None:
            continue
        if isinstance(target, ast.Name) and target.id == name:
            value = ast.literal_eval(value_node)
            assert isinstance(value, list)
            assert all(isinstance(item, str) for item in value)
            return value
    raise AssertionError(f"missing literal {name} assignment")


def test_committed_notebooks_parse_as_json(repository_root: Path) -> None:
    """Every committed notebook is valid JSON."""

    for notebook in _committed_notebooks(repository_root):
        document = json.loads(notebook.read_text(encoding="utf-8"))
        assert isinstance(document, dict), notebook
        assert isinstance(document["cells"], list), notebook


def test_committed_notebook_code_parses_as_python(repository_root: Path) -> None:
    """Every committed notebook code cell parses as Python."""

    for notebook in _committed_notebooks(repository_root):
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        ast.parse(code, filename=notebook.as_posix())


def test_committed_notebooks_do_not_repair_import_paths(repository_root: Path) -> None:
    """Committed notebooks rely on the project environment for import paths."""

    for notebook in _committed_notebooks(repository_root):
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        assert "sys.path.insert" not in code, notebook
        assert "SRC_ROOT" not in code, notebook


def test_committed_notebooks_have_no_error_outputs(repository_root: Path) -> None:
    """Committed notebooks must not keep stale error outputs."""

    for notebook in _committed_notebooks(repository_root):
        document = json.loads(notebook.read_text(encoding="utf-8"))
        for cell in document["cells"]:
            if cell.get("cell_type") != "code":
                continue
            errors = [
                output
                for output in cell.get("outputs", [])
                if output.get("output_type") == "error"
            ]
            assert errors == [], notebook


def test_scoped_notebooks_have_no_saved_code_outputs_or_execution_counts(
    repository_root: Path,
) -> None:
    """Scoped notebooks must commit only source, metadata, and markdown."""

    notebooks = (
        repository_root / "notebooks" / "diagnostics" / "minimal_end_to_end.ipynb",
        repository_root / "notebooks" / "diagnostics" / "mask_after_backward.ipynb",
        repository_root / "notebooks" / "studies" / "temporal_fill.ipynb",
    )
    stale_cells = []
    for notebook in notebooks:
        document = json.loads(notebook.read_text(encoding="utf-8"))
        for cell_index, cell in enumerate(document["cells"]):
            if cell.get("cell_type") != "code":
                continue
            output_count = len(cell.get("outputs", []))
            if cell.get("execution_count") is not None or output_count != 0:
                stale_cells.append(
                    {
                        "notebook": notebook.relative_to(repository_root).as_posix(),
                        "cell_index": cell_index,
                        "execution_count": cell.get("execution_count"),
                        "output_count": output_count,
                    }
                )

    assert stale_cells == []


def _load_notebook_runner(repository_root: Path) -> ModuleType:
    module_path = repository_root / "scripts" / "notebook_runner.py"
    spec = importlib.util.spec_from_file_location("cat_notebook_runner_test", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_code_has_no_template_execution(repository_root: Path) -> None:
    """Experiment notebooks execute their visible inventories rather than hiding flags."""

    banned_tokens = (
        "TODO",
        "Uncomment",
        "RUN = False",
        "RUN_PRODUCERS",
        "RUN_DIAGNOSTICS",
        "# results =",
        "# RESULT_DIRS =",
    )
    for notebook in sorted((repository_root / "notebooks").rglob("*.ipynb")):
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        present = [token for token in banned_tokens if token in code]
        assert not present, (notebook, present)


def test_experiment_notebooks_use_runner_owned_output_root(repository_root: Path) -> None:
    """Every experiment notebook calls the one-TOML runner on literal paths."""

    notebooks = [
        *(repository_root / "notebooks" / "use_cases").rglob("*.ipynb"),
        *(repository_root / "notebooks" / "studies").glob("*.ipynb"),
        repository_root / "notebooks" / "diagnostics" / "mask_after_backward.ipynb",
    ]
    assert len(notebooks) == 28
    for notebook in notebooks:
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        assert "CAT_NOTEBOOK_OUTPUT_ROOT" in code
        assert "outputs/notebooks/" in code
        if notebook.stem in {"graph_closed_16expert", "mask_after_backward"}:
            assert "run_graph_scaling(" in code
        else:
            assert "run_experiment(" in code
        if notebook.stem in {"heldout_linear_mnist"}:
            assert "PRODUCER_TOMLS = [" in code
            assert "DIAGNOSTIC_TOMLS = [" in code
            assert "producer_snapshot_index" in code
        else:
            assert "TOMLS = [" in code


def test_experiment_notebooks_run_each_config_from_one_explicit_loop(
    repository_root: Path,
) -> None:
    """Experiment notebooks bind each runner call to the current config path."""

    notebooks = [
        *(repository_root / "notebooks" / "use_cases").rglob("*.ipynb"),
        *(repository_root / "notebooks" / "studies").glob("*.ipynb"),
        repository_root / "notebooks" / "diagnostics" / "mask_after_backward.ipynb",
    ]
    for notebook in notebooks:
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        tree = ast.parse(code)
        loops = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "config_path"
        ]
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"run_experiment", "run_graph_scaling"}
        ]
        assert calls, notebook
        if "run_explicit_configs(" in code:
            assert "def run_one(config_path):" in code, notebook
            assert "results, failures = run_explicit_configs(" in code, notebook
            assert all(
                call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == "config_path"
                for call in calls
            ), notebook
        else:
            assert all(
                any(call in ast.walk(loop) for loop in loops)
                and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == "config_path"
                for call in calls
            ), notebook


def test_notebooks_do_not_substitute_unidentified_result_sources(repository_root: Path) -> None:
    """Experiment notebooks pass each named config to its own runner-owned output root."""

    notebooks = [
        *(repository_root / "notebooks" / "use_cases").rglob("*.ipynb"),
        *(repository_root / "notebooks" / "studies").glob("*.ipynb"),
    ]
    for notebook in notebooks:
        if notebook.stem in {"heldout_linear_mnist", "graph_closed_16expert", "mask_after_backward"}:
            continue
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        calls = [
            node
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_experiment"
        ]
        assert calls, notebook
        assert all(
            len(call.args) == 2
            and isinstance(call.args[1], ast.Name)
            and call.args[1].id == "NOTEBOOK_OUTPUT_ROOT"
            and not any(keyword.arg in {"source_config", "result_dir", "output_root"} for keyword in call.keywords)
            for call in calls
        ), notebook


def test_ordinary_notebooks_do_not_discover_or_execute_producer_results(
    repository_root: Path,
) -> None:
    """Ordinary notebooks use only their literal current-condition inputs."""

    notebooks = [
        *(repository_root / "notebooks" / "use_cases").rglob("*.ipynb"),
        *(repository_root / "notebooks" / "studies").glob("*.ipynb"),
    ]
    for notebook in notebooks:
        if notebook.stem in {"heldout_linear_mnist"}:
            continue
        code = _notebook_code(repository_root, notebook.relative_to(repository_root).as_posix())
        tree = ast.parse(code)
        assert ".glob(" not in code
        assert ".rglob(" not in code
        assert "latest" not in code.lower()
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_experiment"
        ]
        assert all(
            len(call.args) == 2
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "config_path"
            for call in calls
        ), notebook


def test_linear_mnist_uses_unbound_runner_call_in_literal_loop(repository_root: Path) -> None:
    """The linear MNIST notebook passes only its config and owned output root."""

    code = _notebook_code(repository_root, "notebooks/use_cases/mnist/linear.ipynb")
    tree = ast.parse(code)
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "config_path"
        and isinstance(node.iter, ast.Name)
        and node.iter.id in {"SECTION_13_9_TOMLS", "SWEEP_TOMLS", "EXECUTION_TOMLS", "C521_TOMLS", "BOUNDED_TOMLS"}
    ]
    assert {loop.iter.id for loop in loops} == {"SECTION_13_9_TOMLS", "SWEEP_TOMLS", "EXECUTION_TOMLS", "C521_TOMLS", "BOUNDED_TOMLS"}
    assert len(loops) == 5

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_experiment"
    ]
    assert len(calls) == 5
    assert all([ast.dump(argument) for argument in call.args] == [
        "Name(id='config_path', ctx=Load())",
        "Name(id='NOTEBOOK_OUTPUT_ROOT', ctx=Load())",
    ] and call.keywords == [] for call in calls)
    assert all(sum(call in ast.walk(loop) for call in calls) == 1 for loop in loops)
    assert not any(
        isinstance(node, ast.Name)
        and node.id in {
            "FLOP_VALIDATION_MANIFEST_BINDING",
            "INSTRUMENTATION_QUALIFICATION_BINDING",
            "ordinary_artifact_bindings",
        }
        for node in ast.walk(tree)
    )


def test_linear_mnist_paper_executes_and_displays_each_status(repository_root: Path, tmp_path: Path) -> None:
    """Run each paper config in order and display its returned status."""

    notebook = json.loads((repository_root / "notebooks/use_cases/mnist/linear.ipynb").read_text(encoding="utf-8"))
    code = _notebook_code(repository_root, "notebooks/use_cases/mnist/linear.ipynb")
    paths = _assignment_value(code, "EXECUTION_TOMLS")
    assert len(paths) == len(set(paths)) == 75
    assert paths[-3:] == [
        f"configs/paper-suite/linear_mnist/heldout_producer/seed{seed}/experiment.toml"
        for seed in range(3)
    ]
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    paper_cells = [cell for cell in cells if "for config_path in EXECUTION_TOMLS" in cell]
    assert len(paper_cells) == 1
    root = Path("temp/test-paper-root")
    _check_linear_display(paths, "EXECUTION_TOMLS", "paper_results", paper_cells[0], root, tmp_path)


def test_linear_mnist_paper_honours_notebook_batch_selection(repository_root: Path) -> None:
    """The Linear-MNIST paper inventory can be partitioned for bounded notebook runs."""

    code = _notebook_code(repository_root, "notebooks/use_cases/mnist/linear.ipynb")
    assert "batch_index = int(batch_environment.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code
    assert "batch_count = int(batch_environment.get('CAT_NOTEBOOK_BATCH_COUNT', '1'))" in code
    assert "EXECUTION_TOMLS[:] = EXECUTION_TOMLS[batch_index::batch_count]" in code


def test_linear_mnist_sweep_executes_and_displays_each_status(repository_root: Path, tmp_path: Path) -> None:
    """Each sweep config runs once and its actual status is displayed."""

    notebook = json.loads((repository_root / "notebooks/use_cases/mnist/linear.ipynb").read_text(encoding="utf-8"))
    code = _notebook_code(repository_root, "notebooks/use_cases/mnist/linear.ipynb")
    paths = _literal_assignment(code, "SWEEP_TOMLS")
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    sweep_cells = [cell for cell in cells if "for config_path in SWEEP_TOMLS" in cell]
    assert len(sweep_cells) == 1
    root = Path("temp/test-sweep-root")
    assert len(paths) == len(set(paths)) == 84
    _check_linear_display(paths, "SWEEP_TOMLS", "sweep_results", sweep_cells[0], root, tmp_path)


def _check_linear_display(paths, list_name, result_name, cell, root, tmp_path):
    from unittest.mock import patch
    from experiments.outputs import OrdinaryResultStatus

    calls, shown = [], []

    def run(config_path, output_root):
        if calls:
            previous = shown[-1]
            assert previous["config"] == calls[-1][0]
            assert isinstance(previous["status"], OrdinaryResultStatus)
            assert previous["summary"] == {"checks": {"config": calls[-1][0]}}
        calls.append((config_path, output_root))
        result = tmp_path / str(len(calls))
        result.mkdir()
        status = {"format": "cat_status", "state": "completed", "completed_global_step": len(calls),
                  "failure_stage": None, "failed_section": None,
                  "exception_type": None, "exception_message": None}
        (result / "status.json").write_text(json.dumps(status), encoding="utf-8")
        (result / "summary.json").write_text(json.dumps({"checks": {"config": config_path}}), encoding="utf-8")
        return result

    namespace = {list_name: paths, "NOTEBOOK_OUTPUT_ROOT": root, "run_experiment": run}
    with patch("IPython.display.display", shown.append):
        exec(cell, namespace)
    assert calls == [(path, root) for path in paths]
    assert len(shown) == len(paths)
    for index, path in enumerate(paths, 1):
        assert shown[index - 1]["config"] == path
        assert shown[index - 1]["result_dir"] == tmp_path / str(index)
        assert shown[index - 1]["status"] == OrdinaryResultStatus(
            "cat_status", "completed", index, None, None, None, None)
        assert shown[index - 1]["summary"] == {"checks": {"config": path}}
    assert namespace[result_name] == {path: tmp_path / str(index) for index, path in enumerate(paths, 1)}

    def fail(config_path, output_root):
        raise RuntimeError("runner failed")

    namespace["run_experiment"] = fail
    with pytest.raises(RuntimeError, match="runner failed"):
        exec(cell, namespace)


def test_kd_notebook_binds_exact_teacher_snapshot(repository_root: Path) -> None:
    code = _notebook_code(repository_root, "notebooks/use_cases/cifar10_kd.ipynb")
    assert "teacher_snapshot" in code
    assert "teacher_final_snapshot" in code
    assert "_validate_vision_snapshot_index" in code
    assert "teacher_final.pt" not in code
    assert "producer_resolved_toml_sha256" in code
    assert "latest" not in code.lower()


def test_temporal_fill_notebook_lists_closed_inventory(repository_root: Path) -> None:
    code = _notebook_code(repository_root, "notebooks/studies/temporal_fill.ipynb")
    paths = _literal_assignment(code, "TOMLS")
    expected = [
        f"configs/diagnostics/temporal_fill/linear_mnist/{fill}/seed{seed}/experiment.toml"
        for fill in (
            "zero",
            "lowrank_diagonal",
            "last_exact",
            "cumulative_mean",
            "ema",
            "max_lookback_mean",
        )
        for seed in (0, 1, 2)
    ]
    assert paths == expected
    for config_path in paths:
        assert (repository_root / config_path).is_file(), config_path


def test_notebook_runner_sets_output_root_and_src_pythonpath(
    repository_root: Path,
    monkeypatch,
) -> None:
    """The script executes one named notebook with src importability and owned outputs."""
    module = _load_notebook_runner(repository_root)
    work_root = repository_root / "temp" / "tests" / f"notebook_runner_{uuid4().hex}"
    notebook_root = work_root / "notebooks"
    output_root = work_root / "outputs" / "notebooks"
    notebook = notebook_root / "use_cases" / "example.ipynb"
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text(
        json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def fake_execute(path, destination, *, execute_timeout, environment):
        captured["path"] = path
        captured["destination"] = destination
        captured["execute_timeout"] = execute_timeout
        captured["environment"] = environment

    monkeypatch.setattr(module, "NOTEBOOK_ROOT", notebook_root)
    monkeypatch.setattr(module, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(module, "SRC_ROOT", repository_root / "src")
    monkeypatch.setattr(module, "_execute_notebook_file", fake_execute)

    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    monkeypatch.delenv("RUFF_CACHE_DIR", raising=False)
    monkeypatch.delenv("IPYTHONDIR", raising=False)
    monkeypatch.delenv("JUPYTER_CONFIG_DIR", raising=False)
    monkeypatch.delenv("JUPYTER_DATA_DIR", raising=False)
    monkeypatch.delenv("JUPYTER_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("JUPYTER_ALLOW_INSECURE_WRITES", raising=False)

    executed = module.execute_notebook(
        notebook,
        output_root=output_root,
        execute_timeout=123,
    )

    assert executed == output_root / "use_cases" / "example" / "notebook_execution" / (
        "example.executed.ipynb"
    )
    assert captured["path"] == notebook
    assert captured["destination"] == executed
    assert captured["execute_timeout"] == 123
    env = captured["environment"]
    assert isinstance(env, dict)
    assert env["CAT_NOTEBOOK_OUTPUT_ROOT"] == str(output_root / "use_cases" / "example")
    assert env["UV_CACHE_DIR"] == "temp/.uv-cache"
    assert env["PYTHONPYCACHEPREFIX"] == "temp/pycache/notebook_runner"
    assert env["TORCH_EXTENSIONS_DIR"] == "temp/torch_extensions/prep_env"
    assert env["RUFF_CACHE_DIR"] == "temp/.ruff_cache"
    assert env["IPYTHONDIR"] == "temp/ipython"
    assert env["JUPYTER_CONFIG_DIR"] == "temp/jupyter/config"
    assert env["JUPYTER_DATA_DIR"] == "temp/jupyter/data"
    assert env["JUPYTER_RUNTIME_DIR"] == "temp/jupyter/runtime"
    assert env["JUPYTER_ALLOW_INSECURE_WRITES"] == "1"
    pythonpath = env["PYTHONPATH"].split(os.pathsep)
    assert str((repository_root / "src").resolve()) == pythonpath[0]


def test_notebook_runner_passes_deterministic_batch_selection(
    repository_root: Path,
    monkeypatch,
) -> None:
    """Batch arguments reach the fresh notebook environment unchanged."""
    module = _load_notebook_runner(repository_root)
    notebook, output_root, _ = _notebook_runner_output_case(repository_root, module)
    captured: dict[str, object] = {}

    def fake_execute(path, destination, *, execute_timeout, environment):
        captured["environment"] = environment

    monkeypatch.setattr(module, "NOTEBOOK_ROOT", notebook.parent.parent.parent)
    monkeypatch.setattr(module, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(module, "SRC_ROOT", repository_root / "src")
    monkeypatch.setattr(module, "_validate_output_root", lambda *args: output_root / "use_cases" / "example")
    monkeypatch.setattr(module, "_execute_notebook_file", fake_execute)

    module.execute_notebook(
        notebook,
        output_root=output_root,
        batch_index=1,
        batch_count=3,
    )

    env = captured["environment"]
    assert isinstance(env, dict)
    assert env["CAT_NOTEBOOK_BATCH_INDEX"] == "1"
    assert env["CAT_NOTEBOOK_BATCH_COUNT"] == "3"


def test_notebook_runner_rejects_partial_batch_arguments(repository_root: Path) -> None:
    """Batch selection cannot silently fall back to an unbounded run."""
    module = _load_notebook_runner(repository_root)
    with pytest.raises(ValueError, match="supplied together"):
        module.execute_notebook(
            repository_root / "notebooks" / "use_cases" / "fashion_mlp.ipynb",
            batch_index=0,
        )


def test_fashion_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The notebook batch rule covers every configured route exactly once."""
    code = _notebook_code(repository_root, "notebooks/use_cases/fashion_mlp.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 60
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert [path for batch in batches for path in batch] == [
        inventory[index]
        for offset in range(7)
        for index in range(offset, len(inventory), 7)
    ]
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_student_mnist49_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The Student-MNIST49 inventory is partitioned without changing order."""
    code = _notebook_code(repository_root, "notebooks/use_cases/student_mnist49.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 21
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_movielens_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The MovieLens inventory is partitioned without changing route order."""
    code = _notebook_code(repository_root, "notebooks/use_cases/movielens_dlrm.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::6] for index in range(6)]

    assert len(inventory) == 18
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_fashion_linear_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The Fashion-Linear ordinary inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/fashion_linear.ipynb")
    inventory = _literal_assignment(code, "EXECUTION_TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 63
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_fashion_convnet_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The Fashion-ConvNet ordinary inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/fashion_convnet.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 69
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_transformer_wikitext2_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The WikiText-2 ordinary inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/transformer_wikitext2.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 105
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_cifar10_resnet18_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The CIFAR-10 owner inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/cifar10_resnet18.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 135
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)
    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code
    assert "for config_path in BOUNDED_TOMLS if batch_index == 0 else ()" in code


def test_moe_wikitext2_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The MoE WikiText-2 owner inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/moe_wikitext2.ipynb")
    inventory = _literal_assignment(code, "EXECUTION_TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 102
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)
    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code


def test_cifar10_loss_sampling_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The CIFAR-10 loss-sampling owner inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/cifar10_loss_sampling.ipynb")
    inventory = _literal_assignment(code, "EXECUTION_TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 48
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)
    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code


def test_heldout_linear_mnist_notebook_batch_slices_diagnostics(repository_root: Path) -> None:
    """Held-out diagnostics are partitioned while all producer bindings remain available."""
    code = _notebook_code(repository_root, "notebooks/use_cases/heldout_linear_mnist.ipynb")
    producers = _literal_assignment(code, "PRODUCER_TOMLS")
    diagnostics = _literal_assignment(code, "DIAGNOSTIC_TOMLS")
    combined = _literal_assignment(code, "TOMLS")

    batches = [diagnostics[index::7] for index in range(7)]

    assert len(producers) == 3
    assert len(diagnostics) == 45
    assert len(combined) == 48
    assert sum(len(batch) for batch in batches) == len(diagnostics)
    assert len({path for batch in batches for path in batch}) == len(diagnostics)
    assert "DIAGNOSTIC_TOMLS = DIAGNOSTIC_TOMLS[batch_index::batch_count]" in code
    assert "producer_result_by_suite_seed" in code


@pytest.mark.parametrize(
    "notebook_name",
    [
        "synthetic_gradient_quadratic.ipynb",
        "synthetic_gradient_toeplitz.ipynb",
        "synthetic_gradient_variance.ipynb",
    ],
)
def test_synthetic_gradient_notebook_batch_slices_partition_inventory(
    repository_root: Path, notebook_name: str
) -> None:
    """Generated-gradient owner inventories are partitioned without duplication."""
    code = _notebook_code(repository_root, f"notebooks/use_cases/{notebook_name}")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 57
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)
    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code


@pytest.mark.parametrize(
    ("notebook_name", "expected_count"),
    [
        ("vine_d8_synthetic.ipynb", 21),
        ("synthetic_heavy_tail_copula.ipynb", 12),
        ("synthetic_binary_vqc120.ipynb", 18),
    ],
)
def test_synthetic_diagnostic_notebook_batch_slices_partition_inventory(
    repository_root: Path, notebook_name: str, expected_count: int
) -> None:
    """Synthetic diagnostic inventories are partitioned without duplication."""
    code = _notebook_code(repository_root, f"notebooks/use_cases/{notebook_name}")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == expected_count
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)
    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code


def test_graph_closed_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The graph-scaling owner inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/graph_closed_16expert.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 31
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)
    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code
    assert "run_graph_scaling(config_path, NOTEBOOK_OUTPUT_ROOT)" in code


def test_mnist_mlp_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The MNIST-MLP ordinary inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/mnist_mlp.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 60
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def test_mnist_mlp_notebook_runs_bounded_setup_only_in_first_batch(repository_root: Path) -> None:
    """Later paper batches must not rerun the bounded setup trajectories."""
    code = _notebook_code(repository_root, "notebooks/use_cases/mnist_mlp.ipynb")

    assert "batch_index = int(os.environ.get('CAT_NOTEBOOK_BATCH_INDEX', '0'))" in code
    assert "if batch_index == 0:" in code
    assert code.index("if batch_index == 0:") < code.index("for config_path in BOUNDED_TOMLS:")


def test_mnist_convnet_notebook_batch_slices_partition_inventory(repository_root: Path) -> None:
    """The MNIST-ConvNet production inventory is partitioned without duplication."""
    code = _notebook_code(repository_root, "notebooks/use_cases/mnist_convnet.ipynb")
    inventory = _literal_assignment(code, "TOMLS")

    batches = [inventory[index::7] for index in range(7)]

    assert len(inventory) == 69
    assert sum(len(batch) for batch in batches) == len(inventory)
    assert len({path for batch in batches for path in batch}) == len(inventory)


def _notebook_runner_output_case(
    repository_root: Path,
    module: ModuleType,
) -> tuple[Path, Path, Path]:
    """Create one isolated notebook runner case and return its paths."""

    work_root = repository_root / "temp" / "tests" / f"notebook_runner_{uuid4().hex}"
    notebook_root = work_root / "notebooks"
    output_root = work_root / "outputs" / "notebooks"
    notebook = notebook_root / "use_cases" / "example.ipynb"
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text(
        json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
        encoding="utf-8",
    )
    module.NOTEBOOK_ROOT = notebook_root
    module.OUTPUT_ROOT = output_root
    return notebook, output_root, output_root / "use_cases" / "example"


def test_notebook_runner_accepts_default_output_root(
    repository_root: Path,
    monkeypatch,
) -> None:
    """The default output root is expanded to the requested notebook owner."""

    module = _load_notebook_runner(repository_root)
    notebook, output_root, expected = _notebook_runner_output_case(
        repository_root,
        module,
    )
    monkeypatch.setattr(module, "_execute_notebook_file", lambda *args, **kwargs: None)

    assert module.execute_notebook(notebook, output_root=output_root) == (
        expected / "notebook_execution" / "example.executed.ipynb"
    )


def test_notebook_runner_accepts_explicit_notebook_output_root(
    repository_root: Path,
    monkeypatch,
) -> None:
    """An explicit notebook-owned root is used as supplied without another slug."""

    module = _load_notebook_runner(repository_root)
    notebook, output_root, expected = _notebook_runner_output_case(
        repository_root,
        module,
    )
    explicit_root = expected
    monkeypatch.setattr(module, "_execute_notebook_file", lambda *args, **kwargs: None)

    assert module.execute_notebook(notebook, output_root=explicit_root).parent == (
        expected / "notebook_execution"
    )


@pytest.mark.parametrize(
    "output_root",
    ("campaign", "unrelated"),
)
def test_notebook_runner_rejects_unowned_output_roots(
    repository_root: Path,
    monkeypatch,
    output_root: str,
) -> None:
    """Campaign roots and another notebook's root fail before directory creation."""

    module = _load_notebook_runner(repository_root)
    notebook, root, expected = _notebook_runner_output_case(repository_root, module)
    requested = (
        root.parent / output_root
        if output_root == "campaign"
        else root / "use_cases" / "other"
    )
    monkeypatch.setattr(module, "_execute_notebook_file", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="(output root|notebook_output_root)"):
        module.execute_notebook(notebook, output_root=requested)
    assert not requested.exists()
    assert not expected.exists()


def test_notebook_runner_rejects_output_root_outside_repository(
    repository_root: Path,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """An output root outside the repository fails before execution or creation."""

    module = _load_notebook_runner(repository_root)
    notebook, _, expected = _notebook_runner_output_case(repository_root, module)
    outside = tmp_path / "outputs" / "notebooks" / "example"
    monkeypatch.setattr(module, "_execute_notebook_file", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="repository"):
        module.execute_notebook(notebook, output_root=outside)
    assert not outside.exists()
    assert not expected.exists()


def test_notebook_executor_uses_repository_root_as_execution_path(
    repository_root: Path,
    monkeypatch,
) -> None:
    """Notebook execution must resolve literal repo-relative paths from the repo root."""
    module = _load_notebook_runner(repository_root)
    notebook = repository_root / "temp" / "tests" / f"notebook_runner_{uuid4().hex}.ipynb"
    executed = notebook.with_suffix(".executed.ipynb")
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text(
        json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    class FakeExecutePreprocessor:
        def __init__(self, *, timeout):
            captured["timeout"] = timeout

        def preprocess(self, document, resources):
            captured["document"] = document
            captured["resources"] = resources

    def fake_read(path, *, as_version):
        captured["read_path"] = path
        captured["as_version"] = as_version
        return {"cells": []}

    def fake_write(document, path):
        captured["write_document"] = document
        captured["write_path"] = path

    monkeypatch.setattr(module, "_execute_preprocessor_class", lambda: FakeExecutePreprocessor)
    monkeypatch.setattr(
        module,
        "_nbformat_module",
        lambda: SimpleNamespace(read=fake_read, write=fake_write),
    )

    module._execute_notebook_file(
        notebook,
        executed,
        execute_timeout=456,
        environment={"CAT_NOTEBOOK_OUTPUT_ROOT": "temp/out"},
    )

    assert captured["timeout"] == 456
    assert captured["read_path"] == notebook
    assert captured["as_version"] == 4
    assert captured["resources"] == {"metadata": {"path": str(Path.cwd())}}
    assert captured["write_path"] == executed


def test_notebook_runner_rejects_existing_output_by_default(
    repository_root: Path,
    monkeypatch,
) -> None:
    """Notebook execution must not overwrite an existing executed notebook silently."""

    module = _load_notebook_runner(repository_root)
    work_root = repository_root / "temp" / "tests" / f"notebook_runner_{uuid4().hex}"
    notebook_root = work_root / "notebooks"
    output_root = work_root / "outputs" / "notebooks"
    notebook = notebook_root / "use_cases" / "example.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text(
        json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
        encoding="utf-8",
    )
    executed = output_root / "use_cases" / "example" / "notebook_execution" / "example.executed.ipynb"
    executed.parent.mkdir(parents=True)
    executed.write_text("existing", encoding="utf-8")

    monkeypatch.setattr(module, "NOTEBOOK_ROOT", notebook_root)

    try:
        module.execute_notebook(notebook, output_root=output_root)
    except FileExistsError as exc:
        assert "allow-existing-output" in str(exc)
    else:
        raise AssertionError("existing executed notebook should fail loudly")
