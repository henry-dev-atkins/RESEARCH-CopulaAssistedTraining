"""Host-only checks for the PEFT notebook result display."""

import json
import os
from pathlib import Path
from typing import Any, Callable

import pytest
from IPython import display as ipython_display

from experiments import outputs, runner
from experiments.outputs import ExistingResultError, OrdinaryResultStatus


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/use_cases/bert_glue_houlsby_peft.ipynb"
PREFIX = "configs/paper-suite/bert_glue_houlsby_peft/"
INVENTORY = """
cola_baseline_torch/seed0/experiment.toml
cola_baseline_torch/seed1/experiment.toml
cola_baseline_torch/seed2/experiment.toml
cola_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
mrpc_baseline_torch/seed0/experiment.toml
mrpc_baseline_torch/seed1/experiment.toml
mrpc_baseline_torch/seed2/experiment.toml
mrpc_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
rte_baseline_torch/seed0/experiment.toml
rte_baseline_torch/seed1/experiment.toml
rte_baseline_torch/seed2/experiment.toml
rte_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
sst2_baseline_torch/seed0/experiment.toml
sst2_baseline_torch/seed1/experiment.toml
sst2_baseline_torch/seed2/experiment.toml
sst2_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
""".splitlines()[1:]
EXECUTION = """
cola_baseline_torch/seed0/experiment.toml
cola_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
cola_baseline_torch/seed2/experiment.toml
cola_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_baseline_torch/seed0/experiment.toml
cola_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
mrpc_baseline_torch/seed2/experiment.toml
cola_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
rte_baseline_torch/seed0/experiment.toml
cola_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
rte_baseline_torch/seed2/experiment.toml
cola_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
sst2_baseline_torch/seed0/experiment.toml
cola_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
sst2_baseline_torch/seed2/experiment.toml
cola_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
cola_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
mrpc_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
rte_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
sst2_cat_all_active_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_max_var_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_min_var_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
sst2_cat_all_active_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_all_active_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_max_var_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_zero_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_max_var_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_min_var_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p25_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_min_var_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p25_zero_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_random_sparse_architectural_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p5_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_zero_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p5_zero_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_zero_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p25_lre_random_gradient_tensor/seed0/experiment.toml
cola_baseline_torch/seed1/experiment.toml
sst2_cat_ar0p25_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p25_zero_random_gradient_tensor/seed0/experiment.toml
mrpc_baseline_torch/seed1/experiment.toml
sst2_cat_ar0p25_zero_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p5_lre_random_gradient_tensor/seed0/experiment.toml
rte_baseline_torch/seed1/experiment.toml
sst2_cat_ar0p5_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p5_zero_random_gradient_tensor/seed0/experiment.toml
sst2_baseline_torch/seed1/experiment.toml
sst2_cat_ar0p5_zero_random_gradient_tensor/seed2/experiment.toml
cola_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
cola_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
cola_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
mrpc_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
mrpc_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
mrpc_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
rte_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
rte_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
rte_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
sst2_cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml
sst2_cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml
sst2_cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml
""".splitlines()[1:]


def _execute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_runner: Callable[..., Path], shown: list[Any]) -> dict[str, Any]:
    """Execute the actual setup and execution cells with host-only boundaries."""
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    setup = next(cell for cell in cells if "EXECUTION_TOMLS =" in cell)
    execution = next(cell for cell in cells if "for config_path in EXECUTION_TOMLS" in cell)
    monkeypatch.setenv("CAT_NOTEBOOK_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(runner, "run_experiment", fake_runner)
    monkeypatch.setattr(ipython_display, "display", shown.append)
    namespace: dict[str, Any] = {"display": shown.append}
    exec(compile(setup, str(NOTEBOOK), "exec"), namespace)
    expected_tomls = {
        PREFIX + path.relative_to(ROOT / "configs/paper-suite/bert_glue_houlsby_peft").as_posix()
        for path in (ROOT / "configs/paper-suite/bert_glue_houlsby_peft").rglob("experiment.toml")
    }
    assert set(namespace["TOMLS"]) == expected_tomls
    assert len(namespace["TOMLS"]) == len(expected_tomls)
    assert set(namespace["EXECUTION_TOMLS"]) == expected_tomls
    assert len(namespace["EXECUTION_TOMLS"]) == len(expected_tomls)
    assert namespace["PRIMARY_QUALITY_METRIC_BY_TASK"] == {
        "sst2": "validation_accuracy", "rte": "validation_accuracy",
        "mrpc": "mrpc_f1", "cola": "matthews_correlation",
    }
    assert namespace["PRIMARY_QUALITY_METRIC"] == namespace["PRIMARY_QUALITY_METRIC_BY_TASK"]
    exec(compile(execution, str(NOTEBOOK), "exec"), namespace)
    return namespace


def _write_result(path: Path, index: int) -> tuple[OrdinaryResultStatus, dict[str, Any]]:
    """Write distinct valid status and summary evidence at the supplied path."""
    os.makedirs(outputs._os_path(path))
    status = outputs._finalize_ordinary_status(
        path, outputs.initial_ordinary_status(), state="completed", completed_global_step=index
    )
    summary = {"checks": {"quality": True}, "index": index, "details": [index, index + 1]}
    with open(outputs._os_path(path / "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream)
    return status, summary


def test_peft_displays_each_result_before_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Display each distinct result before starting the next trajectory."""
    calls: list[str] = []
    shown: list[Any] = []
    expected: list[dict[str, Any]] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Write one result without starting a worker."""
        assert len(shown) == len(calls)
        assert root == tmp_path
        calls.append(config)
        result = tmp_path / str(len(calls))
        status, summary = _write_result(result, len(calls))
        expected.append({"config_path": config, "result_directory": str(result), "status": status, "summary": summary})
        return result

    namespace = _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert calls == namespace["EXECUTION_TOMLS"]
    assert shown == expected
    assert namespace["results"] == {item["config_path"]: Path(item["result_directory"]) for item in expected}


@pytest.mark.parametrize("damage", [
    "missing_status", "malformed_status", "invalid_status", "missing_summary",
    "malformed_summary", "nonobject_summary", "missing_checks", "nonobject_checks",
])
def test_peft_rejects_invalid_result_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """Aggregate invalid evidence after every explicit trajectory is attempted."""
    calls: list[str] = []
    shown: list[Any] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Create one result and damage the selected evidence."""
        assert root == tmp_path
        calls.append(config)
        result = tmp_path / str(len(calls))
        _write_result(result, 1)
        status = result / "status.json"
        summary = result / "summary.json"
        if damage == "missing_status":
            status.unlink()
        elif damage == "malformed_status":
            status.write_text("{", encoding="utf-8")
        elif damage == "invalid_status":
            status.write_text("{}", encoding="utf-8")
        elif damage == "missing_summary":
            summary.unlink()
        elif damage == "malformed_summary":
            summary.write_text("{", encoding="utf-8")
        elif damage == "nonobject_summary":
            summary.write_text("[]", encoding="utf-8")
        elif damage == "missing_checks":
            summary.write_text("{}", encoding="utf-8")
        else:
            summary.write_text('{"checks": []}', encoding="utf-8")
        return result

    errors = {
        "missing_status": ExistingResultError, "malformed_status": json.JSONDecodeError,
        "invalid_status": ExistingResultError, "missing_summary": FileNotFoundError,
        "malformed_summary": json.JSONDecodeError, "nonobject_summary": ValueError,
        "missing_checks": ValueError, "nonobject_checks": ValueError,
    }
    with pytest.raises(errors[damage]):
        _execute(monkeypatch, tmp_path, fake_runner, shown)
        assert calls == namespace["EXECUTION_TOMLS"]
    assert shown == []


def test_peft_propagates_runner_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep successful displays and aggregate the original second-run error."""
    calls: list[str] = []
    shown: list[Any] = []
    failure = RuntimeError("controlled runner failure")
    first: list[tuple[OrdinaryResultStatus, dict[str, Any]]] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Return one result and raise on the next call."""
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
    assert len(calls) == 288
    assert len(shown) == len(calls) - 1
    assert shown[0] == {"config_path": calls[0], "result_directory": str(tmp_path / "first"),
                        "status": first[0][0], "summary": first[0][1]}


def test_peft_converts_summary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove the summary is read through the existing OS path conversion."""
    shown: list[Any] = []
    failure = RuntimeError("stop after first result")
    result = tmp_path / "result"
    _write_result(result, 1)
    alternate = tmp_path / "alternate.json"
    alternate.write_text(json.dumps({"checks": {}, "marker": "converted"}), encoding="utf-8")
    original = outputs._os_path
    converted: list[Path] = []

    def convert(path: Path) -> str:
        """Redirect only the selected summary path."""
        if path == result / "summary.json":
            converted.append(path)
            return original(alternate)
        return original(path)

    def fake_runner(config: str, root: Path) -> Path:
        """Return one result and stop after its display."""
        assert root == tmp_path
        if shown:
            raise failure
        return result

    monkeypatch.setattr(outputs, "_os_path", convert)
    with pytest.raises(RuntimeError) as caught:
        _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert isinstance(caught.value, RuntimeError)
    assert str(failure) in str(caught.value)
    assert converted == [result / "summary.json"]
    assert shown[0]["summary"]["marker"] == "converted"


@pytest.mark.skipif(os.name != "nt", reason="Windows extended paths are platform-specific")
def test_peft_real_long_summary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read real status and summary under an absolute Windows long path."""
    shown: list[Any] = []
    failure = RuntimeError("stop after first result")
    result = tmp_path / ("a" * 90) / ("b" * 90) / ("c" * 90)
    assert len(str(result.resolve())) > 260
    status, summary = _write_result(result, 7)
    calls: list[str] = []

    def fake_runner(config: str, root: Path) -> Path:
        """Return the long-path result once and stop on the next call."""
        assert root == tmp_path
        calls.append(config)
        if len(calls) == 2:
            raise failure
        return result

    with pytest.raises(RuntimeError) as caught:
        _execute(monkeypatch, tmp_path, fake_runner, shown)
    assert isinstance(caught.value, RuntimeError)
    assert str(failure) in str(caught.value)
    assert len(calls) == 288
    assert len(shown) == len(calls) - 1
    assert shown[0] == {"config_path": calls[0], "result_directory": str(result), "status": status, "summary": summary}

