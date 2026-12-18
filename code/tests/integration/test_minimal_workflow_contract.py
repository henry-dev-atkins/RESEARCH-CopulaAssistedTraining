"""Section 13.9 minimal workflow execution contract tests."""

from __future__ import annotations

import pytest
import json
import math
from pathlib import Path
from uuid import uuid4

from diagnostics.graph_scaling import load_graph_scaling_config, run_graph_scaling
from experiments import runner
from experiments.outputs import sha256_file
from experiments.config import load_and_validate_config
from experiments.runner import run_experiment


ORDINARY_PATHS = (
    "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
    "configs/test-suite/linear_mnist/baseline_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml",
)
GRAPH_PATHS = (
    "configs/diagnostics/graph_scaling/full_backward.toml",
    "configs/diagnostics/graph_scaling/mask_after_backward.toml",
    "configs/diagnostics/graph_scaling/graph_closed.toml",
)
GRAPH_ALGORITHMS = ("full_backward", "mask_after_backward", "graph_closed")
GRAPH_NOTEBOOK_OUTPUT_ROOT = Path("outputs/notebooks/use_cases/graph_closed_16expert")


def _json(path: Path) -> dict[str, object]:
    """Read one JSON object from a result file."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _jsonl(path: Path) -> list[dict[str, object]]:
    """Read JSONL rows from a result file."""

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert all(isinstance(row, dict) for row in rows)
    return rows


def _finite_non_negative(value: object) -> bool:
    """Return true for finite non-negative ints and floats."""

    return isinstance(value, int | float) and math.isfinite(float(value)) and value >= 0


def _assert_files(root: Path, names: set[str]) -> None:
    """Assert that one result root contains each required file."""

    missing = sorted(
        name
        for name in names
        if not ((root / name).is_dir() if name.endswith("/") else (root / name).is_file())
    )
    assert missing == []


def _json_binding(repo_root: Path, path: Path) -> dict[str, str]:
    """Return one repo-relative binding row for a JSON manifest."""

    return {
        "path": path.relative_to(repo_root).as_posix(),
        "sha256": sha256_file(path),
    }


def test_section_13_9_ordinary_paths_exist_and_validate(repository_root: Path) -> None:
    """The exact bounded ordinary configs exist and validate."""

    for relative in ORDINARY_PATHS:
        path = repository_root / relative
        assert path.is_file()
        load_and_validate_config(path)


def test_section_13_9_cat_paths_use_the_architectural_selector(repository_root: Path) -> None:
    """The three CAT rows use the full selector name carried by the config."""

    for relative in ORDINARY_PATHS[2:]:
        config = load_and_validate_config(repository_root / relative)
        assert config.cat is not None
        assert config.cat.selector["name"] == "random_sparse_architectural"


def test_section_13_9_zero_and_lre_rows_share_selector_schedule_inputs(repository_root: Path) -> None:
    """Matched Zero and LRE rows keep the same selector unit and warm-up contract."""

    zero = load_and_validate_config(repository_root / ORDINARY_PATHS[3])
    lre = load_and_validate_config(repository_root / ORDINARY_PATHS[4])
    assert zero.cat is not None and lre.cat is not None
    assert zero.cat.warmup_steps == lre.cat.warmup_steps
    assert zero.cat.selector == lre.cat.selector


@pytest.mark.cuda
def test_section_13_9_runs_all_ordinary_workflows(repository_root: Path) -> None:
    """All Section 13.9 ordinary configs execute through the direct runner."""

    output_root = repository_root / "temp" / "tests" / "pytest_tmp_path" / f"s139_{uuid4().hex[:8]}"
    for relative in ORDINARY_PATHS:
        config = load_and_validate_config(repository_root / relative)
        result = run_experiment(relative, output_root / Path(relative).parent.name)
        expected_artifacts = set(runner._ordinary_required_artifacts_for_config(config))
        if (result / "verification").is_dir():
            expected_artifacts.add("verification/")
        _assert_files(result, expected_artifacts)
        assert not (result / "artifact_hashes.json").exists()
        status = _json(result / "status.json")
        summary = _json(result / "summary.json")
        checks = summary["checks"]
        steps = _jsonl(result / "steps.jsonl")
        metrics = _jsonl(result / "metrics.jsonl")
        assert status["state"] == "completed"
        assert set(checks) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
        assert all(set(check) >= {"state", "errors"} for check in checks.values())
        assert status["format"] == "cat_status"
        assert set(status) == {
            "format",
            "state",
            "completed_global_step",
            "failure_stage",
            "failed_section",
            "exception_type",
            "exception_message",
        }
        assert all(checks[name]["errors"] == [] for name in checks)
        assert checks["quality"]["state"] == "ok"
        assert checks["flops"]["state"] == "ok"
        assert summary["training_wall_time_seconds"] > 0
        assert _finite_non_negative(summary["training_gpu_time_ms"])
        assert summary["flops"]["flops_applicable"] is True
        assert summary["flops"]["training_flops"] > 0
        assert "cuda_complete_step_ms_total" not in summary
        assert "quality" not in summary
        assert len(steps) >= 1
        for row in steps:
            assert _finite_non_negative(row["step_gpu_ms"])
            assert isinstance(row["section_gpu_ms"], dict)
            assert row["section_gpu_ms"]
            assert all(_finite_non_negative(value) for value in row["section_gpu_ms"].values())
            assert _finite_non_negative(row["section_sum_gpu_ms"])
            assert row["section_sum_reconciles"] is True
            assert isinstance(row["operation_flops"], dict)
            assert isinstance(row["operation_sections"], dict)
            assert isinstance(row["section_flops"], dict)
            assert row["operation_flops"]
            assert row["operation_sections"]
            assert row["section_flops"]
            assert row["step_flops"] > 0
            assert row["model_training_flops"] >= 0
            assert row["optimizer_flops"] >= 0
            assert row["cat_estimator_flops"] >= 0
        assert len(metrics) >= 1
        quality_rows = [
            row
            for row in metrics
            if "completed_global_step" in row
            and "cumulative_training_wall_time_seconds_at_checkpoint" in row
            and "cumulative_training_gpu_time_ms_at_checkpoint" in row
            and "cumulative_training_flops_at_checkpoint" in row
            and "cumulative_functional_a_t_at_checkpoint" in row
        ]
        assert quality_rows
        metric_fields = {
            "completed_global_step",
            "cumulative_training_wall_time_seconds_at_checkpoint",
            "cumulative_training_gpu_time_ms_at_checkpoint",
            "cumulative_training_flops_at_checkpoint",
            "cumulative_functional_a_t_at_checkpoint",
            "format_version",
            "row_id",
            "checkpoint_id",
            "epoch",
            "split",
        }
        terminal = quality_rows[-1]
        assert terminal["completed_global_step"] >= 1
        assert _finite_non_negative(terminal["cumulative_training_wall_time_seconds_at_checkpoint"])
        assert _finite_non_negative(terminal["cumulative_training_gpu_time_ms_at_checkpoint"])
        assert terminal["cumulative_training_flops_at_checkpoint"] > 0
        assert _finite_non_negative(terminal["cumulative_functional_a_t_at_checkpoint"])
        assert any(
            isinstance(value, int | float) and math.isfinite(float(value))
            for key, value in terminal.items()
            if key not in metric_fields and not key.startswith("cumulative_")
        )



def test_section_13_9_graph_paths_exist_and_validate(repository_root: Path) -> None:
    """The exact top-level graph diagnostics exist and validate."""

    for relative, algorithm in zip(GRAPH_PATHS, GRAPH_ALGORITHMS, strict=True):
        path = repository_root / relative
        assert path.is_file()
        assert load_graph_scaling_config(path).algorithm == algorithm


@pytest.mark.cuda
def test_section_13_9_runs_all_graph_workflows(tmp_path: Path) -> None:
    """All Section 13.9 graph diagnostics execute through the direct harness."""

    for relative, algorithm in zip(GRAPH_PATHS, GRAPH_ALGORITHMS, strict=True):
        result = run_graph_scaling(relative, GRAPH_NOTEBOOK_OUTPUT_ROOT)
        _assert_files(
            result,
            {
                "summary.json",
                "steps.jsonl",
                "artifact_hashes.json",
                "graph_identity.json",
                "resolved.toml",
                "status.json",
            },
        )
        assert _json(result / "status.json")["state"] == "completed"
        summary = _json(result / "summary.json")
        assert summary["algorithm"] == algorithm
        assert set(summary["checks"]) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
        assert all(set(check) == {"state", "errors"} for check in summary["checks"].values())
        assert _json(result / "graph_identity.json")["algorithm"] == algorithm
