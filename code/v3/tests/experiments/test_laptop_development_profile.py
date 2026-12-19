"""Development-only laptop profile boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from cat.common import CATSetupError
from diagnostics import graph_scaling
from experiments import runner
from scripts import notebook_runner, prep_env, qualify_gpu
from scripts.qualify_gpu import GPUEnvironmentError
from validation import case_worker, flop_runner, ncu_launcher


@pytest.fixture(autouse=True)
def _select_laptop_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the development-only profile for each boundary check."""

    monkeypatch.setenv("CAT_NATIVE_BUILD_PROFILE", "laptop_cuda126")


def test_laptop_profile_rejects_public_execution_routes(tmp_path: Path) -> None:
    """Reject public execution routes before they can create output."""

    output = tmp_path / "output"
    routes = (
        lambda: runner.run_experiment(tmp_path / "missing.toml", output),
        lambda: graph_scaling.run_graph_scaling(tmp_path / "missing.toml", output),
        lambda: flop_runner.run_flop_validation(
            "selected_linear_rows", dimensions={}, repetitions=1, output_root=output
        ),
        lambda: ncu_launcher.profile_flop_validation(
            "selected_linear_rows", dimensions={}, repetitions=1, output_root=output
        ),
        lambda: notebook_runner.execute_notebook(tmp_path / "missing.ipynb", output_root=output),
        lambda: prep_env.prepare_environment(check=True),
    )

    for route in routes:
        with pytest.raises(CATSetupError, match="development-only"):
            route()

    assert not output.exists()


def test_laptop_profile_rejects_private_workers_before_output(tmp_path: Path) -> None:
    """Reject worker entry points before parsing inputs or reserving output."""

    output = tmp_path / "output"
    workers = (
        lambda: runner.run_worker(
            resolved_toml=tmp_path / "missing.toml",
            result_dir=output,
            evidence_mode="canonical",
        ),
        lambda: graph_scaling._run_graph_scaling_worker(
            resolved_path=(tmp_path / "resolved.toml").resolve(),
            result_dir=output.resolve(),
            expected_resolved_sha256="missing",
            source_config="missing.toml",
        ),
        lambda: flop_runner._run_worker({}, output, 1.0),
        lambda: case_worker.run_case(tmp_path / "missing.json", output),
        lambda: case_worker.run_raw_case(tmp_path / "missing.json", output),
    )

    for worker in workers:
        with pytest.raises(CATSetupError, match="development-only"):
            worker()

    assert not output.exists()


def test_laptop_profile_rejects_gpu_qualification_writers(tmp_path: Path) -> None:
    """Reject qualification writers before they inspect hardware or write files."""
    assert not hasattr(qualify_gpu, "run_task")
    assert not hasattr(qualify_gpu, "generate_timing_machine")
