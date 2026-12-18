"""Single-TOML runner reservation and immutable identity contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from experiments import runner


@pytest.mark.cuda
def test_linear_mnist_run_experiment_uses_real_worker(
    repository_root: Path,
    tmp_path: Path,
) -> None:
    """The public path validates, reserves, and launches the real worker."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    output_root = tmp_path / "run_experiment_real_worker"

    result = runner.run_experiment(source, output_root)

    assert result.is_relative_to(output_root)
    assert (result / "resolved.toml").is_file()
    status = json.loads((result / "status.json").read_text(encoding="utf-8"))
    assert status["format"] == "cat_status"
    assert status["state"] == "completed"
    assert status["completed_global_step"] == 31
    assert result.name.startswith("experiment__")
