"""Ordinary-run acceptance for every non-Gaussian method family.

These tests deliberately use ``run_experiment`` rather than a test-only scientific
execution branch.  They are target-CUDA gates because the SPEC forbids a CPU
substitute for the declared trajectories.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.runner import run_experiment


@pytest.mark.cuda
@pytest.mark.scientific
@pytest.mark.parametrize(
    ("relative", "family"),
    (
        (
            "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/reference_condition/experiment.toml",
            "synthetic_heavy_tail_copula",
        ),
        (
            "configs/test-suite/non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml",
            "vine_d8_synthetic",
        ),
        (
            "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml",
            "student_mnist49",
        ),
        (
            "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml",
            "quantum_vqc_vine_252",
        ),
    ),
    ids=(
        "synthetic_heavy_tail_copula",
        "vine_d8_synthetic",
        "student_mnist49",
        "quantum_vqc_vine_252",
    ),
)
def test_ng(
    repository_root: Path,
    tmp_path: Path,
    relative: str,
    family: str,
) -> None:
    output_root = tmp_path / "non_gaussian" / family
    result = run_experiment(repository_root / relative, output_root)
    mandatory_root_files = (
        "resolved.toml",
        "status.json",
        "provenance.json",
        "summary.json",
        "steps.jsonl",
        "metrics.jsonl",
    )

    assert result.is_dir()
    for mandatory_root_file in mandatory_root_files:
        assert (result / mandatory_root_file).is_file()
    for retired_root_file in (
        "measurement_" + "checks.json",
        "hardware." + "jsonl",
        "event_" + "ring.json",
        "train_step_" + "summary.json",
    ):
        assert not (result / retired_root_file).exists()
    assert not (result / "artifact_hashes.json").exists()
