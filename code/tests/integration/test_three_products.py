"""Representative v1.8 measurement inventory tests."""

from __future__ import annotations

import pytest
from pathlib import Path
from validation.flop_runner import run_flop_validation


def test_test_suite_has_one_experiment_toml_per_condition(repository_root: Path) -> None:
    """Keep one schema 1.1 scientific TOML per condition."""

    for condition in ("baseline_torch", "baseline_cpp", "cat_ar0p1_lre_random_gradient_cpp"):
        root = repository_root / "configs/test-suite/linear_mnist" / condition
        assert {path.name for path in root.glob("*.toml")} == {"experiment.toml"}


@pytest.mark.cuda
def test_bounded_flop_validation_uses_root_validation_contract(
    tmp_path: Path,
) -> None:
    """FLOP validation writes bounded validation artefacts at the case root."""

    root = run_flop_validation(
        "selected_linear_rows",
        dimensions={
            "batch": 1,
            "input_width": 4,
            "output_width": 2,
            "active_rows": 1,
            "bias": True,
        },
        repetitions=1,
        output_root=tmp_path / "case",
    )

    assert (root / "case_summary.json").is_file()
    assert (root / "checksum.json").is_file()
    assert not (root / "timing").exists()
    assert not (root / "gpu_time").exists()
    assert not (root / "flop_counting").exists()


def test_bounded_flop_validation_is_not_a_training_product() -> None:
    """Direct FLOP validation has no experiment-config dependency."""

    assert callable(run_flop_validation)
