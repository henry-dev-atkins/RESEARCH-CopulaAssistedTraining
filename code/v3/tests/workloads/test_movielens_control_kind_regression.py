"""Regression coverage for the MovieLens full-update control identity."""

from __future__ import annotations

from pathlib import Path

from experiments.config import load_and_validate_config


ROOT = Path("configs/paper-suite/movielens_dlrm/baseline_full_update")


def test_movielens_full_update_uses_full_exact_control() -> None:
    paths = sorted(ROOT.glob("seed*/experiment.toml"))
    assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
    assert {
        load_and_validate_config(path).control.kind
        for path in paths
    } == {"full_exact"}
