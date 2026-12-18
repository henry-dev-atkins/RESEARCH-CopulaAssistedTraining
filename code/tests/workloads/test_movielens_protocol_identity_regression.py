"""Regression coverage for the MovieLens paper protocol identity."""

from __future__ import annotations

from pathlib import Path

from experiments.config import load_and_validate_config


ROOT = Path("configs/paper-suite/movielens_dlrm")


def test_movielens_paper_configs_use_the_spec_protocol_id() -> None:
    """Require every current MovieLens paper config to use the route identity."""

    paths = sorted(ROOT.glob("**/seed*/experiment.toml"))
    assert len(paths) == 18
    assert {
        load_and_validate_config(path).use_case.protocol_id
        for path in paths
    } == {"movielens_dlrm"}
