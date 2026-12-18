"""Check bounded MoE configs against their paper conditions."""

from pathlib import Path
import tomllib

import pytest

from experiments.config import load_and_validate_config


@pytest.mark.parametrize("bounded,paper", [
    ("reference_condition", "cat_ar0p5_lre_max_var_gradient_cpp"),
    ("native_reference_condition", "cat_ar0p5_lre_max_var_gradient_cpp"),
    ("baseline_cpp", "lr_0p01_baseline_cpp"),
    ("baseline_torch", "lr_0p01_baseline_torch"),
])
def test_bounded_data_matches_paper(bounded: str, paper: str) -> None:
    """Only the declared subset differs from the paper data table."""
    root = Path("configs")
    bounded_path = root / "test-suite/moe_wikitext2" / bounded / "experiment.toml"
    paper_path = root / "paper-suite/moe_wikitext2" / paper / "seed0/experiment.toml"
    bounded_raw = tomllib.loads(bounded_path.read_text(encoding="utf-8"))
    paper_raw = tomllib.loads(paper_path.read_text(encoding="utf-8"))
    bounded_data = bounded_raw["data"]
    assert bounded_data.pop("subset") == {
        "train_examples": 256, "val_examples": 32, "selection": "first_after_seeded_shuffle"
    }
    assert bounded_data == paper_raw["data"]
    assert bounded_raw["CAT"] == paper_raw["CAT"]
    assert bounded_raw["training"]["epochs"] == 99
    assert bounded_raw["training"]["max_steps"] == 201


@pytest.mark.parametrize("condition", ("sparse_cat", "baseline_cpp", "baseline_torch"))
def test_activity_inherits_bounded_horizon(condition: str) -> None:
    """Activity workers retain the full CAT warmup and matched data horizon."""
    path = Path(f"configs/test-suite/moe_wikitext2/activity_{condition}/experiment.toml")
    config = load_and_validate_config(path)
    assert config.data.subset.train_examples == 256
    assert config.data.num_workers == 0
    assert config.training.epochs == 99
    assert config.training.max_steps == 201
    if condition == "sparse_cat":
        assert config.cat.warmup_steps == 200
