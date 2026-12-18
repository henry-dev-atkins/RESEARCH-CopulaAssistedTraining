"""Check bounded Transformer configs against their paper conditions."""

from pathlib import Path
import tomllib

import pytest


@pytest.mark.parametrize(
    ("bounded", "paper"),
    [
        ("reference_condition", "cat_ar0p01_lre_random_gradient_cpp"),
        ("native_reference_condition", "cat_ar0p01_lre_random_gradient_cpp"),
        ("baseline_cpp", "lr_0p01_baseline_cpp"),
        ("baseline_torch", "lr_0p01_baseline_torch"),
    ],
)
def test_bounded_data_settings_match_paper_except_subset(bounded: str, paper: str) -> None:
    """Only the declared deterministic subset differs in the data settings."""
    root = Path("configs")
    bounded_path = root / "test-suite/transformer_wikitext2" / bounded / "experiment.toml"
    paper_path = root / "paper-suite/transformer_wikitext2" / paper / "seed0/experiment.toml"
    bounded_data = tomllib.loads(bounded_path.read_text(encoding="utf-8"))["data"]
    paper_data = tomllib.loads(paper_path.read_text(encoding="utf-8"))["data"]
    assert bounded_data.pop("subset") == {
        "train_examples": 256,
        "val_examples": 32,
        "selection": "first_after_seeded_shuffle",
    }
    assert bounded_data == paper_data
