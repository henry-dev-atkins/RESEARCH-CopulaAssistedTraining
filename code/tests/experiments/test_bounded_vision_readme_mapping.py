"""Check the documented bounded vision caps against their TOMLs."""

import re
import tomllib
from pathlib import Path


def test_current_bounded_vision_caps_match_tomls() -> None:
    """Compare row-specific current caps and preserved historical declarations."""
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    rows = (
        ("C526", "10%/228", "linear_mnist/cat_ar0p1_zero_random_gradient_cpp", 33),
        ("C527", "10%/228", "linear_mnist/reference_condition", 33),
        ("C531", "10%/234", "mnist_convnet/reference_condition", 33),
        ("C530", "50%/240", "mnist_convnet/conv_out_channel_reference_condition", 33),
        ("C514", "10%/229", "fashion_linear/reference_condition", 64),
        ("C517", "10%/229", "fashion_mlp/reference_condition", 64),
        ("C511", "10%/235", "fashion_convnet/reference_condition", 64),
        ("C510", "50%/241", "fashion_convnet/conv_out_channel_reference_condition", 64),
        ("C534", "10%/235", "mnist_mlp/reference_condition", 33),
    )
    for key in {row[1] for row in rows}:
        entries = re.findall(rf"^\*\*`{re.escape(key)}`\*\*.*$", readme, re.MULTILINE)
        assert len(entries) == 1
        assert re.search(r"\bcap=32\b", entries[0])

    heading = "## Current bounded vision caps"
    assert readme.count(heading) == 1
    section = readme.split(heading, 1)[1].split("\n## ", 1)[0]
    for row, key, relative, expected_cap in rows:
        path = f"configs/test-suite/{relative}/experiment.toml"
        matches = re.findall(rf"^\| {row} \|.*$", section, re.MULTILINE)
        assert matches == [f"| {row} | `{key}` | `{path}` | {expected_cap} |"]
        with (root / path).open("rb") as file:
            config = tomllib.load(file)
        assert config["training"]["max_steps"] == expected_cap
