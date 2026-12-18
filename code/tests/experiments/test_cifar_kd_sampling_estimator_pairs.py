"""Check CIFAR estimator isolation without starting experiment workers."""

import ast
import json
import tomllib
from pathlib import Path

import pytest

from experiments.config import load_and_validate_config


ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "cifar10_kd": ("kd", "no_kd"),
    "cifar10_loss_sampling": ("uniform_sampler", "loss_prioritised_sampler"),
}


@pytest.mark.parametrize("family,prefixes", CASES.items())
def test_estimator_pairs_are_listed_and_match_except_estimator(family: str, prefixes: tuple[str, ...]) -> None:
    """Check each seed uses ordinary AdamW and retains the principal LRE row."""

    notebook = json.loads((ROOT / "notebooks/use_cases" / f"{family}.ipynb").read_text(encoding="utf-8"))
    assignments = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if node.targets[0].id in {"TOMLS", "EXECUTION_TOMLS"}:
                        assignments[node.targets[0].id] = ast.literal_eval(node.value)
    for prefix in prefixes:
        for seed in range(3):
            base = Path("configs/paper-suite") / family
            principal = base / f"{prefix}_cat_ar0p1_lre_random_gradient_cpp" / f"seed{seed}" / "experiment.toml"
            isolated = base / f"{prefix}_cat_ar0p1_lre_adamw_random_gradient_cpp" / f"seed{seed}" / "experiment.toml"
            zero = base / f"{prefix}_cat_ar0p1_zero_random_gradient_cpp" / f"seed{seed}" / "experiment.toml"
            for paths in assignments.values():
                assert all(path.as_posix() in paths for path in (principal, isolated, zero))
            configs = [tomllib.loads((ROOT / path).read_text(encoding="utf-8")) for path in (principal, isolated, zero)]
            load_and_validate_config(ROOT / isolated)
            assert configs[0]["optimizer"]["rule"] == "conditional_adam"
            assert configs[1]["optimizer"]["rule"] == configs[2]["optimizer"]["rule"] == "adamw"
            assert configs[1]["CAT"]["estimator"]["name"] == "lowrank_diagonal"
            assert configs[2]["CAT"]["estimator"]["name"] == "zero"
            for config in configs[1:]:
                config["experiment"].pop("name")
                config["CAT"].pop("estimator")
                config["CAT"].pop("distribution", None)
            assert configs[1] == configs[2]
