"""Check the loss-sampling dense controls without executing experiments."""

import ast
import json
import tomllib
from pathlib import Path

import pytest

from experiments.config import load_and_validate_config


ROOT = Path(__file__).resolve().parents[2]
BASE = Path("configs/paper-suite/cifar10_loss_sampling")
SAMPLERS = ("uniform_sampler", "loss_prioritised_sampler")


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("seed", range(3))
def test_dense_conditional_control_matches_sampler_and_cat_optimizer(sampler: str, seed: int) -> None:
    """Check a disabled control against its baseline and CAT optimiser."""

    def read(condition: str) -> dict:
        """Read one same-seed experiment as a TOML mapping."""

        path = ROOT / BASE / f"{sampler}_{condition}" / f"seed{seed}" / "experiment.toml"
        return tomllib.loads(path.read_text(encoding="utf-8"))

    target_path = BASE / f"{sampler}_dense_conditional_adam" / f"seed{seed}" / "experiment.toml"
    target = read("dense_conditional_adam")
    baseline = read("baseline_torch")
    principal = read("cat_ar0p1_lre_random_gradient_cpp")
    load_and_validate_config(ROOT / target_path)
    assert target["experiment"]["seed"] == seed
    assert target["experiment"]["name"] == f"cifar10_loss_sampling_{sampler}_dense_conditional_adam_seed{seed}"
    assert target["CAT"] == {"enabled": False}
    assert target["control"] == {"kind": "baseline_torch"}
    assert target["optimizer"] == principal["optimizer"]
    assert target["optimizer"]["rule"] == "conditional_adam"
    assert target["protocol"]["sampler"] == ("uniform" if sampler == "uniform_sampler" else "loss_prioritised")
    target["experiment"].pop("name")
    baseline["experiment"].pop("name")
    target.pop("optimizer")
    baseline.pop("optimizer")
    assert target == baseline


def test_notebook_lists_dense_controls_and_existing_conditions() -> None:
    """Check both literal inventories contain the complete current conditions."""

    path = ROOT / "notebooks/use_cases/cifar10_loss_sampling.ipynb"
    document = json.loads(path.read_text(encoding="utf-8"))
    lists: dict[str, list[str]] = {}
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if node.targets[0].id in {"TOMLS", "EXECUTION_TOMLS"}:
                        lists[node.targets[0].id] = ast.literal_eval(node.value)
    assert set(lists) == {"TOMLS", "EXECUTION_TOMLS"}
    expected = {path.relative_to(ROOT).as_posix() for path in (ROOT / BASE).glob("*/seed*/experiment.toml")}
    for paths in lists.values():
        assert len(paths) == len(set(paths))
        assert set(paths) == expected
        for sampler in SAMPLERS:
            for seed in range(3):
                path = BASE / f"{sampler}_dense_conditional_adam" / f"seed{seed}" / "experiment.toml"
                assert paths.count(path.as_posix()) == 1
