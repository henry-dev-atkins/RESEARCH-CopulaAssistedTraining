"""Check the declared CIFAR-10 ResNet learning-rate experiment routes."""

import ast
import json
import tomllib
from pathlib import Path

import pytest

from experiments.config import load_and_validate_config


ROOT = Path(__file__).resolve().parents[2]
RATES = {"0p001": 0.001, "0p01": 0.01, "0p1": 0.1, "1": 1.0}
ARMS = {
        "baseline_torch": None,
        "baseline_cpp": None,
        "cat_ar0p1_zero_random_gradient_cpp": ("zero", "gradient", "cpp_kernel", "resnet_natural_component"),
        "cat_ar0p1_lre_random_gradient_cpp": ("lowrank_diagonal", "gradient", "cpp_kernel", "resnet_natural_component"),
        "cat_ar0p1_lre_random_gradient_tensor": ("lowrank_diagonal", "gradient", "tensor", "resnet_natural_component"),
        "cat_ar0p1_lre_random_parameter_cpp": ("lowrank_diagonal", "parameter", "cpp_kernel", "residual_block"),
        }


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("seed", range(3))
def test_sweep_condition_matches_its_declared_route(rate: str, arm: str, seed: int) -> None:
    """Check each rate, seed, estimator, closure and selection surface."""

    relative = Path("configs/paper-suite/cifar10_resnet18") / f"lr_{rate}_{arm}" / f"seed{seed}" / "experiment.toml"
    config = tomllib.loads((ROOT / relative).read_text(encoding="utf-8"))
    notebook = json.loads((ROOT / "notebooks/use_cases/cifar10_resnet18.ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"] if "TOMLS = [" in "".join(cell["source"]))
    assignment = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "TOMLS" for target in node.targets))
    assert str(relative).replace("\\", "/") in ast.literal_eval(assignment.value)
    assert config["experiment"]["seed"] == seed
    assert config["optimizer"]["learning_rate"] == RATES[rate]
    cat = config["CAT"]
    if ARMS[arm] is None:
        assert cat["enabled"] is False
        assert config["control"]["kind"] == arm
    else:
        estimator, closure, compute, unit = ARMS[arm]
        assert cat["enabled"] is True
        assert cat["active_ratio"] == 0.1 and cat["warmup_steps"] == 32
        assert cat["estimator"]["name"] == estimator
        assert cat["closure"] == closure and cat["compute_level"] == compute
        assert cat["selector"] == {"name": "random_sparse_architectural", "unit": unit}
        if estimator == "lowrank_diagonal":
            assert cat["estimator"]["lowrank"]["r_max"] == 16


def test_residual_block_gradient_matches_parameter_closure() -> None:
    """Check the literal three-seed residual closure pair and its real parser."""
    base = Path("configs/paper-suite/cifar10_resnet18")
    notebook = json.loads((ROOT / "notebooks/use_cases/cifar10_resnet18.ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"] if "TOMLS = [" in "".join(cell["source"]))
    assignment = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "TOMLS" for target in node.targets))
    listed = ast.literal_eval(assignment.value)
    for seed in range(3):
        gradient_path = base / "cat_ar0p1_lre_random_residual_block_gradient_cpp" / f"seed{seed}" / "experiment.toml"
        parameter_path = base / "lr_0p1_cat_ar0p1_lre_random_parameter_cpp" / f"seed{seed}" / "experiment.toml"
        gradient = tomllib.loads((ROOT / gradient_path).read_text(encoding="utf-8"))
        parameter = tomllib.loads((ROOT / parameter_path).read_text(encoding="utf-8"))
        gradient_config = load_and_validate_config(ROOT / gradient_path)
        parameter_config = load_and_validate_config(ROOT / parameter_path)
        assert gradient_config.experiment.seed == parameter_config.experiment.seed == seed
        assert gradient["CAT"]["closure"] == "gradient"
        assert parameter["CAT"]["closure"] == "parameter"
        assert gradient["CAT"]["selector"] == {"name": "random_sparse_architectural", "unit": "residual_block"}
        assert gradient["CAT"]["active_ratio"] == 0.1
        assert gradient["CAT"]["warmup_steps"] == 32
        assert gradient["CAT"]["compute_level"] == "cpp_kernel"
        assert gradient["CAT"]["estimator"]["name"] == "lowrank_diagonal"
        assert gradient["CAT"]["estimator"]["lowrank"]["r_max"] == 16
        assert gradient["optimizer"]["learning_rate"] == 0.1
        assert listed.count(gradient_path.as_posix()) == 1
        del gradient["CAT"]["closure"], parameter["CAT"]["closure"]
        del gradient["experiment"]["name"], parameter["experiment"]["name"]
        assert gradient == parameter
