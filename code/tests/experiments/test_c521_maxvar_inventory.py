"""CPU checks for the C521 linear MNIST max-variance route."""

import ast
import json
from pathlib import Path

import pytest

from experiments.config import load_and_validate_config
from experiments.workloads import vision_config_steps_per_epoch, vision_planned_steps


ROOT = Path(__file__).resolve().parents[2]
BOUNDED = "configs/test-suite/history_linear_mnist/reference_condition/experiment.toml"
PAPER = [
        f"configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed{seed}/experiment.toml"
        for seed in range(3)
        ]
NOTEBOOK = ROOT / "notebooks/use_cases/mnist/linear.ipynb"


def _check_route(config: object, seed: int) -> None:
    """Check the common scientific settings for each parsed real route."""
    assert config.experiment.seed == seed
    assert config.experiment.device == "cuda"
    assert config.use_case.protocol_id == "mnist_linear"
    assert config.data.dataset == "MNIST"
    assert config.data.subset is None
    assert config.data.batch_size == 256
    assert config.cat.enabled
    assert config.cat.active_ratio == 0.1
    assert config.cat.warmup_steps == 32
    assert config.cat.closure == "gradient"
    assert config.cat.compute_level == "cpp_kernel"
    assert config.cat.selector == {"name": "max_var", "unit": "linear_row"}
    assert config.cat.distribution["name"] == "gaussian_mvn"
    assert config.cat.estimator["name"] == "lowrank_diagonal"
    assert config.cat.estimator["lowrank"]["r_max"] == 16
    assert config.optimizer.rule == "momentum"
    assert config.optimizer.learning_rate == 1.0
    assert config.optimizer.momentum == 0.9


def test_c521_bounded_route_reaches_post_warmup() -> None:
    """The bounded real config reaches max-variance selection in its first epoch."""
    config = load_and_validate_config(ROOT / BOUNDED)
    _check_route(config, 0)
    assert "lowrank" in config.experiment.name
    assert config.training.max_steps == 33
    assert config.training.validation_max_batches == 2
    steps = vision_config_steps_per_epoch(config)
    assert steps == 235
    assert vision_planned_steps(config, steps) == 33
    assert config.cat.warmup_steps < 33 <= steps


@pytest.mark.parametrize("seed", range(3))
def test_c521_paper_seed_config(seed: int) -> None:
    """Each paper seed explicitly carries the full max-variance condition."""
    path = ROOT / PAPER[seed]
    assert path.is_file()
    config = load_and_validate_config(path)
    _check_route(config, seed)
    assert config.experiment.name == f"mnist_linear_cat_ar0p1_lre_max_var_gradient_cpp_seed{seed}"
    assert config.training.epochs == 10
    assert config.training.max_steps == 0
    assert config.training.validation_max_batches == 0
    assert vision_config_steps_per_epoch(config) == 235


def test_c521_notebook_lists_and_execution() -> None:
    """Literal inventories route each path through its own displayed result."""
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [ast.parse("".join(cell["source"])) for cell in document["cells"] if cell["cell_type"] == "code"]
    assignments = {}
    for tree in cells:
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"TOMLS", "EXECUTION_TOMLS", "SECTION_13_9_TOMLS", "C521_TOMLS"}:
                    assert name not in assignments
                    assignments[name] = ast.literal_eval(node.value)
    for name in ("TOMLS", "EXECUTION_TOMLS"):
        for path in PAPER:
            assert assignments[name].count(path) == 1
        for seed in range(3):
            assert assignments[name].count(
                f"configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed{seed}/experiment.toml"
            ) == 1
    assert assignments["C521_TOMLS"] == [BOUNDED]
    assert BOUNDED not in assignments["SECTION_13_9_TOMLS"]
    assert assignments["SECTION_13_9_TOMLS"] == [
        "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        "configs/test-suite/linear_mnist/baseline_cpp/experiment.toml",
        "configs/test-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/experiment.toml",
        "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
        "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml",
    ]
    for name in ("EXECUTION_TOMLS", "C521_TOMLS"):
        loops = [node for tree in cells for node in ast.walk(tree) if isinstance(node, ast.For)
                 and isinstance(node.iter, ast.Name) and node.iter.id == name]
        assert len(loops) == 1
        calls = [node for node in ast.walk(loops[0]) if isinstance(node, ast.Call)]
        for function in ("run_experiment", "load_ordinary_status", "display"):
            assert sum(isinstance(call.func, ast.Name) and call.func.id == function for call in calls) == 1
        assert any(isinstance(node, ast.Raise) for node in ast.walk(loops[0]))
        displays = [call for call in calls if isinstance(call.func, ast.Name) and call.func.id == "display"]
        assert isinstance(displays[0].args[0], ast.Dict)
        assert {"status", "summary"} <= {key.value for key in displays[0].args[0].keys
                                         if isinstance(key, ast.Constant)}


def test_c521_expected_paper_inventory_contains_all_seeds() -> None:
    """The shared literal inventory requires all three C521 paper files."""
    path = ROOT / "tests/integration/test_notebook_inventory.py"
    namespace = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    expected = namespace["expected_full_paper_suite_paths"]()
    assert set(PAPER) <= expected
