"""Notebook-owned literal experiment inventory tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tomllib

import pytest


INVENTORY_LIST_NAMES = {
    "TOMLS",
    "PRODUCER_TOMLS",
    "DIAGNOSTIC_TOMLS",
    "GPU_ENV_TASKS",
    "NSYS_SOURCE_CONFIGS",
    "SECTION_13_9_TOMLS",
    "BOUNDED_TOMLS",
    "EXCLUDED_PRODUCTION_TOMLS",
    "SWEEP_TOMLS",
    "CLAIM_BEARING_ORDINARY_TOMLS",
    "SELECTED_LINEAR_ROW_TOMLS",
    "CLAIM_FLOP_VALIDATION_TOMLS",
    "CLAIM_NCU_FLOP_VALIDATION_TOMLS",
    "FLOP_VALIDATION_TOMLS",
    "NCU_FLOP_VALIDATION_TOMLS",
    "INSTRUMENTATION_VALIDATION_TOMLS",
    "NCU_FLOP_VALIDATION_POLICY_TOMLS",
}
EXPECTED_PROFILER_GPU_ENV_TASKS = [
    "GPU_env/env.toml",
    "GPU_env/build_kernels.toml",
    "GPU_env/ncu/qualify.toml",
    "GPU_env/nsys/qualify.toml",
]
EXPECTED_PROFILER_NCU_FLOP_VALIDATION_TOMLS = [
    "selected_linear_rows/selected_linear_rows/k1.toml",
]
EXPECTED_PROFILER_INSTRUMENTATION_VALIDATION_TOMLS = [
    "configs/validation/instrumentation/linear_mnist_unified_measurement.toml",
]
EXPECTED_PROFILER_NCU_FLOP_VALIDATION_POLICY_TOMLS = [
    "GPU_env/ncu/flop_validation.toml",
]
EXPECTED_SECTION_13_9_ORDINARY_TOMLS = [
    "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
    "configs/test-suite/linear_mnist/baseline_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml",
]
EXPECTED_SECTION_13_9_GRAPH_TOMLS = [
    "configs/diagnostics/graph_scaling/full_backward.toml",
    "configs/diagnostics/graph_scaling/mask_after_backward.toml",
    "configs/diagnostics/graph_scaling/graph_closed.toml",
]
EXPECTED_SECTION_13_9_SELECTED_LINEAR_FLOP_TOMLS = [
    "selected_linear_rows/selected_linear_rows/k1.toml",
    "selected_linear_rows/selected_linear_rows/k2.toml",
    "selected_linear_rows/selected_linear_rows/k4.toml",
    "selected_linear_rows/selected_linear_rows/k8.toml",
    "selected_linear_rows/selected_linear_rows/k16.toml",
    "selected_linear_rows/selected_linear_rows/k32.toml",
]
EXPECTED_SECTION_13_9_CLAIM_BEARING_TOMLS = [
    "configs/test-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
    "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml",
]
RETIRED_FLOP_SPLIT_ROOTS = (
    "selected_linear_rows/exact_unscale/",
    "selected_linear_rows/packing/",
    "selected_linear_rows/clipping/",
    "selected_linear_rows/decay/",
)
EXPECTED_USE_CASES = (
    "linear_mnist",
    "fashion_linear",
    "mnist_mlp",
    "fashion_mlp",
    "mnist_convnet",
    "fashion_convnet",
    "cifar10_resnet18",
    "transformer_wikitext2",
    "moe_wikitext2",
    "movielens_dlrm",
    "quantum_vqc",
    "synthetic_binary_vqc120",
    "federated_cifar10_resnet18",
    "bert_glue_full",
    "cifar10_kd",
    "cifar10_loss_sampling",
    "bert_glue_houlsby_peft",
    "synthetic_gradient_variance",
    "synthetic_gradient_quadratic",
    "synthetic_gradient_toeplitz",
    "graph_closed_16expert",
    "heldout_linear_mnist",
    "synthetic_heavy_tail_copula",
    "student_mnist49",
    "quantum_vqc_vine_252",
    "vine_d8_synthetic",
)
EXPECTED_NOTEBOOKS = {
    "notebooks/use_cases/mnist/linear.ipynb",
    *(f"notebooks/use_cases/{name}.ipynb" for name in EXPECTED_USE_CASES if name != "linear_mnist"),
    "notebooks/studies/temporal_fill.ipynb",
    "notebooks/diagnostics/minimal_end_to_end.ipynb",
    "notebooks/diagnostics/mask_after_backward.ipynb",
    "notebooks/diagnostics/profiler_qualification.ipynb",
}
EXPECTED_PRIMARY_QUALITY: dict[str, str | dict[str, str] | None] = {
    "linear_mnist": "validation_accuracy",
    "fashion_linear": "validation_accuracy",
    "mnist_mlp": "validation_accuracy",
    "fashion_mlp": "validation_accuracy",
    "mnist_convnet": "validation_accuracy",
    "fashion_convnet": "validation_accuracy",
    "cifar10_resnet18": "validation_accuracy",
    "transformer_wikitext2": "validation_perplexity",
    "moe_wikitext2": "validation_perplexity",
    "movielens_dlrm": "auc",
    "quantum_vqc": "validation_accuracy",
    "synthetic_binary_vqc120": "validation_accuracy",
    "federated_cifar10_resnet18": "validation_accuracy",
    "bert_glue_full": {
        "sst2": "validation_accuracy",
        "rte": "validation_accuracy",
        "mrpc": "mrpc_f1",
        "cola": "matthews_correlation",
    },
    "cifar10_kd": "validation_accuracy",
    "cifar10_loss_sampling": "validation_accuracy",
    "bert_glue_houlsby_peft": {
        "sst2": "validation_accuracy",
        "rte": "validation_accuracy",
        "mrpc": "mrpc_f1",
        "cola": "matthews_correlation",
    },
    "synthetic_gradient_variance": None,
    "synthetic_gradient_quadratic": None,
    "synthetic_gradient_toeplitz": None,
    "graph_closed_16expert": None,
    "heldout_linear_mnist": "r2_hold",
    "synthetic_heavy_tail_copula": None,
    "student_mnist49": "test_accuracy",
    "quantum_vqc_vine_252": "validation_accuracy",
    "vine_d8_synthetic": None,
}
VISION_FRONTIER_BASES = (
    "baseline_cpp",
    "baseline_torch",
    "cat_all_active_lre_random_gradient_cpp",
    "cat_ar0p1_lre_max_var_gradient_cpp",
    "cat_ar0p1_lre_min_var_gradient_cpp",
    "cat_ar0p1_lre_r16_random_gradient_cpp",
    "cat_ar0p1_lre_r32_random_gradient_cpp",
    "cat_ar0p1_lre_r4_random_gradient_cpp",
    "cat_ar0p1_lre_r8_random_gradient_cpp",
    "cat_ar0p1_lre_random_gradient_cpp",
    "cat_ar0p1_lre_random_gradient_cpp_kernel",
    "cat_ar0p1_lre_random_gradient_tensor",
    "cat_ar0p1_lre_random_sparse_architectural_gradient_cpp",
    "cat_ar0p1_zero_random_gradient_cpp",
    "cat_ar0p25_lre_random_gradient_cpp",
    "cat_ar0p25_zero_random_gradient_cpp",
    "cat_ar0p5_lre_random_gradient_cpp",
    "cat_ar0p5_zero_random_gradient_cpp",
    "cat_ar0p9_lre_random_gradient_cpp",
    "cat_ar0p9_zero_random_gradient_cpp",
)
VISION_LINEAR_EXTRA_BASES = (
    "cat_ar0p1_lre_random_gradient_dense",
)


def test_minimal_diagnostic_notebook_declares_required_linear_k_cases() -> None:
    notebook_path = Path("notebooks/diagnostics/minimal_end_to_end.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "LINEAR_K_VALUES = (1, 2, 4, 8, 16, 32)" in source
    assert "NCU_K = 8" in source
    assert "profile_flop_validation" in source
CONVNET_CLOSURE_BASES = (
    "cat_ar0p5_lre_random_parameter_cpp",
    "cat_ar0p5_lre_random_parameter_tensor",
)
LINEAR_MNIST_FRONTIER_BASES = VISION_FRONTIER_BASES
LINEAR_MNIST_HISTORY_BASES = (
    "cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense",
    "cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense",
    "cat_ar0p1_zero_cyclic_linear_row_none_dense",
)
RESNET_LR_BASES = tuple(
    f"lr_{lr}_{condition}"
    for lr in ("0p001", "0p01", "0p1", "1")
    for condition in (
        "baseline_cpp",
        "baseline_torch",
        "cat_ar0p1_lre_random_gradient_cpp",
        "cat_ar0p1_lre_random_gradient_tensor",
        "cat_ar0p1_lre_random_parameter_cpp",
        "cat_ar0p1_zero_random_gradient_cpp",
    )
)
GLUE_TASKS = ("cola", "mrpc", "rte", "sst2")
GLUE_FULL_BASES = tuple(
    f"{task}_{condition}"
    for task in GLUE_TASKS
    for condition in (
        "baseline_torch",
        "dense_conditional_adam",
        "cat_all_active_lre_random_gradient_tensor",
        "cat_ar0p1_lre_max_var_gradient_tensor",
        "cat_ar0p1_lre_random_gradient_tensor",
        "cat_ar0p1_zero_random_gradient_tensor",
    )
)
GLUE_PEFT_BASES = tuple(
    f"{task}_{condition}"
    for task in GLUE_TASKS
    for condition in (
        "baseline_torch",
        "cat_all_active_lre_random_gradient_tensor",
        "cat_ar0p1_lre_max_var_gradient_tensor",
        "cat_ar0p1_lre_min_var_gradient_tensor",
        "cat_ar0p1_lre_random_gradient_tensor",
        "cat_ar0p1_lre_random_sparse_architectural_gradient_tensor",
        "cat_ar0p1_zero_random_gradient_tensor",
        "cat_ar0p25_lre_random_gradient_tensor",
        "cat_ar0p25_zero_random_gradient_tensor",
        "cat_ar0p5_lre_random_gradient_tensor",
        "cat_ar0p5_zero_random_gradient_tensor",
    )
)
GENERATED_GRADIENT_BASES = (
    "all_active_lre",
    "full_exact_sgd",
    "historical_mean",
    "ideal_conditional",
    "lre_warmup1024_ar0p1_random",
    "lre_warmup1024_ar0p5_random",
    "lre_warmup128_ar0p1_random",
    "lre_warmup128_ar0p5_random",
    "lre_warmup256_ar0p1_max_var",
    "lre_warmup256_ar0p1_min_var",
    "lre_warmup256_ar0p1_random",
    "lre_warmup256_ar0p5_random",
    "lre_warmup32_ar0p1_random",
    "lre_warmup32_ar0p5_random",
    "lre_warmup512_ar0p1_random",
    "lre_warmup512_ar0p5_random",
    "lre_warmup64_ar0p1_random",
    "lre_warmup64_ar0p5_random",
    "zero",
)
EXPECTED_PAPER_SUITE_BASES = {
    "bert_glue_full": GLUE_FULL_BASES,
    "bert_glue_houlsby_peft": GLUE_PEFT_BASES,
    "cifar10_kd": (
        "kd_baseline_cpp",
        "kd_baseline_torch",
        "kd_dense_conditional_adam",
        "kd_cat_all_active_lre_random_gradient_cpp",
        "kd_cat_ar0p02_lre_random_gradient_cpp",
        "kd_cat_ar0p02_zero_random_gradient_cpp",
        "kd_cat_ar0p05_lre_random_gradient_cpp",
        "kd_cat_ar0p05_zero_random_gradient_cpp",
        "kd_cat_ar0p1_lre_random_gradient_cpp",
        "kd_cat_ar0p1_lre_adamw_random_gradient_cpp",
        "kd_cat_ar0p1_zero_random_gradient_cpp",
        "no_kd_baseline_cpp",
        "no_kd_baseline_torch",
        "no_kd_dense_conditional_adam",
        "no_kd_cat_all_active_lre_random_gradient_cpp",
        "no_kd_cat_ar0p02_lre_random_gradient_cpp",
        "no_kd_cat_ar0p02_zero_random_gradient_cpp",
        "no_kd_cat_ar0p05_lre_random_gradient_cpp",
        "no_kd_cat_ar0p05_zero_random_gradient_cpp",
        "no_kd_cat_ar0p1_lre_random_gradient_cpp",
        "no_kd_cat_ar0p1_lre_adamw_random_gradient_cpp",
        "no_kd_cat_ar0p1_zero_random_gradient_cpp",
        "teacher_prerequisite",
    ),
    "cifar10_loss_sampling": (
        "loss_prioritised_sampler_baseline_cpp",
        "loss_prioritised_sampler_baseline_torch",
        "loss_prioritised_sampler_cat_all_active_lre_random_gradient_cpp",
        "loss_prioritised_sampler_cat_ar0p1_lre_random_gradient_cpp",
        "loss_prioritised_sampler_cat_ar0p1_lre_adamw_random_gradient_cpp",
        "loss_prioritised_sampler_dense_conditional_adam",
        "loss_prioritised_sampler_cat_ar0p1_zero_random_gradient_cpp",
        "sampler_reference",
        "sampler_reference_baseline_cpp",
        "uniform_sampler_baseline_cpp",
        "uniform_sampler_baseline_torch",
        "uniform_sampler_cat_all_active_lre_random_gradient_cpp",
        "uniform_sampler_cat_ar0p1_lre_random_gradient_cpp",
        "uniform_sampler_cat_ar0p1_lre_adamw_random_gradient_cpp",
        "uniform_sampler_dense_conditional_adam",
        "uniform_sampler_cat_ar0p1_zero_random_gradient_cpp",
    ),
    "cifar10_resnet18": VISION_FRONTIER_BASES + RESNET_LR_BASES + (
        "cat_ar0p1_lre_random_residual_block_gradient_cpp",
    ),
    "fashion_convnet": VISION_FRONTIER_BASES + CONVNET_CLOSURE_BASES + (
        "cat_ar0p5_lre_random_natural_component_gradient_cpp",
    ),
    "fashion_linear": VISION_FRONTIER_BASES + VISION_LINEAR_EXTRA_BASES,
    "fashion_mlp": VISION_FRONTIER_BASES,
    "federated_cifar10_resnet18": (
        "baseline_torch",
        "cat_all_active_lre_random_none_dense",
        "cat_ar0p1_lre_random_none_dense",
        "cat_ar0p1_zero_random_none_dense",
        "cat_ar0p25_lre_random_none_dense",
        "cat_ar0p25_zero_random_none_dense",
        "cat_ar0p5_lre_random_none_dense",
        "cat_ar0p5_zero_random_none_dense",
    ),
    "linear_mnist": (
        LINEAR_MNIST_FRONTIER_BASES
        + VISION_LINEAR_EXTRA_BASES
        + LINEAR_MNIST_HISTORY_BASES
    ),
    "mnist_convnet": VISION_FRONTIER_BASES + CONVNET_CLOSURE_BASES + (
        "cat_ar0p5_lre_random_conv_out_channel_gradient_cpp",
    ),
    "mnist_mlp": VISION_FRONTIER_BASES,
    "moe_wikitext2": (
        "baseline_cpp",
        "baseline_torch",
        "cat_all_active_lre_random_gradient_cpp",
        "cat_ar0p25_lre_random_gradient_cpp",
        "cat_ar0p5_lre_max_var_gradient_cpp",
        "cat_ar0p5_lre_min_var_gradient_cpp",
        "cat_ar0p5_lre_r16_random_gradient_cpp",
        "cat_ar0p5_lre_r2_random_gradient_cpp",
        "cat_ar0p5_lre_r4_random_gradient_cpp",
        "cat_ar0p5_lre_r8_random_gradient_cpp",
        "cat_ar0p5_lre_random_gradient_cpp",
        "cat_ar0p5_lre_random_gradient_cpp_kernel",
        "cat_ar0p5_lre_random_attention_head_gradient_cpp_kernel",
        "cat_ar0p5_lre_random_parameter_cpp_kernel",
        "cat_ar0p5_lre_random_parameter_tensor",
        "cat_ar0p5_lre_random_gradient_tensor",
        "cat_ar0p5_lre_random_sparse_architectural_gradient_cpp",
        "cat_ar0p5_zero_random_gradient_cpp",
        "cat_ar0p75_lre_random_gradient_cpp",
        "cat_ar0p75_lre_random_parameter_cpp_kernel",
        "cat_ar0p75_lre_random_parameter_tensor",
        "dense_conditional_adam",
        "lr_0p0001_baseline_cpp",
        "lr_0p0001_baseline_torch",
        "lr_0p001_baseline_cpp",
        "lr_0p001_baseline_torch",
        "lr_0p001_cat_ar0p5_lre_random_gradient_cpp",
        "lr_0p001_cat_ar0p5_zero_random_gradient_cpp",
        "lr_0p01_baseline_cpp",
        "lr_0p01_baseline_torch",
        "lr_0p01_cat_ar0p5_lre_random_gradient_cpp",
        "lr_0p01_cat_ar0p5_zero_random_gradient_cpp",
        "lr_0p1_cat_ar0p5_lre_random_gradient_cpp",
        "lr_0p1_cat_ar0p5_zero_random_gradient_cpp",
    ),
    "movielens_dlrm": (
        "baseline_full_update",
        "cat_ar0p125_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p25_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p25_zero_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p5_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar1p0_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
    ),
    "quantum_vqc": (
        "baseline_full_parameter_shift",
        "cat_ar0p05_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p05_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar1p0_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
    ),
    "quantum_vqc_vine_252": (
        "baseline_full_parameter_shift",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_vqc_vine_window_gradient_dense",
        "cat_ar0p1_vine_copula_random_sparse_architectural_vqc_vine_window_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_vqc_vine_window_gradient_dense",
    ),
    "student_mnist49": (
        "baseline_full_exact",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_linear_row_gradient_cpp",
        "cat_ar0p1_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp",
        "cat_ar0p1_zero_random_sparse_architectural_linear_row_gradient_cpp",
        "cat_ar0p5_gaussian_lre_random_sparse_architectural_linear_row_gradient_cpp",
        "cat_ar0p5_student_t_copula_random_sparse_architectural_linear_row_gradient_cpp",
        "cat_ar0p5_zero_random_sparse_architectural_linear_row_gradient_cpp",
    ),
    "synthetic_binary_vqc120": (
        "cat_all_active_lre_random_sparse_architectural_gradient_dense",
        "cat_ar0p05_lre_random_sparse_architectural_gradient_dense",
        "cat_ar0p05_zero_random_sparse_architectural_gradient_dense",
        "cat_ar0p1_lre_random_sparse_architectural_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_gradient_dense",
        "full_parameter_shift",
    ),
    "synthetic_gradient_quadratic": GENERATED_GRADIENT_BASES,
    "synthetic_gradient_toeplitz": GENERATED_GRADIENT_BASES,
    "synthetic_gradient_variance": GENERATED_GRADIENT_BASES,
    "synthetic_heavy_tail_copula": (
        "baseline_full_exact",
        "cat_ar0p5_gaussian_lre_random_flat_parameter_none_dense",
        "cat_ar0p5_student_t_copula_random_flat_parameter_none_dense",
        "cat_ar0p5_zero_random_flat_parameter_none_dense",
    ),
    "transformer_wikitext2": (
        "baseline_cpp",
        "baseline_torch",
        "cat_all_active_lre_random_gradient_cpp",
        "cat_ar0p01_lre_random_gradient_cpp",
        "cat_ar0p05_lre_random_gradient_cpp",
        "cat_ar0p1_lre_max_var_gradient_cpp",
        "cat_ar0p1_lre_min_var_gradient_cpp",
        "cat_ar0p1_lre_r16_random_gradient_cpp",
        "cat_ar0p1_lre_r2_random_gradient_cpp",
        "cat_ar0p1_lre_r4_random_gradient_cpp",
        "cat_ar0p1_lre_r8_random_gradient_cpp",
        "cat_ar0p1_lre_random_gradient_cpp",
        "cat_ar0p1_lre_random_gradient_cpp_kernel",
        "cat_ar0p1_lre_random_gradient_attention_head_cpp_kernel",
        "cat_ar0p1_lre_random_gradient_attention_head_tensor",
        "cat_ar0p1_lre_random_gradient_dense",
        "cat_ar0p1_lre_random_parameter_ffn_block_cpp_kernel",
        "cat_ar0p1_lre_random_parameter_ffn_block_tensor",
        "cat_ar0p1_lre_random_gradient_tensor",
        "cat_ar0p1_lre_random_sparse_architectural_gradient_cpp",
        "cat_ar0p1_zero_random_gradient_cpp",
        "cat_ar0p25_lre_random_gradient_cpp",
        "dense_conditional_adam",
        "lr_0p0001_baseline_cpp",
        "lr_0p0001_baseline_torch",
        "lr_0p001_baseline_cpp",
        "lr_0p001_baseline_torch",
        "lr_0p001_cat_ar0p01_lre_random_gradient_cpp",
        "lr_0p001_cat_ar0p01_zero_random_gradient_cpp",
        "lr_0p01_baseline_cpp",
        "lr_0p01_baseline_torch",
        "lr_0p01_cat_ar0p01_lre_random_gradient_cpp",
        "lr_0p01_cat_ar0p01_zero_random_gradient_cpp",
        "lr_0p1_cat_ar0p01_lre_random_gradient_cpp",
        "lr_0p1_cat_ar0p01_zero_random_gradient_cpp",
    ),
    "vine_d8_synthetic": (
        "baseline_full_exact",
        "cat_ac2_gaussian_lre_random_sparse_architectural_vine_d8_window_none_dense",
        "cat_ac2_vine_copula_random_sparse_architectural_vine_d8_window_none_dense",
        "cat_ac2_zero_random_sparse_architectural_vine_d8_window_none_dense",
        "cat_ac4_gaussian_lre_random_sparse_architectural_vine_d8_window_none_dense",
        "cat_ac4_vine_copula_random_sparse_architectural_vine_d8_window_none_dense",
        "cat_ac4_zero_random_sparse_architectural_vine_d8_window_none_dense",
    ),
}
HELDOUT_EPOCHS = ("001", "002", "005", "009", "010")
HELDOUT_ESTIMATORS = ("history_svd_ridge", "lowrank_diagonal", "zero")


def _code(notebook: Path) -> str:
    document = json.loads(notebook.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in document["cells"]
        if cell.get("cell_type") == "code"
    )


def literal_list_assignments(notebook: Path) -> dict[str, list[str]]:
    """Extract all named literal string-list assignments from code cells."""

    result: dict[str, list[str]] = {}
    tree = ast.parse(_code(notebook))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in INVENTORY_LIST_NAMES:
            continue
        if not isinstance(node.value, ast.List):
            continue
        value = ast.literal_eval(node.value)
        assert isinstance(value, list) and all(isinstance(item, str) for item in value)
        assert target.id not in result, f"duplicate {target.id} assignment in {notebook}"
        result[target.id] = value
    return result


def literal_list(notebook: Path, name: str) -> list[str]:
    assignments = literal_list_assignments(notebook)
    assert name in assignments, f"missing literal {name} assignment in {notebook}"
    return assignments[name]


def literal_assignment(notebook: Path, name: str) -> object:
    """Extract one literal assignment from notebook code."""

    tree = ast.parse(_code(notebook))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            value = node.value
        else:
            continue
        if value is None:
            continue
        if isinstance(target, ast.Name) and target.id == name:
            return ast.literal_eval(value)
    raise AssertionError(f"missing literal {name} assignment in {notebook}")


def figure_request_ids(notebook: Path) -> list[str]:
    """Return literal figure IDs requested by one notebook."""

    ids: list[str] = []
    tree = ast.parse(_code(notebook))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "FigureRequest":
            continue
        for keyword in node.keywords:
            if keyword.arg != "figure_id":
                continue
            value = ast.literal_eval(keyword.value)
            assert isinstance(value, str)
            ids.append(value)
    return ids


def assert_completed_ordinary_result(repository_root: Path, relative_path: str) -> None:
    """Check that a source result path names a completed ordinary result root."""

    root = repository_root / relative_path
    assert root.is_dir(), relative_path
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    assert status["trajectory_kind"] == "ordinary_training"
    assert status["state"] == "completed"
    assert status["artifacts_complete"] is True


def sorted_toml_paths(repository_root: Path, relative_root: str) -> list[str]:
    return sorted(
        path.relative_to(repository_root).as_posix()
        for path in (repository_root / relative_root).rglob("*.toml")
    )


def closed_graph_scaling_paths(repository_root: Path) -> list[str]:
    """Return the closed Section 6 graph-scaling notebook inventory."""

    root = "configs/diagnostics/graph_scaling"
    paths = [f"{root}/full_backward.toml"] + [
        f"{root}/graph_closed_16expert/{algorithm}/{fraction}/seed{seed}.toml"
        for algorithm in ("graph_closed", "mask_after_backward")
        for fraction in ("active_1", "active_1of16", "active_1of2", "active_1of4", "active_1of8")
        for seed in (0, 1, 2)
    ]
    assert all((repository_root / path).is_file() for path in paths)
    return paths


def ordinary_seed_paths(family: str, condition: str) -> list[str]:
    """Return the three required seed paths for one ordinary condition."""

    return [
        f"configs/paper-suite/{family}/{condition}/seed{seed}/experiment.toml"
        for seed in (0, 1, 2)
    ]


def expected_paper_suite_paths_by_family() -> dict[str, list[str]]:
    """Expand literal section 6 bases into the expected paper-suite paths."""

    return {
        family: sorted(
            path
            for condition in conditions
            for path in ordinary_seed_paths(family, condition)
        )
        for family, conditions in EXPECTED_PAPER_SUITE_BASES.items()
    }


def expected_heldout_diagnostic_paths() -> list[str]:
    """Return the literal held-out consumer paths from section 6.11."""

    return sorted(
        f"configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense/"
        f"epoch_{epoch}/{estimator}/seed{seed}/experiment.toml"
        for epoch in HELDOUT_EPOCHS
        for estimator in HELDOUT_ESTIMATORS
        for seed in (0, 1, 2)
    )


def expected_full_paper_suite_paths() -> set[str]:
    """Return every literal paper-suite TOML path owned by section 6."""

    paths = {
        path
        for family_paths in expected_paper_suite_paths_by_family().values()
        for path in family_paths
    }
    paths.update(ordinary_seed_paths("linear_mnist", "heldout_producer"))
    paths.update(expected_heldout_diagnostic_paths())
    return paths


def heldout_linear_mnist_paths(repository_root: Path) -> list[str]:
    """Return the heldout producer and diagnostic paths named by its notebook."""

    del repository_root
    return sorted(
        ordinary_seed_paths("linear_mnist", "heldout_producer")
        + expected_heldout_diagnostic_paths()
    )


def temporal_fill_paths() -> list[str]:
    return [
        f"configs/diagnostics/temporal_fill/linear_mnist/{fill}/seed{seed}/experiment.toml"
        for fill in (
            "zero",
            "lowrank_diagonal",
            "last_exact",
            "cumulative_mean",
            "ema",
            "max_lookback_mean",
        )
        for seed in (0, 1, 2)
    ]


def test_linear_mnist_sweep_inventory_is_literal_and_complete(repository_root: Path) -> None:
    """The notebook owns every independent sweep and control config."""

    root = "configs/diagnostics/hyperparameter_sweeps/linear_mnist"
    axes = {
        "learning_rate": ("lr_0p01", "lr_0p1", "lr_1p0", "lr_10p0"),
        "rank": ("r2", "r4", "r8", "r16", "r32"),
        "warmup": ("warmup2", "warmup8", "warmup32", "warmup128"),
        "active_ratio": ("ar0p01", "ar0p05", "ar0p10", "ar0p25", "ar0p50"),
    }
    expected = {
        f"{root}/{axis}/{value}/seed{seed}/experiment.toml"
        for axis, values in axes.items() for value in values for seed in range(3)
    }
    expected.update(
        f"{root}/{control}/seed{seed}/experiment.toml"
        for control in ("baseline_torch", "cat_all_active_lre") for seed in range(3)
    )
    expected.update(
        f"{root}/max_var/active_ratio/{ratio}/seed{seed}/experiment.toml"
        for ratio in ("ar0p01", "ar0p05", "ar0p10") for seed in range(3)
    )
    expected.update(
        f"{root}/max_var/rank/r{rank}/seed{seed}/experiment.toml"
        for rank in (2, 4, 8, 16, 32) for seed in range(3)
    )
    paths = literal_list(repository_root / "notebooks/use_cases/mnist/linear.ipynb", "SWEEP_TOMLS")
    assert len(paths) == len(expected) == 84
    assert set(paths) == expected
    assert all((repository_root / path).is_file() for path in paths)


def test_fashion_convnet_natural_and_channel_paths_are_unique(repository_root: Path) -> None:
    """The notebook lists each natural and channel closure path once."""

    paths = literal_list(repository_root / "notebooks/use_cases/fashion_convnet.ipynb", "TOMLS")
    for condition in (
                     "cat_ar0p5_lre_random_natural_component_gradient_cpp",
                     "cat_ar0p5_lre_random_gradient_cpp",
                     "cat_ar0p5_lre_random_parameter_cpp",
                     "cat_ar0p5_lre_random_parameter_tensor",
                     ):
        for path in ordinary_seed_paths("fashion_convnet", condition):
            assert paths.count(path) == 1
    assert len(paths) == 69


def test_expected_notebook_inventory_is_present(repository_root: Path) -> None:
    notebooks = {
        path.relative_to(repository_root).as_posix()
        for path in (repository_root / "notebooks").rglob("*.ipynb")
    }
    assert notebooks == EXPECTED_NOTEBOOKS


def test_notebooks_name_literal_existing_inventory_paths(repository_root: Path) -> None:
    notebooks = sorted((repository_root / "notebooks").rglob("*.ipynb"))
    assert notebooks
    for notebook in notebooks:
        assignments = literal_list_assignments(notebook)
        assert assignments, f"no literal inventory list in {notebook}"
        for name, paths in assignments.items():
            assert len(paths) == len(set(paths)), f"duplicate path in {notebook}:{name}"
            for path in paths:
                assert (repository_root / path).is_file(), f"{notebook}: {path}"


@pytest.mark.parametrize(
    ("family", "required"),
    [
        ("cifar10_kd", {
            "kd_cat_ar0p1_lre_adamw_random_gradient_cpp",
            "no_kd_cat_ar0p1_lre_adamw_random_gradient_cpp",
        }),
        ("cifar10_loss_sampling", {
            "uniform_sampler_cat_ar0p1_lre_adamw_random_gradient_cpp",
            "loss_prioritised_sampler_cat_ar0p1_lre_adamw_random_gradient_cpp",
            "uniform_sampler_dense_conditional_adam",
            "loss_prioritised_sampler_dense_conditional_adam",
        }),
    ],
)
def test_cifar_required_control_bases_are_declared(family: str, required: set[str]) -> None:
    """The literal CIFAR inventory declares each required control family."""

    missing = required - set(EXPECTED_PAPER_SUITE_BASES[family])
    assert not missing, f"{family} missing required control bases: {sorted(missing)}"


def test_cifar_full_inventories_and_control_roles(repository_root: Path) -> None:
    """Both CIFAR inventories contain the independently declared controls and seeds."""

    kd_conditions = (
        "kd_baseline_cpp", "kd_baseline_torch", "kd_dense_conditional_adam",
        "kd_cat_all_active_lre_random_gradient_cpp", "kd_cat_ar0p02_lre_random_gradient_cpp",
        "kd_cat_ar0p02_zero_random_gradient_cpp", "kd_cat_ar0p05_lre_random_gradient_cpp",
        "kd_cat_ar0p05_zero_random_gradient_cpp", "kd_cat_ar0p1_lre_random_gradient_cpp",
        "kd_cat_ar0p1_lre_adamw_random_gradient_cpp", "kd_cat_ar0p1_zero_random_gradient_cpp",
        "no_kd_baseline_cpp", "no_kd_baseline_torch", "no_kd_dense_conditional_adam",
        "no_kd_cat_all_active_lre_random_gradient_cpp", "no_kd_cat_ar0p02_lre_random_gradient_cpp",
        "no_kd_cat_ar0p02_zero_random_gradient_cpp", "no_kd_cat_ar0p05_lre_random_gradient_cpp",
        "no_kd_cat_ar0p05_zero_random_gradient_cpp", "no_kd_cat_ar0p1_lre_random_gradient_cpp",
        "no_kd_cat_ar0p1_lre_adamw_random_gradient_cpp", "no_kd_cat_ar0p1_zero_random_gradient_cpp",
        "teacher_prerequisite",
    )
    sampling_conditions = (
        "sampler_reference", "sampler_reference_baseline_cpp",
        *(f"{sampler}_sampler_{condition}" for sampler in ("uniform", "loss_prioritised")
          for condition in ("baseline_cpp", "baseline_torch", "dense_conditional_adam",
                            "cat_all_active_lre_random_gradient_cpp", "cat_ar0p1_lre_random_gradient_cpp",
                            "cat_ar0p1_lre_adamw_random_gradient_cpp", "cat_ar0p1_zero_random_gradient_cpp")),
    )
    for family, conditions in (("cifar10_kd", kd_conditions), ("cifar10_loss_sampling", sampling_conditions)):
        expected = sorted(path for condition in conditions for path in ordinary_seed_paths(family, condition))
        notebook = repository_root / "notebooks" / "use_cases" / f"{family}.ipynb"
        inventory = literal_list(notebook, "TOMLS")
        execution = literal_assignment(notebook, "EXECUTION_TOMLS")
        assert isinstance(execution, list) and all(isinstance(path, str) for path in execution)
        assert sorted(inventory) == expected
        assert sorted(execution) == expected
        assert all((repository_root / path).is_file() for path in expected)
        if family == "cifar10_kd":
            teachers = [index for index, path in enumerate(execution) if "/teacher_prerequisite/" in path]
            consumers = [index for index, path in enumerate(execution) if "/kd_" in path]
            assert teachers == [0, 1, 2]
            assert max(teachers) < min(consumers)
        for condition in conditions:
            if "lre_adamw_random_gradient_cpp" not in condition and "sampler_dense_conditional_adam" not in condition:
                continue
            for path in ordinary_seed_paths(family, condition):
                with (repository_root / path).open("rb") as handle:
                    config = tomllib.load(handle)
                if "lre_adamw" in condition:
                    assert config["optimizer"]["rule"] == "adamw"
                    assert config["CAT"]["estimator"]["name"] == "lowrank_diagonal"
                    assert config["CAT"]["active_ratio"] == 0.1
                else:
                    assert config["optimizer"]["rule"] == "conditional_adam"
                    assert not config["CAT"]["enabled"]


def test_inventory_comparison_accepts_order_and_rejects_missing_or_duplicate(
    repository_root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inventory membership ignores order and retains multiplicity."""

    paths = ["one.toml", "two.toml", "three.toml"]
    monkeypatch.setitem(globals(), "EXPECTED_USE_CASES", ("cifar10_kd",))
    monkeypatch.setitem(globals(), "expected_paper_suite_paths_by_family", lambda: {"cifar10_kd": paths})
    monkeypatch.setitem(globals(), "literal_list", lambda notebook, name: list(reversed(paths)))
    test_use_case_notebooks_match_paper_tree(repository_root)
    for invalid in (paths[:-1], paths + paths[:1]):
        monkeypatch.setitem(globals(), "literal_list", lambda notebook, name: invalid)
        with pytest.raises(AssertionError):
            test_use_case_notebooks_match_paper_tree(repository_root)


def test_paper_suite_tomls_match_literal_section_6_inventory(repository_root: Path) -> None:
    """The committed paper suite must match the literal section 6 inventory."""

    actual = {
        path.relative_to(repository_root).as_posix()
        for path in (repository_root / "configs/paper-suite").rglob("*.toml")
    }

    assert actual == expected_full_paper_suite_paths()


def test_mnist_convnet_production_exclusion_is_explicit(repository_root: Path) -> None:
    """Keep the known-invalid LRE condition in paper inventory but out of production v0."""

    notebook = repository_root / "notebooks/use_cases/mnist_convnet.ipynb"
    excluded = literal_list(notebook, "EXCLUDED_PRODUCTION_TOMLS")
    expected = ordinary_seed_paths(
        "mnist_convnet", "cat_ar0p1_lre_r16_random_gradient_cpp"
    )

    assert excluded == expected
    assert all((repository_root / path).is_file() for path in excluded)
    code = _code(notebook)
    assert "production_tomls = [path for path in TOMLS if path not in EXCLUDED_PRODUCTION_TOMLS]" in code


def test_use_case_notebooks_match_paper_tree(repository_root: Path) -> None:
    notebook_to_paper_family = {}
    paper_backed = tuple(
        notebook_to_paper_family.get(name, name)
        for name in EXPECTED_USE_CASES
        if name not in {"graph_closed_16expert", "heldout_linear_mnist"}
    )
    paper = {
        family: paths
        for family, paths in expected_paper_suite_paths_by_family().items()
        if family in paper_backed
    }
    assert sorted(paper) == sorted(paper_backed)

    for family in EXPECTED_USE_CASES:
        notebook = (
            repository_root / "notebooks/use_cases/mnist/linear.ipynb"
            if family == "linear_mnist"
            else repository_root / "notebooks" / "use_cases" / f"{family}.ipynb"
        )
        if family == "graph_closed_16expert":
            assert literal_list(notebook, "TOMLS") == closed_graph_scaling_paths(repository_root)
            continue
        if family == "heldout_linear_mnist":
            listed = [
                path
                for name in ("PRODUCER_TOMLS", "DIAGNOSTIC_TOMLS")
                for path in literal_list(notebook, name)
                if path.startswith("configs/paper-suite/")
            ]
            assert sorted(listed) == heldout_linear_mnist_paths(repository_root)
            continue
        paper_family = notebook_to_paper_family.get(family, family)
        assert sorted(literal_list(notebook, "TOMLS")) == sorted(paper[paper_family])


def test_graph_closed_16expert_notebook_matches_graph_scaling_inventory(
    repository_root: Path,
) -> None:
    """The graph use-case notebook lists the closed graph-scaling inventory."""

    notebook = repository_root / "notebooks/use_cases/graph_closed_16expert.ipynb"

    assert literal_list(notebook, "TOMLS") == closed_graph_scaling_paths(repository_root)


def test_mask_after_backward_notebook_matches_graph_scaling_inventory(
    repository_root: Path,
) -> None:
    """The mask diagnostic notebook lists the closed graph-scaling inventory."""

    notebook = repository_root / "notebooks/diagnostics/mask_after_backward.ipynb"

    assert literal_list(notebook, "TOMLS") == closed_graph_scaling_paths(repository_root)


def test_use_case_notebooks_declare_primary_quality_metrics(repository_root: Path) -> None:
    assert set(EXPECTED_PRIMARY_QUALITY) == set(EXPECTED_USE_CASES)
    for family, expected in EXPECTED_PRIMARY_QUALITY.items():
        notebook = (
            repository_root / "notebooks/use_cases/mnist/linear.ipynb"
            if family == "linear_mnist"
            else repository_root / "notebooks" / "use_cases" / f"{family}.ipynb"
        )
        if isinstance(expected, dict):
            assert literal_assignment(notebook, "PRIMARY_QUALITY_METRIC_BY_TASK") == expected
            continue
        assert literal_assignment(notebook, "PRIMARY_QUALITY_METRIC") == expected


def test_study_and_diagnostic_notebooks_match_closed_inventories(
    repository_root: Path,
) -> None:
    expected = {
        "notebooks/studies/temporal_fill.ipynb": temporal_fill_paths(),
        "notebooks/diagnostics/mask_after_backward.ipynb": closed_graph_scaling_paths(
            repository_root
        ),
    }
    for notebook, paths in expected.items():
        assert literal_list(repository_root / notebook, "TOMLS") == paths

    profiler = repository_root / "notebooks" / "diagnostics" / "profiler_qualification.ipynb"
    assert literal_list(profiler, "NSYS_SOURCE_CONFIGS") == [
        "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"
    ]


def test_notebooks_do_not_discover_experiment_inventory(repository_root: Path) -> None:
    banned = ("suite_index", ".rglob(", ".glob(", ".iterdir(")
    for notebook in (repository_root / "notebooks").rglob("*.ipynb"):
        source = _code(notebook)
        hits = [token for token in banned if token in source]
        assert not hits, (notebook, hits)


def test_notebooks_do_not_use_non_spec_comparison_labels(repository_root: Path) -> None:
    for notebook in (repository_root / "notebooks").rglob("*.ipynb"):
        assert "test_paper_scale" not in _code(notebook), notebook
