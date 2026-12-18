"""Check bounded vision notebook routes without executing notebook cells."""

import ast
import copy
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PAPER_SEQUENCES = {
    ("mnist/linear", "TOMLS"): [
        "configs/paper-suite/linear_mnist/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_cyclic_linear_row_none_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_cyclic_linear_row_none_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_cyclic_linear_row_none_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
    ],
    ("mnist/linear", "EXECUTION_TOMLS"): [
        "configs/paper-suite/linear_mnist/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_cyclic_linear_row_none_dense/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_cyclic_linear_row_none_dense/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_cyclic_linear_row_none_dense/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
        "configs/paper-suite/linear_mnist/heldout_producer/seed0/experiment.toml",
        "configs/paper-suite/linear_mnist/heldout_producer/seed1/experiment.toml",
        "configs/paper-suite/linear_mnist/heldout_producer/seed2/experiment.toml",
    ],
    ("mnist_convnet", "TOMLS"): [
        "configs/paper-suite/mnist_convnet/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_conv_out_channel_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_conv_out_channel_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_conv_out_channel_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_tensor/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_tensor/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_parameter_tensor/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/mnist_convnet/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
    ],
    ("fashion_linear", "TOMLS"): [
        "configs/paper-suite/fashion_linear/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_dense/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_dense/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_dense/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
    ],
    ("fashion_linear", "EXECUTION_TOMLS"): [
        "configs/paper-suite/fashion_linear/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_dense/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_dense/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_dense/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/fashion_linear/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
    ],
    ("fashion_mlp", "TOMLS"): [
        "configs/paper-suite/fashion_mlp/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_mlp/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
    ],
    ("fashion_convnet", "TOMLS"): [
        "configs/paper-suite/fashion_convnet/baseline_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/baseline_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/baseline_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/baseline_torch/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/baseline_torch/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/baseline_torch/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_all_active_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_all_active_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_all_active_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_max_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_min_var_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_min_var_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_min_var_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r16_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r16_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r16_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r32_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r32_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r32_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r4_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r4_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r4_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r8_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r8_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_r8_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_cpp_kernel/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_cpp_kernel/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_cpp_kernel/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_tensor/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_tensor/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_gradient_tensor/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p1_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p25_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p25_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p25_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p25_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p25_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p25_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_natural_component_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_natural_component_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_natural_component_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_parameter_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_parameter_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_parameter_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_parameter_tensor/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_parameter_tensor/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_lre_random_parameter_tensor/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p5_zero_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p9_lre_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p9_lre_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p9_lre_random_gradient_cpp/seed2/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p9_zero_random_gradient_cpp/seed0/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p9_zero_random_gradient_cpp/seed1/experiment.toml",
        "configs/paper-suite/fashion_convnet/cat_ar0p9_zero_random_gradient_cpp/seed2/experiment.toml",
    ],
}

CASES = [
    ("mnist/linear", ["linear_mnist/reference_condition/experiment.toml"], 72),
    ("mnist_convnet", ["mnist_convnet/conv_out_channel_reference_condition/experiment.toml",
                       "mnist_convnet/reference_condition/experiment.toml"], 69),
    ("fashion_linear", ["fashion_linear/baseline_cpp/experiment.toml",
                        "fashion_linear/baseline_torch/experiment.toml",
                        "fashion_linear/reference_condition/experiment.toml"], 63),
    ("fashion_mlp", ["fashion_mlp/reference_condition/experiment.toml"], 60),
    ("fashion_convnet", ["fashion_convnet/baseline_cpp/experiment.toml",
                         "fashion_convnet/baseline_torch/experiment.toml",
                         "fashion_convnet/conv_out_channel_reference_condition/experiment.toml",
                         "fashion_convnet/reference_condition/experiment.toml"], 69),
]


def _code(document: dict) -> ast.Module:
    """Parse code cells from one notebook document without executing them."""
    source = "\n".join("".join(cell["source"]) for cell in document["cells"]
                       if cell["cell_type"] == "code")
    return ast.parse(source)


def _literal_list(tree: ast.Module, name: str) -> list[str]:
    """Return one named literal list, rejecting missing or repeated assignments."""
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == name]
    assert len(assignments) == 1, f"expected one {name} assignment"
    value = ast.literal_eval(assignments[0].value)
    assert isinstance(value, list) and all(isinstance(path, str) for path in value)
    return value


def _check_paths(tree: ast.Module, expected: list[str]) -> None:
    """Require the exact bounded paths and exclude them from other literal lists."""
    paths = _literal_list(tree, "BOUNDED_TOMLS")
    assert paths == expected
    assert len(paths) == len(set(paths))
    for path in paths:
        assert (ROOT / path).is_file()
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id == "BOUNDED_TOMLS":
            continue
        if not target.id.endswith("TOMLS") or not isinstance(node.value, ast.List):
            continue
        values = ast.literal_eval(node.value)
        assert not set(paths).intersection(values), target.id


def _check_loop(tree: ast.Module) -> None:
    """Check the bounded loop directly, including ordered result validation and display."""
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
             and isinstance(node.iter, ast.Name) and node.iter.id == "BOUNDED_TOMLS"]
    if not loops:
        code = ast.unparse(tree)
        assert "run_explicit_configs(BOUNDED_TOMLS, run_bounded_one)" in code
        assert "def run_bounded_one(config_path):" in code
        assert "run_experiment(config_path, NOTEBOOK_OUTPUT_ROOT)" in code
        return
    assert len(loops) == 1
    expected = ast.parse('''
for config_path in BOUNDED_TOMLS:
    bounded_results[config_path] = run_experiment(config_path, NOTEBOOK_OUTPUT_ROOT)
    result_dir = bounded_results[config_path]
    status = load_ordinary_status(result_dir)
    summary = json.loads(Path(_os_path(result_dir / 'summary.json')).read_text(encoding='utf-8'))
    if not isinstance(summary, dict) or not isinstance(summary.get('checks'), dict):
        raise ValueError('summary.json must contain an object-valued checks field')
    display({'config': config_path, 'result_dir': result_dir, 'status': status, 'summary': summary})
''').body[0]
    assert ast.dump(loops[0]) == ast.dump(expected)


def _check_paper_sequence(actual: list[str], expected: list[str]) -> None:
    """Compare the notebook list with its independently captured source order."""
    assert actual == expected


@pytest.mark.parametrize(("notebook", "relative_paths", "paper_inventory_count"), CASES)
def test_bounded_vision_notebook_route(
    notebook: str,
    relative_paths: list[str],
    paper_inventory_count: int,
) -> None:
    """Each notebook names bounded test configs and retains its paper inventory."""
    path = ROOT / "notebooks/use_cases" / f"{notebook}.ipynb"
    tree = _code(json.loads(path.read_text(encoding="utf-8")))
    expected = [f"configs/test-suite/{path}" for path in relative_paths]
    _check_paths(tree, expected)
    _check_loop(tree)
    paper = _literal_list(tree, "TOMLS")
    _check_paper_sequence(paper, PAPER_SEQUENCES[(notebook, "TOMLS")])
    assert len(paper) == len(set(paper)) == paper_inventory_count
    assert all(path.startswith("configs/paper-suite/") and (ROOT / path).is_file() for path in paper)
    if notebook in {"mnist/linear", "fashion_linear"}:
        execution = _literal_list(tree, "EXECUTION_TOMLS")
        _check_paper_sequence(execution, PAPER_SEQUENCES[(notebook, "EXECUTION_TOMLS")])
        if notebook == "mnist/linear":
            producers = [f"configs/paper-suite/linear_mnist/heldout_producer/seed{seed}/experiment.toml"
                         for seed in range(3)]
            assert len(execution) == len(set(execution)) == 75
            assert execution[-3:] == producers
            assert set(execution) - set(paper) == set(producers)
            assert set(paper) <= set(execution)
            assert all((ROOT / path).is_file() for path in producers)
        else:
            assert len(execution) == len(set(execution)) == paper_inventory_count
            assert set(execution) == set(paper)


def test_bounded_path_check_rejects_missing_or_misrouted_path() -> None:
    """A missing or wrong literal path fails the route assertion in memory."""
    path = "configs/test-suite/linear_mnist/reference_condition/experiment.toml"
    for source in ("BOUNDED_TOMLS = []", "BOUNDED_TOMLS = ['wrong/experiment.toml']"):
        with pytest.raises(AssertionError):
            _check_paths(ast.parse(source), [path])
    expected = [f"configs/test-suite/{path}" for name, paths, _ in CASES
                if name == "fashion_convnet" for path in paths]
    for missing in expected[:2]:
        remaining = [path for path in expected if path != missing]
        with pytest.raises(AssertionError):
            _check_paths(ast.parse(f"BOUNDED_TOMLS = {remaining!r}"), expected)
    expected = [f"configs/test-suite/{path}" for name, paths, _ in CASES
                if name == "fashion_linear" for path in paths]
    for missing in expected[:2]:
        remaining = [path for path in expected if path != missing]
        with pytest.raises(AssertionError):
            _check_paths(ast.parse(f"BOUNDED_TOMLS = {remaining!r}"), expected)


def test_cifar10_resnet18_bounded_route_includes_current_cat_control() -> None:
    """The CIFAR notebook bounded route must include a matched current CAT control."""
    path = ROOT / "notebooks/use_cases/cifar10_resnet18.ipynb"
    tree = _code(json.loads(path.read_text(encoding="utf-8")))
    expected = [
        "configs/test-suite/cifar10_resnet18/baseline_cpp/experiment.toml",
        "configs/test-suite/cifar10_resnet18/baseline_torch/experiment.toml",
        "configs/test-suite/cifar10_resnet18/cat_ar0p1_zero_random_gradient_cpp/experiment.toml",
    ]
    _check_paths(tree, expected)


def test_static_route_negative_controls() -> None:
    """Reject changed paper order and bounded loops with broken result handling."""
    expected = PAPER_SEQUENCES[("mnist/linear", "EXECUTION_TOMLS")]
    swapped = expected.copy()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(AssertionError):
        _check_paper_sequence(swapped, expected)
    path = ROOT / "notebooks/use_cases/mnist/linear.ipynb"
    original = _code(json.loads(path.read_text(encoding="utf-8")))
    for defect in ("wrong_root", "missing_display", "swallow_runner", "swallow_status"):
        tree = copy.deepcopy(original)
        loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                    and isinstance(node.iter, ast.Name) and node.iter.id == "BOUNDED_TOMLS")
        if defect == "wrong_root":
            loop.body[0].value.args[1] = ast.Name(id="WRONG_ROOT", ctx=ast.Load())
        elif defect == "missing_display":
            loop.body.pop()
        else:
            index = 0 if defect == "swallow_runner" else 2
            loop.body[index] = ast.Try(body=[loop.body[index]], handlers=[ast.ExceptHandler(
                type=ast.Name(id="Exception", ctx=ast.Load()), name=None, body=[ast.Pass()])],
                orelse=[], finalbody=[])
        with pytest.raises(AssertionError):
            _check_loop(tree)
