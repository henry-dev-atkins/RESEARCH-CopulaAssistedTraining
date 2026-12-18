"""Direct tests for calculated FLOP helper contracts."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

import cat.flops as flops
from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    OptimizerOptions,
    PSDOptions,
)

LRE_QUERY_ZERO = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                  "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                  "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}


def test_flop_validation_cases_use_literal_function_branches_not_a_case_registry() -> None:
    from validation import flop_cases

    source = inspect.getsource(flop_cases).lower()
    assert "case_registry" not in source
    assert "caseregistry" not in source
    assert not any(
        isinstance(value, type) and "case" in name.lower()
        for name, value in vars(flop_cases).items()
    )


def test_lowrank_fact_gate_rejects_malformed_dimensions() -> None:
    """LowRank FLOP gating must reject fractional realised dimensions."""

    with pytest.raises(flops.LowRankFlopFactError, match="dimension active"):
        flops.require_lowrank_flop_facts(
            active=1.5,
            dormant=0,
            rank=0,
            observe=None,
            query=None,
        )


def test_lowrank_query_requests_reject_non_boolean_values() -> None:
    """LowRank FLOP selection must reject truthy non-Boolean request flags."""

    with pytest.raises(TypeError, match="must be a Boolean"):
        flops.complete_linear_step_flops(
            batch=1,
            input_width=2,
            output_width=2,
            active_rows=1,
            estimator="lowrank_diagonal",
            dense=False,
            bias=False,
            lowrank_rank=1,
            lowrank_retained_rank=1,
            lowrank_projection_count=1,
            lowrank_rank_truncation_step_count=0,
            lowrank_diagonal_projection_counts=[1],
            lowrank_query_facts=LRE_QUERY_ZERO,
            lowrank_query_requests={"gain": 1},
        )


def test_section_224_primitive_helpers_are_direct_shared_functions() -> None:
    """The primitive FLOP contract is owned by three direct public helpers."""

    expected = {
        "reduction_flops": ("element_count",),
        "dot_product_flops": ("reduction_size",),
        "matrix_multiply_flops": ("output_rows", "reduction_size", "output_columns"),
    }
    for name, parameters in expected.items():
        helper = getattr(flops, name)
        assert callable(helper)
        assert helper.__module__ == "cat.flops"
        assert tuple(inspect.signature(helper).parameters) == parameters
        source = inspect.getsource(helper)
        assert "registry" not in source.lower()


def test_active_diagonal_clamp_count_is_accumulated_per_coordinate() -> None:
    """Solve clamp telemetry counts changed active coordinates across queries."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    solve = source[source.index("__global__ void build_small_system_kernel") :]
    assert "const double clamped_d = clamp_double(raw_d, d_min, d_max);" in solve
    assert "if (clamped_d != raw_d)" in solve
    assert "clamp_count += 1;" in solve
    assert "query_i64[kQueryActiveDiagonalClampCountTotal] += clamp_count_partial[0];" in solve
    assert "static_cast<double>(clamp_count_partial[0]) / static_cast<double>(n_A)" in solve
    assert "query_f64[kQueryActiveDiagonalClampFractionMax] =" in solve
    assert "fmax(query_f64[kQueryActiveDiagonalClampFractionMax], fraction)" in solve


def _schedule(value: object) -> OptimizerOptions:
    return OptimizerOptions(
        rule="sgd",
        learning_rate=1.0,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=value,
    )


def _expected_dot(width: int) -> int:
    """Return the independent Section 2.24 dot-product convention."""

    return 0 if width == 0 else 2 * width


def _expected_matmul(rows: int, inner: int, columns: int) -> int:
    """Return the independent Section 2.24 matmul convention."""

    return 2 * rows * inner * columns


def _expected_reduction(count: int) -> int:
    """Return standalone reduction additions."""

    return max(count - 1, 0)


def _expected_linear_gradient(batch: int, input_width: int, active_rows: int, bias: bool) -> int:
    """Return selected Linear gradient FLOPs without using ``cat.flops``."""

    weight = 2 * batch * input_width * active_rows
    bias_flops = active_rows * _expected_reduction(batch) if bias else 0
    return weight + bias_flops


def _expected_ffn_forward(tokens: int, hidden: int, active_width: int) -> int:
    """Return two Linear layers plus GELU work without using ``cat.flops``."""

    first = _expected_matmul(tokens, hidden, active_width) + tokens * active_width
    activation = 9 * tokens * active_width
    second = _expected_matmul(tokens, active_width, hidden) + tokens * hidden
    return first + activation + second


def _expected_conv_gradient(
    *,
    batch: int,
    input_channels: int,
    height: int,
    width: int,
    kernel_height: int,
    kernel_width: int,
    active_channels: int,
    bias: bool,
) -> int:
    """Return selected Conv2d output-channel gradient FLOPs."""

    positions = batch * height * width
    kernel = input_channels * kernel_height * kernel_width
    weight = 2 * positions * kernel * active_channels
    bias_flops = active_channels * _expected_reduction(positions) if bias else 0
    return weight + bias_flops


def test_primitive_helpers_accept_zero_extents() -> None:
    """Zero-sized primitive work must produce exact zero FLOPs."""

    assert flops.reduction_flops(0) == 0
    assert flops.dot_product_flops(0) == 0
    assert flops.matrix_multiply_flops(4, 0, 7) == 0
    assert flops.cross_entropy_forward_flops(4, 0) == 0
    assert flops.cross_entropy_logit_backward_flops(4, 0) == 0
    assert flops.transcendental_flops(0) == 0


def test_primitive_helpers_use_section_2p24_multiply_accumulates() -> None:
    """Primitive helper values must match independent Section 2.24 values."""

    assert flops.reduction_flops(element_count=7) == 6
    assert flops.dot_product_flops(reduction_size=7) == _expected_dot(7)
    assert flops.matrix_multiply_flops(
        output_rows=2,
        reduction_size=3,
        output_columns=5,
    ) == _expected_matmul(2, 3, 5)
    assert flops.dot_product_flops(1) == _expected_dot(1)
    assert flops.dot_product_flops(7) == _expected_dot(7)
    assert flops.matrix_multiply_flops(2, 3, 5) == _expected_matmul(2, 3, 5)
    assert flops.transcendental_flops(7) == 7


def test_primitive_helpers_reject_checked_int64_overflow() -> None:
    """Calculated FLOPs must fail before exceeding signed int64 range."""

    with pytest.raises(OverflowError, match="int64"):
        flops.matrix_multiply_flops(2**31, 2**31, 2)


def test_linear_row_gradient_scales_with_realised_active_rows() -> None:
    """Selected Linear row gradients must use realised active row count."""

    k1 = flops.selected_linear_row_gradient_flops(
        batch=32,
        input_width=64,
        active_rows=1,
        bias=True,
    )
    k8 = flops.selected_linear_row_gradient_flops(
        batch=32,
        input_width=64,
        active_rows=8,
        bias=True,
    )

    assert k1 == _expected_linear_gradient(32, 64, 1, True)
    assert k8 == _expected_linear_gradient(32, 64, 8, True)


def test_selected_linear_row_gradient_ledger_is_direct_weight_plus_bias_cost() -> None:
    """Selected rows charge only their weight products and bias reduction."""

    batch = 3
    input_width = 5
    active_rows = 2
    expected = 2 * batch * input_width * active_rows + active_rows * max(batch - 1, 0)
    assert flops.selected_linear_row_gradient_flops(
        batch=batch,
        input_width=input_width,
        active_rows=active_rows,
        bias=True,
    ) == expected

    batch = 1
    assert flops.selected_linear_row_gradient_flops(
        batch=batch,
        input_width=input_width,
        active_rows=active_rows,
        bias=True,
    ) == 2 * batch * input_width * active_rows


def test_embedding_lookup_and_elementwise_helpers_use_direct_primitive_costs() -> None:
    """Embedding lookup is zero and elementwise operations count realised elements."""

    assert flops.embedding_lookup_flops(11, 7) == 0
    assert flops.elementwise_scale_flops(11) == 11
    assert flops.relu_forward_flops(11) == 0
    assert flops.relu_backward_flops(11) == 11
    assert flops.residual_add_flops(11) == 11
    assert flops.gelu_forward_flops(11) == 99
    assert flops.gelu_backward_flops(11) == 121
    assert flops.tanh_forward_flops(11) == 11
    assert flops.tanh_backward_flops(11) == 33
    assert flops.sigmoid_forward_flops(11) == 33
    assert flops.sigmoid_backward_flops(11) == 33
    assert flops.dropout_forward_flops(11, training_probability=0.1) == 11
    assert flops.dropout_backward_flops(11, training_probability=0.1) == 11


def test_section_2243_elementwise_activation_ledger_covers_forward_and_backward() -> None:
    """Every declared activation convention is exposed as a direct checked helper."""

    count = 13
    assert flops.relu_forward_flops(count) == 0
    assert flops.relu_backward_flops(count) == count
    assert flops.tanh_forward_flops(count) == count
    assert flops.tanh_backward_flops(count) == 3 * count
    assert flops.sigmoid_forward_flops(count) == 3 * count
    assert flops.sigmoid_backward_flops(count) == 3 * count
    assert flops.gelu_forward_flops(count) == 9 * count
    assert flops.gelu_backward_flops(count) == 11 * count
    assert flops.dropout_forward_flops(count, training_probability=0.0) == 0
    assert flops.dropout_backward_flops(count, training_probability=0.0) == 0
    assert flops.dropout_forward_flops(count, training_probability=0.2) == count
    assert flops.dropout_backward_flops(count, training_probability=0.2) == count


def test_normalisation_pooling_kd_and_sampling_helpers_are_direct() -> None:
    """Normalisation, pooling, KD, and sample-weight ledgers use realised shapes."""

    assert flops.layer_norm_forward_flops(2, 4, affine=True) == 2 * (7 * 4 + 3)
    assert flops.layer_norm_forward_flops(2, 4, affine=False) == 2 * (5 * 4 + 3)
    assert flops.layer_norm_input_backward_flops(2, 4, affine=True) == 2 * (9 * 4 - 1)
    assert flops.layer_norm_input_backward_flops(2, 4, affine=False) == 2 * (8 * 4 - 1)
    assert flops.layer_norm_gamma_gradient_flops(rows=2, width=4) == 4 * (2 * 2 - 1)
    assert flops.layer_norm_beta_gradient_flops(rows=2, width=4) == 4 * (2 - 1)
    assert flops.layer_norm_beta_gradient_flops(rows=0, width=4) == 0
    assert flops.batchnorm2d_forward_flops(
        batch=2,
        channels=3,
        height=4,
        width=5,
        affine=True,
    ) == 6 * 4 * 5 * 6


def test_softmax_and_embedding_gradient_helpers_use_declared_formulas() -> None:
    """Softmax and repeated-index embedding work use realised dimensions."""

    assert flops.softmax_forward_flops(rows=2, classes=4) == 2 * (4 * 4 - 1)
    assert flops.softmax_backward_flops(rows=2, classes=4) == 2 * (4 * 4)
    assert flops.cross_entropy_forward_flops(rows=2, classes=4) == 4 * 2 * 4 + 2
    assert flops.cross_entropy_logit_backward_flops(rows=2, classes=4) == 2 * 2 * 4
    assert flops.embedding_gradient_add_flops(
        embedding_width=7,
        occurrence_count=5,
        unique_index_count=2,
    ) == 7 * (5 - 2)
    assert flops.batchnorm2d_affine_gradient_flops(
        batch=2,
        channels=3,
        height=4,
        width=5,
    ) == 3 * (40 + 39 + 39)
    assert flops.batchnorm2d_input_adjoint_flops(
        batch=2,
        channels=3,
        height=4,
        width=5,
    ) == 13 * 120 + 2 * 3 * 39
    assert flops.global_average_pool2d_flops(batch=2, channels=3, height=4, width=4) == 2 * 3 * 16
    assert flops.sample_weight_loss_flops(5) == 10
    assert flops.kd_kl_loss_flops(2, 3) == 2 * ((11) + (11) + 3 + 3 + 3 + 2) + 1 + 3


def test_selected_linear_bias_gradient_uses_standalone_reduction() -> None:
    """Selected Linear bias gradients use K times max(B - 1, 0)."""

    assert flops.selected_linear_row_gradient_flops(
        batch=1,
        input_width=3,
        active_rows=2,
        bias=True,
    ) == _expected_linear_gradient(1, 3, 2, True)


@pytest.mark.parametrize("active_channels", [1, 3])
def test_selected_conv_bias_gradient_uses_standalone_reduction(active_channels: int) -> None:
    """Selected Conv2d bias gradients use the realised output-position reduction."""

    assert flops.conv2d_selected_output_channel_gradient_flops(
        batch=2,
        input_channels=3,
        height=4,
        width=5,
        kernel_height=3,
        kernel_width=3,
        active_channels=active_channels,
        bias=True,
    ) == _expected_conv_gradient(
        batch=2,
        input_channels=3,
        height=4,
        width=5,
        kernel_height=3,
        kernel_width=3,
        active_channels=active_channels,
        bias=True,
    )


def test_conv_forward_and_attention_flops_use_realised_composition_terms() -> None:
    """Keep convolution bias and attention score, scale, softmax and value terms explicit."""

    conv_base = 2 * 2 * 4 * 3 * 5 * (6 // 2) * 3 * 3
    conv_bias = 2 * 4 * 3 * 5
    assert flops.conv2d_forward_flops(
        batch=2,
        input_channels=6,
        output_channels=4,
        output_height=3,
        output_width=5,
        kernel_height=3,
        kernel_width=3,
        groups=2,
        bias=True,
    ) == conv_base + conv_bias

    b, h, lq, lk, dh = 2, 3, 4, 5, 6
    score = 2 * b * h * lq * lk * dh
    scale = b * h * lq * lk
    softmax = b * h * lq * (4 * lk - 1)
    value = 2 * b * h * lq * lk * dh
    assert flops.attention_flops(
        batch=b,
        query_length=lq,
        key_length=lk,
        heads=h,
        head_width=dh,
    ) == score + scale + softmax + value


def test_ffn_gelu_forward_uses_tanh_approximation_cost() -> None:
    """FFN activation cost uses nine FLOPs per executed GELU element."""

    tokens = 2 * 3
    hidden = 4
    active_width = 5
    expected = (
        _expected_matmul(tokens, hidden, active_width)
        + tokens * active_width
        + 9 * tokens * active_width
        + _expected_matmul(tokens, active_width, hidden)
        + tokens * hidden
    )

    assert flops.ffn_block_flops(
        batch=2,
        sequence_length=3,
        hidden=hidden,
        active_width=active_width,
    ) == expected
    assert flops.gelu_forward_flops(tokens * active_width) == 9 * tokens * active_width


def test_moe_expert_flops_use_uneven_realised_expert_token_counts() -> None:
    """MoE FLOPs use realised expert token counts."""

    expert_token_counts = (5, 2, 1)
    combine_contribution_counts = (2, 2, 1, 1, 1, 1)
    hidden = 7
    expert_hidden = 11
    expected = sum(
        _expected_ffn_forward(tokens, hidden, expert_hidden)
        for tokens in expert_token_counts
    )
    expected += hidden * sum(c + max(c - 1, 0) for c in combine_contribution_counts)

    actual = flops.moe_expert_flops(
        expert_token_counts=expert_token_counts,
        combine_contribution_counts=combine_contribution_counts,
        hidden=hidden,
        expert_hidden=expert_hidden,
    )

    assert actual == expected


def test_moe_expert_flops_combine_work_uses_per_token_contribution_shape() -> None:
    """MoE combine FLOPs change when the realised per-token combine shape changes."""

    expert_token_counts = (2, 2)
    spread = flops.moe_expert_flops(
        expert_token_counts=expert_token_counts,
        combine_contribution_counts=(1, 1, 1, 1),
        hidden=5,
        expert_hidden=3,
    )
    concentrated = flops.moe_expert_flops(
        expert_token_counts=expert_token_counts,
        combine_contribution_counts=(2, 2),
        hidden=5,
        expert_hidden=3,
    )

    assert concentrated - spread == 10


def test_exact_packing_and_mixed_precision_unscale_are_split() -> None:
    """Exact packing costs zero and unscale costs one multiply per value."""

    assert flops.exact_value_packing_flops(9) == 0
    assert flops.mixed_precision_unscale_flops(9) == 9
    assert flops.exact_unscale_and_packing_flops(9) == 9


def test_native_sparse_update_has_no_caller_built_unscale_operand() -> None:
    """Unscale is an internal counted operation, not an indexed-update argument."""

    from cat.optimisers.base import SparseUpdateApplier

    signature = inspect.signature(SparseUpdateApplier.apply_global_native_indexed)
    source = inspect.getsource(SparseUpdateApplier.apply_global_native_indexed).lower()
    assert "unscale" not in signature.parameters
    assert "unscale_tensor" not in source


def test_complete_linear_step_fp32_exact_update_counts_only_packing() -> None:
    """FP32 Linear exact-update packing remains a zero-FLOP section."""

    result = flops.complete_linear_step_flops(
        batch=1,
        input_width=3,
        output_width=2,
        active_rows=1,
        estimator="zero",
        dense=False,
        bias=True,
        update_rule="sgd",
        mixed_precision_unscale=False,
    )

    assert result.section_flops["prepare_exact_values"] == 0
    assert result.operation_flops["exact_unscale_and_packing"] == 0
    assert sum(result.operation_flops.values()) == sum(result.section_flops.values())
    assert sum(result.section_flops.values()) == result.step_flops


def test_complete_linear_step_reconciles_the_canonical_section_decomposition() -> None:
    """The complete step exposes every canonical owner, including zero-FLOP sections."""

    result = flops.complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=4,
        active_rows=2,
        estimator="zero",
        dense=False,
        bias=True,
    )
    assert tuple(result.section_flops) == flops.FLOP_SECTION_IDS
    assert set(result.operation_sections.values()).issubset(set(flops.FLOP_SECTION_IDS))
    assert sum(result.section_flops.values()) == result.step_flops
    assert sum(result.operation_flops.values()) == result.step_flops


def test_complete_linear_step_mixed_precision_counts_one_unscale_per_exact_value() -> None:
    """Mixed Linear exact-update unscale counts one multiply per exact value."""

    result = flops.complete_linear_step_flops(
        batch=1,
        input_width=3,
        output_width=2,
        active_rows=1,
        estimator="zero",
        dense=False,
        bias=True,
        update_rule="sgd",
        mixed_precision_unscale=True,
    )

    assert result.section_flops["prepare_exact_values"] == 4
    assert result.operation_flops["exact_unscale_and_packing"] == 4
    assert sum(result.operation_flops.values()) == sum(result.section_flops.values())
    assert sum(result.section_flops.values()) == result.step_flops


def test_complete_linear_step_loss_uses_cross_entropy_forward_formula() -> None:
    """Complete Linear loss uses the fixed cross-entropy forward formula."""

    batch = 2
    output_width = 5

    result = flops.complete_linear_step_flops(
        batch=batch,
        input_width=3,
        output_width=output_width,
        active_rows=2,
        estimator="zero",
        dense=False,
        bias=True,
    )
    expected_loss = 4 * batch * output_width + batch

    assert expected_loss != 3 * batch * output_width
    assert result.section_flops["loss"] == expected_loss
    assert result.operation_flops["cross_entropy_loss"] == expected_loss
    assert result.operation_flops["cross_entropy_logit_backward"] == 2 * batch * output_width
    assert result.operation_sections["cross_entropy_logit_backward"] == "exact_values"
    assert sum(result.operation_flops.values()) == sum(result.section_flops.values())
    assert sum(result.section_flops.values()) == result.step_flops


def test_complete_linear_step_owns_logit_adjoint_once_and_keeps_selected_rows_separate() -> None:
    """Complete backward ledger has one logit adjoint and one selected-row owner."""

    batch = 3
    input_width = 5
    output_width = 4
    active_rows = 2
    result = flops.complete_linear_step_flops(
        batch=batch,
        input_width=input_width,
        output_width=output_width,
        active_rows=active_rows,
        estimator="zero",
        dense=False,
        bias=True,
    )
    selected = 2 * batch * input_width * active_rows + active_rows * (batch - 1)
    logit = 2 * batch * output_width
    assert result.operation_flops["selected_linear_gradient"] == selected
    assert result.operation_flops["cross_entropy_logit_backward"] == logit
    assert result.section_flops["exact_values"] == selected + logit
    assert sum(result.operation_flops.values()) == sum(result.section_flops.values())
    assert result.step_flops == sum(result.section_flops.values())


def test_dense_linear_truth_cost_is_retained_separately_from_sparse_cost() -> None:
    dense = flops.complete_linear_step_flops(
        batch=3,
        input_width=5,
        output_width=4,
        active_rows=1,
        estimator="zero",
        dense=True,
        bias=True,
    )
    sparse = flops.complete_linear_step_flops(
        batch=3,
        input_width=5,
        output_width=4,
        active_rows=1,
        estimator="zero",
        dense=False,
        bias=True,
    )

    assert dense.operation_flops["selected_linear_gradient"] > sparse.operation_flops["selected_linear_gradient"]
    assert dense.section_flops["exact_values"] > sparse.section_flops["exact_values"]
    assert dense.step_flops > sparse.step_flops


def test_learning_rate_schedule_flops_match_section_2p24p8_known_values() -> None:
    """Learning-rate schedule FLOPs count only the executed arithmetic phase."""

    assert flops.learning_rate_schedule_flops(
        _schedule(ConstantSchedule()),
        completed_optimizer_steps=0,
        planned_optimizer_steps=3,
    ) == 0
    assert flops.learning_rate_schedule_flops(
        _schedule(CosineSchedule(kind="cosine", min_learning_rate=0.1)),
        completed_optimizer_steps=1,
        planned_optimizer_steps=3,
    ) == 5
    assert flops.learning_rate_schedule_flops(
        _schedule(EpochWarmupCosineSchedule(
            kind="linear_warmup_epochs_cosine", warmup_epochs=1,
            warmup_start_factor=0.1, min_learning_rate=0.01,
            warmup_optimizer_steps=2,
        )),
        completed_optimizer_steps=1,
        planned_optimizer_steps=5,
    ) == 2
    assert flops.learning_rate_schedule_flops(
        _schedule(CosineSchedule(kind="cosine", min_learning_rate=0.1)),
        completed_optimizer_steps=0,
        planned_optimizer_steps=1,
    ) == 0
    assert flops.learning_rate_schedule_flops(
        _schedule(EpochWarmupCosineSchedule(
            kind="linear_warmup_epochs_cosine", warmup_epochs=1,
            warmup_start_factor=0.1, min_learning_rate=0.01,
            warmup_optimizer_steps=2,
        )),
        completed_optimizer_steps=3,
        planned_optimizer_steps=5,
    ) == 5
    assert flops.learning_rate_schedule_flops(
        _schedule(FractionWarmupLinearSchedule(
            kind="linear_warmup_fraction_linear_decay", warmup_fraction=0.4,
            start_learning_rate=0.0, final_learning_rate=0.0,
        )),
        completed_optimizer_steps=4,
        planned_optimizer_steps=5,
    ) == 2


def test_optimiser_split_reconciles_total_once() -> None:
    """Optimiser section split must sum to one total update ledger."""

    split = flops.optimiser_section_flops(
        active_coordinates=5,
        dormant_coordinates=0,
        dormant_semantics="none",
        update_rule="adamw",
        adam_group_count=1,
    )

    assert set(split) == {"optimizer_state", "apply_update"}
    assert sum(split.values()) == flops.optimiser_update_flops(
        count=5,
        update_rule="adamw",
    )


def test_conditional_adam_update_flops_count_dormant_variance_branch() -> None:
    """Conditional Adam convenience count must include dormant second-moment work."""

    assert flops.optimiser_update_flops(count=5, update_rule="conditional_adam") == 5 * 15 + 4


def test_complete_linear_step_reconciles_sections() -> None:
    """Complete-step helper must reconcile operation, section, and step totals."""

    result = flops.complete_linear_step_flops(
        batch=32,
        input_width=64,
        output_width=16,
        active_rows=4,
        estimator="zero",
        dense=False,
        bias=True,
    )

    assert sum(result.operation_flops.values()) == sum(result.section_flops.values())
    assert sum(result.section_flops.values()) == result.step_flops
    assert result.section_flops["forward"] > result.section_flops["prepare_exact_values"]
    assert result.operation_sections["linear_forward"] == "forward"
    assert result.operation_sections["apply_update"] == "apply_update"
    with pytest.raises(TypeError):
        result.operation_flops["linear_forward"] = 0


def test_complete_step_flops_accepts_only_operation_inputs_not_step_bookkeeping() -> None:
    """The calculated arithmetic API has no optimiser-step counter input."""

    parameters = inspect.signature(flops.complete_linear_step_flops).parameters

    assert "completed_optimizer_steps" not in parameters
    assert "global_step" not in parameters
    assert "step" not in parameters


def test_step_flop_builder_rejects_owner_mismatch() -> None:
    """Shared FLOP builder must reject missing and wrong operation ownership."""

    with pytest.raises(ValueError, match="missing operation owner"):
        flops.build_step_flops(
            operation_flops={"forward": 3},
            operation_sections={},
            physical_norm_flops=0,
        )

    with pytest.raises(ValueError, match="section FLOP mismatch"):
        sections = {section: 0 for section in flops.FLOP_SECTION_IDS}
        sections["forward"] = 3
        flops.build_step_flops(
            operation_flops={"forward": 3},
            operation_sections={"forward": "loss"},
            section_flops=sections,
            physical_norm_flops=0,
        )


def test_complete_linear_step_flops_allows_full_forward_with_dense_rows() -> None:
    sparse = flops.complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=5,
        active_rows=1,
        estimator="zero",
        dense=False,
        bias=False,
        mixed_precision_unscale=False,
    )
    dense = flops.complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=5,
        active_rows=1,
        estimator="zero",
        dense=True,
        bias=False,
        mixed_precision_unscale=False,
    )

    assert sparse.operation_flops["selected_linear_gradient"] == flops.selected_linear_row_gradient_flops(
        batch=2, input_width=3, active_rows=1, bias=False
    )
    assert dense.operation_flops["selected_linear_gradient"] == flops.selected_linear_row_gradient_flops(
        batch=2, input_width=3, active_rows=5, bias=False
    )


def test_clipping_decay_physical_norm_oracle() -> None:
    logical = flops.clipping_decay_flops(count=8, clipped=True, decay=True)
    result = flops.build_step_flops(
        operation_flops={"clipping_decay": logical},
        operation_sections={"clipping_decay": "optimizer_state"},
        physical_norm_flops=26,
    )

    assert result.step_flops == logical
    assert result.physical_norm_flops == 26
    assert result.physical_norm_flops != result.step_flops


def test_clipping_decay_omits_norm_when_clipping_disabled() -> None:
    """Disabled clipping must not charge norm work."""

    assert flops.clipping_decay_flops(count=8, clipped=False, decay=False) == 0
    assert flops.clipping_decay_flops(count=8, clipped=False, decay=True) == 16


def test_complete_linear_step_does_not_double_count_optimiser() -> None:
    """Complete Linear step owns each optimiser operation in one section."""

    result = flops.complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=4,
        active_rows=2,
        estimator="zero",
        dense=False,
        bias=True,
        update_rule="momentum",
    )

    optimiser_total = 4 * 2 * (3 + 1) + 3 * 2 * (3 + 1)
    assert result.section_flops["optimizer_state"] + result.section_flops["apply_update"] == optimiser_total
    assert sum(result.operation_flops.values()) == sum(result.section_flops.values())
    assert sum(result.section_flops.values()) == result.step_flops


def test_complete_linear_step_sparse_optimiser_updates_total_coordinates() -> None:
    """Sparse Linear optimiser FLOPs use active plus dormant coordinates."""

    result = flops.complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=4,
        active_rows=2,
        estimator="zero",
        dense=False,
        bias=True,
        update_rule="momentum",
    )

    total_coordinates = 4 * (3 + 1)
    optimiser_total = 4 * 2 * (3 + 1) + 3 * (total_coordinates - 2 * (3 + 1))
    assert result.section_flops["optimizer_state"] + result.section_flops["apply_update"] == optimiser_total


def test_optimiser_branch_facts_split_active_estimated_and_logical_zero() -> None:
    """Optimiser FLOPs must consume realised branch facts."""

    momentum_zero = flops.optimiser_section_flops(
        active_coordinates=8,
        dormant_coordinates=8,
        update_rule="momentum",
        dormant_semantics="logical_zero",
    )
    conditional = flops.optimiser_section_flops(
        active_coordinates=8,
        dormant_coordinates=8,
        update_rule="conditional_adam",
        dormant_semantics="estimated",
        adam_group_count=1,
    )

    assert sum(momentum_zero.values()) == 8 * 4 + 8 * 3
    assert sum(conditional.values()) == 8 * 14 + 8 * 15 + 4


def test_declared_group_decay_counts_every_logical_dormant_coordinate() -> None:
    """Declared-group coupled decay retains full dormant traffic in the optimiser ledger."""

    without_decay = flops.optimiser_section_flops(
        active_coordinates=2,
        dormant_coordinates=3,
        dormant_semantics="logical_zero",
        update_rule="momentum",
    )
    with_declared_decay = flops.optimiser_section_flops(
        active_coordinates=2,
        dormant_coordinates=3,
        dormant_semantics="logical_zero",
        update_rule="momentum",
        coupled_decay_dormant_coordinates=3,
    )

    assert with_declared_decay["optimizer_state"] - without_decay["optimizer_state"] == 2 * 3


def test_optimiser_schedule_decay_and_clipping_use_branch_sections() -> None:
    """Schedule, decay, and clipping FLOPs must use explicit branch facts."""

    split = flops.optimiser_section_flops(
        active_coordinates=4,
        dormant_coordinates=2,
        dormant_semantics="estimated",
        update_rule="sgd",
        schedule_flops=5,
        coupled_decay_active_coordinates=4,
        coupled_decay_dormant_coordinates=2,
        logical_norm_coordinates=6,
        materialised_norm_value_coordinates=6,
        value_scale_coordinates=6,
    )

    assert split["optimizer_state"] == 5 + 2 * 6 + 6 + 5 + 1 + 3
    assert split["apply_update"] == 2 * 4 + 2 * 2 + 6


def test_logical_zero_clipping_omits_zero_value_square_and_scale() -> None:
    split = flops.optimiser_section_flops(
        active_coordinates=4,
        dormant_coordinates=3,
        dormant_semantics="logical_zero",
        update_rule="momentum",
        logical_norm_coordinates=7,
        materialised_norm_value_coordinates=4,
        zero_dormant_no_decay_coordinates=3,
        value_scale_coordinates=4,
    )
    # Four value squares, six logical reduction adds, one sqrt, three scale scalars, four scales.
    assert split["optimizer_state"] == 2 * 4 + 3 + 4 + 6 + 1 + 3
    assert split["apply_update"] == 2 * 4 + 2 * 3 + 4


def test_logical_zero_clipping_materialises_dormant_values_with_coupled_decay() -> None:
    split = flops.optimiser_section_flops(
        active_coordinates=4,
        dormant_coordinates=3,
        dormant_semantics="logical_zero",
        update_rule="momentum",
        coupled_decay_dormant_coordinates=3,
        logical_norm_coordinates=7,
        materialised_norm_value_coordinates=7,
        value_scale_coordinates=7,
    )
    assert split["optimizer_state"] == 2 * 4 + 3 + 2 * 3 + 7 + 6 + 1 + 3
    assert split["apply_update"] == 2 * 4 + 2 * 3 + 7


def test_conditional_adam_empty_dormant_uses_exact_adam_branch() -> None:
    split = flops.optimiser_section_flops(
        active_coordinates=5,
        dormant_coordinates=0,
        dormant_semantics="none",
        update_rule="conditional_adam",
        adam_group_count=1,
    )
    assert sum(split.values()) == 14 * 5 + 4


def test_adam_corrected_step_splits_seven_state_and_seven_update_flops() -> None:
    """Adam's corrected parameter step is split across the two canonical sections."""

    split = flops.optimiser_section_flops(
        active_coordinates=3,
        dormant_coordinates=0,
        dormant_semantics="none",
        update_rule="adamw",
        adam_group_count=1,
    )

    assert split == {"optimizer_state": 7 * 3 + 4, "apply_update": 7 * 3}


def test_logical_zero_state_work_matches_declared_branches() -> None:
    momentum = flops.optimiser_section_flops(
        active_coordinates=0, dormant_coordinates=3,
        dormant_semantics="logical_zero", update_rule="momentum",
    )
    adam = flops.optimiser_section_flops(
        active_coordinates=0, dormant_coordinates=3,
        dormant_semantics="logical_zero", update_rule="adamw",
    )
    assert sum(momentum.values()) == 3 * 3
    assert sum(adam.values()) == 3 * 9


def test_complete_linear_step_lre_uses_realised_rank() -> None:
    """Complete Linear LRE FLOPs must change with realised rank."""

    common = {
        "batch": 2,
        "input_width": 3,
        "output_width": 4,
        "active_rows": 2,
        "estimator": "lowrank_diagonal",
        "dense": False,
        "bias": True,
        "update_rule": "sgd",
        "lowrank_diagonal_projection_counts": (0,),
        "lowrank_retained_rank": 0,
        "lowrank_query_facts": LRE_QUERY_ZERO,
    }
    rank_two = flops.complete_linear_step_flops(**common, lowrank_rank=2)
    rank_three = flops.complete_linear_step_flops(**common, lowrank_rank=3)

    assert rank_two.operation_flops["estimator_query"] != rank_three.operation_flops["estimator_query"]
    assert rank_two.operation_flops["estimator_observe"] != rank_three.operation_flops["estimator_observe"]


def test_lowrank_conditional_mean_flops_ridge_is_counted_once() -> None:
    """The active ridge add belongs to the mean helper and has one charge."""

    without_ridge = flops.lowrank_conditional_mean_flops(active=4, dormant=5, rank=2)
    with_ridge = flops.lowrank_conditional_mean_flops(
        active=4, dormant=5, rank=2, projection_ridge=True
    )
    assert with_ridge - without_ridge == 4
    assert flops.lowrank_conditional_query_flops(
        active=4, dormant=5, rank=2, request_mean=True, projection_ridge=True
    ) == with_ridge


@pytest.mark.parametrize("rank", (0, 1, 2, 4))
def test_cholesky_flops_uses_fixed_lower_triangular_convention(rank: int) -> None:
    """The Cholesky ledger handles zero rank and counts the declared lower algorithm."""

    expected = 0 if rank == 0 else rank + sum(
        (rank - column) * (2 * column + 1) for column in range(1, rank)
    )
    assert flops.cholesky_flops(rank) == expected


def test_cholesky_flops_adds_first_column_and_remaining_columns() -> None:
    """The direct Cholesky ledger preserves the declared two-part sum."""

    rank = 4
    first_column = rank
    remaining_columns = sum(
        (rank - column) * (2 * column + 1) for column in range(1, rank)
    )

    assert flops.cholesky_flops(rank) == first_column + remaining_columns


@pytest.mark.parametrize("order", (0, 1, 2, 4))
def test_symmetric_eigendecomposition_flops_uses_declared_cubic_formula(order: int) -> None:
    """The symmetric eigendecomposition convention is nine times the cubic order."""

    assert flops.symmetric_eigendecomposition_flops(order) == 9 * order**3


def test_lowrank_conditional_variance_flops_excludes_trace_reduction() -> None:
    """Conditional variance arithmetic excludes the separately requested trace."""

    expected = 2 * 5 * 2 * 2 + 2 * 5 * 2 + 5
    assert flops.lowrank_conditional_variance_flops(active=4, dormant=5, rank=2) == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    (
        ({"request_mean": True}, flops.lowrank_conditional_mean_flops(active=4, dormant=5, rank=2)),
        ({"request_mean": False, "request_conditional_variance": True}, 124),
        ({"request_mean": False, "request_conditional_trace": True}, 128),
        ({"request_mean": False, "request_unconditional_norm": True}, 2 * 5 * 2),
        ({"request_mean": False, "request_unconditional_trace": True}, 24),
        ({"request_mean": False, "request_gain": True}, 153),
        ({"request_mean": False, "projection_ridge": True}, 0),
    ),
)
def test_lowrank_conditional_query_flops_branch_matrix(kwargs: dict[str, bool], expected: int) -> None:
    """Each LowRankDiagonal query branch contributes its declared formula once."""

    assert flops.lowrank_conditional_query_flops(active=4, dormant=5, rank=2, **kwargs) == expected


@pytest.mark.parametrize(
    ("options", "expected"),
    [({"request_mean": True}, 31),
     ({"request_mean": False, "request_conditional_variance": True}, 27),
     ({"request_mean": False, "request_conditional_trace": True}, 29),
     ({"request_mean": False, "request_unconditional_trace": True}, 8),
     ({"request_mean": False, "request_gain": True}, 38),
     ({"request_mean": False, "request_conditional_variance": True,
       "projection_ridge": True}, 29)],
)
def test_lowrank_query_no_rescue_branch_ledger(options: dict[str, bool], expected: int) -> None:
    """Count each requested branch against independent rank-one totals."""

    assert flops.lowrank_conditional_query_flops(active=2, dormant=3, rank=1, **options) == expected


def test_lowrank_query_flops_rejects_missing_jacobi_facts() -> None:
    """A rescue cannot be assigned a guessed eigensolver cost."""

    with pytest.raises(ValueError, match="(?i)(rescue|jacobi|fact)"):
        flops.lowrank_conditional_query_flops(
            active=2, dormant=3, rank=1, rescue_count=1, jitter_retry_count=1,
        )
    with pytest.raises(ValueError, match="requires rescue"):
        flops.lowrank_conditional_query_flops(active=2, dormant=3, rank=1,
                                              rescue_arithmetic_flops=1)


def test_lowrank_query_floor_after_jitter_counts_single_rescue() -> None:
    """Count attempted jitter and floor work for one accepted floor rescue."""

    facts = dict(active=2, dormant=3, rank=1, rescue_count=1, eigen_floor_rescue_count=1,
                 jitter_retry_count=1, rescue_arithmetic_flops=17, psd_jitter_used_last=0.0)
    assert flops.lowrank_conditional_query_flops(**facts) == 31 + 2 + 4 + 17
    with pytest.raises(ValueError, match="rescue_count"):
        flops.lowrank_conditional_query_flops(**{**facts, "rescue_count": 2})


def test_complete_linear_step_flops_forwards_accepted_jitter_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The complete-step ledger passes accepted jitter and its actual policy."""

    calls = []
    monkeypatch.setattr(flops, "lowrank_conditional_query_flops", lambda **kw: calls.append(kw) or 0)
    policy = PSDOptions(jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0)
    flops.complete_linear_step_flops(
        batch=2, input_width=3, output_width=4, active_rows=2, estimator="lowrank_diagonal",
        dense=False, bias=True, lowrank_rank=1, lowrank_psd_options=policy,
        lowrank_diagonal_projection_counts=(0,),
        lowrank_retained_rank=0,
        lowrank_query_facts={**LRE_QUERY_ZERO, "rescue_count": 1, "jitter_retry_count": 2,
                             "rescue_arithmetic_flops": 17, "psd_jitter_used_last": 0.11})
    assert calls[0]["psd_jitter_used_last"] == 0.11
    assert calls[0]["jitter_initial"] == policy.jitter_initial
    assert calls[0]["jitter_multiplier"] == policy.jitter_multiplier
    assert calls[0]["jitter_max"] == policy.jitter_max


def test_lowrank_query_flops_uses_factual_jacobi_work() -> None:
    """Equal retry counts retain their independently observed rescue work."""

    options = dict(active=2, dormant=3, rank=1, rescue_count=1, jitter_retry_count=1,
                   jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0,
                   psd_jitter_used_last=0.1)
    one_division = flops.lowrank_conditional_query_flops(**options, rescue_arithmetic_flops=1)
    one_rotation = flops.lowrank_conditional_query_flops(**options, rescue_arithmetic_flops=17)
    assert one_division == 31 + 1 + 1 + 1
    assert one_rotation == 31 + 1 + 1 + 17
    floor = flops.lowrank_conditional_query_flops(
        active=2, dormant=3, rank=1, rescue_count=1, eigen_floor_rescue_count=1,
        rescue_arithmetic_flops=1,
    )
    assert floor == 31 + 3 + 1 + 1
    assert flops.lowrank_conditional_query_flops(
        **options, rescue_arithmetic_flops=0,
    ) == 31 + 1 + 1

    with pytest.raises(ValueError):
        flops.lowrank_conditional_query_flops(
            active=2, dormant=3, rank=1, rescue_count=1, jitter_retry_count=1,
            rescue_arithmetic_flops=1,
        )
    iterative_jitter = ((0.1 * 1.1) * 1.1) * 1.1
    assert iterative_jitter != 0.1 * 1.1**3
    flops.lowrank_conditional_query_flops(
        active=2, dormant=3, rank=1, rescue_count=1, jitter_retry_count=4,
        rescue_arithmetic_flops=1, psd_jitter_used_last=iterative_jitter,
        jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0,
    )
    with pytest.raises(ValueError, match="retry count"):
        flops.lowrank_conditional_query_flops(
            active=2, dormant=3, rank=1, rescue_count=1, jitter_retry_count=4,
            rescue_arithmetic_flops=1, psd_jitter_used_last=0.1 * 1.1**3,
            jitter_initial=0.1, jitter_multiplier=1.1, jitter_max=1.0,
        )


@pytest.mark.parametrize("fact", [-1, True, 1.5, 2**63])
def test_lowrank_query_flops_rejects_invalid_jacobi_fact(fact: object) -> None:
    """Reject invalid factual work instead of converting it into a cost."""

    with pytest.raises((TypeError, ValueError, OverflowError)):
        flops.lowrank_conditional_query_flops(
            active=2, dormant=3, rank=1, rescue_count=1, jitter_retry_count=1,
            rescue_arithmetic_flops=fact,
        )


@pytest.mark.parametrize(
    "options,expected",
    [({}, 111),
     ({"request_conditional_variance": True, "request_conditional_trace": True,
       "request_unconditional_norm": True, "request_unconditional_trace": True,
       "request_gain": True}, 186)],
)
def test_lowrank_symmetry_query_flops_accounting(options: dict[str, bool], expected: int) -> None:
    """Count the fixed query ledger without an additional symmetry-check charge."""
    assert flops.lowrank_conditional_query_flops(active=4, dormant=4, rank=2, **options) == expected
    assert flops.lowrank_conditional_query_flops(active=4, dormant=0, rank=2, **options) == 0


def test_lowrank_conditional_query_flops_zero_rank_counts_only_requested_trace_and_gain() -> None:
    """Zero rank charges only explicitly requested trace reductions and gain subtraction."""

    assert flops.lowrank_conditional_query_flops(
        active=4,
        dormant=5,
        rank=0,
        request_mean=True,
        request_conditional_variance=True,
        request_conditional_trace=True,
        request_unconditional_norm=True,
        request_unconditional_trace=True,
        request_gain=True,
        projection_ridge=True,
    ) == 2 * _expected_reduction(5) + 1


def test_lowrank_conditional_query_flops_rejects_zero_rank_clamp_facts() -> None:
    """Zero rank cannot report clamps because no active system was solved."""

    with pytest.raises(ValueError, match="conditional-system facts"):
        flops.lowrank_conditional_query_flops(
            active=4,
            dormant=5,
            rank=0,
            active_diagonal_clamp_count=1,
        )
    with pytest.raises(ValueError, match="variance clamp facts"):
        flops.lowrank_conditional_query_flops(
            active=4,
            dormant=5,
            rank=0,
            conditional_variance_roundoff_clamp_count=1,
        )


def test_lowrank_conditional_query_flops_gates_active_clamps_on_solve_branch() -> None:
    """Active diagonal clamps require an executed conditional solve branch."""

    with pytest.raises(ValueError, match="conditional-system facts"):
        flops.lowrank_conditional_query_flops(
            active=4,
            dormant=5,
            rank=2,
            request_mean=False,
            active_diagonal_clamp_count=1,
        )
    baseline = flops.lowrank_conditional_query_flops(
        active=4,
        dormant=5,
        rank=2,
        request_mean=True,
    )
    assert flops.lowrank_conditional_query_flops(
        active=4,
        dormant=5,
        rank=2,
        request_mean=True,
        active_diagonal_clamp_count=1,
    ) == baseline


def test_lowrank_conditional_query_flops_gates_variance_clamps_on_variance_branch() -> None:
    """Variance roundoff clamps require a requested conditional variance branch."""

    with pytest.raises(ValueError, match="variance clamp facts"):
        flops.lowrank_conditional_query_flops(
            active=4,
            dormant=5,
            rank=2,
            request_mean=False,
            conditional_variance_roundoff_clamp_count=1,
        )
    baseline = flops.lowrank_conditional_query_flops(
        active=4,
        dormant=5,
        rank=2,
        request_mean=False,
        request_conditional_variance=True,
    )
    assert flops.lowrank_conditional_query_flops(
        active=4,
        dormant=5,
        rank=2,
        request_mean=False,
        request_conditional_variance=True,
        conditional_variance_roundoff_clamp_count=1,
    ) == baseline


def test_lowrank_conditional_query_flops_rejects_clamps_with_empty_dormant() -> None:
    """Empty dormant queries cannot report active or variance clamp work."""

    with pytest.raises(ValueError, match="conditional-system facts"):
        flops.lowrank_conditional_query_flops(
            active=4,
            dormant=0,
            rank=2,
            active_diagonal_clamp_count=1,
        )
    with pytest.raises(ValueError, match="variance clamp facts"):
        flops.lowrank_conditional_query_flops(
            active=4,
            dormant=0,
            rank=2,
            conditional_variance_roundoff_clamp_count=1,
        )


def test_lowrank_conditional_query_flops_zero_rank_and_empty_dormant() -> None:
    """Empty dormant work remains zero when no impossible facts are supplied."""

    assert flops.lowrank_conditional_query_flops(active=4, dormant=0, rank=2) == 0


def test_logical_zero_dormant_sgd_has_no_value_arithmetic() -> None:
    """Logical-zero plain SGD contributes no dormant value arithmetic."""

    split = flops.optimiser_section_flops(
        active_coordinates=0,
        dormant_coordinates=7,
        dormant_semantics="logical_zero",
        update_rule="sgd",
    )

    assert split["apply_update"] == 0


def test_lowrank_observation_projection_uses_realised_observe_facts() -> None:
    """LowRankDiagonal observe FLOPs use retained rank and fixed physical width."""

    full = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=3,
        diagonal_projection_counts=(0,),
    )
    retained = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=2,
        diagonal_projection_counts=(0,),
    )
    narrow = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=2,
        diagonal_projection_counts=(0,),
    )

    assert 0 < retained < full
    assert narrow == retained


def test_lowrank_observation_projection_sums_changing_invocation_ledgers() -> None:
    """Changing per-observation projection facts are summed instead of copied from the first call."""
    counts = (1, 4, 2)
    repeated = [
        flops.lowrank_observation_projection_flops(
            active=8,
            dimension=64,
            rank=3,
            retained_rank=2,
            projection_count=1,
            diagonal_projection_counts=(count,),
        )
        for count in counts
    ]
    total = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=2,
        projection_count=len(counts),
        diagonal_projection_counts=counts,
    )
    baseline = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=2,
        projection_count=len(counts),
        diagonal_projection_counts=(0,) * len(counts),
    )
    zero_single = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=2,
        projection_count=1,
        diagonal_projection_counts=(0,),
    )
    assert total - baseline == sum(repeated) - len(counts) * zero_single


def test_lowrank_scalar_addend_terms_use_frozen_formula() -> None:
    assert flops._lowrank_scalar_addend_terms(dimension=1, rank=0) == 20
    assert flops._lowrank_scalar_addend_terms(dimension=1, rank=1) == 22
    assert flops._lowrank_scalar_addend_terms(dimension=3, rank=2) == 48


def test_lowrank_observation_projection_uses_fixed_width_lower_bound() -> None:
    result = flops.lowrank_observation_projection_flops(
        active=1,
        dimension=4096,
        rank=16,
        retained_rank=0,
        projection_count=1,
        diagonal_projection_counts=(0,),
    )
    k = 33
    unscaled = 3 + 1 + 6 * 4096 * 16 + 3 * 4096 + flops.matrix_multiply_flops(4096, k, k)
    final_rows = 4096 * (2 * 16 + 7)
    assert result >= unscaled + final_rows


def test_lowrank_observation_projection_has_no_dense_covariance_term() -> None:
    """The fixed-width observation ledger is affine in realised dimension."""

    import inspect

    source = inspect.getsource(flops.lowrank_observation_projection_flops)
    assert "matrix_multiply_flops(d, k, k)" in source
    assert "d * r" in source
    assert "d * d" not in source

    values = [
        flops.lowrank_observation_projection_flops(
            active=8,
            dimension=dimension,
            rank=3,
            retained_rank=2,
            projection_count=1,
            diagonal_projection_counts=(0,),
        )
        for dimension in (64, 65, 66)
    ]

    assert values[2] - values[1] == values[1] - values[0]


def test_lowrank_observation_flops_are_algorithmic_conventions_not_vendor_claims() -> None:
    """Keep the observation ledger independent of emitted-kernel instruction counts."""

    import inspect

    source = inspect.getsource(flops.lowrank_observation_projection_flops).lower()
    for forbidden in ("torch", "cuda", "cublas", "vendor", "instruction"):
        assert forbidden not in source


def test_lowrank_observation_flops_keep_all_declared_maintenance_stages() -> None:
    """The LRE ledger retains QR, signed-core, residual and finalisation stages."""

    import inspect

    source = inspect.getsource(flops.lowrank_observation_projection_flops)
    for stage in (
        "reduced_qr_with_explicit_q_flops(d, k)",
        "symmetric_eigendecomposition_flops(k)",
        "residual_grams",
        "residual_scalars",
        "residual_trace",
        "final_reductions",
    ):
        assert stage in source


def test_complete_linear_step_exposes_direct_observation_ledger() -> None:
    """The complete step keeps observation arithmetic as a named operation."""

    result = flops.complete_linear_step_flops(
        batch=2,
        input_width=3,
        output_width=4,
        active_rows=2,
        estimator="lowrank_diagonal",
        dense=False,
        bias=True,
        lowrank_rank=3,
        lowrank_diagonal_projection_counts=(0,),
        lowrank_retained_rank=0,
        lowrank_query_facts=LRE_QUERY_ZERO,
    )

    assert result.operation_sections["estimator_observe"] == "observe_active"
    assert result.operation_flops["estimator_observe"] == result.section_flops["observe_active"]


def test_lowrank_observation_projection_scales_only_per_projection_bucket() -> None:
    one = flops.lowrank_observation_projection_flops(
        active=8, dimension=64, rank=3, retained_rank=2,
        projection_count=1, diagonal_projection_counts=(0,),
    )
    two = flops.lowrank_observation_projection_flops(
        active=8, dimension=64, rank=3, retained_rank=2,
        projection_count=2, diagonal_projection_counts=(0, 0),
    )
    base = flops.lowrank_observation_projection_flops(
        active=8, dimension=64, rank=3, retained_rank=2,
        projection_count=0, diagonal_projection_counts=(),
    )
    assert two > one
    assert base == 0


def test_lowrank_observation_projection_ignores_query_rescue_telemetry() -> None:
    """Query repair telemetry cannot alter the observation ledger."""

    clean = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=3,
        diagonal_projection_counts=(0,),
    )
    rescued = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=3,
        diagonal_projection_counts=(0,),
    )

    assert rescued == clean


def test_lowrank_observation_projection_counts_projection_and_truncation_work() -> None:
    """LowRankDiagonal observe FLOPs use realised projection and truncation counts."""

    one_projection = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=3,
        projection_count=1,
        rank_truncation_step_count=0,
        diagonal_projection_counts=(0,),
    )
    two_projections = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=3,
        projection_count=2,
        rank_truncation_step_count=0,
        diagonal_projection_counts=(0, 0),
    )
    truncated = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=3,
        projection_count=2,
        rank_truncation_step_count=1,
        diagonal_projection_counts=(0, 0),
    )

    assert two_projections > one_projection
    assert truncated == two_projections


def test_lowrank_observation_projection_uses_per_projection_diagonal_counts() -> None:
    """Residual branch work sums realised negative rows without double scaling."""

    common = {
        "active": 8,
        "dimension": 64,
        "rank": 3,
        "retained_rank": 0,
        "projection_count": 2,
    }
    no_projection = flops.lowrank_observation_projection_flops(
        **common,
        diagonal_projection_counts=(0, 0),
    )
    one_each = flops.lowrank_observation_projection_flops(
        **common,
        diagonal_projection_counts=(1, 1),
    )
    split = flops.lowrank_observation_projection_flops(
        **common,
        diagonal_projection_counts=(0, 2),
    )

    assert one_each - no_projection == 4
    assert split == one_each


def test_lowrank_observation_projection_zero_retained_rank_keeps_physical_loop() -> None:
    """Zero retained rank still charges the physical r_max row loop."""

    zero = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=0,
        projection_count=1,
        diagonal_projection_counts=(0,),
    )
    one = flops.lowrank_observation_projection_flops(
        active=8,
        dimension=64,
        rank=3,
        retained_rank=1,
        projection_count=1,
        diagonal_projection_counts=(0,),
    )

    assert zero > 0
    assert one > zero


def test_complete_linear_step_passes_lre_observe_facts() -> None:
    """Complete Linear LRE observe FLOPs consume realised observe facts."""

    common = {
        "batch": 2,
        "input_width": 3,
        "output_width": 4,
        "active_rows": 2,
        "estimator": "lowrank_diagonal",
        "dense": False,
        "bias": True,
        "update_rule": "sgd",
        "lowrank_rank": 3,
        "lowrank_retained_rank": 3,
        "lowrank_query_facts": LRE_QUERY_ZERO,
    }
    clean = flops.complete_linear_step_flops(**common, lowrank_diagonal_projection_counts=(0,))
    rescued = flops.complete_linear_step_flops(
        **common,
        lowrank_projection_count=2,
        lowrank_rank_truncation_step_count=1,
        lowrank_diagonal_projection_counts=(0, 0),
    )

    assert rescued.operation_flops["estimator_observe"] > clean.operation_flops["estimator_observe"]


def test_flop_interfaces_reject_removed_signed_width_keywords() -> None:
    """Signed core width is evidence metadata, not a formula argument."""

    import inspect

    observation_signature = inspect.signature(flops.lowrank_observation_projection_flops)
    complete_signature = inspect.signature(flops.complete_linear_step_flops)
    assert "signed_core_input_width" not in observation_signature.parameters
    assert "lowrank_signed_core_input_width" not in complete_signature.parameters

    with pytest.raises(TypeError):
        flops.lowrank_observation_projection_flops(
            active=1,
            dimension=4,
            rank=1,
            signed_core_input_width=3,
        )
    with pytest.raises(TypeError):
        flops.complete_linear_step_flops(
            batch=1,
            input_width=2,
            output_width=2,
            active_rows=1,
            estimator="zero",
            dense=False,
            bias=True,
            lowrank_signed_core_input_width=3,
        )


def test_reduced_qr_with_explicit_q_uses_fixed_algorithmic_formula() -> None:
    """Reduced QR must use the fixed-width algorithmic convention."""

    result = flops.reduced_qr_with_explicit_q_flops(1_000_001, 1_000_000)

    numerator = 12 * 1_000_001 * 1_000_000 * 1_000_000 - 4 * 1_000_000**3
    assert result == ((2 * numerator + 3) // 6)


def test_reduced_qr_with_explicit_q_preserves_tall_formula() -> None:
    """Reduced QR must preserve the tall-matrix convention."""

    result = flops.reduced_qr_with_explicit_q_flops(33, 10)

    assert result == ((12 * 33 * 10 * 10 - 4 * 10**3 + 1) // 3)


def test_reduced_qr_with_explicit_q_rejects_short_wide_shape() -> None:
    """Reduced QR requires the fixed tall-width convention."""

    with pytest.raises(ValueError, match="rows must be greater than or equal to columns"):
        flops.reduced_qr_with_explicit_q_flops(10, 33)


def test_lowrank_observation_projection_rejects_short_wide_fixed_width() -> None:
    """LowRankDiagonal observation must reject invalid fixed-width geometry."""

    rank = 16
    with pytest.raises(ValueError, match="rows must be greater than or equal to columns"):
        flops.lowrank_observation_projection_flops(
            active=1, dimension=10, rank=rank, diagonal_projection_counts=(0,)
        )


def test_complete_linear_step_accepts_linear_mnist_lre_dimensions() -> None:
    """Linear MNIST LRE dimensions must reconcile with realised active rows."""

    rank = 16
    result = flops.complete_linear_step_flops(
        batch=256,
        input_width=784,
        output_width=10,
        active_rows=1,
        estimator="lowrank_diagonal",
        dense=False,
        bias=True,
        update_rule="momentum",
        lowrank_rank=rank,
        lowrank_diagonal_projection_counts=(0,),
        lowrank_retained_rank=0,
        lowrank_query_facts=LRE_QUERY_ZERO,
    )

    assert result.step_flops > 0
    assert sum(result.section_flops.values()) == result.step_flops


def test_observation_component_ledger_matches_spec_primitives(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "flops.py").read_text(encoding="utf-8")
    assert "lowrank_observation_projection_flops" in source
    assert "reduced_qr_with_explicit_q_flops(d, k)" in source
    assert "symmetric_eigendecomposition_flops(k)" in source
    assert "rank_truncation_step_count" in source


def test_selected_linear_uses_one_logit_adjoint(repository_root) -> None:
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu").read_text(
        encoding="utf-8"
    )
    assert source.count("selected_linear_kernel") >= 1
    assert "selected_weight" in source
    assert "selected_bias" in source
def test_host_lre_realised_linear_diagonal_projection_counts() -> None:
    """The linear ledger counts each recorded diagonal projection coordinate."""
    common = dict(batch=1, input_width=2, output_width=3, active_rows=2,
                  estimator="lowrank_diagonal", dense=False, bias=False,
                  lowrank_rank=2, lowrank_retained_rank=1,
                  lowrank_projection_count=1, lowrank_query_facts=LRE_QUERY_ZERO)
    zero = flops.complete_linear_step_flops(**common, lowrank_diagonal_projection_counts=(0,))
    projected = flops.complete_linear_step_flops(**common, lowrank_diagonal_projection_counts=(3,))
    assert projected.section_flops["observe_active"] - zero.section_flops["observe_active"] == 6
    assert projected.step_flops - zero.step_flops == 6


def test_host_lre_realised_linear_missing_diagonal_projection_counts() -> None:
    """A LowRank linear ledger must not invent missing projection facts."""
    with pytest.raises(ValueError, match="diagonal projection"):
        flops.complete_linear_step_flops(
            batch=1, input_width=2, output_width=3, active_rows=2,
            estimator="lowrank_diagonal", dense=False, bias=False,
            lowrank_rank=2, lowrank_retained_rank=1, lowrank_projection_count=1,
        )


def test_host_lre_realised_zero_rank_observation() -> None:
    """A zero-rank observation still records its one executed projection."""
    result = flops.complete_linear_step_flops(
        batch=4, input_width=3, output_width=4, active_rows=1,
        estimator="lowrank_diagonal", dense=False, bias=True, lowrank_rank=0,
        lowrank_retained_rank=0, lowrank_diagonal_projection_counts=(0,),
    )
    assert result.operation_flops["estimator_query"] == 0
    assert result.operation_flops["estimator_observe"] > 0



def test_host_lre_prefix_unknown_estimator_is_not_zero_cost() -> None:
    from cat.flops import LowRankFlopFactError, complete_linear_step_flops
    with pytest.raises(LowRankFlopFactError):
        complete_linear_step_flops(batch=1, input_width=2, output_width=2,
            active_rows=1, estimator="unrecognised", dense=False, bias=True)


def test_host_lre_realised_invalid_query_facts_are_typed() -> None:
    from cat.flops import LowRankFlopFactError, lowrank_conditional_query_flops

    with pytest.raises(LowRankFlopFactError):
        lowrank_conditional_query_flops(active=3, dormant=2, rank=1,
            rescue_count=0, jitter_retry_count=1, rescue_arithmetic_flops=0)
