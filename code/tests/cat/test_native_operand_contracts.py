"""Native operand-contract tests for direct metadata and storage validation."""

from __future__ import annotations

import json
import hashlib
import os
from itertools import combinations
from typing import Any
import importlib
from pathlib import Path

import pytest
import torch

from cat.kernels import build


pytestmark = pytest.mark.cuda


def _publication_operands() -> dict[str, torch.Tensor]:
    """Allocate independent buffers for one counted canonical publication proof."""
    args = dict(input_indices=torch.tensor([0, 2, -99, -99], device="cuda"),
                input_count=torch.tensor(2, device="cuda"),
                trainable=torch.arange(4, device="cuda"),
                forced=torch.tensor([0], device="cuda"),
                parameter_starts=torch.tensor([0, 2], device="cuda"),
                parameter_stops=torch.tensor([2, 4], device="cuda"),
                fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                validation_scratch=torch.full((), -7, dtype=torch.int64, device="cuda"),
                active_out=torch.full((4,), -7, dtype=torch.int64, device="cuda"),
                dormant_out=torch.full((4,), -7, dtype=torch.int64, device="cuda"),
                active_count=torch.tensor(-7, device="cuda"), dormant_count=torch.tensor(-7, device="cuda"))
    for name in ("active_parameter_descriptors", "dormant_parameter_descriptors", "active_owner_descriptors", "dormant_owner_descriptors", "active_forced_gradient_descriptors", "dormant_forced_gradient_descriptors", "active_exact_pack_descriptors", "dormant_exact_pack_descriptors",):
        args[name] = torch.full((2, 2), -7, dtype=torch.int64, device="cuda")
    return args


@pytest.mark.parametrize("ridge", [0.5, 1.0e-6, 1.0e-40])
def test_history_native_scaled_inverse_matches_cpu_reference(ridge: float) -> None:
    """Compare the native counted variance with an independent FP64 direct solve."""

    _load_native()
    active = torch.tensor([[0.0, 0.0]] if ridge < 1.0e-20 else [[1.0, 0.5]], dtype=torch.float64)
    factor = torch.tensor([[1.0, 2.0], [2.0, -1.0], [0.5, 1.0]], dtype=torch.float64)
    system = active.T @ active + ridge * torch.eye(2, dtype=torch.float64)
    scaled_inverse = ridge * torch.linalg.solve(system, torch.eye(2, dtype=torch.float64))
    selected = factor[[2, 0]]
    expected = ridge * (selected * torch.linalg.solve(system, selected.T).T).sum(dim=1)
    output = torch.full((3,), -7.0, dtype=torch.float32, device="cuda")
    indices = torch.tensor([2, 0, 1], dtype=torch.int64, device="cuda")
    count = torch.tensor(2, dtype=torch.int64, device="cuda")
    torch.ops.CAT.history_svd_conditional_variance_out(
        factor.to(device="cuda", dtype=torch.float32),
        scaled_inverse.to(device="cuda", dtype=torch.float32).contiguous(), indices, count, output,
    )
    assert torch.all(expected > 0)
    torch.testing.assert_close(output[:2].cpu().double(), expected, rtol=2e-5, atol=1e-12)
    assert output[2].item() == -7.0
    count.zero_()
    output.fill_(-7.0)
    torch.ops.CAT.history_svd_conditional_variance_out(
        factor.to(device="cuda", dtype=torch.float32),
        scaled_inverse.to(device="cuda", dtype=torch.float32).contiguous(), indices, count, output,
    )
    assert torch.all(output == -7.0)


def test_counted_publication_canonical_partition() -> None:
    """The selected prefix and complement share exact parameter descriptor ordering."""
    _load_native()
    args = _publication_operands()
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["active_out"].tolist() == [0, 2, -1, -1]
    assert args["dormant_out"].tolist() == [1, 3, -1, -1]
    assert args["active_count"].item() == args["dormant_count"].item() == 2
    for name in args:
        if name.endswith("_descriptors"):
            assert args[name].tolist() == [[0, 1], [1, 1]]


def test_counted_trusted_publication_canonical_partition() -> None:
    """The trusted fixed-schedule publisher preserves the canonical partition."""
    _load_native()
    args = _publication_operands()
    torch.ops.CAT.publish_counted_partition_trusted_out(*args.values())
    torch.cuda.synchronize()
    assert args["active_out"].tolist() == [0, 2, -1, -1]
    assert args["dormant_out"].tolist() == [1, 3, -1, -1]
    assert args["active_count"].item() == args["dormant_count"].item() == 2
    for name in args:
        if name.endswith("_descriptors"):
            assert args[name].tolist() == [[0, 1], [1, 1]]


@pytest.mark.parametrize("defect", ("first_start", "gap", "reversed", "unsorted", "duplicate", "missing_forced", "count"))
def test_publication_rejects_incomplete_parameter_domain(defect: str) -> None:
    """Malformed bounds or prefixes clear counts before any partial publication."""
    _load_native()
    args = _publication_operands()
    if defect == "first_start":
        args["parameter_starts"][0] = 1
        args["input_count"].fill_(1)
    elif defect == "gap":
        args["parameter_starts"][1] = 3
    elif defect == "reversed":
        args["parameter_stops"][0] = -1
    elif defect == "unsorted":
        args["input_indices"][:2] = torch.tensor([2, 0], device="cuda")
    elif defect == "duplicate":
        args["input_indices"][:2].zero_()
    elif defect == "missing_forced":
        args["input_indices"][:2] = torch.tensor([1, 2], device="cuda")
    else:
        args["input_count"].fill_(5)
    before = {name: value.clone() for name, value in args.items()
              if name.endswith("_out") or name.endswith("_descriptors")}
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["fatal_selector_status"].item() == 730
    assert args["active_count"].item() == args["dormant_count"].item() == 0
    for name, value in before.items():
        assert torch.equal(args[name], value)


@pytest.mark.parametrize("latch", ("fatal_selector_status", "fatal_estimator_status"))
def test_publication_preserves_preset_status_and_outputs(latch: str) -> None:
    """Both sticky latches suppress every publication write."""
    _load_native()
    args = _publication_operands()
    args[latch].fill_(91)
    before = {name: value.clone() for name, value in args.items()}
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    for name, value in before.items():
        assert torch.equal(args[name], value)


def test_publication_accepts_only_exact_replay_aliases() -> None:
    """Replay may reuse exactly the retained active vector and scalar count."""
    _load_native()
    args = _publication_operands()
    args["active_out"] = args["input_indices"]
    args["active_count"] = args["input_count"]
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["active_out"].tolist() == [0, 2, -1, -1]
    assert args["dormant_out"].tolist() == [1, 3, -1, -1]


@pytest.mark.parametrize("count", [-1, 5, 100000])
def test_publication_rejects_invalid_count_before_prefix_reads(count: int) -> None:
    """Invalid counts fail without publishing any index or descriptor."""
    _load_native()
    args = _publication_operands()
    args["input_count"].fill_(count)
    before = {name: value.clone() for name, value in args.items()
              if name.endswith("_out") or name.endswith("_descriptors")}
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["fatal_selector_status"].item() == 730
    assert args["active_count"].item() == args["dormant_count"].item() == 0
    for name, value in before.items():
        assert torch.equal(args[name], value)


@pytest.mark.parametrize("trainable,final_stop", [
    ([0, 1, 3, 4], 5),
    ([0, 1, 2], 4),
    ([1, 2, 3, 4], 5),
    ([0, 1, 1, 3], 4),
    ([0, 1, 2, 4], 4),
], ids=["gap", "missing_tail", "nonzero_start", "duplicate", "out_of_range"])
def test_publication_rejects_incomplete_trainable_domain(trainable: list[int], final_stop: int) -> None:
    """Reject an incomplete managed domain without publishing indices or descriptors."""
    _load_native()
    args = _publication_operands()
    args["trainable"] = torch.tensor(trainable, dtype=torch.int64, device="cuda")
    args["parameter_stops"] = torch.tensor([2, final_stop], dtype=torch.int64, device="cuda")
    args["forced"] = torch.empty(0, dtype=torch.int64, device="cuda")
    args["input_count"].zero_()
    before = {name: value.clone() for name, value in args.items()
              if name.endswith("_out") or name.endswith("_descriptors")}
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["fatal_selector_status"].item() == 730
    assert args["active_count"].item() == args["dormant_count"].item() == 0
    for name, value in before.items():
        assert torch.equal(args[name], value)


def test_publication_repeats_exact_aliases_on_complete_domain() -> None:
    """Repeat publication with exact aliases on the complete managed domain."""
    _load_native()
    args = _publication_operands()
    args["active_out"] = args["input_indices"]
    args["active_count"] = args["input_count"]
    for _ in range(2):
        torch.ops.CAT.publish_counted_partition_out(*args.values())
        torch.cuda.synchronize()
        assert args["active_out"].tolist() == [0, 2, -1, -1]
        assert args["dormant_out"].tolist() == [1, 3, -1, -1]
        assert args["fatal_selector_status"].item() == 0


@pytest.mark.parametrize("active", [[], [0, 1, 2, 3]])
def test_publication_accepts_empty_partition_prefixes(active: list[int]) -> None:
    """Empty active and dormant prefixes produce complete complementary outputs."""
    _load_native()
    args = _publication_operands()
    args["forced"] = torch.empty(0, dtype=torch.int64, device="cuda")
    args["input_indices"] = torch.tensor(active + [-1] * (4 - len(active)), device="cuda")
    args["input_count"].fill_(len(active))
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["active_out"].tolist() == active + [-1] * (4 - len(active))
    assert args["dormant_out"].tolist() == ([] if active else [0, 1, 2, 3]) + [-1] * len(active)


def test_publication_rejects_empty_parameter_metadata_and_simultaneous_errors() -> None:
    """Empty metadata and an invalid count produce the first error and zero counts."""
    _load_native()
    args = _publication_operands()
    args["parameter_starts"] = torch.empty(0, dtype=torch.int64, device="cuda")
    args["parameter_stops"] = torch.empty(0, dtype=torch.int64, device="cuda")
    for name in args:
        if name.endswith("_descriptors"):
            args[name] = torch.empty((0, 2), dtype=torch.int64, device="cuda")
    args["input_count"].fill_(100000)
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["fatal_selector_status"].item() == 730
    assert args["active_count"].item() == args["dormant_count"].item() == 0


def test_publication_preserves_preset_730() -> None:
    """A pre-existing 730 must not reset counts, outputs, or validation scratch."""
    _load_native()
    args = _publication_operands()
    args["fatal_selector_status"].fill_(730)
    before = {name: value.clone() for name, value in args.items()}
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    for name, value in before.items():
        assert torch.equal(args[name], value)


def test_publication_rejects_empty_input_and_parameter_capacities() -> None:
    """An empty launch still reports the missing parameter metadata."""
    _load_native()
    args = _publication_operands()
    for name in ("input_indices", "trainable", "forced", "parameter_starts", "parameter_stops",
                 "active_out", "dormant_out"):
        args[name] = torch.empty(0, dtype=torch.int64, device="cuda")
    for name in args:
        if name.endswith("_descriptors"):
            args[name] = torch.empty((0, 2), dtype=torch.int64, device="cuda")
    args["input_count"].zero_()
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    assert args["fatal_selector_status"].item() == 730
    assert args["active_count"].item() == args["dormant_count"].item() == 0


def test_publication_preserves_simultaneous_preset_latches() -> None:
    """Two pre-existing errors preserve all operands including scratch."""
    _load_native()
    args = _publication_operands()
    args["fatal_selector_status"].fill_(730)
    args["fatal_estimator_status"].fill_(42)
    before = {name: value.clone() for name, value in args.items()}
    torch.ops.CAT.publish_counted_partition_out(*args.values())
    torch.cuda.synchronize()
    for name, value in before.items():
        assert torch.equal(args[name], value)


def test_device_completion_success() -> None:
    """The completion ordinal advances only after the guarded body."""
    _load_native()
    runtime = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(runtime)
    completed = torch.tensor(-1, device="cuda")
    first_failed = torch.tensor(-1, device="cuda")
    torch.ops.CAT.commit_cat_step_out(runtime, estimator, completed, first_failed, 0)
    torch.cuda.synchronize()
    assert completed.item() == 0
    assert first_failed.item() == -1


def test_active_set_digest_matches_reference() -> None:
    """Hash only the actual active prefix in canonical little-endian encoding."""

    _load_native()
    values = [3 + i * 0x102030405 for i in range(17)]
    runtime = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(runtime)
    for size in (0, 3, 7, 8, 9, 15, 16, 17):
        indices = torch.tensor(values[:size] + [-1, -1], dtype=torch.int64, device="cuda")
        count = torch.tensor(size, dtype=torch.int64, device="cuda")
        digest = torch.full((32,), 99, dtype=torch.uint8, device="cuda")
        torch.ops.CAT.active_set_digest_out(indices, count, runtime, estimator, digest)
        expected = hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in values[:size])).digest()
        assert bytes(digest.cpu().tolist()) == expected
        assert runtime.item() == 0
        assert estimator.item() == 0


@pytest.mark.parametrize("count_value", (-1, 5))
def test_active_set_digest_rejects_invalid_count(count_value: int) -> None:
    """Invalid device counts leave the digest untouched and latch the error."""

    _load_native()
    indices = torch.arange(4, dtype=torch.int64, device="cuda")
    count = torch.tensor(count_value, dtype=torch.int64, device="cuda")
    runtime = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(runtime)
    digest = torch.full((32,), 99, dtype=torch.uint8, device="cuda")
    torch.ops.CAT.active_set_digest_out(indices, count, runtime, estimator, digest)
    assert runtime.item() != 0
    assert digest.cpu().tolist() == [99] * 32


def test_active_set_digest_empty_and_fatal_latches() -> None:
    """An empty prefix hashes correctly and pre-existing failures suppress writes."""

    _load_native()
    indices = torch.tensor([-1], dtype=torch.int64, device="cuda")
    count = torch.zeros((), dtype=torch.int64, device="cuda")
    runtime = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(runtime)
    digest = torch.full((32,), 99, dtype=torch.uint8, device="cuda")
    torch.ops.CAT.active_set_digest_out(indices, count, runtime, estimator, digest)
    assert bytes(digest.cpu().tolist()) == hashlib.sha256(b"").digest()
    for failed in (runtime, estimator):
        failed.fill_(42)
        digest.fill_(99)
        torch.ops.CAT.active_set_digest_out(indices, count, runtime, estimator, digest)
        assert failed.item() == 42
        assert digest.cpu().tolist() == [99] * 32
        failed.zero_()


@pytest.mark.parametrize("defect", ("indices_dtype", "count_shape", "digest_size", "overlap"))
def test_active_set_digest_rejects_metadata(defect: str) -> None:
    """Metadata and overlapping storage are rejected before any digest mutation."""

    _load_native()
    indices = torch.arange(8, dtype=torch.int64, device="cuda")
    count = torch.tensor(3, dtype=torch.int64, device="cuda")
    runtime = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros_like(runtime)
    digest = torch.full((32,), 99, dtype=torch.uint8, device="cuda")
    if defect == "indices_dtype":
        indices = indices.to(torch.int32)
    elif defect == "count_shape":
        count = count.reshape(1)
    elif defect == "digest_size":
        digest = digest[:-1]
    else:
        digest = indices.view(torch.uint8)[8:40]
    before = digest.clone()
    with pytest.raises(RuntimeError):
        torch.ops.CAT.active_set_digest_out(indices, count, runtime, estimator, digest)
    assert torch.equal(digest, before)
    assert runtime.item() == 0


@pytest.mark.parametrize("which", (0, 1))
def test_device_completion_preserves_first_failed_prefix(which: int) -> None:
    """Either sticky latch prevents later successful ordinal publication."""
    _load_native()
    statuses = [torch.zeros((), dtype=torch.int32, device="cuda") for _ in range(2)]
    completed, failed = torch.tensor(3, device="cuda"), torch.tensor(-1, device="cuda")
    statuses[which].fill_(73)
    torch.ops.CAT.commit_cat_step_out(*statuses, completed, failed, 4)
    torch.ops.CAT.commit_cat_step_out(*statuses, completed, failed, 5)
    torch.cuda.synchronize()
    assert completed.item() == 3
    assert failed.item() == 4
    assert statuses[which].item() == 73



_SCALAR_SCHEMAS = {
    "lowrank_observe_workspace_sizes":
        "CAT::lowrank_observe_workspace_sizes(int d, int r_max, int device_index) -> int[]",
}
_SCALAR_NUMERICAL_CASES = {
    "lowrank_observe_workspace_sizes": ((2, 0), (8, 3)),
}


# Each reference executes native arithmetic and checks it against fixed values or
# an independent PyTorch calculation. These names also document schema consumers.
_NUMERICAL_CASES = {
    "active_set_digest_out": ("self", "test_active_set_digest_matches_reference", ()),
    "publish_full_active_out": ("self", "_reference_full_active_publication", ()),
    "publish_counted_partition_out": ("self", "test_counted_publication_canonical_partition", ()),
    "publish_counted_partition_trusted_out": ("self", "test_counted_trusted_publication_canonical_partition", ()),
    "commit_cat_step_out": ("self", "test_device_completion_success", ()),
    "validate_exact_values_out": ("self", "_reference_missing_family", ("validate_exact_values_out",)),
    "prepare_exact_output_out": ("self", "_reference_missing_family", ("prepare_exact_output_out",)),
    "probe_cuda": ("self", "_reference_missing_family", ("probe_cuda",)),
    "compact_indexed_values_copy_out": ("self", "test_compact_copy_copies_valid_values", ()),
    "last_exact_query_compact_out": ("self", "_reference_temporal_query", ("last_exact_query_compact_out",)),
    "cumulative_mean_query_compact_out": ("self", "_reference_temporal_query", ("cumulative_mean_query_compact_out",)),
    "ema_query_compact_out": ("self", "_reference_temporal_query", ("ema_query_compact_out",)),
    "max_lookback_mean_query_compact_out": ("self", "_reference_temporal_query", ("max_lookback_mean_query_compact_out",)),
    "last_exact_observe_compact_out": ("self", "test_temporal_storage_and_numerical_contract", ("last_exact_observe_compact_out", "adjacent")),
    "cumulative_mean_observe_compact_out": ("self", "test_temporal_storage_and_numerical_contract", ("cumulative_mean_observe_compact_out", "adjacent")),
    "ema_observe_compact_out": ("self", "test_temporal_storage_and_numerical_contract", ("ema_observe_compact_out", "adjacent")),
    "warmup_mean_observe_compact_out": ("self", "test_temporal_storage_and_numerical_contract", ("warmup_mean_observe_compact_out", "adjacent")),
    "max_lookback_mean_observe_compact_out": ("self", "_reference_missing_family", ("max_lookback_mean_observe_compact_out",)),
    "history_svd_conditional_variance_out": ("self", "_reference_missing_family", ("history_svd_conditional_variance_out",)),
    "lowrank_query_checked_add_probe": ("self", "_reference_missing_family", ("lowrank_query_checked_add_probe",)),
    "lowrank_observe_active_compact_out": ("test_lowrank_math", "test_full_active_second_observation_matches_population_raw_aa", ()),
    "lowrank_observation_history_reset": ("self", "_reference_missing_family", ("lowrank_observation_history_reset",)),
    "lowrank_posterior_compact_values_out": ("test_lowrank_math", "test_posterior_query_matches_woodbury_reference_for_mean_and_variance", ()),
    "lowrank_variance_out": ("self", "test_variance_storage_and_numerical_contract", ("adjacent",)),
    "linear_selected_row_backward_values": ("test_linear_native", "test_linear_selected_row_backward_values_matches_cuda_dense_reference", ()),
    "linear_full_row_backward_values": ("test_linear_native", "test_linear_full_row_backward_values_matches_cuda_dense_reference", ()),
    "linear_selected_backward_values": ("self", "test_linear_families_storage_and_numerical_contract", ("linear_selected_backward_values", "adjacent")),
    "linear_all_active_backward_values": ("self", "_reference_missing_family", ("linear_all_active_backward_values",)),
    "linear_selected_input_adjoint_out": ("self", "_reference_missing_family", ("linear_selected_input_adjoint_out",)),
    "conv2d_selected_output_channel_backward_values": ("test_nonlinear_native_acquisition", "test_conv2d_selected_output_channel_backward_values_matches_cuda_autograd", ()),
    "conv2d_all_active_selected_backward_values": ("self", "_reference_missing_family", ("conv2d_all_active_selected_backward_values",)),
    "conv2d_input_adjoint_out": ("test_nonlinear_native_acquisition", "test_conv2d_input_adjoint_out_matches_cuda_autograd", ({"kernel_size": 3, "stride": 1, "padding": 1}, (2, 4, 4, 4))),
    "conv2d_selected_input_adjoint_out": ("test_nonlinear_native_acquisition", "test_conv2d_selected_input_adjoint_out_matches_dense_reference", ()),
    "conv_out_channel_ordinals_from_parameter_map_out": ("self", "_reference_missing_family", ("conv_out_channel_ordinals_from_parameter_map_out",)),
    "maxpool2d_adjoint_out": ("self", "_reference_missing_family", ("maxpool2d_adjoint_out",)),
    "maxpool2d_selected_adjoint_out": ("test_nonlinear_native_acquisition", "test_maxpool2d_selected_adjoint_out_matches_scatter_reference", ()),
    "batchnorm2d_selected_affine_backward_values": ("test_nonlinear_native_acquisition", "test_batchnorm2d_selected_affine_backward_values_matches_cuda_autograd", ((0, 2, 5),)),
    "batchnorm2d_all_active_backward_values": ("self", "_reference_missing_family", ("batchnorm2d_all_active_backward_values",)),
    "residual_block_forward_out": ("test_residual_native_kernels", "test_residual_forward_matches_training_batchnorm_and_running_variance", (0,)),
    "residual_block_forward_active_out": ("test_residual_native_kernels", "test_residual_active_forward_matches_training_batchnorm_and_running_variance", (0,)),
    "residual_block_backward_values_out": ("test_residual_native_kernels", "test_residual_backward_bn2_affine_and_input_match_dense_autograd", ()),
    "attention_head_backward_values_out": ("self", "test_linear_families_storage_and_numerical_contract", ("attention_head_backward_values_out", "adjacent")),
    "ffn_block_backward_values_out": ("self", "test_linear_families_storage_and_numerical_contract", ("ffn_block_backward_values_out", "adjacent")),
    "moe_route_pack_out": ("self", "test_moe_route_pack_ordering_and_counts", ()),
    "moe_route_activity_out": ("self", "test_moe_route_activity_reference", ()),
    "moe_merge_route_status_out": ("self", "test_moe_merge_route_status", ()),
    "moe_active_expert_backward_values_from_state_out": ("self", "test_linear_families_storage_and_numerical_contract", ("moe_active_expert_backward_values_from_state_out", "adjacent")),
    "embedding_selected_backward_values_out": ("self", "test_embedding_valid_selected_values_preserve_suffix", ()),
    "tied_embedding_backward_values_out": ("self", "test_tied_embedding_backward_values_matches_reference", ()),
    "seeded_dropout_out": ("self", "test_dropout_storage_and_numerical_contract", (False, "adjacent")),
    "seeded_dropout_backward_out": ("self", "test_dropout_storage_and_numerical_contract", (True, "adjacent")),
    "selector_select_out": ("test_nonlinear_native_acquisition", "test_selector_select_out_records_selected_mask_and_whole_unit_overshoot", ()),
    "selected_mean_energy_fraction_out": ("self", "_reference_missing_family", ("selected_mean_energy_fraction_out",)),
    "logical_stream_clip_begin_out": ("self", "test_clip_begin_mutable_state_contract", (False,)),
    "logical_segment_clip_sumsq_out": ("self", "_reference_missing_family", ("logical_segment_clip_sumsq_out",)),
    "logical_stream_clip_finalize_out": ("self", "test_clip_finalize_workspace_contract", ("valid",)),
    "sparse_segment_descriptor_out": ("self", "_reference_missing_family", ("sparse_segment_descriptor_out",)),
    "compact_indexed_sgd_update_trusted_": ("self", "test_sgd_storage_and_numerical_contract", ("adjacent",)),
    "compact_indexed_momentum_update_trusted_": ("test_optimiser_native", "test_native_momentum_logical_zero_decays_state_and_moves_coordinate", ()),
    "adam_prepare_step_": ("self", "_reference_missing_family", ("adam_prepare_step_",)),
    "compact_indexed_adamw_update_trusted_": ("test_optimiser_native", "test_native_adamw_materialised_matches_first_step", ()),
    "compact_indexed_adamw_update_with_second_moment_trusted_": ("test_optimiser_native", "test_native_conditional_adam_adds_variance_to_second_moment", ()),
}


# Numerical consumers are named in _NUMERICAL_CASES. Ordered arguments and scalar
# types are exercised by those references. _mutable_operands independently records
# CUDA state and error-path writes, including latches absent from earlier schemas.
# Adam application reads prepared step values. History reset preserves history rows.
_EXPECTED_SCHEMAS = (
    "CAT::active_set_digest_out(Tensor indices, Tensor count, Tensor(a!) runtime_status, Tensor estimator_status, Tensor(b!) digest) -> ()",
    "CAT::publish_full_active_out(Tensor trainable, Tensor full_descriptors, Tensor runtime_status, Tensor estimator_status, Tensor(a!) active, Tensor(b!) active_count, Tensor(c!) dormant_count, Tensor(d!) active_parameter, Tensor(e!) dormant_parameter, Tensor(f!) active_owner, Tensor(g!) dormant_owner, Tensor(h!) active_gradient, Tensor(i!) dormant_gradient, Tensor(j!) active_pack, Tensor(k!) dormant_pack, Tensor(l!)? mask, Tensor(m!)? operation_counts, Tensor(n!)? requested_mass, Tensor(o!)? selected_mass, Tensor(p!)? overshoot, int unit_count, int candidate_count) -> ()",
    "CAT::publish_counted_partition_out(Tensor input_indices, Tensor input_count, Tensor trainable, Tensor forced, Tensor parameter_starts, Tensor parameter_stops, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(n!) validation_scratch, Tensor(b!) active_out, Tensor(c!) dormant_out, Tensor(d!) active_count, Tensor(e!) dormant_count, Tensor(f!) active_parameter_descriptors, Tensor(g!) dormant_parameter_descriptors, Tensor(h!) active_owner_descriptors, Tensor(i!) dormant_owner_descriptors, Tensor(j!) active_forced_gradient_descriptors, Tensor(k!) dormant_forced_gradient_descriptors, Tensor(l!) active_exact_pack_descriptors, Tensor(m!) dormant_exact_pack_descriptors) -> ()",
    "CAT::publish_counted_partition_trusted_out(Tensor input_indices, Tensor input_count, Tensor trainable, Tensor forced, Tensor parameter_starts, Tensor parameter_stops, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(n!) validation_scratch, Tensor(b!) active_out, Tensor(c!) dormant_out, Tensor(d!) active_count, Tensor(e!) dormant_count, Tensor(f!) active_parameter_descriptors, Tensor(g!) dormant_parameter_descriptors, Tensor(h!) active_owner_descriptors, Tensor(i!) dormant_owner_descriptors, Tensor(j!) active_forced_gradient_descriptors, Tensor(k!) dormant_forced_gradient_descriptors, Tensor(l!) active_exact_pack_descriptors, Tensor(m!) dormant_exact_pack_descriptors) -> ()",
    "CAT::commit_cat_step_out(Tensor runtime_status, Tensor estimator_status, Tensor(a!) completed, Tensor(b!) first_failed, int step) -> ()",
    "CAT::validate_exact_values_out(Tensor exact_values, Tensor active_count, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status) -> ()",
    "CAT::prepare_exact_output_out(Tensor(a!) exact_values, Tensor fatal_selector_status, Tensor fatal_estimator_status) -> ()",
    "CAT::probe_cuda(Tensor(a!) device_token) -> ()",
    "CAT::compact_indexed_values_copy_out(Tensor source, Tensor indices, Tensor count, Tensor domain_size, Tensor(a!) values_out, Tensor(b!) device_status, Tensor(c!) first_failed_step, int global_step) -> ()",
    "CAT::last_exact_query_compact_out(Tensor values, Tensor observed, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()",
    "CAT::cumulative_mean_query_compact_out(Tensor values, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()",
    "CAT::ema_query_compact_out(Tensor values, Tensor observed, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()",
    "CAT::max_lookback_mean_query_compact_out(Tensor values, Tensor valid_count, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()",
    "CAT::last_exact_observe_compact_out(Tensor(a!) last_value, Tensor(b!) observed, Tensor A, Tensor active_count, Tensor g_A, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(d!) first_failed_step, int global_step) -> ()",
    "CAT::cumulative_mean_observe_compact_out(Tensor(a!) mean, Tensor(b!) count, Tensor A, Tensor active_count, Tensor g_A, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(d!) first_failed_step, int global_step) -> ()",
    "CAT::ema_observe_compact_out(Tensor(a!) ema, Tensor(b!) observed, Tensor A, Tensor active_count, Tensor g_A, float decay, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(d!) first_failed_step, int global_step) -> ()",
    "CAT::max_lookback_mean_observe_compact_out(Tensor(a!) history, Tensor(b!) running_sum, Tensor(c!) write_position, Tensor(d!) valid_count, Tensor A, Tensor active_count, Tensor g_A, int lookback, Tensor fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor(f!) first_failed_step, int global_step) -> ()",
    "CAT::warmup_mean_observe_compact_out(Tensor(a!) mean, Tensor A, Tensor active_count, Tensor g_A, int next_count) -> ()",
    "CAT::history_svd_conditional_variance_out(Tensor B, Tensor scaled_active_system_inverse, Tensor S, Tensor dormant_count, Tensor(a!) conditional_out) -> ()",
    "CAT::lowrank_query_checked_add_probe(Tensor(a!) flops_out, Tensor(b!) measurement_error, int field, int remaining, int addend) -> ()",
    "CAT::lowrank_observe_active_compact_out(Tensor(a!) mu, Tensor(b!) D, Tensor(c!) U_storage, Tensor(d!) factor_width, Tensor(e!) observation_count, Tensor(f!) observe_i64, Tensor(g!) observe_f64, Tensor(h!) history_count, Tensor(i!) history_pending_index, Tensor history_epoch, Tensor(k!) history_sequence_base, Tensor(l!) history_sequence, Tensor(m!) history_negative_rows, Tensor(n!) rank_projection_block_fidelity, Tensor fatal_selector_status, Tensor(o!) fatal_estimator_status, Tensor A, Tensor active_count, Tensor g_A, Tensor expected_warmup_observations, int r_max, float d_max, float eig_tol, float eig_abs_tol, float residual_abs_tol, float residual_rel_tol, Tensor(p!) operation_facts, Tensor(q!) flops_out, Tensor(r!) measurement_error, Tensor(s!) first_failed_step, int global_step, Tensor(t!) algorithm_workspace, Tensor(u!) solver_workspace) -> ()",
    "CAT::lowrank_observation_history_reset(Tensor(a!) history_count, Tensor(b!) history_pending_index, Tensor(c!) history_epoch, Tensor(d!) history_sequence_base, Tensor history_sequence, Tensor history_negative_rows, Tensor fatal_selector_status, Tensor(g!) fatal_estimator_status) -> ()",
    "CAT::lowrank_posterior_compact_values_out(Tensor D, Tensor U_storage, Tensor mu, Tensor factor_width, Tensor A, Tensor active_count, Tensor S, Tensor dormant_count, Tensor g_A, float projection_ridge, float d_min, float d_max, float symmetry_atol, float reference_rtol, int solve_failure_policy, float jitter_initial, float jitter_multiplier, float jitter_max, float condition_warn, float condition_fail, float solve_clamp_fraction_warn, float solve_clamp_fraction_fail, float cond_var_abs_tol, float cond_var_rel_tol, bool project_small_matrices, bool write_mean, bool write_conditional_variance, bool write_unconditional_variance, bool write_conditional_trace, bool write_unconditional_trace, bool write_rb_gain, Tensor(a!) mean_out, Tensor(b!) conditional_out, Tensor(c!) unconditional_out, Tensor(d!) query_i64, Tensor(e!) query_f64, Tensor fatal_selector_status, Tensor(f!) fatal_estimator_status, Tensor(g!) operation_facts, Tensor(h!) flops_out, Tensor(i!) measurement_error, Tensor(j!) first_failed_step, int global_step, Tensor(k!) algorithm_workspace, Tensor(l!) solver_workspace) -> ()",
    "CAT::lowrank_variance_out(Tensor diagonal, Tensor factor, Tensor factor_width, Tensor(b!) fatal_estimator_status, Tensor fatal_selector_status, Tensor(a!) variance_out) -> ()",
    "CAT::linear_selected_row_backward_values(Tensor input_flat, Tensor logits, Tensor target, Tensor(a!) residual_workspace, Tensor active_indices, Tensor active_count, Tensor(c!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(b!) values_out) -> ()",
    "CAT::linear_full_row_backward_values(Tensor input_flat, Tensor logits, Tensor target, Tensor(a!) residual_workspace, Tensor(c!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(b!) values_out) -> ()",
    "CAT::linear_selected_backward_values(Tensor input, Tensor grad_output, Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, Tensor(b!) fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::linear_all_active_backward_values(Tensor input, Tensor grad_output, int coordinate_count, int weight_start, int bias_start, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::linear_selected_input_adjoint_out(Tensor grad_output, Tensor weight_full, Tensor selected_channel_ordinals, Tensor selected_channel_count, int input_features, int output_features, Tensor(b!) fatal_selector_status, Tensor(a!) output_compact) -> ()",
    "CAT::conv2d_selected_output_channel_backward_values(Tensor input, Tensor grad_output, Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int out_channels, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::conv2d_all_active_selected_backward_values(Tensor input, Tensor grad_output, Tensor weight, int coordinate_count, int weight_start, int bias_start, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::conv2d_input_adjoint_out(Tensor grad_output, Tensor weight, int output_n, int output_c, int output_h, int output_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()",
    "CAT::conv2d_selected_input_adjoint_out(Tensor grad_output_selected, Tensor weight_selected, Tensor selected_channels, int input_n, int input_c, int input_h, int input_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, int out_channels, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()",
    "CAT::conv_out_channel_ordinals_from_parameter_map_out(Tensor active_indices, Tensor active_count, Tensor conv2_weight_starts, Tensor conv2_weight_stops, Tensor conv2_bias_starts, Tensor conv2_bias_stops, Tensor classifier_segment_starts, Tensor classifier_segment_stops, Tensor forced_span_starts, Tensor forced_span_stops, Tensor total_coordinate_bound, Tensor(a!) selected_channel_ordinals, Tensor(b!) selected_channel_count, Tensor(c!) fatal_selector_status) -> ()",
    "CAT::maxpool2d_adjoint_out(Tensor grad_output, Tensor indices, int output_n, int output_c, int output_h, int output_w, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()",
    "CAT::maxpool2d_selected_adjoint_out(Tensor grad_output_selected, Tensor indices_selected, Tensor selected_channels, int input_n, int input_c, int input_h, int input_w, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()",
    "CAT::batchnorm2d_selected_affine_backward_values(Tensor input, Tensor grad_output, Tensor mean, Tensor invstd, Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int channels, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::batchnorm2d_all_active_backward_values(Tensor input, Tensor grad_output, Tensor weight, Tensor save_mean, Tensor save_invstd, Tensor reserve, int coordinate_count, int weight_start, int bias_start, int channels, float epsilon, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> Tensor",
    "CAT::residual_block_forward_out(Tensor input, Tensor active_mask, int site_ordinal, Tensor element_count, Tensor conv1_weight, Tensor bn1_weight, Tensor bn1_bias, Tensor(a!) bn1_running_mean, Tensor(b!) bn1_running_var, Tensor conv2_weight, Tensor bn2_weight, Tensor bn2_bias, Tensor(c!) bn2_running_mean, Tensor(d!) bn2_running_var, float bn_eps, float bn_momentum, Tensor(e!) output, Tensor(f!) conv1_state, Tensor(g!) bn1_state, Tensor(h!) relu1_state, Tensor(i!) conv2_state, Tensor(j!) bn2_state, Tensor(k!) add_state, Tensor(l!) bn1_batch_stats, Tensor(m!) bn2_batch_stats, Tensor(n!) fatal_status) -> ()",
    "CAT::residual_block_forward_active_out(Tensor input, Tensor active_mask, int site_ordinal, Tensor element_count, Tensor conv1_weight, Tensor bn1_weight, Tensor bn1_bias, Tensor(a!) bn1_running_mean, Tensor(b!) bn1_running_var, Tensor conv2_weight, Tensor bn2_weight, Tensor bn2_bias, Tensor(c!) bn2_running_mean, Tensor(d!) bn2_running_var, float bn_eps, float bn_momentum, Tensor(e!) output, Tensor(f!) conv1_state, Tensor(g!) bn1_state, Tensor(h!) relu1_state, Tensor(i!) conv2_state, Tensor(j!) bn2_state, Tensor(k!) add_state, Tensor(l!) bn1_batch_stats, Tensor(m!) bn2_batch_stats, Tensor(n!) fatal_status) -> ()",
    "CAT::residual_block_backward_values_out(Tensor grad_output, Tensor input, Tensor active_mask, int site_ordinal, Tensor element_count, Tensor conv1_weight, Tensor conv2_weight, Tensor bn1_weight, Tensor bn2_weight, Tensor conv1_state, Tensor bn1_state, Tensor relu1_state, Tensor conv2_state, Tensor bn2_state, Tensor add_state, Tensor bn1_batch_stats, Tensor bn2_batch_stats, Tensor active_indices, Tensor active_count, int coordinate_count, int conv1_weight_start, int conv2_weight_start, int bn1_weight_start, int bn1_bias_start, int bn2_weight_start, int bn2_bias_start, Tensor(d!) backward_workspace, Tensor(e!) reduction_workspace, Tensor(a!) input_grad, Tensor(b!) values_out, Tensor(c!) fatal_selector_status, Tensor fatal_estimator_status) -> ()",
    "CAT::attention_head_backward_values_out(Tensor input, Tensor grad_output, Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::ffn_block_backward_values_out(Tensor input, Tensor grad_output, Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::moe_route_activity_out(Tensor pre_indices, Tensor post_indices, Tensor(a!) activity_out, Tensor(b!) fatal_selector_status) -> ()",
    "CAT::moe_merge_route_status_out(Tensor route_status, Tensor(a!) update_guard) -> ()",
    "CAT::moe_route_pack_out(Tensor top_indices, Tensor(a!) positions_out, Tensor(b!) ranks_out, Tensor(c!) counts_out, Tensor(d!) fatal_selector_status) -> ()",
    "CAT::moe_active_expert_backward_values_from_state_out(Tensor input, Tensor grad_output, Tensor active_indices, Tensor active_count, Tensor route_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()",
    "CAT::embedding_selected_backward_values_out(Tensor row_ids, Tensor selected_grad_output, Tensor selected_tiles, Tensor active_indices, Tensor active_count, int weight_start, int row_count, int embedding_dim, Tensor(a!) fatal_status, Tensor(b!) values_out) -> ()",
    "CAT::tied_embedding_backward_values_out(Tensor logits_adjoint, Tensor final_norm, Tensor hidden_adjoint, Tensor token_ids, Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int row_count, int embedding_dim, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(b!) values_out) -> ()",
    "CAT::seeded_dropout_out(Tensor input, float probability, int seed, Tensor element_count, Tensor(a!) fatal_status, Tensor(b!) mask_out, Tensor(c!) output_out) -> ()",
    "CAT::seeded_dropout_backward_out(Tensor grad_output, Tensor mask, float probability, Tensor element_count, Tensor(a!) fatal_status, Tensor(b!) grad_input_out) -> ()",
"CAT::selector_select_out(Tensor trainable, Tensor forced, Tensor candidates, Tensor candidate_unit_ids, Tensor unit_offsets, Tensor unit_indices, Tensor unit_costs, Tensor unit_strata, Tensor parameter_starts, Tensor parameter_stops, Tensor variance, int selector_mode, int stratum_count, int minimum_per_stratum, int candidate_budget, int selector_seed, int cyclic_step, Tensor(a!) fatal_status, Tensor fatal_estimator_status, Tensor(b!) active_out, Tensor(c!) dormant_out, Tensor(d!) active_count, Tensor(e!) dormant_count, Tensor(f!) unit_scores, Tensor(g!) unit_keys, Tensor(h!) unit_order, Tensor(i!) selected_unit_mask, Tensor(j!) operation_counts, Tensor(k!) requested_variance_mass, Tensor(l!) selected_variance_mass, Tensor(m!) whole_unit_overshoot, Tensor(n!) active_parameter_descriptors, Tensor(o!) dormant_parameter_descriptors, Tensor(p!) active_owner_descriptors, Tensor(q!) dormant_owner_descriptors, Tensor(r!) active_forced_gradient_descriptors, Tensor(s!) dormant_forced_gradient_descriptors, Tensor(t!) active_exact_pack_descriptors, Tensor(u!) dormant_exact_pack_descriptors, Tensor(v!) active_schedule_digest_state, Tensor(w!) scan_block_sums, Tensor(x!) scan_block_offsets) -> ()",
    "CAT::selected_mean_energy_fraction_out(Tensor active_indices, Tensor active_count, Tensor exact_values, Tensor candidate_indices, Tensor dormant_means, Tensor dormant_count, Tensor(e!) fatal_selector_status, Tensor(f!) fatal_estimator_status, Tensor(a!) fraction_out, Tensor(b!) applicable_out) -> ()",
    "CAT::logical_stream_clip_begin_out(Tensor fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) clip_partial_sums, Tensor(b!) clip_scale_active, Tensor(c!) clip_scale_dormant, Tensor(d!) physical_norm_flops) -> ()",
    "CAT::logical_segment_clip_sumsq_out(Tensor parameter, Tensor global_indices, Tensor values, int param_start, int param_end, float coupled_weight_decay, bool logical_zero, Tensor segment_descriptor, int segment_id, int partial_slot, Tensor fatal_selector_status, Tensor(d!) fatal_estimator_status, Tensor(a!) clip_partial_sums, Tensor(b!) workspace, Tensor(c!) physical_norm_flops) -> ()",
    "CAT::logical_stream_clip_finalize_out(float grad_clip_norm, int grad_clip_scope, Tensor fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor clip_partial_sums, Tensor(a!) clip_scale_active, Tensor(b!) clip_scale_dormant, Tensor(c!) workspace, Tensor(d!) physical_norm_flops) -> ()",
    "CAT::sparse_segment_descriptor_out(Tensor indices, Tensor count, Tensor parameter_starts, Tensor parameter_stops, Tensor(b!) fatal_selector_status, Tensor(a!) segment_descriptor) -> ()",
    "CAT::compact_indexed_sgd_update_trusted_(Tensor(a!) param, Tensor global_indices, Tensor update, int param_start, int param_end, float lr, float weight_decay, Tensor clip_scale, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor segment_descriptor, int segment_id, bool logical_zero) -> Tensor(a!)",
    "CAT::compact_indexed_momentum_update_trusted_(Tensor(a!) param, Tensor(b!) momentum_buf, Tensor global_indices, Tensor update, int param_start, int param_end, float lr, float momentum, float weight_decay, Tensor clip_scale, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor segment_descriptor, int segment_id, bool logical_zero) -> Tensor(a!)",
    "CAT::adam_prepare_step_(Tensor(a!) step, Tensor group_membership, int group_count, float beta1, float beta2, Tensor(b!) denominators, int expected_step, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status) -> ()",
    "CAT::compact_indexed_adamw_update_trusted_(Tensor(a!) param, Tensor(b!) exp_avg, Tensor(c!) exp_avg_sq, Tensor step, Tensor denominators, Tensor global_indices, Tensor update, int param_start, int param_end, float lr, float weight_decay, float beta1, float beta2, float eps, Tensor clip_scale, Tensor fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor segment_descriptor, int segment_id, bool logical_zero) -> Tensor(a!)",
    "CAT::compact_indexed_adamw_update_with_second_moment_trusted_(Tensor(a!) param, Tensor(b!) exp_avg, Tensor(c!) exp_avg_sq, Tensor step, Tensor denominators, Tensor global_indices, Tensor update, Tensor conditional_variance, int param_start, int param_end, float lr, float weight_decay, float beta1, float beta2, float eps, Tensor clip_scale, Tensor fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor segment_descriptor, int segment_id, bool logical_zero) -> Tensor(a!)",
)


@pytest.mark.parametrize("expected", _EXPECTED_SCHEMAS, ids=lambda schema: schema.split("(")[0])
def test_actual_exported_signature_matches_release_contract(expected: str) -> None:
    """Compare argument order, types, defaults, returns and alias annotations with the release API."""
    _load_native()
    wanted = torch._C.parse_schema(expected)
    actual = torch._C._dispatch_find_schema_or_throw(wanted.name, wanted.overload_name).schema()
    assert str(actual) == str(wanted)
    assert torch._C._dispatch_has_kernel_for_dispatch_key(wanted.name, "CUDA")


def _prepared_binary_exists() -> bool:
    """Return whether the current checkout has one usable prepared binary."""

    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    if not root.is_dir():
        return False
    for manifest_path in root.rglob("cat_lowrank_native.identity.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            binary = Path(manifest["binary_path"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if binary.is_file():
            return True
    return False


def _load_native() -> None:
    """Require a prepared binary and CUDA for every native acceptance case."""

    if not _prepared_binary_exists():
        pytest.fail("native operand tests require a prepared identity manifest")
    if not torch.cuda.is_available():
        pytest.fail("native operand tests require CUDA")
    build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))


def test_compact_copy_rejects_vector_shaped_count_before_launch() -> None:
    """A one-element vector is not accepted as the compact-copy count control."""

    _load_native()
    source = torch.arange(8, dtype=torch.float32, device="cuda")
    indices = torch.arange(8, dtype=torch.int64, device="cuda")
    count = torch.zeros(1, dtype=torch.int64, device="cuda")
    domain_size = torch.tensor(8, dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    first_failed_step = torch.full((), -1, dtype=torch.int64, device="cuda")

    with pytest.raises(RuntimeError, match="count.*(zero-dimensional|incorrect rank)"):
        torch.ops.CAT.compact_indexed_values_copy_out(
            source, indices, count, domain_size, values_out, status, first_failed_step, 0
        )

    torch.cuda.synchronize()
    torch.testing.assert_close(values_out, torch.full_like(source, -7.0))


def test_compact_copy_rejects_overlapping_mutable_ranges() -> None:
    """Overlapping source and output slices are rejected before the CUDA launch."""

    _load_native()
    storage = torch.arange(10, dtype=torch.float32, device="cuda")
    source = storage[:8]
    values_out = storage[2:]
    indices = torch.arange(8, dtype=torch.int64, device="cuda")
    count = torch.tensor(4, dtype=torch.int64, device="cuda")
    domain_size = torch.tensor(8, dtype=torch.int64, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    first_failed_step = torch.full((), -1, dtype=torch.int64, device="cuda")

    with pytest.raises(RuntimeError, match="source.*values_out|values_out.*source"):
        torch.ops.CAT.compact_indexed_values_copy_out(
            source, indices, count, domain_size, values_out, status, first_failed_step, 0
        )


def test_compact_copy_zero_count_does_not_read_indices() -> None:
    """A valid zero count leaves output unchanged even with invalid index storage."""

    _load_native()
    source = torch.arange(4, dtype=torch.float32, device="cuda")
    indices = torch.full((4,), -1, dtype=torch.int64, device="cuda")
    count = torch.tensor(0, dtype=torch.int64, device="cuda")
    domain_size = torch.tensor(4, dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.tensor(0, dtype=torch.int32, device="cuda")
    first_failed_step = torch.tensor(-1, dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_values_copy_out(
        source, indices, count, domain_size, values_out, status, first_failed_step, 12
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(values_out, torch.full_like(source, -7.0))
    assert int(status.item()) == 0
    assert int(first_failed_step.item()) == -1


def _assert_rejected_unchanged(op: str, args: dict[str, Any], left: str, right: str,
                               backing: torch.Tensor) -> None:
    """Reject conflicting operands and preserve their backing bytes and all tensor state."""
    snapshots = {name: value.clone() for name, value in args.items() if isinstance(value, torch.Tensor)}
    before = backing.view(torch.uint8).clone()
    with pytest.raises(RuntimeError, match=rf"{left}.*{right}|{right}.*{left}"):
        getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    assert torch.equal(backing.view(torch.uint8), before)
    for name, expected in snapshots.items():
        assert torch.equal(args[name].reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)), name


def _embedding_args() -> dict[str, Any]:
    """Return valid two-row selected embedding operands with a poisoned unused suffix."""
    return dict(row_ids=torch.tensor([0, 1], device="cuda"),
                selected_grad_output=torch.tensor([[2., 3.], [5., 7.]], device="cuda"),
                selected_tiles=torch.tensor([0, 1], device="cuda"),
                active_indices=torch.tensor([0, 3, -1, -1], device="cuda"),
                active_count=torch.tensor(2, device="cuda"), weight_start=0, row_count=2,
                embedding_dim=2, fatal_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                values_out=torch.full((4,), -19., device="cuda"))


@pytest.mark.parametrize("operand", ("row_ids", "selected_grad_output", "selected_tiles", "active_indices", "active_count"))
@pytest.mark.parametrize("offset", (0, 1))
def test_embedding_status_rejects_dtype_view_alias(operand: str, offset: int) -> None:
    """Status cannot write any input bytes, including an interior differing-dtype address."""
    _load_native()
    args = _embedding_args()
    backing = args[operand].reshape(-1)
    args["fatal_status"] = backing.view(torch.int32)[offset].reshape(())
    _assert_rejected_unchanged("embedding_selected_backward_values_out", args, operand, "fatal_status", backing)


def test_embedding_valid_selected_values_preserve_suffix() -> None:
    """The real embedding operation writes only the selected prefix."""
    _load_native()
    args = _embedding_args()
    torch.ops.CAT.embedding_selected_backward_values_out(*args.values())
    torch.cuda.synchronize()
    torch.testing.assert_close(args["values_out"], torch.tensor([2., 7., -19., -19.], device="cuda"))
    assert args["fatal_status"].item() == 0


def test_tied_embedding_backward_values_matches_reference() -> None:
    """The fused tied-head and lookup gradient matches the fixed-order reference."""
    _load_native()
    logits_adjoint = torch.tensor([[1.25, -2.0], [0.5, 3.0], [-1.5, 2.25]],
                                  dtype=torch.float32, device="cuda")
    final_norm = torch.tensor([[2.0, 0.25], [-1.0, 3.5], [0.75, -2.0]],
                              dtype=torch.float32, device="cuda")
    hidden_adjoint = torch.tensor([[4.0, -0.5], [1.5, 2.0], [-3.0, 0.75]],
                                  dtype=torch.float32, device="cuda")
    token_ids = torch.tensor([0, 1, 0], dtype=torch.int64, device="cuda")
    active_indices = torch.tensor([0, 3, 7, -1], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(3, dtype=torch.int64, device="cuda")
    fatal_status = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator_status = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((4,), -19.0, dtype=torch.float32, device="cuda")

    torch.ops.CAT.tied_embedding_backward_values_out(
        logits_adjoint, final_norm, hidden_adjoint, token_ids, active_indices, active_count,
        8, 0, 2, 2, fatal_status, fatal_estimator_status, values_out)
    torch.cuda.synchronize()

    expected = values_out.new_full((4,), -19.0)
    for ordinal, coordinate in enumerate(active_indices[:3].tolist()):
        row, column = divmod(coordinate, 2)
        if row < 2:
            output_head = sum(logits_adjoint[t, row] * final_norm[t, column] for t in range(3))
            lookup = sum(hidden_adjoint[t, column] for t in range(3) if int(token_ids[t]) == row)
            expected[ordinal] = output_head + lookup
    torch.testing.assert_close(values_out, expected, rtol=0.0, atol=0.0)
    assert fatal_status.item() == 0

    repeated = values_out.clone().fill_(-19.0)
    torch.ops.CAT.tied_embedding_backward_values_out(
        logits_adjoint, final_norm, hidden_adjoint, token_ids, active_indices, active_count,
        8, 0, 2, 2, fatal_status, fatal_estimator_status, repeated)
    torch.cuda.synchronize()
    torch.testing.assert_close(repeated, values_out, rtol=0.0, atol=0.0)


_RESIDUAL_MUTABLE = ("bn1_running_mean", "bn1_running_var", "bn2_running_mean", "bn2_running_var",
                     "output", "conv1_state", "bn1_state", "relu1_state", "conv2_state", "bn2_state",
                     "add_state", "bn1_batch_stats", "bn2_batch_stats", "fatal_status")


def _residual_args() -> dict[str, Any]:
    """Return a two-channel identity residual case with zero convolution weights."""
    def floats(shape: tuple[int, ...], value: float = 0.) -> torch.Tensor:
        """Allocate one FP32 CUDA operand with the required shape."""
        return torch.full(shape, value, dtype=torch.float32, device="cuda")
    args = dict(input=floats((2, 2, 2, 2), 1.), active_mask=floats((5,), 1.), site_ordinal=0,
                element_count=torch.tensor(2, device="cuda"), conv1_weight=floats((2, 2, 3, 3)),
                bn1_weight=floats((2,), 1.), bn1_bias=floats((2,)), bn1_running_mean=floats((2,)),
                bn1_running_var=floats((2,), 1.), conv2_weight=floats((2, 2, 3, 3)),
                bn2_weight=floats((2,), 1.), bn2_bias=floats((2,)), bn2_running_mean=floats((2,)),
                bn2_running_var=floats((2,), 1.), bn_eps=1e-5, bn_momentum=.1)
    args.update({name: floats((2, 2, 2, 2), -19.) for name in _RESIDUAL_MUTABLE[4:11]})
    args.update(bn1_batch_stats=floats((4,), -23.), bn2_batch_stats=floats((4,), -23.),
                fatal_status=torch.zeros((), dtype=torch.int32, device="cuda"))
    return args


@pytest.mark.parametrize(("left", "right"), tuple(combinations(_RESIDUAL_MUTABLE, 2)))
@pytest.mark.parametrize("offset", (0, 1))
def test_residual_forward_rejects_every_mutable_pair(left: str, right: str, offset: int) -> None:
    """Every pair of residual writes must reject identical and interior shared storage."""
    _load_native()
    args = _residual_args()
    lhs, rhs = args[left], args[right]
    backing = torch.zeros(max(lhs.numel(), rhs.numel() + offset), device="cuda")
    args[left] = backing[:lhs.numel()].view(lhs.dtype).reshape(lhs.shape)
    args[right] = backing[offset:offset + rhs.numel()].view(rhs.dtype).reshape(rhs.shape)
    _assert_rejected_unchanged("residual_block_forward_out", args, left, right, backing)


def test_residual_forward_accepts_adjacent_state_views() -> None:
    """Disjoint slices of one allocation preserve the actual residual numerical result."""
    _load_native()
    args = _residual_args()
    backing = torch.full((32,), -19., device="cuda")
    args["conv1_state"] = backing[:16].reshape(2, 2, 2, 2)
    args["bn1_state"] = backing[16:].reshape(2, 2, 2, 2)
    torch.ops.CAT.residual_block_forward_out(*args.values())
    torch.cuda.synchronize()
    torch.testing.assert_close(args["output"], args["input"])
    assert args["fatal_status"].item() == 0
    torch.testing.assert_close(args["bn1_running_var"], torch.full((2,), .9, device="cuda"))


_LINEAR_OPS = ("linear_selected_backward_values", "attention_head_backward_values_out",
               "ffn_block_backward_values_out", "moe_active_expert_backward_values_from_state_out")


@pytest.mark.parametrize("op", _LINEAR_OPS)
@pytest.mark.parametrize("layout", ("identical", "overlap", "adjacent"))
def test_linear_families_storage_and_numerical_contract(op: str, layout: str) -> None:
    """Selected linear families reject overlap and execute valid adjacent views numerically."""
    _load_native()
    backing = torch.arange(1., 9., device="cuda")
    offset = {"identical": 0, "overlap": 1, "adjacent": 4}[layout]
    args = dict(input=backing[:4].reshape(2, 2), grad_output=torch.ones((2, 2), device="cuda"),
                active_indices=torch.tensor([0, 1, 2, 3], device="cuda"),
                active_count=torch.tensor(4, device="cuda"), weight_start=0, bias_start=4,
                out_features=2, in_features=2, has_bias=False,
                fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                values_out=backing[offset:offset + 4])
    if op == "linear_selected_backward_values":
        args = {
                "input": args["input"],
                "grad_output": args["grad_output"],
                "active_indices": args["active_indices"],
                "active_count": args["active_count"],
                "coordinate_count": int(backing.numel()),
                "weight_start": args["weight_start"],
                "bias_start": args["bias_start"],
                "out_features": args["out_features"],
                "in_features": args["in_features"],
                "has_bias": args["has_bias"],
                "fatal_selector_status": args["fatal_selector_status"],
                "fatal_estimator_status": torch.zeros((), dtype=torch.int32, device="cuda"),
                "values_out": args["values_out"],
                }
    elif op == "moe_active_expert_backward_values_from_state_out":
        args = {**{name: args[name] for name in ("input", "grad_output", "active_indices", "active_count")},
                "route_count": torch.tensor(2, dtype=torch.int64, device="cuda"),
                "coordinate_count": int(backing.numel()),
                **{name: args[name] for name in ("weight_start", "bias_start", "out_features", "in_features",
                                                  "has_bias", "fatal_selector_status")},
                "fatal_estimator_status": torch.zeros((), dtype=torch.int32, device="cuda"),
                "values_out": args["values_out"]}
    else:
        args = {**{name: args[name] for name in ("input", "grad_output", "active_indices", "active_count")},
                "coordinate_count": int(backing.numel()),
                **{name: args[name] for name in ("weight_start", "bias_start", "out_features", "in_features",
                                                  "has_bias", "fatal_selector_status")},
                "fatal_estimator_status": torch.zeros((), dtype=torch.int32, device="cuda"),
                "values_out": args["values_out"]}
    if layout != "adjacent":
        _assert_rejected_unchanged(op, args, "input", "values_out", backing)
        return
    getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    torch.testing.assert_close(args["values_out"], torch.tensor([4., 6., 4., 6.], device="cuda"))
    assert args["fatal_selector_status"].item() == 0


@pytest.mark.parametrize("defect", ("dtype", "cpu", "stride", "scalar", "capacity"))
def test_embedding_rejects_bad_metadata_without_mutation(defect: str) -> None:
    """Embedding metadata rejection occurs before any output or status change."""
    _load_native()
    args = _embedding_args()
    if defect == "dtype":
        args["row_ids"] = args["row_ids"].to(torch.int32)
    elif defect == "cpu":
        args["row_ids"] = args["row_ids"].cpu()
    elif defect == "stride":
        args["selected_grad_output"] = torch.ones((2, 4), device="cuda")[:, ::2]
    elif defect == "scalar":
        args["active_count"] = args["active_count"].reshape(1)
    else:
        args["values_out"] = args["values_out"][:1]
    before = args["values_out"].clone()
    with pytest.raises(RuntimeError):
        torch.ops.CAT.embedding_selected_backward_values_out(*args.values())
    torch.cuda.synchronize()
    assert torch.equal(args["values_out"], before)
    assert args["fatal_status"].item() == 0


@pytest.mark.parametrize("backward", (False, True))
@pytest.mark.parametrize("layout", ("identical", "overlap", "adjacent"))
def test_dropout_storage_and_numerical_contract(backward: bool, layout: str) -> None:
    """Both dropout directions reject aliased output and accept disjoint views."""
    _load_native()
    backing = torch.arange(1., 9., device="cuda")
    offset = {"identical": 0, "overlap": 1, "adjacent": 4}[layout]
    count = torch.tensor(4, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    if backward:
        op = "seeded_dropout_backward_out"
        left, right = "grad_output", "grad_input_out"
        args = dict(grad_output=backing[:4], mask=torch.ones(4, dtype=torch.uint8, device="cuda"),
                    probability=0., element_count=count, fatal_status=status, grad_input_out=backing[offset:offset + 4])
    else:
        op = "seeded_dropout_out"
        left, right = "input", "output_out"
        args = dict(input=backing[:4], probability=0., seed=7, element_count=count, fatal_status=status,
                    mask_out=torch.zeros(4, dtype=torch.uint8, device="cuda"), output_out=backing[offset:offset + 4])
    if layout != "adjacent":
        _assert_rejected_unchanged(op, args, left, right, backing)
        return
    getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    torch.testing.assert_close(args[right], torch.tensor([1., 2., 3., 4.], device="cuda"))
    assert status.item() == 0


@pytest.mark.parametrize("op", ("last_exact_observe_compact_out", "cumulative_mean_observe_compact_out",
                               "ema_observe_compact_out", "warmup_mean_observe_compact_out"))
@pytest.mark.parametrize("layout", ("identical", "overlap", "adjacent"))
def test_temporal_storage_and_numerical_contract(op: str, layout: str) -> None:
    """Temporal updates preserve unselected state and reject overlapping compact gradients."""
    _load_native()
    backing = torch.zeros(8, device="cuda")
    offset = {"identical": 0, "overlap": 1, "adjacent": 4}[layout]
    name = {"last_exact_observe_compact_out": "last_value", "ema_observe_compact_out": "ema"}.get(op, "mean")
    args = {name: backing[:4]}
    if op == "cumulative_mean_observe_compact_out":
        args["count"] = torch.zeros(4, dtype=torch.int64, device="cuda")
    elif op != "warmup_mean_observe_compact_out":
        args["observed"] = torch.zeros(4, dtype=torch.bool, device="cuda")
    args.update(A=torch.tensor([0, 2, -1, -1], device="cuda"), n_A=torch.tensor(2, device="cuda"),
                g_A=backing[offset:offset + 4])
    args["g_A"][:2] = torch.tensor([2., 6.], device="cuda")
    if op == "ema_observe_compact_out":
        args["decay"] = .5
    elif op == "warmup_mean_observe_compact_out":
        args["next_count"] = 1
    if op != "warmup_mean_observe_compact_out":
        args.update(fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                    fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                    first_failed_step=torch.full((), -1, dtype=torch.int64, device="cuda"), global_step=0)
    if layout != "adjacent":
        _assert_rejected_unchanged(op, args, name, "g_A", backing)
        return
    getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    torch.testing.assert_close(args[name], torch.tensor([2., 0., 6., 0.], device="cuda"))


@pytest.mark.parametrize("layout", ("identical", "overlap", "adjacent"))
def test_variance_storage_and_numerical_contract(layout: str) -> None:
    """Variance output cannot overwrite covariance input, including interior slices."""
    _load_native()
    backing = torch.ones(8, device="cuda")
    offset = {"identical": 0, "overlap": 1, "adjacent": 4}[layout]
    args = dict(diagonal=backing[:4], factor=torch.full((4, 1), 2., device="cuda"),
                factor_width=torch.tensor(1, dtype=torch.int32, device="cuda"),
                fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                variance_out=backing[offset:offset + 4])
    if layout != "adjacent":
        _assert_rejected_unchanged("lowrank_variance_out", args, "diagonal", "variance_out", backing)
        return
    torch.ops.CAT.lowrank_variance_out(*args.values())
    torch.cuda.synchronize()
    torch.testing.assert_close(args["variance_out"], torch.full((4,), 5., device="cuda"))


@pytest.mark.parametrize("layout", ("identical", "overlap", "adjacent"))
def test_sgd_storage_and_numerical_contract(layout: str) -> None:
    """SGD preserves its in-place return while rejecting compact values overlapping parameters."""
    _load_native()
    backing = torch.ones(8, device="cuda")
    offset = {"identical": 0, "overlap": 1, "adjacent": 4}[layout]
    args = dict(param=backing[:4], global_indices=torch.arange(4, device="cuda"),
                update=backing[offset:offset + 4], param_start=0, param_end=4, lr=.1, weight_decay=0.,
                clip_scale=torch.ones((), dtype=torch.float64, device="cuda"),
                fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                segment_descriptor=torch.tensor([[0, 4]], device="cuda"), segment_id=0, logical_zero=False)
    if layout != "adjacent":
        _assert_rejected_unchanged("compact_indexed_sgd_update_trusted_", args, "param", "update", backing)
        return
    result = torch.ops.CAT.compact_indexed_sgd_update_trusted_(*args.values())
    torch.cuda.synchronize()
    assert result.data_ptr() == args["param"].data_ptr()
    torch.testing.assert_close(result, torch.full((4,), .9, device="cuda"))


@pytest.mark.parametrize("alias", (True, False))
def test_clip_begin_mutable_state_contract(alias: bool) -> None:
    """Clipping initialisation rejects shared scale outputs and accepts adjacent scalar storage."""
    _load_native()
    backing = torch.full((2,), -7., dtype=torch.float64, device="cuda")
    args = dict(fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                clip_partial_sums=torch.ones(4, dtype=torch.float64, device="cuda"),
                clip_scale_active=backing[0], clip_scale_dormant=backing[0 if alias else 1],
                physical_norm_flops=torch.zeros((), dtype=torch.int64, device="cuda"))
    if alias:
        _assert_rejected_unchanged("logical_stream_clip_begin_out", args, "clip_scale_active", "clip_scale_dormant", backing)
        return
    torch.ops.CAT.logical_stream_clip_begin_out(*args.values())
    torch.cuda.synchronize()
    assert args["clip_scale_active"].item() == 1.
    assert args["clip_scale_dormant"].item() == 1.
    assert torch.count_nonzero(args["clip_partial_sums"]).item() == 0


@pytest.mark.parametrize("defect", ("rank", "dtype"))
def test_residual_weight_metadata_rejected_before_mutation(defect: str) -> None:
    """Residual convolution weights reject invalid rank and dtype before shape access or launch."""
    _load_native()
    args = _residual_args()
    args["conv1_weight"] = (args["conv1_weight"].flatten() if defect == "rank"
                            else args["conv1_weight"].to(torch.float64))
    before = {name: args[name].clone() for name in _RESIDUAL_MUTABLE}
    with pytest.raises(RuntimeError, match="conv1_weight|rank four|dtype"):
        torch.ops.CAT.residual_block_forward_out(*args.values())
    torch.cuda.synchronize()
    for name, expected in before.items():
        assert torch.equal(args[name], expected), name


@pytest.mark.parametrize("defect", ("capacity", "alignment", "valid"))
def test_clip_finalize_workspace_contract(defect: str) -> None:
    """Clipping requires adequate aligned workspace and computes the expected scale when valid."""
    _load_native()
    workspace = torch.zeros(4097, dtype=torch.uint8, device="cuda")
    if defect == "capacity":
        workspace = workspace[:1]
    elif defect == "alignment":
        workspace = workspace[1:]
    else:
        workspace = workspace[:4096]
    args = dict(grad_clip_norm=1., grad_clip_scope=1,
                fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                clip_partial_sums=torch.tensor([4., 0.], dtype=torch.float64, device="cuda"),
                clip_scale_active=torch.full((), -7., dtype=torch.float64, device="cuda"),
                clip_scale_dormant=torch.full((), -7., dtype=torch.float64, device="cuda"),
                workspace=workspace, physical_norm_flops=torch.ones((), dtype=torch.int64, device="cuda"))
    if defect != "valid":
        before = {name: value.clone() for name, value in args.items() if isinstance(value, torch.Tensor)}
        with pytest.raises(RuntimeError, match="workspace"):
            torch.ops.CAT.logical_stream_clip_finalize_out(*args.values())
        torch.cuda.synchronize()
        for name, expected in before.items():
            assert torch.equal(args[name], expected), name
        return
    torch.ops.CAT.logical_stream_clip_finalize_out(*args.values())
    torch.cuda.synchronize()
    assert args["clip_scale_active"].item() == pytest.approx(1. / (2. + 1e-12))
    assert args["clip_scale_dormant"].item() == 1.
    assert args["physical_norm_flops"].item() == 3
    assert args["fatal_estimator_status"].item() == 0


def test_clip_finalize_zero_norm_returns_unit_scales() -> None:
    """A valid zero norm publishes unit active and dormant scales."""

    _load_native()
    args = dict(
        grad_clip_norm=1.0,
        grad_clip_scope=1,
        fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
        clip_partial_sums=torch.zeros(2, dtype=torch.float64, device="cuda"),
        clip_scale_active=torch.full((), -7.0, dtype=torch.float64, device="cuda"),
        clip_scale_dormant=torch.full((), -7.0, dtype=torch.float64, device="cuda"),
        workspace=torch.empty(4096, dtype=torch.uint8, device="cuda"),
        physical_norm_flops=torch.ones((), dtype=torch.int64, device="cuda"),
    )
    torch.ops.CAT.logical_stream_clip_finalize_out(*args.values())
    torch.cuda.synchronize()

    assert args["clip_scale_active"].item() == 1.0
    assert args["clip_scale_dormant"].item() == 1.0
    assert args["fatal_estimator_status"].item() == 0


@pytest.mark.parametrize("operation", ("observation", "posterior"))
def test_lowrank_full_mutable_matrix(operation: str) -> None:
    """Reuse the existing real lowrank fixture for the full direct mutable overlap matrix."""
    from tests.cat import test_lowrank_native as lowrank
    _load_native()
    if operation == "observation":
        lowrank.test_lowrank_observation_rejects_complete_writable_overlap_matrix()
    else:
        lowrank.test_lowrank_posterior_rejects_complete_writable_overlap_matrix()


def test_lowrank_direct_metadata_and_real_query_modes() -> None:
    """Existing direct tests exercise real lowrank metadata rejection and both valid output modes."""
    from tests.cat import test_lowrank_native as lowrank
    _load_native()
    lowrank.test_lowrank_observation_rejects_scalar_and_capacity_shapes_directly()
    lowrank.test_lowrank_observation_rejects_cpu_tensor_before_launch()
    lowrank.test_lowrank_posterior_native_guard_requires_aligned_solver_workspace()
    lowrank.test_lowrank_native_accepts_both_mean_buffer_modes()


@pytest.mark.parametrize("case", (
    "test_selector_select_out_records_selected_mask_and_whole_unit_overshoot",
    "test_conv2d_selected_output_channel_backward_values_matches_cuda_autograd",
    "test_conv2d_input_adjoint_out_rejects_bad_shape_and_device",
    "test_maxpool2d_adjoint_out_rejects_bad_inputs",
    "test_conv2d_selected_input_adjoint_out_matches_dense_reference",
    "test_maxpool2d_selected_adjoint_out_matches_scatter_reference",
    "test_maxpool2d_selected_adjoint_out_invalid_index_preserves_poison",
    "test_selected_adjoint_dispatch_rejects_host_or_transformed_inputs",
        "test_batchnorm2d_selected_affine_backward_values_matches_cuda_autograd",
    "test_nonlinear_native_acquisition_rejects_cpu_inputs",
    "test_conv2d_selected_output_channel_backward_values_rejects_impossible_geometry",
    "test_batchnorm2d_selected_affine_backward_values_rejects_malformed_descriptor",
))
def test_existing_direct_acquisition_contracts(case: str) -> None:
    """Run established real acquisition reference and rejection cases inside the native gate."""
    from tests.cat import test_nonlinear_native_acquisition as acquisition
    _load_native()
    target = getattr(acquisition, case)
    if case == "test_batchnorm2d_selected_affine_backward_values_matches_cuda_autograd":
        for selected_offsets in ((0, 2), (5,), (0, 2, 5)):
            target(selected_offsets)
    else:
        target()


@pytest.mark.parametrize("case", (
    "test_native_momentum_logical_zero_decays_state_and_moves_coordinate",
    "test_native_adamw_materialised_matches_first_step",
    "test_native_conditional_adam_adds_variance_to_second_moment",
    "test_native_update_noops_under_fatal_latch",
))
def test_existing_direct_optimiser_contracts(case: str) -> None:
    """Run established native optimiser numerical and sticky-latch checks in the acceptance gate."""
    from tests.cat import test_optimiser_native as optimiser
    _load_native()
    getattr(optimiser, case)()


@pytest.mark.parametrize("conditional", (False, True))
@pytest.mark.parametrize("offset", (0, 1))
def test_adam_moment_rejects_compact_update_alias(conditional: bool, offset: int) -> None:
    """Both Adam exports reject compact gradients overlapping writable first moments."""
    _load_native()
    backing = torch.zeros(4, device="cuda")
    args = dict(param=torch.ones(3, device="cuda"), exp_avg=backing[:3],
                exp_avg_sq=torch.zeros(3, device="cuda"), step=torch.ones((), dtype=torch.float64, device="cuda"),
                denominators=torch.tensor([.1, .01], dtype=torch.float64, device="cuda"),
                global_indices=torch.tensor([0, 2], device="cuda"), update=backing[offset:offset + 2])
    if conditional:
        args["conditional_variance"] = torch.ones(2, device="cuda")
    args.update(param_start=0, param_end=3, lr=.1, weight_decay=0., beta1=.9, beta2=.99, eps=1e-8,
                clip_scale=torch.ones((), dtype=torch.float64, device="cuda"),
                fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cuda"),
                segment_descriptor=torch.tensor([[0, 2]], device="cuda"), segment_id=0, logical_zero=False)
    op = "compact_indexed_adamw_update_with_second_moment_trusted_" if conditional else "compact_indexed_adamw_update_trusted_"
    _assert_rejected_unchanged(op, args, "exp_avg", "update", backing)


@pytest.mark.parametrize(
    ("count_value", "indices_value"),
    ((5, 0), (1, 4)),
)
def test_compact_copy_guard_preserves_status_and_output_on_invalid_metadata(
    count_value: int, indices_value: int
) -> None:
    """Invalid count or index records code 4 and preserves the output buffer."""

    _load_native()
    source = torch.arange(4, dtype=torch.float32, device="cuda")
    indices = torch.tensor([indices_value, 1, 2, 3], dtype=torch.int64, device="cuda")
    count = torch.tensor(count_value, dtype=torch.int64, device="cuda")
    domain_size = torch.tensor(4, dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.tensor(0, dtype=torch.int32, device="cuda")
    first_failed_step = torch.tensor(-1, dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_values_copy_out(
        source, indices, count, domain_size, values_out, status, first_failed_step, 12
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(values_out, torch.full_like(source, -7.0))
    assert int(status.item()) == 4
    assert int(first_failed_step.item()) == 12


def test_compact_copy_preserves_prior_status_and_first_failure() -> None:
    """A prior status and first-failure step remain unchanged on a later guard failure."""

    _load_native()
    source = torch.arange(4, dtype=torch.float32, device="cuda")
    indices = torch.tensor([4, 1, 2, 3], dtype=torch.int64, device="cuda")
    count = torch.tensor(1, dtype=torch.int64, device="cuda")
    domain_size = torch.tensor(4, dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.tensor(9, dtype=torch.int32, device="cuda")
    first_failed_step = torch.tensor(3, dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_values_copy_out(
        source, indices, count, domain_size, values_out, status, first_failed_step, 12
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(values_out, torch.full_like(source, -7.0))
    assert int(status.item()) == 9
    assert int(first_failed_step.item()) == 3


def test_compact_copy_copies_valid_values() -> None:
    """Valid counted indices copy the requested source values."""

    _load_native()
    source = torch.arange(4, dtype=torch.float32, device="cuda")
    indices = torch.tensor([3, 1, 0, 2], dtype=torch.int64, device="cuda")
    count = torch.tensor(3, dtype=torch.int64, device="cuda")
    domain_size = torch.tensor(4, dtype=torch.int64, device="cuda")
    values_out = torch.full_like(source, -7.0)
    status = torch.tensor(0, dtype=torch.int32, device="cuda")
    first_failed_step = torch.tensor(-1, dtype=torch.int64, device="cuda")

    torch.ops.CAT.compact_indexed_values_copy_out(
        source, indices, count, domain_size, values_out, status, first_failed_step, 12
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(values_out, torch.tensor([3.0, 1.0, 0.0, -7.0], device="cuda"))
    assert int(status.item()) == 0
    assert int(first_failed_step.item()) == -1


@pytest.mark.parametrize("scope", (1, 2))
def test_connected_clipping_exact_counts_and_scales(scope: int) -> None:
    """Begin, two-value reduction and finalisation record exactly five physical operations."""
    _load_native()
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = status.clone()
    partials = torch.full((2,), -7., dtype=torch.float64, device="cuda")
    active = torch.full((), -7., dtype=torch.float64, device="cuda")
    dormant = active.clone()
    flops = torch.tensor(19, device="cuda")
    workspace = torch.zeros(4096, dtype=torch.uint8, device="cuda")
    torch.ops.CAT.logical_stream_clip_begin_out(status, estimator_status, partials, active, dormant, flops)
    assert partials.tolist() == [0., 0.]
    assert (active.item(), dormant.item(), flops.item()) == (1., 1., 0)
    torch.ops.CAT.logical_segment_clip_sumsq_out(
        torch.tensor([1., 2.], device="cuda"), torch.tensor([0, 1], device="cuda"),
        torch.tensor([3., 4.], device="cuda"), 0, 2, 0., False,
        torch.tensor([[0, 2]], device="cuda"), 0, 0, status, estimator_status, partials, workspace, flops)
    assert partials.tolist() == [25., 0.]
    assert flops.item() == 3
    torch.ops.CAT.logical_stream_clip_finalize_out(
        1., scope, status, estimator_status, partials, active, dormant, workspace, flops)
    assert flops.item() == 5
    assert active.item() == pytest.approx(1. / (5. + 1e-12))
    assert dormant.item() == pytest.approx(1. if scope == 1 else active.item())
    assert status.item() == estimator_status.item() == 0


@pytest.mark.parametrize("count", (5, 8))
def test_nonzero_dropout_counter_mask_and_saved_backward(count: int) -> None:
    """The section 6.4 counter rule fixes the mask independently of native output."""
    _load_native()
    modulus = (1 << 64) - 1
    expected_bytes = []
    for index in range(8):
        value = (23 ^ ((index * 0xD2B74407B1CE6E93) & modulus)) & modulus
        value = (value + 0x9E3779B97F4A7C15) & modulus
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & modulus
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & modulus
        value = (value ^ (value >> 31)) & modulus
        expected_bytes.append(int((value >> 40) / float(1 << 24) < .5))
    assert expected_bytes == [0, 1, 1, 1, 0, 1, 1, 1]
    expected_mask = torch.tensor(expected_bytes, dtype=torch.uint8, device="cuda")
    inputs = torch.arange(1., 9., device="cuda")
    gradient = torch.arange(9., 17., device="cuda")
    inputs[count:] = float("nan")
    gradient[count:] = float("nan")
    mask = torch.full((8,), 173, dtype=torch.uint8, device="cuda")
    output = torch.full((8,), -17., device="cuda")
    backward = output.clone()
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    active_count = torch.tensor(count, device="cuda")
    torch.ops.CAT.seeded_dropout_out(inputs, .5, 23, active_count, status, mask, output)
    torch.testing.assert_close(mask[:count], expected_mask[:count])
    torch.testing.assert_close(output[:count], inputs[:count] * expected_mask[:count] / .5)
    saved_mask = mask.clone()
    torch.ops.CAT.seeded_dropout_backward_out(gradient, mask, .5, active_count, status, backward)
    torch.testing.assert_close(backward[:count], gradient[:count] * expected_mask[:count] / .5)
    assert torch.equal(mask, saved_mask)
    assert torch.all(mask[count:] == 173)
    assert torch.all(output[count:] == -17.)
    assert torch.all(backward[count:] == -17.)
    assert status.item() == 0


def test_lookback_two_overwrite_and_dormant_history() -> None:
    """Three observations wrap the ring, then a partial update preserves dormant history."""
    _load_native()
    history = torch.zeros((2, 2), device="cuda")
    sums = torch.zeros(2, device="cuda")
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    counts = positions.clone()
    cases = (
        ([2., 6.], [[2., 0.], [6., 0.]], [2., 6.], [1, 1], [1, 1]),
        ([4., 8.], [[2., 4.], [6., 8.]], [6., 14.], [0, 0], [2, 2]),
        ([10., 12.], [[10., 4.], [12., 8.]], [14., 20.], [1, 1], [2, 2]),
    )
    for values, expected_history, expected_sum, expected_position, expected_count in cases:
        torch.ops.CAT.max_lookback_mean_observe_compact_out(
            history, sums, positions, counts, torch.tensor([0, 1], device="cuda"),
            torch.tensor(2, device="cuda"), torch.tensor(values, device="cuda"), 2,
            torch.zeros((), dtype=torch.int32, device="cuda"), torch.zeros((), dtype=torch.int32, device="cuda"),
            torch.full((), -1, dtype=torch.int64, device="cuda"), 0)
        assert history.tolist() == expected_history
        assert sums.tolist() == expected_sum
        assert positions.tolist() == expected_position
        assert counts.tolist() == expected_count
    torch.ops.CAT.max_lookback_mean_observe_compact_out(
        history, sums, positions, counts, torch.tensor([0, -1], device="cuda"),
        torch.tensor(1, device="cuda"), torch.tensor([14., float("nan")], device="cuda"), 2,
        torch.zeros((), dtype=torch.int32, device="cuda"), torch.zeros((), dtype=torch.int32, device="cuda"),
        torch.full((), -1, dtype=torch.int64, device="cuda"), 0)
    assert history.tolist() == [[10., 14.], [12., 8.]]
    assert sums.tolist() == [24., 20.]
    assert positions.tolist() == [0, 1]
    assert counts.tolist() == [2, 2]


def test_residual_selected_weights_and_affines_match_autograd() -> None:
    """Both convolution weights and affine coordinates follow the same training objective."""
    from tests.cat import test_residual_native_kernels as residual

    _load_native()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(23)
        args = residual._buffers(n=2, channels=2, height=2, width=2)
        (input_tensor, conv1, conv2, bn1w, bn1b, bn2w, bn2b,
         mean1, var1, mean2, var2, states, stats, output) = args
        saved_stats = [value.clone() for value in (mean1, var1, mean2, var2)]
        mask = torch.ones(5, device="cuda")
        count, fatal = residual._forward(args, mask)
        assert fatal.item() == 0
        gradient = torch.randn_like(output)
    refs = [value.detach().clone().requires_grad_()
            for value in (input_tensor, conv1, conv2, bn1w, bn1b, bn2w, bn2b)]
    x, w1, w2, gamma1, beta1, gamma2, beta2 = refs
    first = torch.nn.functional.conv2d(x, w1, padding=1)
    first = torch.nn.functional.batch_norm(
        first, saved_stats[0], saved_stats[1], gamma1, beta1, True, .1, 1e-5)
    second = torch.nn.functional.conv2d(torch.relu(first), w2, padding=1)
    second = torch.nn.functional.batch_norm(
        second, saved_stats[2], saved_stats[3], gamma2, beta2, True, .1, 1e-5)
    torch.autograd.backward(torch.relu(second + x), gradient)
    starts = [0, 43, 84, 89, 95, 99]
    # Choose a nonzero coordinate in each independent reference gradient.
    offsets = [int(value.grad.abs().flatten().argmax()) for value in refs[1:]]
    expected = torch.stack([value.grad.flatten()[offset]
                            for value, offset in zip(refs[1:], offsets)])
    assert torch.all(expected.abs() > .01)
    selected = torch.tensor([start + offset for start, offset in zip(starts, offsets)],
                            dtype=torch.int64, device="cuda")
    indices = torch.cat((selected, torch.full((4,), -1, device="cuda")))
    input_grad = torch.full_like(input_tensor, -17.)
    values = torch.full((104,), -17., device="cuda")
    torch.ops.CAT.residual_block_backward_values_out(
        gradient, input_tensor, mask, 0, count, conv1, conv2, bn1w, bn2w,
        *states, *stats, indices, torch.tensor(6, device="cuda"), int(values.numel()), *starts,
        torch.empty(2 * input_tensor.numel(), device="cuda"),
        torch.empty(4 * input_tensor.size(1), device="cuda", dtype=torch.float64),
        input_grad, values, fatal, torch.zeros_like(fatal))
    torch.cuda.synchronize()
    assert fatal.item() == 0
    torch.testing.assert_close(input_grad, x.grad, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(values.narrow(0, 0, expected.numel()), expected, rtol=3e-3, atol=3e-3)
    assert torch.all(values[expected.numel():] == -17.)


def _reference_missing_family(op: str) -> None:
    """Execute small exact references for exports without an existing direct reference fixture."""
    def tensor(values: Any, dtype: torch.dtype = torch.int64) -> torch.Tensor:
        """Create explicit CUDA values with their public native dtype."""
        return torch.tensor(values, dtype=dtype, device="cuda")
    status = tensor(0, torch.int32)
    other_status = tensor(0, torch.int32)
    call = getattr(torch.ops.CAT, op)
    if op == "probe_cuda":
        token = tensor([0], torch.uint8)
        call(token)
        assert token.item() == 1
    elif op == "lowrank_query_checked_add_probe":
        flops, error = tensor(-1), tensor([-1] * 4)
        call(flops, error, 7, 5, 6)
        assert flops.item() == 0
        assert error.tolist() == [3, 7, 5, 6]
    elif op == "max_lookback_mean_observe_compact_out":
        history = tensor([[0., 0.], [0., 0.]], torch.float32)
        running = tensor([0., 0.], torch.float32)
        position, count = tensor([0, 0]), tensor([0, 0])
        call(history, running, position, count, tensor([0, 1]), tensor(2), tensor([2., 6.], torch.float32), 2,
             status, other_status, tensor(-1), 0)
        torch.testing.assert_close(history, tensor([[2., 0.], [6., 0.]], torch.float32))
        assert running.tolist() == [2., 6.]
        assert position.tolist() == [1, 1]
        assert count.tolist() == [1, 1]
    elif op == "lowrank_observation_history_reset":
        count, pending, epoch, base = tensor(2), tensor(-1), tensor(3), tensor(4)
        sequence, negative = tensor([4, 5, -1, -1]), tensor([0, 1, -1, -1])
        call(count, pending, epoch, base, sequence, negative, status, other_status)
        assert [count.item(), pending.item(), epoch.item(), base.item()] == [0, -1, 4, 6]
        assert sequence.tolist() == [4, 5, -1, -1]
        assert negative.tolist() == [0, 1, -1, -1]
    elif op == "linear_selected_input_adjoint_out":
        gradient = torch.ones((2, 3), device="cuda")
        weight = torch.full((3, 1568), 2., device="cuda")
        output = torch.full((2, 1568), -7., device="cuda")
        ordinals = torch.full((32,), -1, dtype=torch.int64, device="cuda")
        ordinals[:2] = tensor([0, 2])
        call(gradient, weight, ordinals, tensor(2), 1568, 3, status, output)
        torch.testing.assert_close(output.flatten()[:196], torch.full((196,), 6., device="cuda"))
        assert torch.all(output.flatten()[196:] == -7.)
    elif op == "linear_all_active_backward_values":
        input_tensor = torch.arange(6., device="cuda").reshape(2, 3)
        gradient = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
        values = torch.full((11,), -7., device="cuda")
        call(input_tensor, gradient, 11, 1, 7, True, status, torch.zeros_like(status), values)
        torch.testing.assert_close(values[1:7], gradient.transpose(0, 1).matmul(input_tensor).reshape(-1))
        torch.testing.assert_close(values[7:9], gradient.sum(0))
        assert torch.all(values[[0, 9, 10]] == -7.)
    elif op == "conv2d_all_active_selected_backward_values":
        input_tensor = torch.arange(100., device="cuda").reshape(2, 2, 5, 5).div(50.)
        weight = torch.arange(18., device="cuda").reshape(2, 1, 3, 3).div(20.).requires_grad_()
        output = torch.nn.functional.conv2d(input_tensor, weight, padding=1, groups=2)
        gradient = torch.ones_like(output)
        expected = torch.autograd.grad(output, weight, gradient)[0]
        values = torch.full((22,), -7., device="cuda")
        call(input_tensor, gradient, weight.detach(), 22, 2, 20, 1, 1, 1, 1, 1, 1, 2, False,
             status, torch.zeros_like(status), values)
        torch.testing.assert_close(values[2:20], expected.reshape(-1), rtol=1e-5, atol=1e-6)
        assert torch.all(values[:2] == -7.) and torch.all(values[20:] == -7.)
    elif op == "batchnorm2d_all_active_backward_values":
        input_tensor = torch.arange(32., device="cuda").reshape(2, 2, 2, 4).div(10.)
        weight = torch.tensor([1.25, 0.75], device="cuda")
        bias = torch.tensor([0.1, -0.2], device="cuda")
        running_mean = torch.zeros(2, device="cuda")
        running_var = torch.ones(2, device="cuda")
        output, mean, invstd, reserve = torch.ops.aten.cudnn_batch_norm(
            input_tensor, weight, bias, running_mean, running_var, True, 0.1, 1e-5
        )
        gradient = torch.arange(32., device="cuda").reshape_as(output).div(10.)
        expected_input, expected_weight, expected_bias = torch.ops.aten.cudnn_batch_norm_backward(
            input_tensor, gradient, weight, None, None, mean, invstd, 1e-5, reserve
        )
        values = torch.full((8,), -7., device="cuda")
        actual_input = call(
            input_tensor, gradient, weight, mean, invstd, reserve, 8, 0, 2, 2, 1e-5,
            status, torch.zeros_like(status), values
        )
        torch.testing.assert_close(actual_input, expected_input, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(values[:2], expected_weight, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(values[2:4], expected_bias, rtol=1e-5, atol=1e-6)
        assert torch.all(values[4:] == -7.)
    elif op == "history_svd_observe_compact_out":
        row = tensor([0., 0., 0.], torch.float32)
        mask = tensor([False, False, False], torch.bool)
        call(row, mask, tensor([0, 2]), tensor(2), tensor([3., 5.], torch.float32))
        torch.testing.assert_close(row, tensor([3., 0., 5.], torch.float32))
        assert mask.tolist() == [True, False, True]
    elif op == "history_svd_active_projection_out":
        factor = tensor([[1., 2.], [3., 4.], [5., 6.]], torch.float32)
        mean = tensor([10., 20., 30.], torch.float32)
        active_factor = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
        active_residual = torch.zeros(2, dtype=torch.float32, device="cuda")
        call(factor, mean, tensor([0, 2]), tensor(2), tensor([13., 37.], torch.float32),
             active_factor, active_residual)
        torch.testing.assert_close(active_factor, tensor([[1., 2.], [5., 6.]], torch.float32))
        torch.testing.assert_close(active_residual, tensor([3., 7.], torch.float32))
    elif op == "history_svd_conditional_variance_out":
        factor = tensor([[1., 2.], [3., 4.], [5., 6.]], torch.float32)
        inverse = 1.0e-6 * torch.eye(2, dtype=torch.float32, device="cuda")
        output = torch.full((3,), -7., dtype=torch.float32, device="cuda")
        call(factor, inverse, tensor([2, 0, 1]), tensor(2), output)
        torch.testing.assert_close(output[:2], tensor([6.1e-5, 5.0e-6], torch.float32), rtol=1e-5, atol=1e-7)
        assert output[2].item() == -7.0
    elif op == "known_law_conditional_prepare_out":
        covariance = torch.eye(3, dtype=torch.float32, device="cuda")
        system = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
        mean_rhs = torch.zeros(2, dtype=torch.float32, device="cuda")
        covariance_rhs = torch.zeros((3, 2), dtype=torch.float32, device="cuda")
        active = tensor([0, 2])
        call(covariance, active, tensor(2), tensor([3., 5.], torch.float32), system, mean_rhs, covariance_rhs)
        torch.testing.assert_close(system, torch.eye(2, dtype=torch.float32, device="cuda"))
        torch.testing.assert_close(mean_rhs, tensor([3., 5.], torch.float32))
        torch.testing.assert_close(covariance_rhs, covariance.index_select(1, active))
    elif op == "known_law_conditional_finalize_out":
        covariance = torch.eye(3, dtype=torch.float32, device="cuda")
        estimate = torch.zeros(3, dtype=torch.float32, device="cuda")
        conditional = torch.zeros(3, dtype=torch.float32, device="cuda")
        call(covariance, tensor([0, 2]), tensor(2), tensor([1]), tensor(1),
             tensor([3., 5.], torch.float32), torch.eye(2, dtype=torch.float32, device="cuda"),
             estimate, conditional, True)
        torch.testing.assert_close(estimate, tensor([0., 0., 0.], torch.float32))
        torch.testing.assert_close(conditional, tensor([0., 1., 0.], torch.float32))
    elif op == "step_seeded_dropout_out":
        output = tensor([0., 0., 0., 0.], torch.float32)
        mask = tensor([0, 0, 0, 0], torch.uint8)
        call(tensor([1., 2., 3., 4.], torch.float32), 0., 7, tensor(4), status, mask, output)
        torch.testing.assert_close(output, tensor([1., 2., 3., 4.], torch.float32))
        assert mask.tolist() == [1, 1, 1, 1]
    elif op == "step_seeded_dropout_backward_out":
        output = tensor([0., 0., 0., 0.], torch.float32)
        call(tensor([1., 2., 3., 4.], torch.float32), tensor([1, 1, 1, 1], torch.uint8),
             0., tensor(4), status, output)
        torch.testing.assert_close(output, tensor([1., 2., 3., 4.], torch.float32))
    elif op == "conv_out_channel_ordinals_from_parameter_map_out":
        weight_starts = torch.arange(32, device="cuda")
        classifier_starts = torch.arange(32, 2080, device="cuda").reshape(32, 64)
        empty_spans = torch.full((32,), 2080, dtype=torch.int64, device="cuda")
        output, count = torch.full((32,), -1, dtype=torch.int64, device="cuda"), tensor(0)
        call(torch.arange(2080, device="cuda"), tensor(2080), weight_starts, weight_starts + 1,
             empty_spans, empty_spans.clone(), classifier_starts, classifier_starts + 1,
             tensor([2080]), tensor([2081]), tensor(2081), output, count, status)
        assert count.item() == 32
        assert output.sort().values.tolist() == list(range(32))
    elif op == "maxpool2d_adjoint_out":
        from tests.cat import test_nonlinear_native_acquisition as acquisition
        acquisition.test_maxpool2d_adjoint_out_matches_cuda_autograd(
                    2, 2, 0, torch.arange(1., 17.).reshape(1, 1, 4, 4))
    elif op == "validate_exact_values_out":
        call(tensor([3., 4.], torch.float32), tensor(1), status, other_status)
    elif op == "prepare_exact_output_out":
        output = tensor([3., 4.], torch.float32)
        call(output, status, other_status)
        assert torch.isnan(output).all().item()
    elif op == "selected_mean_energy_fraction_out":
        fraction, applicable = tensor(-1., torch.float64), tensor(False, torch.bool)
        call(tensor([0]), tensor(1), tensor([3.], torch.float32), tensor([0]), tensor([4.], torch.float32), tensor(1),
             status, other_status, fraction, applicable)
        assert fraction.item() == pytest.approx(9. / 25.)
        assert applicable.item() is True
    elif op == "sparse_segment_descriptor_out":
        output = torch.full((2, 2), -1, dtype=torch.int64, device="cuda")
        call(tensor([0, 2, 3, -1]), tensor(3), tensor([0, 2]), tensor([2, 4]), status, output)
        # Descriptors contain compact offset and count, rather than a stop index.
        assert output.tolist() == [[0, 1], [1, 2]]
    elif op == "adam_prepare_step_":
        step = tensor([0., 0.], torch.float64)
        denominators = torch.zeros((2, 2), dtype=torch.float64, device="cuda")
        call(step, tensor([0, 0]), 1, .9, .99, denominators, 0, status, other_status)
        assert step.tolist() == [1., 1.]
        torch.testing.assert_close(denominators, tensor([[.1, .01], [.1, .01]], torch.float64))
    elif op == "logical_segment_clip_sumsq_out":
        sums, flops = tensor([0., 0.], torch.float64), tensor(0)
        workspace = torch.zeros(4096, dtype=torch.uint8, device="cuda")
        call(tensor([1., 2.], torch.float32), tensor([0, 1]), tensor([3., 4.], torch.float32),
             0, 2, 0., False, tensor([[0, 2]]), 0, 0, status, other_status, sums, workspace, flops)
        assert sums.tolist() == [25., 0.]
        assert flops.item() == 3
    else:
        raise AssertionError(f"Missing numerical reference for {op}")
    torch.cuda.synchronize()
    assert status.item() == 0
    assert other_status.item() == 0


def test_moe_route_pack_ordering_and_counts() -> None:
    """The native route packer preserves token order and top-k rank per expert."""
    _load_native()
    top_indices = torch.tensor([[2, 0], [1, 3], [0, 2]], dtype=torch.int64, device="cuda")
    positions = torch.full((4, 3), -7, dtype=torch.int64, device="cuda")
    ranks = torch.full((4, 3), -7, dtype=torch.int64, device="cuda")
    counts = torch.full((4,), -7, dtype=torch.int64, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.moe_route_pack_out(top_indices, positions, ranks, counts, status)
    torch.cuda.synchronize()
    assert status.item() == 0
    assert counts.tolist() == [2, 1, 2, 1]
    assert positions.tolist() == [[0, 2, -7], [1, -7, -7], [0, 2, -7], [1, -7, -7]]
    assert ranks.tolist() == [[1, 0, -7], [0, -7, -7], [0, 1, -7], [1, -7, -7]]


def test_moe_route_pack_clears_counts_after_prior_route_failure() -> None:
    """A failed route cannot expose counts from the preceding training step."""
    _load_native()
    top_indices = torch.tensor([[2, 0], [1, 3]], dtype=torch.int64, device="cuda")
    positions = torch.full((4, 2), -7, dtype=torch.int64, device="cuda")
    ranks = torch.full((4, 2), -7, dtype=torch.int64, device="cuda")
    counts = torch.tensor([2, 1, 1, 0], dtype=torch.int64, device="cuda")
    status = torch.tensor(105, dtype=torch.int32, device="cuda")
    torch.ops.CAT.moe_route_pack_out(top_indices, positions, ranks, counts, status)
    torch.cuda.synchronize()
    assert counts.tolist() == [0, 0, 0, 0]


def test_moe_merge_route_status() -> None:
    """The device merge retains the first failure and never mutates its source."""
    _load_native()
    route = torch.tensor(105, dtype=torch.int32, device="cuda")
    guard = torch.zeros((), dtype=torch.int32, device="cuda")
    for code in (101, 105, 201, 202):
        route.fill_(code)
        guard.zero_()
        torch.ops.CAT.moe_merge_route_status_out(route, guard)
        assert route.item() == code and guard.item() == code
    guard.fill_(201)
    torch.ops.CAT.moe_merge_route_status_out(route, guard)
    assert guard.item() == 201
    with pytest.raises(RuntimeError):
        torch.ops.CAT.moe_merge_route_status_out(route, route)
    with pytest.raises(RuntimeError):
        torch.ops.CAT.moe_merge_route_status_out(route.to(dtype=torch.int64), guard)


def test_moe_route_activity_reference() -> None:
    """The native aggregate agrees with known per-token expert pairs."""
    _load_native()
    pre = torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.int64, device="cuda")
    post = torch.tensor([[0, 1], [3, 2], [1, 3]], dtype=torch.int64, device="cuda")
    result = torch.full((6,), -1, dtype=torch.int64, device="cuda")
    status = torch.zeros((), dtype=torch.int32, device="cuda")
    torch.ops.CAT.moe_route_activity_out(pre, post, result, status)
    assert result.tolist() == [1, 2, 2, 1, 2, 3]
    assert status.item() == 0


def _reference_temporal_query(operation: str) -> None:
    """Compare each real compact query with an independent fixed reference."""
    _load_native()
    values = torch.tensor([3., 5., 7., 9.], device="cuda")
    indices = torch.tensor([2, 1, -99, -99], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(2, dtype=torch.int64, device="cuda")
    output = torch.full((4,), 17., device="cuda")
    selector = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    failed = torch.full((), -1, dtype=torch.int64, device="cuda")
    common = (active_count, indices, dormant_count, output, selector, estimator, failed, 2)
    if operation in {"last_exact_query_compact_out", "ema_query_compact_out"}:
        observed = torch.tensor([True, False, True, False], dtype=torch.bool, device="cuda")
        getattr(torch.ops.CAT, operation)(values, observed, *common)
        expected = [7., 0., 17., 17.]
    elif operation == "max_lookback_mean_query_compact_out":
        valid_count = torch.tensor([1, 0, 2, 1], dtype=torch.int64, device="cuda")
        getattr(torch.ops.CAT, operation)(values, valid_count, *common)
        expected = [3.5, 0., 17., 17.]
    else:
        getattr(torch.ops.CAT, operation)(values, *common)
        expected = [7., 5., 17., 17.]
    assert output.tolist() == expected
    assert estimator.item() == 0


def _reference_full_active_publication() -> None:
    """Check the full-active native publisher against its direct values."""
    trainable = torch.arange(4, dtype=torch.int64, device="cuda")
    descriptors = torch.tensor([[0, 4]], dtype=torch.int64, device="cuda")
    runtime = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    active = torch.full((5,), -9, dtype=torch.int64, device="cuda")
    counts = [torch.full((), 9, dtype=torch.int64, device="cuda") for _ in range(2)]
    outputs = [torch.full((1, 2), 9, dtype=torch.int64, device="cuda") for _ in range(8)]
    mask = torch.zeros(2, dtype=torch.float32, device="cuda")
    operations = torch.zeros(8, dtype=torch.int64, device="cuda")
    masses = [torch.ones((), dtype=torch.float64, device="cuda") for _ in range(2)]
    overshoot = torch.ones((), dtype=torch.int64, device="cuda")
    torch.ops.CAT.publish_full_active_out(trainable, descriptors, runtime, estimator,
        active, *counts, *outputs, mask, operations, *masses, overshoot, 2, 3)
    torch.cuda.synchronize()
    assert active.tolist() == [0, 1, 2, 3, -9]
    assert [value.item() for value in counts] == [4, 0]
    assert [value.tolist() for value in outputs] == [[[0, 4]], [[0, 0]]] * 4
    assert mask.tolist() == [1.0, 1.0]
    assert operations.tolist() == [0, 0, 2, 3, 0, 0, 0, 0]
    assert [value.item() for value in masses] == [0.0, 0.0]
    assert overshoot.item() == 0


@pytest.fixture(scope="module", params=tuple(_NUMERICAL_CASES))
def native_case(request: pytest.FixtureRequest) -> tuple[str, dict[str, Any], dict[str, torch.Tensor]]:
    """Capture pre-call operands only after their real numerical reference passes."""
    _load_native()
    op = str(request.param)
    module_name, function_name, reference_args = _NUMERICAL_CASES[op]
    reference = globals()[function_name] if module_name == "self" else getattr(
                importlib.import_module(f"tests.cat.{module_name}"), function_name)
    schema = torch._C.parse_schema(next(value for value in _EXPECTED_SCHEMAS if value.startswith(f"CAT::{op}(")))
    original = getattr(torch.ops.CAT, op)
    captured: list[tuple[dict[str, Any], dict[str, torch.Tensor]]] = []

    def record(*args: Any, **kwargs: Any) -> Any:
        """Preserve actual operand values around the independently checked native call."""
        assert not kwargs, "Reference must provide explicit ordered operands"
        assert len(args) == len(schema.arguments), op
        before = {field.name: value.detach().clone() if isinstance(value, torch.Tensor) else value
                  for field, value in zip(schema.arguments, args)}
        result = original(*args)
        torch.cuda.synchronize()
        after = {field.name: value.detach().clone() for field, value in zip(schema.arguments, args)
                 if isinstance(value, torch.Tensor)}
        captured.append((before, after))
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.ops.CAT, op, record)
        reference(*reference_args)
    assert captured, f"Reference never executes {op}"
    before, after = max(reversed(captured), key=lambda pair: sum(value.numel() for value in pair[0].values()
                         if isinstance(value, torch.Tensor)))
    assert {field.name for field in schema.arguments if isinstance(before[field.name], torch.Tensor)} == set(after)
    return op, before, after


@pytest.mark.parametrize("native_case", (
    "linear_selected_row_backward_values",
    "conv_out_channel_ordinals_from_parameter_map_out",
    "sparse_segment_descriptor_out",
), indirect=True)
def test_counted_zero_publishes_operation_specific_outputs(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """Zero prefixes preserve selected values or publish empty descriptors without reading poison."""
    op, template, _ = native_case
    args = _copy_operands(template)
    index_name = "indices" if op == "sparse_segment_descriptor_out" else "active_indices"
    count_name = "count" if op == "sparse_segment_descriptor_out" else "active_count"
    args[index_name].fill_(-1)
    args[count_name].zero_()
    if op == "linear_selected_row_backward_values":
        args["values_out"].fill_(-17.)
        args["residual_workspace"].fill_(-19.)
    elif op == "sparse_segment_descriptor_out":
        args["segment_descriptor"].fill_(-17)
    else:
        args["selected_channel_ordinals"].fill_(-17)
        args["selected_channel_count"].fill_(19)
    getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    assert args["fatal_selector_status"].item() == 0
    assert torch.all(args[index_name] == -1)
    if op == "linear_selected_row_backward_values":
        expected = (torch.softmax(args["logits"], dim=1)
                    - torch.nn.functional.one_hot(args["target"], args["logits"].shape[1]))
        expected /= args["input_flat"].shape[0]
        torch.testing.assert_close(args["residual_workspace"], expected, rtol=1e-5, atol=1e-6)
        assert torch.all(args["values_out"] == -17.)
    elif op == "sparse_segment_descriptor_out":
        assert args["segment_descriptor"].tolist() == [[0, 0], [0, 0]]
    else:
        assert args["selected_channel_count"].item() == 0
        assert torch.all(args["selected_channel_ordinals"] == -17)


@pytest.mark.parametrize(("selected", "dormant", "fraction", "applicable"), (
    ([], [], 1., True), ([3.], [], 1., True), ([], [4.], 0., True), ([0.], [0.], 0., False),
), ids=("both_empty", "selected_only", "dormant_only", "zero_energy"))
def test_energy_empty_and_zero_denominator(
        selected: list[float], dormant: list[float], fraction: float, applicable: bool) -> None:
    """Energy applicability follows counts and a nonzero denominator, preserving unused capacity."""
    _load_native()
    active_values = torch.tensor(selected + [float("nan")] * 3, device="cuda")
    dormant_values = torch.tensor(dormant + [float("nan")] * 3, device="cuda")
    before = [_storage_bytes(value).clone() for value in (active_values, dormant_values)]
    selector_status = torch.zeros((), dtype=torch.int32, device="cuda")
    estimator_status = selector_status.clone()
    result = torch.full((), -17., dtype=torch.float64, device="cuda")
    valid = torch.tensor(not applicable, device="cuda")
    torch.ops.CAT.selected_mean_energy_fraction_out(
        torch.arange(active_values.numel(), device="cuda"),
        torch.tensor(len(selected), device="cuda"), active_values,
        torch.arange(active_values.numel(), device="cuda"), dormant_values,
        torch.tensor(len(dormant), device="cuda"), selector_status, estimator_status, result, valid)
    assert result.item() == fraction
    assert valid.item() is applicable
    assert selector_status.item() == estimator_status.item() == 0
    for value, snapshot in zip((active_values, dormant_values), before):
        assert torch.equal(_storage_bytes(value), snapshot)


@pytest.mark.parametrize("native_case", ("selector_select_out",), indirect=True)
@pytest.mark.parametrize("interior", (False, True), ids=("same_start", "interior"))
def test_selector_nonempty_forced_storage(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]], interior: bool) -> None:
    """Forced coordinates are included and cannot overlap any simultaneous mutable operand."""
    op, original, _ = native_case
    template = _copy_operands(original)
    template.update(forced=torch.tensor([0, 1], device="cuda"),
                    candidates=torch.tensor([2, 3, 4, 5], device="cuda"),
                    candidate_unit_ids=torch.tensor([0, 0, 1, 1], device="cuda"),
                    unit_offsets=torch.tensor([0, 2, 4], device="cuda"),
                    unit_indices=torch.tensor([2, 3, 4, 5], device="cuda"),
                    unit_costs=torch.tensor([2, 2], device="cuda"), candidate_budget=2)
    assert template["forced"].numel() > 0
    assert not torch.isin(template["forced"], template["candidates"]).any()
    positive = _copy_operands(template)
    torch.ops.CAT.selector_select_out(*positive.values())
    torch.cuda.synchronize()
    assert positive["fatal_status"].item() == 0
    assert positive["active_count"].item() == 4
    assert positive["active_out"][:4].tolist() == [0, 1, 4, 5]
    assert positive["dormant_count"].item() == 2
    assert positive["dormant_out"][:2].tolist() == [2, 3]
    required = _mutable_operands(op)
    assert "active_out" in required
    tested = set()
    for name in sorted(required):
        args = _copy_operands(template)
        assert args[name].numel() > 0, name
        args[name], args["forced"], backing = _pair_storage(
            args[name], args["forced"], interior, name, "forced")
        _assert_rejected_unchanged(op, args, name, "forced", backing)
        tested.add(name)
    assert tested == required
    expected = {name: value for name, value in positive.items() if isinstance(value, torch.Tensor)}
    test_complete_native_adjacent_views((op, template, expected))


@pytest.mark.parametrize(("operation", "dimension", "rank"), [
    (operation, dimension, rank)
    for operation, cases in _SCALAR_NUMERICAL_CASES.items()
    for dimension, rank in cases
])
def test_scalar_workspace_schema_and_query(operation: str, dimension: int, rank: int) -> None:
    """Scalar CatchAll dispatch returns two positive aligned sizes for legal CUDA shapes."""
    _load_native()
    expected = torch._C.parse_schema(_SCALAR_SCHEMAS[operation])
    actual = torch._C._dispatch_find_schema_or_throw(expected.name, "").schema()
    assert str(actual) == str(expected)
    sizes = getattr(torch.ops.CAT, operation)(dimension, rank, torch.cuda.current_device())
    assert len(sizes) == 2
    assert all(type(size) is int and size > 0 and size % 256 == 0 for size in sizes)


def test_every_export_has_a_numerical_reference() -> None:
    """An omitted export cannot hide behind a high matrix case count."""
    names = {torch._C.parse_schema(value).name.removeprefix("CAT::") for value in _EXPECTED_SCHEMAS}
    _load_native()
    installed = {name.removeprefix("CAT::") for name in torch._C._dispatch_get_all_op_names() if name.startswith("CAT::")}
    assert len(names) == 62
    separately_tested = {
                "history_svd_active_projection_out",
                "history_svd_observe_compact_out",
                "known_law_conditional_finalize_out",
                "known_law_conditional_prepare_out",
                "step_seeded_dropout_backward_out",
                "step_seeded_dropout_out",
                "loss_sampler_sequential_ema_update_out",
                "moe_expert_dispatch_out",
                "moe_expert_backward_out",
                "moe_guarded_scratch_zero_out",
                "conv2d_all_active_cudnn_filter_algorithm",
                "conv2d_all_active_cudnn_filter_gradient_values",
                "conv2d_all_active_cudnn_filter_workspace_bytes",
                "conv2d_selected_cudnn_filter_gradient_values",
                "batchnorm2d_input_adjoint_out",
                "lowrank_state_token_out",
                    "warmup_range_check_out",
                    "warmup_range_update_out",
                    "host_estimator_count_gate_out",
                    "vision_closure_membership_out",
                    "cifar_augmentation_plan_out",
                    "moe_all_active_expert_backward_values_from_state_out",
            }
    assert names == set(_NUMERICAL_CASES)
    scalar_names = {torch._C.parse_schema(value).name.removeprefix("CAT::")
                    for value in _SCALAR_SCHEMAS.values()}
    assert scalar_names == set(_SCALAR_SCHEMAS) == set(_SCALAR_NUMERICAL_CASES)
    assert names.isdisjoint(scalar_names)
    assert names | scalar_names | separately_tested == installed


@pytest.mark.parametrize("latched", ["none", "selector", "estimator"])
def test_moe_guarded_scratch_initialisation(latched: str) -> None:
    """Scratch changes only when both independent CUDA fatal roots are clear."""
    _load_native()
    source = torch.full((3, 2), 7.0, device="cuda")
    weights = torch.full((3, 4), 8.0, device="cuda")
    router = torch.full((3, 4), 9.0, device="cuda")
    selector = torch.tensor(int(latched == "selector"), dtype=torch.int32, device="cuda")
    estimator = torch.tensor(int(latched == "estimator"), dtype=torch.int32, device="cuda")
    torch.ops.CAT.moe_guarded_scratch_zero_out(source, weights, router, selector, estimator)
    torch.cuda.synchronize()
    for tensor, prior in ((source, 7.0), (weights, 8.0), (router, 9.0)):
        torch.testing.assert_close(tensor, torch.full_like(tensor, 0.0 if latched == "none" else prior))
    assert selector.item() == int(latched == "selector")
    assert estimator.item() == int(latched == "estimator")


def test_all_export_numerical_references(native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """The fixture must execute and pass the independent reference for every release export."""
    op, before, after = native_case
    assert before and after, op
    schema = torch._C.parse_schema(next(value for value in _EXPECTED_SCHEMAS if value.startswith(f"CAT::{op}(")))
    annotated = {field.name for field in schema.arguments if field.alias_info and field.alias_info.is_write}
    assert annotated == _mutable_operands(op)
    for field in schema.arguments:
        value = before[field.name]
        if str(field.type) == "int":
            assert type(value) is int, (op, field.name)
        elif str(field.type) == "float":
            assert type(value) is float, (op, field.name)
        elif str(field.type) == "bool":
            assert type(value) is bool, (op, field.name)


def _mutable_operands(op: str) -> set[str]:
    """Name numerical writes, including error latches, independently of dispatcher alias annotations."""
    explicit = {
        "active_set_digest_out": "runtime_status digest",
        "publish_full_active_out": "active active_count dormant_count active_parameter dormant_parameter active_owner dormant_owner active_gradient dormant_gradient active_pack dormant_pack mask operation_counts requested_mass selected_mass overshoot",
        "publish_counted_partition_out": "fatal_selector_status validation_scratch active_out dormant_out active_count dormant_count active_parameter_descriptors dormant_parameter_descriptors active_owner_descriptors dormant_owner_descriptors active_forced_gradient_descriptors dormant_forced_gradient_descriptors active_exact_pack_descriptors dormant_exact_pack_descriptors",
            "publish_counted_partition_trusted_out": "fatal_selector_status validation_scratch active_out dormant_out active_count dormant_count active_parameter_descriptors dormant_parameter_descriptors active_owner_descriptors dormant_owner_descriptors active_forced_gradient_descriptors dormant_forced_gradient_descriptors active_exact_pack_descriptors dormant_exact_pack_descriptors",
        "commit_cat_step_out": "completed first_failed",
        "probe_cuda": "device_token",
        "compact_indexed_values_copy_out": "values_out device_status first_failed_step",
        "last_exact_query_compact_out": "values_out fatal_estimator_status first_failed_step",
        "cumulative_mean_query_compact_out": "values_out fatal_estimator_status first_failed_step",
        "ema_query_compact_out": "values_out fatal_estimator_status first_failed_step",
        "max_lookback_mean_query_compact_out": "values_out fatal_estimator_status first_failed_step",
        "lowrank_query_checked_add_probe": "flops_out measurement_error",
        "last_exact_observe_compact_out": "last_value observed fatal_estimator_status first_failed_step",
        "cumulative_mean_observe_compact_out": "mean count fatal_estimator_status first_failed_step",
        "ema_observe_compact_out": "ema observed fatal_estimator_status first_failed_step",
        "max_lookback_mean_observe_compact_out": "history running_sum write_position valid_count fatal_estimator_status first_failed_step",
        "warmup_mean_observe_compact_out": "mean",
        "history_svd_conditional_variance_out": "conditional_out",
        "lowrank_observe_active_compact_out": "mu D U_storage factor_width observation_count observe_i64 observe_f64 history_count history_pending_index history_sequence_base history_sequence history_negative_rows rank_projection_block_fidelity fatal_estimator_status operation_facts flops_out measurement_error first_failed_step algorithm_workspace solver_workspace",
        "lowrank_posterior_compact_values_out": "mean_out conditional_out unconditional_out query_i64 query_f64 fatal_estimator_status operation_facts flops_out measurement_error first_failed_step algorithm_workspace solver_workspace",
        "lowrank_observation_history_reset": "history_count history_pending_index history_epoch history_sequence_base fatal_estimator_status",
        "lowrank_variance_out": "variance_out fatal_estimator_status",
        "linear_selected_row_backward_values": "residual_workspace values_out fatal_selector_status",
        "linear_full_row_backward_values": "residual_workspace values_out fatal_selector_status",
            "linear_selected_input_adjoint_out": "output_compact fatal_selector_status",
            "linear_all_active_backward_values": "values_out fatal_selector_status",
            "conv2d_selected_output_channel_backward_values": "values_out fatal_selector_status",
            "conv2d_all_active_selected_backward_values": "values_out fatal_selector_status",
        "conv2d_input_adjoint_out": "output fatal_selector_status",
        "conv2d_selected_input_adjoint_out": "output fatal_selector_status",
        "conv_out_channel_ordinals_from_parameter_map_out": "selected_channel_ordinals selected_channel_count fatal_selector_status",
        "maxpool2d_adjoint_out": "output fatal_selector_status",
        "maxpool2d_selected_adjoint_out": "output fatal_selector_status",
            "batchnorm2d_selected_affine_backward_values": "values_out fatal_selector_status",
            "batchnorm2d_all_active_backward_values": "values_out fatal_selector_status",
        "residual_block_forward_out": " ".join(_RESIDUAL_MUTABLE),
        "residual_block_forward_active_out": " ".join(_RESIDUAL_MUTABLE),
        "residual_block_backward_values_out": "input_grad values_out fatal_selector_status backward_workspace reduction_workspace",
        "embedding_selected_backward_values_out": "fatal_status values_out",
        "tied_embedding_backward_values_out": "fatal_selector_status values_out",
        "seeded_dropout_out": "fatal_status mask_out output_out",
        "seeded_dropout_backward_out": "fatal_status grad_input_out",
        "selector_select_out": "fatal_status active_out dormant_out active_count dormant_count unit_scores unit_keys unit_order selected_unit_mask operation_counts requested_variance_mass selected_variance_mass whole_unit_overshoot active_parameter_descriptors dormant_parameter_descriptors active_owner_descriptors dormant_owner_descriptors active_forced_gradient_descriptors dormant_forced_gradient_descriptors active_exact_pack_descriptors dormant_exact_pack_descriptors active_schedule_digest_state scan_block_sums scan_block_offsets",
"selected_mean_energy_fraction_out": "fraction_out applicable_out fatal_selector_status fatal_estimator_status",
        "validate_exact_values_out": "fatal_selector_status",
        "prepare_exact_output_out": "exact_values",
        "logical_stream_clip_begin_out": "clip_partial_sums clip_scale_active clip_scale_dormant physical_norm_flops",
        "logical_segment_clip_sumsq_out": "clip_partial_sums workspace physical_norm_flops fatal_estimator_status",
        "logical_stream_clip_finalize_out": "clip_scale_active clip_scale_dormant workspace physical_norm_flops fatal_estimator_status",
        "sparse_segment_descriptor_out": "segment_descriptor fatal_selector_status",
        "compact_indexed_sgd_update_trusted_": "param fatal_estimator_status",
        "compact_indexed_momentum_update_trusted_": "param momentum_buf fatal_estimator_status",
        "adam_prepare_step_": "step denominators fatal_estimator_status",
        "compact_indexed_adamw_update_trusted_": "param exp_avg exp_avg_sq fatal_estimator_status",
        "compact_indexed_adamw_update_with_second_moment_trusted_": "param exp_avg exp_avg_sq fatal_estimator_status",
        "moe_route_activity_out": "activity_out fatal_selector_status",
        "moe_merge_route_status_out": "update_guard",
        "moe_route_pack_out": "positions_out ranks_out counts_out fatal_selector_status",
    }
    explicit.update({name: "values_out fatal_selector_status" for name in _LINEAR_OPS})
    explicit["linear_selected_backward_values"] = "values_out fatal_selector_status fatal_estimator_status"
    assert set(explicit) == set(_NUMERICAL_CASES)
    return set(explicit[op].split())


def _copy_operands(args: dict[str, Any]) -> dict[str, Any]:
    """Give each direct call independent contiguous storage while preserving exact values."""
    return {name: value.clone() if isinstance(value, torch.Tensor) else value for name, value in args.items()}


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """View logical tensor bytes without float NaN comparison or scalar view restrictions."""
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def _pair_storage(lhs: torch.Tensor, rhs: torch.Tensor, interior: bool,
                  left_name: str, right_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build aligned differing-dtype aliases, with interior overlap when the byte lengths permit."""
    lhs_bytes, rhs_bytes = lhs.numel() * lhs.element_size(), rhs.numel() * rhs.element_size()
    left_offset = right_offset = 0
    if interior:
        if lhs_bytes >= rhs_bytes:
            alignment = 256 if "workspace" in right_name else rhs.element_size()
            if lhs_bytes > alignment:
                right_offset = alignment
        else:
            alignment = 256 if "workspace" in left_name else lhs.element_size()
            if rhs_bytes > alignment:
                left_offset = alignment
    backing = torch.zeros(max(lhs_bytes + left_offset, rhs_bytes + right_offset), dtype=torch.uint8, device="cuda")
    left = backing[left_offset:left_offset + lhs_bytes].view(lhs.dtype).reshape(lhs.shape)
    right = backing[right_offset:right_offset + rhs_bytes].view(rhs.dtype).reshape(rhs.shape)
    return left, right, backing


@pytest.mark.parametrize("interior", (False, True), ids=("same_start", "interior"))
@pytest.mark.parametrize("native_case", tuple(name for name in _NUMERICAL_CASES if name not in {"probe_cuda", "publish_counted_partition_trusted_out"}), indirect=True)
def test_complete_native_mutable_pair_matrix(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]], interior: bool) -> None:
    """Every mutable/read and mutable/mutable pair must reject before touching any state."""
    op, template, _ = native_case
    tensors = {name: value for name, value in template.items() if isinstance(value, torch.Tensor)}
    mutable = _mutable_operands(op)
    assert mutable <= tensors.keys(), (op, mutable - tensors.keys())
    tested = set()
    required = {(left, right) for left, right in combinations(tensors, 2)
                if (left in mutable or right in mutable) and tensors[left].numel() and tensors[right].numel()}
    for left, right in sorted(required):
        args = _copy_operands(template)
        args[left], args[right], backing = _pair_storage(tensors[left], tensors[right], interior, left, right)
        if (op in {"publish_counted_partition_out", "publish_counted_partition_trusted_out"}
                and {left, right} in ({"input_indices", "active_out"}, {"input_count", "active_count"})
                and args[left].data_ptr() == args[right].data_ptr()
                and args[left].shape == args[right].shape):
            getattr(torch.ops.CAT, op)(*args.values())
            torch.cuda.synchronize()
            tested.add((left, right))
            continue
        active_descriptors = {"active_parameter", "active_owner", "active_gradient", "active_pack"}
        dormant_descriptors = {"dormant_parameter", "dormant_owner", "dormant_gradient", "dormant_pack"}
        supported = ({left, right} == {"trainable", "active"} or
                     {left, right} == {"requested_mass", "selected_mass"} or
                     {left, right} <= active_descriptors | {"full_descriptors"} or
                     {left, right} <= dormant_descriptors)
        if (op == "publish_full_active_out" and supported and
                args[left].data_ptr() == args[right].data_ptr()):
            getattr(torch.ops.CAT, op)(*args.values())
            torch.cuda.synchronize()
            tested.add((left, right))
            continue
        _assert_rejected_unchanged(op, args, left, right, backing)
        tested.add((left, right))
    assert tested == required


def test_complete_native_adjacent_views(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """Each operation accepts all tensor operands packed into one disjoint aligned allocation."""
    op, template, expected = native_case
    args = _copy_operands(template)
    sizes = {name: ((value.numel() * value.element_size() + 255) // 256) * 256
             for name, value in template.items() if isinstance(value, torch.Tensor)}
    backing = torch.empty(sum(sizes.values()), dtype=torch.uint8, device="cuda")
    offset = 0
    for name, span in sizes.items():
        original = template[name]
        size = original.numel() * original.element_size()
        args[name] = backing[offset:offset + size].view(original.dtype).reshape(original.shape)
        args[name].copy_(original)
        offset += span
    result = getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    if isinstance(result, torch.Tensor) and "param" in args:
        assert result.data_ptr() == args["param"].data_ptr()
    for name in _mutable_operands(op):
        if "workspace" in name or name in {"unit_keys", "unit_order"}:
            continue
        torch.testing.assert_close(args[name], expected[name], equal_nan=True, msg=f"{op}.{name}")


# Each row names a Python control, invalid values and its host-side diagnostic.
# Shared wrappers reuse the same inventory without deriving it from native schemas.
_SCALAR_REJECTIONS = {
    "publish_full_active_out": {"unit_count": ((-1,), "counts"), "candidate_count": ((-1, 5), "counts")},
    "compact_indexed_values_copy_out": {"global_step": ((-1,), "global_step")},
    "last_exact_query_compact_out": {"global_step": ((-1,), "global_step")},
    "cumulative_mean_query_compact_out": {"global_step": ((-1,), "global_step")},
    "ema_query_compact_out": {"global_step": ((-1,), "global_step")},
    "max_lookback_mean_query_compact_out": {"global_step": ((-1,), "global_step")},
    "lowrank_query_checked_add_probe": {
        name: ((-1,), "probe operands") for name in ("field", "remaining", "addend")},
    "ema_observe_compact_out": {"decay": ((-.1, 1., float("nan"), float("inf")), "decay")},
    "warmup_mean_observe_compact_out": {"next_count": ((0, -1), "next_count")},
    "max_lookback_mean_observe_compact_out": {"lookback": ((0, -1), "lookback")},
    "seeded_dropout_out": {"probability": ((-.1, 1., float("nan"), float("inf")), "probability")},
    "seeded_dropout_backward_out": {"probability": ((-.1, 1., float("nan"), float("inf")), "probability")},
    "selector_select_out": {
        "selector_mode": ((-1, 6), "selector_mode"),
        "stratum_count": ((-1, 1), "quota"),
        "minimum_per_stratum": ((-1, 1), "quota"),
        "candidate_budget": ((0, 7), "candidate_budget"),
        "selector_seed": ((-1,), "selector_seed"), "cyclic_step": ((-1,), "cyclic_step"),
    },
    "logical_segment_clip_sumsq_out": {
        "param_start": ((-1,), "parameter span"), "param_end": ((0, 3), "span"),
        "coupled_weight_decay": ((-1., float("nan"), float("inf")), "coupled_weight_decay"),
        "segment_id": ((-1, 1), "segment_id"), "partial_slot": ((-1, 2), "partial_slot"),
    },
    "logical_stream_clip_finalize_out": {
        "grad_clip_norm": ((0., -1., float("nan"), float("inf")), "grad_clip_norm"),
        "grad_clip_scope": ((0, 3), "grad_clip_scope"),
    },
    "adam_prepare_step_": {
        "group_count": ((0, 3), "group_count"),
        "expected_step": ((-1, 2**53), "expected_step"),
        "beta1": ((-.1, 1., float("nan"), float("inf")), "beta"),
        "beta2": ((-.1, 1., float("nan"), float("inf")), "beta"),
    },
    "lowrank_observe_active_compact_out": {
        "r_max": ((-1, 99), "r_max"),
        "d_max": ((0., float("nan"), float("inf")), "d_max"),
        **{name: ((-1.,), "eigenvalue tolerances") for name in ("eig_tol", "eig_abs_tol")},
        **{name: ((-1.,), "residual tolerances") for name in ("residual_abs_tol", "residual_rel_tol")},
    },
    "lowrank_posterior_compact_values_out": {
        "global_step": ((-1,), "global_step"),
        "solve_failure_policy": ((-1, 2), "solve_failure_policy"),
        "projection_ridge": ((-1.,), "projection_ridge"),
        "d_min": ((-1.,), "d_min/d_max"), "d_max": ((-1.,), "d_min/d_max"),
        "jitter_initial": ((-1.,), "jitter"), "jitter_multiplier": ((.5,), "jitter"),
        "jitter_max": ((-1.,), "jitter"),
        "condition_warn": ((0.,), "condition"), "condition_fail": ((0.,), "condition"),
        "solve_clamp_fraction_warn": ((-.1, 1.1), "clamp fraction"),
        "solve_clamp_fraction_fail": ((-.1, 1.1), "clamp fraction"),
        "cond_var_abs_tol": ((-1.,), "conditional variance"),
        "cond_var_rel_tol": ((-1.,), "conditional variance"),
    },
    "residual_block_forward_out": {
        "site_ordinal": ((-1, 5), "site"), "bn_eps": ((0., float("nan")), "BatchNorm"),
        "bn_momentum": ((-.1, 1.1, float("nan")), "BatchNorm"),
    },
    "residual_block_forward_active_out": {
        "site_ordinal": ((-1, 5), "site"), "bn_eps": ((0., float("nan")), "BatchNorm"),
        "bn_momentum": ((-.1, 1.1, float("nan")), "BatchNorm"),
    },
    "residual_block_backward_values_out": {
        "site_ordinal": ((-1, 5), "site"),
        **{name: ((-1,), "coordinate starts") for name in (
            "conv1_weight_start", "conv2_weight_start", "bn1_weight_start", "bn1_bias_start",
            "bn2_weight_start", "bn2_bias_start")},
    },
    "embedding_selected_backward_values_out": {
        "weight_start": ((-1,), "embedding"), "row_count": ((0,), "embedding"),
        "embedding_dim": ((0,), "embedding"),
    },
    "tied_embedding_backward_values_out": {
        "coordinate_count": ((0,), "coordinate"), "weight_start": ((-1,), "embedding"),
        "row_count": ((0,), "embedding"), "embedding_dim": ((0,), "embedding"),
    },
    "batchnorm2d_selected_affine_backward_values": {
        "channels": ((0,), "channels"), "weight_start": ((-1,), "weight_start"),
        "bias_start": ((-1,), "bias_start"),
    },
    "linear_selected_input_adjoint_out": {
        "input_features": ((0,), "dimensions"), "output_features": ((0,), "dimensions"),
    },
}
for _op in _LINEAR_OPS:
    _SCALAR_REJECTIONS[_op] = {
        "weight_start": ((-1,), "weight_start"), "bias_start": ((-1,), "bias_start"),
        "in_features": ((0,), "feature|dimensions"), "out_features": ((0,), "feature|dimensions"),
    }
for _op in ("compact_indexed_sgd_update_trusted_", "compact_indexed_momentum_update_trusted_",
            "compact_indexed_adamw_update_trusted_", "compact_indexed_adamw_update_with_second_moment_trusted_"):
    _SCALAR_REJECTIONS[_op] = {
        "param_start": ((-1,), "span"), "param_end": ((0,), "span"),
        "lr": ((float("nan"), float("inf")), "lr"),
        "weight_decay": ((-1., float("nan"), float("inf")), "weight_decay"),
        "segment_id": ((-1,), "segment_id"),
    }
    if "momentum" in _op:
        _SCALAR_REJECTIONS[_op]["momentum"] = ((-.1, 1., float("nan"), float("inf")), "momentum")
    if "adamw" in _op:
        _SCALAR_REJECTIONS[_op].update({
            "beta1": ((-.1, 1., float("nan"), float("inf")), "beta1"),
            "beta2": ((-.1, 1., float("nan"), float("inf")), "beta2"),
            "eps": ((0., float("nan"), float("inf")), "eps"),
        })
for _op in ("conv2d_selected_output_channel_backward_values", "conv2d_input_adjoint_out",
            "conv2d_selected_input_adjoint_out", "maxpool2d_adjoint_out", "maxpool2d_selected_adjoint_out"):
    _SCALAR_REJECTIONS[_op] = {
        "stride_h": ((0,), "stride"), "stride_w": ((0,), "stride"),
        "padding_h": ((-1,), "padding"), "padding_w": ((-1,), "padding"),
    }
    if "conv2d" in _op:
        _SCALAR_REJECTIONS[_op].update({
            "dilation_h": ((0,), "dilation"), "dilation_w": ((0,), "dilation"),
            "groups": ((0,), "groups"),
        })
    if "backward_values" in _op or "maxpool" in _op:
        _SCALAR_REJECTIONS[_op].update({"kernel_h": ((0,), "kernel"), "kernel_w": ((0,), "kernel")})
    if "backward_values" in _op:
        _SCALAR_REJECTIONS[_op].update({
            "out_channels": ((0,), "channel"), "weight_start": ((-1,), "weight_start"),
            "bias_start": ((-1,), "bias_start"),
        })
    elif "selected" in _op:
        _SCALAR_REJECTIONS[_op].update({name: ((0,), "input")
                                       for name in ("input_n", "input_c", "input_h", "input_w")})
        if "conv2d" in _op:
            _SCALAR_REJECTIONS[_op]["out_channels"] = ((0,), "channel")
    else:
        _SCALAR_REJECTIONS[_op].update({name: ((0,), "output")
                                       for name in ("output_n", "output_c", "output_h", "output_w")})
for _op, _controls in (
    ("lowrank_observe_active_compact_out", ("eig_tol", "eig_abs_tol", "residual_abs_tol", "residual_rel_tol")),
    ("lowrank_posterior_compact_values_out", (
        "projection_ridge", "d_min", "d_max", "symmetry_atol", "reference_rtol", "jitter_initial",
        "jitter_multiplier", "jitter_max", "condition_warn", "condition_fail",
        "solve_clamp_fraction_warn", "solve_clamp_fraction_fail", "cond_var_abs_tol", "cond_var_rel_tol")),
):
    for _control in _controls:
        # Separate finite checks identify the exact field before coupled range checks.
        _SCALAR_REJECTIONS[_op][_control + ":finite"] = ((float("nan"), float("inf")), _control)

_SCALAR_REJECTIONS["compact_indexed_adamw_update_with_second_moment_trusted_"]["logical_zero"] = (
    (True,), "^conditional-variance Adam rejects logical_zero$")

# Each inventory entry is also the ID of an executed parametrised rejection.
# The storage columns name outputs that must be empty or full to isolate the guard.
_POSTERIOR_BOOLEAN_CASES = {
    "gain_missing_both_traces": ({"write_rb_gain": True, "write_conditional_trace": False,
                                  "write_unconditional_trace": False}, (), (),
                                 "RB gain requires both trace reductions"),
    "gain_missing_unconditional_trace": ({"write_rb_gain": True, "write_conditional_trace": True,
                                          "write_unconditional_trace": False}, (), (),
                                         "RB gain requires both trace reductions"),
    "gain_missing_conditional_trace": ({"write_rb_gain": True, "write_conditional_trace": False,
                                        "write_unconditional_trace": True}, (), (),
                                       "RB gain requires both trace reductions"),
    "mean_disabled_nonempty_g_A": ({"write_mean": False}, ("mean_out",), ("g_A",),
                                   "g_A must be the setup-owned empty buffer when write_mean is false"),
    "mean_disabled_nonempty_mean_out": ({"write_mean": False}, ("g_A",), ("mean_out",),
                                        "mean_out shape does not match write_mean"),
    "mean_enabled_empty_g_A": ({"write_mean": True}, ("g_A",), ("mean_out",), "g_A exact capacity"),
    "mean_enabled_empty_mean_out": ({"write_mean": True}, ("mean_out",), ("g_A",),
                                     "mean_out shape does not match write_mean"),
    "conditional_enabled_empty_output": ({"write_conditional_variance": True}, ("conditional_out",), (),
                                         "conditional_out shape does not match write_conditional_variance"),
    "conditional_disabled_nonempty_output": ({"write_conditional_variance": False}, (), ("conditional_out",),
                                             "conditional_out shape does not match write_conditional_variance"),
    "unconditional_enabled_empty_output": ({"write_unconditional_variance": True}, ("unconditional_out",), (),
                                           "unconditional_out shape does not match write_unconditional_variance"),
    "unconditional_disabled_nonempty_output": ({"write_unconditional_variance": False}, (), ("unconditional_out",),
                                               "unconditional_out shape does not match write_unconditional_variance"),
}


@pytest.mark.parametrize(("native_case", "case_id"), [
    pytest.param("lowrank_posterior_compact_values_out", case_id, id=case_id)
    for case_id in _POSTERIOR_BOOLEAN_CASES
], indirect=["native_case"])
def test_posterior_boolean_conditions_reject_without_mutation(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]], case_id: str) -> None:
    """Invalid gain/trace and optional-storage conditions reach their exact host diagnostics."""
    op, template, _ = native_case
    args = _copy_operands(template)
    controls, empty, full, diagnostic = _POSTERIOR_BOOLEAN_CASES[case_id]
    args.update(controls)
    for name in empty:
        args[name] = torch.empty(0, dtype=torch.float32, device="cuda")
    for name in full:
        args[name] = torch.zeros_like(args["D"])
    if diagnostic == "g_A exact capacity":
        diagnostic = f"g_A must have exact shape ({args['D'].numel()})"
    before = {name: _storage_bytes(args[name]).clone() for name in _mutable_operands(op)}
    with pytest.raises(RuntimeError) as error:
        getattr(torch.ops.CAT, op)(*args.values())
    assert str(error.value) == diagnostic
    torch.cuda.synchronize()
    for name, expected in before.items():
        assert torch.equal(_storage_bytes(args[name]), expected), f"{case_id} changed {name}"


_LOGICAL_ZERO_OPERATIONS = (
    "compact_indexed_sgd_update_trusted_", "compact_indexed_momentum_update_trusted_",
    "compact_indexed_adamw_update_trusted_", "logical_segment_clip_sumsq_out",
)


@pytest.mark.parametrize(("native_case", "logical_zero"), [
    pytest.param(op, logical_zero, id=f"{op}-{'nonempty_logical_zero' if logical_zero else 'empty_materialised'}")
    for op in _LOGICAL_ZERO_OPERATIONS for logical_zero in (True, False)
], indirect=["native_case"])
def test_logical_zero_storage_conditions_reject_without_mutation(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]], logical_zero: bool) -> None:
    """Both inconsistent storage directions fail before parameters, latches or workspace change."""
    op, template, _ = native_case
    args = _copy_operands(template)
    field = "values" if op == "logical_segment_clip_sumsq_out" else "update"
    assert args["global_indices"].numel() > 0
    args["logical_zero"] = logical_zero
    size = args["global_indices"].numel() if logical_zero else 0
    args[field] = torch.zeros(size, dtype=torch.float32, device="cuda")
    before = {name: _storage_bytes(args[name]).clone() for name in _mutable_operands(op)}
    with pytest.raises(RuntimeError) as error:
        getattr(torch.ops.CAT, op)(*args.values())
    assert str(error.value) == f"{field} capacity is inconsistent with logical_zero"
    torch.cuda.synchronize()
    for name, expected in before.items():
        assert torch.equal(_storage_bytes(args[name]), expected), f"{op} changed {name}"


def test_posterior_all_true_gain_trace_reference() -> None:
    """The valid all-true gain/trace tuple executes with its numerical semantics reference."""
    from tests.cat import test_lowrank_native as lowrank

    _load_native()
    lowrank.test_lowrank_rb_gain_sets_gain_semantics_only_when_requested()

# Boolean controls have branches, rather than out-of-range numeric values.
# Their numerical consumers remain in _NUMERICAL_CASES and the optional-output tests.
_BOOLEAN_CONTROL_BRANCHES = {
    "has_bias": {False: "weight coordinates only", True: "weight and bias coordinates"},
    "logical_zero": {False: "materialised update", True: "empty update with state decay"},
    "project_small_matrices": {False: "no PSD projection", True: "PSD projection enabled"},
    "write_mean": {False: "empty mean output and g_A", True: "mean output with g_A"},
    "write_conditional_variance": {False: "empty conditional output", True: "conditional output"},
    "write_unconditional_variance": {False: "empty unconditional output", True: "unconditional output"},
    "write_conditional_trace": {False: "no conditional trace", True: "conditional trace"},
    "write_unconditional_trace": {False: "no unconditional trace", True: "unconditional trace"},
    "write_rb_gain": {False: "no gain", True: "gain with both traces required"},
}


def test_boolean_controls_have_explicit_valid_branch_classification(request: pytest.FixtureRequest) -> None:
    """Every guarded Boolean condition links to an actual collected acceptance case."""
    controls = {field.name for schema in _EXPECTED_SCHEMAS
                for field in torch._C.parse_schema(schema).arguments if str(field.type) == "bool"}
    assert controls == set(_BOOLEAN_CONTROL_BRANCHES)
    assert all(set(branches) == {False, True} for branches in _BOOLEAN_CONTROL_BRANCHES.values())
    assert _SCALAR_REJECTIONS["compact_indexed_adamw_update_with_second_moment_trusted_"][
        "logical_zero"] == ((True,), "^conditional-variance Adam rejects logical_zero$")
    required = {
        f"test_posterior_boolean_conditions_reject_without_mutation[{case_id}]"
        for case_id in _POSTERIOR_BOOLEAN_CASES
    }
    required.update(
        f"test_logical_zero_storage_conditions_reject_without_mutation[{op}-{direction}]"
        for op in _LOGICAL_ZERO_OPERATIONS for direction in ("nonempty_logical_zero", "empty_materialised"))
    required.update(
        f"test_python_scalar_controls_reject_without_mutation[{op}-bias_start--1]"
        for op in (*_LINEAR_OPS, "conv2d_selected_output_channel_backward_values"))
    required.add("test_python_scalar_controls_reject_without_mutation["
                 "compact_indexed_adamw_update_with_second_moment_trusted_-logical_zero-True]")
    required.add("test_posterior_all_true_gain_trace_reference")
    collected = {item.name for item in request.session.items if item.path == request.node.path}
    assert required <= collected, sorted(required - collected)


@pytest.mark.parametrize(("native_case", "control", "invalid", "diagnostic"), [
    pytest.param(op, control.split(":")[0], invalid, diagnostic,
                 id=f"{op}-{control}-{invalid}")
    for op, controls in _SCALAR_REJECTIONS.items()
    for control, (values, diagnostic) in controls.items() for invalid in values
], indirect=["native_case"])
def test_python_scalar_controls_reject_without_mutation(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]],
        control: str, invalid: int | float, diagnostic: str) -> None:
    """A single invalid Python control reaches its own guard before any mutable bytes change."""
    op, template, _ = native_case
    args = _copy_operands(template)
    assert control in args and not isinstance(args[control], torch.Tensor)
    if control == "bias_start" and "has_bias" in args and not args["has_bias"]:
        args["has_bias"] = True
        args["bias_start"] = args["weight_start"] + args["in_features"] * args["out_features"]
        args["values_out"] = torch.full(
            (args["bias_start"] + args["out_features"],), -17., device="cuda")
        getattr(torch.ops.CAT, op)(*args.values())
        torch.cuda.synchronize()
        assert args["fatal_selector_status"].item() == 0
    args[control] = invalid
    snapshots = {name: _storage_bytes(args[name]).clone() for name in _mutable_operands(op)}
    with pytest.raises(RuntimeError, match=diagnostic):
        getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    for name, before in snapshots.items():
        assert torch.equal(_storage_bytes(args[name]), before), f"{op}.{control} changed {name}"


@pytest.mark.parametrize("native_case", tuple(name for name in _NUMERICAL_CASES
                        if name != "publish_counted_partition_trusted_out"), indirect=True)
@pytest.mark.parametrize("defect", ("cpu", "dtype", "stride", "scalar"))
def test_complete_native_tensor_metadata(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]], defect: str) -> None:
    """Reject invalid device, dtype, stride and scalar shape for each applicable tensor operand."""
    op, template, _ = native_case
    for name, value in template.items():
        if not isinstance(value, torch.Tensor):
            continue
        args = _copy_operands(template)
        if defect == "cpu":
            args[name] = value.cpu()
        elif defect == "dtype":
            args[name] = value.to(torch.float64 if value.dtype != torch.float64 else torch.int32)
        elif defect == "stride":
            if value.numel() < 2:
                continue
            storage = torch.zeros(value.numel() * 2, dtype=value.dtype, device="cuda")
            args[name] = storage[::2].reshape(value.shape)
            args[name].copy_(value)
        else:
            if value.ndim != 0:
                continue
            args[name] = value.reshape(1).clone()
        snapshots = {key: _storage_bytes(args[key]).clone() for key in _mutable_operands(op)}
        with pytest.raises(RuntimeError):
            getattr(torch.ops.CAT, op)(*args.values())
        torch.cuda.synchronize()
        for key, before in snapshots.items():
            assert torch.equal(_storage_bytes(args[key]), before), f"{op}.{name} changed {key}"


@pytest.mark.parametrize("native_case", tuple(name for name in _NUMERICAL_CASES
                        if name not in {"probe_cuda", "seeded_dropout_out", "seeded_dropout_backward_out", "publish_counted_partition_trusted_out"}), indirect=True)
def test_native_fixed_rank_operands(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """Fixed-rank arrays reject an extra leading dimension before state mutation."""
    op, template, _ = native_case
    flexible = {"param", "parameter", "momentum_buf", "exp_avg", "exp_avg_sq"}
    for name, value in template.items():
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or name in flexible:
            continue
        if op in {"probe_cuda", "seeded_dropout_out", "seeded_dropout_backward_out"}:
            continue
        args = _copy_operands(template)
        args[name] = value.unsqueeze(0).clone()
        before = {key: _storage_bytes(args[key]).clone() for key in _mutable_operands(op)}
        with pytest.raises(RuntimeError):
            getattr(torch.ops.CAT, op)(*args.values())
        torch.cuda.synchronize()
        for key, expected in before.items():
            assert torch.equal(_storage_bytes(args[key]), expected), f"{op}.{name} changed {key}"


@pytest.mark.parametrize("native_case", tuple(name for name in _NUMERICAL_CASES
                        if name not in {"probe_cuda", "selected_mean_energy_fraction_out"}), indirect=True)
def test_native_required_capacity(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """Required output, descriptor and workspace capacities reject empty storage at fixed rank."""
    op, template, _ = native_case
    required = {
        "active_set_digest_out": "digest",
        "publish_full_active_out": "active active_parameter dormant_parameter active_owner dormant_owner active_gradient dormant_gradient active_pack dormant_pack mask operation_counts",
        "compact_indexed_values_copy_out": "values_out",
        "last_exact_query_compact_out": "values observed indices values_out",
        "cumulative_mean_query_compact_out": "values indices values_out",
        "ema_query_compact_out": "values observed indices values_out",
        "max_lookback_mean_query_compact_out": "values valid_count indices values_out",
        "publish_counted_partition_out": "active_out dormant_out active_parameter_descriptors dormant_parameter_descriptors parameter_starts parameter_stops",
        "lowrank_query_checked_add_probe": "measurement_error",
        "embedding_selected_backward_values_out": "values_out",
        "tied_embedding_backward_values_out": "values_out",
        "linear_selected_row_backward_values": "residual_workspace values_out",
        "linear_full_row_backward_values": "residual_workspace values_out",
        "linear_selected_input_adjoint_out": "output_compact selected_channel_ordinals",
        "linear_selected_backward_values": "values_out",
        "linear_all_active_backward_values": "values_out",
        "attention_head_backward_values_out": "values_out",
        "ffn_block_backward_values_out": "values_out",
        "moe_active_expert_backward_values_from_state_out": "values_out",
        "conv2d_selected_output_channel_backward_values": "values_out",
        "conv2d_all_active_selected_backward_values": "values_out",
        "conv2d_input_adjoint_out": "output",
        "conv2d_selected_input_adjoint_out": "output",
        "maxpool2d_adjoint_out": "output",
        "maxpool2d_selected_adjoint_out": "output",
        "batchnorm2d_selected_affine_backward_values": "values_out",
        "batchnorm2d_all_active_backward_values": "values_out",
        "residual_block_forward_out": "output conv1_state bn1_state relu1_state conv2_state bn2_state add_state bn1_batch_stats bn2_batch_stats",
        "residual_block_forward_active_out": "output conv1_state bn1_state relu1_state conv2_state bn2_state add_state bn1_batch_stats bn2_batch_stats",
        "residual_block_backward_values_out": "input_grad values_out conv1_state bn1_state relu1_state conv2_state bn2_state add_state bn1_batch_stats bn2_batch_stats",
        "conv_out_channel_ordinals_from_parameter_map_out": "selected_channel_ordinals conv2_weight_starts conv2_weight_stops conv2_bias_starts conv2_bias_stops classifier_segment_starts classifier_segment_stops",
        "lowrank_posterior_compact_values_out": "mean_out conditional_out unconditional_out query_i64 query_f64 algorithm_workspace solver_workspace operation_facts measurement_error",
        "lowrank_observe_active_compact_out": "D U_storage observe_i64 observe_f64 history_sequence history_negative_rows algorithm_workspace solver_workspace operation_facts measurement_error",
        "lowrank_observation_history_reset": "history_sequence history_negative_rows",
        "lowrank_variance_out": "variance_out factor",
        "seeded_dropout_out": "mask_out output_out",
        "seeded_dropout_backward_out": "grad_input_out mask",
        "logical_stream_clip_begin_out": "clip_partial_sums",
        "logical_segment_clip_sumsq_out": "workspace clip_partial_sums segment_descriptor",
        "logical_stream_clip_finalize_out": "workspace clip_partial_sums",
        "adam_prepare_step_": "step denominators group_membership",
        "sparse_segment_descriptor_out": "segment_descriptor parameter_starts parameter_stops",
        "compact_indexed_sgd_update_trusted_": "param",
        "compact_indexed_momentum_update_trusted_": "param momentum_buf",
        "compact_indexed_adamw_update_trusted_": "param exp_avg exp_avg_sq denominators",
        "compact_indexed_adamw_update_with_second_moment_trusted_": "param exp_avg exp_avg_sq denominators conditional_variance",
        "selector_select_out": "active_out dormant_out unit_scores unit_keys unit_order selected_unit_mask operation_counts active_parameter_descriptors dormant_parameter_descriptors active_schedule_digest_state scan_block_sums scan_block_offsets",
        "last_exact_observe_compact_out": "observed A g_A",
        "cumulative_mean_observe_compact_out": "count A g_A",
        "ema_observe_compact_out": "observed A g_A",
        "warmup_mean_observe_compact_out": "A g_A",
        "max_lookback_mean_observe_compact_out": "history write_position valid_count A g_A",
    }.get(op, "")
    for name in required.split():
        value = template[name]
        assert value.ndim and value.numel(), (op, name)
        args = _copy_operands(template)
        args[name] = value[:0].clone()
        before = {key: _storage_bytes(args[key]).clone() for key in _mutable_operands(op)}
        with pytest.raises(RuntimeError):
            getattr(torch.ops.CAT, op)(*args.values())
        torch.cuda.synchronize()
        for key, expected in before.items():
            assert torch.equal(_storage_bytes(args[key]), expected), f"{op}.{name} changed {key}"


_ZERO_COUNT_CASES = {
    "compact_indexed_values_copy_out": ("count", ("indices",), ("values_out",)),
    "embedding_selected_backward_values_out": ("active_count", ("active_indices",), ("values_out",)),
    "tied_embedding_backward_values_out": ("active_count", ("active_indices",), ("values_out",)),
    "linear_selected_backward_values": ("active_count", ("active_indices",), ("values_out",)),
    "attention_head_backward_values_out": ("active_count", ("active_indices",), ("values_out",)),
    "ffn_block_backward_values_out": ("active_count", ("active_indices",), ("values_out",)),
    "moe_active_expert_backward_values_from_state_out": ("active_count", ("active_indices",), ("values_out",)),
    "batchnorm2d_selected_affine_backward_values": ("active_count", ("active_indices",), ("values_out",)),
    "conv2d_selected_output_channel_backward_values": ("active_count", ("active_indices",), ("values_out",)),
    "linear_selected_input_adjoint_out": ("selected_channel_count", ("selected_channel_ordinals",), ("output_compact",)),
    "last_exact_observe_compact_out": ("active_count", ("A",), ("last_value", "observed")),
    "cumulative_mean_observe_compact_out": ("active_count", ("A",), ("mean", "count")),
    "ema_observe_compact_out": ("active_count", ("A",), ("ema", "observed")),
    "warmup_mean_observe_compact_out": ("active_count", ("A",), ("mean",)),
    "max_lookback_mean_observe_compact_out": ("active_count", ("A",), ("history", "running_sum", "write_position", "valid_count")),
    "seeded_dropout_out": ("element_count", (), ("output_out", "mask_out")),
    "seeded_dropout_backward_out": ("element_count", (), ("grad_input_out",)),
}


@pytest.mark.parametrize("native_case", tuple(_ZERO_COUNT_CASES), indirect=True)
def test_native_zero_count_preserves_poisoned_suffix(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """Counted operations do not read poisoned indices or overwrite outputs beyond an empty prefix."""
    op, template, _ = native_case
    count, indices, outputs = _ZERO_COUNT_CASES[op]
    args = _copy_operands(template)
    args[count].zero_()
    for name in indices:
        args[name].fill_(-1)
    before = {name: _storage_bytes(args[name]).clone() for name in outputs}
    getattr(torch.ops.CAT, op)(*args.values())
    torch.cuda.synchronize()
    for name, expected in before.items():
        assert torch.equal(_storage_bytes(args[name]), expected), (op, name)
    for name in ("fatal_status", "fatal_selector_status", "fatal_estimator_status", "device_status"):
        if name in args:
            assert args[name].item() == 0, (op, name)


@pytest.mark.parametrize("operation", ("conv", "pool"))
def test_selected_adjoint_empty_inputs(operation: str) -> None:
    """Zero-length selected input storage remains legal and yields a zero dense adjoint."""
    from tests.cat import test_nonlinear_native_acquisition as acquisition
    _load_native()
    acquisition.test_selected_adjoint_zero_selection_clears_output(operation)


def test_lowrank_optional_empty_outputs_and_zero_dormant_count() -> None:
    """Declared optional-output modes execute real posterior mathematics with empty active storage."""
    from tests.cat import test_lowrank_math as maths
    _load_native()
    maths.test_variance_only_query_accepts_zero_length_active_values()
    maths.test_zero_dormant_posterior_query_does_not_solve_or_write_outputs()


@pytest.mark.parametrize("native_case", ("lowrank_observe_active_compact_out", "lowrank_posterior_compact_values_out",
                        "logical_segment_clip_sumsq_out", "logical_stream_clip_finalize_out"), indirect=True)
def test_every_workspace_alignment(
        native_case: tuple[str, dict[str, Any], dict[str, torch.Tensor]]) -> None:
    """Aligned native byte workspaces reject a one-byte offset without changing state."""
    op, template, _ = native_case
    for name in ("workspace", "algorithm_workspace", "solver_workspace"):
        if name not in template:
            continue
        value = template[name]
        assert value.dtype == torch.uint8
        args = _copy_operands(template)
        allocation = torch.zeros(value.numel() + 1, dtype=torch.uint8, device="cuda")
        args[name] = allocation[1:]
        args[name].copy_(value)
        before = {key: _storage_bytes(args[key]).clone() for key in _mutable_operands(op)}
        with pytest.raises(RuntimeError, match="align"):
            getattr(torch.ops.CAT, op)(*args.values())
        torch.cuda.synchronize()
        for key, expected in before.items():
            assert torch.equal(_storage_bytes(args[key]), expected), f"{op}.{name} changed {key}"
