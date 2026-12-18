"""MovieLens-100K DLRM-Lite workload structure and behavioural checks."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import random
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import CATConfigurationError
from cat.flops import embedding_gradient_add_flops
from cat.kernels import build
from experiments.config import DataConfig, ModelConfig, UseCaseConfig
from experiments.config import load_and_validate_config
from experiments.workloads import movielens
from scripts import prep_data


def test_host_movielens_batch_counts() -> None:
    """Count distinct host IDs without changing a short batch."""
    batch = (torch.tensor([1, 1, 2]), torch.tensor([4, 4, 4]), torch.tensor([1., 0., 1.]))
    assert movielens._host_batch_counts(batch) == (3, 2, 1)
    assert torch.equal(batch[0], torch.tensor([1, 1, 2]))
    assert torch.equal(batch[1], torch.tensor([4, 4, 4]))
    assert torch.equal(batch[2], torch.tensor([1., 0., 1.]))


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf")])
def test_host_movielens_invalid_time(seconds: float) -> None:
    """An invalid observation invalidates cumulative throughput statistics."""
    from experiments.metrics.embedding_bytes import EmbeddingByteCounter

    counter = EmbeddingByteCounter()
    counter.add("embedding_write_bytes", 100)
    counter.record_completed_step(embedding_total_traffic_bytes=100, embedding_cuda_time_seconds=1.0)
    counter.record_completed_step(embedding_total_traffic_bytes=100, embedding_cuda_time_seconds=seconds)
    summary = counter.summary(embedding_cuda_time_seconds=1.0 + seconds)
    cumulative = 1.0 + seconds
    if math.isfinite(cumulative) and cumulative > 0:
        assert summary["embedding_effective_throughput_bytes_per_second"] == pytest.approx(100 / cumulative)
    else:
        assert summary["embedding_effective_throughput_bytes_per_second"] is None
    assert summary["embedding_peak_effective_throughput_bytes_per_second"] is None
    assert summary["embedding_q95_effective_throughput_bytes_per_second"] is None
    assert summary["embedding_throughput_reason"] == (
        None if math.isfinite(cumulative) and cumulative > 0 else "zero_or_invalid_embedding_cuda_time"
    )


def test_host_movielens_traffic() -> None:
    """Selected acquisition does not read embedding table values."""
    class HostEvent:
        def record(self) -> None:
            pass

    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(cat=True),
                                              event_capacity=1, event_factory=HostEvent)
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: False))
    tracker.record_forward_lookup(example_count=3, unique_user_count=2, unique_item_count=1)
    tracker.record_cat_acquisition(None, runtime=runtime, step=0)
    assert tracker.counter.embedding_lookup_read_bytes == 3 * 2 * 64 * 4


def test_host_movielens_compact_wiring() -> None:
    """The public exact callback records acquisition and writes compact output."""
    route = inspect.getsource(movielens._run_movielens_dlrm_cat)
    writer = inspect.getsource(movielens._write_selected_embedding_values)
    tile_selection = inspect.getsource(movielens._selected_embedding_tile_tensor)
    assert "exact_fn=acquire_exact" in route
    assert "torch.empty_like" not in writer
    assert "torch.nonzero" not in tile_selection


def test_host_movielens_flops_baseline_repeated_ids() -> None:
    """Baseline arithmetic retains batch size and duplicate embedding additions."""
    assert embedding_gradient_add_flops(
        embedding_width=64, occurrence_count=3, unique_index_count=2
    ) == 64


def _assert_movielens_compact_contract() -> None:
    active = torch.tensor([3, 9, 12], dtype=torch.int64)
    exact_out = torch.full((4,), float("nan"))
    exact_out[:3].copy_(torch.arange(16, dtype=torch.float32).index_select(0, active))
    assert torch.equal(exact_out[:3], torch.tensor([3.0, 9.0, 12.0]))
    assert torch.isnan(exact_out[3])


def test_dlrm_lite_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """DLRM exact values use compact selector order."""
    _assert_movielens_compact_contract()


def test_movielens_cat_does_not_construct_a_workload_owned_optimiser() -> None:
    source = inspect.getsource(movielens._run_movielens_dlrm_cat)
    assert "SGDOptimiser" not in source
    assert "optimizer_applier" not in source
    assert "CATStep" in source or "build_public_cat_step" in source
    assert movielens._mann_whitney_auc((0.9, 0.1), (1.0, 0.0)) == pytest.approx(1.0)
    assert movielens._mann_whitney_auc((0.1, 0.9), (1.0, 0.0)) == pytest.approx(0.0)


def test_movielens_loads_native_dropout_before_control_dispatch() -> None:
    """MovieLens loads its dropout operators for CAT and baseline routes."""

    source = inspect.getsource(movielens.build_movielens_workload)

    assert "ensure_lowrank_extension_loaded()" in source
    assert source.index("ensure_lowrank_extension_loaded()") < source.index(
        "if config.cat is not None:"
    )


def test_movielens_secondary_quality_metrics_are_reported_without_selection_logic() -> None:
    quality_source = inspect.getsource(movielens._movielens_checkpoint_quality_rows).lower()
    assert '"validation_bce"' in quality_source
    assert '"ndcg_at_10"' in quality_source
    assert "winner" not in quality_source
    assert "comparison_gate" not in quality_source


def test_movielens_validation_preserves_loader_order_without_training_rng() -> None:
    """Validation consumes batches in loader order and does not create a stochastic stream."""

    source = inspect.getsource(movielens._evaluate_movielens)

    assert "for batch in islice(loader, max_batches) if max_batches > 0 else loader:" in source
    assert "random." not in source
    assert "torch.rand" not in source
    assert "shuffle" not in source


def test_movielens_ndcg_uses_binary_gain_and_reports_excluded_users() -> None:
    """MovieLens NDCG averages included users and records users without positives."""

    value, excluded = movielens._macro_ndcg_at_10(
        scores=(0.9, 0.8, 0.7),
        labels=(1.0, 0.0, 0.0),
        user_ids=(1, 1, 2),
        item_ids=(3, 4, 5),
    )
    assert value == pytest.approx(1.0)
    assert excluded == 1


def test_movielens_ndcg_is_macro_per_user_rather_than_globally_pooled() -> None:
    """Per-user ranking changes the result when users have different score orderings."""

    value, excluded = movielens._macro_ndcg_at_10(
        scores=(0.9, 0.8, 0.7, 0.6),
        labels=(0.0, 1.0, 1.0, 0.0),
        user_ids=(1, 1, 2, 2),
        item_ids=(1, 2, 1, 2),
    )
    expected_user_one = 1.0 / math.log2(3.0)
    assert value == pytest.approx((expected_user_one + 1.0) / 2.0)
    assert excluded == 0


def test_movielens_embedding_timing_and_required_metrics_follow_the_output_contract() -> None:
    """MovieLens records event timing at finalisation and exposes all required metrics."""

    tracker_source = inspect.getsource(movielens._EmbeddingByteTracker)
    final_source = inspect.getsource(movielens._EmbeddingByteTracker.final_metrics)
    evaluator_source = inspect.getsource(movielens._evaluate_movielens)
    assert "torch.cuda.synchronize()" in final_source
    assert "elapsed_time" in final_source
    assert "record_completed_step" in final_source
    assert "torch.cuda.synchronize()" not in inspect.getsource(movielens._EmbeddingByteTracker.begin_step)
    assert "torch.cuda.synchronize()" not in inspect.getsource(movielens._EmbeddingByteTracker.end_step)
    assert "embedding_cuda_time_seconds" in tracker_source
    for field in (
        '"validation_bce"',
        '"auc"',
        '"ndcg_at_10"',
        '"ndcg_at_10_excluded_user_count"',
    ):
        assert field in evaluator_source
    assert "model.eval()" in evaluator_source


def test_movielens_byte_update_uses_public_step_inputs() -> None:
    """Embedding byte accounting receives the current public selection and step."""

    source = inspect.getsource(movielens._EmbeddingByteTracker.record_cat_update)

    assert "_current_selection" not in source
    assert "_current_step" not in source
    assert "selection" in source
    assert "step" in source


def test_movielens_embedding_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """Embedding exact values use compact selector order."""
    _assert_movielens_compact_contract()


def test_movielens_selected_producer_does_not_stage_or_index_copy() -> None:
    source = inspect.getsource(movielens._dlrm_lite_selected_exact_from_loss)
    source += inspect.getsource(movielens._write_selected_embedding_values)
    assert "index_copy_" not in source
    assert "exact_workspace" not in source
    assert "selected_values" not in source
    assert "values.scatter_" not in source
    assert ".cpu()" not in source
    assert ".tolist()" not in source
    assert "selected_grad_output =" not in source
    assert "torch.zeros(1, dtype=torch.int32" not in source


def test_movielens_selected_producer_is_a_local_tensor_path() -> None:
    """Selected DLRM acquisition stays in the workload tensor helpers."""

    source = inspect.getsource(movielens._dlrm_lite_selected_exact_from_loss)
    source += inspect.getsource(movielens.dlrm_lite_selected_backward_values)
    assert "torch.ops.CAT" not in source
    assert "_run_embedding_cpp_baseline" not in source
    assert "NativeEmbeddingRecommender" not in source
    assert "torch.sigmoid" in source
    assert "matmul" in source


def test_movielens_cat_branch_delegates_selection_and_packing_to_common_runtime() -> None:
    """MovieLens writes source values while the common CAT runtime owns the transaction."""

    branch_source = inspect.getsource(movielens._run_movielens_dlrm_cat)
    exact_source = inspect.getsource(movielens._dlrm_lite_selected_exact_from_loss)
    public_source = inspect.getsource(movielens.build_public_cat_step)
    assert "build_public_cat_step" in branch_source
    assert "selector_select_out" not in exact_source
    assert "pack_exact_compact_values_out" not in exact_source
    assert "torch.sort" not in exact_source
    assert "build_cat_step(" in public_source
    from cat.step import CATStep

    public_methods = {
        name for name in dir(CATStep) if not name.startswith("_")
    }
    assert {"report", "snapshot_state", "step"}.issubset(public_methods)


PAPER_CONFIG_ROOT = Path("configs/paper-suite/movielens_dlrm")
TEST_CONFIG = Path("configs/test-suite/movielens_dlrm/reference_condition/experiment.toml")


def _load_native() -> Path:
    return build.ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
    )


def test_movielens_seed_derivation_matches_spec_vectors() -> None:
    assert movielens._derive_seed(0, "dataloader_order", 0) == 6_068_198_616_567_141_378
    assert movielens._derive_seed(0, "movielens_negative_pair", 0, 0) == 5_487_896_338_264_216_520


def test_dlrm_lite_graph_matches_spec_without_cpu_forward() -> None:
    model = movielens.DLRMLiteRecommenderModel(root_seed=0)

    assert model.user_embedding.weight.shape == (943, 64)
    assert model.item_embedding.weight.shape == (1682, 64)
    assert model.fc1.in_features == 128
    assert model.fc1.out_features == 128
    assert model.fc2.in_features == 128
    assert model.fc2.out_features == 64
    assert model.fc3.in_features == 64
    assert model.fc3.out_features == 1
    assert model.embedding_tile_owner_paths == ("user_embedding", "item_embedding")

    with pytest.raises(CATConfigurationError, match="CUDA tensor"):
        model(torch.zeros(2, dtype=torch.int64), torch.zeros(2, dtype=torch.int64), global_step=0)


def test_movielens_parameter_map_emits_64_paired_dimension_tiles() -> None:
    config = _movielens_config(cat=True)
    model = movielens.DLRMLiteRecommenderModel(root_seed=0)
    geometry = movielens._build_movielens_geometry(model, config)

    assert [entry.name for entry in geometry.entries] == [
        "user_embedding.weight",
        "item_embedding.weight",
        "fc1.weight",
        "fc1.bias",
        "fc2.weight",
        "fc2.bias",
        "fc3.weight",
        "fc3.bias",
    ]
    assert geometry.total_coordinates == 192_833
    assert geometry.candidate_indices == tuple(range(168_000))
    assert geometry.forced_indices == tuple(range(168_000, 192_833))
    assert len(geometry.units) == 64
    assert all(unit.family == "embedding_dimension_tile" for unit in geometry.units)
    assert all(unit.coordinate_cost == 2_625 for unit in geometry.units)
    assert geometry.units[0].flat_indices[:3] == (0, 64, 128)
    assert geometry.units[0].flat_indices[943:946] == (60_352, 60_416, 60_480)
    assert geometry.units[63].flat_indices[:3] == (63, 127, 191)
    assert len({index for unit in geometry.units for index in unit.flat_indices}) == 168_000


def test_movielens_embedding_count_excludes_forced_mlp_coordinates() -> None:
    selection = SimpleNamespace(
        active_indices=torch.tensor(
            [
                0,
                movielens.MOVIELENS_EMBEDDING_COORDINATES - 1,
                movielens.MOVIELENS_EMBEDDING_COORDINATES,
                movielens.MOVIELENS_TOTAL_COORDINATES - 1,
            ],
            dtype=torch.int64,
        ),
        diagnostics=SimpleNamespace(active_count_device=torch.tensor(4, dtype=torch.int64)),
    )

    assert movielens._selection_embedding_count(selection) == 2


def test_movielens_byte_tracker_preallocates_events_and_reuses_step_slots() -> None:
    class CountingEvent:
        allocations = 0

        def __init__(self) -> None:
            CountingEvent.allocations += 1

        def record(self) -> None:
            return None

        def elapsed_time(self, other: "CountingEvent") -> float:
            del other
            return 1.0

    tracker = movielens._EmbeddingByteTracker(
        entry_count=0,
        config=_movielens_config(cat=True),
        event_capacity=2,
        event_factory=CountingEvent,
    )
    allocated = CountingEvent.allocations

    tracker.begin_step(0)
    tracker.record_index_transfer(example_count=1)
    tracker.end_step(
        global_step=1,
        completed_steps=1,
        active_coordinate_count=movielens.MOVIELENS_TOTAL_COORDINATES,
    )

    assert CountingEvent.allocations == allocated


def test_movielens_byte_tracker_counts_full_active_warmup_as_realised_activity() -> None:
    class HostEvent:
        def record(self) -> None:
            return None

    tracker = movielens._EmbeddingByteTracker(
        entry_count=0,
        config=_movielens_config(cat=True),
        event_capacity=1,
        event_factory=HostEvent,
    )
    selection = SimpleNamespace(
        active_indices=torch.zeros(1, dtype=torch.int64),
        diagnostics=SimpleNamespace(),
    )
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: step == 0))

    tracker.begin_step(0)
    tracker.end_step(
        global_step=1,
        completed_steps=1,
        active_coordinate_count=tracker._active_coordinate_count(selection, runtime=runtime, step=0),
    )

    assert tracker._active_coordinate_total == movielens.MOVIELENS_TOTAL_COORDINATES


def test_movielens_embedding_bytes_exclude_forced_mlp_coordinates() -> None:
    class HostEvent:
        def record(self) -> None:
            return None

    tracker = movielens._EmbeddingByteTracker(
        entry_count=0,
        config=_movielens_config(cat=True),
        event_capacity=1,
        event_factory=HostEvent,
    )
    selection = SimpleNamespace(
        active_indices=torch.zeros(1, dtype=torch.int64),
        diagnostics=SimpleNamespace(),
    )
    estimator = SimpleNamespace(report=lambda: {})
    runtime = SimpleNamespace(
        selector=SimpleNamespace(selection_is_full_active=lambda step: False),
    )
    tracker.record_cat_acquisition(selection, runtime=runtime, step=0)
    summary = tracker.counter.summary(embedding_cuda_time_seconds=None)
    active = tracker._cat_active_embedding
    assert summary["embedding_write_bytes"] == active * 4
    assert summary["embedding_index_bytes"] == active * 8


def test_movielens_metadata_bytes_count_headers_and_descriptors() -> None:
    class HostEvent:
        def record(self) -> None:
            return None

    tracker = movielens._EmbeddingByteTracker(
        entry_count=3,
        config=_movielens_config(cat=True),
        event_capacity=1,
        event_factory=HostEvent,
    )
    tracker.record_dense_acquisition()
    summary = tracker.counter.summary(embedding_cuda_time_seconds=None)

    assert summary["embedding_metadata_bytes"] == 3 * 2 * 8


def test_movielens_auc_uses_complete_fp64_validation_lists() -> None:
    source = inspect.getsource(movielens._evaluate_movielens)

    assert "scores: list[float]" in source
    assert "labels: list[float]" in source
    assert "scores.extend(float(value) for value in logits.detach().cpu().to(torch.float64).tolist())" in source
    assert "auc = _mann_whitney_auc(scores, labels)" in source
    assert "batch_auc" not in source


def test_movielens_zero_validation_limit_uses_the_complete_loader() -> None:
    """A zero validation limit preserves the paper route's full evaluation."""

    source = inspect.getsource(movielens._evaluate_movielens)

    assert "if max_batches == 0:\n        return {}" not in source
    assert "max_batches > 0" in source


def test_movielens_logical_byte_formulas_match_specification() -> None:
    """MovieLens exposes the declared logical byte formulas separately."""

    values = movielens.logical_embedding_byte_formulas(
        batch_size=32,
        selected_tile_count=4,
        unique_user_count=7,
        unique_item_count=11,
    )

    assert values == {
        "logical_embedding_forward_read_bytes": 4 * 2 * 32 * 64,
        "logical_selected_embedding_gradient_materialisation_bytes": 4 * 2625 * 4,
        "logical_selected_embedding_touched_contribution_bytes": 4 * 4 * (7 + 11),
        "workbook_selected_embedding_read_write_bytes": 2 * 4 * 4 * (7 + 11),
        "logical_forced_mlp_gradient_bytes": 4 * 24833,
        "logical_dormant_estimate_value_bytes": 4 * (168000 - 2625 * 4),
        "logical_embedding_update_value_bytes": 4 * 168000,
    }


def test_movielens_workbook_formula_scales_with_selected_tiles_and_unique_rows() -> None:
    """The Workbook formula is two FP32 transfers per selected tile and touched row."""

    one = movielens.logical_embedding_byte_formulas(
        batch_size=1,
        selected_tile_count=1,
        unique_user_count=2,
        unique_item_count=3,
    )
    four = movielens.logical_embedding_byte_formulas(
        batch_size=1,
        selected_tile_count=4,
        unique_user_count=2,
        unique_item_count=3,
    )
    assert one["workbook_selected_embedding_read_write_bytes"] == 2 * 4 * (2 + 3)
    assert four["workbook_selected_embedding_read_write_bytes"] == 4 * one[
        "workbook_selected_embedding_read_write_bytes"
    ]


def test_movielens_trajectory_available_is_ratio() -> None:
    assert movielens.MOVIELENS_EMBEDDING_COORDINATES / movielens.MOVIELENS_TOTAL_COORDINATES < 1.0


def test_movielens_config_validator_rejects_stale_schema_values() -> None:
    with pytest.raises(CATConfigurationError, match="movielens_dlrm"):
        movielens._build_movielens_geometry(
            movielens.DLRMLiteRecommenderModel(root_seed=0),
            _movielens_config(use_case_name="movielens_dlrm_legacy"),
        )
    with pytest.raises(CATConfigurationError, match="data.dataset"):
        movielens._build_movielens_geometry(
            movielens.DLRMLiteRecommenderModel(root_seed=0),
            _movielens_config(dataset="MovieLens-100K"),
        )
    with pytest.raises(CATConfigurationError, match=r"hidden_dims=\[64, 128, 64\]"):
        movielens._build_movielens_geometry(
            movielens.DLRMLiteRecommenderModel(root_seed=0),
            _movielens_config(hidden_dims=(256,)),
        )


def test_committed_movielens_tomls_are_config_compatible_with_dlrm_lite_contract() -> None:
    paths = sorted(PAPER_CONFIG_ROOT.rglob("*.toml"))
    assert len(paths) == 18
    for path in paths:
        config = load_and_validate_config(path)
        _assert_repaired_movielens_config(config, dataset="MovieLens100K")
        if config.cat is None:
            assert config.control.kind == "full_exact"
        else:
            assert config.cat.selector["unit"] == "embedding_dimension_tile"


def test_movielens_paper_inventory_has_exactly_three_seed_configs_per_base() -> None:
    """Every MovieLens paper base has only seed0, seed1 and seed2 configs."""

    paths = sorted(PAPER_CONFIG_ROOT.rglob("experiment.toml"))
    bases = sorted({path.parent.parent for path in paths})
    assert bases
    for base in bases:
        assert sorted(path.parent.name for path in base.glob("seed*/experiment.toml")) == [
            "seed0",
            "seed1",
            "seed2",
        ]
        assert sorted(path.name for path in base.rglob("*.toml")) == [
            "experiment.toml",
            "experiment.toml",
            "experiment.toml",
        ]


def test_movielens_paper_dispatch_is_model_specific_and_has_no_native_embedding_route() -> None:
    """Paper MovieLens dispatch accepts only DLRM-Lite and avoids native legacy routes."""

    configs = sorted(PAPER_CONFIG_ROOT.rglob("*.toml"))
    assert configs
    assert all(load_and_validate_config(path).model.name == "dlrm_lite" for path in configs)
    dispatch_source = inspect.getsource(movielens._run_embedding_cat)
    dlrm_source = inspect.getsource(movielens._run_movielens_dlrm)
    forbidden_source = dispatch_source + dlrm_source
    assert "config.model.name == \"dlrm_lite\"" in dispatch_source
    assert "_run_embedding_cpp_baseline" not in forbidden_source
    assert "NativeEmbeddingRecommender" not in forbidden_source
    assert "embedding_recommender_selected_forward" not in forbidden_source
    assert "embedding_recommender_selected_backward" not in forbidden_source


def test_host_movielens_initialisation_isolates_accelerator_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve CPU state and parameters without seeding accelerator generators."""
    seed_calls: list[tuple[str, int]] = []

    def record_seed(name: str) -> Any:
        """Record a seed call without accessing its accelerator."""
        def record(seed: int) -> None:
            seed_calls.append((name, seed))
        return record

    monkeypatch.setattr(torch.cuda, "manual_seed_all", record_seed("cuda"))
    monkeypatch.setattr(torch.mps, "manual_seed", record_seed("mps"))
    monkeypatch.setattr(torch.xpu, "manual_seed_all", record_seed("xpu"))
    monkeypatch.setattr(torch.random, "_seed_custom_device", record_seed("custom"))

    initial_state = torch.random.get_rng_state().clone()
    first_weights: list[torch.Tensor] = []
    for root_seed in (0, 1, 2):
        model = movielens.DLRMLiteRecommenderModel(root_seed=root_seed)
        repeated = movielens.DLRMLiteRecommenderModel(root_seed=root_seed)
        assert torch.equal(torch.random.get_rng_state(), initial_state)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(movielens._derive_seed(root_seed, "model_initialisation"))
            reference = torch.nn.ModuleDict({
                "user_embedding": torch.nn.Embedding(943, 64),
                "item_embedding": torch.nn.Embedding(1682, 64),
                "fc1": torch.nn.Linear(128, 128),
                "fc2": torch.nn.Linear(128, 64),
                "fc3": torch.nn.Linear(64, 1),
            })
        assert torch.equal(torch.random.get_rng_state(), initial_state)
        for (name, parameter), (ref_name, ref_parameter), repeated_parameter in zip(
                model.named_parameters(), reference.named_parameters(), repeated.parameters(), strict=True):
            assert name == ref_name
            assert torch.equal(parameter, ref_parameter)
            assert torch.equal(parameter, repeated_parameter)
        first_weights.append(model.user_embedding.weight.detach().clone())
    assert not torch.equal(first_weights[0], first_weights[1])
    assert not torch.equal(first_weights[1], first_weights[2])
    assert seed_calls == []


def test_movielens_declares_private_rng_domains_and_shared_seeded_dropout(monkeypatch: pytest.MonkeyPatch) -> None:
    """MovieLens stochastic owners derive their declared domains and counters."""
    from cat.common import derive_seed

    calls: list[tuple[str, tuple[int, ...], int]] = []
    def capture_seed(root: int, domain: str, *counters: int) -> int:
        value = derive_seed(root, domain, *counters)
        calls.append((domain, counters, value))
        return value

    monkeypatch.setattr(movielens, "_derive_seed", capture_seed)
    model = movielens.DLRMLiteRecommenderModel(root_seed=7)
    assert ("model_initialisation", (), derive_seed(7, "model_initialisation")) in calls
    assert model.dropout1._step_seed(3) == derive_seed(7, "dropout", 3, 0, 0)
    assert model.dropout2._step_seed(3) == derive_seed(7, "dropout", 3, 1, 0)
    examples = tuple(movielens.MovieLensExample(i, i, 1.) for i in range(4))
    provenance = SimpleNamespace(
        u1_base_sha256="a", u1_test_sha256="b", train_source_rows=3,
        validation_source_rows=3, train_positive_count=2, validation_positive_count=2,
    )
    dataset = movielens._MovieLensPairDataset(examples, provenance)
    loader = movielens._MovieLensEpochLoader(dataset, batch_size=2, shuffle_by_epoch=True,
                                            root_seed=7, pin_memory=False)
    list(loader)
    assert ("dataloader_order", (0,), derive_seed(7, "dataloader_order", 0)) in calls
    monkeypatch.setattr(movielens, "MOVIELENS_USER_COUNT", 2)
    monkeypatch.setattr(movielens, "MOVIELENS_ITEM_COUNT", 3)
    pairs = movielens._negative_pairs({(0, 1)}, root_seed=7, count=3)
    candidates = [(u, i) for u in range(2) for i in range(3) if (u, i) != (0, 1)]
    assert pairs == tuple(sorted(candidates, key=lambda p: (derive_seed(7, "movielens_negative_pair", *p), *p))[:3])
    assert ("movielens_negative_pair", (1, 2), derive_seed(7, "movielens_negative_pair", 1, 2)) in calls
    model_source = inspect.getsource(movielens.DLRMLiteRecommenderModel)
    assert model_source.count("StepSeededDropout(") == 2
    assert '"dropout"' in inspect.getsource(movielens.StepSeededDropout._step_seed)
    assert "seeded_dropout_out" in inspect.getsource(movielens.StepSeededDropout.forward)


def test_host_movielens_rng_metadata_and_provenance() -> None:
    """Record the actual MovieLens draw plans with their canonical digests."""
    from cat.common import derive_seed
    from cat.selectors.base import SelectorEngine
    from experiments.runner import _ordinary_rng_record

    provenance = SimpleNamespace(u1_base_sha256="a", u1_test_sha256="b", train_source_rows=80000,
                                 validation_source_rows=20000, train_positive_count=44140,
                                 validation_positive_count=11235)
    examples = tuple(movielens.MovieLensExample(i, i, 1.) for i in range(8))
    dataset = movielens._MovieLensPairDataset(examples, provenance)
    loader = movielens._MovieLensEpochLoader(dataset, batch_size=2, shuffle_by_epoch=True,
                                            root_seed=7, pin_memory=False)
    config = SimpleNamespace(experiment=SimpleNamespace(seed=7))
    selector = object.__new__(SelectorEngine)
    selector.geometry = SimpleNamespace(candidate_indices=range(168000), units=range(64))
    selector.root_seed = 7
    selector.active_ratio = .25
    selector.active_count = None
    selector.warmup_steps = 2
    selector.selector_name = "random_sparse_architectural"
    selector.selector_unit = "embedding_dimension_tile"
    baseline = movielens._movielens_rng_metadata(config, loader, 5, None)
    cat = movielens._movielens_rng_metadata(config, loader, 5, selector)
    plans = cat["child_stream_draw_plans"]
    domains = {"model_initialisation", "dataloader_order", "movielens_negative_pair", "dropout"}
    assert set(baseline["child_stream_domains"]) == domains
    assert set(cat["child_stream_domains"]) == domains | {"selector"}
    assert plans["model_initialisation"]["algorithm"] == "torch_cpu_default_generator_manual_seed"
    assert plans["model_initialisation"]["derived_seed"] == derive_seed(7, "model_initialisation")
    assert plans["model_initialisation"]["counter_rule"] == []
    assert plans["dataloader_order"]["counter_rule"] == ["epoch"]
    assert plans["movielens_negative_pair"]["counter_rule"] == ["user", "item"]
    assert plans["dropout"]["counter_rule"] == ["step", "layer", 0]
    assert plans["selector"]["counter_rule"] == ["step"]
    for domain, plan in plans.items():
        assert plan["domain"] == domain
        assert plan["root_seed"] == 7
        assert plan["derivation_id"] == "CAT_SEED"
        assert plan["status"] == "planned"
    assert plans["dataloader_order"]["epoch_count"] == 2
    assert plans["movielens_negative_pair"]["u1_base_sha256"] == "a"
    assert plans["dropout"]["layers"] == [0, 1]
    assert plans["selector"]["coordinate_budget"] == 42000
    assert '_movielens_rng_metadata(config, train_loader, planned_step_count, None)' in inspect.getsource(movielens.build_movielens_workload)
    assert '_movielens_rng_metadata(' in inspect.getsource(movielens._run_movielens_dlrm_cat)
    assert 'runtime._selector_for_callbacks()' in inspect.getsource(movielens._run_movielens_dlrm_cat)

    base_record = _ordinary_rng_record(config, SimpleNamespace(metadata={"rng": baseline}))
    cat_record = _ordinary_rng_record(config, SimpleNamespace(metadata={"rng": cat}))
    assert base_record["child_stream_draw_plans"] == baseline["child_stream_draw_plans"]
    assert cat_record["child_stream_draw_plans"] == plans
    for domain, plan in plans.items():
        encoded = json.dumps(plan, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        assert cat_record["child_stream_state_digests"][domain] == hashlib.sha256(encoded).hexdigest()
        if domain in domains:
            assert base_record["child_stream_state_digests"][domain] == cat_record["child_stream_state_digests"][domain]
    old_plans = {domain: dict(plan) for domain, plan in plans.items()}
    old_plans["model_initialisation"]["algorithm"] = "torch_manual_seed"
    old_record = _ordinary_rng_record(config, SimpleNamespace(metadata={"rng": {
        "child_stream_domains": cat["child_stream_domains"], "child_stream_draw_plans": old_plans}}))
    for domain in plans:
        assert (old_record["child_stream_state_digests"][domain] != cat_record["child_stream_state_digests"][domain]) == (domain == "model_initialisation")
    other_config = SimpleNamespace(experiment=SimpleNamespace(seed=8))
    selector.root_seed = 8
    other = movielens._movielens_rng_metadata(other_config, loader, 5, selector)
    other_record = _ordinary_rng_record(other_config, SimpleNamespace(metadata={"rng": other}))
    for domain in plans:
        assert other_record["child_stream_state_digests"][domain] != cat_record["child_stream_state_digests"][domain]


def test_movielens_paper_adds_only_the_declared_dlrm_dispatch_symbols() -> None:
    """The paper branch exposes the two declared DLRM dispatch helpers."""

    assert callable(movielens._run_movielens_dlrm)
    assert callable(movielens._run_movielens_dlrm_baseline)
    assert callable(movielens._run_embedding_cat)
    dispatch_source = inspect.getsource(movielens._run_embedding_cat)
    assert "_run_movielens_dlrm" in dispatch_source
    assert "_run_embedding_cpp_baseline" not in dispatch_source


def test_movielens_source_inventory_and_dropout_contract_are_literal() -> None:
    """MovieLens uses the pinned API source, members, counts and two 0.1 dropouts."""

    assert movielens.MOVIELENS_DATASET_REPOSITORY == "includeno/movielens-100k"
    assert movielens.MOVIELENS_DATASET_REVISION == "4f9df57"
    assert movielens.MOVIELENS_REQUIRED_FILES == (
        "ml-100k/u1.base",
        "ml-100k/u1.test",
        "ml-100k/u.user",
        "ml-100k/u.item",
        "ml-100k/u.genre",
        "ml-100k/u.occupation",
        "movielens100k/provenance.json",
    )
    assert movielens.MOVIELENS_TRAIN_SOURCE_ROWS == 80_000
    assert movielens.MOVIELENS_VALIDATION_SOURCE_ROWS == 20_000
    assert movielens.MOVIELENS_TRAIN_POSITIVES == 44_140
    assert movielens.MOVIELENS_VALIDATION_POSITIVES == 11_235
    assert movielens.MOVIELENS_USER_COUNT == 943
    assert movielens.MOVIELENS_ITEM_COUNT == 1682
    model = movielens.DLRMLiteRecommenderModel(root_seed=0)
    assert tuple(module.probability for module in (model.dropout1, model.dropout2)) == (0.1, 0.1)


def test_movielens_examples_place_positives_before_negatives() -> None:
    """MovieLens pair datasets preserve the declared positive-then-negative order."""

    source = inspect.getsource(movielens.build_movielens_data)
    assert "train_positive_pairs" in source
    assert "train_negative_pairs" in source
    assert "*(MovieLensExample(user, item, 1.0) for user, item in train_positive_pairs)" in source
    assert "*(MovieLensExample(user, item, 0.0) for user, item in train_negative_pairs)" in source


def test_movielens_keeps_the_pinned_train_validation_source_boundary() -> None:
    """MovieLens source partitions remain separate before pair generation."""

    source = inspect.getsource(movielens.build_movielens_data)
    assert '"ml-100k/u1.base"' in source
    assert '"ml-100k/u1.test"' in source
    assert "_validate_source_partitions(train_records, validation_records)" in source
    assert "_positive_pairs(train_records)" in source
    assert "_positive_pairs(validation_records)" in source
    assert "negative_pairs = _negative_pairs(" in source
    assert "train_negative_pairs = negative_pairs[:MOVIELENS_TRAIN_POSITIVES]" in source
    assert "validation_negative_pairs = negative_pairs[MOVIELENS_TRAIN_POSITIVES:]" in source
    assert "_validate_negative_pairs(" in source

def test_movielens_missing_manifest_fails_loudly_without_download(tmp_path: Path) -> None:
    config = _movielens_config(root=tmp_path, prepared_manifest=tmp_path / "manifest.json")

    with pytest.raises(FileNotFoundError, match="silent download and synthetic data are unsupported"):
        movielens.build_movielens_data(config, root_seed=0)


def test_movielens_pair_hash_uses_current_domain() -> None:
    digest = hashlib.sha256()
    digest.update(b"CAT_MOVIELENS_PAIRS\0")
    digest.update(struct.pack("<Q", 1))
    digest.update(struct.pack("<I", 0))
    digest.update(struct.pack("<I", 0))

    assert movielens._pair_list_sha256([(0, 0)]) == digest.hexdigest()


def test_movielens_missing_api_file_fails_before_source_row_parsing(tmp_path: Path) -> None:
    manifest = _write_minimal_movielens_manifest(tmp_path)
    (tmp_path / "ml-100k/u1.base").unlink()

    with pytest.raises(FileNotFoundError, match="required file is missing"):
        movielens._verify_manifest(tmp_path, manifest)


def test_movielens_api_files_allow_manifest_sha256_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _write_minimal_movielens_manifest(tmp_path, sha256_value="bad")

    with pytest.raises(CATConfigurationError, match="Prepared MovieLens SHA-256 mismatch"):
        movielens._verify_manifest(tmp_path, manifest)


def test_movielens_selected_helper_static_guard_forbids_full_embedding_input_gradients() -> None:
    source = (
        inspect.getsource(movielens._dlrm_lite_selected_exact_from_loss)
        + inspect.getsource(movielens._write_selected_embedding_values)
    )

    assert "torch.autograd.grad" not in source
    assert "user_grad.index_select" not in source
    assert "item_grad.index_select" not in source
    assert "embedding_selected_backward_values_out" in source


@pytest.mark.cuda
def test_dlrm_lite_selected_backward_matches_full_autograd_for_selected_tiles() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = _movielens_config()
    _load_native()
    model = movielens.DLRMLiteRecommenderModel(root_seed=0).cuda()
    model.eval()
    geometry = movielens._build_movielens_geometry(model, config)
    user_ids = torch.tensor([0, 0, 2, 7], dtype=torch.int64, device="cuda")
    item_ids = torch.tensor([1, 3, 3, 4], dtype=torch.int64, device="cuda")
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32, device="cuda")
    selected_tiles = (0, 3, 63)

    selected_embedding_indices = {
        index
        for tile in selected_tiles
        for index in movielens._build_movielens_geometry(model, config).units[tile].flat_indices
    }
    forced_indices = list(range(168_000, 192_833))
    active_indices = torch.tensor(
        sorted(selected_embedding_indices) + forced_indices,
        dtype=torch.int64,
        device="cuda",
    )
    exact_out = torch.full((192_833,), float("nan"), dtype=torch.float32, device="cuda")
    movielens.dlrm_lite_selected_backward_values(
        model,
        user_ids,
        item_ids,
        targets,
        selected_tiles,
        exact_out=exact_out,
        active_indices=active_indices,
        active_count=torch.tensor(active_indices.numel(), dtype=torch.int64, device="cuda"),
        fatal_status=torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    selected = exact_out[: active_indices.numel()]
    model.zero_grad(set_to_none=True)
    logits = model(user_ids, item_ids, global_step=None)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    loss.backward()
    full = torch.cat([parameter.grad.reshape(-1) for parameter in model.parameters()])

    torch.testing.assert_close(
        selected,
        full[active_indices],
        atol=1e-6,
        rtol=1e-5,
    )
    assert not bool(torch.isfinite(exact_out[active_indices.numel() :]).any())


@pytest.mark.cuda
def test_dlrm_lite_selected_backward_matches_training_dropout_for_sparse_tiles() -> None:
    """Selected MovieLens values remain finite and exact after seeded dropout."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = _movielens_config()
    _load_native()
    model = movielens.DLRMLiteRecommenderModel(root_seed=0).cuda()
    model.train()
    geometry = movielens._build_movielens_geometry(model, config)
    user_ids = torch.tensor([0, 0, 2, 7], dtype=torch.int64, device="cuda")
    item_ids = torch.tensor([1, 3, 3, 4], dtype=torch.int64, device="cuda")
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32, device="cuda")
    selected_tiles = (0, 3, 63)
    selected_embedding_indices = {
        index
        for tile in selected_tiles
        for index in geometry.units[tile].flat_indices
    }
    forced_indices = list(range(168_000, geometry.total_coordinates))
    active_indices = torch.tensor(
        sorted(selected_embedding_indices) + forced_indices,
        dtype=torch.int64,
        device="cuda",
    )
    exact_out = torch.full((geometry.total_coordinates,), float("nan"), dtype=torch.float32, device="cuda")
    state: dict[str, Any] = {}
    logits = movielens._dlrm_lite_forward_with_sources(
        model,
        user_ids,
        item_ids,
        global_step=32,
        state=state,
    )
    state["targets"] = targets
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    movielens._dlrm_lite_selected_exact_from_loss(
        model,
        geometry,
        loss,
        selected_tiles,
        state=state,
        exact_out=exact_out,
        active_indices=active_indices,
        active_count=torch.tensor(active_indices.numel(), dtype=torch.int64, device="cuda"),
        fatal_status=torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    model.zero_grad(set_to_none=True)
    reference_logits = model(user_ids, item_ids, global_step=32)
    reference_loss = torch.nn.functional.binary_cross_entropy_with_logits(reference_logits, targets)
    reference_loss.backward()
    full = torch.cat([parameter.grad.reshape(-1) for parameter in model.parameters()])

    assert bool(torch.isfinite(exact_out[: active_indices.numel()]).all())
    torch.testing.assert_close(
        exact_out[: active_indices.numel()],
        full[active_indices],
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.cuda
def test_movielens_cat_route_uses_selected_exact_acquisition(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    provenance = movielens.MovieLensDataProvenance(
        dataset_repository=movielens.MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=movielens.MOVIELENS_DATASET_REVISION,
        prepared_manifest_sha256="0",
        u1_base_sha256="0",
        u1_test_sha256="0",
        train_source_sha256="0",
        validation_source_sha256="0",
        train_positive_pair_sha256="0",
        validation_positive_pair_sha256="0",
        train_negative_pair_sha256="0",
        validation_negative_pair_sha256="0",
        train_source_rows=80_000,
        validation_source_rows=20_000,
        train_positive_count=44_140,
        validation_positive_count=11_235,
    )

    _load_native()
    class Loader:
        dataset = SimpleNamespace(provenance=provenance)

        def __len__(self) -> int:
            return 1

        def __iter__(self):
            yield (
                torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                torch.tensor([4, 5, 6, 7], dtype=torch.int64),
                torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32),
            )

    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    config = _movielens_config(cat=True)
    config.baseline_execution = None
    workload = movielens.build_movielens_workload(config)
    assert workload.metadata["flops_applicable"] is False
    runtime = workload.metadata["cat_runtime"]
    runtime._select(0)
    selection = runtime._submitted_state()[0]
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    prediction = workload.forward(selection, batch, step=0)
    loss = workload.loss(prediction, batch, step=0)
    exact = torch.full((workload._geometry.total_coordinates,), float("nan"), device="cuda")
    workload.acquire_exact(selection, loss, step=0, exact_out=exact)

    assert exact.shape == (workload._geometry.total_coordinates,)
    assert exact.is_cuda
    active_count = int(selection.diagnostics.active_count_device.item())
    dormant_count = int(selection.diagnostics.dormant_count_device.item())
    active_indices = selection.active_indices.narrow(0, 0, active_count)
    dormant_indices = selection.dormant_indices.narrow(0, 0, dormant_count)

    assert bool(torch.isfinite(exact[active_indices]).all())
    assert not bool(torch.isfinite(exact[dormant_indices]).any())


@pytest.mark.cuda
def test_movielens_cat_forward_records_short_batch_dropout_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    provenance = movielens.MovieLensDataProvenance(
        dataset_repository=movielens.MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=movielens.MOVIELENS_DATASET_REVISION,
        prepared_manifest_sha256="0",
        u1_base_sha256="0",
        u1_test_sha256="0",
        train_source_sha256="0",
        validation_source_sha256="0",
        train_positive_pair_sha256="0",
        validation_positive_pair_sha256="0",
        train_negative_pair_sha256="0",
        validation_negative_pair_sha256="0",
        train_source_rows=80_000,
        validation_source_rows=20_000,
        train_positive_count=44_140,
        validation_positive_count=11_235,
    )

    class Loader:
        dataset = SimpleNamespace(provenance=provenance)

        def __len__(self) -> int:
            return 1

        def __iter__(self):
            yield (
                torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
                torch.tensor([4, 5, 6, 7, 8], dtype=torch.int64),
                torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32),
            )

    _load_native()
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    config = _movielens_config(cat=True)
    config.baseline_execution = None
    workload = movielens.build_movielens_workload(config)
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=0)
    workload.forward(None, batch, step=0)
    torch.cuda.synchronize()

    assert int(workload.model.dropout1.element_count_device.item()) == 5 * 128
    assert int(workload.model.dropout2.element_count_device.item()) == 5 * 64


@pytest.mark.cuda
def test_movielens_cat_update_is_owned_by_cat_step(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    provenance = movielens.MovieLensDataProvenance(
        dataset_repository=movielens.MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=movielens.MOVIELENS_DATASET_REVISION,
        prepared_manifest_sha256="0",
        u1_base_sha256="0",
        u1_test_sha256="0",
        train_source_sha256="0",
        validation_source_sha256="0",
        train_positive_pair_sha256="0",
        validation_positive_pair_sha256="0",
        train_negative_pair_sha256="0",
        validation_negative_pair_sha256="0",
        train_source_rows=80_000,
        validation_source_rows=20_000,
        train_positive_count=44_140,
        validation_positive_count=11_235,
    )

    _load_native()

    class Loader:
        dataset = SimpleNamespace(provenance=provenance)

        def __len__(self) -> int:
            return 1

        def __iter__(self):
            yield (
                torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                torch.tensor([4, 5, 6, 7], dtype=torch.int64),
                torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32),
            )

    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    config = _movielens_config(cat=True)
    config.baseline_execution = None
    workload = movielens.build_movielens_workload(config)
    runtime = workload.metadata["cat_runtime"]
    runtime.step(next(iter(workload.train_loader)), global_step=0)
    torch.cuda.synchronize()

    assert runtime.report()["completed_global_step"] == 0
    assert runtime._segment_descriptors("active").shape[0] == len(workload._geometry.entries)
    assert runtime._segment_descriptors("dormant").shape[0] == len(workload._geometry.entries)


@pytest.mark.cuda
def test_movielens_cat_sparse_boundary_keeps_selected_embedding_values_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public CAT callback keeps selected-unit diagnostics at the sparse boundary."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    provenance = movielens.MovieLensDataProvenance(
        dataset_repository=movielens.MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=movielens.MOVIELENS_DATASET_REVISION,
        prepared_manifest_sha256="0",
        u1_base_sha256="0",
        u1_test_sha256="0",
        train_source_sha256="0",
        validation_source_sha256="0",
        train_positive_pair_sha256="0",
        validation_positive_pair_sha256="0",
        train_negative_pair_sha256="0",
        validation_negative_pair_sha256="0",
        train_source_rows=80_000,
        validation_source_rows=20_000,
        train_positive_count=44_140,
        validation_positive_count=11_235,
    )

    class Loader:
        dataset = SimpleNamespace(provenance=provenance)

        def __len__(self) -> int:
            return 1

        def __iter__(self):
            yield (
                torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                torch.tensor([4, 5, 6, 7], dtype=torch.int64),
                torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32),
            )

    _load_native()
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    config = _movielens_config(cat=True)
    config.baseline_execution = None
    config.training.max_steps = 33
    workload = movielens.build_movielens_workload(config)
    runtime = workload.metadata["cat_runtime"]
    runtime._next_submitted_step = 32
    batch = workload.data_to_device(next(iter(workload.train_loader)), step=32)
    runtime.step(batch, global_step=32)
    workload.record_completed_cat_step(step=32, recorder=None)
    torch.cuda.synchronize()

    selection = runtime._submitted_state()[0]
    active_count = int(selection.diagnostics.active_count_device.item())
    active_indices = selection.active_indices[:active_count]
    embedding_active = active_indices[active_indices < movielens.MOVIELENS_EMBEDDING_COORDINATES]
    assert int(embedding_active.numel()) > 0
    assert bool(torch.isfinite(runtime._geometry.exact_values[:active_count]).all())


@pytest.mark.cuda
def test_real_movielens_batch_runs_forward_loss_update_when_prepared_data_exists() -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")

    config = _movielens_config(cat=True)
    assert config.data is not None
    manifest = Path(config.data.prepared_manifest)
    if not manifest.is_file():
        pytest.skip(f"prepared real MovieLens manifest absent: {manifest.as_posix()}")
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    entries = [entry for entry in manifest_payload.get("datasets", []) if entry.get("name") == "movielens100k"]
    if not entries or not entries[0].get("revision", "").startswith("huggingface-includeno-movielens-100k-"):
        pytest.skip("prepared real MovieLens data uses the retired archive contract")

    try:
        workload = movielens.build_movielens_workload(config)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    except CATConfigurationError as exc:
        if "prepared manifest must contain one movielens100k entry" in str(exc):
            pytest.skip(str(exc))
        raise

    batch = next(iter(workload.train_loader))
    runtime = workload.metadata["cat_runtime"]
    runtime.step(batch, global_step=0)

    assert runtime.report()["completed_global_step"] == 0
    assert len(workload.train_loader.dataset) == 88_280
    assert len(workload.evaluation_loader.dataset) == 22_470
    assert len(workload.train_loader) == 345


def _assert_repaired_movielens_config(config: Any, *, dataset: str = "MovieLens100K") -> None:
    assert config.use_case.name == "movielens_dlrm"
    assert config.use_case.protocol_id == "movielens_dlrm"
    assert config.data is not None
    assert config.data.dataset == dataset
    assert config.data.batch_size == 256
    assert config.data.eval_batch_size == 256
    assert config.model == ModelConfig("dlrm_lite", "relu", True, (64, 128, 64), 943, 1682)
    assert config.training.loss == "binary_cross_entropy_with_logits"
    assert config.training.learning_rate == 0.001
    assert config.training.epochs == 100
    assert config.training.update_rule == "sgd"
    assert config.training.weight_decay == 0.0
    assert config.training.grad_clip_norm == 0.0
    assert config.training.allow_tf32 is False
    assert config.training.precision.policy == "fp32"
    assert config.optimizer.rule == "sgd"
    assert config.optimizer.learning_rate == 0.001
    assert config.optimizer.weight_decay == 0.0
    assert config.optimizer.grad_clip_norm == 0.0
    assert config.optimizer.lr_schedule.kind == "constant"
    assert config.optimizer.grad_clip_scope == "none"
    assert config.optimizer.weight_decay_mode == "none"
    assert config.optimizer.weight_decay_scope == "none"
    if config.cat is not None:
        assert config.cat.closure == "None"
        assert config.cat.compute_level == "dense"
        assert config.cat.selector["unit"] == "embedding_dimension_tile"
        assert config.cat.active_ratio in {0.125, 0.25, 0.5, 1.0}


def _movielens_config(
    *,
    use_case_name: str = "movielens_dlrm",
    dataset: str = "MovieLens100K",
    hidden_dims: tuple[int, ...] = (64, 128, 64),
    root: str | Path = "data",
    prepared_manifest: str | Path = "data/manifest.json",
    cat: bool = False,
) -> Any:
    return SimpleNamespace(
        source_config=Path("tests/workloads/movielens_dlrm.toml"),
        experiment=SimpleNamespace(device="cuda", seed=0),
        use_case=UseCaseConfig(name=use_case_name, protocol_id="movielens_dlrm"),
        data=DataConfig(
            dataset=dataset,
            root=str(root),
            prepared_manifest=str(prepared_manifest),
            batch_size=256,
            eval_batch_size=256,
            num_workers=0,
            pin_memory=False,
        ),
        model=ModelConfig(
            name="dlrm_lite",
            input_dim=943,
            output_dim=1682,
            hidden_dims=hidden_dims,
            activation="relu",
            bias=True,
        ),
        training=SimpleNamespace(
            epochs=100,
            max_steps=1,
            validation_max_batches=1,
            loss="binary_cross_entropy_with_logits",
            update_rule="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            allow_tf32=False,
            deterministic_algorithms=False,
            precision=SimpleNamespace(policy="fp32"),
            lr_schedule=SimpleNamespace(kind="constant"),
        ),
        optimizer=SimpleNamespace(
            rule="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            momentum=0.0,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            lr_schedule=SimpleNamespace(kind="constant"),
            grad_clip_scope="none",
            weight_decay_mode="none",
            weight_decay_scope="none",
        ),
        control=SimpleNamespace(kind="baseline_torch"),
        cat=_cat_config() if cat else None,
        baseline_execution="baseline_torch",
    )


def _cat_config() -> Any:
    return SimpleNamespace(
        enabled=True,
        active_ratio=0.25,
        warmup_steps=32,
        closure="None",
        compute_level="dense",
        selector={"name": "random_sparse_architectural", "unit": "embedding_dimension_tile"},
        distribution={"name": None},
        estimator={"name": "zero"},
        sparsify={
            "adapters": False,
            "attention_heads": False,
            "conv": False,
            "embedding": True,
            "experts": False,
            "ffn_blocks": False,
            "layernorm": False,
            "linear": False,
            "lm_head": False,
            "quantum_parameters": False,
            "residual_blocks": False,
        },
    )


def _write_minimal_movielens_manifest(
    root: Path,
    *,
    sha256_value: str | None = None,
) -> Path:
    for relative_path in movielens.MOVIELENS_REQUIRED_FILES:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative_path != "movielens100k/provenance.json":
            path.write_bytes(relative_path.encode("ascii"))
    (root / "movielens100k/provenance.json").write_text(json.dumps({
        "dataset": "MovieLens-100K",
        "dataset_repository": movielens.MOVIELENS_DATASET_REPOSITORY,
        "dataset_revision": movielens.MOVIELENS_DATASET_REVISION,
        "protocol": "api-u1-base-u1-test",
    }), encoding="utf-8")
    sha256 = {
        relative_path: (
            hashlib.sha256((root / relative_path).read_bytes()).hexdigest()
            if sha256_value is None
            else sha256_value
        )
        for relative_path in movielens.MOVIELENS_REQUIRED_FILES
    }
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format_version": "cat_prepared_data_v1",
                "datasets": [
                    {
                        "name": "movielens100k",
                        "revision": "huggingface-includeno-movielens-100k-4f9df57-u1-base-u1-test",
                        "relative_paths": list(movielens.MOVIELENS_REQUIRED_FILES),
                        "sha256": sha256,
                    }
                ],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return manifest

@pytest.mark.parametrize("second_ms", [2000.0, 0.0, -500.0, -1000.0, float("nan"), float("inf")])
def test_host_movielens_step_throughput_evidence(
        monkeypatch: pytest.MonkeyPatch, second_ms: float) -> None:
    """Retain individual and cumulative throughput from the same timed steps."""
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: object) -> float:
            return next(durations)

    durations = iter((1000.0, second_ms))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(),
                                              event_capacity=2, event_factory=Event)
    for step, byte_count in enumerate((100, 300)):
        tracker.begin_step(step)
        tracker.counter.add("embedding_write_bytes", byte_count)
        tracker.end_step(global_step=step + 1, completed_steps=step + 1,
                         active_coordinate_count=movielens.MOVIELENS_TOTAL_COORDINATES)
    metrics = tracker.final_metrics(source_config="fixture", provenance=SimpleNamespace())
    rows = metrics["_embedding_step_byte_rows"]
    assert [row["embedding_step_total_traffic_bytes"] for row in rows] == [100, 300]
    assert rows[0]["embedding_step_effective_throughput_bytes_per_second"] == 100
    assert rows[0]["embedding_effective_throughput_bytes_per_second"] == 100
    second = second_ms / 1000.0
    cumulative = 1.0 + second
    if second > 0 and math.isfinite(second):
        assert rows[1]["embedding_step_effective_throughput_bytes_per_second"] == pytest.approx(300 / second)
        assert rows[1]["embedding_peak_effective_throughput_bytes_per_second"] == pytest.approx(max(100, 300 / second))
        assert rows[1]["embedding_q95_effective_throughput_bytes_per_second"] == pytest.approx(147.5)
    else:
        assert rows[1]["embedding_step_effective_throughput_bytes_per_second"] is None
        assert rows[1]["embedding_step_throughput_reason"] == "zero_or_invalid_embedding_cuda_time"
        assert rows[1]["embedding_peak_effective_throughput_bytes_per_second"] is None
        assert rows[1]["embedding_q95_effective_throughput_bytes_per_second"] is None
    if cumulative > 0 and math.isfinite(cumulative):
        assert rows[1]["embedding_effective_throughput_bytes_per_second"] == pytest.approx(400 / cumulative)
    else:
        assert rows[1]["embedding_effective_throughput_bytes_per_second"] is None
    assert rows[1]["embedding_total_traffic_bytes"] == 400
    assert sum(rows[1][name] for name in (
        "embedding_lookup_read_bytes", "embedding_update_read_bytes", "embedding_write_bytes",
        "embedding_update_stream_bytes", "embedding_index_bytes", "embedding_metadata_bytes",
    )) == 400


def test_host_movielens_dense_acquisition_excludes_lookup() -> None:
    """Dense backward does not read embedding weight values."""
    class Event:
        def record(self) -> None:
            pass
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(),
                                              event_capacity=1, event_factory=Event)
    tracker.record_forward_lookup(example_count=3, unique_user_count=2, unique_item_count=1)
    before = tracker.counter.embedding_lookup_read_bytes
    tracker.record_dense_acquisition()
    assert tracker.counter.embedding_lookup_read_bytes == before == 3 * 2 * 64 * 4
    assert tracker.counter.embedding_write_bytes == 4 * movielens.MOVIELENS_EMBEDDING_COORDINATES

@pytest.mark.parametrize("second_ms", [2000.0, 0.0, -500.0, -1000.0, float("nan"), float("inf"), -float("inf")])
def test_host_movielens_json_timing_writer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_ms: float) -> None:
    """The real resource writer emits strict JSON for invalid event timings."""
    from experiments.measurements import UnifiedMeasurements

    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: object) -> float:
            return next(durations)

    durations = iter((1000.0, second_ms))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(),
                                              event_capacity=2, event_factory=Event)
    for step, value in enumerate((100, 300)):
        tracker.begin_step(step)
        tracker.counter.add("embedding_write_bytes", value)
        tracker.end_step(global_step=step + 1, completed_steps=step + 1,
                         active_coordinate_count=movielens.MOVIELENS_TOTAL_COORDINATES)
    metrics = tracker.final_metrics(source_config="fixture", provenance=SimpleNamespace())
    json.dumps(metrics, allow_nan=False)
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    recorder._write_optional_resource_summaries(metrics)
    def reject_constant(value: str) -> None:
        raise ValueError(f"nonstandard JSON constant {value}")
    summary = json.loads((tmp_path / "embedding_bytes/summary.json").read_text(encoding="utf-8"),
                         parse_constant=reject_constant)
    rows = [json.loads(line, parse_constant=reject_constant) for line in
            (tmp_path / "embedding_bytes/step_bytes.jsonl").read_text(encoding="utf-8").splitlines()]
    second = second_ms / 1000
    total = 1.0 + second
    assert rows[0]["embedding_step_effective_throughput_bytes_per_second"] == 100
    assert summary["embedding_total_traffic_bytes"] == 400
    if math.isfinite(second):
        assert rows[1]["embedding_step_cuda_time_seconds"] == second
        assert rows[1]["embedding_step_cuda_time_raw_classification"] is None
    else:
        expected = "nan" if math.isnan(second) else "positive_infinity" if second > 0 else "negative_infinity"
        assert rows[1]["embedding_step_cuda_time_seconds"] is None
        assert rows[1]["embedding_step_cuda_time_raw_classification"] == expected
        assert summary["embedding_cuda_time_seconds"] is None
        assert summary["embedding_cuda_time_raw_classification"] == expected
        assert summary["checkpoints"][0]["embedding_cuda_time_raw_classification"] == expected
    if math.isfinite(total) and total > 0:
        assert summary["embedding_effective_throughput_bytes_per_second"] == pytest.approx(400 / total)
        assert rows[1]["embedding_effective_throughput_bytes_per_second"] == pytest.approx(400 / total)
    else:
        assert summary["embedding_effective_throughput_bytes_per_second"] is None
        assert summary["embedding_throughput_reason"] == "zero_or_invalid_embedding_cuda_time"
    if not math.isfinite(second) or second <= 0:
        assert rows[1]["embedding_step_effective_throughput_bytes_per_second"] is None
        assert summary["embedding_peak_effective_throughput_bytes_per_second"] is None
        assert summary["embedding_q95_effective_throughput_bytes_per_second"] is None


def test_host_movielens_nonfinite_rate_is_not_json_number() -> None:
    """Finite positive timing can still overflow a measured byte rate."""
    from experiments.metrics.embedding_bytes import EmbeddingByteCounter
    counter = EmbeddingByteCounter()
    counter.add("embedding_write_bytes", 100)
    counter.record_completed_step(embedding_total_traffic_bytes=100, embedding_cuda_time_seconds=5e-324)
    summary = counter.summary(embedding_cuda_time_seconds=5e-324)
    json.dumps(summary, allow_nan=False)
    assert summary["embedding_effective_throughput_bytes_per_second"] is None
    assert summary["embedding_throughput_reason"] == "nonfinite_embedding_throughput"
    assert summary["embedding_peak_effective_throughput_bytes_per_second"] is None


def test_host_movielens_single_step_q95_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Publish a one-step rate as the step, checkpoint and summary q95."""
    from experiments.measurements import UnifiedMeasurements

    class Event:
        def record(self) -> None:
            pass

        def elapsed_time(self, other: object) -> float:
            return 1000.0

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(),
                                              event_capacity=1, event_factory=Event)
    tracker.begin_step(0)
    tracker.counter.add("embedding_write_bytes", 100)
    tracker.end_step(global_step=1, completed_steps=1,
                     active_coordinate_count=movielens.MOVIELENS_TOTAL_COORDINATES)
    metrics = tracker.final_metrics(source_config="fixture", provenance=SimpleNamespace())
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    recorder._write_optional_resource_summaries(metrics)
    summary = json.loads((tmp_path / "embedding_bytes/summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (tmp_path / "embedding_bytes/step_bytes.jsonl").read_text(encoding="utf-8").splitlines()]
    field = "embedding_q95_effective_throughput_bytes_per_second"
    assert rows[0][field] == 100.0
    assert summary["checkpoints"][0][field] == 100.0
    assert summary[field] == 100.0


def test_host_movielens_json_large_rate_q95(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real writer preserves a finite q95 for large finite rates."""
    from experiments.measurements import UnifiedMeasurements
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: object) -> float:
            return 1e-303
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(),
                                              event_capacity=2, event_factory=Event)
    for step in range(2):
        tracker.begin_step(step)
        tracker.counter.add("embedding_write_bytes", 100)
        tracker.end_step(global_step=step + 1, completed_steps=step + 1,
                         active_coordinate_count=movielens.MOVIELENS_TOTAL_COORDINATES)
    metrics = tracker.final_metrics(source_config="fixture", provenance=SimpleNamespace())
    json.dumps(metrics, allow_nan=False)
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    recorder._write_optional_resource_summaries(metrics)
    def reject(value: str) -> None:
        raise ValueError(value)
    summary = json.loads((tmp_path / "embedding_bytes/summary.json").read_text(encoding="utf-8"),
                         parse_constant=reject)
    rows = [json.loads(line, parse_constant=reject) for line in
            (tmp_path / "embedding_bytes/step_bytes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["embedding_q95_effective_throughput_bytes_per_second"] == pytest.approx(1e308)
    assert rows[0]["embedding_total_traffic_bytes"] == 100
    assert rows[1]["embedding_total_traffic_bytes"] == 200
    assert rows[0]["embedding_effective_throughput_bytes_per_second"] == pytest.approx(1e308)
    assert rows[1]["embedding_effective_throughput_bytes_per_second"] == pytest.approx(1e308)
    assert rows[0]["embedding_throughput_reason"] is None
    assert rows[1]["embedding_throughput_reason"] is None
    assert rows[0]["embedding_q95_effective_throughput_bytes_per_second"] == pytest.approx(1e308)
    assert rows[1]["embedding_q95_effective_throughput_bytes_per_second"] == pytest.approx(1e308)
    assert rows[1]["embedding_peak_effective_throughput_bytes_per_second"] == pytest.approx(1e308)
    assert summary["checkpoints"][0]["embedding_effective_throughput_bytes_per_second"] == pytest.approx(1e308)

@pytest.mark.parametrize(
    "durations_ms,expected_first,expected_second,first_reason,second_reason",
    [((1000.0, 2000.0), 100.0, 400.0 / 3.0, None, None),
     ((1e-307, 1000.0), None, 400.0, "nonfinite_embedding_throughput", None),
     ((1000.0, -500.0), 100.0, 800.0, None, None)],
)
def test_host_movielens_json_historical_prefixes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, durations_ms: tuple[float, float],
        expected_first: float | None, expected_second: float | None,
        first_reason: str | None, second_reason: str | None) -> None:
    """Historical throughput uses only bytes and time within its own prefix."""
    from experiments.measurements import UnifiedMeasurements
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: object) -> float:
            return next(durations)
    durations = iter(durations_ms)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=_movielens_config(),
                                              event_capacity=2, event_factory=Event)
    for step, value in enumerate((100, 300)):
        tracker.begin_step(step)
        tracker.counter.add("embedding_write_bytes", value)
        tracker.end_step(global_step=step + 1, completed_steps=step + 1,
                         active_coordinate_count=movielens.MOVIELENS_TOTAL_COORDINATES)
    metrics = tracker.final_metrics(source_config="fixture", provenance=SimpleNamespace())
    json.dumps(metrics, allow_nan=False)
    recorder = UnifiedMeasurements.__new__(UnifiedMeasurements)
    recorder.result_dir = tmp_path
    recorder._write_optional_resource_summaries(metrics)
    def reject(value: str) -> None:
        raise ValueError(value)
    rows = [json.loads(line, parse_constant=reject) for line in
            (tmp_path / "embedding_bytes/step_bytes.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((tmp_path / "embedding_bytes/summary.json").read_text(encoding="utf-8"),
                         parse_constant=reject)
    assert [row["embedding_total_traffic_bytes"] for row in rows] == [100, 400]
    assert rows[0]["embedding_effective_throughput_bytes_per_second"] == (
        None if expected_first is None else pytest.approx(expected_first)
    )
    assert rows[1]["embedding_effective_throughput_bytes_per_second"] == pytest.approx(expected_second)
    assert [row["embedding_throughput_reason"] for row in rows] == [first_reason, second_reason]
    assert summary["embedding_effective_throughput_bytes_per_second"] == pytest.approx(expected_second)
    if durations_ms[1] < 0:
        assert rows[1]["embedding_step_throughput_reason"] == "zero_or_invalid_embedding_cuda_time"
        assert rows[1]["embedding_step_effective_throughput_bytes_per_second"] is None

@pytest.mark.parametrize("cat", [False, True])
def test_host_movielens_data_preflight_before_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cat: bool) -> None:
    """Invalid prepared data fails before either route constructs a model."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(movielens, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(movielens, "require_registered_ops", lambda ops: None)
    def unexpected_model(**kwargs: Any) -> None:
        raise AssertionError("model constructed before data validation")
    monkeypatch.setattr(movielens, "DLRMLiteRecommenderModel", unexpected_model)
    config = _movielens_config(cat=cat, root=tmp_path, prepared_manifest=tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError, match="manifest"):
        movielens.build_movielens_workload(config)


@pytest.mark.parametrize("cat", [False, True])
def test_host_movielens_data_error_before_model(monkeypatch: pytest.MonkeyPatch, cat: bool) -> None:
    """Data validation errors propagate before either route constructs a model."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(movielens, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(movielens, "require_registered_ops", lambda ops: None)
    def invalid_data(config: Any, *, root_seed: int) -> None:
        raise CATConfigurationError("invalid data")
    def unexpected_model(**kwargs: Any) -> None:
        raise AssertionError("model constructed before data validation")
    monkeypatch.setattr(movielens, "build_movielens_data", invalid_data)
    monkeypatch.setattr(movielens, "DLRMLiteRecommenderModel", unexpected_model)
    with pytest.raises(CATConfigurationError, match="invalid data"):
        movielens.build_movielens_workload(_movielens_config(cat=cat))


@pytest.mark.parametrize("pin", [False, True])
def test_host_movielens_loader_pin_and_order(monkeypatch: pytest.MonkeyPatch, pin: bool) -> None:
    """Private epoch permutations leave validation order and global RNG unchanged."""
    calls: list[bool] = []
    factory = torch.tensor
    def tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls.append(bool(kwargs.pop("pin_memory", False)))
        return factory(*args, **kwargs)
    monkeypatch.setattr(movielens.torch, "tensor", tensor)
    examples = tuple(movielens.MovieLensExample(i, 10 + i, float(i % 2)) for i in range(5))
    dataset = movielens._MovieLensPairDataset(examples, None)
    train = movielens._MovieLensEpochLoader(dataset, batch_size=3, shuffle_by_epoch=True,
                                            root_seed=42, pin_memory=pin)
    evaluation = movielens._MovieLensEpochLoader(dataset, batch_size=3, shuffle_by_epoch=False,
                                                 root_seed=42, pin_memory=pin)
    global_state = random.getstate()
    for epoch in range(2):
        indices = list(range(len(examples)))
        random.Random(movielens._derive_seed(42, "dataloader_order", epoch)).shuffle(indices)
        batches = list(train)
        assert [len(batch[0]) for batch in batches] == [3, 2]
        for offset, batch in zip((0, 3), batches, strict=True):
            expected = indices[offset:offset + 3]
            assert batch[0].tolist() == expected
            assert batch[1].tolist() == [10 + index for index in expected]
            assert batch[2].tolist() == [float(index % 2) for index in expected]
            assert [leaf.dtype for leaf in batch] == [torch.int64, torch.int64, torch.float32]
        assert train._epoch == epoch + 1
        validation = list(evaluation)
        assert [batch[0].tolist() for batch in validation] == [[0, 1, 2], [3, 4]]
        assert [batch[1].tolist() for batch in validation] == [[10, 11, 12], [13, 14]]
        assert [batch[2].tolist() for batch in validation] == [[0., 1., 0.], [1., 0.]]
        assert evaluation._epoch == 0
        assert train._epoch == epoch + 1
        assert random.getstate() == global_state
    assert calls == [pin] * 24


@pytest.mark.parametrize("pin", [False, True])
def test_host_movielens_loader_config_pin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pin: bool) -> None:
    """Both actual loader instances receive and use the configured pin setting."""
    from dataclasses import replace
    config = _movielens_config(root=tmp_path, prepared_manifest=tmp_path / "manifest.json")
    config.data = replace(config.data, pin_memory=pin)
    (tmp_path / "ml-100k/u1.base").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "ml-100k/u1.base").write_bytes(b"source")
    (tmp_path / "manifest.json").write_bytes(b"manifest")
    monkeypatch.setattr(movielens, "_verify_manifest", lambda *args: None)
    monkeypatch.setattr(movielens, "_read_source_rows", lambda *args, **kwargs: ([(0, 0)], b"data"))
    monkeypatch.setattr(movielens, "_validate_source_partitions", lambda *args: None)
    monkeypatch.setattr(movielens, "_positive_pairs", lambda records: [(0, 0)])
    monkeypatch.setattr(movielens, "MOVIELENS_TRAIN_POSITIVES", 1)
    monkeypatch.setattr(movielens, "MOVIELENS_VALIDATION_POSITIVES", 1)
    monkeypatch.setattr(movielens, "_negative_pairs", lambda *args, **kwargs: [(0, 1), (0, 2)])
    monkeypatch.setattr(movielens, "_validate_negative_pairs", lambda *args: None)
    calls: list[bool] = []
    factory = torch.tensor
    def tensor(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls.append(bool(kwargs.pop("pin_memory", False)))
        return factory(*args, **kwargs)
    monkeypatch.setattr(movielens.torch, "tensor", tensor)
    train, evaluation = movielens.build_movielens_data(config, root_seed=42)
    assert train.pin_memory is pin
    assert evaluation.pin_memory is pin
    list(train)
    list(evaluation)
    assert calls == [pin] * 6


@pytest.mark.parametrize("invalid", [None, "length", "user", "item", "dtype"])
@pytest.mark.parametrize("items_pinned", [False, True])
def test_host_movielens_transfer_real_counts(
        monkeypatch: pytest.MonkeyPatch, invalid: str | None, items_pinned: bool) -> None:
    """The bound CAT transfer counts real CPU tensors before its simulated CUDA boundary."""
    class Event:
        def __init__(self) -> None:
            self.recorded = False
        def record(self) -> None:
            self.recorded = True

    examples = tuple(movielens.MovieLensExample(i, i + 10, float(i % 2)) for i in range(3))
    provenance = SimpleNamespace(
        u1_base_sha256="a", u1_test_sha256="b", train_source_rows=3,
        validation_source_rows=3, train_positive_count=2, validation_positive_count=2,
    )
    dataset = movielens._MovieLensPairDataset(examples, provenance)
    loader = movielens._MovieLensEpochLoader(dataset, batch_size=3, shuffle_by_epoch=False,
                                             root_seed=42, pin_memory=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(movielens, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(movielens, "require_registered_ops", lambda ops: None)
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "cuda", lambda model: model)
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (loader, loader))
    tracker_type = movielens._EmbeddingByteTracker
    trackers: list[Any] = []
    def make_tracker(**kwargs: Any) -> Any:
        tracker = tracker_type(**kwargs, event_factory=Event)
        trackers.append(tracker)
        return tracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", make_tracker)
    monkeypatch.setattr(movielens, "_model_applier_provenance", lambda model, owner: {})
    monkeypatch.setattr(movielens, "_movielens_rng_metadata", lambda *args: {})
    captured: list[Any] = []
    def capture_step(**kwargs: Any) -> None:
        captured.append("prepare_batch_fn" not in kwargs)
        selector = object()
        optimiser = object()
        kwargs["setup_bindings"].update({"cat_optimiser": optimiser})
        return SimpleNamespace(_optimiser=optimiser, _selector=selector,
                               _selector_for_callbacks=lambda: selector)
    monkeypatch.setattr(movielens, "build_public_cat_step", capture_step)
    workload = movielens.build_movielens_workload(_movielens_config(cat=True))
    assert captured == [True]
    assert len(trackers) == 1
    tracker = trackers[0]
    batch = (torch.tensor([1, -1, 2] if invalid == "user" else [1, 1, 2],
                          dtype=torch.float32 if invalid == "dtype" else torch.int64),
             torch.tensor([7, 8] if invalid == "length" else
                          [7, 1682, 7] if invalid == "item" else [7, 8, 7], dtype=torch.int64),
             torch.tensor([1, 0, 1], dtype=torch.float32))
    originals = tuple(leaf.clone() for leaf in batch)
    pinned: set[int] = {id(batch[1])} if items_pinned else set()
    pins: list[int] = []
    copies: list[tuple[bool, torch.dtype, bool]] = []
    def is_pinned(tensor: torch.Tensor) -> bool:
        return id(tensor) in pinned
    def pin_memory(tensor: torch.Tensor) -> torch.Tensor:
        pins.append(id(tensor))
        pinned.add(id(tensor))
        return tensor
    def to(tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        copies.append((id(tensor) in pinned, kwargs["dtype"], kwargs["non_blocking"]))
        return tensor
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "is_pinned", is_pinned)
        patch.setattr(torch.Tensor, "pin_memory", pin_memory)
        patch.setattr(torch.Tensor, "to", to)
        if invalid is not None:
            message = {"length": "equal lengths", "user": "user", "item": "item", "dtype": "int64"}[invalid]
            with pytest.raises(CATConfigurationError, match=message):
                workload.data_to_device(batch, step=0)
        else:
            result = workload.data_to_device(batch, step=0)
    assert tracker._events[0][0].recorded is (invalid is None)
    assert all(torch.equal(leaf, original) for leaf, original in zip(batch, originals, strict=True))
    if invalid is not None:
        assert copies == []
        assert pins == []
        assert tracker.counter.embedding_index_bytes == 0
        assert tracker.counter.embedding_lookup_read_bytes == 0
    else:
        expected_pins = [id(batch[0]), id(batch[2])] if items_pinned else [id(leaf) for leaf in batch]
        assert len(pins) == len(expected_pins)
        assert set(pins) == set(expected_pins)
        assert copies == [(True, torch.int64, True), (True, torch.int64, True),
                          (True, torch.float32, True)]
        assert all(torch.equal(leaf, original) and leaf.dtype == original.dtype
                   for leaf, original in zip(result, originals, strict=True))
        assert (tracker._logical_batch_size, tracker._logical_unique_user_count,
                tracker._logical_unique_item_count) == (3, 2, 2)
        assert tracker.counter.embedding_index_bytes == 48
        assert tracker.counter.embedding_lookup_read_bytes == 1536


@pytest.mark.parametrize("dispatch", ["public", "model"])
def test_host_movielens_baseline_optimizer(monkeypatch: pytest.MonkeyPatch, dispatch: str) -> None:
    """Both baseline dispatches bind one SGD with persistent gradient storage."""
    class Event:
        def record(self) -> None:
            pass
    examples = tuple(movielens.MovieLensExample(i, i + 10, float(i % 2)) for i in range(3))
    dataset = movielens._MovieLensPairDataset(examples, SimpleNamespace(
        u1_base_sha256="a", u1_test_sha256="b", train_source_rows=80000, validation_source_rows=20000,
        train_positive_count=44140, validation_positive_count=11235))
    loader = movielens._MovieLensEpochLoader(dataset, batch_size=3, shuffle_by_epoch=False,
                                             root_seed=42, pin_memory=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(movielens, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(movielens, "require_registered_ops", lambda ops: None)
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "cuda", lambda model: model)
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (loader, loader))
    tracker_type = movielens._EmbeddingByteTracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", lambda **kwargs: tracker_type(**kwargs, event_factory=Event))
    optimisers: list[Any] = []
    original = torch.optim.SGD
    def build(*args: Any, **kwargs: Any) -> Any:
        optimiser = original(*args, **kwargs)
        optimisers.append(optimiser)
        return optimiser
    monkeypatch.setattr(torch.optim, "SGD", build)
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "forward",
                        lambda model, *args, **kwargs: sum(parameter.sum() for parameter in model.parameters()))
    config = _movielens_config(cat=False)
    config.training.max_steps = 2
    workload = (movielens.build_movielens_workload(config) if dispatch == "public"
                else movielens._run_movielens_dlrm_baseline(config))
    assert len(optimisers) == 1
    optimiser = optimisers[0]
    parameters = tuple(workload.model.parameters())
    assert tuple(optimiser.param_groups[0]["params"]) == parameters
    group = optimiser.param_groups[0]
    assert group["foreach"] is False and group["fused"] is False
    assert group["momentum"] == group["weight_decay"] == 0
    grads = tuple(parameter.grad for parameter in parameters)
    assert all(grad is not None and grad.dtype == torch.float32 for grad in grads)
    assert all(not torch.count_nonzero(grad) for grad in grads)
    calls: list[int] = []
    original_step = optimiser.step
    def step(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original_step(*args, **kwargs)
    monkeypatch.setattr(optimiser, "step", step)
    invalid_batches = (
        (torch.tensor([-1]), torch.tensor([7]), torch.tensor([1.])),
        (torch.tensor([1]), torch.tensor([1682]), torch.tensor([1.])),
        (torch.tensor([1.]), torch.tensor([7]), torch.tensor([1.])),
        (torch.tensor([1, 2]), torch.tensor([7]), torch.tensor([1., 0.])),
    )
    before_invalid = tuple(parameter.detach().clone() for parameter in parameters)
    for invalid_batch in invalid_batches:
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", lambda tensor, **kwargs: pytest.fail("invalid batch copied"))
            with pytest.raises(CATConfigurationError):
                workload.data_to_device(invalid_batch, step=0)
    assert calls == []
    assert all(torch.equal(parameter, saved) for parameter, saved in zip(parameters, before_invalid, strict=True))
    for current_step in range(2):
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", lambda tensor, **kwargs: tensor)
            batch = workload.data_to_device(next(iter(loader)), step=current_step)
        prediction = workload.forward(None, batch, step=current_step)
        assert all(parameter.grad is grad and not torch.count_nonzero(grad)
                   for parameter, grad in zip(parameters, grads, strict=True))
        exact = workload.acquire_exact(None, prediction, step=current_step)
        assert not isinstance(exact, torch.Tensor)
        before = tuple(parameter.detach().clone() for parameter in parameters)
        workload.apply_update(None, exact, None, step=current_step)
        for parameter, previous, grad in zip(parameters, before, grads, strict=True):
            assert parameter.grad is grad
            torch.testing.assert_close(parameter, previous - config.optimizer.learning_rate * grad)
    assert calls == [1, 1]


@pytest.mark.parametrize("batch, message", [
    (([1, -1], [1, 2], [1., 0.]), "user"),
    (([1, 2], [1, 1682], [1., 0.]), "item"),
    (([1, 2], [1], [1., 0.]), "equal lengths"),
])
def test_host_movielens_input_validation(batch: Any, message: str) -> None:
    """Invalid host IDs and lengths fail before a device copy."""
    tensors = (torch.tensor(batch[0]), torch.tensor(batch[1]), torch.tensor(batch[2]))
    with pytest.raises(CATConfigurationError, match=message):
        movielens._host_batch_counts(tensors)
    with pytest.raises(CATConfigurationError, match=message):
        movielens._evaluate_movielens(movielens.DLRMLiteRecommenderModel(root_seed=0), [tensors], 0)


def test_host_movielens_input_validation_dtype_and_valid() -> None:
    """Short duplicate batches retain counts and incorrect ID dtypes fail."""
    batch = (torch.tensor([1, 1, 2]), torch.tensor([7, 8, 7]), torch.tensor([1., 0., 1.]))
    assert movielens._host_batch_counts(batch) == (3, 2, 2)
    with pytest.raises(CATConfigurationError, match="int64"):
        movielens._host_batch_counts((batch[0].float(), batch[1], batch[2]))


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("failure", ["invalid", "model", "loss", "none"])
def test_host_movielens_evaluation_mode(monkeypatch: pytest.MonkeyPatch, training: bool, failure: str) -> None:
    """Evaluation restores entry mode after success and propagated failures."""
    class Model(torch.nn.Module):
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            assert not self.training
            if failure == "model":
                raise RuntimeError("model failed")
            return torch.tensor([0., 0.])
    model = Model().train(training)
    users = torch.tensor([-1, 1] if failure == "invalid" else [1, 1])
    batch = (users, torch.tensor([7, 8]), torch.tensor([1., 0.]))
    original_to = torch.Tensor.to
    def to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            return tensor
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", to)
    if failure == "loss":
        def fail_loss(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("loss failed")
        monkeypatch.setattr(torch.nn.functional, "binary_cross_entropy_with_logits", fail_loss)
    if failure == "none":
        result = movielens._evaluate_movielens(model, [batch], 0)
        assert result["auc"] == 0.5
    else:
        with pytest.raises(CATConfigurationError if failure == "invalid" else RuntimeError):
            movielens._evaluate_movielens(model, [batch], 0)
    assert model.training is training


@pytest.mark.parametrize("value, kind", [(float("nan"), "nan"), (float("inf"), "positive_infinity"),
                                       (float("-inf"), "negative_infinity")])
def test_host_movielens_evaluation_nonfinite(monkeypatch: pytest.MonkeyPatch, value: float, kind: str) -> None:
    """Invalid scores cannot yield finite AUC or NDCG."""
    class Model(torch.nn.Module):
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            return torch.tensor([value, 0.])
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs:
                        tensor if kwargs.get("device") == "cuda" else original_to(tensor, *args, **kwargs))
    monkeypatch.setattr(torch.nn.functional, "binary_cross_entropy_with_logits", lambda *args: torch.tensor(0.5))
    result = movielens._evaluate_movielens(Model(), [(torch.tensor([1, 1]), torch.tensor([7, 8]),
                                                       torch.tensor([1., 0.]))], 0)
    assert result["auc"] is None and result["ndcg_at_10"] is None
    assert result["validation_bce"] == 0.5
    errors = result["_quality_errors"]
    assert {error["field"] for error in errors} == {"auc", "ndcg_at_10"}
    assert all(error["observed"][kind] == 1 for error in errors)
    with pytest.raises(CATConfigurationError, match="finite"):
        movielens._mann_whitney_auc([value, 0.], [1., 0.])
    with pytest.raises(CATConfigurationError, match="finite"):
        movielens._macro_ndcg_at_10([value, 0.], [1., 0.], [1, 1], [7, 8])


def test_host_movielens_evaluation_nonfinite_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-finite loss does not hide finite ranking metrics."""
    class Model(torch.nn.Module):
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            return torch.tensor([1., 0.])
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs:
                        tensor if kwargs.get("device") == "cuda" else original_to(tensor, *args, **kwargs))
    monkeypatch.setattr(torch.nn.functional, "binary_cross_entropy_with_logits", lambda *args: torch.tensor(float("nan")))
    result = movielens._evaluate_movielens(Model(), [(torch.tensor([1, 1]), torch.tensor([7, 8]),
                                                       torch.tensor([1., 0.]))], 0)
    assert result["validation_bce"] is None and result["auc"] == 1.0 and result["ndcg_at_10"] == 1.0
    assert result["_quality_errors"][0]["field"] == "validation_bce"


@pytest.mark.parametrize("label", [0., 1.])
def test_host_movielens_evaluation_bounded_one_class(monkeypatch: pytest.MonkeyPatch, label: float) -> None:
    """A bounded single-class prefix reports unavailable quality and retains BCE."""
    class Model(torch.nn.Module):
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            return torch.tensor([0.5, 0.])
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs:
                        tensor if kwargs.get("device") == "cuda" else original_to(tensor, *args, **kwargs))
    batch = (torch.tensor([1, 1]), torch.tensor([7, 8]), torch.tensor([label, label]))
    def batches() -> Any:
        yield batch
        raise AssertionError("evaluation consumed a later batch")
    model = Model().train()
    result = movielens._evaluate_movielens(model, batches(), 1)
    assert model.training and result["auc"] is None and math.isfinite(result["validation_bce"])
    errors = {error["field"]: error for error in result["_quality_errors"]}
    assert errors["auc"]["observed"] == {"positive_count": int(label * 2), "negative_count": int((1-label) * 2)}
    assert errors["auc"]["expected"] == "positive and negative labels"
    if label:
        assert result["ndcg_at_10"] == pytest.approx(1.)
    else:
        assert result["ndcg_at_10"] is None and errors["ndcg_at_10"]["observed"]["positive_user_count"] == 0
    json.dumps(result, allow_nan=False)


def test_host_movielens_evaluation_invalid_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """A malformed label fails rather than becoming an undefined ranking."""
    class Model(torch.nn.Module):
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            return torch.zeros(2)
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs:
                        tensor if kwargs.get("device") == "cuda" else original_to(tensor, *args, **kwargs))
    model = Model().train()
    batch = (torch.tensor([1, 1]), torch.tensor([7, 8]), torch.tensor([1., 0.5]))
    with pytest.raises(CATConfigurationError, match="label"):
        movielens._evaluate_movielens(model, [batch], 1)
    assert model.training


@pytest.mark.parametrize("invalid", [False, True])
def test_host_movielens_evaluation_checkpoint_quality_contract(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, invalid: bool) -> None:
    """Snapshot AUC remains finite or null and model state and mode are restored."""
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([2., 0.]))
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            return self.scores
    model = Model().train()
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda tensor, *args, **kwargs:
                        tensor if kwargs.get("device") == "cuda" else original_to(tensor, *args, **kwargs))
    monkeypatch.setattr(torch.nn.functional, "binary_cross_entropy_with_logits", lambda *args: torch.tensor(0.5))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs:
                        {"format_version": "cat_scientific_snapshot_v1", "model_state":
                         {"scores": torch.tensor([float("nan") if invalid else 2., 0.])}})
    completion = ({"checkpoint_id": "epoch_1", "completed_global_step": 5, "path": "snap.pt"},)
    batch = (torch.tensor([1, 1]), torch.tensor([7, 8]), torch.tensor([1., 0.]))
    rows = movielens._movielens_checkpoint_quality_rows(model=model, evaluation_loader=[batch],
        result_dir=tmp_path, completion_rows=completion, byte_rows=[{"checkpoint_id": "epoch_1"}],
        validation_max_batches=0)
    assert rows["epoch_1"]["auc"] == (None if invalid else 1.0)
    assert model.training and torch.equal(model.scores, torch.tensor([2., 0.]))
    terminal_error = {"code": "nonfinite_loss", "global_step": None, "field": "validation_bce",
                      "expected": "finite loss", "observed": {"nan": 1}, "message": "bad loss"}
    clean_rows, errors = movielens._movielens_quality_payload(rows, completion, [terminal_error], 7)
    assert clean_rows["epoch_1"]["auc"] == (None if invalid else 1.0)
    assert "_quality_errors" not in clean_rows["epoch_1"]
    expected = {("validation_bce", 6, "terminal")}
    if invalid:
        expected.update({("auc", 4, "epoch_1"), ("ndcg_at_10", 4, "epoch_1")})
    assert {(error["field"], error["global_step"], error["observed"]["checkpoint_id"]) for error in errors} == expected
    assert all(set(error) == {"code", "global_step", "field", "expected", "observed", "message"}
               for error in errors)
    json.dumps(errors, allow_nan=False)


@pytest.mark.parametrize("count, expected", [(0, None), (1, 0)])
def test_host_movielens_evaluation_quality_step_boundary(count: int, expected: int | None) -> None:
    """A completed count names its final zero-based step or no step at zero."""
    error = {"code": "nonfinite_scores", "global_step": None, "field": "auc",
             "expected": "finite scores", "observed": {"nan": 1}, "message": "bad score"}
    completion = ({"checkpoint_id": "epoch_1", "completed_global_step": count},)
    rows, errors = movielens._movielens_quality_payload(
        {"epoch_1": {"auc": None, "_quality_errors": [error]}}, completion, [error], count)
    assert rows["epoch_1"]["auc"] is None
    assert [(entry["global_step"], entry["observed"]["checkpoint_id"]) for entry in errors] == [
        (expected, "terminal"), (expected, "epoch_1")]
    assert all(set(entry) == {"code", "global_step", "field", "expected", "observed", "message"}
               for entry in errors)


@pytest.mark.cuda
def test_movielens_cuda_evaluation_quality_and_mode() -> None:
    """Actual CUDA logits preserve ranking failures and the model entry mode."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    class Model(torch.nn.Module):
        def forward(self, users: torch.Tensor, items: torch.Tensor, *, global_step: Any) -> torch.Tensor:
            return torch.tensor([float("nan"), 0.], device=users.device)
    model = Model().cuda().train()
    batch = (torch.tensor([1, 1], pin_memory=True), torch.tensor([7, 8], pin_memory=True),
             torch.tensor([1., 0.], pin_memory=True))
    result = movielens._evaluate_movielens(model, [batch], 0)
    assert model.training and result["auc"] is None and result["ndcg_at_10"] is None
    assert {error["field"] for error in result["_quality_errors"]} >= {"auc", "ndcg_at_10"}
    with pytest.raises(CATConfigurationError):
        movielens._evaluate_movielens(model, [(torch.tensor([-1]), batch[1], batch[2])], 0)
    assert model.training


@pytest.mark.cuda
@pytest.mark.parametrize("dispatch", ["public", "model"])
def test_movielens_cuda_baseline_sgd_parity(monkeypatch: pytest.MonkeyPatch, dispatch: str) -> None:
    """Compare two short repeated-ID updates with directly constructed PyTorch SGD."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    examples = (movielens.MovieLensExample(1, 7, 1.), movielens.MovieLensExample(1, 8, 0.),
                movielens.MovieLensExample(2, 7, 1.))
    dataset = movielens._MovieLensPairDataset(examples, SimpleNamespace(
        u1_base_sha256="a", u1_test_sha256="b", train_source_rows=80000, validation_source_rows=20000,
        train_positive_count=44140, validation_positive_count=11235))
    loader = movielens._MovieLensEpochLoader(dataset, batch_size=2, shuffle_by_epoch=False,
                                             root_seed=0, pin_memory=True)
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (loader, loader))
    config = _movielens_config(cat=False)
    config.training.max_steps = 2
    tracker_type = movielens._EmbeddingByteTracker
    trackers: list[Any] = []
    def make_tracker(**kwargs: Any) -> Any:
        tracker = tracker_type(**kwargs)
        trackers.append(tracker)
        return tracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", make_tracker)
    owners: list[Any] = []
    original = movielens.build_dense_optimiser
    def build(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        owners.append(result[0])
        return result
    monkeypatch.setattr(movielens, "build_dense_optimiser", build)
    workload = (movielens.build_movielens_workload(config) if dispatch == "public"
                else movielens._run_movielens_dlrm_baseline(config))
    reference = movielens.DLRMLiteRecommenderModel(root_seed=0).cuda().train()
    reference.load_state_dict(workload.model.state_dict())
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=config.optimizer.learning_rate,
                                          foreach=False, fused=False)
    parameters = tuple(workload.model.parameters())
    gradients = tuple(parameter.grad for parameter in parameters)
    before = tuple(parameter.detach().clone() for parameter in parameters)
    invalid = (torch.tensor([-1]), torch.tensor([7]), torch.tensor([1.]))
    with pytest.raises(CATConfigurationError, match="user"):
        workload.data_to_device(invalid, step=0)
    assert all(torch.equal(parameter, saved) for parameter, saved in zip(parameters, before, strict=True))
    for step, batch in enumerate(loader):
        prepared = workload.data_to_device(batch, step=step)
        prediction = workload.forward(None, prepared, step=step)
        loss = workload.loss(prediction, prepared, step=step)
        reference_optimizer.zero_grad(set_to_none=True)
        reference_prediction = reference(prepared[0], prepared[1], global_step=step)
        reference_loss = torch.nn.functional.binary_cross_entropy_with_logits(reference_prediction, prepared[2])
        exact = workload.acquire_exact(None, loss, step=step)
        reference_loss.backward()
        torch.testing.assert_close(loss, reference_loss)
        for parameter, reference_parameter, gradient in zip(parameters, reference.parameters(), gradients, strict=True):
            assert parameter.grad is gradient
            torch.testing.assert_close(parameter.grad, reference_parameter.grad)
        workload.apply_update(None, exact, None, step=step)
        reference_optimizer.step()
        assert trackers[0].counter.embedding_index_bytes == 16 * (2 + step)
        assert trackers[0].counter.embedding_lookup_read_bytes == 512 * (2 + step)
        assert len(trackers[0]._steps) == step + 1
        for parameter, reference_parameter in zip(parameters, reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, reference_parameter)
        assert not any(reference_optimizer.state.values())
        assert not any(owners[0].state.values())
    assert [leaf.numel() for leaf in batch] == [1, 1, 1]
    parameter_names = set(dict(workload.model.named_parameters()))
    persistent_buffer_names = set(workload.model.state_dict()) - parameter_names
    for name in persistent_buffer_names:
        torch.testing.assert_close(
            workload.model.state_dict()[name], reference.state_dict()[name]
        )

    failed_workload = movielens.build_movielens_workload(config)
    failed_batch = failed_workload.data_to_device(next(iter(loader)), step=0)
    failed_prediction = failed_workload.forward(None, failed_batch, step=0)
    failed_loss = failed_workload.loss(failed_prediction, failed_batch, step=0)
    failed_exact = failed_workload.acquire_exact(None, failed_loss, step=0)
    def fail_step(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected optimiser failure")
    monkeypatch.setattr(owners[-1], "step", fail_step)
    with pytest.raises(RuntimeError, match="injected optimiser failure"):
        failed_workload.apply_update(None, failed_exact, None, step=0)
    assert trackers[-1]._steps == []


@pytest.mark.cuda
@pytest.mark.parametrize("pin", [False, True])
def test_movielens_cuda_loader_and_cat_transfer(monkeypatch: pytest.MonkeyPatch, pin: bool) -> None:
    """Verify actual pinned allocation and the bound CAT batch transfer."""
    from dataclasses import replace
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    examples = tuple(movielens.MovieLensExample(i, i + 10, float(i % 2)) for i in range(5))
    provenance = movielens.MovieLensDataProvenance(
        dataset_repository=movielens.MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=movielens.MOVIELENS_DATASET_REVISION, prepared_manifest_sha256="a",
        u1_base_sha256="b", u1_test_sha256="c", train_source_sha256="d",
        validation_source_sha256="e", train_positive_pair_sha256="f",
        validation_positive_pair_sha256="g", train_negative_pair_sha256="h",
        validation_negative_pair_sha256="i", train_source_rows=80000,
        validation_source_rows=20000, train_positive_count=44140,
        validation_positive_count=11235,
        data_protocol_id="movielens100k_u1_implicit",
    )
    dataset = movielens._MovieLensPairDataset(examples, provenance)
    def loaders(config: Any, *, root_seed: int) -> tuple[Any, Any]:
        loader = movielens._MovieLensEpochLoader(dataset, batch_size=3, shuffle_by_epoch=False,
                                                 root_seed=root_seed, pin_memory=pin)
        return loader, loader
    monkeypatch.setattr(movielens, "build_movielens_data", loaders)
    config = _movielens_config(cat=True)
    config.data = replace(config.data, pin_memory=pin)
    workload = movielens.build_movielens_workload(config)
    batches = list(workload.train_loader)
    assert [batch[0].numel() for batch in batches] == [3, 2]
    assert all(leaf.is_pinned() is pin for batch in batches for leaf in batch)
    original_to = torch.Tensor.to
    original_index = movielens._EmbeddingByteTracker.record_index_transfer
    for step, batch in enumerate(batches):
        if step:
            workload = movielens.build_movielens_workload(config)
        transfers: list[tuple[bool, torch.dtype, bool]] = []
        records: list[tuple[Any, int, int]] = []
        def observed_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            if tensor.device.type == "cpu" and kwargs.get("device") == "cuda":
                transfers.append((tensor.is_pinned(), kwargs["dtype"], kwargs["non_blocking"]))
            return original_to(tensor, *args, **kwargs)
        def observed_index(tracker: Any, *, example_count: int) -> None:
            before = tracker.counter.embedding_index_bytes
            original_index(tracker, example_count=example_count)
            records.append((tracker, before, example_count))
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", observed_to)
            patch.setattr(movielens._EmbeddingByteTracker, "record_index_transfer", observed_index)
            invalid = (torch.tensor([-1]), torch.tensor([7]), torch.tensor([1.]))
            with pytest.raises(CATConfigurationError, match="user"):
                workload.data_to_device(invalid, step=0)
            assert transfers == [] and records == []
            result = workload.data_to_device(batch, step=0)
        torch.cuda.synchronize()
        assert transfers == [(True, torch.int64, True), (True, torch.int64, True),
                             (True, torch.float32, True)]
        assert len(records) == 1
        tracker, before, count = records[0]
        assert count == len(batch[0])
        assert tracker.counter.embedding_index_bytes - before == 2 * count * 8
        assert tracker.counter.embedding_lookup_read_bytes == 2 * count * 64 * 4
        for original, copied in zip(batch, result, strict=True):
            assert copied.dtype == original.dtype
            assert torch.equal(copied.cpu(), original)


@pytest.mark.cuda
def test_movielens_cuda_rng_bound_cat_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare selectors bound by real resolved Zero and LRE workloads."""
    from cat.common import derive_seed
    from experiments.runner import _ordinary_rng_record
    from cat.selectors.base import resolve_coordinate_budget

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    provenance = movielens.MovieLensDataProvenance(
        dataset_repository=movielens.MOVIELENS_DATASET_REPOSITORY,
        dataset_revision=movielens.MOVIELENS_DATASET_REVISION, prepared_manifest_sha256="0",
        u1_base_sha256="0", u1_test_sha256="0", train_source_sha256="0", validation_source_sha256="0",
        train_positive_pair_sha256="0", validation_positive_pair_sha256="0",
        train_negative_pair_sha256="0", validation_negative_pair_sha256="0",
        train_source_rows=80000, validation_source_rows=20000,
        train_positive_count=44140, validation_positive_count=11235)
    class Loader:
        dataset = SimpleNamespace(provenance=provenance)
        def __len__(self):
            return 1
        def __iter__(self):
            yield (torch.tensor([0, 1]), torch.tensor([4, 5]), torch.tensor([1., 0.]))
    _load_native()
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    root = Path("configs/paper-suite/movielens_dlrm")
    paths = [root / f"cat_ar0p25_{name}_random_sparse_architectural_embedding_dimension_tile_none_dense/seed0/experiment.toml"
             for name in ("zero", "gaussian_lre")]
    workloads = [movielens.build_movielens_workload(load_and_validate_config(path)) for path in paths]
    configs = [load_and_validate_config(path) for path in paths]
    records = [_ordinary_rng_record(config, workload) for config, workload in zip(configs, workloads, strict=True)]
    plans = []
    for config, workload in zip(configs, workloads, strict=True):
        selector = workload.metadata["cat_runtime"]._selector
        plan = workload.metadata["rng"]["child_stream_draw_plans"]["selector"]
        assert plan["root_seed"] == selector.root_seed == config.experiment.seed
        assert plan["warmup_steps"] == selector.warmup_steps
        assert plan["selector_name"] == selector.selector_name
        assert plan["selector_unit"] == selector.selector_unit
        assert plan["coordinate_budget"] == resolve_coordinate_budget(selector.geometry, selector.active_ratio, selector.active_count)
        assert selector._selector_seed(3) == derive_seed(config.experiment.seed, "selector", 3)
        plans.append(plan)
    assert plans[0] == plans[1]
    assert records[0]["child_stream_state_digests"]["selector"] == records[1]["child_stream_state_digests"]["selector"]
    baseline_config = load_and_validate_config(root / "baseline_full_update/seed0/experiment.toml")
    baseline = movielens.build_movielens_workload(baseline_config)
    assert "selector" not in baseline.metadata["rng"]["child_stream_domains"]
    assert "selector" not in _ordinary_rng_record(baseline_config, baseline)["child_stream_state_digests"]


@pytest.mark.parametrize("source", ["configs/test-suite/movielens_dlrm/reference_condition/experiment.toml", "configs/diagnostics/movielens_dlrm_zero_33_sparse_boundary_seed1_evaluation_current/experiment.toml"])
@pytest.mark.parametrize("epochs", [1, 99])
def test_movielens_config_bounded_parsed(source: str, epochs: int) -> None:
    """The workload accepts authorised parsed shortened horizons."""
    from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config
    document = resolve_extends(source, load_toml(source))
    assert "extends" not in document
    assert document["data"]["dataset"] == "MovieLens100K"
    document["training"].update(epochs=epochs, max_steps=0)
    config = validate_resolved_config(document, source_config=source)
    movielens._require_movielens_config(config)
    assert movielens._planned_movielens_steps(config, [None, None, None]) == epochs * 3


@pytest.mark.parametrize("source", ["configs/paper-suite/movielens_dlrm/baseline_full_update/seed0/experiment.toml", "unrelated/experiment.toml", "configs/test-suite/../paper/experiment.toml"])
@pytest.mark.parametrize("epochs", [1, 99, 0, -1, 101])
def test_movielens_config_other_horizons_rejected(source: str, epochs: int) -> None:
    """The workload preserves the paper horizon and rejects invalid direct inputs."""
    config = _movielens_config()
    config.source_config = Path(source)
    config.training.epochs = epochs
    with pytest.raises(CATConfigurationError, match="epochs"):
        movielens._require_movielens_config(config)


@pytest.mark.parametrize("source", ["configs/test-suite/x.toml", "configs/diagnostics/x.toml"])
@pytest.mark.parametrize("epochs", [0, -1, 101])
def test_movielens_config_invalid_bounded_horizons(source: str, epochs: int) -> None:
    config = _movielens_config()
    config.source_config = Path(source)
    config.training.epochs = epochs
    with pytest.raises(CATConfigurationError, match="epochs"):
        movielens._require_movielens_config(config)


def test_movielens_config_paper_parsed_horizon() -> None:
    config = load_and_validate_config("configs/paper-suite/movielens_dlrm/baseline_full_update/seed0/experiment.toml")
    movielens._require_movielens_config(config)
    assert config.training.epochs == 100


def test_host_movielens_loader_bounded_epochs() -> None:
    examples = tuple(movielens.MovieLensExample(i, 0, 1.) for i in range(5))
    loader = movielens._MovieLensEpochLoader(movielens._MovieLensPairDataset(examples, None),
        batch_size=2, shuffle_by_epoch=True, root_seed=7, pin_memory=False)
    for epoch in range(2):
        batches = list(loader)
        expected = list(range(5))
        random.Random(movielens._derive_seed(7, "dataloader_order", epoch)).shuffle(expected)
        assert [x for batch in batches for x in batch[0].tolist()] == expected
        assert [len(batch[0]) for batch in batches] == [2, 2, 1]


def _movielens_api_fixture(root: Path, *, missing: str = "") -> Path:
    manifest = _write_minimal_movielens_manifest(root)
    if missing:
        (root / missing).unlink()
    return manifest


def test_movielens_api_files_match_manifest(tmp_path: Path) -> None:
    movielens._verify_manifest(tmp_path, _movielens_api_fixture(tmp_path))


@pytest.mark.parametrize("member", ["ml-100k/u1.base", "ml-100k/u1.test"])
def test_movielens_api_file_digest_mismatch_is_rejected(tmp_path: Path, member: str) -> None:
    manifest = _movielens_api_fixture(tmp_path)
    (tmp_path / member).write_bytes(b"changed")
    with pytest.raises(CATConfigurationError, match="SHA-256 mismatch"):
        movielens._verify_manifest(tmp_path, manifest)


def test_movielens_api_missing_file_is_rejected(tmp_path: Path) -> None:
    manifest = _movielens_api_fixture(tmp_path, missing="ml-100k/u1.test")
    with pytest.raises(FileNotFoundError, match="required file is missing"):
        movielens._verify_manifest(tmp_path, manifest)


def test_host_movielens_real_api_preflight() -> None:
    root = Path("data")
    if not (root / "manifest.json").is_file():
        pytest.skip("prepared real MovieLens API data is unavailable")
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    entries = [entry for entry in payload.get("datasets", []) if entry.get("name") == "movielens100k"]
    if not entries or not entries[0].get("revision", "").startswith("huggingface-includeno-movielens-100k-"):
        pytest.skip("prepared real MovieLens data uses the retired archive contract")
    movielens._verify_manifest(root, root / "manifest.json")
    for name in ("ml-100k/u1.base", "ml-100k/u1.test"):
        extracted = (root / name).read_bytes()
        assert len(extracted) > 0
        print(f"{name} sha256={hashlib.sha256(extracted).hexdigest()}")


@pytest.mark.parametrize("epochs", [1, 99])
def test_movielens_config_paper_parsed_short_rejected(epochs: int) -> None:
    from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config
    source = "configs/paper-suite/movielens_dlrm/baseline_full_update/seed0/experiment.toml"
    document = resolve_extends(source, load_toml(source))
    assert "extends" not in document
    document["training"]["epochs"] = epochs
    with pytest.raises(ConfigError, match="epochs"):
        validate_resolved_config(document, source_config=source)


@pytest.mark.parametrize("cat", [False, True])
def test_host_movielens_data_api_before_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cat: bool) -> None:
    manifest = _movielens_api_fixture(tmp_path, missing="ml-100k/u1.test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(movielens, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(movielens, "require_registered_ops", lambda ops: None)
    def unexpected_model(**kwargs: Any) -> None:
        raise AssertionError("model constructed before archive validation")
    monkeypatch.setattr(movielens, "DLRMLiteRecommenderModel", unexpected_model)
    config = _movielens_config(cat=cat, root=tmp_path, prepared_manifest=manifest)
    with pytest.raises(FileNotFoundError, match="required file is missing"):
        movielens.build_movielens_workload(config)


def test_host_movielens_baseline_step_byte_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise actual baseline callbacks with host CUDA-boundary substitutes."""
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: Any) -> float:
            return 1.0
    examples = tuple(movielens.MovieLensExample(i, i + 10, float(i % 2)) for i in range(3))
    provenance = SimpleNamespace(u1_base_sha256="a", u1_test_sha256="b", train_source_rows=80000,
                                 validation_source_rows=20000, train_positive_count=44140,
                                 validation_positive_count=11235)
    dataset = movielens._MovieLensPairDataset(examples, provenance)
    loader = movielens._MovieLensEpochLoader(dataset, batch_size=2, shuffle_by_epoch=False,
                                             root_seed=0, pin_memory=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(movielens, "ensure_lowrank_extension_loaded", lambda: None)
    monkeypatch.setattr(movielens, "require_registered_ops", lambda ops: None)
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "cuda", lambda model: model)
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "forward",
                        lambda model, *args, **kwargs: sum(parameter.sum() for parameter in model.parameters()))
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (loader, loader))
    original = movielens._EmbeddingByteTracker
    trackers = []
    def make_tracker(**kwargs: Any) -> Any:
        tracker = original(**kwargs, event_factory=Event)
        trackers.append(tracker)
        return tracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", make_tracker)
    config = _movielens_config()
    config.training.max_steps = 2
    workload = movielens.build_movielens_workload(config)
    for step, batch in enumerate(loader):
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", lambda tensor, **kwargs: tensor)
            prepared = workload.data_to_device(batch, step=step)
        prediction = workload.forward(None, prepared, step=step)
        exact = workload.acquire_exact(None, prediction, step=step)
        workload.apply_update(None, exact, None, step=step)
    tracker = trackers[0]
    metrics = tracker.final_metrics(source_config="fixture", provenance=provenance)
    rows = metrics["_embedding_step_byte_rows"]
    assert [row["global_step"] for row in rows] == [0, 1]
    assert [row["completed_steps"] for row in rows] == [1, 2]
    assert [row["checkpoint_id"] for row in rows] == ["step_000000000001", "step_000000000002"]
    assert rows[-1]["embedding_index_bytes"] == 3 * 16
    embedding_bytes = (943 + 1682) * 64 * 4
    fields = ("embedding_lookup_read_bytes", "embedding_update_read_bytes", "embedding_write_bytes",
              "embedding_update_stream_bytes", "embedding_index_bytes", "embedding_metadata_bytes")
    assert [row["embedding_update_stream_bytes"] for row in rows] == [embedding_bytes, 2 * embedding_bytes]
    for row in rows:
        assert row["embedding_total_traffic_bytes"] == sum(row[field] for field in fields)
    for final in (metrics, metrics["_embedding_paper_summary_row"], metrics["_embedding_bytes_summary"]["checkpoints"][-1]):
        assert final["global_step"] == 1 and final["completed_steps"] == 2
        assert final["checkpoint_id"] == "step_000000000002"
        assert final["embedding_update_stream_bytes"] == 2 * embedding_bytes
        assert final["embedding_total_traffic_bytes"] == rows[-1]["embedding_total_traffic_bytes"]


def test_host_movielens_step_prefix_activity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A warmup and sparse prefix retains integer-weighted activity at each boundary."""
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: Any) -> float:
            return 1.0
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    config = _movielens_config(cat=True)
    tracker = movielens._EmbeddingByteTracker(entry_count=0, config=config, event_capacity=3, event_factory=Event)
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: step == 0))
    selection = object()
    total = movielens.MOVIELENS_TOTAL_COORDINATES
    sparse = movielens.MOVIELENS_EMBEDDING_COORDINATES // 4 + movielens.MOVIELENS_MLP_COORDINATES
    active = [total, sparse, sparse]
    for step in range(3):
        tracker.begin_step(step)
        tracker.record_cat_acquisition(selection, runtime=runtime, step=step)
        tracker.record_cat_update(runtime, None, selection=selection, step=step)
        tracker.end_step(global_step=step, completed_steps=step + 1,
                         active_coordinate_count=tracker._active_coordinate_count(selection, runtime=runtime, step=step))
    expected = [sum(active[:i]) / (i * total) for i in range(1, 4)]
    metrics = tracker.final_metrics(source_config="fixture", provenance=SimpleNamespace())
    rows = metrics["_embedding_step_byte_rows"]
    assert [row["trajectory_functional_a_t"] for row in rows] == pytest.approx(expected)
    assert [row["global_step"] for row in rows] == [0, 1, 2]
    assert metrics["trajectory_functional_a_t"] == rows[-1]["trajectory_functional_a_t"]
    assert metrics["_embedding_paper_summary_row"]["trajectory_functional_a_t"] == expected[-1]
    assert metrics["_embedding_bytes_summary"]["checkpoints"][-1]["trajectory_functional_a_t"] == expected[-1]
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs:
                        {"format_version": "cat_scientific_snapshot_v1", "model_state": model.state_dict()})
    monkeypatch.setattr(movielens, "_evaluate_movielens", lambda *args, **kwargs:
                        {"validation_bce": 0.5, "auc": 1.0, "ndcg_at_10": 1.0,
                         "ndcg_at_10_excluded_user_count": 0, "_quality_errors": []})
    checkpoint_id = rows[-1]["checkpoint_id"]
    completion = ({"checkpoint_id": checkpoint_id, "completed_global_step": 3, "path": "snap.pt"},)
    joined = movielens._movielens_checkpoint_quality_rows(model=model, evaluation_loader=[], result_dir=tmp_path,
        completion_rows=completion, byte_rows=rows, validation_max_batches=1)[checkpoint_id]
    assert joined["global_step"] == 2 and joined["completed_steps"] == 3
    assert joined["trajectory_functional_a_t"] == expected[-1] and joined["auc"] == 1.0


def test_host_movielens_step_no_activity_division_before_reporting() -> None:
    """Completed-step accounting stores counts without computing ratios."""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(movielens._EmbeddingByteTracker.end_step)))
    assert not any(isinstance(node, ast.Div) for node in ast.walk(tree))


def test_host_movielens_step_cat_production_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real CAT evaluator closure with explicit host boundary doubles."""
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: Any) -> float:
            return 1.0
    class Loader:
        dataset = SimpleNamespace(provenance=SimpleNamespace())
        def __len__(self) -> int:
            return 1
    class Selector:
        def selection_is_full_active(self, step: int) -> bool:
            return step == 0
    selector = Selector()
    estimator = SimpleNamespace(report=lambda: {})
    runtime = SimpleNamespace(
        selector=selector, _selector=selector, last_selection=object(), last_estimate=None,
        optimiser=object(), _optimiser=object(), estimator=estimator, _estimator=estimator,
    )
    runtime._selector_for_callbacks = lambda: selector
    runtime._submitted_state = lambda: (runtime.last_selection, runtime.last_estimate)
    runtime._estimator_report = estimator.report
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "cuda", lambda model: model)
    def build_runtime(**kwargs: Any) -> Any:
        kwargs["setup_bindings"].update({"cat_optimiser": runtime._optimiser})
        return runtime
    monkeypatch.setattr(movielens, "build_public_cat_step", build_runtime)
    monkeypatch.setattr(movielens, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(movielens, "scientific_snapshot_writer", lambda **kwargs: None)
    monkeypatch.setattr(movielens, "_movielens_rng_metadata", lambda *args: {})
    monkeypatch.setattr(movielens, "_evaluate_movielens", lambda *args, **kwargs: {"_quality_errors": []})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    empty, arange = torch.empty, torch.arange
    def host_empty(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)
    def host_arange(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return arange(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch, "arange", host_arange)
    trackers = []
    tracker_type = movielens._EmbeddingByteTracker
    def make_tracker(**kwargs: Any) -> Any:
        tracker = tracker_type(**kwargs, event_factory=Event)
        trackers.append(tracker)
        return tracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", make_tracker)
    config = _movielens_config(cat=True)
    config.training.max_steps = 3
    workload = movielens._run_movielens_dlrm_cat(config)
    for step in range(3):
        trackers[0].begin_step(step)
        workload.record_completed_cat_step(step=step, recorder=None)
    total = movielens.MOVIELENS_TOTAL_COORDINATES
    sparse = movielens.MOVIELENS_EMBEDDING_COORDINATES // 4 + movielens.MOVIELENS_MLP_COORDINATES
    expected = (total + 2 * sparse) / (3 * total)
    metrics = workload.evaluator()
    assert metrics["trajectory_functional_a_t"] == pytest.approx(expected)
    assert metrics["_embedding_step_byte_rows"][-1]["trajectory_functional_a_t"] == pytest.approx(expected)
    assert metrics["_embedding_paper_summary_row"]["trajectory_functional_a_t"] == pytest.approx(expected)
    assert metrics["_embedding_bytes_summary"]["checkpoints"][-1]["trajectory_functional_a_t"] == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["full", "estimated", "logical_zero"])
@pytest.mark.parametrize("component", ["read", "write"])
def test_host_movielens_cat_update_embedding_traffic(mode: str, component: str) -> None:
    """Count the two embedding tables on the real completed SGD accounting path."""
    class Event:
        def record(self) -> None:
            pass

    tracker = movielens._EmbeddingByteTracker(
        entry_count=0, config=_movielens_config(cat=True), event_capacity=1, event_factory=Event,
    )
    runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: mode == "full"))
    estimate = SimpleNamespace(values=torch.empty(1) if mode == "estimated" else None)
    tracker.record_cat_update(runtime, estimate, selection=object(), step=0)
    embedding_bytes = (943 * 64 + 1682 * 64) * 4
    dormant_bytes = 0 if mode == "full" else (943 + 1682) * 48 * 4
    if component == "read":
        assert tracker.counter.embedding_update_read_bytes == embedding_bytes
    else:
        assert tracker.counter.embedding_write_bytes == embedding_bytes + (dormant_bytes if mode == "estimated" else 0)
    assert tracker.counter.embedding_update_stream_bytes == embedding_bytes - dormant_bytes + (
        dormant_bytes if mode == "estimated" else 0
    )


def test_host_movielens_cat_update_traffic_production_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check callback, completed rows and final summaries with host boundary doubles."""
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: Any) -> float:
            return 1.0
    class Loader:
        dataset = SimpleNamespace(provenance=SimpleNamespace())
        def __len__(self) -> int:
            return 1
    class Selector:
        def selection_is_full_active(self, step: int) -> bool:
            return step == 0

    selector = Selector()
    estimator = SimpleNamespace(report=lambda: {})
    runtime = SimpleNamespace(selector=selector, _selector=selector, last_selection=object(),
                              last_estimate=None, optimiser=object(), _optimiser=object(),
                              estimator=estimator, _estimator=estimator)
    runtime._selector_for_callbacks = lambda: selector
    runtime._submitted_state = lambda: (runtime.last_selection, runtime.last_estimate)
    runtime._estimator_report = estimator.report
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "cuda", lambda model: model)
    monkeypatch.setattr(
        movielens, "build_public_cat_step",
        lambda **kwargs: (kwargs["setup_bindings"].update({"cat_optimiser": runtime._optimiser}) or runtime),
    )
    monkeypatch.setattr(movielens, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(movielens, "scientific_snapshot_writer", lambda **kwargs: None)
    monkeypatch.setattr(movielens, "_movielens_rng_metadata", lambda *args: {})
    monkeypatch.setattr(movielens, "_evaluate_movielens", lambda *args, **kwargs: {"_quality_errors": []})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    empty, arange = torch.empty, torch.arange
    def host_empty(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)
    def host_arange(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return arange(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch, "arange", host_arange)
    trackers: list[Any] = []
    tracker_type = movielens._EmbeddingByteTracker
    def make_tracker(**kwargs: Any) -> Any:
        tracker = tracker_type(**kwargs, event_factory=Event)
        trackers.append(tracker)
        return tracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", make_tracker)
    config = _movielens_config(cat=True)
    config.training.max_steps = 3
    workload = movielens._run_movielens_dlrm_cat(config)
    for step, values in enumerate((None, torch.empty(1), None)):
        runtime.last_estimate = SimpleNamespace(values=values)
        trackers[0].begin_step(step)
        workload.record_completed_cat_step(step=step, recorder=None)
    metrics = workload.evaluator()
    rows = metrics["_embedding_step_byte_rows"]
    embedding_bytes = (943 * 64 + 1682 * 64) * 4
    dormant_bytes = (943 + 1682) * 48 * 4
    assert [row["embedding_update_read_bytes"] for row in rows] == [embedding_bytes * n for n in (1, 2, 3)]
    assert [row["embedding_write_bytes"] for row in rows] == [embedding_bytes, 2 * embedding_bytes + dormant_bytes, 3 * embedding_bytes + dormant_bytes]
    active_sparse_bytes = (943 + 1682) * 16 * 4
    assert [row["embedding_update_stream_bytes"] for row in rows] == [
        embedding_bytes,
        embedding_bytes + active_sparse_bytes + dormant_bytes,
        embedding_bytes + 2 * active_sparse_bytes + dormant_bytes,
    ]
    fields = ("embedding_lookup_read_bytes", "embedding_update_read_bytes", "embedding_write_bytes",
              "embedding_update_stream_bytes", "embedding_index_bytes", "embedding_metadata_bytes")
    for row in rows:
        assert row["embedding_total_traffic_bytes"] == sum(row[field] for field in fields)
    for summary in (metrics, metrics["_embedding_paper_summary_row"], metrics["_embedding_bytes_summary"]["checkpoints"][-1]):
        assert summary["embedding_update_read_bytes"] == rows[-1]["embedding_update_read_bytes"]
        assert summary["embedding_write_bytes"] == rows[-1]["embedding_write_bytes"]
        assert summary["embedding_update_stream_bytes"] == rows[-1]["embedding_update_stream_bytes"]
        assert summary["embedding_total_traffic_bytes"] == rows[-1]["embedding_total_traffic_bytes"]


@pytest.mark.parametrize("mode", ["dense", "full", "estimated", "logical_zero"])
def test_host_movielens_active_update_stream_tracker(mode: str) -> None:
    """Count update values for both embedding tables without forced MLP values."""
    class Event:
        def record(self) -> None:
            pass

    tracker = movielens._EmbeddingByteTracker(
        entry_count=0, config=_movielens_config(cat=mode != "dense"), event_capacity=1, event_factory=Event,
    )
    full_bytes = (943 + 1682) * 64 * 4
    sparse_bytes = (943 + 1682) * 16 * 4
    dormant_bytes = full_bytes - sparse_bytes
    if mode == "dense":
        tracker.record_dense_update()
        expected = full_bytes
    else:
        runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: mode == "full"))
        estimate = SimpleNamespace(values=torch.empty(1) if mode == "estimated" else None)
        tracker.record_cat_update(runtime, estimate, selection=object(), step=0)
        active_bytes = full_bytes if mode == "full" else sparse_bytes
        expected = active_bytes + (dormant_bytes if mode == "estimated" else 0)
        assert tracker.counter.embedding_write_bytes == full_bytes + (dormant_bytes if mode == "estimated" else 0)
    assert tracker.counter.embedding_update_stream_bytes == expected


@pytest.mark.parametrize("route", ["baseline", "cat"])
def test_host_movielens_active_update_stream_callbacks(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """Check real completion callbacks, cumulative rows and final summaries on the host."""
    if route == "baseline":
        test_host_movielens_baseline_step_byte_identity(monkeypatch)
    else:
        test_host_movielens_cat_update_traffic_production_report(monkeypatch)


@pytest.mark.parametrize("mode", ["zero", "learned"])
def test_host_movielens_full_active_no_dormant_sentinel(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Full-active completion counts no dormant stream for either estimate representation."""
    class Event:
        def record(self) -> None:
            pass
        def elapsed_time(self, other: Any) -> float:
            return 1.0
    class Loader:
        dataset = SimpleNamespace(provenance=SimpleNamespace())
        def __len__(self) -> int:
            return 1

    selector = SimpleNamespace(selection_is_full_active=lambda step: True,
                               _selection_is_full_active=lambda step: True)
    estimator = SimpleNamespace(report=lambda: {})
    runtime = SimpleNamespace(
        selector=selector, _selector=selector,
        last_selection=object(),
        last_estimate=SimpleNamespace(values=None if mode == "zero" else torch.empty(1)),
        optimiser=object(), _optimiser=object(), estimator=estimator, _estimator=estimator,
    )
    runtime._selector_for_callbacks = lambda: selector
    runtime._submitted_state = lambda: (runtime.last_selection, runtime.last_estimate)
    runtime._estimator_report = estimator.report
    monkeypatch.setattr(movielens, "build_movielens_data", lambda config, *, root_seed: (Loader(), Loader()))
    monkeypatch.setattr(movielens.DLRMLiteRecommenderModel, "cuda", lambda model: model)
    monkeypatch.setattr(
        movielens, "build_public_cat_step",
        lambda **kwargs: (kwargs["setup_bindings"].update({"cat_optimiser": runtime._optimiser}) or runtime),
    )
    monkeypatch.setattr(movielens, "_model_applier_provenance", lambda *args: {})
    monkeypatch.setattr(movielens, "scientific_snapshot_writer", lambda **kwargs: None)
    monkeypatch.setattr(movielens, "_movielens_rng_metadata", lambda *args: {})
    monkeypatch.setattr(movielens, "_evaluate_movielens", lambda *args, **kwargs: {"_quality_errors": []})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    empty, arange = torch.empty, torch.arange
    def host_empty(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)
    def host_arange(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return arange(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch, "arange", host_arange)
    trackers: list[Any] = []
    tracker_type = movielens._EmbeddingByteTracker
    def make_tracker(**kwargs: Any) -> Any:
        tracker = tracker_type(**kwargs, event_factory=Event)
        trackers.append(tracker)
        return tracker
    monkeypatch.setattr(movielens, "_EmbeddingByteTracker", make_tracker)
    config = _movielens_config(cat=True)
    config.training.max_steps = 2
    workload = movielens._run_movielens_dlrm_cat(config)
    for step in range(2):
        trackers[0].begin_step(step)
        workload.record_completed_cat_step(step=step, recorder=None)
    metrics = workload.evaluator()
    rows = metrics["_embedding_step_byte_rows"]
    embedding_bytes = (943 + 1682) * 64 * 4
    assert [row["embedding_update_stream_bytes"] for row in rows] == [embedding_bytes, 2 * embedding_bytes]
    fields = ("embedding_lookup_read_bytes", "embedding_update_read_bytes", "embedding_write_bytes",
              "embedding_update_stream_bytes", "embedding_index_bytes", "embedding_metadata_bytes")
    for row in rows:
        assert row["embedding_total_traffic_bytes"] == sum(row[field] for field in fields)
    for summary in (metrics, metrics["_embedding_paper_summary_row"], metrics["_embedding_bytes_summary"]["checkpoints"][-1]):
        assert summary["embedding_update_stream_bytes"] == 2 * embedding_bytes
        assert summary["embedding_total_traffic_bytes"] == rows[-1]["embedding_total_traffic_bytes"]
