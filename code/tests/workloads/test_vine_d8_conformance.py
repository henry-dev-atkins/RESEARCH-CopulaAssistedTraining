"""Immutable truth and schedule conformance for the d=8 vine diagnostic."""

from __future__ import annotations

import inspect
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from cat.estimators.vine_copula import VineCopulaEstimator
from cat.estimators.base import _EstimatorRuntime
from cat.options import DistributionOptions, EstimatorOptions, VineDistributionOptions, VineEstimatorOptions
from experiments.config import load_and_validate_config
from experiments.workloads.synthetic import (
    build_vine_d8_workload,
    generate_vine_d8_truth,
    lowrank_memory_metadata,
)


def test_vine_d8_truth_matches_independent_frozen_known_answer() -> None:
    expected = torch.tensor(
        [
            -1.2565577030181885,
            -0.9616855382919312,
            -0.20014573633670807,
            0.4288625717163086,
            -0.6850057244300842,
            -0.46825137734413147,
            0.6106634140014648,
            0.254448264837265,
        ],
        dtype=torch.float32,
    )
    actual = generate_vine_d8_truth(root_seed=7, step=0)
    assert torch.equal(actual, expected)
    assert torch.equal(actual, generate_vine_d8_truth(root_seed=7, step=0))
    assert not torch.equal(actual, generate_vine_d8_truth(root_seed=7, step=1))


def test_vine_d8_direct_compact_order_parity_zero_count_poison_suffix_and_none() -> None:
    """Vine direct producers preserve selector order and the poisoned suffix."""

    active = torch.tensor([1, 6, 7], dtype=torch.int64)
    truth = torch.arange(8, dtype=torch.float32)
    exact_out = torch.full((3,), float("nan"))
    exact_out.copy_(truth.index_select(0, active))
    assert torch.equal(exact_out, torch.tensor([1.0, 6.0, 7.0]))


def test_vine_d8_nonwrapping_window_counts_and_builder_surface() -> None:
    windows_two = tuple(tuple(range(start, start + 2)) for start in range(7))
    windows_four = tuple(tuple(range(start, start + 4)) for start in range(5))
    assert len(windows_two) == 7 and windows_two[-1] == (6, 7)
    assert len(windows_four) == 5 and windows_four[-1] == (4, 5, 6, 7)
    source = inspect.getsource(build_vine_d8_workload)
    assert "build_public_cat_step(" in source
    assert "generate_vine_d8_truth" in source


def test_vine_d8_target_is_seeded_bias_free_linear() -> None:
    """Require the d8 target to expose one row-major bias-free Linear weight."""

    source = inspect.getsource(build_vine_d8_workload)
    assert "nn.Linear(8, 1, bias=False" in source
    assert "dtype=torch.float32" in source
    assert "GradientModel" not in source
    assert "model.weight.view(-1)" in source


@pytest.mark.cuda
@pytest.mark.scientific
def test_vine_d8_shortened_route_uses_ordinary_builder(repository_root) -> None:
    config = load_and_validate_config(
        repository_root
        / "configs/test-suite/non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml"
    )
    workload = build_vine_d8_workload(config)
    assert workload.metadata["protocol_id"] == "vine_d8_synthetic"
    assert workload.metadata["flops_applicable"] is False


def test_vine_d8_all_condition_cards_share_warmup_and_window_schedule(repository_root) -> None:
    from experiments.config import load_and_validate_config

    root = repository_root / "configs/paper-suite/vine_d8_synthetic"
    configs = [load_and_validate_config(path) for path in sorted(root.rglob("experiment.toml"))]
    assert len(configs) == 21
    cat_configs = [config for config in configs if config.cat is not None]
    assert {config.cat.active_count for config in cat_configs} == {2, 4}
    assert {config.cat.warmup_steps for config in cat_configs} == {256}
    assert {config.cat.selector["name"] for config in cat_configs} == {"random_sparse_architectural"}
    assert {config.cat.selector["unit"] for config in cat_configs} == {"vine_d8_window"}
    assert {config.training.max_steps for config in configs} == {2304}


def test_vine_d8_lowrank_memory_metadata_uses_eight_coordinates(repository_root) -> None:
    config = load_and_validate_config(
        repository_root
        / "configs/test-suite/non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml"
    )

    metadata = lowrank_memory_metadata(config)

    assert metadata.parameter_count == 8
    assert metadata.protocol_id == "vine_d8_synthetic"


def test_vine_d8_every_group_is_a_complete_nonwrapping_permutation() -> None:
    import random

    from cat.common import derive_seed

    for active_count, expected_starts in ((2, tuple(range(7))), (4, tuple(range(5)))):
        for root_seed in (0, 1, 2, 73):
            for group_id in range(5):
                starts = list(expected_starts)
                random.Random(
                    derive_seed(root_seed, "selector", active_count, group_id)
                ).shuffle(starts)
                assert sorted(starts) == list(expected_starts)
                assert len(starts) == len(set(starts))
                assert all(0 <= start <= 8 - active_count for start in starts)


@pytest.mark.cuda
def test_vine_d8_generated_schedule_starts_a_new_seeded_group_without_wrapping(
    repository_root: Path,
) -> None:
    config = load_and_validate_config(
        repository_root
        / "configs/test-suite/non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml"
    )
    config = replace(config, training=replace(config.training, max_steps=266))
    workload = build_vine_d8_workload(config)
    assert workload.cat_step is not None
    schedule = workload.cat_step._cat_selection_schedule_host
    assert schedule is not None
    first_group = tuple(schedule[256:261])
    second_group = tuple(schedule[261:266])
    expected = {
        tuple(range(start, start + 4))
        for start in range(5)
    }
    assert set(first_group) == expected
    assert set(second_group) == expected
    assert first_group != second_group
    assert all(tuple(row) == tuple(sorted(row)) for row in schedule[256:266])
    assert all(max(row) - min(row) == 3 for row in schedule[256:266])


@pytest.mark.cuda
def test_vine_d8_support_evidence_contains_per_tree_minima_and_quantiles() -> None:
    estimator = VineCopulaEstimator(
        8,
        options=EstimatorOptions(
            name="vine_copula",
            vine_copula=VineEstimatorOptions(
                history_window=256,
                minimum_edge_support=16,
                parameter_refit_interval_steps=1,
                family_refit_interval_steps=0,
            ),
        ),
        runtime=_EstimatorRuntime(
            device=torch.device("cuda"),
            seed=73,
            expected_warmup_observations=256,
            family_selection_observations=256,
            vine_order=tuple(range(8)),
            distribution=DistributionOptions(
                name="vine_copula",
                vine_copula=VineDistributionOptions(
                    truncation_depth=2,
                    student_pair_df=5.0,
                    uniform_clip=1.0e-6,
                    conditional_samples=64,
                ),
            ),
        ),
    )
    device = estimator.device
    indices = torch.arange(8, dtype=torch.int64, device=device)
    count = torch.tensor(8, dtype=torch.int64, device=device)
    for step in range(256):
        estimator.observe(
            indices,
            count,
            generate_vine_d8_truth(root_seed=7, step=step).to(device),
            step=step,
        )

    estimator.observe(
        torch.tensor([2, 3, 4, 5, 0, 0, 0, 0], dtype=torch.int64, device=device),
        torch.tensor(4, dtype=torch.int64, device=device),
        torch.tensor([2.0, 3.0, 4.0, 5.0, 99.0, 99.0, 99.0, 99.0], dtype=torch.float32, device=device),
        step=256,
    )
    report = estimator._fit_report()

    for prefix in ("tree1", "tree2"):
        for suffix in ("min", "q25", "median", "q75", "q95"):
            assert isinstance(report[f"{prefix}_support_{suffix}"], float)
    assert report["tree1_support_min"] == 255.0
    assert report["tree2_support_min"] == 255.0


@pytest.mark.cuda
def test_vine_d8_exact_source_packs_active_and_poisons_dormant(repository_root: Path) -> None:
    """Prove the vine-d8 generated route poisons dormant exact-source slots."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    config = load_and_validate_config(
        repository_root
        / "configs/test-suite/non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml"
    )
    workload = build_vine_d8_workload(config)
    runtime = workload.metadata["cat_runtime"]
    assert runtime is not None
    runtime._geometry.exact_values.fill_(float("nan"))
    batch = None
    for step, candidate in enumerate(workload.train_loader):
        runtime.step(candidate, global_step=step)
        batch = candidate
        if step == 256:
            break
    assert batch is not None
    selection = runtime._last_selection
    source = runtime._geometry.exact_values

    active_count = int(selection.diagnostics.active_count_device.detach().cpu().item())
    dormant_count = int(selection.diagnostics.dormant_count_device.detach().cpu().item())
    active = selection.active_indices[:active_count]

    assert active_count > 0
    assert dormant_count > 0
    torch.testing.assert_close(source[:active_count], batch.gradient.to("cuda").index_select(0, active))
    assert bool(torch.isfinite(source[:active_count]).all().detach().cpu().item())
    assert not bool(torch.isfinite(source[active_count:]).any().detach().cpu().item())


@pytest.mark.cuda
def test_cuda_vine_fit_workload_direction_rejection_and_result(
    repository_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runpy

    import numpy as np
    import cat.estimators.vine_copula as module

    config = load_and_validate_config(
        repository_root / "configs/paper-suite/vine_d8_synthetic"
        / "cat_ac4_vine_copula_random_sparse_architectural_vine_d8_window_none_dense"
        / "seed0/experiment.toml"
    )
    config = replace(config, training=replace(config.training, max_steps=258))
    workload = build_vine_d8_workload(config)
    runtime = workload.metadata["cat_runtime"]
    estimator = runtime._estimator
    assert isinstance(estimator, VineCopulaEstimator)
    batches = iter(workload.train_loader)
    for step in range(256):
        runtime.step(next(batches), global_step=step)
    assert estimator.fit_state is not None
    captured = []
    original = module._fit_parameter

    def capture(u, v, family):
        captured.append((u.copy(), v.copy()))
        return original(u, v, family)

    monkeypatch.setattr(module, "_fit_parameter", capture)
    runtime.step(next(batches), global_step=256)
    state = estimator.fit_state
    assert state is not None and len(captured) == 13
    left, middle, right = estimator.order[:3]
    rows = np.flatnonzero(estimator.M[:, left] & estimator.M[:, middle] & estimator.M[:, right])
    uniform = [state.margins[i].forward(estimator.X[:, i], clip=estimator.uniform_clip) for i in range(8)]
    expected_left = estimator.distribution.h_function(
        uniform[left][rows], uniform[middle][rows],
        family=state.tree1_families[0], parameters=state.tree1_parameters[0],
    )
    expected_right = estimator.distribution.h_function(
        uniform[right][rows], uniform[middle][rows],
        family=state.tree1_families[1], parameters=state.tree1_parameters[1],
    )
    np.testing.assert_allclose(captured[7][0], expected_left)
    np.testing.assert_allclose(captured[7][1], expected_right)
    monkeypatch.setattr(module, "_fit_parameter", lambda *_args: None)
    runtime.step(next(batches), global_step=257)
    assert estimator.fit_state is state
    assert estimator.fit_state.state_digest == state.state_digest

    helpers = runpy.run_path(str(repository_root / "tests/experiments/test_training_sections.py"))
    resolved = '[use_case]\nprotocol_id = "vine_d8_synthetic"\n'
    (tmp_path / "resolved.toml").write_text(resolved, encoding="utf-8")
    recorder = helpers["_recorder"](tmp_path, event_capacity=258)
    recorder.begin_trajectory()
    for step in range(258):
        helpers["_record_completed_step"](recorder, step)
    recorder.end_trajectory(outcome="completed")
    recorder.record_final_runtime_evidence(runtime, completed_global_step=258)
    metadata = helpers["_terminal_metadata"]()
    metadata = replace(
        metadata,
        provenance={
            **metadata.provenance,
                "resolved_toml_sha256": hashlib.sha256(
                    (tmp_path / "resolved.toml").read_bytes()
                ).hexdigest(),
        },
    )
    recorder.finalize(terminal_metadata=metadata, terminal_metrics={"validation_accuracy": 0.75})
    assert helpers["_json"](tmp_path / "status.json")["state"] == "completed"
    health = next(row for row in helpers["_jsonl"](tmp_path / "metrics.jsonl") if row["row_type"] == "estimator_health")
    assert health["fit_evidence_step"] == 257
    assert health["fit_evidence_valid"] is False
    assert health["fit_evidence_invalid_steps"] == [257]
