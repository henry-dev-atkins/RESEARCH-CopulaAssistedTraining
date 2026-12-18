"""Connected LowRank query, observation and ordinary FLOP recording."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat import flops
from cat.estimators.base import build_estimator
from cat.estimators.lowrank_diagonal import (
    LOWRANK_QUERY_I64_SLOTS,
    LOWRANK_QUERY_JITTER_DIAGONAL_UPDATE_FACT_SLOT,
    LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT,
    LOWRANK_QUERY_RESCUE_ARITHMETIC_FLOPS_FACT_SLOT,
)
from cat.options import DistributionOptions
from cat.recording import CANONICAL_SECTION_IDS
from experiments.config import load_and_validate_config
from experiments.measurements import UnifiedMeasurements
from experiments.workloads.mnist import _linear_image_flop_provider, estimator_options


@pytest.mark.cuda
def test_connected_unequal_width_retry_flush(tmp_path: Path) -> None:
    """Reconcile real rank-three rescue with a width-five partial observation."""

    config = load_and_validate_config(
        Path("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml")
    )
    estimator_config = deepcopy(dict(config.cat.estimator))
    estimator_config["lowrank"].update(
        r_max=3, projection_ridge=0.0, residual_abs_tol=1000.0, residual_rel_tol=1.0
    )
    estimator_config["psd"].update(
        on_failure="rescue", d_min=0.1, d_max=10.0, jitter_initial=100.0,
        jitter_max=100.0, jitter_multiplier=10.0, condition_warn=1.0, condition_fail=1.05,
        solve_clamp_fraction_warn=1.0, solve_clamp_fraction_fail=1.0,
    )
    config = replace(config, cat=replace(config.cat, estimator=estimator_config, warmup_steps=3))
    options = estimator_options(config)
    estimator = build_estimator(
        options, distribution=DistributionOptions(name="gaussian_mvn"), dimension=8,
        device=torch.device("cuda"), seed=7,
    )
    def capture_telemetry(**kwargs: object) -> bool:
        report = estimator.report()
        kwargs["observe_i64_destination"].copy_(torch.tensor([
            report["signed_core_input_width_last"], report["projection_count"],
            report["rank_truncation_step_count"], report["diagonal_projection_coordinate_count_last"],
        ], device="cuda", dtype=torch.int64))
        kwargs["query_i64_destination"].zero_()
        query = estimator.query_operation_facts
        kwargs["query_i64_destination"].copy_(torch.stack((
            torch.tensor(1 if query[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT] > 0 else 0, device="cuda"),
            torch.tensor(0, device="cuda"),
            query[LOWRANK_QUERY_I64_SLOTS["solve_active_diagonal_clamp_count_total"]],
            torch.tensor(0, device="cuda"),
            torch.tensor(3 if query[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT] > 0 else 0, device="cuda"),
            torch.tensor(1 if query[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT] > 0 else 0, device="cuda"),
            query[LOWRANK_QUERY_RESCUE_ARITHMETIC_FLOPS_FACT_SLOT],
        )))
        kwargs["query_f64_destination"].copy_(torch.tensor([
            report["psd_jitter_used_last"] or (100.0 if query[LOWRANK_QUERY_JITTER_RETRY_FACT_SLOT] else 0.0),
            report["psd_eigen_floor_last"] or 0.0,
        ], device="cuda", dtype=torch.float64))
        kwargs["factor_width_destination"].fill_(report["factor_width"])
        return True
    model = torch.nn.Module()
    model.linear = torch.nn.Linear(1, 8, bias=False, device="cuda")
    runtime = SimpleNamespace(
        estimator=estimator,
        selector=SimpleNamespace(selection_is_full_active=lambda step: step < 3),
        options=SimpleNamespace(active_count=4, warmup_steps=3),
        _lowrank_query_rank=lambda: 3,
        _capture_lowrank_telemetry=capture_telemetry,
    )
    workload = SimpleNamespace(model=model, cat_step=runtime)
    recorder = UnifiedMeasurements(tmp_path, event_capacity=1, workload=workload, config=config)
    active = torch.arange(8, dtype=torch.int64, device="cuda")
    dormant = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.int64, device="cuda")
    active_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    dormant_count = torch.tensor(4, dtype=torch.int64, device="cuda")
    gradient = torch.arange(8, dtype=torch.float32, device="cuda")
    selection = SimpleNamespace(
        active_indices=active, dormant_indices=dormant,
        diagnostics=SimpleNamespace(active_count_device=active_count, dormant_count_device=dormant_count),
    )
    provider = partial(
        _linear_image_flop_provider, config=config, model=model, coordinate_count=8,
        unit_ids=("linear:linear_row:0",),
    )

    recorder.begin_trajectory()
    full_count = torch.tensor(8, dtype=torch.int64, device="cuda")
    zero_count = torch.tensor(0, dtype=torch.int64, device="cuda")
    full_selection = SimpleNamespace(
        active_indices=active, dormant_indices=dormant,
        diagnostics=SimpleNamespace(active_count_device=full_count, dormant_count_device=zero_count),
    )
    prior_gradients = (
        torch.zeros(8, dtype=torch.float32, device="cuda"),
        torch.tensor([0.4, -0.4, 0.4, -0.4, 0.4, -0.4, 0.4, -0.4], device="cuda"),
        torch.tensor([0.4, 0.4, -0.4, -0.4, 0.4, 0.4, -0.4, -0.4], device="cuda"),
    )
    for step, prior_gradient in enumerate(prior_gradients):
        recorder.begin_step(step)
        for section in CANONICAL_SECTION_IDS:
            recorder.begin_section(section, step)
            if section == "observe_active":
                estimator.observe(active, full_count, prior_gradient, step=step)
                recorder.record_observe_operation_succeeded(step)
                recorder.record_calculated_step_flops(
                    step=step, examples=1, runtime=runtime, selection=full_selection,
                    step_flops_provider=provider,
                )
                estimator._reset_observation_history()
            recorder.end_section(section, step, outcome="completed")
        recorder.end_step(step, outcome="completed")
        recorder.record_completed_work(step=step, examples=1)
        recorder._flush_completed_prefix(step + 1, synchronize=True)
        prior_report = estimator.report()
        assert estimator.fatal_estimator_status.item() == 0
        assert prior_report["observation_count"] == step + 1
        assert prior_report["projection_count"] == step + 1
        assert recorder._lre_observe_facts_by_step[step]["projection_count"] == 1

    assert prior_report["factor_width"] == 2
    factors = estimator.U_storage[:, :2].to(dtype=torch.float64)
    gram = factors.T @ factors
    assert gram[0, 0].item() > 0 and gram[1, 1].item() > 0
    assert torch.linalg.det(gram).item() > 0
    assert torch.count_nonzero(estimator.U_storage[:, 2]).item() == 0
    target_step = len(prior_gradients)
    recorder.begin_step(target_step)
    for section in CANONICAL_SECTION_IDS:
        recorder.begin_section(section, target_step)
        if section == "estimate_dormant":
            estimator.estimate(active, active_count, dormant, dormant_count, gradient, step=target_step)
            recorder.record_estimate_operation_succeeded(target_step)
        elif section == "observe_active":
            estimator.observe(active, active_count, gradient, step=target_step)
            recorder.record_observe_operation_succeeded(target_step)
            recorder.record_calculated_step_flops(
                step=target_step, examples=1, runtime=runtime, selection=selection,
                step_flops_provider=provider,
            )
            estimator._reset_observation_history()
        recorder.end_section(section, target_step, outcome="completed")
    recorder.end_step(target_step, outcome="completed")
    recorder.record_completed_work(step=target_step, examples=1)
    torch.cuda.synchronize()

    native_query = estimator.query_operation_facts.detach().cpu().tolist()
    native_observe = estimator.report()
    assert estimator.fatal_selector_status.item() == 0
    assert estimator.fatal_estimator_status.item() == 0
    assert estimator.query_measurement_error.detach().cpu().tolist() == [0, 0, 0, 0]
    assert estimator.observe_measurement_error.detach().cpu().tolist() == [0, 0, 0, 0]
    assert native_observe["observation_count"] == 4
    assert native_observe["projection_count"] == 4
    assert native_observe["signed_core_input_width_last"] == 5
    assert native_query[2] == 3 and native_query[3] == 1
    assert native_query[28] > 0 and native_query[13] == 3 * native_query[28]

    recorder._flush_completed_prefix(target_step + 1, synchronize=True)
    observation = recorder._lre_observe_facts_by_step[target_step]
    query = recorder._lre_query_facts_by_step[target_step]
    assert observation["signed_core_input_width"] == 5
    assert observation["retained_rank"] == native_observe["factor_width"]
    assert observation["diagonal_projection_counts"] == (
        native_observe["diagonal_projection_coordinate_count_last"],
    )
    assert query["jitter_retry_count"] == native_query[28]
    assert query["rescue_arithmetic_flops"] == native_query[29]
    assert query["rescue_count"] == 1 and query["psd_jitter_used_last"] == 100.0
    assert recorder._last_flushed_completed_step == target_step + 1
    assert all(step in recorder._flushed_step_rows for step in range(target_step + 1))
    recorder.end_trajectory(outcome="completed")

    query_flops = flops.lowrank_conditional_query_flops(
        active=4, dormant=4, rank=3, projection_ridge=False,
        rescue_count=query["rescue_count"], eigen_floor_rescue_count=query["eigen_floor_rescue_count"],
        jitter_retry_count=query["jitter_retry_count"], rescue_arithmetic_flops=query["rescue_arithmetic_flops"],
        active_diagonal_clamp_count=query["active_diagonal_clamp_count"],
        conditional_variance_roundoff_clamp_count=query["conditional_variance_roundoff_clamp_count"],
        psd_jitter_used_last=query["psd_jitter_used_last"], jitter_initial=100.0,
        jitter_multiplier=10.0, jitter_max=100.0,
    )
    observe_flops = flops.lowrank_observation_projection_flops(
        active=4, dimension=8, rank=3, retained_rank=observation["retained_rank"],
        projection_count=observation["projection_count"],
        rank_truncation_step_count=observation["rank_truncation_step_count"],
        diagonal_projection_counts=observation["diagonal_projection_counts"],
    )
    assert estimator.query_flops.item() == query_flops
    optimiser = flops.optimiser_section_flops(
        active_coordinates=4, dormant_coordinates=4, dormant_semantics="estimated", update_rule="momentum"
    )
    expected_total = sum((
        flops.linear_forward_flops(1, 1, 8, bias=False),
        flops.cross_entropy_forward_flops(1, 8),
        flops.cross_entropy_logit_backward_flops(1, 8),
        flops.softmax_forward_flops(1, 8),
        flops.selected_linear_row_gradient_flops(batch=1, input_width=1, active_rows=4, bias=False),
        flops.exact_value_packing_flops(4), query_flops, observe_flops,
        optimiser["optimizer_state"], optimiser["apply_update"],
    ))
    rows = recorder._calculated_flop_rows
    assert [row["global_step"] for row in rows] == list(range(target_step + 1))
    for index, recorded in enumerate(rows):
        assert sum(recorded["operation_flops"].values()) == recorded["step_flops"]
        assert sum(recorded["section_flops"].values()) == recorded["step_flops"]
        assert recorded["training_flops"] == sum(row["step_flops"] for row in rows[:index + 1])
    assert recorder._training_flops == sum(row["step_flops"] for row in rows)
    row = rows[-1]
    assert row["operation_flops"]["linear_softmax_recomputation"] == 31
    assert row["operation_sections"]["linear_softmax_recomputation"] == "exact_values"
    assert row["global_step"] == target_step
    assert row["section_flops"]["estimate_dormant"] == query_flops
    assert row["section_flops"]["observe_active"] == observe_flops
    assert row["step_flops"] == expected_total
    assert row["training_flops"] == recorder._training_flops
    assert sum(row["operation_flops"].values()) == sum(row["section_flops"].values()) == expected_total
