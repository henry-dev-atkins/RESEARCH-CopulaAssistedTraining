"""Focused tests for the result plotting reductions and group guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.plot_results import Group, Run, common_trajectory, group_runs, stats


def make_run(seed: int) -> Run:
    return Run(
        path=Path(f"result-{seed}"),
        protocol="mnist_linear",
        seed=seed,
        config={"CAT": {"enabled": False}, "experiment": {"seed": seed}},
        summary={"final_quality": {"validation_accuracy": 0.9}},
        steps=[],
        metrics=[],
        source_config="configs/paper-suite/mnist_linear/baseline_torch/seed0/experiment.toml",
    )


def test_stats_uses_sample_standard_deviation() -> None:
    assert stats([1.0, 2.0, 3.0]) == (2.0, 1.0)


def test_accuracy_is_rendered_as_percent() -> None:
    run = make_run(0)
    assert run.final("quality") == 90.0


def test_common_trajectory_uses_intersection_without_extrapolation() -> None:
    series = [
        (np.array([0.0, 2.0]), np.array([0.0, 2.0])),
        (np.array([0.0, 2.0]), np.array([0.0, 4.0])),
        (np.array([0.0, 2.0]), np.array([0.0, 6.0])),
    ]
    x, y = common_trajectory(series)
    assert x[0] == 0.0
    assert x[-1] == 2.0
    assert np.isclose(y[:, -1].mean(), 4.0)


def test_group_requires_exactly_seed_zero_one_two() -> None:
    assert Group("valid", [make_run(0), make_run(1), make_run(2)]).valid
    assert not Group("too_many", [make_run(0), make_run(1), make_run(2), make_run(3)]).valid
    assert not Group("missing", [make_run(0), make_run(2)]).valid


def test_group_keeps_distinct_authored_source_roles_separate() -> None:
    first = [make_run(seed) for seed in range(3)]
    second = [make_run(seed) for seed in range(3)]
    for run in first:
        run.source_config = f"configs/paper-suite/mnist_linear/reference_a/seed{run.seed}/experiment.toml"
    for run in second:
        run.source_config = f"configs/paper-suite/mnist_linear/reference_b/seed{run.seed}/experiment.toml"
    audit = {"warnings": [], "omissions": []}
    groups = group_runs(first + second, audit)["mnist_linear"]
    assert len(groups) == 2
    assert all(group.valid for group in groups)


def test_group_keeps_scientific_name_fields_separate() -> None:
    first = [make_run(seed) for seed in range(3)]
    second = [make_run(seed) for seed in range(3)]
    for run in first:
        run.config = {"CAT": {"enabled": False, "estimator": {"name": "lowrank"}}, "experiment": {"seed": run.seed}}
    for run in second:
        run.config = {"CAT": {"enabled": False, "estimator": {"name": "zero"}}, "experiment": {"seed": run.seed}}
    audit = {"warnings": [], "omissions": []}
    groups = group_runs(first + second, audit)["mnist_linear"]
    assert len(groups) == 2


def test_group_labels_expose_rank_and_authored_condition() -> None:
    run = make_run(0)
    run.config = {
        "CAT": {
            "enabled": True,
            "active_ratio": 0.1,
            "estimator": {"name": "lowrank_diagonal", "lowrank": {"r_max": 4}},
            "selector": {"name": "max_var"},
        },
        "experiment": {"seed": 0},
    }
    run.source_config = "configs/paper-suite/mnist_linear/cat_ar0p1_lre_r4_max_var/seed0/experiment.toml"
    assert "max_var" in run.label
    assert "r=4" in run.label
    assert "[cat_ar0p1_lre_r4_max_var]" in run.label
