"""Check held-out seed summaries with explicit CPU boundary substitutes."""

from typing import Any

import pytest

from experiments.workloads import mnist
from tests.experiments.test_heldout_estimator_fatal import FakeEstimator, heldout_case


@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("kind", ["zero", "lowrank_diagonal", "history_svd_ridge"])
def test_heldout_summary_records_seed_and_draw_ranges(
        heldout_case: Any, monkeypatch: pytest.MonkeyPatch, seed: int, kind: str,
        ) -> None:
    """Report the seed and draw ranges used by the real evaluator with substituted inputs."""
    evaluator = mnist.evaluate_heldout_linear_mnist
    received_seeds: list[int] = []

    def evaluate_with_seed(config: Any, *args: Any) -> dict[str, Any]:
        """Set the fixture seed before calling the actual evaluator."""
        config.experiment.seed = seed
        received_seeds.append(config.experiment.seed)
        return evaluator(config, *args)

    monkeypatch.setattr(mnist, "evaluate_heldout_linear_mnist", evaluate_with_seed)
    estimator = None if kind == "zero" else FakeEstimator(kind)
    result = heldout_case(kind, estimator)
    summary = result["summary"]
    rows = result["draw_plan"]["rows"]
    assert received_seeds == [seed]
    assert summary["heldout_minibatch_derivation"] == "CAT_SEED"
    assert summary["heldout_minibatch_domain"] == "heldout_minibatch"
    assert summary["heldout_minibatch_root_seed"] == seed
    assert summary["heldout_minibatch_streams"] == {
        "work": {"stream_id": 0, "draw_id_start": 0, "draw_id_stop_exclusive": 2},
        "holdout": {"stream_id": 1, "draw_id_start": 2, "draw_id_stop_exclusive": 4},
    }
    for stream in summary["heldout_minibatch_streams"].values():
        assert [row["draw_id"] for row in rows if row["stream_id"] == stream["stream_id"]] == list(
            range(stream["draw_id_start"], stream["draw_id_stop_exclusive"])
        )
    assert result["draw_plan"]["sha256"] == "ab73c449082d25de63775d59dc11b4c0c039460ac0f143629bb6dbaa5dba8598"
    assert summary["draw_plan_sha256"] == result["draw_plan"]["sha256"]
    assert summary["diagnostic_fit_observation_count"] == (0 if estimator is None else 2)
    if estimator is not None:
        assert estimator.observations == [0, 1]
