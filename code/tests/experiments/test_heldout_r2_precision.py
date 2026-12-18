"""Exercise held-out error arithmetic with CPU-only diagnostic inputs."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.workloads import mnist


class FakeModel:
    """Provide the frozen model setup surface without using CUDA."""

    def cuda(self) -> "FakeModel":
        """Return the fake model without allocating on a device."""
        return self

    def load_state_dict(self, state: Any) -> None:
        """Accept the fake snapshot's model state."""
        assert state == {}

    def eval(self) -> None:
        """Accept the frozen-model evaluation transition."""


class FakeEstimator:
    """Return a fixed sequence of CPU predictions with clear fatal latches."""

    def __init__(self, predictions: list[float]) -> None:
        """Store one dormant prediction per held-out draw."""
        self.predictions = predictions
        self.fatal_estimator_status = torch.tensor(0, dtype=torch.int32)
        self.fatal_selector_status = torch.tensor(0, dtype=torch.int32)
        self.query_steps: list[int] = []

    def observe(self, indices: Any, count: Any, values: Any, *, step: int) -> None:
        """Accept one work gradient without changing the supplied inputs."""

    def estimate(self, active: Any, active_count: Any, dormant: Any, dormant_count: Any,
                 values: Any, *, step: int) -> SimpleNamespace:
        """Return the prediction for the current held-out draw."""
        self.query_steps.append(step)
        prediction = self.predictions[len(self.query_steps) - 1]
        return SimpleNamespace(values=torch.tensor([prediction], dtype=torch.float32),
                               conditional_variance_diag=None)

    def report(self) -> dict[str, int]:
        """Return the fake estimator's public status."""
        return {"fatal_estimator_status": 0}


@pytest.fixture
def evaluate_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run the real evaluator with two-coordinate CPU-only fake boundaries."""
    snapshot_path = tmp_path / "snapshot.pt"
    snapshot_path.write_bytes(b"snapshot")
    producer = {
        "config": SimpleNamespace(data=SimpleNamespace(batch_size=2)),
        "vision_raw_data_identity": object(),
        "snapshot": {"model_state_dict": {}, "model_state_sha256": "model"},
        "provenance": {"source_config": "source", "resolved_toml_sha256": "resolved"},
        "snapshot_entry": {"sha256": "snapshot"},
    }
    original_arange, original_empty, original_tensor = torch.arange, torch.empty, torch.tensor

    def cpu_allocation(factory: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect explicit evaluator CUDA allocations to CPU."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return factory(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_load_and_verify_producer", lambda config, path, index, digest: producer)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "MNISTLinear", FakeModel)
    monkeypatch.setattr(mnist, "_build_linear_geometry", lambda model, config: SimpleNamespace(total_coordinates=2))
    monkeypatch.setattr(mnist, "_heldout_active_set", lambda geometry: {"active_indices": [0], "sha256": "active"})
    monkeypatch.setattr(mnist, "_heldout_capacity_index_buffers", lambda *args, **kwargs: (
        original_tensor([0]), original_tensor(1), original_tensor([1]), original_tensor(1),
        original_tensor([0]), original_tensor([1]),
    ))
    def dataset(config: Any, *, vision_raw_data_identity: Any) -> object:
        assert config is producer["config"]
        assert vision_raw_data_identity is producer["vision_raw_data_identity"]
        return object()
    monkeypatch.setattr(mnist, "_mnist_train_dataset", dataset)
    monkeypatch.setattr(torch, "arange", lambda *args, **kwargs: cpu_allocation(original_arange, *args, **kwargs))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: cpu_allocation(original_empty, *args, **kwargs))
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: cpu_allocation(original_tensor, *args, **kwargs))

    def evaluate(work: list[float], holdout: list[float], predictions: list[float] | None) -> dict[str, Any]:
        """Evaluate supplied FP32 dormant values through the production metric loop."""
        gradients = iter([*work, *holdout])
        monkeypatch.setattr(mnist, "_heldout_full_gradient", lambda *args, **kwargs:
                            original_tensor([0.0, next(gradients)], dtype=torch.float32))
        estimator = None if predictions is None else FakeEstimator(predictions)
        monkeypatch.setattr(mnist, "_heldout_estimator", lambda config, dimension: estimator)
        config = SimpleNamespace(
            use_case=SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist"),
            experiment=SimpleNamespace(seed=0),
            diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(
                work_gradient_count=len(work), holdout_gradient_count=len(holdout), snapshot_epoch=1,
                estimator="zero" if estimator is None else "lowrank_diagonal",
                active_ratio=0.5, rank=16, ridge=1e-6, history_length=256,
            )),
        )
        result = mnist.evaluate_heldout_linear_mnist(config, str(snapshot_path), str(tmp_path / "index.json"), "a" * 64)
        if estimator is not None:
            assert estimator.query_steps == list(range(len(work), len(work) + len(holdout)))
        return result

    return evaluate


def test_extreme_finite_inputs_keep_sse_sst_and_pooled_r2_finite(evaluate_case: Any) -> None:
    """Use opposite finite FP32 operands whose difference needs FP64 range."""
    maximum = float(torch.finfo(torch.float32).max)
    work = [float(2**120), 0.0]
    truth = [-maximum, -maximum]
    predictions = [float(2**120), float(2**120)]
    result = evaluate_case(work, truth, predictions)
    expected_sse = (predictions[0] - truth[0]) ** 2
    expected_sst = ((work[0] + work[1]) / 2.0 - truth[0]) ** 2
    assert math.isfinite(expected_sse) and math.isfinite(expected_sst)
    for row in result["truth_rows"]:
        assert row["sse"] == pytest.approx(expected_sse, rel=1e-14)
        assert row["sst"] == pytest.approx(expected_sst, rel=1e-14)
    summary = result["summary"]
    assert summary["conditional_mse"] == pytest.approx(expected_sse, rel=1e-14)
    assert summary["mean_fill_mse"] == pytest.approx(expected_sst, rel=1e-14)
    assert summary["r2_applicability"] == "applicable"
    assert summary["r2_hold"] == pytest.approx(1.0 - expected_sse / expected_sst, rel=1e-12)


def test_ordinary_multidraw_metrics_use_pooled_sse_and_sst(evaluate_case: Any) -> None:
    """Check each error family and pooled R² against independent scalar arithmetic."""
    work = [1.0, 3.0]
    truth = [1.0, 5.0]
    predictions = [0.0, 4.0]
    result = evaluate_case(work, truth, predictions)
    mean = sum(work) / len(work)
    errors = [prediction - value for prediction, value in zip(predictions, truth)]
    mean_errors = [mean - value for value in truth]
    zero_errors = [-value for value in truth]
    sses = [error * error for error in errors]
    ssts = [error * error for error in mean_errors]
    assert [row["sse"] for row in result["truth_rows"]] == sses
    assert [row["sst"] for row in result["truth_rows"]] == ssts
    summary = result["summary"]
    for prefix, values in (("conditional", errors), ("zero_fill", zero_errors), ("mean_fill", mean_errors)):
        assert summary[f"{prefix}_mse"] == pytest.approx(sum(value * value for value in values) / 2)
        assert summary[f"{prefix}_mae"] == pytest.approx(sum(abs(value) for value in values) / 2)
        assert summary[f"{prefix}_bias"] == pytest.approx(sum(values) / 2)
    expected = 1.0 - sum(sses) / sum(ssts)
    assert summary["r2_hold"] == pytest.approx(expected)
    assert summary["r2_hold"] != pytest.approx(sum(1.0 - a / b for a, b in zip(sses, ssts)) / 2)


def test_zero_estimator_scores_without_prediction_values(evaluate_case: Any) -> None:
    """Zero uses the real zero path and reports the zero-fill error."""
    result = evaluate_case([1.0, 3.0], [1.0, 5.0], None)
    assert result["summary"]["conditional_mse"] == 13.0
    assert result["summary"]["conditional_mse"] == result["summary"]["zero_fill_mse"]


@pytest.mark.parametrize("sst", [float("nan"), float("inf"), float("-inf"), 1e-12, 0.0])
def test_degenerate_sst_keeps_other_finite_metrics(sst: float) -> None:
    """Return unavailable R² without changing independently finite errors."""
    result = mnist._heldout_error_summary(
        dormant_value_count=2, sse_total=8.0, abs_total=4.0, bias_total=-2.0,
        zero_sse_total=18.0, zero_abs_total=6.0, zero_bias_total=-6.0,
        mean_sse_total=2.0, mean_abs_total=2.0, mean_bias_total=0.0,
        sst_total=sst, variance_sum=0.0, variance_count=0,
    )
    assert result["r2_hold"] is None
    assert result["r2_applicability"] == "not_applicable"
    assert result["r2_reason"] == "degenerate_mean_fill_denominator"
    assert result["conditional_mse"] == 4.0
    assert result["zero_fill_mse"] == 9.0
    assert result["mean_fill_mse"] == 1.0


def test_empty_dormant_set_has_no_r2_or_error_metrics() -> None:
    """Report the empty-set reason even when the denominator is non-finite."""
    result = mnist._heldout_error_summary(
        dormant_value_count=0, sse_total=0.0, abs_total=0.0, bias_total=0.0,
        zero_sse_total=0.0, zero_abs_total=0.0, zero_bias_total=0.0,
        mean_sse_total=0.0, mean_abs_total=0.0, mean_bias_total=0.0,
        sst_total=float("nan"), variance_sum=0.0, variance_count=0,
    )
    assert result["r2_hold"] is None
    assert result["r2_applicability"] == "not_applicable"
    assert result["r2_reason"] == "empty_dormant_set"
    assert result["conditional_mse"] is None
