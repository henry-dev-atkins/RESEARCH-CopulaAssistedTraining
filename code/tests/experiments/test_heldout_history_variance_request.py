"""Check held-out variance requests and pooled calibration without CUDA."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.workloads import mnist


def _config(kind: str) -> SimpleNamespace:
    """Return a small held-out configuration for the requested estimator."""

    return SimpleNamespace(
        use_case=SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist"),
        experiment=SimpleNamespace(seed=0),
        diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(
            estimator=kind, rank=16, ridge=1e-6, history_length=256,
            work_gradient_count=2, holdout_gradient_count=2, snapshot_epoch=1, active_ratio=0.5,
        )),
    )


class _FakeEstimator:
    """Return finite CPU predictions and requested conditional variances."""

    def __init__(self, requested: bool, kind: str) -> None:
        """Store the request and clear fake estimator status latches."""

        self.requested = requested
        self.variances = [2.0, 3.0]
        self.fatal_estimator_status = torch.tensor(0, dtype=torch.int32)
        if kind == "lowrank_diagonal":
            self.fatal_selector_status = torch.tensor(0, dtype=torch.int32)
        self.query_steps: list[int] = []

    def observe(self, indices: Any, count: Any, values: Any, *, step: int) -> None:
        """Accept a work observation without changing it."""

    def estimate(self, active: Any, active_count: Any, dormant: Any, dormant_count: Any,
                 values: Any, *, step: int) -> SimpleNamespace:
        """Return one prediction and its variance for each holdout draw."""

        ordinal = len(self.query_steps)
        self.query_steps.append(step)
        variance = torch.tensor([self.variances[ordinal], 999.0]) if self.requested else None
        return SimpleNamespace(values=torch.tensor([1.0, 3.0][ordinal:ordinal + 1]),
                               conditional_variance_diag=variance)

    def report(self) -> dict[str, int]:
        """Return the fake estimator's clear status."""

        return {"fatal_estimator_status": 0}


class _FakeModel:
    """Expose model setup without creating CUDA state."""

    def cuda(self) -> "_FakeModel":
        """Return the fake model without allocating on CUDA."""

        return self

    def load_state_dict(self, state: Any) -> None:
        """Accept the empty fake snapshot state."""

        assert state == {}

    def eval(self) -> None:
        """Accept the evaluation-mode transition."""


@pytest.mark.parametrize("kind", ["history_svd_ridge", "lowrank_diagonal"])
def test_heldout_learned_estimator_requests_conditional_variance(
        monkeypatch: pytest.MonkeyPatch, kind: str,
        ) -> None:
    """Request the defined conditional variance for each learned estimator."""

    calls: list[dict[str, Any]] = []

    def build(options: Any, **kwargs: Any) -> _FakeEstimator:
        """Capture the real constructor request without using a device."""

        calls.append(kwargs)
        return _FakeEstimator(bool(kwargs["conditional_variance"]), kind)

    monkeypatch.setattr(mnist, "build_estimator", build)
    mnist._heldout_estimator(_config(kind), 2)
    assert len(calls) == 1
    assert calls[0]["conditional_variance"] is True
    assert calls[0]["unconditional_variance"] is (kind == "lowrank_diagonal")


def test_heldout_zero_does_not_construct_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Zero free of a learned estimator and a variance request."""

    def unexpected_build(*args: Any, **kwargs: Any) -> None:
        """Fail if the Zero path attempts estimator construction."""

        pytest.fail("Zero must not build an estimator")

    monkeypatch.setattr(mnist, "build_estimator", unexpected_build)
    assert mnist._heldout_estimator(_config("zero"), 2) is None


@pytest.mark.parametrize("kind", ["history_svd_ridge", "lowrank_diagonal"])
@pytest.mark.parametrize("variances", [[2.0, 3.0], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0]])
def test_heldout_pools_requested_conditional_variance(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, variances: list[float],
        ) -> None:
    """Pool squared errors and conditional variances over both held-out draws."""

    snapshot = tmp_path / "snapshot.pt"
    snapshot.write_bytes(b"snapshot")
    producer = {
        "config": SimpleNamespace(data=SimpleNamespace(batch_size=2)),
        "vision_raw_data_identity": object(),
        "snapshot": {"model_state_dict": {}, "model_state_sha256": "model"},
        "provenance": {"source_config": "source", "resolved_toml_sha256": "resolved"},
        "snapshot_entry": {"sha256": "snapshot"},
    }
    original_arange, original_empty, original_tensor = torch.arange, torch.empty, torch.tensor
    gradients = iter((0.0, 1.0, 2.0, 5.0))
    estimators: list[_FakeEstimator] = []

    def cpu_allocation(factory: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect explicit evaluator CUDA allocations to CPU."""

        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return factory(*args, **kwargs)

    def build(options: Any, **kwargs: Any) -> _FakeEstimator:
        """Create the CPU estimator using the actual variance request."""

        estimator = _FakeEstimator(bool(kwargs["conditional_variance"]), kind)
        estimator.variances = variances
        estimators.append(estimator)
        return estimator

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_load_and_verify_producer", lambda config, path, index, digest: producer)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "MNISTLinear", _FakeModel)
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
    monkeypatch.setattr(mnist, "_heldout_full_gradient", lambda *args, **kwargs:
                        original_tensor([0.0, next(gradients)], dtype=torch.float32))
    monkeypatch.setattr(mnist, "build_estimator", build)
    monkeypatch.setattr(torch, "arange", lambda *args, **kwargs: cpu_allocation(original_arange, *args, **kwargs))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: cpu_allocation(original_empty, *args, **kwargs))
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: cpu_allocation(original_tensor, *args, **kwargs))

    result = mnist.evaluate_heldout_linear_mnist(_config(kind), str(snapshot), str(tmp_path / "index.json"), "a" * 64)

    assert estimators[0].query_steps == [2, 3]
    assert [row["sse"] for row in result["truth_rows"]] == [1.0, 4.0]
    if variances == [2.0, 3.0]:
        assert result["summary"]["conditional_variance_calibration_ratio"] == pytest.approx(1.0)
    else:
        assert "conditional_variance_calibration_ratio" not in result["summary"]
    assert result["summary"]["conditional_mse"] == pytest.approx(2.5)
    if kind == "history_svd_ridge":
        assert result["summary"]["numeric_policy"]["history_svd_ridge"]["conditional_variance_semantics"] == "regularized_surrogate"


@pytest.mark.parametrize("variance_sum", [0.0, float("nan"), float("inf"), float("-inf")])
def test_heldout_summary_omits_invalid_variance_denominator(variance_sum: float) -> None:
    """Omit calibration for a nonempty sample with an invalid variance sum."""

    summary = mnist._heldout_error_summary(
        dormant_value_count=2, sse_total=5.0, abs_total=3.0, bias_total=1.0,
        zero_sse_total=8.0, zero_abs_total=4.0, zero_bias_total=-2.0,
        mean_sse_total=4.0, mean_abs_total=2.0, mean_bias_total=0.0,
        sst_total=4.0, variance_sum=variance_sum, variance_count=2,
    )
    assert "conditional_variance_calibration_ratio" not in summary
    assert summary["conditional_mse"] == 2.5
    assert summary["r2_hold"] == -0.25
