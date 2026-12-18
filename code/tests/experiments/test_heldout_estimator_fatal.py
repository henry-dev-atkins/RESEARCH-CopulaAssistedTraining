"""Check held-out estimator failure boundaries without CUDA execution."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.workloads import mnist


class FakeModel:
    """Provide the frozen-model setup surface without allocating a device model."""

    def cuda(self) -> "FakeModel":
        """Return the same fake model without touching CUDA."""
        return self

    def load_state_dict(self, state: Any) -> None:
        """Accept the fake snapshot state."""
        assert state == {}

    def eval(self) -> None:
        """Accept the evaluation-mode transition."""


class FakeEstimate:
    """Record reads of a finite dormant prediction."""

    def __init__(self) -> None:
        """Create a CPU prediction and its read counter."""
        self.value_reads = 0
        self.conditional_variance_diag = None

    @property
    def values(self) -> torch.Tensor:
        """Return the fake dormant prediction and record its consumption."""
        self.value_reads += 1
        return torch.tensor([1.0], dtype=torch.float32)


class FakeEstimator:
    """Expose finite CPU latch and operation surfaces used by the evaluator."""

    def __init__(self, kind: str, phase: str = "", latch: str = "", code: int = 0,
                 error: BaseException | None = None) -> None:
        """Configure a first-operation failure or a clean estimator."""
        self.fatal_estimator_status = torch.tensor(0, dtype=torch.int32)
        if kind == "lowrank_diagonal":
            self.fatal_selector_status = torch.tensor(0, dtype=torch.int32)
        self.phase = phase
        self.latch = latch
        self.code = code
        self.error = error
        self.observations: list[int] = []
        self.queries: list[int] = []
        self.estimates: list[FakeEstimate] = []

    def observe(self, indices: Any, count: Any, values: Any, *, step: int) -> None:
        """Record an observation and optionally fail its first invocation."""
        self.observations.append(step)
        if self.phase == "fit" and len(self.observations) == 1:
            if self.error is not None:
                raise self.error
            getattr(self, self.latch).fill_(self.code)

    def estimate(self, active: Any, active_count: Any, dormant: Any, dormant_count: Any,
                 values: Any, *, step: int) -> FakeEstimate:
        """Record a query and optionally fail its first invocation."""
        self.queries.append(step)
        if self.phase == "query" and len(self.queries) == 1:
            if self.error is not None:
                raise self.error
            getattr(self, self.latch).fill_(self.code)
        result = FakeEstimate()
        self.estimates.append(result)
        return result

    def report(self) -> dict[str, int]:
        """Return the public estimator status as a host value."""
        return {"fatal_estimator_status": int(self.fatal_estimator_status.item())}


@pytest.fixture
def heldout_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build an evaluator call with finite CPU inputs and patched device boundaries."""
    snapshot_path = tmp_path / "snapshot.pt"
    snapshot_path.write_bytes(b"snapshot")
    producer_config = SimpleNamespace(data=SimpleNamespace(batch_size=2))
    producer = {
        "config": producer_config,
        "vision_raw_data_identity": object(),
        "snapshot": {"model_state_dict": {}, "model_state_sha256": "model"},
        "provenance": {"source_config": "source", "resolved_toml_sha256": "resolved"},
        "snapshot_entry": {"sha256": "snapshot"},
    }
    active = {"active_indices": [0], "sha256": "active"}
    original_arange, original_empty, original_tensor = torch.arange, torch.empty, torch.tensor

    def cpu_allocation(factory: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Redirect the evaluator's explicit CUDA allocations to CPU."""
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return factory(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_load_and_verify_producer", lambda config, path, index, digest: producer)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "MNISTLinear", FakeModel)
    monkeypatch.setattr(mnist, "_build_linear_geometry", lambda model, config: SimpleNamespace(total_coordinates=2))
    monkeypatch.setattr(mnist, "_heldout_active_set", lambda geometry: active)
    monkeypatch.setattr(mnist, "_heldout_capacity_index_buffers", lambda *args, **kwargs: (
        original_tensor([0]), original_tensor(1), original_tensor([1]), original_tensor(1),
        original_tensor([0]), original_tensor([1]),
    ))
    def dataset(config: Any, *, vision_raw_data_identity: Any) -> object:
        assert config is producer_config
        assert vision_raw_data_identity is producer["vision_raw_data_identity"]
        return object()
    monkeypatch.setattr(mnist, "_mnist_train_dataset", dataset)
    monkeypatch.setattr(mnist, "_heldout_full_gradient", lambda *args, **kwargs: original_tensor([1.0, 2.0]))
    monkeypatch.setattr(torch, "arange", lambda *args, **kwargs: cpu_allocation(original_arange, *args, **kwargs))
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: cpu_allocation(original_empty, *args, **kwargs))
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: cpu_allocation(original_tensor, *args, **kwargs))

    def evaluate(kind: str, estimator: FakeEstimator | None) -> dict[str, Any]:
        """Run two work and two holdout draws through the real evaluator."""
        config = SimpleNamespace(
            use_case=SimpleNamespace(name="heldout_linear_mnist", protocol_id="heldout_linear_mnist"),
            experiment=SimpleNamespace(seed=0),
            diagnostic=SimpleNamespace(heldout_gradient=SimpleNamespace(
                work_gradient_count=2, holdout_gradient_count=2, snapshot_epoch=1,
                estimator=kind, active_ratio=0.5, rank=16, ridge=1e-6, history_length=256,
            )),
        )
        monkeypatch.setattr(mnist, "_heldout_estimator", lambda config, dimension: estimator)
        return mnist.evaluate_heldout_linear_mnist(config, str(snapshot_path), str(tmp_path / "index.json"), "a" * 64)

    return evaluate


@pytest.mark.parametrize("kind", ["lowrank_diagonal", "history_svd_ridge"])
@pytest.mark.parametrize("phase", ["fit", "query"])
def test_heldout_estimator_fatal_stops_before_later_work(
        heldout_case: Any, kind: str, phase: str,
        ) -> None:
    """Reject an estimator latch at the failed fit or query boundary."""
    estimator = FakeEstimator(kind, phase, "fatal_estimator_status", 37)
    with pytest.raises(RuntimeError) as caught:
        heldout_case(kind, estimator)
    message = str(caught.value)
    assert phase in message
    assert "fatal_estimator_status" in message
    assert "37" in message
    assert ("0" if phase == "fit" else "2") in message
    assert estimator.observations == ([0] if phase == "fit" else [0, 1])
    assert estimator.queries == ([] if phase == "fit" else [2])
    assert all(result.value_reads == 0 for result in estimator.estimates)


@pytest.mark.parametrize("phase", ["fit", "query"])
def test_heldout_lowrank_selector_fatal_stops_before_later_work(heldout_case: Any, phase: str) -> None:
    """Reject the separate LowRank selector latch before consuming output."""
    estimator = FakeEstimator("lowrank_diagonal", phase, "fatal_selector_status", 8)
    with pytest.raises(RuntimeError) as caught:
        heldout_case("lowrank_diagonal", estimator)
    message = str(caught.value)
    assert phase in message
    assert "fatal_selector_status" in message
    assert "8" in message
    assert ("0" if phase == "fit" else "2") in message
    assert estimator.observations == ([0] if phase == "fit" else [0, 1])
    assert estimator.queries == ([] if phase == "fit" else [2])
    assert all(result.value_reads == 0 for result in estimator.estimates)


@pytest.mark.parametrize("kind", ["zero", "lowrank_diagonal", "history_svd_ridge"])
def test_heldout_clean_estimators_complete(heldout_case: Any, kind: str) -> None:
    """Clean learned estimators and Zero retain the expected draws and metrics."""
    estimator = None if kind == "zero" else FakeEstimator(kind)
    result = heldout_case(kind, estimator)
    assert result["summary"]["work_gradient_count"] == 2
    assert result["summary"]["diagnostic_fit_observation_count"] == (0 if estimator is None else 2)
    assert result["summary"]["holdout_gradient_count"] == 2
    assert result["summary"]["conditional_mse"] == (4.0 if estimator is None else 1.0)
    assert len(result["truth_rows"]) == 2
    assert result["draw_plan"]["rows"] == [
        {"stream_id": 0, "draw_id": 0}, {"stream_id": 0, "draw_id": 1},
        {"stream_id": 1, "draw_id": 2}, {"stream_id": 1, "draw_id": 3},
    ]
    if estimator is not None:
        assert estimator.observations == [0, 1]
        assert estimator.queries == [2, 3]


@pytest.mark.parametrize("kind", ["lowrank_diagonal", "history_svd_ridge"])
@pytest.mark.parametrize("phase", ["fit", "query"])
def test_heldout_estimator_synchronous_exception_is_preserved(
        heldout_case: Any, kind: str, phase: str,
        ) -> None:
    """Propagate the original estimator exception without replacing it."""
    error = RuntimeError("original estimator error")
    estimator = FakeEstimator(kind, phase, error=error)
    with pytest.raises(RuntimeError) as caught:
        heldout_case(kind, estimator)
    assert caught.value is error
    assert estimator.observations == ([0] if phase == "fit" else [0, 1])
    assert estimator.queries == ([] if phase == "fit" else [2])
