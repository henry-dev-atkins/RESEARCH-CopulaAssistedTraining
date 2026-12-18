"""Host producer checks for vision accuracy at the completed boundary."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.training import run_training
from experiments.workloads import mnist
from tests.experiments.test_temporal_checkpoint_evaluation import _terminal_metadata
from tests.experiments.test_training_sections import _Workload, _recorder


@pytest.mark.parametrize("saved,live", [
    (0.0, 1.0), (1.0, 0.0), (-0.1, 0.5), (0.5, -0.1), (-0.1, 1.1),
])
def test_accuracy_at_same_prefix_preserves_independent_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: float, live: float,
) -> None:
    """Record saved and live quality independently at the same completed step."""

    source = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")
    original = load_and_validate_config(source)
    config = replace(original, training=replace(original.training, epochs=1, max_steps=2))
    (tmp_path / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    workload = _Workload(planned_steps=2)
    workload.model = torch.nn.Linear(1, 1, bias=False)
    workload.train_loader = range(2)
    workload.evaluation_loader = ()
    workload.evaluator = lambda: {"validation_accuracy": live, "validation_cross_entropy": 0.7}
    monkeypatch.setattr(mnist, "_evaluate", lambda *args: {
        "validation_accuracy": saved, "validation_cross_entropy": 0.6})
    mnist._with_mnist_checkpoints(config, workload, name_prefix="mnist_linear")
    recorder = _recorder(tmp_path, event_capacity=2, workload=workload, config=config)
    run_training(workload=workload, batches=[10, 20], recorder=recorder,
                 terminal_metadata=_terminal_metadata(), planned_steps=2,
                 snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    checkpoint = next(row for row in rows if row.get("row_type") == "checkpoint")
    terminal = json.loads((tmp_path / "summary.json").read_text())["final_quality"]
    assert checkpoint["completed_global_step"] == terminal["completed_global_step"] == 2
    assert checkpoint["checkpoint_validation_accuracy"] == (saved if 0 <= saved <= 1 else None)
    assert terminal["validation_accuracy"] == (live if 0 <= live <= 1 else None)
    assert checkpoint["checkpoint_validation_cross_entropy"] == 0.6
    assert terminal["validation_cross_entropy"] == 0.7
    summary = json.loads((tmp_path / "summary.json").read_text())
    quality = summary["checks"]["quality"]
    expected = {identity: value for identity, value in (("epoch_1", saved), ("terminal", live))
                if not 0 <= value <= 1}
    assert quality["state"] == ("error" if expected else "ok")
    assert {error["observed"]["checkpoint_id"]: error["observed"]["raw"]
            for error in quality["errors"]} == expected
    assert all(error["global_step"] == 1 for error in quality["errors"])
