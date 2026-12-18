"""CPU report and snapshot boundaries with CUDA construction explicitly bypassed."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.estimators.temporal_fill import (
    CumulativeMeanEstimator,
    EMAEstimator,
    LastExactEstimator,
    MaxLookbackMeanEstimator,
)
from cat.step import CATStep
from experiments.config import load_and_validate_config
from experiments.metrics.evidence import runtime_checkpoint_evidence
from experiments.workloads import scientific_snapshot_writer


@pytest.fixture(params=[LastExactEstimator, CumulativeMeanEstimator, EMAEstimator, MaxLookbackMeanEstimator])
def estimator(request: pytest.FixtureRequest) -> object:
    """Build real estimator methods over CPU state without invoking the CUDA constructor."""

    value = object.__new__(request.param)
    value.dimension = 4
    value.options = SimpleNamespace(name=value.method_name)
    value.fatal_estimator_status = torch.tensor(0, dtype=torch.int32)
    if isinstance(value, LastExactEstimator):
        value.last_value = torch.arange(4, dtype=torch.float32)
        value.observed = torch.tensor([True, False, True, False])
    elif isinstance(value, CumulativeMeanEstimator):
        value.mean = torch.arange(4, dtype=torch.float32)
        value.count = torch.arange(4, dtype=torch.int64)
    elif isinstance(value, EMAEstimator):
        value.ema = torch.arange(4, dtype=torch.float32)
        value.observed = torch.tensor([True, False, True, False])
    else:
        value.history = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        value.running_sum = torch.arange(4, dtype=torch.float32)
        value.write_position = torch.arange(4, dtype=torch.int64)
        value.valid_count = torch.arange(4, dtype=torch.int64)
    return value


def test_report_and_snapshot_are_estimator_owned(estimator: object) -> None:
    """Keep identity and independent state copies without trajectory-wide claims."""

    snapshot = estimator.snapshot_state()
    for name, copied in snapshot["state"].items():
        source = getattr(estimator, name)
        torch.testing.assert_close(copied, source)
        assert copied.data_ptr() != source.data_ptr()
    expected = {"estimator_name": estimator.method_name, "dimension": 4}
    assert estimator.report() == expected
    assert snapshot["report"] == expected
    assert snapshot["format_version"] == "cat_temporal_fill_state_v1"


def test_cat_step_report_uses_estimator_facts(estimator: object) -> None:
    """The real CAT report keeps its fixed keys and the estimator's own facts."""

    step = object.__new__(CATStep)
    step._estimator = estimator
    step._selector = None
    step._first_failed_step_device = torch.tensor(-1)
    step._completed_step_device = torch.tensor(0)
    step._host_failed_step = -1
    report = step.report()
    assert set(report) == {"completed_global_step", "first_failed_step", "runtime_error", "estimator_error",
                           "estimator", "selection", "operations"}
    assert report["estimator"] == {"estimator_name": estimator.method_name, "dimension": 4}


def test_real_snapshot_writer_serialises_estimator_state(tmp_path: Path, estimator: object) -> None:
    """Write and load real scientific snapshots using an explicitly CPU state fixture."""

    config = load_and_validate_config("configs/test-suite/linear_mnist/reference_condition/experiment.toml")
    model = torch.nn.Linear(2, 2)
    runtime = SimpleNamespace(estimator=estimator)
    writer = scientific_snapshot_writer(config=config, model=model, runtime_getter=lambda: runtime,
                                         planned_optimizer_steps=2)
    entry = writer(result_dir=tmp_path, global_step=1, epoch="epoch_1", resolved_toml_sha256="a" * 64,
                   cumulative_training_wall_time_seconds=0.0)
    payload = torch.load(tmp_path / entry["path"], map_location="cpu", weights_only=True)
    state = payload["estimator_state"]
    assert state["report"] == {"estimator_name": estimator.method_name, "dimension": 4}
    for name, saved in state["state"].items():
        torch.testing.assert_close(saved, getattr(estimator, name))


def test_estimator_only_runtime_does_not_supply_firewall_evidence(estimator: object) -> None:
    """Estimator facts alone do not supply trajectory-wide firewall evidence."""

    evidence = runtime_checkpoint_evidence(SimpleNamespace(estimator=estimator),
                                           completed_global_step=1, checkpoint_id="epoch_1")
    assert "temporal_fill_report" not in evidence
