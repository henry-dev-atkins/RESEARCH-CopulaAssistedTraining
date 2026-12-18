"""CPU checks for WikiText epoch, schedule and snapshot horizons."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.flops import learning_rate_schedule_flops
from cat.optimisers.schedule import resolve_learning_rate
from experiments.config import load_and_validate_config
from experiments.runner import _training_batches
from experiments.training import _planned_optimizer_steps
from experiments.workloads import scientific_snapshot_writer, wikitext2
from experiments.workloads._reference import optimizer_options, planned_steps


@pytest.fixture
def tiny_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real DataLoader behaviour while isolating prepared-data inputs."""
    monkeypatch.setattr(wikitext2, "_verify_prepared_wikitext", lambda *args: None)
    monkeypatch.setattr(wikitext2, "_EXPECTED_ROWS", {name: 65 for name in ("train", "validation", "test")})
    monkeypatch.setattr(wikitext2, "_read_rows", lambda path: [str(i) for i in range(65)])
    monkeypatch.setattr(wikitext2, "build_wikitext_vocabulary", lambda rows: ("<unk>",))
    monkeypatch.setattr(wikitext2, "subset_indices", lambda data, field, count, **kwargs: range(count))
    monkeypatch.setattr(
        wikitext2, "build_nonoverlapping_windows",
        lambda rows, vocabulary: tuple(((int(row),) * 128, (int(row),) * 128) for row in rows),
    )


@pytest.mark.parametrize("protocol", ("transformer_wikitext2", "moe_wikitext2"))
@pytest.mark.parametrize("suite", ("paper-suite", "test-suite"))
def test_horizon_schedule_and_snapshot(
    protocol: str, suite: str, tiny_data: None, tmp_path: Path,
) -> None:
    """The same factual horizon reaches every schedule consumer."""
    relative = "baseline_torch/seed0" if suite == "paper-suite" else "baseline_torch"
    config = load_and_validate_config(f"configs/{suite}/{protocol}/{relative}/experiment.toml")
    config = replace(config, data=replace(config.data, num_workers=0, pin_memory=False))
    loader, _ = wikitext2.build_wikitext2_data(config)
    assert len(loader) == len(list(iter(loader))) == 3
    config = replace(config, training=replace(config.training, steps_per_epoch=3))
    expected = 300 if suite == "paper-suite" else 201
    assert expected <= config.training.epochs * len(loader)
    workload = SimpleNamespace(train_loader=loader, metadata={"planned_optimizer_steps": expected})
    assert planned_steps(config, loader) == expected
    assert _planned_optimizer_steps(config, workload) == expected
    assert _planned_optimizer_steps(None, workload) == expected
    assert len(list(_training_batches(loader, config))) == expected
    assert wikitext2._wikitext_planned_optimizer_steps(config) == expected
    schedule = wikitext2._wikitext_checkpoint_schedule(config, steps_per_epoch=3, planned_step_count=expected)
    assert schedule[3] == "epoch_1"
    assert schedule[expected] == ("epoch_100" if suite == "paper-suite" else "epoch_67")
    options = optimizer_options(config)
    assert options.lr_schedule.warmup_optimizer_steps == 15
    rate = lambda step: resolve_learning_rate(options, completed_optimizer_steps=step, planned_optimizer_steps=expected)
    assert rate(0) == pytest.approx(config.optimizer.learning_rate * 0.001)
    assert rate(14) == pytest.approx(config.optimizer.learning_rate)
    assert rate(15) == pytest.approx(config.optimizer.learning_rate)
    assert rate(expected - 1) == pytest.approx(config.optimizer.lr_schedule.min_learning_rate)
    assert learning_rate_schedule_flops(options, completed_optimizer_steps=14, planned_optimizer_steps=expected) == 2
    assert learning_rate_schedule_flops(options, completed_optimizer_steps=15, planned_optimizer_steps=expected) == 5
    writer = scientific_snapshot_writer(config=config, model=torch.nn.Linear(1, 1), planned_optimizer_steps=expected)
    entry = writer(result_dir=tmp_path, global_step=expected, epoch=schedule[expected],
                   resolved_toml_sha256="a" * 64, cumulative_training_wall_time_seconds=0.0)
    assert entry["learning_rate_current"] == pytest.approx(rate(expected - 1))
    assert entry["learning_rate_next"] is None
    snapshot = torch.load(tmp_path / entry["path"], map_location="cpu", weights_only=False)
    assert snapshot["schedule_metadata"]["learning_rate_current"] == pytest.approx(rate(expected - 1))
    assert snapshot["schedule_metadata"]["learning_rate_next"] is None


def test_epoch_reseeding_is_reproducible_and_retains_short_batch(tiny_data: None) -> None:
    """Each iteration is one independently seeded, repeatable epoch."""
    config = load_and_validate_config("configs/test-suite/transformer_wikitext2/baseline_torch/experiment.toml")
    config = replace(config, data=replace(config.data, num_workers=0, pin_memory=False))
    first, _ = wikitext2.build_wikitext2_data(config)
    second, _ = wikitext2.build_wikitext2_data(config)
    epochs = [[batch[0][:, 0].tolist() for batch in loader] for loader in (first, first, second, second)]
    assert epochs[0] == epochs[2] and epochs[1] == epochs[3]
    assert epochs[0] != epochs[1]
    assert [len(batch) for batch in epochs[0]] == [32, 32, 1]
    assert sorted(sum(epochs[0], [])) == list(range(65))


def test_no_config_horizon_prefers_explicit_count() -> None:
    """A workload's total takes precedence over one epoch of batches."""
    workload = SimpleNamespace(train_loader=range(2), planned_steps=9,
                               metadata={"planned_optimizer_steps": 8})
    assert _planned_optimizer_steps(None, workload) == 9
    del workload.planned_steps
    assert _planned_optimizer_steps(None, workload) == 8
    workload.metadata = {}
    assert _planned_optimizer_steps(None, workload) == 2
    workload.train_loader = iter(range(2))
    workload.metadata = {"planned_optimizer_steps": 8}
    assert _planned_optimizer_steps(None, workload) == 8


@pytest.mark.parametrize("bad", (0, -1, True, 1.5, "2"))
def test_no_config_rejects_invalid_explicit_horizon(bad: object) -> None:
    """An invalid declared count cannot fall back to a loader length."""
    workload = SimpleNamespace(train_loader=range(2), metadata={"planned_optimizer_steps": bad})
    with pytest.raises(ValueError, match="planned"):
        _planned_optimizer_steps(None, workload)
