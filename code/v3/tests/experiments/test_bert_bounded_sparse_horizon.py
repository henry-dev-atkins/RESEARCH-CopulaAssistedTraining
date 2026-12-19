"""Check the bounded BERT references reach their first sparse update."""

from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from experiments.config import load_and_validate_config
from experiments.runner import _training_batches
from experiments.workloads.glue import _glue_checkpoint_schedule
from experiments.workloads._reference import planned_steps


@pytest.mark.parametrize("family", ("bert_glue_full", "bert_glue_houlsby_peft"))
def test_bert_reference_reaches_first_sparse_update(family: str) -> None:
    """Both SST-2 references retain their scientific settings and have 201 batches."""

    path = Path(f"configs/test-suite/{family}/reference_condition/experiment.toml")
    config = load_and_validate_config(path)
    assert config.data.subset.train_examples == 1537
    assert config.data.batch_size == 8
    assert config.data.eval_batch_size == 8
    assert config.training.epochs == 25
    assert config.training.max_steps == 201
    assert config.cat.warmup_steps == 200
    assert config.cat.active_ratio == 0.1
    assert config.cat.compute_level == "tensor"
    assert config.cat.closure == "gradient"
    assert config.protocol.values["task"] == "sst2"
    assert config.optimizer.lr_schedule.kind == "linear_warmup_fraction_linear_decay"

    loader = DataLoader(range(config.data.subset.train_examples), batch_size=config.data.batch_size)
    assert len(loader) == 193
    assert planned_steps(config, loader) == 201
    assert sum(1 for _ in _training_batches(loader, config)) == 201
    schedule = _glue_checkpoint_schedule(config, steps_per_epoch=len(loader), planned_step_count=201)
    assert schedule[193] == "epoch_1"
    assert schedule[201] == "epoch_2"
    assert len(schedule) == 2
