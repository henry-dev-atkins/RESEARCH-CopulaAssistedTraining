"""Verify the bounded VQC120 reference can reach its first sparse step."""

from dataclasses import replace
from pathlib import Path

from experiments.config import load_and_validate_config
from experiments.runner import _training_batches
from experiments.workloads._reference import planned_steps
from experiments.workloads._subset import subset_indices
from experiments.workloads.quantum import _VQC120EpochLoader
from experiments.workloads.quantum_vqc_120 import build_vqc120_split


def test_vqc120_reference_reaches_post_warmup_step() -> None:
    """Check scientific settings and the actual bounded CPU data-loader horizon."""

    bounded = load_and_validate_config(
        Path("configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml")
    )
    paper = load_and_validate_config(
        Path("configs/paper-suite/synthetic_binary_vqc120/")
        / "cat_ar0p1_lre_random_sparse_architectural_gradient_dense/seed0/experiment.toml"
    )
    assert bounded.experiment.seed == paper.experiment.seed == 0
    assert bounded.experiment.device == paper.experiment.device == "cuda"
    for field in ("cat", "model", "optimizer", "protocol", "quantum", "use_case"):
        assert getattr(bounded, field) == getattr(paper, field)
    for field in ("batch_size", "dataset", "eval_batch_size", "num_workers", "pin_memory", "prepared_manifest", "root"):
        assert getattr(bounded.data, field) == getattr(paper.data, field)
    assert bounded.data.subset.train_examples == 64
    assert bounded.data.subset.val_examples == 32
    assert bounded.data.subset.selection == "first_after_seeded_shuffle"
    assert paper.data.subset is None
    assert bounded.training.validation_max_batches == 1
    assert paper.training.validation_max_batches == 0
    assert bounded.training.epochs == paper.training.epochs == 100
    assert paper.training.max_steps == 0
    assert replace(bounded.training, max_steps=paper.training.max_steps,
                   validation_max_batches=paper.training.validation_max_batches) == paper.training
    assert bounded.cat.warmup_steps == 10
    assert bounded.cat.active_ratio == 0.1
    assert bounded.training.max_steps == 11

    split = build_vqc120_split(bounded.experiment.seed)
    indices = subset_indices(
        bounded.data, "train_examples", 800, root_seed=bounded.experiment.seed,
        domain="synthetic_binary_vqc120_train",
    )
    loader = _VQC120EpochLoader(
        inputs=split.train_inputs[list(indices)],
        targets=split.train_targets[list(indices)],
        source_ids=tuple(split.train_source_ids[index] for index in indices),
        batch_size=bounded.data.batch_size,
        root_seed=bounded.experiment.seed,
        epochs=bounded.training.epochs,
    )
    assert len(loader) == 2
    assert planned_steps(bounded, loader) == 11
    assert len(list(_training_batches(loader, bounded))) == 11
