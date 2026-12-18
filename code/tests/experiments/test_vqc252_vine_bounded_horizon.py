"""Check the bounded VQC vine condition and its CPU batch horizon."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from experiments.config import load_and_validate_config
from experiments.runner import _training_batches
from experiments.workloads._reference import planned_steps
from experiments.workloads._subset import subset_indices
from experiments.workloads.quantum import (
    _build_twomoons_split,
    _planned_vqc252_optimizer_steps,
    _VQCEpochLoader,
)


def _config() -> Any:
    """Load the bounded VQC vine configuration."""

    return load_and_validate_config(
        Path("configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml")
    )


def test_c540_scientific_settings() -> None:
    """Check the fixed scientific and non-horizon settings against literals."""

    config = _config()
    assert config.raw["CAT"] == {
        "active_count": 26, "closure": "gradient", "compute_level": "dense",
        "enabled": True, "warmup_steps": 256,
        "distribution": {
            "name": "vine_copula",
            "vine_copula": {
                "conditional_samples": 64,
                "families": ("independence", "gaussian", "student_t"),
                "student_pair_df": 5, "truncation_depth": 2, "uniform_clip": 1e-6,
            },
        },
        "estimator": {
            "name": "vine_copula",
            "vine_copula": {
                "family_refit_interval_steps": 0, "history_window": 256,
                "minimum_edge_support": 16, "parameter_refit_interval_steps": 1,
            },
        },
        "selector": {"name": "random_sparse_architectural", "unit": "vqc_vine_window"},
    }
    data = dict(config.raw["data"])
    subset = dict(data.pop("subset"))
    subset.pop("train_examples")
    assert data == {
        "batch_size": 32, "dataset": "TwoMoonsVQC252", "eval_batch_size": 32,
        "num_workers": 0, "pin_memory": False, "prepared_manifest": "data/manifest.json",
        "root": "data",
    }
    assert subset == {"val_examples": 1, "selection": "first_after_seeded_shuffle"}
    assert config.raw["experiment"] == {
        "device": "cuda", "seed": 0,
        "name": "test-suite_current_non_gaussian_quantum_vqc_vine_252_reference_condition",
    }
    assert config.raw["model"] == {
        "activation": "quantum_circuit", "bias": False, "hidden_dims": (),
        "input_dim": 2, "name": "vqc_252", "output_dim": 2,
    }
    assert config.raw["optimizer"] == {
        "grad_clip_norm": 0.0, "learning_rate": 0.01, "rule": "sgd", "weight_decay": 0.0,
        "grad_clip_scope": "none", "weight_decay_mode": "none", "weight_decay_scope": "none",
        "lr_schedule": {"kind": "constant"},
    }
    assert config.raw["quantum"] == {
        "backend": "vqc252_statevector_shots", "shots_per_expectation": 1000,
        "parameter_shift": True,
    }
    training = dict(config.raw["training"])
    training.pop("max_steps")
    assert training == {
        "allow_tf32": False, "deterministic_algorithms": False, "epochs": 100,
        "loss": "sampled_binary_cross_entropy",
        "validation_max_batches": 1, "precision": {"policy": "fp32"},
    }
    assert config.raw["use_case"] == {
        "name": "quantum_vqc_vine_252", "protocol_id": "quantum_vqc_vine_252",
    }


def _assert_horizon(config: Any) -> None:
    """Check the generated data and 257-batch runner horizon for this config."""

    split = _build_twomoons_split(root_seed=config.experiment.seed)
    indices = subset_indices(
        config.data, "train_examples", 800, root_seed=config.experiment.seed,
        domain="twomoons_vqc252_train",
    )
    assert len(indices) == 65
    loader = _VQCEpochLoader(
        inputs=split.train_inputs[list(indices)], targets=split.train_targets[list(indices)],
        batch_size=config.data.batch_size, root_seed=config.experiment.seed,
        epochs=config.training.epochs,
    )
    assert len(loader) == 3
    assert _planned_vqc252_optimizer_steps(config, steps_per_epoch=len(loader)) == 257
    assert planned_steps(config, loader) == 257
    sizes = [len(batch.example_draw_ids) for batch in _training_batches(loader, config)]
    assert sizes == [32, 32, 1] * 85 + [32, 32]


def test_c540_positive_horizon_fixture() -> None:
    """Prove the proposed scale values with an in-memory config fixture."""

    config = _config()
    config = replace(
        config,
        data=replace(config.data, subset=replace(config.data.subset, train_examples=65)),
        training=replace(config.training, max_steps=257),
    )
    _assert_horizon(config)


def test_c540_training_subset() -> None:
    """Require the actual config to provide enough batches per epoch."""

    assert _config().data.subset.train_examples == 65


def test_c540_step_limit() -> None:
    """Require the actual config to permit the first post-warmup step."""

    assert _config().training.max_steps == 257


def test_c540_real_config_horizon() -> None:
    """Check the batch horizon using the actual resolved configuration."""

    _assert_horizon(_config())
