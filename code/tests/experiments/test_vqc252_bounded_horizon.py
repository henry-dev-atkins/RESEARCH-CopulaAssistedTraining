"""Check the bounded VQC252 condition and its CPU batch horizon."""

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
    """Load the bounded VQC252 configuration."""

    return load_and_validate_config(
        Path("configs/test-suite/quantum_vqc/reference_condition/experiment.toml")
    )


def test_c545_scientific_settings() -> None:
    """Check all declared scientific and non-horizon settings against literals."""

    config = _config()
    assert config.raw["CAT"] == {
        "active_count": 26, "closure": "gradient", "compute_level": "dense",
        "enabled": True, "warmup_steps": 10,
        "distribution": {"name": "gaussian_mvn"},
        "estimator": {
            "name": "lowrank_diagonal",
            "lowrank": {
                "eig_abs_tol": 1e-12, "eig_tol": 0.0001, "projection_ridge": 1e-6,
                "r_max": 16, "reference_atol": 1e-6, "reference_rtol": 1e-5,
                "residual_abs_tol": 1e-12, "residual_rel_tol": 0.001, "symmetry_atol": 1e-10,
            },
            "psd": {
                "cond_var_abs_tol": 1e-10, "cond_var_rel_tol": 1e-6,
                "condition_fail": 1e12, "condition_warn": 1e8, "d_max": 1e6,
                "d_min": 1e-8, "jitter_initial": 1e-6, "jitter_max": 0.01,
                "jitter_multiplier": 10.0, "on_failure": "rescue",
                "project_small_matrices": True, "solve_clamp_fraction_fail": 0.5,
                "solve_clamp_fraction_warn": 0.05,
            },
        },
        "selector": {"name": "random_sparse_architectural", "unit": "quantum_parameter"},
    }
    assert config.raw["data"] == {
        "batch_size": 32, "dataset": "TwoMoonsVQC252", "eval_batch_size": 32,
        "num_workers": 0, "pin_memory": False, "prepared_manifest": "data/manifest.json",
        "root": "data", "subset": {
            "train_examples": 8, "val_examples": 8, "selection": "first_after_seeded_shuffle",
        },
    }
    assert config.raw["experiment"] == {
        "device": "cuda", "seed": 0, "name": "test-suite_current_quantum_vqc_reference_condition",
    }
    assert config.raw["model"] == {
        "activation": "quantum_circuit", "bias": False, "hidden_dims": (),
        "input_dim": 2, "name": "vqc_252", "output_dim": 1,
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
        "loss": "sampled_binary_cross_entropy", "validation_max_batches": 2,
        "precision": {"policy": "fp32"},
    }
    assert config.raw["use_case"] == {"name": "quantum_vqc", "protocol_id": "twomoons_vqc252"}


def _assert_horizon(config: Any) -> None:
    """Check the generated data and eleven-batch runner horizon for this config."""

    split = _build_twomoons_split(root_seed=config.experiment.seed)
    indices = subset_indices(
        config.data, "train_examples", 800, root_seed=config.experiment.seed,
        domain="twomoons_vqc252_train",
    )
    assert len(indices) == 8
    loader = _VQCEpochLoader(
        inputs=split.train_inputs[list(indices)], targets=split.train_targets[list(indices)],
        batch_size=config.data.batch_size, root_seed=config.experiment.seed,
        epochs=config.training.epochs,
    )
    assert len(loader) == 1
    assert _planned_vqc252_optimizer_steps(config, steps_per_epoch=len(loader)) == 11
    assert planned_steps(config, loader) == 11
    assert [len(batch.example_draw_ids) for batch in _training_batches(loader, config)] == [8] * 11


def test_c545_positive_horizon_fixture() -> None:
    """Check the proposed step cap with an in-memory config fixture."""

    config = _config()
    _assert_horizon(replace(config, training=replace(config.training, max_steps=11)))


def test_c545_step_limit() -> None:
    """Require the actual config to permit the first post-warmup step."""

    assert _config().training.max_steps == 11


def test_c545_real_config_horizon() -> None:
    """Check the batch horizon using the actual resolved configuration."""

    _assert_horizon(_config())
