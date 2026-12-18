"""Closed experiment-config inventory tests for SPEC v1.8."""

from __future__ import annotations

import inspect
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import pytest

from experiments.config import ALLOWED_CONDITIONS, ModelConfig, load_and_validate_config, load_toml, resolve_extends
from diagnostics.graph_scaling import load_graph_scaling_config
from cat.selectors.base import SelectorEngine

ACTIVE_ROOTS = ("paper-suite", "test-suite")
MEASUREMENT_SIBLINGS = frozenset(
    {"timing" + ".toml", "gpu_time" + ".toml", "flop_counting" + ".toml"}
)
OLD_SUBSET_KEYS = ("shortened_" + "train_rows", "shortened_" + "validation_rows")


def test_current_literal_inventory_counts_match_config_tree(repository_root: Path) -> None:
    """Keep the documented current inventory tied to the literal TOML tree."""

    expected = {
        "paper-suite": 1419,
        "test-suite": 76,
        "diagnostics": 470,
    }
    observed = {
        name: len(tuple((repository_root / "configs" / name).rglob("experiment.toml")))
        for name in expected
    }
    assert observed == expected
    assert sum(observed.values()) == 1965


def _paths(root: Path) -> list[Path]:
    """Return active experiment TOMLs from the three configured roots."""

    paths = []
    for name in ACTIVE_ROOTS:
        for path in (root / "configs" / name).rglob("experiment.toml"):
            if "diagnostic" not in resolve_extends(path, load_toml(path)):
                paths.append(path)
    return sorted(paths)


def test_current_paper_inventory_separates_diagnostics_from_historical_register(
    repository_root: Path,
) -> None:
    """Keep current executable paper leaves distinct from diagnostic leaves."""

    paper_root = repository_root / "configs" / "paper-suite"
    seed_zero = sorted(
        path
        for path in paper_root.rglob("experiment.toml")
        if path.parent.name == "seed0"
    )
    ordinary = [
        path for path in seed_zero
        if "diagnostic" not in resolve_extends(path, load_toml(path))
    ]
    diagnostics = [
        path for path in seed_zero
        if "diagnostic" in resolve_extends(path, load_toml(path))
    ]
    assert len(ordinary) == 455
    assert len(diagnostics) == 18



def test_cat_configs_do_not_embed_baseline_controls(repository_root: Path) -> None:
    """CAT TOMLs remain independent from sibling baseline conditions."""

    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        if "CAT" not in document or document["CAT"].get("enabled") is not True:
            continue
        assert "control" not in document, path
        assert not any(part.startswith("baseline_") for part in path.parts), path


def test_control_rows_keep_real_training_surface_without_cat_metadata(repository_root: Path) -> None:
    """Control rows retain their real workload tables and do not fake CAT fields."""

    checked = 0
    forbidden_cat_keys = {"active_ratio", "active_count", "warmup_steps", "selector", "estimator", "distribution"}
    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        control = document.get("control")
        if not isinstance(control, dict):
            continue
        checked += 1
        assert {"data", "model", "training", "optimizer", "use_case"} <= set(document), path
        cat = document.get("CAT")
        if isinstance(cat, dict):
            assert cat == {"enabled": False}, path
        assert not forbidden_cat_keys.intersection(control), path
    assert checked > 0


def test_heldout_producer_snapshot_fields_belong_to_training_config(repository_root: Path) -> None:
    path = repository_root / "configs/paper-suite/linear_mnist/heldout_producer/seed0/experiment.toml"
    document = resolve_extends(path, load_toml(path))
    training = document["training"]

    assert training["snapshot_role"] == "heldout_gradient_producer"
    assert training["snapshot_epochs"] == (1, 2, 5, 9, 10)
    assert "diagnostic" not in document


def test_legacy_embedding_diagnostic_inventory_is_archived(repository_root: Path) -> None:
    root = repository_root / "archive/configs/diagnostics/legacy_embedding_recommender"
    paths = tuple(root.rglob("experiment.toml"))

    assert not root.exists() or paths
    assert all(path.is_relative_to(root) for path in paths)
    assert all(path.parts[-3] in {"baseline_cpp", "baseline_torch", "cat_ar0p125", "cat_ar0p5"} for path in paths)


def test_kd_and_loss_sampling_optimizer_inventory_is_explicit(repository_root: Path) -> None:
    """Knowledge-distillation and sampler conditions keep their declared optimiser roles."""

    roots = (
        repository_root / "configs/paper-suite/cifar10_kd",
        repository_root / "configs/paper-suite/cifar10_loss_sampling",
    )
    paths = sorted(path for root in roots for path in root.rglob("experiment.toml"))
    assert paths
    resolved: dict[Path, dict[str, object]] = {}
    for path in paths:
        document = resolve_extends(path, load_toml(path))
        resolved[path] = document
        optimiser = str(document["optimizer"]["rule"])
        cat = document.get("CAT")
        enabled = isinstance(cat, dict) and cat.get("enabled") is True
        text = path.as_posix()
        if "zero" in text:
            assert optimiser == "adamw", path
        if "cat_all_active" in text or "dense_conditional_adam" in text:
            assert optimiser == "conditional_adam", path
        if enabled and "lre" in text and "ar0p1" in text and "lre_adamw" not in text:
            expected = "conditional_adam" if (
                "cifar10_loss_sampling" in path.parts or "cifar10_kd" in path.parts
            ) else "adamw"
            assert optimiser == expected, path
        if enabled and "ar0p1" in text and "zero" not in text and "lre" not in text:
            assert optimiser == "adamw", path
        if enabled:
            assert document["optimizer"]["weight_decay_mode"] == "none", path
            assert document["optimizer"]["weight_decay_scope"] == "none", path
        if "cifar10_kd" in path.parts and "kd_" in path.parts[-3]:
            assert document["optimizer"]["grad_clip_scope"] == "none", path

    for path, document in resolved.items():
        text = path.as_posix()
        if "ar0p1_lre_" not in text or "ar0p1_lre_adamw" in text:
            continue
        pair_path = text.replace("_lre_", "_zero_")
        pair = next((candidate for candidate in resolved if candidate.as_posix() == pair_path), None)
        assert pair is not None, path
        if "cifar10_loss_sampling" in path.parts:
            assert {
                key: value
                for key, value in document["optimizer"].items()
                if key != "rule"
            } == {
                key: value
                for key, value in resolved[pair]["optimizer"].items()
                if key != "rule"
            }, (path, pair)
        elif "cifar10_kd" in path.parts:
            assert {
                key: value
                for key, value in document["optimizer"].items()
                if key != "rule"
            } == {
                key: value
                for key, value in resolved[pair]["optimizer"].items()
                if key != "rule"
            }, (path, pair)
        else:
            assert document["optimizer"] == resolved[pair]["optimizer"], (path, pair)


def test_kd_workbook_conditions_cover_adamw_and_declared_cat_ratios(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/cifar10_kd"
    conditions = {path.parent.parent.name for path in root.glob("*/seed0/experiment.toml")}
    assert {"no_kd_baseline_torch", "kd_baseline_torch"} <= conditions
    assert {"no_kd_cat_ar0p1_zero_random_gradient_cpp", "kd_cat_ar0p1_zero_random_gradient_cpp"} <= conditions
    assert {
        "kd_cat_ar0p02_lre_random_gradient_cpp",
        "kd_cat_ar0p05_lre_random_gradient_cpp",
        "kd_cat_ar0p1_lre_random_gradient_cpp",
    } <= conditions

    for name in conditions:
        path = root / name / "seed0/experiment.toml"
        document = resolve_extends(path, load_toml(path))
        if name.startswith("kd_") or name.startswith("no_kd_"):
            assert document["optimizer"]["rule"] in {"adamw", "conditional_adam"}
        if "cat_ar0p" in name:
            assert document["CAT"]["active_ratio"] in {0.02, 0.05, 0.1}


def test_loss_sampling_sampler_pairs_preserve_optimizer_and_cat_lifecycle(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/cifar10_loss_sampling"
    expected_suffixes = {
        "baseline_torch",
        "baseline_cpp",
        "cat_all_active_lre_random_gradient_cpp",
        "cat_ar0p1_lre_random_gradient_cpp",
        "cat_ar0p1_zero_random_gradient_cpp",
    }
    documents = {}
    for sampler in ("uniform_sampler", "loss_prioritised_sampler"):
        for suffix in expected_suffixes:
            path = root / f"{sampler}_{suffix}/seed0/experiment.toml"
            assert path.is_file(), path
            documents[(sampler, suffix)] = resolve_extends(path, load_toml(path))

    fields = ("rule", "weight_decay", "weight_decay_mode", "weight_decay_scope", "grad_clip_scope")
    for suffix in expected_suffixes:
        uniform = documents[("uniform_sampler", suffix)]
        prioritised = documents[("loss_prioritised_sampler", suffix)]
        assert tuple(uniform["optimizer"][field] for field in fields) == tuple(
            prioritised["optimizer"][field] for field in fields
        )
        assert uniform.get("CAT") == prioritised.get("CAT")


def test_loss_sampling_core_design_is_two_by_two_across_three_seeds(
    repository_root: Path,
) -> None:
    """The core study cells are AdamW or CAT crossed with the two sampler policies."""

    root = repository_root / "configs/paper-suite/cifar10_loss_sampling"
    cells = {
        "baseline_torch": False,
        "cat_ar0p1_lre_random_gradient_cpp": True,
    }
    checked = 0
    for sampler in ("uniform_sampler", "loss_prioritised_sampler"):
        for suffix, cat_enabled in cells.items():
            for seed in range(3):
                path = root / f"{sampler}_{suffix}/seed{seed}/experiment.toml"
                config = load_and_validate_config(path)
                assert config.data is not None
                assert config.data.dataset == "CIFAR10", path
                assert config.model is not None
                assert config.model.name == "cifar_resnet18", path
                assert config.data.batch_size == 128, path
                assert config.training.epochs == 100, path
                assert config.training.loss == "label_smoothed_cross_entropy", path
                assert config.training.allow_tf32 is False, path
                expected_rule = "conditional_adam" if cat_enabled else "adamw"
                assert config.optimizer.rule == expected_rule, path
                assert config.optimizer.grad_clip_norm == 1.0, path
                assert {key: value for key, value in asdict(config.optimizer.lr_schedule).items() if value is not None} == {
                    "kind": "cosine",
                    "min_learning_rate": 1.0e-5,
                }, path
                assert config.protocol.values["sampler"] == sampler.removesuffix("_sampler"), path
                assert config.protocol.values["bin_count"] == 5, path
                assert tuple(config.protocol.values["bin_probabilities"]) == (
                    0.05,
                    0.10,
                    0.20,
                    0.25,
                    0.40,
                ), path
                assert (config.cat is not None) if cat_enabled else (config.cat is None)
                checked += 1
    from experiments.workloads import cifar10

    assert "label_smoothing=0.1" in inspect.getsource(cifar10._build_cifar_extension_workload)
    assert checked == 12


def test_peft_config_inventory_is_literal_and_closed(repository_root: Path) -> None:
    """PEFT rows use the four-rank block surface and fixed learned-LRE settings."""

    root = repository_root / "configs/paper-suite/bert_glue_houlsby_peft"
    paths = sorted(root.rglob("experiment.toml"))
    assert paths
    enabled_paths: list[Path] = []
    for path in paths:
        document = resolve_extends(path, load_toml(path))
        cat = document.get("CAT")
        if not isinstance(cat, dict) or cat.get("enabled") is not True:
            continue
        enabled_paths.append(path)
        selector = cat["selector"]
        assert selector["unit"] == "adapter_rank16_block", path
        assert selector["name"] in {"random_sparse_architectural", "max_var", "min_var"}, path
        assert cat["closure"] == "gradient", path
        assert cat["compute_level"] == "tensor", path
        assert document["optimizer"]["rule"] == "adamw", path
        ratio = float(cat["active_ratio"])
        if ratio == 1.0:
            assert cat["warmup_steps"] == 0, path
        else:
            assert ratio in {0.1, 0.25, 0.5}, path
            assert cat["warmup_steps"] == 200, path
            if "lre" in path.as_posix():
                assert cat["estimator"]["lowrank"]["r_max"] == 8, path
        assert path.parts[-2] in {"seed0", "seed1", "seed2"}, path
    assert enabled_paths
    assert {path.parts[-2] for path in enabled_paths} == {"seed0", "seed1", "seed2"}


def test_peft_sparse_rows_use_disjoint_rank16_units(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/bert_glue_houlsby_peft"
    checked = 0
    for path in sorted(root.rglob("experiment.toml")):
        document = resolve_extends(path, load_toml(path))
        cat = document.get("CAT")
        if not isinstance(cat, dict) or cat.get("enabled") is not True:
            continue
        checked += 1
        assert cat["selector"]["unit"] == "adapter_rank16_block", path
        if float(cat["active_ratio"]) < 1.0:
            assert "whole_adapter" not in str(cat["selector"]["unit"]), path
    assert checked > 0


def test_default_vision_ratio_inventory_is_closed(repository_root: Path) -> None:
    """The six default vision families use the complete finite ratio set."""

    expected = {0.1, 0.25, 0.5, 0.9, 1.0}
    families = {
        "linear_mnist",
        "fashion_linear",
        "mnist_mlp",
        "fashion_mlp",
        "mnist_convnet",
        "fashion_convnet",
        "cifar10_resnet18",
    }
    observed: dict[str, set[float]] = {family: set() for family in families}
    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        family = document.get("use_case", {}).get("name")
        cat = document.get("CAT")
        if family in families and isinstance(cat, dict) and cat.get("enabled") is True:
            observed[family].add(float(cat["active_ratio"]))

    assert observed == {family: expected for family in families}


def test_paper_family_ratio_surfaces_are_explicit(repository_root: Path) -> None:
    """Each paper family keeps its own declared ratio set without silent expansion."""

    expected = {
        "bert_glue_full": {0.1, 1.0},
        "bert_glue_houlsby_peft": {0.1, 0.25, 0.5, 1.0},
        "cifar10_kd": {0.02, 0.05, 0.1, 1.0},
        "cifar10_loss_sampling": {0.1, 1.0},
        "cifar10_resnet18": {0.1, 0.25, 0.5, 0.9, 1.0},
        "fashion_convnet": {0.1, 0.25, 0.5, 0.9, 1.0},
        "fashion_linear": {0.1, 0.25, 0.5, 0.9, 1.0},
        "fashion_mlp": {0.1, 0.25, 0.5, 0.9, 1.0},
        "federated_cifar10_resnet18": {0.1, 0.25, 0.5, 1.0},
        "linear_mnist": {0.1, 0.25, 0.5, 0.9, 1.0},
        "mnist_convnet": {0.1, 0.25, 0.5, 0.9, 1.0},
        "mnist_mlp": {0.1, 0.25, 0.5, 0.9, 1.0},
        "moe_wikitext2": {0.25, 0.5, 0.75, 1.0},
        "movielens_dlrm": {0.125, 0.25, 0.5, 1.0},
        "student_mnist49": {0.1, 0.5},
        "synthetic_binary_vqc120": {0.05, 0.1, 1.0},
        "synthetic_gradient_quadratic": {0.1, 0.5, 1.0},
        "synthetic_gradient_toeplitz": {0.1, 0.5, 1.0},
        "synthetic_gradient_variance": {0.1, 0.5, 1.0},
        "transformer_wikitext2": {0.01, 0.05, 0.1, 0.25, 1.0},
    }
    observed: dict[str, set[float]] = {family: set() for family in expected}
    for family, ratios in expected.items():
        for path in (repository_root / "configs/paper-suite" / family).rglob("experiment.toml"):
            document = resolve_extends(path, load_toml(path))
            cat = document.get("CAT")
            if isinstance(cat, dict) and cat.get("enabled") is True and "active_ratio" in cat:
                observed[family].add(float(cat["active_ratio"]))
    assert observed == expected


def test_federated_condition_names_match_literal_ratio_values(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/federated_cifar10_resnet18"
    for path in sorted(root.glob("*/seed0/experiment.toml")):
        document = resolve_extends(path, load_toml(path))
        condition = path.parent.parent.name
        if condition == "baseline_torch":
            assert document["CAT"] == {"enabled": False}
            continue
        ratio = float(document["CAT"]["active_ratio"])
        if "all_active" in condition:
            assert ratio == 1.0
        else:
            encoded = next(part for part in condition.split("_") if part.startswith("ar"))
            assert ratio == float(encoded[2:].replace("p", "."))


def test_vision_sparse_lre_rows_use_declared_warmup(repository_root: Path) -> None:
    """Sparse learned-LRE vision rows use 32 warmup steps and principal rank 16."""

    families = {
        "linear_mnist",
        "fashion_linear",
        "mnist_mlp",
        "fashion_mlp",
        "mnist_convnet",
        "fashion_convnet",
        "cifar10_resnet18",
    }
    checked = 0
    for family in families:
        for path in (repository_root / "configs/paper-suite" / family).rglob("experiment.toml"):
            document = resolve_extends(path, load_toml(path))
            cat = document.get("CAT")
            if not isinstance(cat, dict) or cat.get("enabled") is not True:
                continue
            if cat["estimator"]["name"] != "lowrank_diagonal" or float(cat.get("active_ratio", 1.0)) >= 1.0:
                continue
            checked += 1
            assert cat["warmup_steps"] == 32, path
            if not any(f"_r{rank}_" in path.as_posix() for rank in (2, 4, 8, 16, 32)):
                assert cat["estimator"]["lowrank"]["r_max"] == 16, path
    assert checked > 0


def test_resnet18_learning_rate_inventory_is_fixed(repository_root: Path) -> None:
    """The ResNet-18 paper suite exposes only the declared four learning rates."""

    root = repository_root / "configs/paper-suite/cifar10_resnet18"
    rates = {path.name.split("_", 2)[1] for path in root.iterdir() if path.name.startswith("lr_")}
    assert rates == {"0p001", "0p01", "0p1", "1"}
    arms = ("baseline_cpp", "baseline_torch", "cat_ar0p1_zero_random_gradient_cpp",
            "cat_ar0p1_lre_random_gradient_cpp", "cat_ar0p1_lre_random_gradient_tensor",
            "cat_ar0p1_lre_random_parameter_cpp")
    notebook = (repository_root / "notebooks/use_cases/cifar10_resnet18.ipynb").read_text(encoding="utf-8")
    for rate in sorted(rates):
        for seed in range(3):
            documents = []
            for arm in arms:
                path = root / f"lr_{rate}_{arm}" / f"seed{seed}" / "experiment.toml"
                assert notebook.count(path.relative_to(repository_root).as_posix()) == 1
                document = resolve_extends(path, load_toml(path))
                documents.append(document)
                assert document["experiment"]["seed"] == seed
                assert document["optimizer"]["learning_rate"] == float(rate.replace("p", "."))
                assert document["training"]["epochs"] == 100
                if arm.startswith("cat_"):
                    cat = document["CAT"]
                    unit = "residual_block" if "parameter" in arm else "resnet_natural_component"
                    assert cat["selector"] == {"name": "random_sparse_architectural", "unit": unit}
                    assert cat["active_ratio"] == 0.1
                    assert cat["warmup_steps"] == 32
                    assert cat["closure"] == ("parameter" if "parameter" in arm else "gradient")
                    assert cat["compute_level"] == ("tensor" if arm.endswith("tensor") else "cpp_kernel")
                    assert cat["estimator"]["name"] == ("zero" if "zero" in arm else "lowrank_diagonal")
                    if "lre" in arm:
                        assert cat["estimator"]["lowrank"]["r_max"] == 16
            for document in documents[1:]:
                assert document["data"] == documents[0]["data"]
                assert document["model"] == documents[0]["model"]
                assert document["training"] == documents[0]["training"]
    for seed in range(3):
        path = root / "cat_ar0p1_lre_random_gradient_cpp" / f"seed{seed}" / "experiment.toml"
        assert resolve_extends(path, load_toml(path))["CAT"]["selector"]["unit"] == "resnet_natural_component"
    for rate in sorted(rates):
        for control in ("baseline_cpp", "baseline_torch"):
            assert (root / f"lr_{rate}_{control}").is_dir()
        cat_prefix = f"lr_{rate}_cat_ar0p1_"
        names = {path.name for path in root.iterdir() if path.name.startswith(cat_prefix)}
        assert names == {
            f"{cat_prefix}lre_random_gradient_cpp",
            f"{cat_prefix}lre_random_gradient_tensor",
            f"{cat_prefix}lre_random_parameter_cpp",
            f"{cat_prefix}zero_random_gradient_cpp",
        }
        sibling_documents = [
            resolve_extends(path / "seed0/experiment.toml", load_toml(path / "seed0/experiment.toml"))
            for path in root.iterdir()
            if path.name.startswith(f"lr_{rate}_")
        ]
        assert sibling_documents
        data_surface = sibling_documents[0]["data"]
        model_surface = sibling_documents[0]["model"]
        training_keys = ("epochs", "max_steps", "validation_max_batches", "allow_tf32", "deterministic_algorithms", "precision")
        training_surface = {key: sibling_documents[0]["training"][key] for key in training_keys}
        for document in sibling_documents[1:]:
            assert document["data"] == data_surface
            assert document["model"] == model_surface
            assert {key: document["training"][key] for key in training_keys} == training_surface


def test_linear_mnist_learning_rate_surface_is_fixed(repository_root: Path) -> None:
    """The primary linear-MNIST sweep keeps one explicit rate across all arms and seeds."""

    root = repository_root / "configs/paper-suite/linear_mnist"
    paths = sorted(
        path for path in root.rglob("experiment.toml")
        if path.parts[-3] != "heldout_producer"
    )
    assert paths
    rates = {
        float(resolve_extends(path, load_toml(path))["optimizer"]["learning_rate"])
        for path in paths
    }
    assert rates == {1.0}


def test_linear_mnist_paper_sweeps_use_three_seeds_and_ten_epochs(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/linear_mnist"
    paths = sorted(
        path for path in root.rglob("experiment.toml")
        if path.parts[-3] != "heldout_producer"
    )
    assert paths
    assert {path.parts[-2] for path in paths} == {"seed0", "seed1", "seed2"}
    for path in paths:
        document = resolve_extends(path, load_toml(path))
        assert document["training"]["epochs"] == 10


def test_linear_mnist_hyperparameter_sweep_inventory_is_literal(repository_root: Path) -> None:
    root = repository_root / "configs/diagnostics/hyperparameter_sweeps/linear_mnist"
    axes = {
        "learning_rate": {
            "lr_0p01": 0.01,
            "lr_0p1": 0.1,
            "lr_1p0": 1.0,
            "lr_10p0": 10.0,
        },
        "rank": {"r4": 4, "r8": 8, "r16": 16, "r32": 32},
        "warmup": {"warmup2": 2, "warmup8": 8, "warmup32": 32, "warmup128": 128},
        "active_ratio": {"ar0p05": 0.05, "ar0p10": 0.10, "ar0p25": 0.25, "ar0p50": 0.50},
    }
    checked = 0
    for axis, values in axes.items():
        for name, value in values.items():
            paths = sorted((root / axis / name).glob("seed*/experiment.toml"))
            assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
            for path in paths:
                config = load_and_validate_config(path)
                assert config.use_case.name == "linear_mnist"
                assert config.use_case.protocol_id == "mnist_linear"
                assert config.cat.closure == "None"
                assert config.cat.compute_level == "dense"
                assert config.cat.selector == {
                    "name": "random_sparse_architectural",
                    "unit": "linear_row",
                }
                assert config.training.epochs == 10
                if axis == "learning_rate":
                    assert config.optimizer.learning_rate == pytest.approx(value)
                elif axis == "rank":
                    assert config.cat.estimator["lowrank"]["r_max"] == value
                elif axis == "warmup":
                    assert config.cat.warmup_steps == value
                else:
                    assert config.cat.active_ratio == pytest.approx(value)
                checked += 1
    assert checked == 48
    assert {path.parent.name for path in (root / "baseline_torch").glob("seed*/experiment.toml")} == {
        "seed0", "seed1", "seed2"
    }
    for path in sorted((root / "baseline_torch").glob("seed*/experiment.toml")):
        assert load_and_validate_config(path).cat is None
    for path in sorted((root / "cat_all_active_lre").glob("seed*/experiment.toml")):
        cat = load_and_validate_config(path).cat
        assert cat.active_ratio == 1.0
        assert cat.warmup_steps == 0
        assert cat.closure == "None"
        assert cat.compute_level == "dense"


def test_controls_and_all_active_routes_remain_independent(repository_root: Path) -> None:
    """The inventory contains independent controls and explicit all-active CAT routes."""

    control_kinds: set[str] = set()
    all_active_paths: list[Path] = []
    for path in _paths(repository_root):
        config = load_and_validate_config(path)
        if config.control is not None:
            control_kinds.add(str(config.control.kind))
            assert config.cat is None
        if config.cat is not None and config.cat.active_ratio == 1.0:
            all_active_paths.append(path)
            assert config.control is None

    assert {"baseline_torch", "baseline_cpp", "full_exact"} <= control_kinds
    assert all_active_paths


def test_workload_family_index_adds_no_runtime_contract(repository_root: Path) -> None:
    source_roots = (
        repository_root / "src" / "experiments",
        repository_root / "src" / "diagnostics",
    )
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for root in source_roots
        for path in root.rglob("*.py")
    )
    assert "workload_index" not in source
    assert "metric_index" not in source
    assert "inventory_index" not in source


def _legacy_product_paths(root: Path) -> Iterator[Path]:
    """Yield active product TOMLs that schema 1.1 must not retain."""

    for name in ACTIVE_ROOTS:
        for product in MEASUREMENT_SIBLINGS:
            yield from (root / "configs" / name).rglob(product)


def test_every_retained_experiment_toml_is_structurally_valid(repository_root: Path) -> None:
    """Every active experiment TOML validates before workload construction."""

    paths = _paths(repository_root)
    assert paths
    for path in paths:
        load_and_validate_config(path)


def test_active_configurations_stay_inside_the_declared_condition_surface(repository_root: Path) -> None:
    """Every active TOML uses one declared workload, selector and closure tuple."""

    observed: set[tuple[str, str, str, str]] = set()
    estimator_names: set[str] = set()
    selector_names: set[str] = set()
    closure_names: set[str] = set()
    compute_levels: set[str] = set()
    schedule_kinds: set[str] = set()
    lowrank_ranks: set[int] = set()
    for path in _paths(repository_root):
        config = load_and_validate_config(path)
        protocol_id = config.use_case.protocol_id
        if config.cat is not None:
            cat = config.cat
            observed.add(
                (
                    protocol_id,
                    str(cat.selector["unit"]),
                    str(cat.closure),
                    str(cat.compute_level),
                )
            )
            estimator_names.add(str(cat.estimator["name"]))
            selector_names.add(str(cat.selector["name"]))
            closure_names.add(str(cat.closure))
            compute_levels.add(str(cat.compute_level))
            schedule_kinds.add(str(config.optimizer.lr_schedule.kind))
            if cat.estimator["name"] == "lowrank_diagonal":
                lowrank_ranks.add(int(cat.estimator["lowrank"]["r_max"]))
        elif config.control is not None:
            continue

    assert observed <= set(ALLOWED_CONDITIONS)
    assert {"zero", "lowrank_diagonal", "student_t_copula", "vine_copula"} <= estimator_names
    assert {"random", "random_sparse_architectural", "max_var", "min_var"} <= selector_names
    assert {"gradient", "parameter", "None"} <= closure_names
    assert {"dense", "tensor", "cpp_kernel"} <= compute_levels
    assert {
        "constant", "cosine", "linear_warmup_epochs_cosine", "linear_warmup_fraction_linear_decay"
    } <= schedule_kinds
    assert {2, 4, 8, 16} <= lowrank_ranks


def test_vqc_sparse_and_all_active_rows_use_architectural_parameter_selection(repository_root: Path) -> None:
    """Enabled VQC paper rows keep the declared selector and unit identities."""

    checked = 0
    for path in sorted((repository_root / "configs" / "paper-suite" / "quantum_vqc").rglob("experiment.toml")):
        document = resolve_extends(path, load_toml(path))
        cat = document.get("CAT")
        if not isinstance(cat, dict) or cat.get("enabled") is not True:
            continue
        checked += 1
        assert cat["selector"] == {
            "name": "random_sparse_architectural",
            "unit": "quantum_parameter",
        }, path
    assert checked > 0


def test_bounded_config_scope_has_no_recursive_comparison_surface(repository_root: Path) -> None:
    banned = ("paper_sibling", "field_difference", "recursive_config")
    paths = [repository_root / "src/experiments/config.py"]
    paths.extend((repository_root / "configs").rglob("*.toml"))
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert not [term for term in banned if term in text]


def test_moe_paper_schedule_inventory_is_exact_and_complete(repository_root: Path) -> None:
    """All 66 MoE CAT expert rows carry exactly one prescribed schedule law."""

    paths = sorted((repository_root / "configs/paper-suite/moe_wikitext2").rglob("experiment.toml"))
    rows = [load_toml(path) for path in paths if "CAT" in load_toml(path) and "selector" in load_toml(path)["CAT"]]
    schedules = [row["CAT"]["selector"].get("schedule") for row in rows if row["CAT"]["selector"].get("schedule") is not None]
    assert len(schedules) == 66
    assert schedules.count("global") == 51
    assert schedules.count("stratified") == 15


def test_wikitext_paper_inventory_uses_exact_three_seeds(repository_root: Path) -> None:
    """Transformer and MoE paper rows use seeds zero, one, and two only."""

    for family, ratio in (("transformer_wikitext2", "0p01"), ("moe_wikitext2", "0p5")):
        paths = sorted((repository_root / "configs/paper-suite" / family).rglob("experiment.toml"))
        assert paths
        assert {path.parent.name for path in paths} == {"seed0", "seed1", "seed2"}


def test_wikitext_surface_inventory_is_non_crossed(repository_root: Path) -> None:
    """WikiText CAT routes keep natural, attention and parameter surfaces separate."""

    observed: dict[str, set[tuple[str, str, str]]] = {
        "transformer_wikitext2": set(),
        "moe_wikitext2": set(),
    }
    for family in observed:
        root = repository_root / "configs/paper-suite" / family
        for path in sorted(root.rglob("experiment.toml")):
            document = resolve_extends(path, load_toml(path))
            cat = document.get("CAT")
            if not isinstance(cat, dict) or cat.get("enabled") is not True:
                continue
            text = path.as_posix()
            unit = str(cat["selector"]["unit"])
            closure = str(cat["closure"])
            compute = str(cat["compute_level"])
            if "attention_head" in text:
                assert unit == "attention_head", path
                assert closure == "gradient", path
                assert "schedule" not in cat["selector"], path
            elif "parameter" in text:
                assert unit == ("ffn_block" if family == "transformer_wikitext2" else "expert"), path
                assert closure == "parameter", path
                if family == "transformer_wikitext2":
                    assert "schedule" not in cat["selector"], path
            else:
                assert unit == ("transformer_natural_component" if family == "transformer_wikitext2" else "expert"), path
                assert closure == "gradient", path
                if family == "transformer_wikitext2":
                    assert "schedule" not in cat["selector"], path
            observed[family].add((unit, closure, compute))

    assert observed["transformer_wikitext2"] >= {
        ("transformer_natural_component", "gradient", "cpp_kernel"),
        ("attention_head", "gradient", "cpp_kernel"),
        ("ffn_block", "parameter", "cpp_kernel"),
    }
    assert observed["moe_wikitext2"] >= {
        ("expert", "gradient", "cpp_kernel"),
        ("attention_head", "gradient", "cpp_kernel"),
        ("expert", "parameter", "cpp_kernel"),
    }


def test_wikitext_rate_pairs_isolate_zero_and_lre_with_adamw(repository_root: Path) -> None:
    """Learning-rate Zero/LRE pairs share the CAT AdamW and selector surface."""

    checked = 0
    for family, ratio in (("transformer_wikitext2", "0p01"), ("moe_wikitext2", "0p5")):
        root = repository_root / "configs/paper-suite" / family
        for path in sorted(root.rglob("experiment.toml")):
            text = path.as_posix()
            if "lr_" not in text or "_lre_" not in text:
                continue
            zero_path = Path(text.replace("_lre_", "_zero_"))
            assert zero_path.is_file(), path
            learned = resolve_extends(path, load_toml(path))
            zero = resolve_extends(zero_path, load_toml(zero_path))
            assert learned["optimizer"] == zero["optimizer"], path
            assert learned["CAT"]["selector"] == zero["CAT"]["selector"], path
            assert learned["CAT"]["active_ratio"] == zero["CAT"]["active_ratio"], path
            checked += 1
    assert checked > 0


def test_wikitext_ablations_are_not_repeated_in_rate_sweeps(repository_root: Path) -> None:
    """WikiText selector, rank and closure ablations stay on their principal CAT rates."""

    principal = {
        "transformer_wikitext2": (0.01, "transformer_natural_component", 4),
        "moe_wikitext2": (0.5, "expert", 4),
    }
    for family, (ratio, unit, rank) in principal.items():
        root = repository_root / "configs/paper-suite" / family
        for path in sorted(root.rglob("experiment.toml")):
            text = path.as_posix()
            document = resolve_extends(path, load_toml(path))
            cat = document.get("CAT")
            if not isinstance(cat, dict) or cat.get("enabled") is not True:
                continue
            is_rate_row = "lr_" in text
            is_ablation = any(token in text for token in ("attention_head", "ffn_block", "_r2_", "_r4_", "_r8_", "_r16_"))
            if is_rate_row:
                assert not is_ablation, path
                assert cat["active_ratio"] == ratio, path
                assert cat["selector"]["unit"] == unit, path
                assert cat["closure"] == "gradient", path
                assert cat["compute_level"] == "cpp_kernel", path
                assert cat["selector"]["name"] == "random_sparse_architectural", path
                if cat["estimator"]["name"] == "lowrank_diagonal":
                    assert cat["estimator"]["lowrank"]["r_max"] == rank, path
            if is_ablation:
                assert not is_rate_row, path


def test_active_seeded_conditions_bind_each_literal_seed_to_its_own_config(
    repository_root: Path,
) -> None:
    """Every active seeded condition resolves its literal seed from its own TOML."""

    checked = 0
    for path in _paths(repository_root):
        if not path.parent.name.startswith("seed"):
            continue
        config = load_and_validate_config(path)
        assert config.experiment.seed == int(path.parent.name.removeprefix("seed"))
        checked += 1
    assert checked > 0


def test_paper_suite_conditions_have_exact_three_independent_seeds(repository_root: Path) -> None:
    """Every ordinary paper condition has the literal three-seed inventory."""

    checked = 0
    for family in (repository_root / "configs/paper-suite").iterdir():
        if not family.is_dir():
            continue
        for condition in family.iterdir():
            if not condition.is_dir():
                continue
            seeds = {
                child.name
                for child in condition.iterdir()
                if child.is_dir()
                and child.name in {"seed0", "seed1", "seed2"}
                and (child / "experiment.toml").is_file()
            }
            if not seeds:
                continue
            checked += 1
            assert seeds == {"seed0", "seed1", "seed2"}, condition
    assert checked > 0


def test_wikitext_paper_inventory_has_paired_adamw_baselines(repository_root: Path) -> None:
    """Each listed AdamW rate has PyTorch and native-dense baseline rows."""

    rates = ("0p0001", "0p001", "0p01")
    for family in ("transformer_wikitext2", "moe_wikitext2"):
        root = repository_root / "configs/paper-suite" / family
        for rate in rates:
            for control in ("baseline_torch", "baseline_cpp"):
                assert (root / f"lr_{rate}_{control}").is_dir()
                assert sorted((root / f"lr_{rate}_{control}").glob("seed*/experiment.toml"))


def test_wikitext_rate_rows_are_literal_and_non_crossed(repository_root: Path) -> None:
    """WikiText rate rows are committed directories with explicit non-crossed rates."""

    baseline_values = {"0p0001": 0.0001, "0p001": 0.001, "0p01": 0.01}
    expected_values = {**baseline_values, "0p1": 0.1}
    for family, ratio in (("transformer_wikitext2", "0p01"), ("moe_wikitext2", "0p5")):
        root = repository_root / "configs/paper-suite" / family
        rate_dirs = {path.name for path in root.iterdir() if path.name.startswith("lr_")}
        expected = {
            f"lr_{rate}_{control}"
                for rate in baseline_values
            for control in ("baseline_cpp", "baseline_torch")
        }
        expected |= {
            f"lr_{rate}_cat_ar{ratio}_lre_random_gradient_cpp"
            for rate in ("0p001", "0p01", "0p1")
        }
        expected |= {
            f"lr_{rate}_cat_ar{ratio}_zero_random_gradient_cpp"
            for rate in ("0p001", "0p01", "0p1")
        }
        assert rate_dirs == expected
        for name in sorted(rate_dirs):
            token = name.split("_", 2)[1]
            document = resolve_extends(root / name / "seed0/experiment.toml", load_toml(root / name / "seed0/experiment.toml"))
            assert document["optimizer"]["learning_rate"] == expected_values[token]


def test_wikitext_clip_norm_rows_use_the_declared_full_stream_scope(repository_root: Path) -> None:
    """Every clip-norm-one WikiText row uses the full realised gradient stream."""

    checked = 0
    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        if document.get("use_case", {}).get("name") not in {"transformer_wikitext2", "moe_wikitext2"}:
            continue
        if float(document["optimizer"]["grad_clip_norm"]) != 1.0:
            continue
        checked += 1
        assert document["optimizer"]["grad_clip_scope"] == "exact_plus_estimated_stream"
    assert checked == 218


def test_temporal_fill_inventory_is_the_closed_six_by_three_schedule(repository_root: Path) -> None:
    """The temporal-fill diagnostic keeps one fixed protocol across six estimators and three seeds."""

    root = repository_root / "configs/diagnostics/temporal_fill/linear_mnist"
    paths = sorted(root.rglob("experiment.toml"))
    assert len(paths) == 18
    assert {path.parent.parent.name for path in paths} == {
        "cumulative_mean",
        "ema",
        "last_exact",
        "lowrank_diagonal",
        "max_lookback_mean",
        "zero",
    }
    assert {path.parent.name for path in paths} == {"seed0", "seed1", "seed2"}
    for path in paths:
        document = resolve_extends(path, load_toml(path))
        assert document["use_case"] == {"name": "linear_mnist", "protocol_id": "mnist_linear"}
        assert document["diagnostic"] == {"enabled": True, "kind": "linear_mnist_temporal_fill"}
        assert document["experiment"]["seed"] == int(path.parent.name.removeprefix("seed"))
        assert document["data"]["batch_size"] == 256
        assert document["model"] == {
            "name": "linear_classifier",
            "input_dim": 784,
            "hidden_dims": (),
            "output_dim": 10,
            "bias": True,
            "activation": "none",
        }
        assert document["CAT"]["warmup_steps"] == 32
        assert document["CAT"]["active_ratio"] == 0.1
        assert document["CAT"]["selector"] == {
            "name": "random_sparse_architectural",
            "unit": "linear_row",
        }
        assert document["optimizer"]["rule"] == "momentum"
        assert document["optimizer"]["learning_rate"] == 1.0
        assert document["optimizer"]["momentum"] == 0.9
        assert document["training"]["epochs"] == 10


def test_glue_clip_and_precision_inventory_is_literal(repository_root: Path) -> None:
    """Every BERT/GLUE clip-norm-one row uses FP32, TF32-off full-stream clipping."""

    checked = 0
    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        if document.get("use_case", {}).get("name") not in {"bert_glue_full", "bert_glue_houlsby_peft"}:
            continue
        if float(document["optimizer"]["grad_clip_norm"]) != 1.0:
            continue
        checked += 1
        assert document["optimizer"]["grad_clip_scope"] == "exact_plus_estimated_stream"
        assert document["optimizer"]["lr_schedule"] == {
            "kind": "linear_warmup_fraction_linear_decay",
            "warmup_fraction": 0.1,
            "start_learning_rate": 0.0,
            "final_learning_rate": 0.0,
        }
        assert document["training"]["precision"] == {"policy": "fp32"}
        assert document["training"]["allow_tf32"] is False
        assert "early_stopping" not in document["training"]
    assert checked == 206


def test_wikitext_attention_ablations_keep_transformer_family_identity(repository_root: Path) -> None:
    """Attention-head ablations remain Transformer rows with no proxy family identity."""

    root = repository_root / "configs/paper-suite/transformer_wikitext2"
    paths = sorted(root.glob("*attention_head*/seed*/experiment.toml"))
    assert paths
    for path in paths:
        resolved = resolve_extends(path, load_toml(path))
        assert resolved["use_case"] == {
            "name": "transformer_wikitext2",
            "protocol_id": "transformer_wikitext2",
        }


def test_moe_attention_head_ablation_is_one_fixed_controlled_inventory(repository_root: Path) -> None:
    """The MoE attention-head ablation has one fixed condition and three seeds."""

    root = repository_root / "configs/paper-suite/moe_wikitext2"
    paths = sorted(root.glob("cat_*attention_head*/seed*/experiment.toml"))
    assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
    assert {path.parent.parent.name for path in paths} == {
        "cat_ar0p5_lre_random_attention_head_gradient_cpp_kernel"
    }
    for path in paths:
        document = resolve_extends(path, load_toml(path))
        cat = document["CAT"]
        assert cat["active_ratio"] == 0.5
        assert cat["closure"] == "gradient"
        assert cat["compute_level"] == "cpp_kernel"
        assert cat["warmup_steps"] == 200
        assert cat["selector"] == {
            "name": "random_sparse_architectural",
            "unit": "attention_head",
        }
        assert cat["estimator"]["name"] == "lowrank_diagonal"
        assert cat["estimator"]["lowrank"]["r_max"] == 4
        assert document["optimizer"]["rule"] == "adamw"
        assert document["protocol"]["top_k"] == 2
        assert document["protocol"]["expert_count"] == 4


def test_mnist_convnet_principal_learned_route_uses_natural_component_surface(
    repository_root: Path,
) -> None:
    """The named principal ConvNet route must use the principal selector surface."""

    root = repository_root / "configs/paper-suite/mnist_convnet/cat_ar0p5_lre_random_gradient_cpp"
    paths = sorted(root.glob("seed*/experiment.toml"))
    assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
    for path in paths:
        document = resolve_extends(path, load_toml(path))
        assert document["CAT"]["active_ratio"] == 0.5
        assert document["CAT"]["closure"] == "gradient"
        assert document["CAT"]["selector"]["unit"] == "convnet_natural_component"


def test_wikitext_moe_principal_and_controls_use_conditional_adam(repository_root: Path) -> None:
    """MoE principal all-active and disabled control rows retain conditional Adam."""

    root = repository_root / "configs/paper-suite/moe_wikitext2"
    paths = (
        root / "cat_all_active_lre_random_gradient_cpp",
        root / "dense_conditional_adam",
    )
    for condition in paths:
        for path in sorted(condition.glob("seed*/experiment.toml")):
            document = resolve_extends(path, load_toml(path))
            assert document["optimizer"]["rule"] == "conditional_adam", path

    principal = root / "cat_ar0p5_lre_random_gradient_cpp/seed0/experiment.toml"
    document = resolve_extends(principal, load_toml(principal))
    assert document["optimizer"]["rule"] == "conditional_adam"


def test_every_retained_experiment_toml_uses_current_root_shape(repository_root: Path) -> None:
    """Every active scientific config uses the current ordinary root shape."""

    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        assert path.name == "experiment.toml"
        assert "schema_version" not in document
        assert "measurement" not in document
        assert "reproducibility" not in document


def test_allowed_conditions_is_closed_59_rows() -> None:
    """The admitted condition inventory matches the current closed contract."""

    removed = (
        ("mnist_linear", "linear_row", "None", "tensor"),
        ("mnist_linear", "linear_row", "None", "cpp_kernel"),
        ("graph_closed_16expert", "expert", "None", "dense"),
    )
    assert len(ALLOWED_CONDITIONS) == 59
    assert all(
        isinstance(row, tuple)
        and len(row) == 4
        and all(isinstance(value, str) for value in row)
        for row in ALLOWED_CONDITIONS
    )
    assert all(row not in ALLOWED_CONDITIONS for row in removed)


def test_bert_glue_conditions_have_no_native_baseline() -> None:
    """BERT full and Houlsby PEFT admit tensor execution only."""

    bert_rows = {
        row
        for row in ALLOWED_CONDITIONS
        if row[0] in {"bert_glue_full", "bert_glue_houlsby_peft"}
    }
    assert bert_rows == {
        ("bert_glue_full", "transformer_natural_component", "gradient", "tensor"),
        ("bert_glue_houlsby_peft", "adapter_rank16_block", "gradient", "tensor"),
    }
    assert all(row[3] != "cpp_kernel" for row in bert_rows)


def test_all_bert_glue_rows_pin_declared_matrix_weight_decay(
    repository_root: Path,
) -> None:
    """Every BERT/GLUE row uses decoupled decay on the declared parameter group."""

    checked = 0
    for family in ("bert_glue_full", "bert_glue_houlsby_peft"):
        for path in sorted((repository_root / "configs/paper-suite" / family).rglob("experiment.toml")):
            config = load_and_validate_config(path)
            assert config.optimizer.weight_decay_mode == "decoupled", path
            assert config.optimizer.weight_decay_scope == "declared_parameter_group", path
            checked += 1
    assert checked > 0


def test_allowed_conditions_match_the_closed_literal_inventory() -> None:
    """Require the complete current configuration and selection combination inventory."""

    expected = (
        ('mnist_linear', 'linear_row', 'None', 'dense'),
        ('mnist_linear', 'linear_row', 'gradient', 'dense'),
        ('mnist_linear', 'linear_row', 'gradient', 'tensor'),
        ('mnist_linear', 'linear_row', 'gradient', 'cpp_kernel'),
        ('fashion_linear', 'linear_row', 'gradient', 'dense'),
        ('fashion_linear', 'linear_row', 'gradient', 'tensor'),
        ('fashion_linear', 'linear_row', 'gradient', 'cpp_kernel'),
        ('mnist_mlp', 'linear_row', 'gradient', 'tensor'),
        ('mnist_mlp', 'linear_row', 'gradient', 'cpp_kernel'),
        ('fashion_mlp', 'linear_row', 'gradient', 'tensor'),
        ('fashion_mlp', 'linear_row', 'gradient', 'cpp_kernel'),
        ('mnist_convnet', 'convnet_natural_component', 'gradient', 'tensor'),
        ('mnist_convnet', 'convnet_natural_component', 'gradient', 'cpp_kernel'),
        ('mnist_convnet', 'conv_out_channel', 'gradient', 'tensor'),
        ('mnist_convnet', 'conv_out_channel', 'gradient', 'cpp_kernel'),
        ('mnist_convnet', 'conv_out_channel', 'parameter', 'tensor'),
        ('mnist_convnet', 'conv_out_channel', 'parameter', 'cpp_kernel'),
        ('fashion_convnet', 'convnet_natural_component', 'gradient', 'tensor'),
        ('fashion_convnet', 'convnet_natural_component', 'gradient', 'cpp_kernel'),
        ('fashion_convnet', 'conv_out_channel', 'gradient', 'tensor'),
        ('fashion_convnet', 'conv_out_channel', 'gradient', 'cpp_kernel'),
        ('fashion_convnet', 'conv_out_channel', 'parameter', 'tensor'),
        ('fashion_convnet', 'conv_out_channel', 'parameter', 'cpp_kernel'),
        ('cifar10_resnet18', 'resnet_natural_component', 'gradient', 'tensor'),
        ('cifar10_resnet18', 'resnet_natural_component', 'gradient', 'cpp_kernel'),
        ('cifar10_resnet18', 'residual_block', 'gradient', 'tensor'),
        ('cifar10_resnet18', 'residual_block', 'gradient', 'cpp_kernel'),
        ('cifar10_resnet18', 'residual_block', 'parameter', 'tensor'),
        ('cifar10_resnet18', 'residual_block', 'parameter', 'cpp_kernel'),
        ('transformer_wikitext2', 'transformer_natural_component', 'gradient', 'dense'),
        ('transformer_wikitext2', 'transformer_natural_component', 'gradient', 'tensor'),
        ('transformer_wikitext2', 'transformer_natural_component', 'gradient', 'cpp_kernel'),
        ('transformer_wikitext2', 'ffn_block', 'parameter', 'tensor'),
        ('transformer_wikitext2', 'ffn_block', 'parameter', 'cpp_kernel'),
        ('transformer_wikitext2', 'attention_head', 'gradient', 'tensor'),
        ('transformer_wikitext2', 'attention_head', 'gradient', 'cpp_kernel'),
        ('moe_wikitext2', 'expert', 'gradient', 'tensor'),
        ('moe_wikitext2', 'expert', 'gradient', 'cpp_kernel'),
        ('moe_wikitext2', 'expert', 'parameter', 'tensor'),
        ('moe_wikitext2', 'expert', 'parameter', 'cpp_kernel'),
        ('moe_wikitext2', 'attention_head', 'gradient', 'tensor'),
        ('moe_wikitext2', 'attention_head', 'gradient', 'cpp_kernel'),
        ('movielens_dlrm', 'embedding_dimension_tile', 'None', 'dense'),
        ('embedding_recommender', 'embedding_row', 'None', 'dense'),
        ('embedding_recommender', 'embedding_table_shard', 'None', 'dense'),
        ('twomoons_vqc252', 'quantum_parameter', 'gradient', 'dense'),
        ('synthetic_binary_vqc120', 'quantum_parameter', 'gradient', 'dense'),
        ('quantum_vqc_vine_252', 'vqc_vine_window', 'gradient', 'dense'),
        ('vine_d8_synthetic', 'vine_d8_window', 'None', 'dense'),
        ('federated_cifar10_resnet18', 'resnet_natural_component', 'None', 'dense'),
        ('bert_glue_full', 'transformer_natural_component', 'gradient', 'tensor'),
        ('cifar10_kd', 'resnet_natural_component', 'gradient', 'cpp_kernel'),
        ('cifar10_loss_sampling', 'resnet_natural_component', 'gradient', 'cpp_kernel'),
        ('bert_glue_houlsby_peft', 'adapter_rank16_block', 'gradient', 'tensor'),
        ('synthetic_gradient_variance', 'flat_parameter', 'None', 'dense'),
        ('synthetic_gradient_quadratic', 'flat_parameter', 'None', 'dense'),
        ('synthetic_gradient_toeplitz', 'flat_parameter', 'None', 'dense'),
        ('synthetic_heavy_tail_copula', 'flat_parameter', 'None', 'dense'),
        ('student_mnist49', 'linear_row', 'gradient', 'cpp_kernel'),
    )
    assert ALLOWED_CONDITIONS == expected



def test_embedding_recommender_is_not_an_active_protocol(repository_root: Path) -> None:
    """The removed historical embedding diagnostic is absent from active configuration."""

    active = repository_root / "configs"
    assert not any(
        'protocol_id = "embedding_recommender"' in path.read_text(encoding="utf-8")
        for path in active.rglob("experiment.toml")
    )
    assert not (active / "diagnostics/legacy_embedding_recommender").exists()


def test_linear_mnist_temporal_fill_closed_config_shape_is_literal(repository_root: Path) -> None:
    """The representative linear-MNIST temporal-fill config keeps the closed field values."""

    path = repository_root / "configs/diagnostics/temporal_fill/linear_mnist/cumulative_mean/seed0/experiment.toml"
    config = load_toml(path)
    assert config["experiment"]["name"] == "diagnostics_temporal_fill_linear_mnist_cumulative_mean_seed0"
    assert config["use_case"] == {"name": "linear_mnist", "protocol_id": "mnist_linear"}
    assert config["data"] == {
        "root": "data",
        "prepared_manifest": "data/manifest.json",
        "dataset": "MNIST",
        "batch_size": 256,
        "eval_batch_size": 512,
        "num_workers": 4,
        "pin_memory": True,
    }
    assert config["model"] == {
        "name": "linear_classifier",
        "input_dim": 784,
        "hidden_dims": (),
        "activation": "none",
        "output_dim": 10,
        "bias": True,
    }
    assert config["training"] == {
        "epochs": 10,
        "max_steps": 0,
        "validation_max_batches": 0,
        "loss": "cross_entropy",
        "allow_tf32": False,
        "deterministic_algorithms": False,
        "precision": {"policy": "fp32"},
    }
    assert config["CAT"] == {
        "enabled": True,
        "active_ratio": 0.1,
        "warmup_steps": 32,
        "closure": "None",
        "compute_level": "dense",
        "distribution": {"name": "gaussian_mvn"},
        "estimator": {"name": "cumulative_mean"},
        "selector": {"name": "random_sparse_architectural", "unit": "linear_row"},
    }


def test_linear_mnist_temporal_fill_lowrank_config_shape_is_literal(repository_root: Path) -> None:
    """The low-rank temporal-fill row keeps its estimator and PSD tolerances literal."""

    path = repository_root / "configs/diagnostics/temporal_fill/linear_mnist/lowrank_diagonal/seed0/experiment.toml"
    config = load_toml(path)
    assert config["CAT"]["enabled"] is True
    assert config["CAT"]["active_ratio"] == 0.1
    assert config["CAT"]["warmup_steps"] == 32
    assert config["CAT"]["selector"] == {"name": "random_sparse_architectural", "unit": "linear_row"}
    assert config["CAT"]["estimator"]["name"] == "lowrank_diagonal"
    assert config["CAT"]["estimator"]["lowrank"] == {
            "r_max": 16,
            "residual_abs_tol": 1e-12,
            "residual_rel_tol": 1e-3,
            "eig_tol": 1e-4,
            "eig_abs_tol": 1e-12,
            "projection_ridge": 1e-6,
            "reference_atol": 1e-6,
            "reference_rtol": 1e-5,
            "symmetry_atol": 1e-10,
        }
    assert config["CAT"]["estimator"]["psd"]["on_failure"] == "rescue"


def test_graph_quantum_and_federated_config_literals(repository_root: Path) -> None:
    """Representative diagnostic, quantum and federated config literals remain explicit."""

    graph = load_toml(repository_root / "configs/diagnostics/graph_scaling/graph_closed.toml")
    assert graph["diagnostic"]["kind"] == "graph_scaling"
    assert graph["graph_scaling"] == {
        "active_fraction": 0.125,
        "algorithm": "graph_closed",
        "batch_size": 256,
        "steps": 2048,
    }
    mask = load_toml(
        repository_root
        / "configs/diagnostics/graph_scaling/graph_closed_16expert/mask_after_backward/active_1/seed0.toml"
    )
    assert mask["graph_scaling"]["algorithm"] == "mask_after_backward"
    assert mask["graph_scaling"]["steps"] == 2048


def test_cat_enabled_flag_selects_cat_execution_without_a_substitute_route(
    repository_root: Path,
) -> None:
    """The resolved CAT enabled flag selects CAT presence, while disabled rows remain controls."""

    enabled = load_and_validate_config(
        repository_root
        / "configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml"
    )
    disabled = load_and_validate_config(
        repository_root
        / "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"
    )

    assert enabled.cat is not None
    assert enabled.cat.enabled is True
    assert enabled.control is None
    assert disabled.cat is None
    assert disabled.control.kind == "baseline_torch"
    assert disabled.control.compute_level is None

    quantum = load_toml(
        repository_root / "configs/paper-suite/quantum_vqc/baseline_full_parameter_shift/seed0/experiment.toml"
    )
    assert quantum["quantum"]["backend"] == "vqc252_statevector_shots"
    assert quantum["quantum"]["shots_per_expectation"] == 1000
    assert quantum["quantum"]["parameter_shift"] is True
    assert "gradient_method" not in quantum["quantum"]

    federated = load_toml(
        repository_root / "configs/paper-suite/federated_cifar10_resnet18/baseline_torch/seed0/experiment.toml"
    )
    assert federated["federated"]["client_count"] == 4
    assert federated["federated"]["clients_per_round"] == 4
    assert federated["federated"]["local_steps_per_round"] == 32
    assert federated["federated"]["serialization"] == "indexed_fp32"


def test_active_configs_have_no_per_family_partition_taxonomy(repository_root: Path) -> None:
    """CAT TOMLs select a declared unit and budget without Boolean partition taxonomies."""

    forbidden = {
        "active_set_regime",
        "candidate_domain",
        "candidate_coordinates",
        "forced_domain",
        "forced_coordinates",
        "full_active",
        "is_full_active",
    }

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(item) for item in value))
        return set()

    for path in _paths(repository_root):
        document = load_toml(path)
        if document.get("CAT", {}).get("enabled") is True:
            assert not forbidden.intersection(keys(document["CAT"])), path


def test_mnist_and_fashion_mlp_model_name_semantics_are_literal(repository_root: Path) -> None:
    """The fixed vision MLP uses the specification's unambiguous model name."""

    for family in ("mnist_mlp", "fashion_mlp"):
        config = load_toml(
            repository_root / f"configs/paper-suite/{family}/baseline_torch/seed0/experiment.toml"
        )
        assert config["model"] == {
            "name": "mlp",
            "input_dim": 784,
            "hidden_dims": (128, 64),
            "activation": "relu",
            "output_dim": 10,
            "bias": True,
        }


def test_synthetic_heavy_tail_baseline_contract_is_literal(repository_root: Path) -> None:
    """The synthetic heavy-tail baseline keeps its exact route and workload values."""

    path = repository_root / "configs/paper-suite/synthetic_heavy_tail_copula/baseline_full_exact/seed0/experiment.toml"
    config = load_and_validate_config(path)
    assert config.use_case.name == "synthetic_heavy_tail_copula"
    assert config.use_case.protocol_id == "synthetic_heavy_tail_copula"
    assert config.data is not None
    assert config.data.dataset == "SyntheticHeavyTailUpdate64"
    assert config.data.batch_size == 1
    assert config.model == ModelConfig("synthetic_update_target_64", "identity", False, (), 64, 1)
    assert config.training.max_steps == 2304
    assert config.training.loss == "direct_generated_update"
    assert config.optimizer.learning_rate == 0.01


def test_current_inventory_has_no_bounded_sibling_or_inert_cat_fields(
    repository_root: Path,
) -> None:
    """Scientific inventory has no sibling pointer and exact disabled CAT metadata."""

    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        assert "test_suite" not in document
        if isinstance(document.get("control"), dict):
            assert document.get("CAT") == {"enabled": False}


def test_zero_decay_no_clip_vision_configs_declare_optimizer_controls(repository_root: Path) -> None:
    """Zero-decay vision rows declare every optimiser control explicitly."""

    vision_names = {
        "linear_mnist",
        "mnist_mlp",
        "mnist_convnet",
        "fashion_linear",
        "fashion_mlp",
        "fashion_convnet",
        "cifar10_resnet18",
    }
    checked = 0
    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        if document.get("use_case", {}).get("name") not in vision_names:
            continue
        optimizer = document["optimizer"]
        if float(optimizer.get("weight_decay", 0.0)) != 0.0:
            continue
        if float(optimizer.get("grad_clip_norm", 0.0)) != 0.0:
            continue
        checked += 1
        assert optimizer["weight_decay_mode"] == "none"
        assert optimizer["weight_decay_scope"] == "none"
        assert optimizer["grad_clip_scope"] == "none"
    assert checked > 0


def test_vision_configs_use_declared_zero_control_or_explicit_momentum_contract(
    repository_root: Path,
) -> None:
    """Vision rows keep the fixed SGD, precision and TF32 controls unless momentum is explicit."""

    vision_names = {
        "linear_mnist",
        "mnist_mlp",
        "mnist_convnet",
        "fashion_linear",
        "fashion_mlp",
        "fashion_convnet",
        "cifar10_resnet18",
    }
    checked = 0
    for path in _paths(repository_root):
        document = resolve_extends(path, load_toml(path))
        if document.get("use_case", {}).get("name") not in vision_names:
            continue
        optimizer = document["optimizer"]
        training = document["training"]
        if optimizer["rule"] == "momentum":
            assert optimizer["momentum"] != 0.0, path
        else:
            assert optimizer["rule"] == "sgd", path
            assert optimizer.get("momentum") is None, path
        assert optimizer["weight_decay"] == 0.0, path
        assert optimizer["grad_clip_norm"] == 0.0, path
        assert optimizer["lr_schedule"]["kind"] == "constant", path
        assert training["precision"]["policy"] == "fp32", path
        assert training["allow_tf32"] is False, path
        checked += 1
    assert checked > 0


def test_knowledge_distillation_student_rows_use_decoupled_all_trainable_adamw(
    repository_root: Path,
) -> None:
    """Knowledge-distillation student controls retain the declared AdamW decay law."""

    for condition in ("kd_baseline_torch", "kd_baseline_cpp"):
        path = repository_root / f"configs/paper-suite/cifar10_kd/{condition}/seed0/experiment.toml"
        config = load_and_validate_config(path)
        assert config.optimizer.rule == "adamw"
        assert config.optimizer.weight_decay_mode == "decoupled"
        assert config.optimizer.weight_decay_scope == "all_trainable"


def test_loss_sampling_adamw_rows_use_decoupled_all_trainable_decay(
    repository_root: Path,
) -> None:
    """Loss-sampling AdamW controls retain the declared all-trainable decay law."""

    for condition in ("uniform_sampler_baseline_torch", "uniform_sampler_baseline_cpp"):
        path = repository_root / f"configs/paper-suite/cifar10_loss_sampling/{condition}/seed0/experiment.toml"
        config = load_and_validate_config(path)
        assert config.optimizer.rule == "adamw"
        assert config.optimizer.weight_decay_mode == "decoupled"
        assert config.optimizer.weight_decay_scope == "all_trainable"


def test_full_size_shared_condition_families_use_literal_three_seed_sets(
    repository_root: Path,
) -> None:
    """Full-size paper condition families contain exactly seed zero, one and two."""

    for family in ("bert_glue_full", "bert_glue_houlsby_peft", "cifar10_kd", "cifar10_loss_sampling"):
        root = repository_root / "configs/paper-suite" / family
        conditions = [path for path in root.iterdir() if path.is_dir()]
        assert conditions
        for condition in conditions:
            assert {path.parent.name for path in condition.glob("seed*/experiment.toml")} == {
                "seed0", "seed1", "seed2"
            }


def test_bert_glue_full_rows_pin_the_declared_dataset_and_checkpoint_revisions(
    repository_root: Path,
) -> None:
    """Every BERT/GLUE full row uses the fixed upstream identities."""

    root = repository_root / "configs/paper-suite/bert_glue_full"
    for path in sorted(root.rglob("experiment.toml")):
        config = load_and_validate_config(path)
        assert config.protocol.values["checkpoint"] == "google-bert/bert-base-uncased"
        assert config.protocol.values["checkpoint_revision"] == "86b5e0934494bd15c9632b12f734a8a67f723594"
        assert config.protocol.values["dataset_id"] == "nyu-mll/glue"
        assert config.protocol.values["dataset_revision"] == "cd696e28db6a60fe07ef14fb22f3b8d1b4615671"


def test_active_config_tree_has_no_legacy_product_tomls(repository_root: Path) -> None:
    """Active scientific configs no longer use product-specific TOML files."""

    assert not list(_legacy_product_paths(repository_root))


def test_active_test_suite_uses_current_directory(repository_root: Path) -> None:
    """The active test-suite schema tree has moved to current."""

    assert not (repository_root / ("configs/test-suite/schema_" + "v1p0")).exists()
    assert (repository_root / "configs/test-suite/linear_mnist").exists()
    assert not (repository_root / "configs/test-suite/current").exists()

def test_section0214_linear_mnist_schema_test_suite_paths_exist(
    repository_root: Path,
) -> None:
    """Section 2.14 Linear MNIST schema test-suite paths are present."""

    required = (
        "baseline_torch",
            "cat_ar0p1_lre_random_gradient_cpp",
    )
    for condition in required:
        path = (
            repository_root
            / "configs/test-suite/linear_mnist"
            / condition
            / "experiment.toml"
        )
        assert path.is_file()
        load_and_validate_config(path)




def test_section611_heldout_gradient_paper_diagnostic_paths_exist(
    repository_root: Path,
) -> None:
    """Section 6.11 heldout-gradient diagnostics use the declared paper root."""

    estimators = ("zero", "lowrank_diagonal", "history_svd_ridge")
    epochs = ("001", "002", "005", "009", "010")
    root = repository_root / "configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense"
    expected_paths = []

    for epoch in epochs:
        for estimator in estimators:
            for seed in (0, 1, 2):
                path = root / f"epoch_{epoch}" / estimator / f"seed{seed}" / "experiment.toml"
                expected_paths.append(path)
                assert path.is_file()
                config = load_and_validate_config(path)
                assert config.diagnostic.kind == "heldout_gradient"
                assert config.diagnostic.heldout_gradient.snapshot_epoch == int(epoch)
                assert config.experiment.seed == seed

    assert sorted(root.rglob("experiment.toml")) == sorted(expected_paths)


def test_section611_history_svd_uses_fixed_protocol_constants(
    repository_root: Path,
) -> None:
    """History-SVD held-out diagnostics retain the declared bounded protocol."""

    root = repository_root / "configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense"
    paths = sorted(root.glob("epoch_*/history_svd_ridge/seed*/experiment.toml"))
    assert len(paths) == 15
    for path in paths:
        config = load_and_validate_config(path)
        history = config.diagnostic.heldout_gradient
        assert history.history_length == 256
        assert history.rank == 16
        assert history.ridge == 1.0e-6

    for estimator in ("zero", "lowrank_diagonal"):
        path = root / f"epoch_001/{estimator}/seed0/experiment.toml"
        config = load_and_validate_config(path)
        assert config.diagnostic.heldout_gradient.history_length is None


def test_section611_history_svd_epoch_one_config_is_literal(repository_root: Path) -> None:
    """The epoch-one held-out diagnostic preserves its exact estimator contract."""

    path = (
        repository_root
        / "configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense/epoch_001/history_svd_ridge/seed0/experiment.toml"
    )
    config = load_and_validate_config(path)
    history = config.diagnostic.heldout_gradient
    assert config.diagnostic.kind == "heldout_gradient"
    assert config.use_case.name == "heldout_linear_mnist"
    assert config.use_case.protocol_id == "heldout_linear_mnist"
    assert history.snapshot_epoch == 1
    assert history.work_gradient_count == 256
    assert history.holdout_gradient_count == 256
    assert history.selector == "fixed_linear_row"
    assert history.estimator == "history_svd_ridge"
    assert history.rank == 16
    assert history.ridge == 1.0e-6


def test_section611_lowrank_heldout_configs_use_rank_sixteen(
    repository_root: Path,
) -> None:
    """LowRank held-out diagnostics use the same declared rank and ridge."""

    root = repository_root / "configs/paper-suite/diagnostics/heldout_gradient/linear_mnist_dense"
    paths = sorted(root.glob("epoch_*/lowrank_diagonal/seed*/experiment.toml"))
    assert len(paths) == 15
    for path in paths:
        config = load_and_validate_config(path)
        heldout = config.diagnostic.heldout_gradient
        assert heldout.rank == 16
        assert heldout.ridge == 1.0e-6


def test_linear_mnist_history_online_ablation_selector_is_literal(repository_root: Path) -> None:
    """The history-SVD online ablation uses the declared cyclic selector."""

    path = repository_root / "configs/paper-suite/linear_mnist/cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense/seed0/experiment.toml"
    config = load_and_validate_config(path)
    assert config.cat.selector["name"] == "cyclic"


def test_linear_mnist_history_online_ablation_contract_is_literal(repository_root: Path) -> None:
    """The online History-SVD ablation keeps one closed route across three seeds."""

    root = repository_root / "configs/paper-suite/linear_mnist/cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense"
    paths = sorted(root.glob("seed*/experiment.toml"))
    assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
    for path in paths:
        config = load_and_validate_config(path)
        assert config.cat.active_ratio == 0.1
        assert config.cat.closure == "None"
        assert config.cat.compute_level == "dense"
        assert config.cat.selector == {"name": "cyclic", "unit": "linear_row"}
        assert config.cat.estimator == {
            "name": "history_svd_ridge",
            "history": {"history_length": 256, "rank": 16, "ridge": 1.0e-6},
        }
        assert config.diagnostic.kind == "linear_mnist_history"
        assert config.diagnostic.enabled is True
        assert config.training.epochs == 10


def test_linear_mnist_history_ablation_inventory_is_exactly_nine_trajectories(
    repository_root: Path,
) -> None:
    """The online History ablation has only its three declared bases and seeds."""

    root = repository_root / "configs/paper-suite/linear_mnist"
    expected_bases = {
        "cat_ar0p1_zero_cyclic_linear_row_none_dense",
        "cat_ar0p1_gaussian_lre_cyclic_linear_row_none_dense",
        "cat_ar0p1_history_svd_ridge_cyclic_linear_row_none_dense",
    }
    for base in sorted(expected_bases):
        paths = sorted((root / base).glob("seed*/experiment.toml"))
        assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]


def test_non_gaussian_compatibility_matrix_is_literal(repository_root: Path) -> None:
    """Keep each named non-Gaussian route bound to its declared matrix row."""

    cases = (
        (
            "non_gaussian/student_mnist49/reference_condition/experiment.toml",
            "student_mnist49", "MNIST", "student_t_copula", "student_t_copula",
            "random_sparse_architectural", "linear_row", "active_ratio", "gradient", "cpp_kernel",
        ),
        (
            "non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml",
            "quantum_vqc_vine_252", "TwoMoonsVQC252", "vine_copula", "vine_copula",
            "random_sparse_architectural", "vqc_vine_window", "active_count", "gradient", "dense",
        ),
        (
            "non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml",
            "vine_d8_synthetic", "GeneratedVineUpdate8", "vine_copula", "vine_copula",
            "random_sparse_architectural", "vine_d8_window", "active_count", "None", "dense",
        ),
        (
            "non_gaussian/synthetic_heavy_tail_copula/reference_condition/experiment.toml",
            "synthetic_heavy_tail_copula", "SyntheticHeavyTailUpdate64", "student_t_copula", "student_t_copula",
            "random", "flat_parameter", "active_count", "None", "dense",
        ),
    )
    for relative, protocol, dataset, distribution, estimator, selector, unit, budget, closure, compute in cases:
        config = load_and_validate_config(repository_root / "configs/test-suite" / relative)
        cat = config.cat
        assert config.use_case.protocol_id == protocol
        assert config.data is not None
        assert config.data.dataset == dataset
        assert cat.distribution["name"] == distribution
        nested_distribution = cat.distribution[distribution]
        assert nested_distribution["conditional_samples"] == 64
        assert cat.estimator["name"] == estimator
        assert cat.selector == {"name": selector, "unit": unit}
        assert getattr(cat, budget) is not None
        assert sum(getattr(cat, name) is not None for name in ("active_ratio", "active_count")) == 1
        assert cat.closure == closure
        assert cat.compute_level == compute
        assert config.optimizer.rule == "sgd"
        assert cat.warmup_steps == 256


def test_linear_mnist_sparse_cpp_experiment_names_are_spec_literals(repository_root: Path) -> None:
    """The three sparse CPP rows use the exact experiment identity from the specification."""

    root = repository_root / "configs/paper-suite/linear_mnist/cat_ar0p1_lre_random_sparse_architectural_gradient_cpp"
    paths = sorted(root.glob("seed*/experiment.toml"))
    assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
    for path in paths:
        config = load_toml(path)
        seed = path.parent.name.removeprefix("seed")
        assert config["experiment"]["name"] == (
            f"linear_mnist_cat_ar0p1_lre_random_sparse_architectural_gradient_cpp_seed{seed}"
        )


def test_section611_heldout_gradient_paper_producer_paths_exist(
    repository_root: Path,
) -> None:
    """Section 6.11 heldout-gradient producers use the Linear MNIST paper root."""

    root = repository_root / "configs/paper-suite/linear_mnist/heldout_producer"
    expected_paths = []

    for seed in (0, 1, 2):
        path = root / f"seed{seed}" / "experiment.toml"
        expected_paths.append(path)
        assert path.is_file()
        config = load_and_validate_config(path)
        assert config.control.kind == "producer"
        assert config.training.snapshot_role == "heldout_gradient_producer"
        assert config.training.snapshot_epochs == (1, 2, 5, 9, 10)
        assert config.experiment.seed == seed

    assert sorted(root.rglob("experiment.toml")) == sorted(expected_paths)


def test_section611_duplicate_heldout_linear_mnist_root_is_absent(
    repository_root: Path,
) -> None:
    """The held-out Linear MNIST suite has only the canonical active roots."""

    assert not (repository_root / "configs/paper-suite/heldout_linear_mnist").exists()


def test_current_test_suite_uses_nested_subset_contract(repository_root: Path) -> None:
    """Bounded schema 1.1 test-suite configs use [data.subset]."""

    for path in (repository_root / "configs/test-suite").rglob("experiment.toml"):
        config = load_and_validate_config(path)
        if config.data is None:
            continue
        data = config.raw["data"]
        assert not any(key in data for key in OLD_SUBSET_KEYS)
        subset = data.get("subset")
        if subset is not None:
            assert set(subset) == {"train_examples", "val_examples", "selection"}
            assert subset["selection"] == "first_after_seeded_shuffle"
            assert subset["train_examples"] > 0
            assert subset["val_examples"] > 0




def test_section1310_graph_test_suite_paths_exist_and_parse(repository_root: Path) -> None:
    """Section 13.10 graph test-suite paths are literal diagnostic TOMLs."""

    root = repository_root / "configs/diagnostics/graph_scaling"

    for algorithm in ("full_backward", "mask_after_backward", "graph_closed"):
        path = root / f"{algorithm}.toml"
        assert path.is_file()
        assert load_graph_scaling_config(path).algorithm == algorithm


def test_section1310_non_gaussian_paths_exist_and_old_paths_are_absent(
    repository_root: Path,
) -> None:
    """Section 13.10 non-Gaussian configs live under the non_gaussian parent."""

    required = (
        "synthetic_heavy_tail_copula",
        "student_mnist49",
        "quantum_vqc_vine_252",
        "vine_d8_synthetic",
    )
    for family in required:
        path = (
            repository_root
            / "configs/test-suite/non_gaussian"
            / family
            / "reference_condition/experiment.toml"
        )
        assert path.is_file()
        load_and_validate_config(path)

    old_roots = (
        "student_t_copula",
        "student_mnist49",
        "vine_d8_synthetic",
    )
    for family in old_roots:
        assert not (
            repository_root
            / "configs/test-suite"
            / family
            / "reference_condition/experiment.toml"
        ).exists()


def test_section1310_synthetic_gradient_schema_test_suite_paths_exist(
    repository_root: Path,
) -> None:
    """Section 13.10 generated-gradient configs cover each bounded protocol."""

    required = {
        "synthetic_gradient": "synthetic_gradient_variance",
        "synthetic_gradient_quadratic": "synthetic_gradient_quadratic",
        "synthetic_gradient_toeplitz": "synthetic_gradient_toeplitz",
    }
    for family, protocol_id in required.items():
        path = (
            repository_root
            / "configs/test-suite"
            / family
            / "reference_condition/experiment.toml"
        )
        assert path.is_file()
        config = load_and_validate_config(path)
        assert config.use_case.name == "synthetic_gradient"
        assert config.use_case.protocol_id == protocol_id
        validation_max_batches = config.training.validation_max_batches
        assert isinstance(validation_max_batches, int)
        assert validation_max_batches >= 0


def test_synthetic_quadratic_lre_inventory_is_literal(repository_root: Path) -> None:
    """The representative quadratic LRE row keeps its exact CAT and optimiser fields."""

    path = repository_root / (
        "configs/paper-suite/synthetic_gradient_quadratic/"
        "lre_warmup256_ar0p5_random/seed0/experiment.toml"
    )
    config = load_toml(path)
    assert config["CAT"]["active_ratio"] == 0.5
    assert config["CAT"]["closure"] == "None"
    assert config["CAT"]["compute_level"] == "dense"
    assert config["CAT"]["warmup_steps"] == 256
    assert config["CAT"]["selector"] == {
        "name": "random",
        "unit": "flat_parameter",
    }
    assert config["optimizer"]["learning_rate"] == 0.01


def test_synthetic_nonvariance_routes_use_estimator_independent_selector_schedule(
    repository_root: Path,
) -> None:
    """Synthetic learned and fill routes use the declared selector schedule independently of fitting."""

    selector_seed_source = inspect.getsource(SelectorEngine._selector_seed)
    assert '"selector"' in selector_seed_source
    assert "estimator" not in selector_seed_source
    paths = sorted(
        repository_root.glob("configs/paper-suite/synthetic_gradient*/**/seed0/experiment.toml")
    )
    assert paths
    for path in paths:
        document = load_toml(path)
        cat = document.get("CAT")
        if not isinstance(cat, dict) or not cat.get("enabled", True) or "selector" not in cat:
            continue
        selector = cat["selector"]["name"]
        if selector not in {"max_var", "min_var"}:
            assert selector in {"random", "random_sparse_architectural"}, path


def test_quantum_vqc_vine_inventory_is_literal(repository_root: Path) -> None:
    """The representative quantum VQC row names its protocol and dataset exactly."""

    path = repository_root / (
        "configs/paper-suite/quantum_vqc_vine_252/"
        "cat_ar0p1_zero_random_sparse_architectural_vqc_vine_window_gradient_dense/"
        "seed0/experiment.toml"
    )
    config = load_toml(path)
    assert config["experiment"]["name"].startswith("quantum_vqc_vine_252_")
    assert config["use_case"] == {
        "name": "quantum_vqc_vine_252",
        "protocol_id": "quantum_vqc_vine_252",
    }
    assert config["data"]["dataset"] == "TwoMoonsVQC252"


def test_quantum_vqc_vine_runtime_shape_is_literal(repository_root: Path) -> None:
    """The quantum VQC row keeps the exact data, model, loss and gradient fields."""

    path = repository_root / (
        "configs/paper-suite/quantum_vqc_vine_252/"
        "cat_ar0p1_zero_random_sparse_architectural_vqc_vine_window_gradient_dense/"
        "seed0/experiment.toml"
    )
    config = load_toml(path)
    assert config["data"]["batch_size"] == 32
    assert config["data"]["eval_batch_size"] == 32
    assert config["model"] == {
        "activation": "quantum_circuit",
        "bias": False,
        "hidden_dims": (),
        "input_dim": 2,
        "name": "vqc_252",
        "output_dim": 2,
    }
    assert config["training"]["loss"] == "sampled_binary_cross_entropy"
    assert config["quantum"]["parameter_shift"] is True
    assert "gradient_method" not in config["quantum"]
    assert config["CAT"]["selector"]["unit"] == "vqc_vine_window"


def test_quantum_vqc_paper_inventory_has_exact_three_seed_contract(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/quantum_vqc"
    families = (
        "cat_ar0p05_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p05_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar1p0_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
    )
    for family in families:
        paths = sorted((root / family).glob("seed*/experiment.toml"))
        assert [path.parent.name for path in paths] == ["seed0", "seed1", "seed2"]
        for path in paths:
            config = load_toml(path)
            assert config["use_case"] == {
                "name": "quantum_vqc",
                "protocol_id": "twomoons_vqc252",
            }
            assert config["data"]["dataset"] == "TwoMoonsVQC252"
            assert config["model"]["name"] == "vqc_252"
            assert config["quantum"] == {
                "backend": "vqc252_statevector_shots",
                "shots_per_expectation": 1_000,
                "parameter_shift": True,
            }
            assert config["CAT"]["selector"]["unit"] == "quantum_parameter"
            assert config["CAT"]["closure"] == "gradient"
            assert config["CAT"]["compute_level"] == "dense"
def test_student_condition_bases_are_closed_and_exactly_three_seeded(
    repository_root: Path,
) -> None:
    """The Student diagnostic inventory has only the four specified three-seed bases."""

    root = repository_root / "configs/paper-suite/synthetic_heavy_tail_copula"
    expected = {
        "baseline_full_exact",
        "cat_ar0p5_zero_random_flat_parameter_none_dense",
        "cat_ar0p5_gaussian_lre_random_flat_parameter_none_dense",
        "cat_ar0p5_student_t_copula_random_flat_parameter_none_dense",
    }
    assert {path.name for path in root.iterdir() if path.is_dir()} == expected
    for base in expected:
        assert sorted((root / base).glob("seed*/experiment.toml")) == [
            root / base / f"seed{seed}/experiment.toml" for seed in (0, 1, 2)
        ]


def test_vine_condition_bases_are_closed_and_exactly_three_seeded(
    repository_root: Path,
) -> None:
    """The VQC and generated-vine inventories contain only their specified seeded bases."""

    expected_by_family = {
        "quantum_vqc_vine_252": {
            "baseline_full_parameter_shift",
            "cat_ar0p1_zero_random_sparse_architectural_vqc_vine_window_gradient_dense",
            "cat_ar0p1_gaussian_lre_random_sparse_architectural_vqc_vine_window_gradient_dense",
            "cat_ar0p1_vine_copula_random_sparse_architectural_vqc_vine_window_gradient_dense",
        },
        "vine_d8_synthetic": {
            "baseline_full_exact",
            "cat_ac2_zero_random_sparse_architectural_vine_d8_window_none_dense",
            "cat_ac2_gaussian_lre_random_sparse_architectural_vine_d8_window_none_dense",
            "cat_ac2_vine_copula_random_sparse_architectural_vine_d8_window_none_dense",
            "cat_ac4_zero_random_sparse_architectural_vine_d8_window_none_dense",
            "cat_ac4_gaussian_lre_random_sparse_architectural_vine_d8_window_none_dense",
            "cat_ac4_vine_copula_random_sparse_architectural_vine_d8_window_none_dense",
        },
    }
    for family, expected in expected_by_family.items():
        root = repository_root / "configs/paper-suite" / family
        assert {path.name for path in root.iterdir() if path.is_dir()} == expected
        for base in expected:
            assert sorted((root / base).glob("seed*/experiment.toml")) == [
                root / base / f"seed{seed}/experiment.toml" for seed in (0, 1, 2)
            ]


def test_quantum_vine_enabled_cat_fragment_excludes_full_exact_control(
    repository_root: Path,
) -> None:
    """The shared quantum-vine fields occur on the three CAT bases only."""

    root = repository_root / "configs/paper-suite/quantum_vqc_vine_252"
    baseline = load_toml(root / "baseline_full_parameter_shift/seed0/experiment.toml")
    assert baseline["CAT"] == {"enabled": False}

    cat_bases = sorted(path for path in root.iterdir() if path.name.startswith("cat_"))
    assert len(cat_bases) == 3
    for base in cat_bases:
        document = load_toml(base / "seed0/experiment.toml")
        assert document["CAT"]["enabled"] is True
        assert document["CAT"]["warmup_steps"] == 256
        assert document["CAT"]["compute_level"] == "dense"
        assert document["data"]["dataset"] == "TwoMoonsVQC252"
        assert document["quantum"] == {
            "backend": "vqc252_statevector_shots",
            "shots_per_expectation": 1000,
            "parameter_shift": True,
        }


def test_non_gaussian_condition_names_match_the_closed_matrix(
    repository_root: Path,
) -> None:
    """Each enabled non-Gaussian condition uses the matrix's distribution and estimator pair."""

    expected = {
        "synthetic_heavy_tail_copula": {
            "zero": (None, "zero"),
            "gaussian_lre": ("gaussian_mvn", "lowrank_diagonal"),
            "student_t_copula": ("student_t_copula", "student_t_copula"),
        },
        "student_mnist49": {
            "zero": (None, "zero"),
            "gaussian_lre": ("gaussian_mvn", "lowrank_diagonal"),
            "student_t_copula": ("student_t_copula", "student_t_copula"),
        },
        "quantum_vqc_vine_252": {
            "zero": (None, "zero"),
            "gaussian_lre": ("gaussian_mvn", "lowrank_diagonal"),
            "vine_copula": ("vine_copula", "vine_copula"),
        },
        "vine_d8_synthetic": {
            "zero": (None, "zero"),
            "gaussian_lre": ("gaussian_mvn", "lowrank_diagonal"),
            "vine_copula": ("vine_copula", "vine_copula"),
        },
    }
    for family, conditions in expected.items():
        root = repository_root / "configs/paper-suite" / family
        for condition, (distribution_name, estimator_name) in conditions.items():
            matches = sorted(root.glob(f"*{condition}*/seed0/experiment.toml"))
            assert matches
            for match in matches:
                cat = load_toml(match)["CAT"]
                assert cat["estimator"]["name"] == estimator_name
                if distribution_name is None:
                    assert "distribution" not in cat
                else:
                    assert cat["distribution"]["name"] == distribution_name


def test_fp32_precision_policy_owns_neural_route_dtype_contract(repository_root: Path) -> None:
    """FP32 routes reject other policies and keep reference gradients in FP32 storage."""

    cifar = (repository_root / "src/experiments/workloads/cifar10.py").read_text(encoding="utf-8")
    glue = (repository_root / "src/experiments/workloads/glue.py").read_text(encoding="utf-8")
    reference = (repository_root / "src/experiments/workloads/_reference.py").read_text(encoding="utf-8")
    assert 'config.training.precision.policy != "fp32"' in cifar
    assert 'config.training.precision.policy != "fp32"' in glue
    assert 'span.parameter.grad = torch.zeros_like(span.parameter, dtype=torch.float32)' in reference
    assert 'enabled = config.training.precision.policy == "fp16_mixed_static"' in reference
    assert 'dtype=torch.float16, enabled=enabled' in reference


def test_framework_mixed_precision_uses_pinned_autocast_reference_boundary(repository_root: Path) -> None:
    """Framework reference execution uses the fixed CUDA autocast boundary."""

    reference = (repository_root / "src/experiments/workloads/_reference.py").read_text(encoding="utf-8")
    wikitext = (repository_root / "src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    assert 'torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)' in reference
    assert "with autocast_context(config):" in wikitext
    assert '"reference_compute":' in wikitext
