"""Closed paper inventory and protocol-card fidelity tests."""

from __future__ import annotations
import json
import re
import tomllib
from pathlib import Path
from experiments.config import load_and_validate_config


def test_c295_channel_gradient_matches_parameter_closure(repository_root: Path) -> None:
    """All C295 seeds use channel gradients and match their parameter controls."""

    root = repository_root / "configs/paper-suite/mnist_convnet"
    names = set()
    for seed in range(3):
        gradient = load_and_validate_config(
            root / "cat_ar0p5_lre_random_conv_out_channel_gradient_cpp" / f"seed{seed}" / "experiment.toml"
        )
        parameter = load_and_validate_config(
            root / "cat_ar0p5_lre_random_parameter_cpp" / f"seed{seed}" / "experiment.toml"
        )
        natural = load_and_validate_config(
            root / "cat_ar0p5_lre_random_gradient_cpp" / f"seed{seed}" / "experiment.toml"
        )
        assert gradient.experiment.seed == parameter.experiment.seed == seed
        assert gradient.experiment.name == f"mnist_convnet_cat_ar0p5_lre_random_conv_out_channel_gradient_cpp_seed{seed}"
        names.add(gradient.experiment.name)
        assert gradient.use_case.name == gradient.use_case.protocol_id == "mnist_convnet"
        assert gradient.cat is not None and parameter.cat is not None and natural.cat is not None
        assert gradient.cat.selector == parameter.cat.selector == {
            "name": "random_sparse_architectural", "unit": "conv_out_channel"
        }
        assert natural.cat.selector["unit"] == "convnet_natural_component"
        assert natural.cat.closure == gradient.cat.closure == "gradient"
        assert parameter.cat.closure == "parameter"
        assert gradient.cat.compute_level == parameter.cat.compute_level == "cpp_kernel"
        assert gradient.cat.active_ratio == parameter.cat.active_ratio == 0.5
        assert gradient.cat.estimator["lowrank"]["r_max"] == 16
        assert gradient.cat.warmup_steps == 32
        assert gradient.training.epochs == 10 and gradient.training.max_steps == 0
        assert gradient.data == parameter.data
        assert gradient.model == parameter.model
        assert gradient.training == parameter.training
        assert gradient.optimizer == parameter.optimizer
        assert gradient.use_case == parameter.use_case
        assert gradient.cat.estimator == parameter.cat.estimator
        assert gradient.cat.distribution == parameter.cat.distribution
        assert gradient.cat.warmup_steps == parameter.cat.warmup_steps
    assert len(names) == 3

EXPECTED_COUNTS = {
    "bert_glue_full": 72,
    "bert_glue_houlsby_peft": 288,
    "transformer_wikitext2": 117,
    "moe_wikitext2": 117,
    "cifar10_kd": 69,
    "cifar10_loss_sampling": 48,
    "federated_cifar10_resnet18": 24,
    "synthetic_binary_vqc120": 18,
    "movielens_dlrm": 18,
}
EXPECTED_CARDS = {
    "bert_glue_full": "bert_glue_full",
    "bert_glue_houlsby_peft": "bert_glue_houlsby_peft",
    "transformer_wikitext2": "transformer_wikitext2",
    "moe_wikitext2": "moe_wikitext2",
    "cifar10_kd": "cifar10_kd",
    "cifar10_loss_sampling": "cifar10_loss_sampling",
    "federated_cifar10_resnet18": "federated_cifar10_resnet18",
    "synthetic_binary_vqc120": "synthetic_binary_vqc120",
}
EXECUTION_NOTEBOOK_FAMILIES = {
    "bert_glue_full": "bert_glue_full",
    "bert_glue_houlsby_peft": "bert_glue_houlsby_peft",
    "cifar10_kd": "cifar10_kd",
    "cifar10_loss_sampling": "cifar10_loss_sampling",
    "fashion_linear": "fashion_linear",
    "federated_cifar10_resnet18": "federated_cifar10_resnet18",
    "moe_wikitext2": "moe_wikitext2",
    "synthetic_binary_vqc120": "synthetic_binary_vqc120",
    "transformer_wikitext2": "transformer_wikitext2",
    "mnist/linear": "linear_mnist",
}


def _notebook_execution_paths(repository_root: Path, notebook_name: str) -> list[str]:
    notebook = json.loads(
        (repository_root / f"notebooks/use_cases/{notebook_name}.ipynb").read_text(
            encoding="utf-8"
        )
    )
    assignment_name = "EXECUTION_TOMLS" if any(
        "EXECUTION_TOMLS = [" in line
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for line in cell["source"]
    ) else "TOMLS"
    execution_source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        and any(f"{assignment_name} = [" in line for line in cell["source"])
    )
    execution_block = execution_source.split(f"{assignment_name} = [", 1)[1].split("]", 1)[0]
    return re.findall(r"'([^']+experiment\.toml)'", execution_block)


def test_fashion_convnet_natural_lre_and_channel_controls(repository_root: Path) -> None:
    """Natural LRE rows preserve the matched channel controls for all three seeds."""

    root = repository_root / "configs/paper-suite/fashion_convnet"
    names: set[str] = set()
    for seed in range(3):
        natural = load_and_validate_config(
                                          root / "cat_ar0p5_lre_random_natural_component_gradient_cpp"
                                          / f"seed{seed}" / "experiment.toml"
                                          )
        channel = load_and_validate_config(root / "cat_ar0p5_lre_random_gradient_cpp" / f"seed{seed}" / "experiment.toml")
        assert natural.experiment.name == f"fashion_convnet_cat_ar0p5_lre_random_natural_component_gradient_cpp_seed{seed}"
        names.add(natural.experiment.name)
        assert natural.experiment.seed == channel.experiment.seed == seed
        assert natural.experiment.device == channel.experiment.device == "cuda"
        assert natural.use_case.name == natural.use_case.protocol_id == "fashion_convnet"
        assert natural.data.dataset == "FashionMNIST" and natural.data.batch_size == 256
        assert natural.model.name == "convnet_16_32_64"
        assert natural.training.epochs == 20 and natural.training.max_steps == 0
        assert natural.optimizer.rule == "sgd" and natural.optimizer.learning_rate == 0.05
        assert natural.cat is not None and channel.cat is not None
        assert natural.cat.selector == {"name": "random_sparse_architectural", "unit": "convnet_natural_component"}
        assert channel.cat.selector == {"name": "random_sparse_architectural", "unit": "conv_out_channel"}
        assert natural.cat.closure == channel.cat.closure == "gradient"
        assert natural.cat.compute_level == channel.cat.compute_level == "cpp_kernel"
        assert natural.cat.active_ratio == channel.cat.active_ratio == 0.5
        assert natural.cat.distribution["name"] == "gaussian_mvn"
        assert natural.cat.estimator["name"] == "lowrank_diagonal"
        assert natural.cat.estimator["lowrank"]["r_max"] == 16
        assert natural.cat.warmup_steps == 32
        assert natural.data == channel.data and natural.model == channel.model
        assert natural.training == channel.training and natural.optimizer == channel.optimizer
        assert natural.use_case == channel.use_case
        assert natural.cat.estimator == channel.cat.estimator
        assert natural.cat.distribution == channel.cat.distribution
        assert natural.cat.warmup_steps == channel.cat.warmup_steps
        for level in ("cpp", "tensor"):
            parameter = load_and_validate_config(root / f"cat_ar0p5_lre_random_parameter_{level}" / f"seed{seed}" / "experiment.toml")
            assert parameter.experiment.seed == seed and parameter.cat is not None
            assert parameter.cat.selector == channel.cat.selector
            assert parameter.cat.closure == "parameter"
            assert parameter.cat.compute_level == ("cpp_kernel" if level == "cpp" else "tensor")
    assert len(names) == 3


def test_cifar10_kd_notebook_runs_teachers_before_consumers(repository_root: Path) -> None:
    """The connected notebook produces each teacher before binding KD consumers."""

    paths = _notebook_execution_paths(repository_root, "cifar10_kd")
    teacher_positions = [index for index, path in enumerate(paths) if "/teacher_prerequisite/" in path]
    consumer_positions = [index for index, path in enumerate(paths) if "/kd_" in path]
    assert len(paths) == 69
    assert teacher_positions == [0, 1, 2]
    assert max(teacher_positions) < min(consumer_positions)


def test_cifar_notebook_execution_lists_are_complete_and_unique(repository_root: Path) -> None:
    """Both CIFAR notebooks name every current config exactly once."""

    for family in ("cifar10_kd", "cifar10_loss_sampling"):
        paths = _notebook_execution_paths(repository_root, family)
        expected = sorted(
            path.relative_to(repository_root).as_posix()
            for path in (repository_root / "configs/paper-suite" / family).rglob("experiment.toml")
        )
        assert set(paths) == set(expected)
        assert len(paths) == len(expected) == len(set(paths))
        assert all((repository_root / path).is_file() for path in paths)


def test_execution_notebooks_cover_each_current_configuration_once(repository_root: Path) -> None:
    """Every execution notebook exposes its complete current paper-suite tree."""

    for notebook_name, family in EXECUTION_NOTEBOOK_FAMILIES.items():
        paths = _notebook_execution_paths(repository_root, notebook_name)
        expected = sorted(
            path.relative_to(repository_root).as_posix()
            for path in (repository_root / "configs/paper-suite" / family).rglob("experiment.toml")
        )
        assert set(paths) == set(expected), notebook_name
        assert len(paths) == len(expected) == len(set(paths)), notebook_name
        assert all((repository_root / path).is_file() for path in paths), notebook_name


def test_moe_paper_schedule_values_match_closed_draw_laws() -> None:
    """MoE paper schedule values match the global and stratified route families."""

    root = Path("configs/paper-suite/moe_wikitext2")
    rows = sorted(root.rglob("experiment.toml"))
    expert_rows = [tomllib.loads(path.read_text(encoding="utf-8")) for path in rows if "selector" in path.read_text(encoding="utf-8")]
    values = [row["CAT"]["selector"].get("schedule") for row in expert_rows if row.get("CAT", {}).get("selector", {}).get("schedule") is not None]
    assert len(values) == 81
    assert values.count("global") == 66
    assert values.count("stratified") == 15
EXPECTED_TRANSFORMER_WIKITEXT2_CONDITIONS = {
    "baseline_cpp",
    "baseline_torch",
    "cat_all_active_lre_random_gradient_cpp",
    "cat_ar0p01_lre_random_gradient_cpp",
    "cat_ar0p1_lre_max_var_gradient_cpp",
    "cat_ar0p1_lre_min_var_gradient_cpp",
    "cat_ar0p1_lre_r16_random_gradient_cpp",
    "cat_ar0p1_lre_r2_random_gradient_cpp",
    "cat_ar0p1_lre_r4_random_gradient_cpp",
    "cat_ar0p1_lre_r8_random_gradient_cpp",
    "cat_ar0p1_lre_random_gradient_attention_head_cpp_kernel",
    "cat_ar0p1_lre_random_gradient_attention_head_tensor",
    "cat_ar0p1_lre_random_gradient_cpp",
    "cat_ar0p1_lre_random_gradient_cpp_kernel",
    "cat_ar0p1_lre_random_gradient_dense",
    "cat_ar0p1_lre_random_gradient_tensor",
    "cat_ar0p1_lre_random_parameter_ffn_block_cpp_kernel",
    "cat_ar0p1_lre_random_parameter_ffn_block_tensor",
    "cat_ar0p1_lre_random_sparse_architectural_gradient_cpp",
    "cat_ar0p1_zero_random_gradient_cpp",
    "cat_ar0p2_lre_random_gradient_cpp",
    "cat_ar0p5_lre_random_gradient_cpp",
    "cat_ar0p75_lre_random_gradient_cpp",
    "cat_ar0p9_lre_random_gradient_cpp",
    "cat_ar0p99_lre_random_gradient_cpp",
    "cat_ar0p25_lre_random_gradient_cpp",
    "dense_conditional_adam",
    "lr_0p0001_baseline_cpp",
    "lr_0p0001_baseline_torch",
    "lr_0p001_baseline_cpp",
    "lr_0p001_baseline_torch",
    "lr_0p001_cat_ar0p01_lre_random_gradient_cpp",
    "lr_0p001_cat_ar0p01_zero_random_gradient_cpp",
    "lr_0p01_baseline_cpp",
    "lr_0p01_baseline_torch",
    "lr_0p01_cat_ar0p01_lre_random_gradient_cpp",
    "lr_0p01_cat_ar0p01_zero_random_gradient_cpp",
    "lr_0p1_cat_ar0p01_lre_random_gradient_cpp",
    "lr_0p1_cat_ar0p01_zero_random_gradient_cpp",
}
EXPECTED_MOE_WIKITEXT2_CONDITIONS = {
    "baseline_cpp",
    "baseline_torch",
    "cat_all_active_lre_random_gradient_cpp",
    "cat_ar0p01_lre_random_gradient_cpp",
    "cat_ar0p1_lre_random_gradient_cpp",
    "cat_ar0p2_lre_random_gradient_cpp",
    "cat_ar0p9_lre_random_gradient_cpp",
    "cat_ar0p99_lre_random_gradient_cpp",
    "cat_ar0p25_lre_random_gradient_cpp",
    "cat_ar0p5_lre_max_var_gradient_cpp",
    "cat_ar0p5_lre_min_var_gradient_cpp",
    "cat_ar0p5_lre_r16_random_gradient_cpp",
    "cat_ar0p5_lre_r2_random_gradient_cpp",
    "cat_ar0p5_lre_r4_random_gradient_cpp",
    "cat_ar0p5_lre_r8_random_gradient_cpp",
    "cat_ar0p5_lre_random_attention_head_gradient_cpp_kernel",
    "cat_ar0p5_lre_random_gradient_cpp",
    "cat_ar0p5_lre_random_gradient_cpp_kernel",
    "cat_ar0p5_lre_random_gradient_tensor",
    "cat_ar0p5_lre_random_parameter_cpp_kernel",
    "cat_ar0p5_lre_random_parameter_tensor",
    "cat_ar0p5_lre_random_sparse_architectural_gradient_cpp",
    "cat_ar0p5_zero_random_gradient_cpp",
    "cat_ar0p75_lre_random_gradient_cpp",
    "cat_ar0p75_lre_random_parameter_cpp_kernel",
    "cat_ar0p75_lre_random_parameter_tensor",
    "dense_conditional_adam",
    "lr_0p0001_baseline_cpp",
    "lr_0p0001_baseline_torch",
    "lr_0p001_baseline_cpp",
    "lr_0p001_baseline_torch",
    "lr_0p001_cat_ar0p5_lre_random_gradient_cpp",
    "lr_0p001_cat_ar0p5_zero_random_gradient_cpp",
    "lr_0p01_baseline_cpp",
    "lr_0p01_baseline_torch",
    "lr_0p01_cat_ar0p5_lre_random_gradient_cpp",
    "lr_0p01_cat_ar0p5_zero_random_gradient_cpp",
    "lr_0p1_cat_ar0p5_lre_random_gradient_cpp",
    "lr_0p1_cat_ar0p5_zero_random_gradient_cpp",
}


def _doc(path):
    with path.open("rb") as f:
        return tomllib.load(f)


def _assert_closed_seeded_inventory(
    root: Path,
    expected_conditions: set[str],
    expected_experiment_tomls: int,
) -> None:
    assert {path.name for path in root.iterdir() if path.is_dir()} == expected_conditions
    assert len(list(root.rglob("experiment.toml"))) == expected_experiment_tomls
    for condition_name in expected_conditions:
        condition = root / condition_name
        assert {path.name for path in condition.iterdir() if path.is_dir()} == {
            "seed0",
            "seed1",
            "seed2",
        }
        for seed in range(3):
            assert {path.name for path in (condition / f"seed{seed}").iterdir()} == {
                "experiment.toml",
            }


def test_repaired_family_inventory_has_the_closed_expected_size(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite"
    counts = {f: len(list((root / f).rglob("experiment.toml"))) for f in EXPECTED_COUNTS}
    assert counts == EXPECTED_COUNTS


def test_active_paper_inventory_omits_schema_tags(repository_root: Path) -> None:
    """Every active paper experiment uses the current untagged TOML shape."""

    paths = (repository_root / "configs/paper-suite").rglob("experiment.toml")
    assert all("schema_version" not in _doc(path) for path in paths)


def test_quantum_vqc_inventory_contains_full_active_and_matched_sparse_controls(
    repository_root: Path,
) -> None:
    """The core VQC inventory contains the full, all-active, Zero and LRE conditions."""

    root = repository_root / "configs/paper-suite/quantum_vqc"
    expected = {
        "baseline_full_parameter_shift",
        "cat_ar1p0_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p1_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p05_zero_random_sparse_architectural_quantum_parameter_gradient_dense",
        "cat_ar0p05_gaussian_lre_random_sparse_architectural_quantum_parameter_gradient_dense",
    }
    assert {path.name for path in root.iterdir() if path.is_dir()} == expected
    for base in expected:
        condition = root / base
        assert {path.name for path in condition.iterdir() if path.is_dir()} == {"seed0", "seed1", "seed2"}
        for seed in range(3):
            document = _doc(condition / f"seed{seed}" / "experiment.toml")
            assert document["experiment"]["seed"] == seed
            assert document["data"]["dataset"] == "TwoMoonsVQC252"
            if base == "baseline_full_parameter_shift":
                assert document["CAT"] == {"enabled": False}
                assert document["control"]["kind"] == "full_exact"
                continue
            cat = document["CAT"]
            assert cat["enabled"] is True
            assert cat["selector"] == {"name": "random_sparse_architectural", "unit": "quantum_parameter"}
            assert cat["closure"] == "gradient"
            assert cat["compute_level"] == "dense"
            expected_count = 252 if "ar1p0" in base else 26 if "ar0p1" in base else 13
            assert cat["active_count"] == expected_count
            expected_estimator = "lowrank_diagonal" if "gaussian_lre" in base else "zero"
            assert cat["estimator"]["name"] == expected_estimator


def test_active_federated_paper_rows_do_not_use_unsupported_max_var(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/federated_cifar10_resnet18"
    assert not [
        path for path in root.rglob("*.toml") if any("max_var" in part for part in path.parts)
    ]


def test_active_federated_paper_rows_use_full_exact_control_and_rank_sixteen(
    repository_root: Path,
) -> None:
    root = repository_root / "configs/paper-suite/federated_cifar10_resnet18"
    for path in root.rglob("experiment.toml"):
        document = _doc(path)
        cat = document.get("CAT", {})
        if not cat.get("enabled", False):
            assert document["control"]["kind"] == "full_exact"
        elif cat["estimator"]["name"] == "lowrank_diagonal":
            assert cat["estimator"]["lowrank"]["r_max"] == 16


def test_cifar10_kd_workbook_ten_percent_lre_uses_conditional_adam(
    repository_root: Path,
) -> None:
    for objective_prefix in ("kd", "no_kd"):
        root = repository_root / "configs/paper-suite/cifar10_kd"
        for seed in range(3):
            document = _doc(
                root
                / f"{objective_prefix}_cat_ar0p1_lre_random_gradient_cpp"
                / f"seed{seed}"
                / "experiment.toml"
            )
            assert document["optimizer"]["rule"] == "conditional_adam"
            zero = _doc(
                root
                / f"{objective_prefix}_cat_ar0p1_zero_random_gradient_cpp"
                / f"seed{seed}"
                / "experiment.toml"
            )
            assert zero["optimizer"]["rule"] == "adamw"


def test_active_movielens_paper_inventory_is_closed(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/movielens_dlrm"
    expected = {
        "baseline_full_update",
        "cat_ar1p0_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p5_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p25_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p25_zero_random_sparse_architectural_embedding_dimension_tile_none_dense",
        "cat_ar0p125_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense",
    }
    assert {path.name for path in root.iterdir() if path.is_dir()} == expected
    ratios = set()
    for base in expected:
        condition = root / base
        assert {path.name for path in condition.iterdir() if path.is_dir()} == {
            "seed0",
            "seed1",
            "seed2",
        }
        for seed in range(3):
            files = {path.name for path in (condition / f"seed{seed}").iterdir()}
            assert files == {"experiment.toml"}
            document = _doc(condition / f"seed{seed}" / "experiment.toml")
            assert document["experiment"]["seed"] == seed
            assert document["data"]["dataset"] == "MovieLens100K"
            assert "schema_version" not in document
            assert "measurement" not in document
            if document.get("CAT", {}).get("enabled", True):
                ratios.add(document["CAT"]["active_ratio"])
                assert document["CAT"]["selector"]["name"] == "random_sparse_architectural"
                assert document["CAT"]["selector"]["unit"] == "embedding_dimension_tile"
                assert document["CAT"]["closure"] == "None"
                assert document["CAT"]["compute_level"] == "dense"
            else:
                assert document["control"]["kind"] == "full_exact"
    assert ratios == {1.0, 0.5, 0.25, 0.125}


def test_active_transformer_wikitext2_paper_inventory_is_closed(
    repository_root: Path,
) -> None:
    _assert_closed_seeded_inventory(
        repository_root / "configs/paper-suite/transformer_wikitext2",
        EXPECTED_TRANSFORMER_WIKITEXT2_CONDITIONS,
            117,
    )


def test_active_moe_wikitext2_paper_inventory_is_closed(repository_root: Path) -> None:
    _assert_closed_seeded_inventory(
        repository_root / "configs/paper-suite/moe_wikitext2",
        EXPECTED_MOE_WIKITEXT2_CONDITIONS,
        117,
    )

    assert not [
        path
        for path in (repository_root / "configs/paper-suite/moe_wikitext2").rglob("experiment.toml")
        if "attention_head" in path.as_posix() and "tensor" in path.as_posix()
    ]


def test_wikitext2_gradient_and_parameter_closure_ratio_inventory_is_literal(
    repository_root: Path,
) -> None:
    """Transformer and MoE paper rows keep their admitted closure and ratio sets."""

    expected = {
        "transformer_wikitext2": {
            "gradient": {0.01, 0.1, 0.2, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0},
            "parameter": {0.1},
        },
        "moe_wikitext2": {
            "gradient": {0.01, 0.1, 0.2, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0},
            "parameter": {0.5, 0.75},
        },
    }
    for family, closure_ratios in expected.items():
        observed: dict[str, set[float]] = {"gradient": set(), "parameter": set()}
        for path in (repository_root / "configs/paper-suite" / family).rglob("experiment.toml"):
            config = load_and_validate_config(path)
            if config.cat is None:
                continue
            closure = str(config.cat.closure)
            if closure in observed and config.cat.active_ratio is not None:
                observed[closure].add(float(config.cat.active_ratio))
        assert observed == closure_ratios


def test_active_bert_glue_full_has_no_min_var_rows(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/bert_glue_full"
    assert not [path for path in root.rglob("experiment.toml") if "min_var" in path.as_posix()]


def test_bert_glue_conditional_adam_and_variance_inventory_is_explicit(repository_root: Path) -> None:
    root = repository_root / "configs/paper-suite/bert_glue_full"
    checked = {"max_var": 0, "dense": 0, "all_active": 0, "sparse": 0}
    for path in root.rglob("experiment.toml"):
        config = load_and_validate_config(path)
        name = path.parent.parent.name
        if "max_var" in name:
            checked["max_var"] += 1
            assert config.optimizer.rule == "conditional_adam"
            assert config.cat is not None and config.cat.selector["name"] == "max_var"
        if "dense_conditional_adam" in name:
            checked["dense"] += 1
            assert config.cat is None
            assert config.optimizer.rule == "conditional_adam"
        if "cat_all_active" in name:
            checked["all_active"] += 1
            assert config.cat is not None and config.cat.active_ratio == 1.0
            assert config.optimizer.rule == "conditional_adam"
        if "cat_ar0p1_lre_" in name and "max_var" not in name:
            checked["sparse"] += 1
            assert config.optimizer.rule in {"adamw", "conditional_adam"}
    assert all(value > 0 for value in checked.values())

    source = (repository_root / "src/experiments/workloads/glue.py").read_text(encoding="utf-8")
    assert "request_conditional_variance" in source
    assert "conditional_variance" in source
    assert "covariance_qualification" not in source


def test_cifar10_kd_has_disabled_conditional_adam_controls(repository_root: Path) -> None:
    for condition, objective in {
        "no_kd_dense_conditional_adam": "supervised",
        "kd_dense_conditional_adam": "knowledge_distillation",
    }.items():
        for seed in range(3):
            document = _doc(
                repository_root
                / "configs/paper-suite/cifar10_kd"
                / condition
                / f"seed{seed}"
                / "experiment.toml"
            )
            assert document["experiment"]["seed"] == seed
            assert document["CAT"]["enabled"] is False
            assert document["optimizer"]["rule"] == "conditional_adam"
            assert document["protocol"]["objective"] == objective


def test_repaired_family_rows_use_protocol_cards_not_generic_mnist_fields(
    repository_root: Path,
) -> None:
    root = repository_root / "configs/paper-suite"
    for family, card in EXPECTED_CARDS.items():
        for path in (root / family).rglob("*.toml"):
            document = load_and_validate_config(path)
            assert document.protocol.values["card_id"] == card
            if family not in {"cifar10_kd", "cifar10_loss_sampling"}:
                assert document.model.input_dim != 784


def test_kd_consumers_require_notebook_bound_exact_teacher_snapshot(repository_root: Path) -> None:
    for path in (repository_root / "configs/paper-suite/cifar10_kd").rglob("*.toml"):
        config = load_and_validate_config(path)
        if config.protocol.values["objective"] == "knowledge_distillation":
            assert "teacher_snapshot_sha256" not in config.protocol.values
            assert "teacher_snapshot_path" not in config.protocol.values
    code = (repository_root / "notebooks/use_cases/cifar10_kd.ipynb").read_text(encoding="utf-8")
    assert "teacher_snapshot" in code
    assert "producer_resolved_toml_sha256" in code
    assert "teacher_final_snapshot" in code
    assert "_validate_vision_snapshot_index" in code
    assert "teacher_final.pt" not in code
    assert "latest" not in code.lower()


def test_active_paper_configs_do_not_carry_product_measurement_tables(repository_root: Path) -> None:
    for path in (repository_root / "configs").rglob("experiment.toml"):
        assert "measurement" not in _doc(path)
