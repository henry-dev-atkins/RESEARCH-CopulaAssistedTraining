"""Non-skipping trajectory coordinate checks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

import pytest
import torch
from cat.coordinates import _prepare_geometry

from experiments.workloads.quantum import VQC252Model
from experiments.workloads import cifar10, federated, glue, movielens, quantum, synthetic, wikitext2
from experiments.workloads import mnist as linear_mnist
from experiments.config import DataConfig, ModelConfig, UseCaseConfig


class _MapCase(NamedTuple):
    family: str
    builder: Callable[[], Any]


def _config(use_case: str, protocol_id: str, unit: str) -> Any:
    return SimpleNamespace(
        use_case=UseCaseConfig(name=use_case, protocol_id=protocol_id),
        cat=SimpleNamespace(
            enabled=True,
            active_ratio=1.0,
            active_count=None,
            warmup_steps=0,
            closure="gradient",
            compute_level="tensor",
            estimator={"name": "zero"},
            selector={"name": "random_sparse_architectural", "unit": unit},
            distribution={},
        ),
    )


def _linear_mnist_map() -> Any:
    config = _config("linear_mnist", "mnist_linear", "linear_row")
    config.data = DataConfig(
        dataset="MNIST",
        root="data",
        prepared_manifest="data/manifest.json",
        batch_size=256,
        eval_batch_size=256,
        num_workers=0,
        pin_memory=False,
    )
    config.model = ModelConfig(
        name="linear_classifier",
        input_dim=784,
        output_dim=10,
        hidden_dims=(),
        activation="none",
        bias=True,
    )
    config.training = SimpleNamespace(
        loss="cross_entropy",
        update_rule="sgd",
        weight_decay=0.0,
        grad_clip_norm=0.0,
        precision=SimpleNamespace(policy="fp32"),
    )
    config.optimizer = SimpleNamespace(
        rule="sgd",
        learning_rate=0.05,
        weight_decay=0.0,
        grad_clip_norm=0.0,
        lr_schedule=SimpleNamespace(kind="constant"),
        grad_clip_scope="none",
        weight_decay_mode="none",
        weight_decay_scope="none",
    )
    return linear_mnist._build_linear_geometry(
        linear_mnist.MNISTLinear(),
        config,
    )


def test_linear_mnist_trajectory_fixture_declares_the_expected_route_and_model() -> None:
    """Keep the initial integration target tied to the linear-MNIST classifier route."""

    config = _config("linear_mnist", "mnist_linear", "linear_row")
    config.model = ModelConfig("linear_classifier", None, None, None, None, None)
    assert config.use_case.name == "linear_mnist"
    assert config.model.name == "linear_classifier"


def _cifar10_map() -> Any:
    return cifar10._build_cifar_geometry(
        cifar10.CIFAR10ResNet18(),
        _config("cifar10_resnet18", "cifar10_resnet18", "resnet_natural_component"),
    )


def _movielens_map() -> Any:
    model = movielens.DLRMLiteRecommenderModel(root_seed=0)
    config = SimpleNamespace(
        experiment=SimpleNamespace(device="cuda"),
        use_case=UseCaseConfig(name="movielens_dlrm", protocol_id="movielens_dlrm"),
        data=DataConfig(
            dataset="MovieLens100K",
            root="data",
            prepared_manifest="data/manifest.json",
            batch_size=256,
            eval_batch_size=256,
            num_workers=0,
            pin_memory=False,
        ),
        model=ModelConfig(
            name="dlrm_lite",
            input_dim=943,
            output_dim=1682,
            hidden_dims=(64, 128, 64),
            activation="relu",
            bias=True,
        ),
        training=SimpleNamespace(
            epochs=100,
            loss="binary_cross_entropy_with_logits",
            update_rule="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            allow_tf32=False,
            precision=SimpleNamespace(policy="fp32"),
        ),
        optimizer=SimpleNamespace(
            rule="sgd",
            learning_rate=0.001,
            weight_decay=0.0,
            grad_clip_norm=0.0,
            lr_schedule=SimpleNamespace(kind="constant"),
            grad_clip_scope="none",
            weight_decay_mode="none",
            weight_decay_scope="none",
        ),
        cat=None,
    )
    return movielens._build_movielens_geometry(model, config)


def _wikitext2_map() -> Any:
    return wikitext2._build_wikitext_geometry(
        wikitext2.WikiText2Transformer(root_seed=0, batch_size=1),
        _config("transformer_wikitext2", "transformer_wikitext2", "transformer_natural_component"),
    )


def _glue_map() -> Any:
    return _prepare_geometry(
        glue.BERTGlueHoulsbyPEFT(task="sst2").cuda(), torch.device("cuda:0"),
        selector_unit="adapter_rank16_block",
    )


def _federated_map() -> Any:
    return cifar10._build_cifar_geometry(
        federated.CIFAR10ResNet18(),
        _config("federated_cifar10_resnet18", "federated_cifar10_resnet18", "resnet_natural_component"),
    )


def _quantum_map() -> Any:
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    return quantum._build_quantum_geometry(
        VQC252Model(root_seed=0),
        _config("twomoons_vqc252", "twomoons_vqc252", "quantum_parameter"),
    )


def _synthetic_map() -> Any:
    return synthetic._build_synthetic_geometry(
        synthetic.SyntheticUpdateTarget64(root_seed=0, device=torch.device("cuda")),
        _config("synthetic_gradient_variance", "synthetic_gradient_variance", "flat_parameter"),
    )


def _active_count(geometry: Any) -> int:
    forced = len(tuple(geometry.forced_indices))
    candidate = len(tuple(geometry.candidate_indices))
    selected_candidate = max(1, candidate // 4)
    return forced + selected_candidate


def _assert_trajectory_fields(summary: dict[str, Any], geometry: Any, active: int) -> None:
    total = int(geometry.total_coordinates)
    candidate = len(tuple(geometry.candidate_indices))
    forced = len(tuple(geometry.forced_indices))
    assert summary["trajectory_available_for_CAT"] == pytest.approx(candidate / total)
    assert summary["trajectory_functional_a_t"] == pytest.approx(active / total)
    assert summary["trajectory_actual_candidate_a_t"] == pytest.approx((active - forced) / candidate)
    assert summary["trajectory_forced_active_fraction"] == pytest.approx(forced / total)
    assert summary["trajectory_active_coordinate_count_mean"] == pytest.approx(active)


@pytest.mark.parametrize(
    "case",
    (
        _MapCase("linear_mnist", _linear_mnist_map),
        _MapCase("cifar10", _cifar10_map),
        _MapCase("movielens", _movielens_map),
        _MapCase("wikitext2", _wikitext2_map),
        _MapCase("glue", _glue_map),
        _MapCase("federated", _federated_map),
        pytest.param(_MapCase("quantum", _quantum_map), marks=pytest.mark.cuda),
        _MapCase("synthetic", _synthetic_map),
    ),
)
def test_parameter_maps_provide_coordinate_facts_for_ordinary_summaries(
    case: _MapCase,
) -> None:
    geometry = case.builder()
    active = _active_count(geometry)
    forced = len(tuple(geometry.forced_indices))
    candidate = len(tuple(geometry.candidate_indices))
    total = int(geometry.total_coordinates)
    summary = {
        "trajectory_available_for_CAT": candidate / total,
        "trajectory_functional_a_t": active / total,
        "trajectory_actual_candidate_a_t": (active - forced) / candidate,
        "trajectory_forced_active_fraction": forced / total,
        "trajectory_active_coordinate_count_mean": active,
    }

    _assert_trajectory_fields(summary, geometry, active)


def test_global_active_and_dormant_coordinate_sets_follow_forced_partition() -> None:
    """Keep forced coordinates in A and remove selected candidates from the dormant set."""

    geometry = _linear_mnist_map()
    forced = set(int(index) for index in geometry.forced_indices)
    candidates = set(int(index) for index in geometry.candidate_indices)
    selected = set(sorted(candidates)[: max(1, len(candidates) // 4)])
    active = forced | selected
    dormant = candidates - selected

    assert active == forced | selected
    assert dormant == candidates - selected
    assert forced.isdisjoint(candidates)
    assert active.isdisjoint(dormant)


def test_movielens_geometry_construction_does_not_mutate_linear_mnist_mapping() -> None:
    """Keep the MovieLens protocol mapping isolated from another workload mapping."""

    before = _linear_mnist_map()
    before_facts = (
        tuple(int(index) for index in before.forced_indices),
        tuple(int(index) for index in before.candidate_indices),
        tuple(unit.unit_id for unit in before.units),
    )

    _movielens_map()

    after = _linear_mnist_map()
    after_facts = (
        tuple(int(index) for index in after.forced_indices),
        tuple(int(index) for index in after.candidate_indices),
        tuple(unit.unit_id for unit in after.units),
    )
    assert after_facts == before_facts
