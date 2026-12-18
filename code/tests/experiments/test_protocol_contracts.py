"""Executable protocol cards and post-construction support-plan ownership."""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import pytest
import experiments.runner as runner
import experiments.config as schema
from experiments.protocols import ProtocolCard, TARGET_PROTOCOL_IDS
from experiments.protocols import ProtocolCardError, _plain
from experiments.metrics.federated_bytes import FederatedByteCounter

current_ROOT = Path("configs/test-suite")
BERT_GLUE_FULL_CONFIG = current_ROOT / "bert_glue_full/reference_condition/experiment.toml"

TARGET_CONFIGS = tuple(
    sorted(
        p
        for p in Path("configs/test-suite").rglob("*.toml")
        if any(
            x in p.parts
            for x in (
                "bert_glue_full",
                "bert_glue_houlsby_peft",
                "transformer_wikitext2",
                "moe_wikitext2",
                "cifar10_kd",
                "cifar10_loss_sampling",
                "federated_cifar10",
                "synthetic_binary_vqc120",
            )
        )
    )
)




def test_experiment_schema_is_one_public_surface() -> None:
    assert schema.ResolvedConfig is runner.ResolvedConfig
    assert callable(schema.load_and_validate_config)



def test_special_control_protocol_map_is_closed() -> None:
    expected = {
        "full_exact": frozenset(
            {
                "quantum_vqc_vine_252",
                "student_mnist49",
                "synthetic_gradient_quadratic",
                "synthetic_gradient_toeplitz",
                "synthetic_gradient_variance",
                "synthetic_heavy_tail_copula",
                "twomoons_vqc252",
                "vine_d8_synthetic",
                "federated_cifar10_resnet18",
                "movielens_dlrm",
            }
        ),
        "producer": frozenset({"heldout_linear_mnist"}),
        "teacher_prerequisite": frozenset({"cifar10_kd"}),
    }

    actual = {
        kind: schema._CONTROL_PROTOCOLS[kind]
        for kind in ("full_exact", "producer", "teacher_prerequisite")
    }

    assert actual == expected
def test_target_reference_configs_have_exact_protocol_cards() -> None:
    for path in TARGET_CONFIGS:
        config = schema.load_and_validate_config(path)
        assert config.use_case.protocol_id in TARGET_PROTOCOL_IDS
        assert config.protocol.values["card_id"] == config.use_case.protocol_id
        assert len(config.protocol.digest) == 64


def test_protocol_card_digest_rejects_non_string_keys_and_iterables() -> None:
    """Protocol identity rejects colliding keys and unsupported iterable values."""
    with pytest.raises(ProtocolCardError, match="keys must be strings"):
        ProtocolCard("bert_glue_full", {1: "integer"}, "0" * 64)
    with pytest.raises(ProtocolCardError, match="unsupported value type"):
        ProtocolCard("bert_glue_full", {"value": iter([1])}, "0" * 64)
    with pytest.raises(ProtocolCardError, match="protocol keys must be strings"):
        _plain({1: "integer", "1": "string"})
    with pytest.raises(ProtocolCardError, match="unsupported value type"):
        _plain({"value": iter([1])})


@pytest.mark.parametrize("value", [True, False, 1.5, "1"])
def test_federated_checkpoint_rejects_non_integer_counters(value: object) -> None:
    counter = FederatedByteCounter()

    with pytest.raises(ValueError, match="checkpoint counts must be exact non-negative integers"):
        counter.checkpoint(
            checkpoint_id="checkpoint-1",
            completed_rounds=value,
            completed_steps=1,
        )


def test_federated_checkpoint_preserves_valid_integer_counters() -> None:
    counter = FederatedByteCounter()

    row = counter.checkpoint(
        checkpoint_id="checkpoint-1",
        completed_rounds=2,
        completed_steps=32,
    )

    assert row["completed_rounds"] == 2
    assert row["completed_steps"] == 32


def test_protocol_revision_mismatch_fails_before_support_resolution() -> None:
    path = BERT_GLUE_FULL_CONFIG
    document = deepcopy(runner.resolve_extends(path, runner.load_toml(path)))
    document["protocol"]["dataset_revision"] = "wrong"
    with pytest.raises(runner.ConfigError, match="protocol.dataset_revision"):
        runner.validate_resolved_config(document, source_config=path)


def test_target_protocol_model_card_does_not_require_global_long_form_fields() -> None:
    path = BERT_GLUE_FULL_CONFIG
    document = deepcopy(runner.resolve_extends(path, runner.load_toml(path)))
    document["model"] = {"name": "compact_bert_byte_sst2"}
    config = runner.validate_resolved_config(document, source_config=path)
    assert config.model == schema.ModelConfig("compact_bert_byte_sst2", None, None, None, None, None)


def test_target_protocol_model_card_rejects_unknown_fields() -> None:
    path = BERT_GLUE_FULL_CONFIG
    document = deepcopy(runner.resolve_extends(path, runner.load_toml(path)))
    document["model"] = {"name": "compact_bert_byte_sst2", "layers": 12}
    with pytest.raises(runner.ConfigError, match="model contains unknown key"):
        runner.validate_resolved_config(document, source_config=path)


def test_target_protocol_model_card_preserves_only_explicit_fields() -> None:
    path = Path(
        "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml"
    )
    document = deepcopy(runner.resolve_extends(path, runner.load_toml(path)))
    document["model"] = {"name": "vqc120"}
    config = runner.validate_resolved_config(document, source_config=path)
    assert config.quantum.shots_per_expectation == 1000
    assert config.model == schema.ModelConfig("vqc120", None, None, None, None, None)
