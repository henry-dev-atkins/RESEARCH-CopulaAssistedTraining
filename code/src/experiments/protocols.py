"""Closed protocol-card constants and validation for the supported workloads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping



class ProtocolCardError(ValueError):
    """Raised when a resolved protocol table does not match its closed card."""


GLUE_DATASET = "nyu-mll/glue"
GLUE_REVISION = "cd696e28db6a60fe07ef14fb22f3b8d1b4615671"
GLUE_BERT_CHECKPOINT = "google-bert/bert-base-uncased"
GLUE_BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
GLUE_TASK_PRIMARY_METRICS = {
    "sst2": "validation_accuracy",
    "rte": "validation_accuracy",
    "mrpc": "mrpc_f1",
    "cola": "matthews_correlation",
}
WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"

TARGET_PROTOCOL_IDS = frozenset(
    {
        "bert_glue_full",
        "bert_glue_houlsby_peft",
        "transformer_wikitext2",
        "moe_wikitext2",
        "cifar10_kd",
        "cifar10_loss_sampling",
        "federated_cifar10_resnet18",
        "synthetic_binary_vqc120",
    }
)

ACTIVE_USE_CASE_PROTOCOLS = {
    "bert_glue_full": frozenset({"bert_glue_full"}),
    "bert_glue_houlsby_peft": frozenset({"bert_glue_houlsby_peft"}),
    "cifar10_kd": frozenset({"cifar10_kd"}),
    "cifar10_loss_sampling": frozenset({"cifar10_loss_sampling"}),
    "cifar10_resnet18": frozenset({"cifar10_resnet18"}),
    "fashion_convnet": frozenset({"fashion_convnet"}),
    "fashion_linear": frozenset({"fashion_linear"}),
    "fashion_mlp": frozenset({"fashion_mlp"}),
    "federated_cifar10_resnet18": frozenset({"federated_cifar10_resnet18"}),
    "heldout_linear_mnist": frozenset({"heldout_linear_mnist"}),
    "linear_mnist": frozenset({"mnist_linear"}),
    "mnist_convnet": frozenset({"mnist_convnet"}),
    "mnist_mlp": frozenset({"mnist_mlp"}),
    "moe_wikitext2": frozenset({"moe_wikitext2"}),
    "movielens_dlrm": frozenset({"movielens_dlrm"}),
    "quantum_vqc_vine_252": frozenset({"quantum_vqc_vine_252"}),
    "student_mnist49": frozenset({"student_mnist49"}),
    "synthetic_binary_vqc120": frozenset({"synthetic_binary_vqc120"}),
    "synthetic_gradient": frozenset({"synthetic_gradient_quadratic", "synthetic_gradient_toeplitz", "synthetic_gradient_variance"}),
    "synthetic_heavy_tail_copula": frozenset({"synthetic_heavy_tail_copula"}),
    "transformer_wikitext2": frozenset({"transformer_wikitext2"}),
    "quantum_vqc": frozenset({"twomoons_vqc252"}),
    "vine_d8_synthetic": frozenset({"vine_d8_synthetic"}),
}

ACTIVE_CONTROL_PROTOCOLS = {
    "baseline_torch": frozenset(protocol_id for protocols in ACTIVE_USE_CASE_PROTOCOLS.values() for protocol_id in protocols),
    "baseline_cpp": frozenset({"mnist_linear", "mnist_mlp", "fashion_linear", "fashion_mlp", "mnist_convnet", "fashion_convnet", "cifar10_resnet18", "transformer_wikitext2", "moe_wikitext2", "cifar10_kd", "cifar10_loss_sampling"}),
    "full_exact": frozenset({"quantum_vqc_vine_252", "student_mnist49", "synthetic_gradient_quadratic", "synthetic_gradient_toeplitz", "synthetic_gradient_variance", "synthetic_heavy_tail_copula", "twomoons_vqc252", "vine_d8_synthetic", "federated_cifar10_resnet18", "movielens_dlrm"}),
    "producer": frozenset({"heldout_linear_mnist"}),
    "teacher_prerequisite": frozenset({"cifar10_kd"}),
}

_TARGET_MODEL_CARD_REQUIRED: dict[str, set[str]] = {
    protocol_id: {"name"} for protocol_id in TARGET_PROTOCOL_IDS
}
_TARGET_MODEL_CARD_OPTIONAL: dict[str, set[str]] = {
    protocol_id: {"activation", "bias", "hidden_dims", "input_dim", "output_dim"}
    for protocol_id in TARGET_PROTOCOL_IDS
}
@dataclass(frozen=True)
class ProtocolCard:
    """One validated family card and its deterministic identity digest."""

    protocol_id: str
    values: Mapping[str, Any]
    digest: str

    def __post_init__(self) -> None:
        """Enforce immutable canonical values and matching identity."""

        if self.protocol_id not in TARGET_PROTOCOL_IDS:
            raise ProtocolCardError(f"unsupported protocol card {self.protocol_id!r}")
        frozen = _freeze_protocol_value(self.values)
        identity = _protocol_identity(_plain(frozen))
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        expected = hashlib.sha256(payload).hexdigest()
        if type(self.digest) is not str or self.digest != expected:
            raise ProtocolCardError("protocol card digest does not match canonical values")
        object.__setattr__(self, "values", frozen)


def _freeze_protocol_value(value: Any) -> Any:
    """Recursively freeze one protocol-card value without changing its data."""

    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ProtocolCardError("protocol keys must be strings")
        return MappingProxyType({key: _freeze_protocol_value(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_protocol_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_protocol_value(item) for item in value)
    return value


def validate_protocol_table(protocol_id: str, table: Mapping[str, Any]) -> ProtocolCard:
    """Validate one target-family ``[protocol]`` table against the SPEC card."""

    if protocol_id not in TARGET_PROTOCOL_IDS:
        raise ProtocolCardError(f"protocol table is not defined for {protocol_id!r}")
    if not isinstance(table, Mapping):
        raise ProtocolCardError("protocol must be a table")
    values = _plain(table)
    if values.get("card_id") != protocol_id:
        raise ProtocolCardError(
            f"protocol.card_id must equal use_case.protocol_id {protocol_id!r}"
        )

    validators = {
        "bert_glue_full": _validate_bert_full,
        "bert_glue_houlsby_peft": _validate_bert_peft,
        "transformer_wikitext2": _validate_transformer,
        "moe_wikitext2": _validate_moe,
        "cifar10_kd": _validate_kd,
        "cifar10_loss_sampling": _validate_loss_sampling,
        "federated_cifar10_resnet18": _validate_federated,
        "synthetic_binary_vqc120": _validate_vqc120,
    }
    validators[protocol_id](values)
    identity = _protocol_identity(values)
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return ProtocolCard(protocol_id, values, hashlib.sha256(payload).hexdigest())


def validate_model_card(
    protocol_id: str,
    table: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a target-family ``[model]`` card without using the old global schema."""

    if protocol_id not in TARGET_PROTOCOL_IDS:
        raise ProtocolCardError(f"model card is not defined for {protocol_id!r}")
    if not isinstance(table, Mapping):
        raise ProtocolCardError("model must be a table")
    values = _plain(table)
    _require_model_keys(
        values,
        required=_TARGET_MODEL_CARD_REQUIRED[protocol_id],
        optional=_TARGET_MODEL_CARD_OPTIONAL[protocol_id],
    )
    name = values["name"]
    if not isinstance(name, str) or not name:
        raise ProtocolCardError("model.name must be a nonempty string")
    for key in ("input_dim", "output_dim"):
        if key in values and (type(values[key]) is not int or values[key] <= 0):
            raise ProtocolCardError(f"model.{key} must be a positive integer")
    if "hidden_dims" in values and not isinstance(values["hidden_dims"], tuple):
        raise ProtocolCardError("model.hidden_dims must be an array")
    if "hidden_dims" in values and any(type(value) is not int or value <= 0 for value in values["hidden_dims"]):
        raise ProtocolCardError("model.hidden_dims must contain positive integers")
    if "bias" in values and not isinstance(values["bias"], bool):
        raise ProtocolCardError("model.bias must be a boolean")
    if "activation" in values and not isinstance(values["activation"], str):
        raise ProtocolCardError("model.activation must be a string")

    return values


def _validate_bert_common(values: Mapping[str, Any], *, peft: bool) -> None:
    """Implement the validate bert common operation for the supplied inputs."""
    required = {
        "card_id",
        "task",
        "dataset_id",
        "dataset_revision",
        "checkpoint",
        "checkpoint_revision",
        "max_sequence_length",
        "padding",
        "head_dropout",
        "class_count",
        "trainable_scope",
        "primary_quality_metric_id",
        "secondary_quality_metric_ids",
    }
    if peft:
        required |= {"adapter_count", "adapter_bottleneck", "adapter_block_size"}
    _require_keys(values, required)
    task = values["task"]
    if task not in GLUE_TASK_PRIMARY_METRICS:
        raise ProtocolCardError("protocol.task must be one of 'sst2', 'mrpc', 'cola' or 'rte'")
    _require_exact(values, "dataset_id", GLUE_DATASET)
    _require_exact(values, "dataset_revision", GLUE_REVISION)
    _require_exact(values, "checkpoint", GLUE_BERT_CHECKPOINT)
    _require_exact(values, "checkpoint_revision", GLUE_BERT_REVISION)
    _require_exact(values, "max_sequence_length", 128)
    _require_exact(values, "padding", "max_length")
    _require_exact(values, "head_dropout", 0.1)
    _require_exact(values, "class_count", 2)
    _require_exact(values, "trainable_scope", "adapters_and_classifier" if peft else "all")
    _require_exact(values, "primary_quality_metric_id", GLUE_TASK_PRIMARY_METRICS[task])
    expected_secondary = (
        ("validation_accuracy", "validation_cross_entropy", "validation_exp_cross_entropy")
        if task in {"mrpc", "cola"}
        else ("validation_cross_entropy", "validation_exp_cross_entropy")
    )
    _require_exact(values, "secondary_quality_metric_ids", expected_secondary)
    if peft:
        _require_exact(values, "adapter_count", 24)
        _require_exact(values, "adapter_bottleneck", 64)
        _require_exact(values, "adapter_block_size", 16)


def _validate_bert_full(values: Mapping[str, Any]) -> None:
    """Implement the validate bert full operation for the supplied inputs."""
    _validate_bert_common(values, peft=False)


def _validate_bert_peft(values: Mapping[str, Any]) -> None:
    """Implement the validate bert peft operation for the supplied inputs."""
    _validate_bert_common(values, peft=True)


def _validate_wikitext_common(values: Mapping[str, Any], *, moe: bool) -> None:
    """Implement the validate wikitext common operation for the supplied inputs."""
    required = {
        "card_id",
        "dataset_id",
        "dataset_config",
        "dataset_revision",
        "train_rows",
        "validation_rows",
        "test_rows",
        "vocabulary_size",
        "sequence_length",
        "d_model",
        "layer_count",
        "head_count",
        "ffn_width",
        "dropout",
        "layernorm_eps",
        "tied_embeddings",
    }
    if moe:
        required |= {"moe_layers", "expert_count", "top_k", "expert_width"}
    _require_keys(values, required)
    exact = {
        "dataset_id": WIKITEXT_DATASET,
        "dataset_config": WIKITEXT_CONFIG,
        "dataset_revision": WIKITEXT_REVISION,
        "train_rows": 36_718,
        "validation_rows": 3_760,
        "test_rows": 4_358,
        "vocabulary_size": 15_000,
        "sequence_length": 128,
        "d_model": 256,
        "layer_count": 6,
        "head_count": 8,
        "ffn_width": 1_024,
        "dropout": 0.1,
        "layernorm_eps": 1e-5,
        "tied_embeddings": True,
    }
    for key, expected in exact.items():
        _require_exact(values, key, expected)
    if moe:
        _require_exact(values, "moe_layers", (3, 6))
        _require_exact(values, "expert_count", 4)
        _require_exact(values, "top_k", 2)
        _require_exact(values, "expert_width", 1_024)


def _validate_transformer(values: Mapping[str, Any]) -> None:
    """Implement the validate transformer operation for the supplied inputs."""
    _validate_wikitext_common(values, moe=False)


def _validate_moe(values: Mapping[str, Any]) -> None:
    """Implement the validate moe operation for the supplied inputs."""
    _validate_wikitext_common(values, moe=True)


def _validate_kd(values: Mapping[str, Any]) -> None:
    """Implement the validate kd operation for the supplied inputs."""
    required = {
        "card_id",
        "objective",
        "student_model",
        "teacher_model",
        "teacher_block_counts",
        "temperature",
        "kd_weight",
        "label_smoothing",
        "teacher_epochs",
        "teacher_batch_size",
    }
    optional = {"teacher_path", "teacher_sha256"}
    _require_keys(values, required, optional)
    if values["objective"] not in {"supervised", "knowledge_distillation"}:
        raise ProtocolCardError("protocol.objective must be supervised or knowledge_distillation")
    exact = {
        "student_model": "cifar_resnet18",
        "teacher_model": "cifar_resnet34",
        "teacher_block_counts": (3, 4, 6, 3),
        "temperature": 4.0,
        "kd_weight": 0.5,
        "label_smoothing": 0.1,
        "teacher_epochs": 200,
        "teacher_batch_size": 512,
    }
    for key, expected in exact.items():
        _require_exact(values, key, expected)
    if values["objective"] == "knowledge_distillation":
        # Paper TOMLs are intentionally producer-independent.  The use-case
        # notebook binds the exact same-seed teacher path and digests only
        # after the prerequisite trajectory has completed.  Static config
        # validation therefore accepts either an entirely unbound card or a
        # fully bound worker card; partial/invalid identities are rejected.
        present = {key for key in optional if key in values}
        if present not in (set(), optional):
            raise ProtocolCardError(
                "knowledge_distillation teacher snapshot path and SHA-256 must be supplied together"
            )
        if present:
            path = values["teacher_path"]
            if not isinstance(path, str) or not path:
                raise ProtocolCardError("protocol.teacher_path must be a nonempty string")
            digest = str(values["teacher_sha256"])
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ProtocolCardError("protocol.teacher_sha256 must be lowercase SHA-256")


def _validate_loss_sampling(values: Mapping[str, Any]) -> None:
    """Implement the validate loss sampling operation for the supplied inputs."""
    required = {
        "card_id",
        "sampler",
        "ema_beta",
        "alpha",
        "epsilon",
        "importance_gamma",
        "bin_probabilities",
        "bin_count",
        "draws_per_epoch",
        "initial_loss",
    }
    _require_keys(values, required)
    if values["sampler"] not in {"uniform", "loss_prioritised"}:
        raise ProtocolCardError("protocol.sampler must be uniform or loss_prioritised")
    exact = {
        "ema_beta": 0.9,
        "alpha": 1.0,
        "epsilon": 1e-3,
        "importance_gamma": 0.5,
        "bin_probabilities": (0.05, 0.10, 0.20, 0.25, 0.40),
        "bin_count": 5,
        "draws_per_epoch": 50_000,
        "initial_loss": 1.0,
    }
    for key, expected in exact.items():
        _require_exact(values, key, expected)


def _validate_federated(values: Mapping[str, Any]) -> None:
    """Implement the validate federated operation for the supplied inputs."""
    required = {
        "card_id",
        "partition_rule",
        "examples_per_client",
        "local_batch_size",
        "local_steps_per_epoch",
        "barrier_steps",
        "message_header_bytes",
    }
    _require_keys(values, required)
    exact = {
        "partition_rule": "example_id_mod_client_count",
        "examples_per_client": 12_500,
        "local_batch_size": 128,
        "local_steps_per_epoch": 98,
        "barrier_steps": (32, 64, 96, 98),
        "message_header_bytes": 32,
    }
    for key, expected in exact.items():
        _require_exact(values, key, expected)


def _validate_vqc120(values: Mapping[str, Any]) -> None:
    """Implement the validate vqc120 operation for the supplied inputs."""
    required = {
        "card_id",
        "class_examples",
        "class0_mean",
        "class1_mean",
        "covariance",
        "train_examples",
        "validation_examples",
        "qubits",
        "layers",
        "parameters_per_qubit_layer",
        "parameter_count",
        "statevector_dtype",
        "angle_dtype",
    }
    _require_keys(values, required)
    exact = {
        "class_examples": 500,
        "class0_mean": (-1.0, -1.0),
        "class1_mean": (1.0, 1.0),
        "covariance": "identity",
        "train_examples": 800,
        "validation_examples": 200,
        "qubits": 6,
        "layers": 10,
        "parameters_per_qubit_layer": 2,
        "parameter_count": 120,
        "statevector_dtype": "complex64",
        "angle_dtype": "float32",
    }
    for key, expected in exact.items():
        _require_exact(values, key, expected)


def _plain(value: Any) -> Any:
    """Implement the plain operation for the supplied inputs."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ProtocolCardError("protocol keys must be strings")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return tuple(_plain(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProtocolCardError("protocol values must be finite")
        return value
    raise ProtocolCardError(
        f"protocol contains unsupported value type {type(value).__name__}"
    )


def _protocol_identity(value: Any) -> Any:
    """Return the shared closed identity value using the output boundary owner."""

    from experiments.outputs import ExistingResultError, _strict_identity_value

    try:
        return _strict_identity_value(value)
    except ExistingResultError as exc:
        raise ProtocolCardError(str(exc)) from exc


def _require_keys(
    values: Mapping[str, Any],
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    """Implement the require keys operation for the supplied inputs."""
    allowed = required | (optional or set())
    missing = sorted(required - set(values))
    unknown = sorted(set(values) - allowed)
    if missing:
        raise ProtocolCardError(f"protocol is missing required key(s): {missing}")
    if unknown:
        raise ProtocolCardError(f"protocol contains unknown key(s): {unknown}")


def _require_model_keys(
    values: Mapping[str, Any],
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    """Implement the require model keys operation for the supplied inputs."""
    allowed = required | (optional or set())
    missing = sorted(required - set(values))
    unknown = sorted(set(values) - allowed)
    if missing:
        raise ProtocolCardError(f"model is missing required key(s): {missing}")
    if unknown:
        raise ProtocolCardError(f"model contains unknown key(s): {unknown}")


def _require_exact(values: Mapping[str, Any], key: str, expected: Any) -> None:
    """Implement the require exact operation for the supplied inputs."""
    actual = values.get(key)
    if not _exact_value_equal(actual, expected):
        raise ProtocolCardError(
            f"protocol.{key} must be {expected!r}; received {actual!r}"
        )


def _exact_value_equal(actual: Any, expected: Any) -> bool:
    """Compare protocol values without Python's Boolean/numeric aliases."""

    if type(actual) is not type(expected):
        return False
    if isinstance(actual, tuple):
        return len(actual) == len(expected) and all(
            _exact_value_equal(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(actual, Mapping):
        return (
            tuple(actual) == tuple(expected)
            and all(_exact_value_equal(actual[key], expected[key]) for key in actual)
        )
    return actual == expected


_FACTUAL_CONFIG_EXACT: dict[str, dict[str, Any]] = {
    "mnist_linear": {
        "data.dataset": "MNIST", "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
        "model.activation": "none", "model.bias": True, "training.epochs": 10,
    },
    "fashion_linear": {
        "data.dataset": "FashionMNIST", "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
        "model.activation": "none", "model.bias": True, "training.epochs": 20,
    },
    "mnist_mlp": {
        "model.activation": "relu", "model.bias": True,
        "data.dataset": "MNIST", "data.batch_size": 256, "model.name": "mlp", "model.input_dim": 784,
        "model.hidden_dims": (128, 64), "model.output_dim": 10, "training.epochs": 20,
        "training.loss": "cross_entropy", "optimizer.rule": "sgd",
        "optimizer.learning_rate": 0.05, "optimizer.lr_schedule.kind": "constant",
        "training.precision.policy": "fp32", "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
    },
    "fashion_mlp": {
        "model.activation": "relu", "model.bias": True,
        "data.dataset": "FashionMNIST", "data.batch_size": 256, "model.name": "mlp", "model.input_dim": 784,
        "model.hidden_dims": (128, 64), "model.output_dim": 10, "training.epochs": 20,
        "training.loss": "cross_entropy", "optimizer.rule": "sgd",
        "optimizer.learning_rate": 1e-4, "training.precision.policy": "fp32",
        "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
    },
    "mnist_convnet": {
        "model.activation": "relu", "model.bias": True,
        "data.dataset": "MNIST", "data.batch_size": 256, "model.name": "convnet_16_32_64", "model.input_dim": 784,
        "model.hidden_dims": (16, 32, 64), "model.output_dim": 10, "training.epochs": 10,
        "training.loss": "cross_entropy", "optimizer.rule": "sgd",
        "optimizer.learning_rate": 0.05, "training.precision.policy": "fp32",
        "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
    },
    "fashion_convnet": {
        "model.activation": "relu", "model.bias": True,
        "data.dataset": "FashionMNIST", "data.batch_size": 256, "model.name": "convnet_16_32_64", "model.input_dim": 784,
        "model.hidden_dims": (16, 32, 64), "model.output_dim": 10, "training.epochs": 20,
        "training.loss": "cross_entropy", "optimizer.rule": "sgd",
        "optimizer.learning_rate": 0.05, "training.precision.policy": "fp32",
        "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
    },
    "cifar10_resnet18": {
        "model.activation": "relu", "model.bias": True,
        "data.dataset": "CIFAR10", "data.batch_size": 512, "model.name": "cifar_resnet18", "model.input_dim": 3072,
        "model.hidden_dims": (64, 128, 256, 512), "model.output_dim": 10,
        "training.epochs": 100, "training.loss": "cross_entropy",
        "optimizer.rule": "sgd", "training.precision.policy": "fp32",
        "optimizer.weight_decay": 0.0, "optimizer.grad_clip_norm": 0.0,
    },
    "cifar10_loss_sampling": {
        "data.dataset": "CIFAR10", "data.batch_size": 128,
        "model.name": "cifar_resnet18", "model.input_dim": 3072,
        "model.hidden_dims": (64, 128, 256, 512), "model.output_dim": 10,
        "training.epochs": 100, "training.loss": "label_smoothed_cross_entropy",
    },
    "graph_closed_16expert": {
        "data.batch_size": 256, "model.name": "graph_closed_16expert", "model.input_dim": 64,
        "model.hidden_dims": (128,), "model.output_dim": 64, "training.epochs": 1,
        "training.max_steps": 2048, "training.loss": "mean_squared_error",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 1e-3,
        "training.precision.policy": "fp32",
    },
    "synthetic_gradient_variance": {
        "data.dataset": "SyntheticGradientVariance64",
        "data.batch_size": 1, "model.name": "synthetic_update_target_64", "model.input_dim": 64,
        "model.hidden_dims": (), "model.activation": "identity", "model.bias": False,
        "model.output_dim": 64, "training.epochs": 1,
        "training.max_steps": 2304, "training.loss": "direct_generated_update",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
    "synthetic_gradient_quadratic": {
        "data.dataset": "SyntheticGradientQuadratic64",
        "data.batch_size": 1, "model.name": "synthetic_update_target_64", "model.input_dim": 64,
        "model.hidden_dims": (), "model.activation": "identity", "model.bias": False,
        "model.output_dim": 64, "training.epochs": 1,
        "training.max_steps": 2304, "training.loss": "direct_generated_update",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
    "synthetic_gradient_toeplitz": {
        "data.dataset": "SyntheticGradientToeplitz64",
        "data.batch_size": 1, "model.name": "synthetic_update_target_64", "model.input_dim": 64,
        "model.hidden_dims": (), "model.activation": "identity", "model.bias": False,
        "model.output_dim": 64, "training.epochs": 1,
        "training.max_steps": 2304, "training.loss": "direct_generated_update",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
    "synthetic_heavy_tail_copula": {
        "data.batch_size": 1, "model.name": "synthetic_update_target_64", "model.input_dim": 64,
        "model.hidden_dims": (), "model.output_dim": 1, "training.epochs": 1,
        "training.max_steps": 2304, "training.loss": "direct_generated_update",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
    "student_mnist49": {
        "data.dataset": "MNIST", "data.batch_size": 256, "data.eval_batch_size": 256,
        "model.name": "student_mnist49_linear_7x7", "model.input_dim": 49,
        "model.hidden_dims": (), "model.output_dim": 10, "model.activation": "identity",
        "model.bias": True, "training.epochs": 10, "training.max_steps": 0,
        "training.loss": "cross_entropy", "optimizer.rule": "sgd",
        "optimizer.learning_rate": 0.05, "optimizer.weight_decay": 0.0,
        "optimizer.grad_clip_norm": 0.0, "training.allow_tf32": False,
        "optimizer.lr_schedule.kind": "constant", "training.precision.policy": "fp32",
    },
    "twomoons_vqc252": {
        "data.batch_size": 32, "model.name": "vqc_252", "model.input_dim": 2,
        "model.hidden_dims": (), "model.output_dim": 1,
        "training.epochs": 100, "training.loss": "sampled_binary_cross_entropy",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
    "quantum_vqc_vine_252": {
        "data.batch_size": 32, "model.name": "vqc_252", "model.input_dim": 2,
        "model.hidden_dims": (), "model.output_dim": 2,
        "training.epochs": 100, "training.loss": "sampled_binary_cross_entropy",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
    "vine_d8_synthetic": {
        "data.dataset": "GeneratedVineUpdate8", "data.batch_size": 1,
        "model.name": "vine_d8_update_target", "model.input_dim": 8,
        "model.hidden_dims": (), "model.output_dim": 1, "training.epochs": 1,
        "training.max_steps": 2304, "training.loss": "direct_generated_update",
        "optimizer.rule": "sgd", "optimizer.learning_rate": 0.01,
    },
}

_FACTUAL_CONFIG_ALLOWED: dict[str, dict[str, frozenset[Any]]] = {
    "cifar10_resnet18": {
        "optimizer.learning_rate": frozenset({0.001, 0.01, 0.1, 1.0}),
    },
}

_BOUNDED_VISION_EPOCH_PROTOCOLS = frozenset({
    "mnist_linear", "fashion_linear", "mnist_mlp", "fashion_mlp", "mnist_convnet",
    "fashion_convnet", "cifar10_resnet18", "student_mnist49",
})


def validate_factual_config(
    protocol_id: str,
    *,
    data: Mapping[str, Any],
    model: Mapping[str, Any],
    training: Mapping[str, Any],
    optimizer: Mapping[str, Any] | None = None,
    allow_bounded: bool = False,
) -> None:
    """Reject protocol-labelled TOMLs whose scalar facts contradict §6.

    Complex graph geometry remains constructor-owned and is hashed after model
    construction.  These checks close the declarative scalar facts that are
    otherwise vulnerable to generic MNIST template values.
    """

    if type(allow_bounded) is not bool:
        raise TypeError("allow_bounded must be a bool")
    root = {"data": data, "model": model, "training": training, "optimizer": optimizer or {}}
    for path, expected in _FACTUAL_CONFIG_EXACT.get(protocol_id, {}).items():
        actual: Any = root
        for component in path.split("."):
            actual = actual[component]
        if (
            path == "training.epochs"
            and protocol_id in _BOUNDED_VISION_EPOCH_PROTOCOLS
            and allow_bounded
            and type(actual) is int
            and 0 < actual <= expected
        ):
            continue
        if (
            protocol_id == "student_mnist49"
            and path == "training.max_steps"
            and allow_bounded
            and type(actual) is int
            and actual >= 0
        ):
            continue
        if (
            path == "training.max_steps"
            and type(expected) is int
            and expected > 0
            and type(actual) is int
            and allow_bounded
            and 0 < actual <= expected
        ):
            continue
        if actual != expected:
            raise ProtocolCardError(
                f"{protocol_id} requires {path}={expected!r}; received {actual!r}"
            )
    for path, allowed in _FACTUAL_CONFIG_ALLOWED.get(protocol_id, {}).items():
        actual = root
        for component in path.split("."):
            actual = actual[component]
        if not any(type(actual) is type(candidate) and actual == candidate for candidate in allowed):
            raise ProtocolCardError(
                f"{protocol_id} requires {path} in {sorted(allowed)!r}; received {actual!r}"
            )


__all__ = [
    "GLUE_BERT_CHECKPOINT",
    "GLUE_BERT_REVISION",
    "GLUE_DATASET",
    "GLUE_REVISION",
    "GLUE_TASK_PRIMARY_METRICS",
    "ProtocolCard",
    "ProtocolCardError",
    "TARGET_PROTOCOL_IDS",
    "WIKITEXT_CONFIG",
    "WIKITEXT_DATASET",
    "WIKITEXT_REVISION",
    "validate_factual_config",
    "validate_model_card",
    "validate_protocol_table",
]
