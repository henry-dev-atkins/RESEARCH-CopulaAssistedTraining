"""One-TOML experiment parser, literal protocol support authority, and worker runner."""
from __future__ import annotations
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Final, Literal, Mapping

from .protocols import (
    ProtocolCard,
    ProtocolCardError,
    ACTIVE_CONTROL_PROTOCOLS,
    ACTIVE_USE_CASE_PROTOCOLS,
    TARGET_PROTOCOL_IDS,
    validate_factual_config,
    validate_model_card,
    validate_protocol_table,
)
ROUTE_VALIDATION_MANIFEST_FORMAT_VERSION: Final[str] = "cat_route_validation_manifest_v1"
SYNTHETIC_HORIZON: Final[int] = 2304

class ConfigError(ValueError):
    """Raised before output reservation when a TOML or CLI input is invalid."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Root seed, CUDA device, and stable label for one trajectory."""

    seed: int
    device: Literal["cuda"]
    name: str | None = None


@dataclass(frozen=True)
class ControlConfig:
    """Typed independent-control execution settings."""

    kind: str
    compute_level: str | None = None


@dataclass(frozen=True)
class HeldoutGradientDiagnosticConfig:
    """Frozen fields for one held-out gradient diagnostic condition."""

    snapshot_epoch: int
    work_gradient_count: int
    holdout_gradient_count: int
    selector: str
    active_ratio: float
    estimator: str
    rank: int | None = None
    ridge: float | None = None
    history_length: int | None = None


@dataclass(frozen=True)
class DiagnosticConfig:
    """Typed identity for one ordinary or held-out diagnostic."""

    kind: str
    enabled: bool | None = None
    heldout_gradient: HeldoutGradientDiagnosticConfig | None = None


@dataclass(frozen=True)
class QuantumConfig:
    """Typed shot-based quantum execution settings."""

    backend: str
    shots_per_expectation: int
    parameter_shift: bool


@dataclass(frozen=True)
class FederatedConfig:
    """Typed federated client and serialisation settings."""

    client_count: int
    clients_per_round: int
    local_steps_per_round: int
    serialization: str


@dataclass(frozen=True)
class CATConfig:
    """Typed outer CAT settings with validated nested option tables."""

    enabled: bool
    closure: str
    compute_level: str
    warmup_steps: int
    selector: Mapping[str, Any]
    estimator: Mapping[str, Any]
    active_ratio: float | None = None
    active_count: int | None = None
    parser_known_candidate_count: int | None = None
    distribution: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class UseCaseConfig:
    """Typed identity of the workload and its declared protocol."""

    name: str
    protocol_id: str


@dataclass(frozen=True)
class DataSubsetConfig:
    """Typed bounded-data selection settings."""

    train_examples: int
    val_examples: int
    selection: str


@dataclass(frozen=True)
class DataConfig:
    """Typed data identity and loader settings for ordinary workloads."""

    dataset: str
    root: str
    prepared_manifest: str
    batch_size: int
    eval_batch_size: int
    num_workers: int
    pin_memory: bool
    subset: DataSubsetConfig | None = None


@dataclass(frozen=True)
class ModelConfig:
    """Typed model identity and declared shape for ordinary workloads."""

    name: str
    activation: str | None
    bias: bool | None
    hidden_dims: tuple[int, ...] | None
    input_dim: int | None
    output_dim: int | None


@dataclass(frozen=True)
class PrecisionConfig:
    """Typed training precision policy."""

    policy: str


@dataclass(frozen=True)
class LearningRateScheduleConfig:
    """Typed factual learning-rate schedule with inapplicable fields empty."""

    kind: str
    min_learning_rate: float | None = None
    warmup_epochs: int | None = None
    warmup_start_factor: float | None = None
    warmup_fraction: float | None = None
    start_learning_rate: float | None = None
    final_learning_rate: float | None = None


@dataclass(frozen=True)
class TrainingConfig:
    """Typed factual training settings for one resolved trajectory."""

    epochs: int
    max_steps: int
    validation_max_batches: int
    loss: str
    allow_tf32: bool
    deterministic_algorithms: bool
    precision: PrecisionConfig
    snapshot_role: str
    snapshot_epochs: tuple[int, ...] | None
    update_rule: str
    rule: str
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    lr_schedule: LearningRateScheduleConfig
    steps_per_epoch: int | None = None


@dataclass(frozen=True)
class OptimizerConfig:
    """Typed factual optimiser settings for one resolved trajectory."""

    rule: str
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    grad_clip_scope: str
    weight_decay_mode: str
    weight_decay_scope: str
    lr_schedule: LearningRateScheduleConfig
    momentum: float | None = None
    beta1: float | None = None
    beta2: float | None = None
    eps: float | None = None
    adam_bias_correction: bool | None = None


@dataclass(frozen=True)
class ResolvedConfig:
    """Typed, fully resolved input for exactly one worker trajectory."""

    source_config: Path
    experiment: ExperimentConfig
    use_case: UseCaseConfig
    data: DataConfig | None
    model: ModelConfig | None
    quantum: QuantumConfig | None
    federated: FederatedConfig | None
    training: TrainingConfig | None
    optimizer: OptimizerConfig | None
    protocol: ProtocolCard | None
    cat: CATConfig | None
    control: ControlConfig | None
    diagnostic: DiagnosticConfig | None
    allow_bounded_horizon: bool
    synthetic_horizon: int | None
    raw: Mapping[str, Any]
    support_key: tuple[str, str, str, str] | None = None


ALLOWED_CONDITIONS: Final[tuple[tuple[str, str, str, str], ...]] = (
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


def load_toml(path: str | Path) -> Mapping[str, Any]:
    """Load one UTF-8 TOML document without constructing experiment state."""

    source = Path(path)
    if source.is_dir():
        raise ConfigError(
            "folder execution is unsupported by WS001/P008; WS004 owns suite execution"
        )
    if source.suffix != ".toml":
        raise ConfigError(f"expected one TOML file, got: {source}")
    try:
        with source.open("rb") as stream:
            document = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file does not exist: {source}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {source}: {exc}") from exc
    return _plain_mapping(document, context=source.as_posix())


def resolve_extends(path: str | Path, document: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve deterministic relative ``extends`` chains into one plain mapping."""

    return _resolve_extends(Path(path), dict(document), stack=())


def load_and_validate_config(
    path: str | Path,
    *,
    device: Literal["cuda"] = "cuda",
) -> Any:
    """Load, resolve, and validate exactly one schema-1.1 TOML."""

    if device != "cuda":
        raise ConfigError(f"unsupported device {device!r}; only 'cuda' is supported")
    source = Path(path)
    document = load_toml(source)
    resolved = resolve_extends(source, document)
    return validate_resolved_config(
        resolved,
        source_config=source,
    )


def serialize_resolved_toml_utf8(document: Mapping[str, Any]) -> bytes:
    """Serialize supported resolved values to deterministic UTF-8 TOML bytes."""

    lines: list[str] = []
    scalars, tables = _split_scalars_and_tables(document)
    for key in sorted(scalars):
        lines.append(f"{key} = {_toml_value(scalars[key])}")
    if scalars and tables:
        lines.append("")
    table_items = sorted(tables.items(), key=lambda item: item[0])
    for index, (key, value) in enumerate(table_items):
        _emit_table(lines, (key,), value)
        if index != len(table_items) - 1:
            lines.append("")
    return ("\n".join(lines).rstrip() + "\n").encode("utf-8")


def _source_allows_bounded_horizon(source_config: str | Path) -> bool:
    """Allow shortened horizons only for explicit test and diagnostic trees."""

    source = Path(source_config)
    if ".." in source.parts:
        return False
    repo_root = Path(__file__).resolve().parents[2]
    if not source.is_absolute():
        if source.drive:
            return False
        source = repo_root / source
    try:
        lexical = source.relative_to(repo_root)
        resolved = source.resolve().relative_to(repo_root)
    except (ValueError, OSError, RuntimeError):
        return False
    roots = (("configs", "test-suite"), ("configs", "diagnostics"))
    lexical_root = tuple(part.casefold() for part in lexical.parts[:2])
    resolved_root = tuple(part.casefold() for part in resolved.parts[:2])
    return lexical_root in roots and resolved_root == lexical_root


def validate_resolved_config(
    document: Mapping[str, Any],
    *,
    source_config: str | Path,
) -> ResolvedConfig:
    """Validate one ordinary trajectory and return its typed record."""

    raw = _plain_mapping(document, context="resolved config")
    _forbid_unknown_keys(raw, _ROOT_KEYS, "root")

    experiment_doc = _require_table(raw, "experiment", "root")
    _require_keys(experiment_doc, "experiment", required={"seed", "device"}, optional={"name"})
    device = experiment_doc["device"]
    if device != "cuda":
        raise ConfigError(f"experiment.device must be 'cuda', got {device!r}")
    seed = _require_uint64(experiment_doc["seed"], "experiment.seed")
    name = experiment_doc.get("name")
    if name is not None and not isinstance(name, str):
        raise ConfigError("experiment.name must be a string when present")
    experiment = ExperimentConfig(seed=seed, device="cuda", name=name)


    is_heldout_gradient = _is_heldout_gradient_document(raw)
    if not is_heldout_gradient:
        _validate_experiment_filename(Path(source_config))

    use_case = _validate_use_case(_require_table(raw, "use_case", "root"))
    if is_heldout_gradient and use_case != {
        "name": "heldout_linear_mnist",
        "protocol_id": "heldout_linear_mnist",
    }:
        raise ConfigError(
            "heldout_gradient requires use_case.name='heldout_linear_mnist' "
            "and use_case.protocol_id='heldout_linear_mnist'"
        )
    protocol_card = None
    protocol = None
    protocol_id = str(use_case["protocol_id"])
    if protocol_id in TARGET_PROTOCOL_IDS:
        if "protocol" not in raw:
            raise ConfigError(f"[{protocol_id}] requires a [protocol] table")
        try:
            protocol_card = validate_protocol_table(
                protocol_id,
                _require_table(raw, "protocol", "root"),
            )
        except ProtocolCardError as exc:
            raise ConfigError(str(exc)) from exc
        protocol = dict(protocol_card.values)
        protocol["card_digest"] = protocol_card.digest
    elif "protocol" in raw:
        raise ConfigError(f"[protocol] is unsupported for {protocol_id!r}")

    if is_heldout_gradient:
        forbidden = sorted(
            key
            for key in (
                "data",
                "model",
                "training",
                "optimizer",
                "control",
                "CAT",
                "quantum",
                "federated",
            )
            if key in raw
        )
        if forbidden:
            raise ConfigError(f"heldout_gradient forbids root table(s): {forbidden}")
        diagnostic = _typed_diagnostic(
            _validate_diagnostic(_require_table(raw, "diagnostic", "root"))
        )
        return ResolvedConfig(
            source_config=Path(source_config),
            experiment=experiment,
            use_case=UseCaseConfig(**use_case),
            data=None,
            model=None,
        quantum=None,
            federated=None,
            training=None,
            optimizer=None,
            protocol=None,
            cat=None,
            control=None,
            diagnostic=diagnostic,
            allow_bounded_horizon=False,
            synthetic_horizon=None,
            raw=raw,
        )

    data = _validate_data(_require_table(raw, "data", "root"))
    model = _validate_model(
        _require_table(raw, "model", "root"),
        protocol_id=protocol_id,
    )
    quantum = _validate_quantum_root(raw, protocol_id=protocol_id)
    federated = _validate_federated_root(raw, protocol_id=protocol_id)
    training = _validate_training(
        _require_table(raw, "training", "root"),
        protocol_id=protocol_id,
    )
    if protocol_id == "movielens_dlrm":
        for field in ("batch_size", "eval_batch_size"):
            if data[field] != 256:
                raise ConfigError(f"data.{field} must be 256, got {data[field]!r}")
        bounded = _source_allows_bounded_horizon(source_config)
        epochs = training["epochs"]
        if epochs > 100 or (not bounded and epochs != 100):
            raise ConfigError(f"training.epochs is invalid for MovieLens: {epochs!r}")
        if not bounded:
            for field, minimum in (("max_steps", 34500), ("validation_max_batches", 88)):
                value = training[field]
                if 0 < value < minimum:
                    raise ConfigError(f"training.{field} truncates MovieLens: {value!r}")
    optimizer = _validate_optimizer(
        _require_table(raw, "optimizer", "root"),
        training=training,
        protocol_id=protocol_id,
    )

    has_control = "control" in raw
    has_cat = "CAT" in raw
    if not has_control and not has_cat:
        raise ConfigError("one of [control] or [CAT] is required")
    control = _validate_control(_require_table(raw, "control", "root")) if has_control else None
    cat = _validate_cat(_require_table(raw, "CAT", "root")) if has_cat else None
    if cat is not None and control is not None:
        raise ConfigError("[control] is forbidden when CAT.enabled is true")
    if cat is None and control is None:
        raise ConfigError("CAT.enabled=false requires [control]")
    _validate_protocol_control_pair(protocol_id, control)
    _validate_training_cross_fields(
        use_case=use_case,
        training=training,
        control=control,
        cat=cat,
    )
    if cat is not None:
        _validate_cat_cross_fields(
            use_case=use_case,
            model=model,
            protocol=protocol,
            training=training,
            optimizer=optimizer,
            cat=cat,
        )
    try:
        factual_training = dict(training)
        factual_training.update(
            {
                "update_rule": optimizer["rule"],
                "rule": optimizer["rule"],
                "learning_rate": optimizer["learning_rate"],
                "weight_decay": optimizer["weight_decay"],
                "grad_clip_norm": optimizer["grad_clip_norm"],
                "lr_schedule": optimizer["lr_schedule"],
            }
        )
        validate_factual_config(
            protocol_id,
            data=data,
            model=model,
            training=factual_training,
            optimizer=optimizer,
            allow_bounded=_source_allows_bounded_horizon(source_config),
        )
    except ProtocolCardError as exc:
        raise ConfigError(str(exc)) from exc
    diagnostic = None
    if "diagnostic" in raw:
        diagnostic = _validate_ordinary_diagnostic(
            _require_table(raw, "diagnostic", "root"),
            use_case=use_case,
            training=training,
            optimizer=optimizer,
            cat=cat,
            control=control,
        )
    _require_linear_mnist_diagnostic_identity(
        diagnostic=diagnostic,
        use_case=use_case,
        cat=_typed_cat(
            cat,
            parser_known_candidate_count=_parser_known_candidate_count(
                use_case=use_case,
                model=model,
                protocol=protocol,
                selector_unit=str(cat["selector"]["unit"]),
            ),
        ) if cat is not None else None,
        experiment=experiment,
        data=data,
        model=model,
        training=training,
        optimizer=optimizer,
    )
    diagnostic = _typed_diagnostic(diagnostic) if diagnostic is not None else None

    if cat is not None:
        condition = (
            protocol_id,
            str(cat["selector"]["unit"]),
            str(cat["closure"]),
            str(cat["compute_level"]),
        )
        if condition not in ALLOWED_CONDITIONS:
            raise ConfigError(f"unsupported CAT condition tuple: {condition!r}")
    config = ResolvedConfig(
        source_config=Path(source_config),
        experiment=experiment,
        use_case=UseCaseConfig(**use_case),
        data=_typed_data(data),
        model=_typed_model(model),
        quantum=_typed_quantum(quantum) if quantum is not None else None,
        federated=_typed_federated(federated) if federated is not None else None,
        training=_typed_training(factual_training),
        optimizer=_typed_optimizer(optimizer),
        protocol=protocol_card,
        cat=_typed_cat(
            cat,
            parser_known_candidate_count=_parser_known_candidate_count(
                use_case=use_case,
                model=model,
                protocol=protocol,
                selector_unit=str(cat["selector"]["unit"]),
            ),
        ) if cat is not None else None,
        control=_typed_control(control) if control is not None else None,
        diagnostic=diagnostic,
        allow_bounded_horizon=_source_allows_bounded_horizon(source_config),
        synthetic_horizon=(SYNTHETIC_HORIZON if protocol_id.startswith("synthetic_gradient_")
                           or protocol_id == "synthetic_heavy_tail_copula" else None),
        raw=raw,
    )
    _validate_lowrank_rank(config)
    return config


def _validate_training(table: Mapping[str, Any], *, protocol_id: str) -> Mapping[str, Any]:
    """Validate fields owned by the current training table."""
    _require_keys(
        table,
        "training",
        required={
            "epochs",
            "max_steps",
            "validation_max_batches",
            "loss",
            "allow_tf32",
            "deterministic_algorithms",
            "precision",
        },
        optional={"snapshot_role", "snapshot_epochs"},
    )
    for key in ("epochs", "max_steps", "validation_max_batches"):
        _require_int(table[key], f"training.{key}")
    if int(table["epochs"]) <= 0:
        raise ConfigError("training.epochs must be positive")
    if int(table["max_steps"]) < 0:
        raise ConfigError("training.max_steps must be non-negative")
    if int(table["validation_max_batches"]) < 0:
        raise ConfigError("training.validation_max_batches must be non-negative")
    if table["loss"] == "direct_generated_update" and protocol_id not in _DIRECT_GENERATED_UPDATE_PROTOCOLS:
        raise ConfigError(
            "training.loss='direct_generated_update' is reserved for generated-update diagnostics"
        )
    _require_bool(table["allow_tf32"], "training.allow_tf32")
    _require_bool(table["deterministic_algorithms"], "training.deterministic_algorithms")
    precision = _require_table(table, "precision", "training")
    _require_keys(precision, "training.precision", required={"policy"})
    if precision["policy"] not in ("fp32", "fp16_mixed_static"):
        raise ConfigError(f"unsupported precision policy: {precision['policy']!r}")
    if table["allow_tf32"] is not False:
        raise ConfigError("training.allow_tf32 must be false")
    snapshot_role = table.get("snapshot_role", "")
    snapshot_epochs = table.get("snapshot_epochs")
    if snapshot_role not in ("", "heldout_gradient_producer"):
        raise ConfigError("training.snapshot_role must be empty or 'heldout_gradient_producer'")
    if snapshot_role == "heldout_gradient_producer" and protocol_id != "heldout_linear_mnist":
        raise ConfigError("training.snapshot_role is only valid for heldout_linear_mnist")
    if snapshot_epochs is not None:
        if snapshot_role != "heldout_gradient_producer" or protocol_id != "heldout_linear_mnist":
            raise ConfigError("training.snapshot_epochs requires the heldout gradient producer")
        if not isinstance(snapshot_epochs, (list, tuple)) or not snapshot_epochs:
            raise ConfigError("training.snapshot_epochs must be a non-empty list")
        epochs = tuple(snapshot_epochs)
        if any(type(epoch) is not int for epoch in epochs):
            raise ConfigError("training.snapshot_epochs must contain integers")
        if any(epoch <= 0 for epoch in epochs):
            raise ConfigError("training.snapshot_epochs must contain positive epochs")
        if tuple(sorted(set(epochs))) != epochs:
            raise ConfigError("training.snapshot_epochs must be strictly increasing and unique")
        if epochs[-1] > int(table["epochs"]):
            raise ConfigError("training.snapshot_epochs cannot exceed training.epochs")
        table = {**table, "snapshot_epochs": epochs}
    elif snapshot_role == "heldout_gradient_producer":
        raise ConfigError("heldout_gradient_producer requires training.snapshot_epochs")
    if protocol_id in _MIXED_PRECISION_PROTOCOLS and precision["policy"] != "fp16_mixed_static":
        raise ConfigError(f"[{protocol_id}] requires precision policy 'fp16_mixed_static'")
    if protocol_id not in _MIXED_PRECISION_PROTOCOLS and precision["policy"] == "fp16_mixed_static":
        raise ConfigError(f"[{protocol_id}] requires precision policy 'fp32'")
    return dict(table)


def _typed_learning_rate_schedule(table: Mapping[str, Any]) -> LearningRateScheduleConfig:
    """Convert one validated schedule mapping into its typed runtime record."""

    return LearningRateScheduleConfig(
        kind=str(table["kind"]),
        min_learning_rate=table.get("min_learning_rate"),
        warmup_epochs=table.get("warmup_epochs"),
        warmup_start_factor=table.get("warmup_start_factor"),
        warmup_fraction=table.get("warmup_fraction"),
        start_learning_rate=table.get("start_learning_rate"),
        final_learning_rate=table.get("final_learning_rate"),
    )


def _typed_training(table: Mapping[str, Any]) -> TrainingConfig:
    """Convert the validated factual training mapping into a frozen record."""

    return TrainingConfig(
        epochs=int(table["epochs"]),
        max_steps=int(table["max_steps"]),
        validation_max_batches=int(table["validation_max_batches"]),
        loss=str(table["loss"]),
        allow_tf32=bool(table["allow_tf32"]),
        deterministic_algorithms=bool(table["deterministic_algorithms"]),
        precision=PrecisionConfig(policy=str(table["precision"]["policy"])),
        snapshot_role=str(table.get("snapshot_role", "")),
        snapshot_epochs=(tuple(table["snapshot_epochs"]) if "snapshot_epochs" in table else None),
        update_rule=str(table["update_rule"]),
        rule=str(table["rule"]),
        learning_rate=float(table["learning_rate"]),
        weight_decay=float(table["weight_decay"]),
        grad_clip_norm=float(table["grad_clip_norm"]),
        lr_schedule=_typed_learning_rate_schedule(table["lr_schedule"]),
        steps_per_epoch=(
            int(table["steps_per_epoch"])
            if table.get("steps_per_epoch") is not None
            else None
        ),
    )


def _typed_optimizer(table: Mapping[str, Any]) -> OptimizerConfig:
    """Convert one validated optimiser mapping into a frozen record."""

    return OptimizerConfig(
        rule=str(table["rule"]),
        learning_rate=float(table["learning_rate"]),
        weight_decay=float(table["weight_decay"]),
        grad_clip_norm=float(table["grad_clip_norm"]),
        grad_clip_scope=str(table["grad_clip_scope"]),
        weight_decay_mode=str(table["weight_decay_mode"]),
        weight_decay_scope=str(table["weight_decay_scope"]),
        lr_schedule=_typed_learning_rate_schedule(table["lr_schedule"]),
        momentum=(float(table["momentum"]) if "momentum" in table else None),
        beta1=(float(table["beta1"]) if "beta1" in table else None),
        beta2=(float(table["beta2"]) if "beta2" in table else None),
        eps=(float(table["eps"]) if "eps" in table else None),
        adam_bias_correction=(
            bool(table["adam_bias_correction"])
            if "adam_bias_correction" in table
            else None
        ),
    )


def _typed_control(table: Mapping[str, Any]) -> ControlConfig:
    """Convert one validated control mapping into a frozen record."""

    return ControlConfig(
        kind=str(table["kind"]),
        compute_level=(str(table["compute_level"]) if table.get("compute_level") is not None else None),
    )


def _validate_optimizer(
    table: Mapping[str, Any],
    *,
    training: Mapping[str, Any],
    protocol_id: str | None = None,
) -> Mapping[str, Any]:
    """Validate the current optimizer-owned scalars and schedule."""
    _require_keys(
        table,
        "optimizer",
        required={
            "rule",
            "learning_rate",
            "weight_decay",
            "grad_clip_norm",
            "grad_clip_scope",
            "weight_decay_mode",
            "weight_decay_scope",
            "lr_schedule",
        },
        optional={"momentum", "beta1", "beta2", "eps", "adam_bias_correction"},
    )
    rule = table["rule"]
    if rule not in {"sgd", "momentum", "adamw", "conditional_adam"}:
        raise ConfigError(f"unsupported optimizer.rule: {rule!r}")
    applicable_optional = {
        "sgd": set(),
        "momentum": {"momentum"},
        "adamw": {"beta1", "beta2", "eps", "adam_bias_correction"},
        "conditional_adam": {"beta1", "beta2", "eps", "adam_bias_correction"},
    }[rule]
    optional_fields = {"momentum", "beta1", "beta2", "eps", "adam_bias_correction"}
    for key in sorted((set(table) & optional_fields) - applicable_optional):
        raise ConfigError(f"optimizer.{key} is inapplicable for optimizer.rule={rule!r}")
    for key in ("learning_rate", "weight_decay", "grad_clip_norm"):
        value = _require_finite_json_number(table[key], f"optimizer.{key}")
        if key == "learning_rate" and value <= 0.0:
            raise ConfigError("optimizer.learning_rate must be positive")
        if key != "learning_rate" and value < 0.0:
            raise ConfigError(f"optimizer.{key} must be non-negative")
    if table["weight_decay_mode"] not in {"none", "coupled", "decoupled"}:
        raise ConfigError("optimizer.weight_decay_mode is unsupported")
    if table["weight_decay_scope"] not in {
        "none", "active_only", "exact_plus_estimated_stream", "all_trainable", "declared_parameter_group"
    }:
        raise ConfigError("optimizer.weight_decay_scope is unsupported")
    if table["grad_clip_scope"] not in {"none", "exact_only", "exact_plus_estimated_stream"}:
        raise ConfigError("optimizer.grad_clip_scope is unsupported")
    if table["weight_decay"] == 0.0:
        if table["weight_decay_mode"] != "none":
            raise ConfigError("optimizer.weight_decay_mode must be none for zero weight decay")
        if table["weight_decay_scope"] != "none":
            raise ConfigError("optimizer.weight_decay_scope must be none for zero weight decay")
    elif table["weight_decay_mode"] == "none" or table["weight_decay_scope"] == "none":
        raise ConfigError("positive weight decay requires an active mode and scope")
    if table["weight_decay_mode"] == "coupled" and rule not in {"sgd", "momentum"}:
        raise ConfigError("optimizer.weight_decay_mode coupled requires sgd or momentum")
    if table["weight_decay_mode"] == "decoupled" and rule not in {"adamw", "conditional_adam"}:
        raise ConfigError("optimizer.weight_decay_mode decoupled requires an Adam-family rule")
    if (table["grad_clip_norm"] == 0.0) != (table["grad_clip_scope"] == "none"):
        raise ConfigError("optimizer.grad_clip_scope must be none exactly when grad_clip_norm is zero")
    if rule == "momentum":
        if "momentum" not in table or not 0.0 <= float(table["momentum"]) < 1.0:
            raise ConfigError("optimizer.momentum must be in [0, 1)")
    if rule in {"adamw", "conditional_adam"}:
        for key in ("beta1", "beta2", "eps", "adam_bias_correction"):
            if key not in table:
                raise ConfigError(f"missing required key(s) in optimizer: ['{key}']")
        for key in ("beta1", "beta2"):
            value = _require_finite_json_number(table[key], f"optimizer.{key}")
            if not 0.0 <= value < 1.0:
                raise ConfigError(f"optimizer.{key} must be in [0, 1)")
        _require_positive_number(table["eps"], "optimizer.eps")
        if _require_bool(table["adam_bias_correction"], "optimizer.adam_bias_correction") is not True:
            raise ConfigError("optimizer.adam_bias_correction must be true")
    schedule = _require_table(table, "lr_schedule", "optimizer")
    kind = schedule.get("kind")
    if kind not in {"constant", "cosine", "linear_warmup_epochs_cosine", "linear_warmup_fraction_linear_decay"}:
        raise ConfigError(f"unsupported optimizer.lr_schedule.kind: {kind!r}")
    schedule_fields = {
        "constant": set(),
        "cosine": {"min_learning_rate"},
        "linear_warmup_epochs_cosine": {
            "min_learning_rate",
            "warmup_epochs",
            "warmup_start_factor",
        },
        "linear_warmup_fraction_linear_decay": {
            "warmup_fraction",
            "start_learning_rate",
            "final_learning_rate",
        },
    }
    _require_keys(
        schedule,
        "optimizer.lr_schedule",
        required={"kind", *schedule_fields[kind]},
        optional=set(),
    )
    if kind in {"cosine", "linear_warmup_epochs_cosine"}:
        minimum = _require_finite_json_number(schedule["min_learning_rate"], "optimizer.lr_schedule.min_learning_rate")
        if not 0.0 <= minimum < float(table["learning_rate"]):
            raise ConfigError("optimizer.lr_schedule.min_learning_rate must be in [0, learning_rate)")
    if kind == "linear_warmup_epochs_cosine":
        _require_int(schedule["warmup_epochs"], "optimizer.lr_schedule.warmup_epochs")
        if int(schedule["warmup_epochs"]) <= 0:
            raise ConfigError("optimizer.lr_schedule.warmup_epochs must be positive")
        start_factor = _require_finite_json_number(
            schedule["warmup_start_factor"],
            "optimizer.lr_schedule.warmup_start_factor",
        )
        if not 0.0 <= start_factor < 1.0:
            raise ConfigError("optimizer.lr_schedule.warmup_start_factor must be in [0, 1)")
    if kind == "linear_warmup_fraction_linear_decay":
        fraction = _require_finite_json_number(
            schedule["warmup_fraction"], "optimizer.lr_schedule.warmup_fraction"
        )
        if not 0.0 < fraction < 1.0:
            raise ConfigError("optimizer.lr_schedule.warmup_fraction must be in (0, 1)")
        for key in ("start_learning_rate", "final_learning_rate"):
            value = _require_finite_json_number(schedule[key], f"optimizer.lr_schedule.{key}")
            if value < 0.0 or value > float(table["learning_rate"]):
                raise ConfigError(f"optimizer.lr_schedule.{key} must be within learning_rate")
        if schedule["start_learning_rate"] >= float(table["learning_rate"]):
            raise ConfigError("optimizer.lr_schedule.start_learning_rate must be below learning_rate")
        if schedule["final_learning_rate"] >= float(table["learning_rate"]):
            raise ConfigError("optimizer.lr_schedule.final_learning_rate must be below learning_rate")
    if protocol_id is not None:
        expected_kind, expected_fields = _PROTOCOL_SCHEDULES[protocol_id]
        if kind != expected_kind:
            raise ConfigError(f"[{protocol_id}] requires optimizer.lr_schedule.kind={expected_kind!r}")
        for field, expected in expected_fields.items():
            if schedule.get(field) != expected:
                raise ConfigError(f"[{protocol_id}] requires optimizer.lr_schedule.{field}={expected!r}")
    return dict(table)


def _validate_training_cross_fields(*, use_case: Mapping[str, Any], training: Mapping[str, Any], control: Mapping[str, Any] | None, cat: Mapping[str, Any] | None) -> None:
    """Validate current training cross-fields."""
    del use_case
    is_producer = control is not None and control["kind"] == "producer"
    has_snapshot_role = training.get("snapshot_role", "") == "heldout_gradient_producer"
    if is_producer and not has_snapshot_role:
        raise ConfigError("producer requires training.snapshot_role='heldout_gradient_producer'")
    if has_snapshot_role and (not is_producer or cat is not None):
        raise ConfigError("training.snapshot_role requires CAT-disabled producer control")


def _validate_cat(table: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Validate the closed current CAT table."""
    if set(table) == {"enabled"} and table["enabled"] is False:
        return None
    _require_keys(
        table,
        "CAT",
        required={"enabled", "closure", "compute_level", "warmup_steps", "selector", "estimator"},
        optional={"active_ratio", "active_count", "distribution"},
    )
    if table["enabled"] is not True:
        raise ConfigError("disabled CAT must contain only CAT.enabled=false")
    budgets = {key for key in ("active_ratio", "active_count") if key in table}
    if len(budgets) != 1:
        raise ConfigError("CAT requires exactly one of active_ratio or active_count")
    if "active_ratio" in table:
        value = _require_finite_json_number(table["active_ratio"], "CAT.active_ratio")
        if not 0.0 < value <= 1.0:
            raise ConfigError("CAT.active_ratio must be in (0.0, 1.0]")
    else:
        value = _require_int(table["active_count"], "CAT.active_count")
        if value <= 0:
            raise ConfigError("CAT.active_count must be positive")
    if table["closure"] not in {"parameter", "gradient", "None"}:
        raise ConfigError("CAT.closure is unsupported")
    if table["compute_level"] not in {"dense", "tensor", "cpp_kernel"}:
        raise ConfigError("CAT.compute_level is unsupported")
    warmup_steps = _require_int(table["warmup_steps"], "CAT.warmup_steps")
    if warmup_steps < 0:
        raise ConfigError("CAT.warmup_steps must be non-negative")
    selector = _require_table(table, "selector", "CAT")
    _require_keys(selector, "CAT.selector", required={"name", "unit"}, optional={"schedule"})
    if "schedule" in selector and selector["schedule"] not in {"global", "stratified"}:
        raise ConfigError("CAT.selector.schedule must be global or stratified")
    selector_name = selector["name"]
    selector_unit = selector["unit"]
    if selector_name not in {"random", "cyclic", "max_var", "min_var", "random_sparse_architectural"}:
        raise ConfigError("CAT.selector.name is unsupported")
    if selector_unit not in {
        "coordinate", "flat_parameter", "linear_row", "conv_out_channel", "convnet_natural_component",
        "residual_block", "resnet_natural_component", "transformer_natural_component", "attention_head", "ffn_block", "expert",
        "adapter_rank16_block", "embedding_dimension_tile", "embedding_row", "embedding_table_shard", "quantum_parameter", "vine_d8_window", "vqc_vine_window",
    }:
        raise ConfigError("CAT.selector.unit is unsupported")
    if selector_name == "random" and selector_unit != "flat_parameter":
        raise ConfigError("random selector requires flat_parameter coordinates")
    if selector_name == "cyclic" and selector_unit not in {"coordinate", "flat_parameter", "linear_row", "resnet_natural_component", "quantum_parameter", "vine_d8_window"}:
        raise ConfigError("CAT selector requires a coordinate selector unit")

    distribution = table.get("distribution")
    if distribution is not None:
        distribution = _require_table(table, "distribution", "CAT")
        _require_keys(distribution, "CAT.distribution", required={"name"}, optional={"student_t_copula", "vine_copula"})
        distribution_name = distribution["name"]
        if distribution_name not in {"gaussian_mvn", "student_t_copula", "vine_copula"}:
            raise ConfigError("CAT.distribution.name is unsupported")
        if distribution_name == "student_t_copula":
            nested = _require_table(distribution, "student_t_copula", "CAT.distribution")
            _require_keys(nested, "CAT.distribution.student_t_copula", required={"nu", "uniform_clip", "conditional_samples"})
            if _require_positive_number(nested["nu"], "CAT.distribution.student_t_copula.nu") <= 2.0:
                raise ConfigError("CAT.distribution.student_t_copula.nu must exceed 2")
            if _require_positive_number(nested["uniform_clip"], "CAT.distribution.student_t_copula.uniform_clip") >= 0.5:
                raise ConfigError("CAT.distribution.student_t_copula.uniform_clip must be below 0.5")
            if _require_int(nested["conditional_samples"], "CAT.distribution.student_t_copula.conditional_samples") <= 0:
                raise ConfigError("CAT.distribution.student_t_copula.conditional_samples must be positive")
            if set(distribution) != {"name", "student_t_copula"}:
                raise ConfigError("CAT.distribution.student_t_copula has an invalid shape")
        elif distribution_name == "vine_copula":
            nested = _require_table(distribution, "vine_copula", "CAT.distribution")
            _require_keys(nested, "CAT.distribution.vine_copula", required={"truncation_depth", "families", "student_pair_df", "uniform_clip", "conditional_samples"})
            if _require_int(nested["truncation_depth"], "CAT.distribution.vine_copula.truncation_depth") < 0:
                raise ConfigError("CAT.distribution.vine_copula.truncation_depth must be non-negative")
            if not isinstance(nested["families"], tuple) or not nested["families"]:
                raise ConfigError("CAT.distribution.vine_copula.families must be a non-empty array")
            if any(family not in {"independence", "gaussian", "student_t"} for family in nested["families"]):
                raise ConfigError("CAT.distribution.vine_copula.families contains an unsupported family")
            if _require_positive_number(nested["student_pair_df"], "CAT.distribution.vine_copula.student_pair_df") <= 2.0:
                raise ConfigError("CAT.distribution.vine_copula.student_pair_df must exceed 2")
            if _require_positive_number(nested["uniform_clip"], "CAT.distribution.vine_copula.uniform_clip") >= 0.5:
                raise ConfigError("CAT.distribution.vine_copula.uniform_clip must be below 0.5")
            if _require_int(nested["conditional_samples"], "CAT.distribution.vine_copula.conditional_samples") <= 0:
                raise ConfigError("CAT.distribution.vine_copula.conditional_samples must be positive")
            if set(distribution) != {"name", "vine_copula"}:
                raise ConfigError("CAT.distribution.vine_copula has an invalid shape")
        elif set(distribution) != {"name"}:
            raise ConfigError("gaussian_mvn accepts no non-Gaussian distribution subtable")

    estimator = _require_table(table, "estimator", "CAT")
    _require_keys(estimator, "CAT.estimator", required={"name"}, optional={"lowrank", "psd", "history", "student_t_copula", "vine_copula"})
    estimator_name = estimator["name"]
    if estimator_name == "zero":
        if len(estimator) != 1:
            raise ConfigError("CAT.estimator 'zero' accepts no nested estimator settings")
        if distribution is not None:
            raise ConfigError("distribution-free estimator 'zero' cannot bind CAT.distribution")
    elif estimator_name == "lowrank_diagonal":
        if distribution is None or distribution.get("name") != "gaussian_mvn":
            raise ConfigError(
                "lowrank_diagonal requires CAT.distribution.name='gaussian_mvn'"
            )
        lowrank = _require_table(estimator, "lowrank", "CAT.estimator")
        psd = _require_table(estimator, "psd", "CAT.estimator")
        _require_keys(lowrank, "CAT.estimator.lowrank", required={"r_max", "residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol", "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol"})
        if _require_int(lowrank["r_max"], "CAT.estimator.lowrank.r_max") < 0:
            raise ConfigError("CAT.estimator.lowrank.r_max must be non-negative")
        for key in ("residual_abs_tol", "residual_rel_tol", "eig_tol", "eig_abs_tol", "projection_ridge", "reference_atol", "reference_rtol", "symmetry_atol"):
            if _require_finite_json_number(lowrank[key], f"CAT.estimator.lowrank.{key}") < 0.0:
                raise ConfigError(f"CAT.estimator.lowrank.{key} must be non-negative")
        _require_keys(psd, "CAT.estimator.psd", required={"on_failure", "jitter_initial", "jitter_multiplier", "jitter_max", "d_min", "d_max", "condition_warn", "condition_fail", "solve_clamp_fraction_warn", "solve_clamp_fraction_fail", "cond_var_abs_tol", "cond_var_rel_tol", "project_small_matrices"})
        if psd["on_failure"] not in {"fail", "rescue"}:
            raise ConfigError("CAT.estimator.psd.on_failure is unsupported")
        for key in ("jitter_initial", "jitter_multiplier", "jitter_max", "d_min", "d_max", "condition_warn", "condition_fail", "solve_clamp_fraction_warn", "solve_clamp_fraction_fail", "cond_var_abs_tol", "cond_var_rel_tol"):
            if _require_finite_json_number(psd[key], f"CAT.estimator.psd.{key}") < 0.0:
                raise ConfigError(f"CAT.estimator.psd.{key} must be non-negative")
        for key in ("jitter_initial", "d_max", "condition_warn", "condition_fail"):
            if psd[key] <= 0.0:
                raise ConfigError(f"CAT.estimator.psd.{key} must be positive")
        if psd["jitter_multiplier"] <= 1.0:
            raise ConfigError("CAT.estimator.psd.jitter_multiplier must exceed 1")
        if psd["d_min"] > psd["d_max"]:
            raise ConfigError("CAT.estimator.psd.d_min must not exceed d_max")
        if psd["condition_warn"] > psd["condition_fail"]:
            raise ConfigError("CAT.estimator.psd.condition_warn must not exceed condition_fail")
        if not 0.0 <= psd["solve_clamp_fraction_warn"] <= psd["solve_clamp_fraction_fail"] <= 1.0:
            raise ConfigError("CAT.estimator.psd.solve_clamp_fraction_warn and solve_clamp_fraction_fail are invalid")
        if set(estimator) != {"name", "lowrank", "psd"}:
            raise ConfigError("CAT.estimator lowrank_diagonal has an invalid shape")
    elif estimator_name == "history_svd_ridge":
        history = _require_table(estimator, "history", "CAT.estimator")
        _require_keys(history, "CAT.estimator.history", required={"history_length", "rank", "ridge"})
        if set(estimator) != {"name", "history"}:
            raise ConfigError("CAT.estimator history_svd_ridge has an invalid shape")
        if _require_int(history["history_length"], "CAT.estimator.history.history_length") < 2:
            raise ConfigError("CAT.estimator.history.history_length must be >= 2")
        if not 1 <= _require_int(history["rank"], "CAT.estimator.history.rank") < history["history_length"]:
            raise ConfigError("CAT.estimator.history.rank must satisfy 1 <= rank < history_length")
        if _require_positive_number(history["ridge"], "CAT.estimator.history.ridge") <= 0.0:
            raise ConfigError("CAT.estimator.history.ridge must be positive")
    elif estimator_name in {"student_t_copula", "vine_copula"}:
        nested = _require_table(estimator, estimator_name, "CAT.estimator")
        required = {"history_window", "minimum_pair_support", "refit_interval_steps"} if estimator_name == "student_t_copula" else {"history_window", "minimum_edge_support", "parameter_refit_interval_steps", "family_refit_interval_steps"}
        _require_keys(nested, f"CAT.estimator.{estimator_name}", required=required)
        for key, value in nested.items():
            if key != "family_refit_interval_steps" and _require_int(value, f"CAT.estimator.{estimator_name}.{key}") <= 0:
                raise ConfigError(f"CAT.estimator.{estimator_name}.{key} must be positive")
        if estimator_name == "vine_copula" and _require_int(nested["family_refit_interval_steps"], f"CAT.estimator.{estimator_name}.family_refit_interval_steps") < 0:
            raise ConfigError("family_refit_interval_steps must be non-negative")
        if distribution is None or distribution["name"] != estimator_name:
            raise ConfigError("non-Gaussian estimator and distribution names must match exactly")
    elif estimator_name in _ESTIMATOR_NAMES:
        if len(estimator) != 1:
            raise ConfigError(f"CAT.estimator {estimator_name!r} accepts no nested estimator settings")
    else:
        raise ConfigError(f"unsupported CAT.estimator.name: {estimator_name!r}")
    return dict(table)


def _validate_cat_cross_fields(**kwargs: Any) -> None:
    """Validate current CAT fields without legacy dual-budget assumptions."""
    use_case = kwargs["use_case"]
    cat = kwargs["cat"]
    optimizer = kwargs["optimizer"]
    training = kwargs["training"]
    if cat["estimator"]["name"] == "zero" and cat["selector"]["name"] in {"max_var", "min_var"}:
        raise ConfigError("Zero estimator cannot drive variance selectors")
    estimator = cat["estimator"]["name"]
    linear_history = (
        use_case["protocol_id"] == "mnist_linear"
        and cat["selector"]["name"] == "cyclic"
        and cat["selector"]["unit"] == "linear_row"
        and cat["closure"] == "None"
        and cat["compute_level"] == "dense"
    )
    if estimator in {"known_law_conditional", "warmup_historical_mean"} and not linear_history:
        if use_case["protocol_id"] not in {
            "synthetic_gradient_variance",
            "synthetic_gradient_quadratic",
            "synthetic_gradient_toeplitz",
        }:
            raise ConfigError(
                f"CAT.estimator.name={estimator!r} requires a synthetic-gradient protocol"
            )
        selector = cat["selector"]["name"]
        if selector in {"max_var", "min_var"}:
            raise ConfigError(
                f"CAT.selector.name={selector!r} is invalid for CAT.estimator.name={estimator!r}"
            )
        warmup = cat["warmup_steps"]
        if (estimator == "known_law_conditional" and warmup != 0) or (
            estimator == "warmup_historical_mean" and warmup <= 0
        ):
            raise ConfigError(
                f"CAT.warmup_steps={warmup!r} is invalid for CAT.estimator.name={estimator!r}"
            )
    if (
        cat["selector"]["name"] in {"max_var", "min_var"}
        and int(cat["warmup_steps"]) < 2
        and (
            "active_count" in cat
            or float(cat.get("active_ratio", 0.0)) < 1.0
        )
    ):
        raise ConfigError(
            "variance-driven selectors require at least two full-active warmup steps"
        )
    if (
        cat.get("closure") == "parameter"
        and cat["selector"].get("unit") == "expert"
        and "active_ratio" in cat
        and float(cat["active_ratio"]) < 0.5
    ):
        raise ConfigError("MoE parameter closure requires active_ratio >= 0.5")
    distribution = cat.get("distribution", {}).get("name")
    if estimator in {"student_t_copula", "vine_copula"}:
        allowed = {
            "student_t_copula": {"synthetic_heavy_tail_copula", "student_mnist49"},
            "vine_copula": {"quantum_vqc_vine_252", "vine_d8_synthetic"},
        }
        if distribution != estimator or use_case["protocol_id"] not in allowed[estimator]:
            raise ConfigError("non-Gaussian estimator is not allowlisted for this protocol")
        if cat["selector"]["name"] in {"max_var", "min_var"} or optimizer["rule"] == "conditional_adam":
            raise ConfigError("non-Gaussian estimators forbid variance-driven selectors and conditional Adam")
    elif distribution in {"student_t_copula", "vine_copula"}:
        raise ConfigError("non-Gaussian distributions require their same-named estimator")
    if (
        str(use_case["protocol_id"]) in {"twomoons_vqc252", "synthetic_binary_vqc120", "quantum_vqc_vine_252"}
        and cat["selector"]["name"] in {"max_var", "min_var"}
    ):
        raise ConfigError("VQC protocols do not allow variance-driven selectors")
    if (
        cat["selector"]["name"] == "random_sparse_architectural"
        and cat["selector"]["unit"] in {"coordinate", "flat_parameter"}
    ):
        raise ConfigError(
            "CAT random_sparse_architectural requires a natural aggregate selector unit"
        )
    schedule = cat["selector"].get("schedule")
    moe_expert_selector = (
        str(use_case["protocol_id"]) == "moe_wikitext2"
        and cat["selector"]["name"] == "random_sparse_architectural"
        and cat["selector"]["unit"] == "expert"
    )
    if moe_expert_selector:
        if schedule not in {"global", "stratified"}:
            raise ConfigError("MoE expert architectural selectors require an explicit schedule")
        ratio = float(cat.get("active_ratio", 0.0))
        if schedule == "stratified" and ratio not in {0.5, 0.75}:
            raise ConfigError("stratified MoE selection requires active_ratio 0.5 or 0.75")
    elif schedule is not None:
        raise ConfigError("CAT.selector.schedule is valid only for MoE expert architectural selection")
    if cat["selector"]["name"] == "cyclic":
        linear_history = (
            use_case["protocol_id"] == "mnist_linear"
            and cat["selector"]["unit"] == "linear_row"
            and cat["closure"] == "None"
            and cat["compute_level"] == "dense"
        )
        if linear_history and estimator not in {"zero", "lowrank_diagonal", "history_svd_ridge"}:
            raise ConfigError(
                            f"CAT.estimator.name={estimator!r} is invalid for the linear_mnist cyclic selector; "
                            "expected zero, lowrank_diagonal, or history_svd_ridge"
                            )
        cifar_resnet = (
            use_case["protocol_id"] in {"cifar10_resnet18", "cifar10_kd", "cifar10_loss_sampling"}
            and cat["selector"]["unit"] == "resnet_natural_component"
            and cat["closure"] == "gradient"
            and cat["compute_level"] in {"tensor", "cpp_kernel"}
        )
        if not (linear_history or cifar_resnet):
            raise ConfigError("cyclic selector route is unsupported")
    del training


def _validate_ordinary_diagnostic(table: Mapping[str, Any], **kwargs: Any) -> Mapping[str, Any]:
    """Validate the ordinary diagnostic identity fields."""
    _require_keys(table, "diagnostic", required={"enabled", "kind"})
    if table["enabled"] is not True or table["kind"] not in _ORDINARY_DIAGNOSTIC_KINDS:
        raise ConfigError("diagnostic must name an enabled supported ordinary kind")
    del kwargs
    return dict(table)


def _typed_diagnostic(table: Mapping[str, Any]) -> DiagnosticConfig:
    """Construct the frozen diagnostic record after mapping validation."""

    kind = str(table["kind"])
    heldout = table.get("heldout_gradient")
    if kind == "heldout_gradient":
        if not isinstance(heldout, HeldoutGradientDiagnosticConfig):
            raise ConfigError("diagnostic.heldout_gradient was not validated")
        return DiagnosticConfig(kind=kind, heldout_gradient=heldout)
    return DiagnosticConfig(kind=kind, enabled=bool(table["enabled"]))


def _typed_quantum(table: Mapping[str, Any]) -> QuantumConfig:
    """Construct the frozen quantum record after mapping validation."""

    return QuantumConfig(
        backend=str(table["backend"]),
        shots_per_expectation=int(table["shots_per_expectation"]),
        parameter_shift=bool(table["parameter_shift"]),
    )


def _typed_federated(table: Mapping[str, Any]) -> FederatedConfig:
    """Construct the frozen federated record after mapping validation."""

    return FederatedConfig(
        client_count=int(table["client_count"]),
        clients_per_round=int(table["clients_per_round"]),
        local_steps_per_round=int(table["local_steps_per_round"]),
        serialization=str(table["serialization"]),
    )


def _typed_cat(
    table: Mapping[str, Any],
    *,
    parser_known_candidate_count: int | None = None,
) -> CATConfig:
    """Construct the frozen outer CAT record after mapping validation."""

    return CATConfig(
        enabled=True,
        closure=str(table["closure"]),
        compute_level=str(table["compute_level"]),
        warmup_steps=int(table["warmup_steps"]),
        selector=dict(table["selector"]),
        estimator=dict(table["estimator"]),
        active_ratio=(float(table["active_ratio"]) if "active_ratio" in table else None),
        active_count=(int(table["active_count"]) if "active_count" in table else None),
        parser_known_candidate_count=parser_known_candidate_count,
        distribution=(dict(table["distribution"]) if "distribution" in table else None),
    )


def _require_linear_mnist_diagnostic_identity(**kwargs: Any) -> None:
    """Validate the closed identity of the temporal-fill diagnostic."""

    diagnostic = kwargs["diagnostic"]
    cat = kwargs["cat"]
    if diagnostic is None or diagnostic["kind"] != "linear_mnist_temporal_fill":
        if cat is not None and cat.estimator["name"] in {
            "last_exact", "cumulative_mean", "ema", "max_lookback_mean",
        }:
            raise ConfigError("temporal estimators require diagnostic.kind='linear_mnist_temporal_fill'")
        return
    if kwargs["use_case"] != {"name": "linear_mnist", "protocol_id": "mnist_linear"}:
        raise ConfigError("temporal-fill requires the linear_mnist use case")
    if cat is None:
        raise ConfigError("temporal-fill requires CAT")
    if cat.closure != "None":
        raise ConfigError("temporal-fill requires closure='None'")
    if cat.compute_level != "dense":
        raise ConfigError("temporal-fill requires compute_level='dense'")
    if cat.active_ratio != 0.1:
        raise ConfigError("temporal-fill requires active_ratio=0.1")
    if int(cat.warmup_steps) != 32:
        raise ConfigError("temporal-fill requires warmup_steps=32")
    selector = cat.selector
    if selector.get("name") != "random_sparse_architectural" or selector.get("unit") != "linear_row":
        raise ConfigError(
            "temporal-fill requires selector.name='random_sparse_architectural' "
            "and selector.unit='linear_row'"
        )
    if cat.estimator["name"] not in _TEMPORAL_FILL_ESTIMATORS:
        raise ConfigError("temporal-fill requires a declared temporal-fill estimator")
    data = kwargs["data"]
    model = kwargs["model"]
    training = kwargs["training"]
    optimizer = kwargs["optimizer"]
    required = (
        (data["dataset"], "MNIST", "data.dataset='MNIST'"),
        (model["name"], "linear_classifier", "model.name='linear_classifier'"),
        (data["batch_size"], 256, "data.batch_size=256"),
        (model["input_dim"], 784, "model.input_dim=784"),
        (model["output_dim"], 10, "model.output_dim=10"),
        (model["bias"], True, "model.bias=true"),
        (model["activation"], "none", "model.activation='none'"),
        (model["hidden_dims"], (), "model.hidden_dims=[]"),
        (training["epochs"], 10, "training.epochs=10"),
        (training["loss"], "cross_entropy", "training.loss='cross_entropy'"),
        (optimizer["rule"], "momentum", "optimizer.rule='momentum'"),
        (optimizer["learning_rate"], 1.0, "optimizer.learning_rate=1.0"),
        (optimizer.get("momentum"), 0.9, "optimizer.momentum=0.9"),
        (optimizer["weight_decay"], 0.0, "optimizer.weight_decay=0.0"),
        (optimizer["grad_clip_norm"], 0.0, "optimizer.grad_clip_norm=0.0"),
    )
    for actual, expected, description in required:
        if actual != expected:
            raise ConfigError(f"temporal-fill requires {description}")
    if kwargs["experiment"].seed not in {0, 1, 2}:
        raise ConfigError("temporal-fill requires experiment.seed in {0,1,2}")


def _resolve_extends(
    path: Path,
    document: Mapping[str, Any],
    *,
    stack: tuple[Path, ...],
) -> Mapping[str, Any]:
    """Implement the resolve extends operation for the supplied inputs."""
    repo_root = Path(__file__).resolve().parents[2]
    resolved_path = path.resolve()
    if resolved_path in stack:
        cycle = " -> ".join(p.as_posix() for p in (*stack, resolved_path))
        raise ConfigError(f"extends cycle detected: {cycle}")
    _forbid_unknown_keys(document, _EXTENDABLE_ROOT_KEYS, "root")
    parent_refs = document.get("extends")
    if parent_refs is None:
        return {key: value for key, value in document.items() if key != "extends"}
    if isinstance(parent_refs, str) or not isinstance(parent_refs, (list, tuple)):
        raise ConfigError("extends must be an ordered list of relative paths")
    parent_resolved: Mapping[str, Any] = {}
    for parent_ref in parent_refs:
        if not isinstance(parent_ref, str):
            raise ConfigError("extends entries must be relative string paths")
        if Path(parent_ref).is_absolute():
            raise ConfigError("extends entries must be relative string paths")
        parent_path = (path.parent / parent_ref).resolve()
        try:
            parent_path.relative_to(repo_root)
        except ValueError:
            raise ConfigError("extends entries must stay inside the repository") from None
        parent = load_toml(parent_path)
        parent_part = _resolve_extends(parent_path, parent, stack=(*stack, resolved_path))
        parent_resolved = _deep_merge(parent_resolved, parent_part)
    child = {key: value for key, value in document.items() if key != "extends"}
    return _deep_merge(parent_resolved, child)

def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Implement the deep merge operation for the supplied inputs."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged

def _plain_mapping(value: Mapping[str, Any], *, context: str) -> dict[str, Any]:
    """Implement the plain mapping operation for the supplied inputs."""
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context} must be a table")
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ConfigError(f"{context} contains a non-string key")
        if isinstance(item, Mapping):
            result[key] = _plain_mapping(item, context=f"{context}.{key}")
        elif isinstance(item, list):
            result[key] = tuple(item)
        else:
            result[key] = item
    return result

def _forbid_unknown_keys(
    table: Mapping[str, Any],
    allowed: frozenset[str] | set[str],
    context: str,
) -> None:
    """Implement the forbid unknown keys operation for the supplied inputs."""
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown key(s) in {context}: {unknown}")

def _require_keys(
    table: Mapping[str, Any],
    context: str,
    *,
    required: set[str] | frozenset[str],
    optional: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Implement the require keys operation for the supplied inputs."""
    _forbid_unknown_keys(table, set(required) | set(optional), context)
    missing = sorted(set(required) - set(table))
    if missing:
        raise ConfigError(f"missing required key(s) in {context}: {missing}")

def _require_table(table: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    """Implement the require table operation for the supplied inputs."""
    if key not in table:
        raise ConfigError(f"missing required [{key}] table")
    value = table[key]
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context}.{key} must be a table")
    return value

def _require_bool(value: Any, context: str) -> bool:
    """Implement the require bool operation for the supplied inputs."""
    if not isinstance(value, bool):
        raise ConfigError(f"{context} must be a boolean")
    return value

def _require_true(value: Any, context: str) -> bool:
    """Implement the require true operation for the supplied inputs."""
    value = _require_bool(value, context)
    if value is not True:
        raise ConfigError(f"{context} must be true")
    return value

def _require_int(value: Any, context: str) -> int:
    """Implement the require int operation for the supplied inputs."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{context} must be an integer")
    return value

def _require_uint64(value: Any, context: str) -> int:
    """Implement the require uint64 operation for the supplied inputs."""
    value = _require_int(value, context)
    if not 0 <= value < 2**64:
        raise ConfigError(f"{context} must be in [0, 2^64)")
    return value

def _require_number(value: Any, context: str) -> int | float:
    """Implement the require number operation for the supplied inputs."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{context} must be numeric")
    return value

def _require_positive_number(value: Any, context: str) -> float:
    """Return a finite positive number from parser input."""

    result = _require_finite_json_number(value, context)
    if result <= 0.0:
        raise ConfigError(f"{context} must be positive")
    return result

def _require_literal(value: Any, expected: str, context: str) -> str:
    """Return a closed string literal from parser input."""

    if value != expected:
        raise ConfigError(f"{context} must be {expected!r}")
    return expected

def _validate_experiment_filename(source: Path) -> None:
    """Reject old product basenames while permitting runner-owned resolved inputs."""

    if source.name not in {"experiment.toml", "resolved.toml"}:
        raise ConfigError("ordinary scientific config filename must be experiment.toml or resolved.toml")

def _validate_use_case(table: Mapping[str, Any]) -> Mapping[str, Any]:
    """Implement the validate use case operation for the supplied inputs."""
    _require_keys(table, "use_case", required={"name", "protocol_id"})
    name = table["name"]
    protocol_id = table["protocol_id"]
    if not isinstance(name, str):
        raise ConfigError("use_case.name must be a string")
    if not isinstance(protocol_id, str):
        raise ConfigError("use_case.protocol_id must be a string")
    protocols = _USE_CASE_PROTOCOLS.get(name)
    if protocols is None or protocol_id not in protocols:
        raise ConfigError(
            "unsupported use_case/protocol_id pair: "
            f"({name!r}, {protocol_id!r})"
        )
    return dict(table)

def _validate_data(table: Mapping[str, Any]) -> Mapping[str, Any]:
    """Implement the validate data operation for the supplied inputs."""
    _require_keys(
        table,
        "data",
        required={
            "dataset",
            "root",
            "prepared_manifest",
            "batch_size",
            "eval_batch_size",
            "num_workers",
            "pin_memory",
        },
        optional={"subset"},
    )
    for key in ("batch_size", "eval_batch_size", "num_workers"):
        _require_int(table[key], f"data.{key}")
    for key in ("root", "prepared_manifest"):
        _validate_scientific_repo_relative_path(table[key], f"data.{key}")
    subset = table.get("subset")
    if subset is not None:
        _validate_data_subset(subset)
    _require_bool(table["pin_memory"], "data.pin_memory")
    return dict(table)

def _validate_data_subset(table: Any) -> Mapping[str, Any]:
    """Validate the optional bounded-data table for schema 1.1 configs."""

    if not isinstance(table, Mapping):
        raise ConfigError("data.subset must be a table")
    _require_keys(
        table,
        "data.subset",
        required={"train_examples", "val_examples", "selection"},
    )
    for key in ("train_examples", "val_examples"):
        value = _require_int(table[key], f"data.subset.{key}")
        if value <= 0:
            raise ConfigError(f"data.subset.{key} must be positive")
    selection = table["selection"]
    if selection != "first_after_seeded_shuffle":
        raise ConfigError(
            "data.subset.selection must be 'first_after_seeded_shuffle'"
        )
    return dict(table)


def _typed_data(table: Mapping[str, Any]) -> DataConfig:
    """Convert one validated data mapping into its frozen runtime record."""

    subset = table.get("subset")
    return DataConfig(
        dataset=str(table["dataset"]),
        root=str(table["root"]),
        prepared_manifest=str(table["prepared_manifest"]),
        batch_size=int(table["batch_size"]),
        eval_batch_size=int(table["eval_batch_size"]),
        num_workers=int(table["num_workers"]),
        pin_memory=bool(table["pin_memory"]),
        subset=(
            None
            if subset is None
            else DataSubsetConfig(
                train_examples=int(subset["train_examples"]),
                val_examples=int(subset["val_examples"]),
                selection=str(subset["selection"]),
            )
        ),
    )

def _validate_scientific_repo_relative_path(value: Any, context: str) -> PurePosixPath:
    """Validate a scientific config path without requiring it to exist.

    Args:
        value: Candidate path value from a scientific config.
        context: Field name used in errors.

    Returns:
        POSIX-normalised repository-relative path.

    Raises:
        ConfigError: If the value is empty, absolute, drive-qualified, UNC, or
            escapes the repository.
    """

    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context} must be a non-empty repository-relative path")
    windows_path = PureWindowsPath(value)
    if windows_path.is_absolute() or windows_path.drive or value.startswith("\\\\"):
        raise ConfigError(f"{context} must be a repository-relative path")
    normalised = value.replace("\\", "/")
    posix_path = PurePosixPath(normalised)
    if posix_path.is_absolute() or ".." in posix_path.parts:
        raise ConfigError(f"{context} must be a repository-relative path inside the repository")
    if not posix_path.parts:
        raise ConfigError(f"{context} must be a non-empty repository-relative path")
    return posix_path

def _validate_model(table: Mapping[str, Any], *, protocol_id: str) -> Mapping[str, Any]:
    """Implement the validate model operation for the supplied inputs."""
    if protocol_id in TARGET_PROTOCOL_IDS:
        try:
            return validate_model_card(protocol_id, table)
        except ProtocolCardError as exc:
            raise ConfigError(str(exc)) from exc
    try:
        required, optional = _MODEL_CARD_SCHEMAS[protocol_id]
    except KeyError as exc:
        raise ConfigError(f"model card is not defined for protocol_id {protocol_id!r}") from exc
    _require_keys(table, f"model[{protocol_id}]", required=required, optional=optional)
    for key in ("input_dim", "output_dim"):
        _require_int(table[key], f"model.{key}")
    if not isinstance(table["hidden_dims"], tuple):
        raise ConfigError("model.hidden_dims must be an array")
    _require_bool(table["bias"], "model.bias")
    return dict(table)


def _typed_model(table: Mapping[str, Any]) -> ModelConfig:
    """Convert one validated model table into its frozen runtime record."""

    return ModelConfig(
        name=str(table["name"]),
        activation=table.get("activation"),
        bias=table.get("bias"),
        hidden_dims=table.get("hidden_dims"),
        input_dim=table.get("input_dim"),
        output_dim=table.get("output_dim"),
    )

def _validate_quantum_root(
    raw: Mapping[str, Any],
    *,
    protocol_id: str,
) -> Mapping[str, Any] | None:
    """Validate the schema 1.1 ``[quantum]`` table when a quantum protocol needs it."""

    vqc252_protocols = {
        "quantum_vqc_vine_252",
        "twomoons_vqc252",
    }
    quantum_protocols = vqc252_protocols | {"synthetic_binary_vqc120"}
    if protocol_id not in quantum_protocols:
        if "quantum" in raw:
            raise ConfigError(f"[quantum] is unsupported for {protocol_id!r}")
        return None
    table = _require_table(raw, "quantum", "root")
    required_quantum_keys = {"backend", "shots_per_expectation", "parameter_shift"}
    _require_keys(
        table,
        "quantum",
        required=required_quantum_keys,
    )
    backend = table["backend"]
    if not isinstance(backend, str) or not backend:
        raise ConfigError("quantum.backend must be a non-empty string")
    expected_backend = {
        "synthetic_binary_vqc120": "vqc120_statevector_shots",
        "twomoons_vqc252": "vqc252_statevector_shots",
        "quantum_vqc_vine_252": "vqc252_statevector_shots",
    }[protocol_id]
    if backend != expected_backend:
        raise ConfigError(
            f"quantum.backend must be {expected_backend!r} for {protocol_id!r}"
        )
    _require_int(table["shots_per_expectation"], "quantum.shots_per_expectation")
    if int(table["shots_per_expectation"]) <= 0:
        raise ConfigError("quantum.shots_per_expectation must be positive")
    parameter_shift = _require_bool(table["parameter_shift"], "quantum.parameter_shift")
    if parameter_shift is not True:
        raise ConfigError("quantum.parameter_shift must be true")
    return dict(table)

def _validate_federated_root(
    raw: Mapping[str, Any],
    *,
    protocol_id: str,
) -> Mapping[str, Any] | None:
    """Validate the schema 1.1 ``[federated]`` table for the federated protocol."""

    if protocol_id != "federated_cifar10_resnet18":
        if "federated" in raw:
            raise ConfigError(f"[federated] is unsupported for {protocol_id!r}")
        return None
    table = _require_table(raw, "federated", "root")
    _require_keys(
        table,
        "federated",
        required={
            "client_count",
            "clients_per_round",
            "local_steps_per_round",
            "serialization",
        },
    )
    client_count = _require_int(table["client_count"], "federated.client_count")
    clients_per_round = _require_int(
        table["clients_per_round"],
        "federated.clients_per_round",
    )
    local_steps_per_round = _require_int(
        table["local_steps_per_round"],
        "federated.local_steps_per_round",
    )
    serialization = table["serialization"]
    if client_count != 4:
        raise ConfigError("federated.client_count must be 4")
    if clients_per_round != 4:
        raise ConfigError("federated.clients_per_round must be 4")
    if local_steps_per_round != 32:
        raise ConfigError("federated.local_steps_per_round must be 32")
    if serialization != "indexed_fp32":
        raise ConfigError("federated.serialization must be 'indexed_fp32'")
    return dict(table)

def _validate_control(table: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate one [control] table without protocol ownership checks.

    Inputs are one resolved schema 1.1 control table.
    Output is a plain mapping with the same public config shape.
    The caller validates protocol ownership after [use_case] is known.
    """

    _require_keys(table, "control", required={"kind"}, optional={"compute_level"})
    kind = str(table["kind"])
    if kind not in _CONTROL_KINDS:
        raise ConfigError(f"unsupported control.kind: {kind!r}")
    compute_level = table.get("compute_level")
    if kind == "baseline_cpp":
        if compute_level != "cpp_kernel":
            raise ConfigError("control.kind='baseline_cpp' requires control.compute_level='cpp_kernel'")
    elif compute_level is not None:
        raise ConfigError("control.compute_level is permitted only for baseline_cpp")
    return dict(table)

def _validate_protocol_control_pair(
    protocol_id: str,
    control: Mapping[str, Any] | None,
) -> None:
    """Reject control kinds that are not owned by the selected protocol.

    Inputs are the resolved protocol_id and optional validated [control] table.
    Output is None when no control is present or the pair is allowed.
    The check is closed and runs before support lookup or model construction.
    """

    if control is None:
        return
    kind = str(control["kind"])
    allowed_protocols = _CONTROL_PROTOCOLS.get(kind, frozenset())
    if protocol_id not in allowed_protocols:
        raise ConfigError(
            "unsupported protocol-control pair: "
            f"protocol_id={protocol_id!r}, control.kind={kind!r}"
        )

def _parser_known_candidate_count(
    *,
    use_case: Mapping[str, Any],
    model: Mapping[str, Any],
    protocol: Mapping[str, Any] | None,
    selector_unit: str,
) -> int | None:
    """Return candidate count when schema metadata proves it before model construction."""

    if selector_unit in {"coordinate", "flat_parameter", "linear_row"}:
        if not isinstance(model.get("hidden_dims"), tuple):
            return None
        if tuple(model["hidden_dims"]):
            return None
        input_dim = _require_int(model.get("input_dim"), "model.input_dim")
        output_dim = _require_int(model.get("output_dim"), "model.output_dim")
        bias = _require_bool(model.get("bias"), "model.bias")
        return output_dim * (input_dim + int(bias))
    if selector_unit == "expert" and use_case.get("protocol_id") == "moe_wikitext2":
        if protocol is None:
            return None
        return _require_int(protocol.get("expert_count"), "protocol.expert_count")
    if selector_unit == "quantum_parameter":
        protocol_id = use_case.get("protocol_id")
        if protocol_id == "synthetic_binary_vqc120":
            return 120
        if protocol_id in {"twomoons_vqc252", "quantum_vqc_vine_252"}:
            return 252
    if selector_unit == "vine_d8_window":
        return _require_int(model.get("input_dim"), "model.input_dim")
    return None

def _validate_lowrank_rank(config: ResolvedConfig) -> None:
    """Reject learned LowRank ranks that saturate the coordinate dimension.

    Args:
        config: Resolved config with validated CAT and model fields.

    Raises:
        ConfigError: If ``2 * r_max + 1 >= d`` for learned LRE.
    """

    cat = config.cat
    if cat is None or cat.estimator.get("name") != "lowrank_diagonal":
        return
    lowrank = cat.estimator.get("lowrank")
    if not isinstance(lowrank, Mapping):
        raise ConfigError("CAT.estimator.lowrank is required for lowrank_diagonal")
    r_max = _require_int(lowrank.get("r_max"), "CAT.estimator.lowrank.r_max")
    if r_max < 0:
        raise ConfigError("CAT.estimator.lowrank.r_max must be non-negative")
    if r_max == 0:
        return
    from .workloads import lowrank_memory_metadata_for_config

    metadata = lowrank_memory_metadata_for_config(config)
    parameter_count = int(metadata.parameter_count)
    if 2 * r_max + 1 >= parameter_count:
        raise ConfigError("LowRank rank must satisfy 2 * r_max + 1 < parameter_count")

def _is_heldout_gradient_document(document: Mapping[str, Any]) -> bool:
    """Return whether heldout gradient document holds."""
    diagnostic = document.get("diagnostic")
    if not isinstance(diagnostic, Mapping):
        return False
    return diagnostic.get("kind") == "heldout_gradient"


_ORDINARY_DIAGNOSTIC_KINDS: Final[frozenset[str]] = frozenset(
    {"linear_mnist_history", "linear_mnist_temporal_fill"}
)
_TEMPORAL_FILL_ESTIMATORS: Final[frozenset[str]] = frozenset(
    {"zero", "lowrank_diagonal", "last_exact", "cumulative_mean", "ema", "max_lookback_mean"}
)

def _validate_diagnostic(table: Mapping[str, Any]) -> Mapping[str, Any]:
    """Implement the validate diagnostic operation for the supplied inputs."""
    _require_keys(table, "diagnostic", required={"kind", "heldout_gradient"})
    if table["kind"] != "heldout_gradient":
        raise ConfigError(f"unsupported diagnostic.kind: {table['kind']!r}")
    if not isinstance(table["heldout_gradient"], Mapping):
        raise ConfigError(
            f"diagnostic.heldout_gradient must be a table, got {table['heldout_gradient']!r}"
        )
    heldout = _require_table(table, "heldout_gradient", "diagnostic")
    unknown = set(heldout) - {
        "snapshot_epoch", "work_gradient_count", "holdout_gradient_count",
        "selector", "active_ratio", "estimator", "rank", "ridge", "history_length",
    }
    if unknown:
        values = ", ".join(f"diagnostic.heldout_gradient.{key}={heldout[key]!r}" for key in sorted(unknown))
        raise ConfigError(f"unknown key(s) in diagnostic.heldout_gradient: {values}")
    _require_keys(
        heldout,
        "diagnostic.heldout_gradient",
        required={
            "snapshot_epoch",
            "work_gradient_count",
            "holdout_gradient_count",
            "selector",
            "active_ratio",
            "estimator",
        },
        optional={"rank", "ridge", "history_length"},
    )
    if heldout["selector"] != "fixed_linear_row":
        raise ConfigError(f"diagnostic.heldout_gradient.selector must be 'fixed_linear_row', got {heldout['selector']!r}")
    estimator = heldout["estimator"]
    if not isinstance(estimator, str) or estimator not in {"zero", "lowrank_diagonal", "history_svd_ridge"}:
        raise ConfigError(
            f"unsupported diagnostic.heldout_gradient.estimator: {estimator!r}"
        )
    for key in ("snapshot_epoch", "work_gradient_count", "holdout_gradient_count"):
        if not isinstance(heldout[key], int) or isinstance(heldout[key], bool):
            raise ConfigError(f"diagnostic.heldout_gradient.{key} must be an integer, got {heldout[key]!r}")
    if int(heldout["snapshot_epoch"]) not in {1, 2, 5, 9, 10}:
        raise ConfigError(f"diagnostic.heldout_gradient.snapshot_epoch must be one of 1, 2, 5, 9, or 10, got {heldout['snapshot_epoch']!r}")
    for key in ("work_gradient_count", "holdout_gradient_count"):
        if int(heldout[key]) != 256:
            raise ConfigError(f"diagnostic.heldout_gradient.{key} must be 256, got {heldout[key]!r}")
    active_ratio = heldout["active_ratio"]
    if not isinstance(active_ratio, (int, float)) or isinstance(active_ratio, bool) or active_ratio != 0.1:
        raise ConfigError(f"diagnostic.heldout_gradient.active_ratio must be 0.1, got {active_ratio!r}")
    if estimator == "zero":
        forbidden = {"rank", "ridge", "history_length"} & set(heldout)
    elif estimator == "lowrank_diagonal":
        missing = {"rank", "ridge"} - set(heldout)
        if missing:
            raise ConfigError(
                "missing required key(s) in diagnostic.heldout_gradient: "
                f"{sorted(missing)}"
            )
        forbidden = {"history_length"} & set(heldout)
    else:
        missing = {"rank", "ridge", "history_length"} - set(heldout)
        if missing:
            raise ConfigError(
                "missing required key(s) in diagnostic.heldout_gradient: "
                f"{sorted(missing)}"
            )
        forbidden = set()
    if forbidden:
        values = ", ".join(f"diagnostic.heldout_gradient.{key}={heldout[key]!r}" for key in sorted(forbidden))
        raise ConfigError(
            "unknown/inapplicable key(s) in diagnostic.heldout_gradient: "
            f"{values}"
        )
    if estimator != "zero":
        rank = heldout["rank"]
        if not isinstance(rank, int) or isinstance(rank, bool) or rank != 16:
            raise ConfigError(f"diagnostic.heldout_gradient.rank must be 16, got {rank!r}")
        ridge = heldout["ridge"]
        if not isinstance(ridge, (int, float)) or isinstance(ridge, bool) or ridge != 1e-6:
            raise ConfigError(f"diagnostic.heldout_gradient.ridge must be 1e-6, got {ridge!r}")
    if estimator == "history_svd_ridge":
        history_length = heldout["history_length"]
        if not isinstance(history_length, int) or isinstance(history_length, bool) or history_length != 256:
            raise ConfigError(f"diagnostic.heldout_gradient.history_length must be 256, got {history_length!r}")
    return {
        "kind": "heldout_gradient",
        "heldout_gradient": HeldoutGradientDiagnosticConfig(
            snapshot_epoch=int(heldout["snapshot_epoch"]),
            work_gradient_count=int(heldout["work_gradient_count"]),
            holdout_gradient_count=int(heldout["holdout_gradient_count"]),
            selector=str(heldout["selector"]),
            active_ratio=float(heldout["active_ratio"]),
            estimator=str(heldout["estimator"]),
            rank=(int(heldout["rank"]) if "rank" in heldout else None),
            ridge=(float(heldout["ridge"]) if "ridge" in heldout else None),
            history_length=(int(heldout["history_length"]) if "history_length" in heldout else None),
        ),
    }

def _split_scalars_and_tables(
    table: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    """Implement the split scalars and tables operation for the supplied inputs."""
    scalars: dict[str, Any] = {}
    tables: dict[str, Mapping[str, Any]] = {}
    for key, value in table.items():
        if isinstance(value, Mapping):
            tables[key] = value
        else:
            scalars[key] = value
    return scalars, tables

def _emit_table(lines: list[str], path: tuple[str, ...], table: Mapping[str, Any]) -> None:
    """Implement the emit table operation for the supplied inputs."""
    lines.append(f"[{'.'.join(path)}]")
    scalars, tables = _split_scalars_and_tables(table)
    for key in sorted(scalars):
        lines.append(f"{key} = {_toml_value(scalars[key])}")
    for key, value in sorted(tables.items(), key=lambda item: item[0]):
        lines.append("")
        _emit_table(lines, (*path, key), value)

def _toml_value(value: Any) -> str:
    """Implement the toml value operation for the supplied inputs."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise ConfigError(f"unsupported value for canonical TOML serialisation: {value!r}")
def _require_finite_json_number(value: Any, context: str) -> float:
    """Return a finite JSON number.

    Args:
        value: Candidate number.
        context: Error context.

    Returns:
        The value as a float.

    Raises:
        ConfigError: If the value is not finite.
    """

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{context} must be finite")
    return result
_ROOT_KEYS = frozenset({
    "experiment", "use_case", "data", "model", "quantum", "federated",
    "training", "optimizer", "control", "CAT", "diagnostic", "protocol",
})
_EXTENDABLE_ROOT_KEYS = _ROOT_KEYS | {"extends", "graph_scaling"}
_USE_CASE_PROTOCOLS = ACTIVE_USE_CASE_PROTOCOLS
_PROTOCOL_SCHEDULES = {protocol_id: ("constant", {}) for protocols in _USE_CASE_PROTOCOLS.values() for protocol_id in protocols}
_PROTOCOL_SCHEDULES.update({
    "transformer_wikitext2": ("linear_warmup_epochs_cosine", {"warmup_epochs": 5, "warmup_start_factor": 0.001, "min_learning_rate": 1e-5}),
    "moe_wikitext2": ("linear_warmup_epochs_cosine", {"warmup_epochs": 5, "warmup_start_factor": 0.001, "min_learning_rate": 1e-5}),
    "bert_glue_full": ("linear_warmup_fraction_linear_decay", {"warmup_fraction": 0.1, "start_learning_rate": 0.0, "final_learning_rate": 0.0}),
    "bert_glue_houlsby_peft": ("linear_warmup_fraction_linear_decay", {"warmup_fraction": 0.1, "start_learning_rate": 0.0, "final_learning_rate": 0.0}),
    "cifar10_kd": ("cosine", {"min_learning_rate": 1e-5}),
    "cifar10_loss_sampling": ("cosine", {"min_learning_rate": 1e-5}),
})
_MIXED_PRECISION_PROTOCOLS = frozenset({"transformer_wikitext2", "moe_wikitext2"})
_BASE_MODEL_CARD_KEYS = frozenset({"name", "input_dim", "hidden_dims", "activation", "output_dim", "bias"})
_MODEL_CARD_SCHEMAS = {protocol_id: (_BASE_MODEL_CARD_KEYS, frozenset()) for protocols in _USE_CASE_PROTOCOLS.values() for protocol_id in protocols}
_CONTROL_KINDS = frozenset({"baseline_torch", "baseline_cpp", "full_exact", "producer", "teacher_prerequisite"})
_DIRECT_GENERATED_UPDATE_PROTOCOLS = frozenset({
    "synthetic_gradient_variance",
    "synthetic_gradient_quadratic",
    "synthetic_gradient_toeplitz",
    "synthetic_heavy_tail_copula",
    "vine_d8_synthetic",
})
_FULL_CONTROL_PROTOCOLS = ACTIVE_CONTROL_PROTOCOLS["full_exact"]
_PRODUCER_PROTOCOLS = ACTIVE_CONTROL_PROTOCOLS["producer"]
_TEACHER_PREREQUISITE_PROTOCOLS = ACTIVE_CONTROL_PROTOCOLS["teacher_prerequisite"]
_BASELINE_CPP_PROTOCOLS = ACTIVE_CONTROL_PROTOCOLS["baseline_cpp"]
_BASELINE_TORCH_PROTOCOLS = frozenset(protocol_id for protocols in _USE_CASE_PROTOCOLS.values() for protocol_id in protocols)
_CONTROL_PROTOCOLS = ACTIVE_CONTROL_PROTOCOLS
_SCHEDULED_SNAPSHOT_PROTOCOLS = frozenset({
    "mnist_linear", "mnist_mlp", "mnist_convnet", "fashion_linear", "fashion_mlp",
    "fashion_convnet", "cifar10_resnet18", "cifar10_kd", "cifar10_loss_sampling", "transformer_wikitext2", "moe_wikitext2",
    "bert_glue_full", "bert_glue_houlsby_peft", "movielens_dlrm",
    "federated_cifar10_resnet18", "twomoons_vqc252", "synthetic_binary_vqc120",
    "quantum_vqc_vine_252", "synthetic_heavy_tail_copula", "student_mnist49",
})
_ESTIMATOR_NAMES = frozenset({"zero", "lowrank_diagonal", "history_svd_ridge", "known_law_conditional", "warmup_historical_mean", "last_exact", "cumulative_mean", "ema", "max_lookback_mean", "student_t_copula", "vine_copula"})
