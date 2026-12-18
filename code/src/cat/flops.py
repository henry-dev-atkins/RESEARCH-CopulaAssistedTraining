"""Direct calculated FLOP formulas for CAT ordinary and validation paths."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Mapping, Sequence

from cat.options import (
    ConstantSchedule,
    CosineSchedule,
    EpochWarmupCosineSchedule,
    FractionWarmupLinearSchedule,
    OptimizerOptions,
    PSDOptions,
)
from cat.recording import CANONICAL_SECTION_IDS

DormantSemantics = Literal["none", "estimated", "logical_zero"]

INT64_MAX: Final[int] = 2**63 - 1
FLOP_SECTION_IDS: Final[tuple[str, ...]] = CANONICAL_SECTION_IDS


class LowRankFlopFactError(ValueError):
    """Report missing or inconsistent facts for an executed LowRank operation."""


class TemporalFlopFactError(ValueError):
    """Report missing or invalid facts for an executed temporal operation."""


class FlopCountError(OverflowError):
    """Report an integer FLOP count outside the nonnegative int64 range."""

    def __init__(self, field: str, observed: int) -> None:
        """Initialise the FlopCountError from the supplied arguments."""
        self.field = field
        self.observed = observed
        super().__init__(f"{field} exceeds checked int64 range")


def require_lowrank_flop_facts(
    *, active: int, dormant: int, rank: int,
    observe: Mapping[str, object] | None, query: Mapping[str, object] | None,
) -> None:
    """Require realised facts only for LowRank operations that actually execute."""

    for name, value in (("active", active), ("dormant", dormant), ("rank", rank)):
        if type(value) is not int or value < 0 or value > INT64_MAX:
            raise LowRankFlopFactError(f"LowRank dimension {name} must be a nonnegative int64")
    if active > 0:
        required = ("retained_rank", "projection_count", "rank_truncation_step_count",
                    "diagonal_projection_counts")
        if observe is None or any(observe.get(name) is None for name in required):
            raise LowRankFlopFactError("LowRank observation FLOP facts or diagonal projection counts are missing")
        for name in ("retained_rank", "projection_count", "rank_truncation_step_count"):
            value = observe[name]
            minimum = 1 if name == "projection_count" else 0
            if type(value) is not int or value < minimum or value > INT64_MAX:
                raise LowRankFlopFactError(f"LowRank observation fact {name} must be a checked integer")
        diagonal_counts = observe["diagonal_projection_counts"]
        if (not isinstance(diagonal_counts, (tuple, list))
                or any(type(value) is not int or value < 0 or value > INT64_MAX for value in diagonal_counts)):
            raise LowRankFlopFactError("LowRank diagonal projection counts must be checked integers")
    if dormant > 0 and rank > 0:
        required = ("rescue_count", "eigen_floor_rescue_count", "jitter_retry_count",
                    "rescue_arithmetic_flops", "active_diagonal_clamp_count",
                    "conditional_variance_roundoff_clamp_count", "psd_jitter_used_last")
        if query is None or any(query.get(name) is None for name in required):
            raise LowRankFlopFactError("LowRank query FLOP facts are missing")
        for name in required[:-1]:
            value = query[name]
            if type(value) is not int or value < 0 or value > INT64_MAX:
                raise LowRankFlopFactError(f"LowRank query fact {name} must be a nonnegative int64")
        jitter = query["psd_jitter_used_last"]
        if type(jitter) not in (int, float) or not math.isfinite(jitter) or jitter < 0:
            raise LowRankFlopFactError("LowRank query jitter fact must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class StepFlops:
    """Reconciled calculated FLOPs for one complete training step.

    Args:
        operation_flops: Direct operation totals keyed by operation ID.
        operation_sections: Canonical section owner keyed by operation ID.
        section_flops: Section totals keyed by canonical section ID.
        step_flops: Sum of all section totals.

    Returns:
        Immutable direct totals for one realised step.
    """

    operation_flops: dict[str, int]
    operation_sections: dict[str, str]
    section_flops: dict[str, int]
    step_flops: int
    physical_norm_flops: int

    def __post_init__(self) -> None:
        """Validate and freeze nested FLOP maps after reconciliation."""

        operations = _checked_operation_flops(self.operation_flops)
        owners = _checked_operation_sections(self.operation_sections)
        _validate_step_values(operations, owners, self.section_flops, self.step_flops, self.physical_norm_flops)

        object.__setattr__(self, "operation_flops", MappingProxyType(dict(self.operation_flops)))
        object.__setattr__(self, "operation_sections", MappingProxyType(dict(self.operation_sections)))
        object.__setattr__(self, "section_flops", MappingProxyType(dict(self.section_flops)))


@dataclass(frozen=True, slots=True)
class PartialStepFlops:
    """Checked known operations and explicitly incomplete sections for one step."""

    operation_flops: dict[str, int]
    operation_sections: dict[str, str]
    section_flops: dict[str, int | None]
    missing_components: tuple[tuple[str, str, str], ...]
    physical_norm_flops: int | None

    def __post_init__(self) -> None:
        """Validate and freeze nested partial FLOP maps."""

        operations = _checked_operation_flops(self.operation_flops)
        owners = _checked_operation_sections(self.operation_sections)
        _validate_partial_values(operations, owners, self.section_flops, self.missing_components, self.physical_norm_flops)

        object.__setattr__(self, "operation_flops", MappingProxyType(dict(self.operation_flops)))
        object.__setattr__(self, "operation_sections", MappingProxyType(dict(self.operation_sections)))
        object.__setattr__(self, "section_flops", MappingProxyType(dict(self.section_flops)))


def build_partial_step_flops(
        *, operation_flops: Mapping[str, int], operation_sections: Mapping[str, str],
        complete_sections: Sequence[str], missing_components: Sequence[tuple[str, str, str]],
        physical_norm_flops: int | None,
        ) -> PartialStepFlops:
    """Validate known operation counts and identify unknown section totals."""

    operations = _checked_operation_flops(operation_flops)
    owners = _checked_operation_sections(operation_sections)
    if set(operations) != set(owners):
        raise ValueError("operation counts and owners must have identical keys")
    complete = tuple(complete_sections)
    if len(set(complete)) != len(complete) or any(name not in FLOP_SECTION_IDS for name in complete):
        raise ValueError("complete sections must be unique canonical sections")
    missing = tuple(missing_components)
    if any(
            not isinstance(item, tuple) or len(item) != 3
            or any(not isinstance(value, str) or not value for value in item)
            or item[1] not in FLOP_SECTION_IDS or item[1] in complete
            for item in missing):
        raise ValueError("missing components require an incomplete canonical section")
    if not missing and physical_norm_flops is not None:
        raise ValueError("partial FLOP evidence requires a missing fact")
    if len({item[0] for item in missing}) != len(missing):
        raise ValueError("missing component IDs must be unique")
    if set(FLOP_SECTION_IDS) - set(complete) != {item[1] for item in missing}:
        raise ValueError("each incomplete section requires a missing component")
    sections: dict[str, int | None] = {name: None for name in FLOP_SECTION_IDS}
    for section in complete:
        sections[section] = checked_int64(
            sum(value for name, value in operations.items() if owners[name] == section),
            f"section_flops.{section}",
        )
    if len(complete) == len(FLOP_SECTION_IDS):
        checked_int64(sum(sections.values()), "step_flops")
    physical = None if physical_norm_flops is None else checked_int64(physical_norm_flops, "physical_norm_flops")
    return PartialStepFlops(operations, owners, sections, missing, physical)


def build_step_flops(
    *,
    operation_flops: Mapping[str, int],
    operation_sections: Mapping[str, str],
    section_flops: Mapping[str, int] | None = None,
    physical_norm_flops: int,
) -> StepFlops:
    """Build one checked FLOP row from operation totals and section owners.

    Args:
        operation_flops: Direct operation FLOP totals keyed by operation ID.
        operation_sections: Canonical owner section keyed by operation ID.
        section_flops: Optional declared section totals to reconcile.

    Returns:
        Reconciled operation, owner, section, and step totals.
    """

    checked_operations = _checked_operation_flops(operation_flops)
    checked_owners = _checked_operation_sections(operation_sections)
    missing = sorted(set(checked_operations) - set(checked_owners))
    if missing:
        raise ValueError("missing operation owner: " + ", ".join(missing))
    extra = sorted(set(checked_owners) - set(checked_operations))
    if extra:
        raise ValueError("operation owner without FLOPs: " + ", ".join(extra))
    derived_sections = {section: 0 for section in FLOP_SECTION_IDS}
    for operation, value in checked_operations.items():
        owner = checked_owners[operation]
        derived_sections[owner] = checked_int64(
            derived_sections[owner] + value,
            f"section_flops.{owner}",
        )
    if section_flops is not None:
        checked_sections = _checked_section_flops(section_flops)
        if checked_sections != derived_sections:
            raise ValueError("section FLOP mismatch")
    total = checked_int64(sum(derived_sections.values()), "step_flops")
    physical = checked_int64(physical_norm_flops, "physical_norm_flops")
    return StepFlops(
        operation_flops=checked_operations,
        operation_sections=checked_owners,
        section_flops=derived_sections,
        step_flops=total,
        physical_norm_flops=physical,
    )


def _validate_step_values(
    operations: Mapping[str, int], owners: Mapping[str, str], sections: Mapping[str, int],
    total: int, physical: int,
) -> None:
    """Validate a complete FLOP record independently of its builder."""

    if set(operations) != set(owners):
        raise ValueError("operation counts and owners must have identical keys")
    derived = {section: 0 for section in FLOP_SECTION_IDS}
    for operation, value in operations.items():
        owner = owners[operation]
        derived[owner] = checked_int64(derived[owner] + value, f"section_flops.{owner}")
    if _checked_section_flops(sections) != derived:
        raise ValueError("section FLOP mismatch")
    if checked_int64(total, "step_flops") != checked_int64(sum(derived.values()), "step_flops"):
        raise ValueError("step FLOP total mismatch")
    checked_int64(physical, "physical_norm_flops")


def _validate_partial_values(
    operations: Mapping[str, int], owners: Mapping[str, str], sections: Mapping[str, int | None],
    missing_components: Sequence[tuple[str, str, str]], physical: int | None,
) -> None:
    """Validate a partial FLOP record independently of its builder."""

    if set(operations) != set(owners):
        raise ValueError("operation counts and owners must have identical keys")
    complete = tuple(section for section, value in sections.items() if value is not None)
    if any(section not in FLOP_SECTION_IDS for section in sections):
        raise ValueError("unknown FLOP section")
    missing = tuple(missing_components)
    if any(
        not isinstance(item, tuple) or len(item) != 3
        or any(not isinstance(value, str) or not value for value in item)
        or item[1] not in FLOP_SECTION_IDS or item[1] in complete
        for item in missing
    ):
        raise ValueError("missing components require an incomplete canonical section")
    if len({item[0] for item in missing}) != len(missing):
        raise ValueError("missing component IDs must be unique")
    if set(FLOP_SECTION_IDS) - set(complete) != {item[1] for item in missing}:
        raise ValueError("each incomplete section requires a missing component")
    if not missing and physical is not None:
        raise ValueError("partial FLOP evidence requires a missing fact")
    for section, value in sections.items():
        if value is not None:
            checked_int64(value, f"section_flops.{section}")
    if physical is not None:
        checked_int64(physical, "physical_norm_flops")


def _checked_operation_flops(values: Mapping[str, int]) -> dict[str, int]:
    """Return checked operation FLOP values keyed by unique string IDs."""

    if not isinstance(values, Mapping):
        raise TypeError("operation_flops must be a mapping")
    checked: dict[str, int] = {}
    for operation, value in values.items():
        if type(operation) is not str:
            raise TypeError("operation_flops keys must be strings")
        key = operation
        if not key:
            raise ValueError("operation_flops keys must be non-empty")
        if key in checked:
            raise ValueError(f"duplicate operation FLOP key: {key}")
        checked[key] = checked_int64(value, f"operation_flops.{key}")
    return checked


def _checked_operation_sections(values: Mapping[str, str]) -> dict[str, str]:
    """Return checked operation section owners keyed by operation ID."""

    if not isinstance(values, Mapping):
        raise TypeError("operation_sections must be a mapping")
    allowed = set(FLOP_SECTION_IDS)
    checked: dict[str, str] = {}
    for operation, section in values.items():
        if type(operation) is not str:
            raise TypeError("operation_sections keys must be strings")
        key = operation
        if not key:
            raise ValueError("operation_sections keys must be non-empty")
        if key in checked:
            raise ValueError(f"duplicate operation owner key: {key}")
        if not isinstance(section, str) or section not in allowed:
            raise ValueError(f"unknown operation owner section: {section!r}")
        checked[key] = section
    return checked


def _checked_section_flops(values: Mapping[str, int]) -> dict[str, int]:
    """Return checked section FLOPs over the canonical section set."""

    if not isinstance(values, Mapping):
        raise TypeError("section_flops must be a mapping")
    allowed = set(FLOP_SECTION_IDS)
    checked: dict[str, int] = {}
    for section, value in values.items():
        if type(section) is not str:
            raise TypeError("FLOP section keys must be strings")
        if section not in allowed:
            raise ValueError(f"unknown FLOP section: {section!r}")
        if section in checked:
            raise ValueError(f"duplicate FLOP section key: {section}")
        checked[section] = checked_int64(value, f"section_flops.{section}")
    missing = sorted(allowed - set(checked))
    if missing:
        raise ValueError("missing FLOP section: " + ", ".join(missing))
    return {section: checked[section] for section in FLOP_SECTION_IDS}


def checked_int64(value: int, name: str) -> int:
    """Return one non-negative signed int64 value.

    Args:
        value: Candidate integer.
        name: Field name used in the error message.

    Returns:
        ``value`` when it is in ``[0, 2**63 - 1]``.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0 or value > INT64_MAX:
        raise FlopCountError(name, value)
    return value


def _extent(value: int, name: str) -> int:
    """Return one non-negative tensor extent."""

    checked = checked_int64(value, name)
    return checked


def _product(*values: int) -> int:
    """Multiply checked non-negative factors with int64 overflow checks."""

    total = 1
    for ordinal, value in enumerate(values):
        checked = _extent(value, f"extent_{ordinal}")
        if checked == 0:
            return 0
        total = checked_int64(total * checked, "flop product")
    return total


def reduction_flops(element_count: int) -> int:
    """Count additions in one direct reduction.

    Args:
        element_count: Number of scalar values reduced.

    Returns:
        ``max(count - 1, 0)``.
    """

    n = _extent(element_count, "element_count")
    return 0 if n == 0 else n - 1


def dot_product_flops(reduction_size: int) -> int:
    """Count one multiply-add dot product.

    Args:
        reduction_size: Dot-product reduction size.

    Returns:
        ``2 * width`` for positive width, else zero.
    """

    w = _extent(reduction_size, "reduction_size")
    return 0 if w == 0 else checked_int64(2 * w, "dot_product_flops")


def matrix_multiply_flops(
    output_rows: int,
    reduction_size: int,
    output_columns: int,
) -> int:
    """Count one dense matrix multiply.

    Args:
        output_rows: Left matrix row count.
        reduction_size: Contracted dimension.
        output_columns: Right matrix column count.

    Returns:
        ``2 * rows * inner * columns``.
    """

    m = _extent(output_rows, "output_rows")
    k = _extent(reduction_size, "reduction_size")
    n = _extent(output_columns, "output_columns")
    return checked_int64(2 * _product(m, k, n), "matrix_multiply_flops")


def linear_forward_flops(batch: int, input_width: int, output_width: int, *, bias: bool) -> int:
    """Count one dense Linear forward pass."""

    base = matrix_multiply_flops(batch, input_width, output_width)
    bias_flops = _product(batch, output_width) if bias else 0
    return checked_int64(base + bias_flops, "linear_forward_flops")


def embedding_lookup_flops(tokens: int, embedding_width: int) -> int:
    """Count embedding table lookup arithmetic.

    Args:
        tokens: Number of realised token IDs looked up.
        embedding_width: Width of each returned embedding row.

    Returns:
        Zero because table indexing and copying are not FLOPs.
    """

    _extent(tokens, "tokens")
    _extent(embedding_width, "embedding_width")
    return 0


def elementwise_scale_flops(count: int) -> int:
    """Count one realised scalar multiply per element."""

    return _extent(count, "count")


def residual_add_flops(count: int) -> int:
    """Count one realised scalar residual addition per element."""

    return _extent(count, "count")


def transcendental_flops(emitted_count: int) -> int:
    """Count one FLOP for each emitted exp, log, sin, cos, tanh, or pow."""

    return _extent(emitted_count, "emitted_count")


def relu_forward_flops(count: int) -> int:
    """Count ReLU forward arithmetic for realised elements."""

    _extent(count, "count")
    return 0


def relu_backward_flops(count: int) -> int:
    """Count ReLU backward arithmetic for realised elements."""

    return _extent(count, "count")


def relu_flops(count: int) -> int:
    """Count ReLU backward arithmetic for legacy direct callers."""

    return relu_backward_flops(count)


def tanh_forward_flops(count: int) -> int:
    """Count the fixed tanh forward convention."""

    return _extent(count, "count")


def tanh_backward_flops(count: int) -> int:
    """Count the fixed tanh backward convention."""

    n = _extent(count, "count")
    return checked_int64(3 * n, "tanh_backward_flops")


def sigmoid_forward_flops(count: int) -> int:
    """Count the fixed sigmoid forward convention."""

    n = _extent(count, "count")
    return checked_int64(3 * n, "sigmoid_forward_flops")


def sigmoid_backward_flops(count: int) -> int:
    """Count the fixed sigmoid backward convention."""

    n = _extent(count, "count")
    return checked_int64(3 * n, "sigmoid_backward_flops")


def _dropout_probability(probability: float) -> float:
    """Validate a training dropout probability and return it."""

    value = float(probability)
    if not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError("dropout probability must be finite in [0, 1)")
    return value


def dropout_forward_flops(count: int, *, training_probability: float) -> int:
    """Count dropout forward scale work when training dropout is nonzero."""

    n = _extent(count, "count")
    probability = _dropout_probability(training_probability)
    return n if probability > 0.0 else 0


def dropout_backward_flops(count: int, *, training_probability: float) -> int:
    """Count dropout backward scale work when training dropout is nonzero."""

    n = _extent(count, "count")
    probability = _dropout_probability(training_probability)
    return n if probability > 0.0 else 0


def gelu_forward_flops(count: int) -> int:
    """Count GELU forward activation arithmetic with the fixed convention."""

    n = _extent(count, "count")
    return checked_int64(9 * n, "gelu_forward_flops")


def gelu_backward_flops(count: int) -> int:
    """Count tanh-approximate GELU backward arithmetic for realised elements."""

    n = _extent(count, "count")
    return checked_int64(11 * n, "gelu_backward_flops")


def layer_norm_forward_flops(rows: int, width: int, *, affine: bool) -> int:
    """Count direct LayerNorm forward arithmetic for realised rows."""

    r = _extent(rows, "rows")
    w = _extent(width, "width")
    if r == 0 or w == 0:
        return 0
    multiplier = 7 if affine else 5
    per_row = checked_int64(multiplier * w + 3, "layer_norm_forward_row_flops")
    return checked_int64(r * per_row, "layer_norm_forward_flops")


def layer_norm_input_backward_flops(rows: int, width: int, *, affine: bool) -> int:
    """Count direct LayerNorm input-backward arithmetic for realised rows."""

    r = _extent(rows, "rows")
    w = _extent(width, "width")
    if r == 0 or w == 0:
        return 0
    multiplier = 9 if affine else 8
    per_row = checked_int64(multiplier * w - 1, "layer_norm_input_backward_row_flops")
    return checked_int64(r * per_row, "layer_norm_input_backward_flops")


def layer_norm_gamma_gradient_flops(*, rows: int, width: int) -> int:
    """Count direct LayerNorm gamma-gradient reductions."""

    r = _extent(rows, "rows")
    w = _extent(width, "width")
    if r == 0 or w == 0:
        return 0
    return checked_int64(w * (2 * r - 1), "layer_norm_gamma_gradient_flops")


def layer_norm_beta_gradient_flops(*, rows: int, width: int) -> int:
    """Count direct LayerNorm beta-gradient reductions."""

    r = _extent(rows, "rows")
    w = _extent(width, "width")
    return checked_int64(w * max(r - 1, 0), "layer_norm_beta_gradient_flops")


def batchnorm2d_forward_flops(
    *,
    batch: int,
    channels: int,
    height: int,
    width: int,
    affine: bool,
) -> int:
    """Count direct BatchNorm2d forward arithmetic for realised activations."""

    elements = _product(batch, channels, height, width)
    if elements == 0:
        return 0
    affine_flops = 2 * elements if affine else 0
    return checked_int64(4 * elements + affine_flops, "batchnorm2d_forward_flops")


def batchnorm2d_affine_gradient_flops(
    *,
    batch: int,
    channels: int,
    height: int,
    width: int,
) -> int:
    """Count selected BatchNorm2d gamma and beta gradient arithmetic."""

    positions = _product(batch, height, width)
    c = _extent(channels, "channels")
    if positions == 0 or c == 0:
        return 0
    gamma = c * (positions + reduction_flops(positions))
    beta = c * reduction_flops(positions)
    return checked_int64(gamma + beta, "batchnorm2d_affine_gradient_flops")


def batchnorm2d_input_adjoint_flops(
    *,
    batch: int,
    channels: int,
    height: int,
    width: int,
) -> int:
    """Count direct BatchNorm2d input-adjoint arithmetic."""

    elements = _product(batch, channels, height, width)
    c = _extent(channels, "channels")
    positions = _product(batch, height, width)
    if elements == 0 or c == 0 or positions == 0:
        return 0
    per_element = 13 * elements
    reductions = 2 * c * reduction_flops(positions)
    return checked_int64(per_element + reductions, "batchnorm2d_input_adjoint_flops")


def global_average_pool2d_flops(*, batch: int, channels: int, height: int, width: int) -> int:
    """Count direct global-average-pooling reductions and scales."""

    n = _extent(batch, "batch")
    c = _extent(channels, "channels")
    positions = _product(height, width)
    if n == 0 or c == 0 or positions == 0:
        return 0
    per_output = reduction_flops(positions) + 1
    return checked_int64(n * c * per_output, "global_average_pool2d_flops")


def sample_weight_loss_flops(rows: int) -> int:
    """Count per-example sample weighting and batch mean arithmetic."""

    n = _extent(rows, "rows")
    if n == 0:
        return 0
    return checked_int64(n + reduction_flops(n) + 1, "sample_weight_loss_flops")


def kd_kl_loss_flops(rows: int, classes: int) -> int:
    """Count the direct temperature-scaled KD KL loss arithmetic."""

    n = _extent(rows, "rows")
    c = _extent(classes, "classes")
    if n == 0 or c == 0:
        return 0
    per_row = checked_int64(
        (4 * c - 1) + (4 * c - 1) + c + c + c + reduction_flops(c),
        "kd_kl_loss_row_flops",
    )
    return checked_int64(n * per_row + reduction_flops(n) + 3, "kd_kl_loss_flops")


def cross_entropy_forward_flops(rows: int, classes: int) -> int:
    """Count the fixed cross-entropy forward convention.

    Args:
        rows: Loss-bearing row count.
        classes: Class count for each row.

    Returns:
        ``4 * rows * classes + rows`` for positive extents, else zero.
    """

    r = _extent(rows, "rows")
    c = _extent(classes, "classes")
    if r == 0 or c == 0:
        return 0
    return checked_int64(4 * r * c + r, "cross_entropy_forward_flops")


def cross_entropy_logit_backward_flops(rows: int, classes: int) -> int:
    """Count direct cross-entropy logit-backward arithmetic."""

    r = _extent(rows, "rows")
    c = _extent(classes, "classes")
    return checked_int64(2 * r * c, "cross_entropy_logit_backward_flops")


def softmax_forward_flops(rows: int, classes: int) -> int:
    """Count the fixed softmax forward convention."""

    r = _extent(rows, "rows")
    c = _extent(classes, "classes")
    if r == 0 or c == 0:
        return 0
    return checked_int64(r * (4 * c - 1), "softmax_forward_flops")


def softmax_backward_flops(rows: int, classes: int) -> int:
    """Count the fixed softmax backward convention."""

    r = _extent(rows, "rows")
    c = _extent(classes, "classes")
    return checked_int64(4 * r * c, "softmax_backward_flops")


def embedding_gradient_add_flops(
    *,
    embedding_width: int,
    occurrence_count: int,
    unique_index_count: int,
) -> int:
    """Count additions needed to accumulate repeated embedding indices."""

    width = _extent(embedding_width, "embedding_width")
    occurrences = _extent(occurrence_count, "occurrence_count")
    unique = _extent(unique_index_count, "unique_index_count")
    if unique > occurrences:
        raise ValueError("unique_index_count cannot exceed occurrence_count")
    return checked_int64(width * (occurrences - unique), "embedding_gradient_add_flops")


def conv2d_forward_flops(
    *,
    batch: int,
    input_channels: int,
    output_channels: int,
    output_height: int,
    output_width: int,
    kernel_height: int,
    kernel_width: int,
    groups: int = 1,
    bias: bool,
) -> int:
    """Count dense Conv2d forward arithmetic for realised output positions."""

    n = _extent(batch, "batch")
    c_in = _extent(input_channels, "input_channels")
    c_out = _extent(output_channels, "output_channels")
    h = _extent(output_height, "output_height")
    w = _extent(output_width, "output_width")
    kh = _extent(kernel_height, "kernel_height")
    kw = _extent(kernel_width, "kernel_width")
    g = _extent(groups, "groups")
    if g == 0 or c_in % g != 0:
        raise ValueError("conv2d groups must divide input_channels")
    base = 2 * _product(n, c_out, h, w, c_in // g, kh, kw)
    bias_flops = _product(n, c_out, h, w) if bias else 0
    return checked_int64(base + bias_flops, "conv2d_forward_flops")


def selected_linear_row_gradient_flops(
    *,
    batch: int,
    input_width: int,
    active_rows: int,
    bias: bool,
) -> int:
    """Count selected Linear output-row gradient arithmetic.

    Args:
        batch: Realised batch size.
        input_width: Input feature count.
        active_rows: Realised output rows whose gradients are computed.
        bias: Whether selected bias gradients are computed.

    Returns:
        Selected weight-gradient and optional bias-gradient FLOPs.
    """

    b = _extent(batch, "batch")
    i = _extent(input_width, "input_width")
    k = _extent(active_rows, "active_rows")
    if b == 0 or i == 0 or k == 0:
        return 0
    weight = _product(k, 2 * b * i)
    bias_flops = _product(k, reduction_flops(b)) if bias else 0
    return checked_int64(weight + bias_flops, "selected_linear_row_gradient_flops")


def conv2d_selected_output_channel_gradient_flops(
    *,
    batch: int,
    input_channels: int,
    height: int,
    width: int,
    kernel_height: int,
    kernel_width: int,
    active_channels: int,
    bias: bool,
) -> int:
    """Count selected Conv2d output-channel gradient arithmetic."""

    elements = _product(batch, height, width)
    kernel = _product(input_channels, kernel_height, kernel_width)
    active = _extent(active_channels, "active_channels")
    if elements == 0 or kernel == 0 or active == 0:
        return 0
    weight = _product(active, elements, 2 * kernel)
    bias_flops = _product(active, reduction_flops(elements)) if bias else 0
    return checked_int64(weight + bias_flops, "conv2d_selected_output_channel_gradient_flops")


def selected_graph_value_gradient_flops(*, samples: int, in_features: int, active_rows: int) -> int:
    """Count selected graph value-gradient arithmetic.

    Args:
        samples: Realised row count reduced by the selected value body.
        in_features: Input feature count for each selected output row.
        active_rows: Output rows whose weight and bias values are computed.

    Returns:
        Selected weight-gradient and bias-gradient FLOPs.
    """

    n = _extent(samples, "samples")
    i = _extent(in_features, "in_features")
    k = _extent(active_rows, "active_rows")
    if n == 0 or i == 0 or k == 0:
        return 0
    weight = _product(k, i, 2 * n)
    bias_flops = _product(k, reduction_flops(n))
    return checked_int64(weight + bias_flops, "selected_graph_value_gradient_flops")


def attention_flops(
    *,
    batch: int,
    query_length: int,
    key_length: int,
    heads: int,
    head_width: int,
) -> int:
    """Count attention score, scale, softmax, and value matmul FLOPs."""

    bhlq = _product(batch, heads, query_length)
    lk = _extent(key_length, "key_length")
    dh = _extent(head_width, "head_width")
    score = checked_int64(2 * bhlq * lk * dh, "attention_score_matmul_flops")
    scale = _product(bhlq, lk)
    softmax = checked_int64(bhlq * max(4 * lk - 1, 0), "attention_softmax_flops")
    value = checked_int64(2 * bhlq * lk * dh, "attention_value_matmul_flops")
    return checked_int64(score + scale + softmax + value, "attention_flops")


def ffn_block_flops(*, batch: int, sequence_length: int, hidden: int, active_width: int) -> int:
    """Count a two-Linear FFN block with GELU-style activation."""

    tokens = _product(batch, sequence_length)
    first = linear_forward_flops(tokens, hidden, active_width, bias=True)
    activation = gelu_forward_flops(_product(tokens, active_width))
    second = linear_forward_flops(tokens, active_width, hidden, bias=True)
    return checked_int64(first + activation + second, "ffn_block_flops")


def moe_expert_flops(
    *,
    expert_token_counts: tuple[int, ...],
    combine_contribution_counts: tuple[int, ...],
    hidden: int,
    expert_hidden: int,
) -> int:
    """Count realised selected MoE expert MLP and output combine work.

    Args:
        expert_token_counts: Routed token count for each executed expert.
        combine_contribution_counts: Expert contributions combined for each output token.
        hidden: Model hidden width.
        expert_hidden: Expert intermediate width.

    Returns:
        Sum of realised expert FFN work and weighted output combine work.
    """

    h = _extent(hidden, "hidden")
    expert_counts = tuple(
        _extent(value, f"expert_token_counts[{index}]")
        for index, value in enumerate(expert_token_counts)
    )
    combine_counts = tuple(
        _extent(value, f"combine_contribution_counts[{index}]")
        for index, value in enumerate(combine_contribution_counts)
    )
    if not any(value > 0 for value in expert_counts):
        raise ValueError("expert_token_counts must contain at least one positive count")
    if not any(value > 0 for value in combine_counts):
        raise ValueError("combine_contribution_counts must contain at least one positive count")
    if sum(expert_counts) != sum(combine_counts):
        raise ValueError("expert and combine contribution counts must sum to the same total")
    total = 0
    for routed in expert_counts:
        total = checked_int64(total + ffn_block_flops(
            batch=routed,
            sequence_length=1,
            hidden=hidden,
            active_width=expert_hidden,
        ), "moe_expert_ffn_flops")
    combine = checked_int64(
        h * sum(contributions + max(contributions - 1, 0) for contributions in combine_counts),
        "moe_combine_flops",
    )
    return checked_int64(total + combine, "moe_expert_flops")


def exact_value_packing_flops(count: int) -> int:
    """Count exact value packing for realised values.

    Args:
        count: Number of exact values packed.

    Returns:
        Zero because packing, indexing, copies, and casts are not FLOPs.
    """

    _extent(count, "count")
    return 0


def mixed_precision_unscale_flops(count: int) -> int:
    """Count fixed mixed-precision unscale arithmetic.

    Args:
        count: Number of exact values unscaled.

    Returns:
        One multiply per exact value.
    """

    return _extent(count, "count")


def exact_unscale_and_packing_flops(count: int) -> int:
    """Count fixed-scale unscale plus zero-FLOP exact packing."""

    return checked_int64(
        exact_value_packing_flops(count) + mixed_precision_unscale_flops(count),
        "exact_unscale_and_packing_flops",
    )


def learning_rate_schedule_flops(
    optimizer: OptimizerOptions,
    *,
    completed_optimizer_steps: int,
    planned_optimizer_steps: int,
) -> int:
    """Count FP64 scalar arithmetic for the executed learning-rate branch."""

    k = _extent(completed_optimizer_steps, "completed_optimizer_steps")
    total = _extent(planned_optimizer_steps, "planned_optimizer_steps")
    if total <= 0 or k >= total:
        raise ValueError("learning-rate schedule step is outside the planned horizon")
    base = optimizer.learning_rate
    schedule = optimizer.lr_schedule
    if isinstance(schedule, ConstantSchedule):
        return 0
    if isinstance(schedule, CosineSchedule):
        minimum = schedule.min_learning_rate
        if not math.isfinite(minimum) or not 0.0 <= minimum < base:
            raise ValueError("cosine min_learning_rate must be finite in [0, base)")
        return 0 if total == 1 else 5
    if isinstance(schedule, EpochWarmupCosineSchedule):
        warmup = schedule.warmup_optimizer_steps
        if warmup is None or not 1 <= warmup < total:
            raise ValueError("epoch schedule requires 1 <= warmup_optimizer_steps < T")
        start_factor = schedule.warmup_start_factor
        minimum = schedule.min_learning_rate
        if not math.isfinite(start_factor) or not 0.0 <= start_factor < 1.0:
            raise ValueError("warmup_start_factor must be finite in [0, 1)")
        if not math.isfinite(minimum) or not 0.0 <= minimum < base:
            raise ValueError("min_learning_rate must be finite in [0, base)")
        if k < warmup:
            return 0 if warmup <= 1 else 2
        cosine_count = total - warmup
        return 0 if cosine_count <= 1 else 5
    if isinstance(schedule, FractionWarmupLinearSchedule):
        fraction = schedule.warmup_fraction
        start = schedule.start_learning_rate
        final = schedule.final_learning_rate
        if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise ValueError("warmup_fraction must be finite in (0, 1)")
        if start != 0.0 or final != 0.0:
            raise ValueError("fractional warmup/decay fixes start and final rates to zero")
        warmup = min(total, math.ceil(fraction * total))
        if k < warmup:
            return 0 if warmup <= 1 else 2
        decay_count = total - warmup
        return 0 if decay_count <= 1 else 2
    raise ValueError("unsupported learning-rate schedule")


def optimiser_update_flops(
    *,
    count: int,
    update_rule: Literal["sgd", "momentum", "adamw", "conditional_adam"],
) -> int:
    """Count per-coordinate optimiser arithmetic for one update rule."""

    n = _extent(count, "count")
    per_coordinate = {
        "sgd": 2,
        "momentum": 4,
        "adamw": 14,
        "conditional_adam": 15,
    }[update_rule]
    group_scalar = 4 if update_rule in {"adamw", "conditional_adam"} else 0
    return checked_int64(_product(n, per_coordinate) + group_scalar, "optimiser_update_flops")


def optimiser_section_flops(
    *,
    active_coordinates: int,
    dormant_coordinates: int,
    dormant_semantics: DormantSemantics,
    update_rule: Literal["sgd", "momentum", "adamw", "conditional_adam"],
    schedule_flops: int = 0,
    adam_group_count: int = 0,
    coupled_decay_active_coordinates: int = 0,
    coupled_decay_dormant_coordinates: int = 0,
    decoupled_decay_coordinates: int = 0,
    decoupled_decay_group_count: int = 0,
    logical_norm_coordinates: int = 0,
    materialised_norm_value_coordinates: int = 0,
    zero_dormant_no_decay_coordinates: int = 0,
    value_scale_coordinates: int = 0,
    conditional_variance_scale_coordinates: int = 0,
) -> dict[str, int]:
    """Split optimiser arithmetic between its two canonical sections.

    Args:
        active_coordinates: Realised exact coordinates.
        dormant_coordinates: Realised dormant coordinates.
        dormant_semantics: Dormant value meaning for the dormant stream.
        update_rule: Closed optimiser rule name.
        schedule_flops: Learning-rate schedule arithmetic owned by optimizer_state.

    Returns:
        FLOPs for ``optimizer_state`` and ``apply_update``.
    """

    active = _extent(active_coordinates, "active_coordinates")
    dormant = _extent(dormant_coordinates, "dormant_coordinates")
    schedule = _extent(schedule_flops, "schedule_flops")
    adam_groups = _extent(adam_group_count, "adam_group_count")
    coupled_active = _extent(coupled_decay_active_coordinates, "coupled_decay_active_coordinates")
    coupled_dormant = _extent(coupled_decay_dormant_coordinates, "coupled_decay_dormant_coordinates")
    decoupled = _extent(decoupled_decay_coordinates, "decoupled_decay_coordinates")
    decoupled_groups = _extent(decoupled_decay_group_count, "decoupled_decay_group_count")
    logical_norm = _extent(logical_norm_coordinates, "logical_norm_coordinates")
    materialised_norm = _extent(
        materialised_norm_value_coordinates,
        "materialised_norm_value_coordinates",
    )
    zero_dormant = _extent(
        zero_dormant_no_decay_coordinates,
        "zero_dormant_no_decay_coordinates",
    )
    value_scale = _extent(value_scale_coordinates, "value_scale_coordinates")
    variance_scaled = _extent(
        conditional_variance_scale_coordinates,
        "conditional_variance_scale_coordinates",
    )
    if dormant_semantics == "none" and dormant != 0:
        raise ValueError("dormant_semantics='none' requires zero dormant coordinates")
    if dormant_semantics not in {"none", "estimated", "logical_zero"}:
        raise ValueError(f"unknown dormant semantics: {dormant_semantics!r}")
    if logical_norm == 0:
        if any((materialised_norm, zero_dormant, value_scale, variance_scaled)):
            raise ValueError("clipping facts require a non-empty logical norm scope")
    elif materialised_norm > logical_norm or value_scale > materialised_norm:
        raise ValueError("clipping value counts exceed the logical norm scope")
    if zero_dormant > dormant or zero_dormant > logical_norm:
        raise ValueError("zero dormant clipping leaves exceed their scope")
    if zero_dormant and dormant_semantics != "logical_zero":
        raise ValueError("zero dormant clipping leaves require logical_zero semantics")
    if variance_scaled > dormant:
        raise ValueError("conditional variance scale count exceeds dormant coordinates")
    if variance_scaled and (
        update_rule != "conditional_adam" or dormant_semantics != "estimated"
    ):
        raise ValueError("conditional variance scaling requires estimated conditional_adam")
    if update_rule == "sgd":
        optimizer_state = 0
        apply_update = 2 * active
    elif update_rule == "momentum":
        optimizer_state = 2 * active
        apply_update = 2 * active
    elif update_rule == "adamw":
        optimizer_state = 7 * active
        apply_update = 7 * active
    elif update_rule == "conditional_adam":
        optimizer_state = 7 * active
        apply_update = 7 * active
    else:
        raise KeyError(update_rule)
    if dormant_semantics == "estimated":
        if update_rule == "sgd":
            apply_update += 2 * dormant
        elif update_rule == "momentum":
            optimizer_state += 2 * dormant
            apply_update += 2 * dormant
        elif update_rule == "adamw":
            optimizer_state += 7 * dormant
            apply_update += 7 * dormant
        elif update_rule == "conditional_adam":
            optimizer_state += 8 * dormant
            apply_update += 7 * dormant
    elif dormant_semantics == "logical_zero":
        if update_rule == "sgd":
            apply_update += 0
        elif update_rule == "momentum":
            optimizer_state += dormant
            apply_update += 2 * dormant
        elif update_rule in {"adamw", "conditional_adam"}:
            optimizer_state += 2 * dormant
            apply_update += 7 * dormant
    optimizer_state += 4 * adam_groups
    optimizer_state += schedule
    optimizer_state += 2 * (coupled_active + coupled_dormant)
    if logical_norm:
        optimizer_state += materialised_norm + max(logical_norm - 1, 0) + 1
    if value_scale:
        optimizer_state += 3
    optimizer_state += 2 * variance_scaled
    apply_update += decoupled + 2 * decoupled_groups
    apply_update += value_scale
    return {
        "optimizer_state": checked_int64(optimizer_state, "optimizer_state_flops"),
        "apply_update": checked_int64(apply_update, "apply_update_flops"),
    }


def realised_conditional_variance_scale_coordinates(
    *,
    dormant_coordinates: int,
    dormant_semantics: DormantSemantics,
    update_rule: str,
    candidate_coordinates: int,
    dormant_clip_scale_non_unit: bool | None,
) -> int:
    """Resolve conditional-variance scaling from the realised clip fact."""

    dormant = _extent(dormant_coordinates, "dormant_coordinates")
    candidate = _extent(candidate_coordinates, "candidate_coordinates")
    if candidate > dormant:
        raise ValueError("conditional variance candidate exceeds dormant coordinates")
    if candidate == 0:
        return 0
    if update_rule != "conditional_adam" or dormant_semantics != "estimated":
        return 0
    if dormant_clip_scale_non_unit is None:
        raise ValueError("positive conditional variance scaling requires dormant clip metadata")
    return candidate if bool(dormant_clip_scale_non_unit) else 0


def clipping_decay_flops(*, count: int, clipped: bool, decay: bool) -> int:
    """Count global clipping plus optional decay arithmetic."""

    n = _extent(count, "count")
    if n == 0:
        return 0
    norm = 2 * n if clipped else 0
    scale = (3 + n) if clipped else 0
    decay_flops = 2 * n if decay else 0
    return checked_int64(norm + scale + decay_flops, "clipping_decay_flops")


def lowrank_conditional_mean_flops(
    *, active: int, dormant: int, rank: int, projection_ridge: bool = False
) -> int:
    """Count the direct LowRankDiagonal conditional mean query ledger."""

    a = _extent(active, "active")
    s = _extent(dormant, "dormant")
    r = _extent(rank, "rank")
    if s == 0:
        return 0
    if r == 0:
        return 0
    total = (
        2 * a
        + (a if projection_ridge else 0)
        + a * r
        + 2 * a * r * r
        + r
        + 2 * r * r
        + a
        + 2 * a * r
        + cholesky_flops(r)
        + 2 * r * r
        + 2 * s * r
        + s
    )
    return checked_int64(total, "lowrank_conditional_mean_flops")


def lowrank_conditional_variance_flops(*, active: int, dormant: int, rank: int) -> int:
    """Count LowRankDiagonal conditional variance additions to the mean query."""

    s = _extent(dormant, "dormant")
    r = _extent(rank, "rank")
    if s == 0 or r == 0:
        return 0
    total = 2 * s * r * r + 2 * s * r + s
    return checked_int64(total, "lowrank_conditional_variance_flops")


def lowrank_conditional_query_flops(
    *,
    active: int,
    dormant: int,
    rank: int,
    request_mean: bool = True,
    request_conditional_variance: bool = False,
    request_conditional_trace: bool = False,
    request_unconditional_norm: bool = False,
    request_unconditional_trace: bool = False,
    request_gain: bool = False,
    projection_ridge: bool = False,
    rescue_count: int = 0,
    eigen_floor_rescue_count: int = 0,
    jitter_retry_count: int = 0,
    rescue_arithmetic_flops: int | None = None,
    active_diagonal_clamp_count: int = 0,
    conditional_variance_roundoff_clamp_count: int = 0,
    jitter_initial: float | None = None,
    jitter_multiplier: float | None = None,
    jitter_max: float | None = None,
    psd_jitter_used_last: float | None = None,
) -> int:
    """Count only the LowRankDiagonal conditional-query branches requested by a caller."""

    a = _extent(active, "active")
    s = _extent(dormant, "dormant")
    r = _extent(rank, "rank")
    try:
        rescue = _extent(rescue_count, "rescue_count")
        eigen_floor = _extent(eigen_floor_rescue_count, "eigen_floor_rescue_count")
        retries = _extent(jitter_retry_count, "jitter_retry_count")
        active_clamps = _extent(active_diagonal_clamp_count, "active_diagonal_clamp_count")
        variance_clamps = _extent(
            conditional_variance_roundoff_clamp_count,
            "conditional_variance_roundoff_clamp_count",
        )
        rescue_work = (0 if rescue_arithmetic_flops is None else
                       checked_int64(rescue_arithmetic_flops, "rescue_arithmetic_flops"))
    except (ValueError, TypeError, OverflowError) as error:
        raise LowRankFlopFactError(f"invalid LowRank query FLOP facts: {error}") from error
    if rescue_arithmetic_flops is None:
        if rescue:
            raise LowRankFlopFactError("rescue arithmetic FLOP fact is required for rescue")
        rescue_work = 0
    else:
        if not rescue and rescue_work:
            raise LowRankFlopFactError("rescue arithmetic FLOP fact requires rescue")
    if eigen_floor > 1 or rescue != int(retries > 0 or eigen_floor > 0):
        raise LowRankFlopFactError("rescue_count does not match executed rescue branches")
    if eigen_floor and psd_jitter_used_last is not None and float(psd_jitter_used_last) != 0.0:
        raise LowRankFlopFactError("accepted floor rescue requires zero accepted jitter")
    if retries and not eigen_floor:
        if psd_jitter_used_last is None:
            raise LowRankFlopFactError("accepted jitter is required to validate jitter retries")
        if not math.isfinite(float(psd_jitter_used_last)) or float(psd_jitter_used_last) <= 0.0:
            raise LowRankFlopFactError("psd_jitter_used_last must be finite and positive for jitter retries")
        if jitter_initial is None or jitter_multiplier is None or jitter_max is None:
            raise ValueError("jitter settings are required to validate jitter retries")
        initial = float(jitter_initial)
        multiplier = float(jitter_multiplier)
        maximum = float(jitter_max)
        used = float(psd_jitter_used_last)
        if not all(math.isfinite(value) for value in (initial, multiplier, maximum)):
            raise ValueError("jitter settings must be finite")
        if initial <= 0.0 or multiplier <= 1.0 or maximum < 0.0 or used > maximum:
            raise ValueError("jitter settings are outside their declared bounds")
        expected = initial
        for _ in range(retries - 1):
            expected *= multiplier
            if not math.isfinite(expected) or expected > maximum:
                raise ValueError("jitter retry sequence exceeds its declared bounds")
        if not math.isclose(expected, used, rel_tol=0.0, abs_tol=0.0):
            raise LowRankFlopFactError("psd_jitter_used_last does not identify the retry count")
    solve_branch = s > 0 and r > 0 and (
        request_mean
        or request_conditional_variance
        or request_conditional_trace
        or request_gain
    )
    variance_branch = s > 0 and r > 0 and (request_conditional_variance or request_conditional_trace or request_gain)
    if not solve_branch and any((rescue, eigen_floor, retries, active_clamps)):
        raise LowRankFlopFactError("conditional-system facts require an executed solve branch")
    if not variance_branch and variance_clamps:
        raise LowRankFlopFactError("variance clamp facts require an executed variance branch")
    total = 0
    if s == 0:
        return 0
    if r == 0:
        total = 0
        if request_conditional_trace or request_gain:
            total += reduction_flops(s)
        if request_unconditional_trace or request_gain:
            total += reduction_flops(s)
        if request_gain:
            total += 1
        return checked_int64(total, "lowrank_conditional_query_flops")
    shared = a + (a if projection_ridge else 0) + a * r + 2 * a * r * r + r + 2 * r * r + cholesky_flops(r)
    if solve_branch:
        total += shared
    if request_mean:
        total += lowrank_conditional_mean_flops(active=a, dormant=s, rank=r, projection_ridge=projection_ridge) - shared
    if variance_branch:
        total += 2 * s * r * r + 2 * s * r + s
    if request_conditional_trace or request_gain:
        total += reduction_flops(s)
    if request_unconditional_norm or request_unconditional_trace or request_gain:
        total += 2 * s * r
    if request_unconditional_trace or request_gain:
        total += reduction_flops(s)
    if request_gain:
        total += 1
    total += retries * (r + cholesky_flops(r)) + rescue_work
    if eigen_floor:
        total += eigen_floor * (3 * r**3 + cholesky_flops(r))
    return checked_int64(total, "lowrank_conditional_query_flops")


def _lowrank_scalar_addend_terms(*, dimension: int, rank: int) -> int:
    """Count scalar addend arithmetic in the residual tolerance expressions."""

    d = _extent(dimension, "dimension")
    r = _extent(rank, "rank")
    return checked_int64(d * (2 * r + 8) + 12, "scalar_addend_terms")


def lowrank_observation_projection_flops(
    *,
    active: int,
    dimension: int,
    rank: int,
    retained_rank: int | None = None,
    projection_count: int = 1,
    rank_truncation_step_count: int = 0,
    diagonal_projection_counts: Sequence[int] | None = None,
) -> int:
    """Count the fixed-width LowRankDiagonal observation operation ledger."""

    try:
        a = _extent(active, "active")
        d = _extent(dimension, "dimension")
        r = _extent(rank, "rank")
        retained = r if retained_rank is None else _extent(retained_rank, "retained_rank")
        if retained > r:
            raise ValueError("retained_rank must not exceed rank")
        projection_steps = _extent(projection_count, "projection_count")
        _extent(rank_truncation_step_count, "rank_truncation_step_count")
        if diagonal_projection_counts is None:
            diagonal_projection_counts = (0,) * projection_steps
        if len(diagonal_projection_counts) != projection_steps:
            raise ValueError("diagonal_projection_counts must match projection_count")
        diagonal_counts = tuple(
            _extent(count, "diagonal_projection_count") for count in diagonal_projection_counts
        )
        if any(count > d for count in diagonal_counts):
            raise ValueError("diagonal_projection_count must not exceed dimension")
    except (ValueError, TypeError, OverflowError) as error:
        raise LowRankFlopFactError(f"invalid LowRank observation FLOP facts: {error}") from error
    k = 2 * r + 1
    if a == 0 or d == 0 or projection_steps == 0:
        return 0
    positive_scales = retained + k * retained
    candidate = matrix_multiply_flops(d, k, retained)
    residual_grams = 2 * (
        matrix_multiply_flops(d, k, k)
        + matrix_multiply_flops(d, r, r)
        + matrix_multiply_flops(d, k, r)
    )
    validation = k * k * (2 * k + 1) + 3 * k**4 + 2 * k * (k - 1)
    residual_scalars = d * (12 * k + 8 * r + 5)
    residual_trace = 3 * (4 * k * k + 2 * r * r + 6 * k * r)
    roundoff = 12 * k * k + 6 * r * r + 18 * k * r
    scalar_addends = _lowrank_scalar_addend_terms(
        dimension=d,
        rank=r,
    )
    final_reductions = d * (2 * r + 7) + 2 * sum(diagonal_counts)
    total = (
        3 * a
        + a
        + 6 * d * r
        + 3 * d
        + matrix_multiply_flops(d, k, k)
        + projection_steps
        * (
            reduced_qr_with_explicit_q_flops(d, k)
            + 3 * k**3
            + symmetric_eigendecomposition_flops(k)
            + validation
            + positive_scales
            + candidate
            + 2 * d * r
            + d
            + residual_grams
            + residual_scalars
            + residual_trace
            + roundoff
            + scalar_addends
        )
        + final_reductions
    )
    return checked_int64(
        total,
        "lowrank_observation_projection_flops",
    )


def cholesky_flops(rank: int) -> int:
    """Count the fixed direct lower-triangular Cholesky convention."""

    r = _extent(rank, "rank")
    if r == 0:
        return 0
    total = r + sum((r - column) * (2 * column + 1) for column in range(1, r))
    return checked_int64(total, "cholesky_flops")


def reduced_qr_with_explicit_q_flops(rows: int, columns: int) -> int:
    """Count the fixed tall-width reduced QR plus explicit reduced-Q construction.

    Args:
        rows: Realised matrix rows.
        columns: Fixed algorithmic matrix width.

    Returns:
        Exact integer rounding of ``4*rows*columns**2 - 4*columns**3/3``.
    """

    m = _extent(rows, "rows")
    n = _extent(columns, "columns")
    if m == 0 or n == 0:
        return 0
    if m < n:
        raise ValueError("rows must be greater than or equal to columns")
    numerator = 12 * m * n * n - 4 * n**3
    return checked_int64((2 * numerator + 3) // 6, "reduced_qr_with_explicit_q_flops")


def symmetric_eigendecomposition_flops(order: int) -> int:
    """Count the fixed symmetric eigenpair convention."""

    n = _extent(order, "order")
    return checked_int64(9 * n**3, "symmetric_eigendecomposition_flops")


def complete_linear_step_flops(
    *,
    batch: int,
    input_width: int,
    output_width: int,
    active_rows: int,
    estimator: str,
    dense: bool,
    bias: bool,
    update_rule: Literal["sgd", "momentum", "adamw", "conditional_adam"] = "sgd",
    mixed_precision_unscale: bool = True,
    lowrank_rank: int = 16,
    lowrank_retained_rank: int | None = None,
    lowrank_projection_count: int = 1,
    lowrank_rank_truncation_step_count: int = 0,
    lowrank_diagonal_projection_counts: Sequence[int] | None = None,
    lowrank_query_facts: Mapping[str, int | float | None] | None = None,
    lowrank_query_requests: Mapping[str, bool] | None = None,
    lowrank_psd_options: PSDOptions | None = None,
    temporal_query_flops: int | None = None,
    temporal_observe_flops: int | None = None,
) -> StepFlops:
    """Compose a complete linear training step from direct section formulas."""

    temporal_estimators = {"last_exact", "cumulative_mean", "ema", "max_lookback_mean"}
    if estimator not in {"zero", "lowrank_diagonal", *temporal_estimators}:
        raise LowRankFlopFactError(f"linear FLOP accounting does not support estimator {estimator!r}")
    if estimator in temporal_estimators - {"last_exact"} and (
        temporal_query_flops is None or temporal_observe_flops is None
    ):
        raise TemporalFlopFactError("linear temporal FLOP accounting requires realised operation counts")
    try:
        if temporal_query_flops is not None:
            temporal_query_flops = checked_int64(temporal_query_flops, "temporal_query_flops")
        if temporal_observe_flops is not None:
            temporal_observe_flops = checked_int64(temporal_observe_flops, "temporal_observe_flops")
    except (TypeError, OverflowError) as error:
        raise TemporalFlopFactError(f"invalid temporal FLOP facts: {error}") from error
    rows = _extent(output_width if dense else active_rows, "realised_rows")
    realised_rank = _extent(lowrank_rank, "lowrank_rank")
    forward = linear_forward_flops(batch, input_width, output_width, bias=bias)
    loss = cross_entropy_forward_flops(batch, output_width)
    logit_backward = cross_entropy_logit_backward_flops(batch, output_width)
    backward = selected_linear_row_gradient_flops(
        batch=batch,
        input_width=input_width,
        active_rows=rows,
        bias=bias,
    )
    bias_count = 1 if bias else 0
    row_width = input_width + bias_count
    active_coordinates = rows * row_width
    total_coordinates = output_width * row_width
    dormant_coordinates = total_coordinates - active_coordinates
    if estimator == "lowrank_diagonal":
        require_lowrank_flop_facts(
            active=active_coordinates, dormant=dormant_coordinates, rank=realised_rank,
            observe={"retained_rank": lowrank_retained_rank, "projection_count": lowrank_projection_count,
                     "rank_truncation_step_count": lowrank_rank_truncation_step_count,
                     "diagonal_projection_counts": lowrank_diagonal_projection_counts},
            query=lowrank_query_facts,
        )
    exact_values = active_coordinates
    pack = exact_value_packing_flops(exact_values)
    unscale = mixed_precision_unscale_flops(exact_values) if mixed_precision_unscale else 0
    exact_update = checked_int64(pack + unscale, "linear_exact_active_update_flops")
    query_facts = dict(lowrank_query_facts or {})
    query_requests = dict(lowrank_query_requests or {})
    for request_name, request_value in query_requests.items():
        if type(request_value) is not bool:
            raise TypeError(f"lowrank_query_requests.{request_name} must be a Boolean")
    estimate = (
        0
        if estimator != "lowrank_diagonal"
        else lowrank_conditional_query_flops(
            active=active_coordinates,
            dormant=dormant_coordinates,
            rank=realised_rank,
            request_mean=True,
            request_conditional_variance=query_requests.get("conditional_variance", False)
            and dormant_coordinates > 0,
            request_conditional_trace=query_requests.get("conditional_trace", False),
            request_unconditional_norm=query_requests.get("unconditional_norm", False),
            request_unconditional_trace=query_requests.get("unconditional_trace", False),
            request_gain=query_requests.get("gain", False),
            projection_ridge=query_requests.get("projection_ridge", False),
            rescue_count=int(query_facts.get("rescue_count", 0) or 0),
            eigen_floor_rescue_count=int(query_facts.get("eigen_floor_rescue_count", 0) or 0),
            jitter_retry_count=int(query_facts.get("jitter_retry_count", 0) or 0),
            rescue_arithmetic_flops=query_facts.get("rescue_arithmetic_flops"),
            active_diagonal_clamp_count=int(query_facts.get("active_diagonal_clamp_count", 0) or 0),
            conditional_variance_roundoff_clamp_count=int(
                query_facts.get("conditional_variance_roundoff_clamp_count", 0) or 0
            ),
            psd_jitter_used_last=query_facts.get("psd_jitter_used_last"),
            jitter_initial=lowrank_psd_options.jitter_initial if lowrank_psd_options else None,
            jitter_multiplier=lowrank_psd_options.jitter_multiplier if lowrank_psd_options else None,
            jitter_max=lowrank_psd_options.jitter_max if lowrank_psd_options else None,
        )
    )
    if estimator in temporal_estimators and temporal_query_flops is not None:
        estimate = checked_int64(_extent(temporal_query_flops, "temporal_query_flops"), "temporal_query_flops")
    dormant_semantics: DormantSemantics = "none"
    if dormant_coordinates > 0:
        dormant_semantics = "logical_zero" if estimator == "zero" else "estimated"
    optimiser_split = optimiser_section_flops(
        active_coordinates=active_coordinates,
        dormant_coordinates=dormant_coordinates,
        dormant_semantics=dormant_semantics,
        update_rule=update_rule,
        adam_group_count=1 if update_rule in {"adamw", "conditional_adam"} else 0,
    )
    observe = (
        0
        if estimator != "lowrank_diagonal"
        else lowrank_observation_projection_flops(
            active=active_coordinates,
            dimension=total_coordinates,
            rank=realised_rank,
            retained_rank=lowrank_retained_rank,
            projection_count=lowrank_projection_count,
            rank_truncation_step_count=lowrank_rank_truncation_step_count,
            diagonal_projection_counts=lowrank_diagonal_projection_counts,
        )
    )
    if estimator in temporal_estimators and temporal_observe_flops is not None:
        observe = checked_int64(_extent(temporal_observe_flops, "temporal_observe_flops"), "temporal_observe_flops")
    operations = {
        "linear_forward": forward,
        "cross_entropy_loss": loss,
        "cross_entropy_logit_backward": logit_backward,
        "selected_linear_gradient": backward,
        "exact_unscale_and_packing": exact_update,
        "estimator_query": estimate,
        "optimiser_prepare": optimiser_split["optimizer_state"],
        "apply_update": optimiser_split["apply_update"],
        "estimator_observe": observe,
    }
    operation_sections = {
        "linear_forward": "forward",
        "cross_entropy_loss": "loss",
        "cross_entropy_logit_backward": "exact_values",
        "selected_linear_gradient": "exact_values",
        "exact_unscale_and_packing": "prepare_exact_values",
        "estimator_query": "estimate_dormant",
        "optimiser_prepare": "optimizer_state",
        "apply_update": "apply_update",
        "estimator_observe": "observe_active",
    }
    sections = {
        "data_to_device": 0,
        "select_active": 0,
        "forward": forward,
        "loss": loss,
        "exact_values": checked_int64(
            backward + logit_backward,
            "linear_exact_values_flops",
        ),
        "prepare_exact_values": exact_update,
        "estimate_dormant": estimate,
        "optimizer_state": optimiser_split["optimizer_state"],
        "apply_update": optimiser_split["apply_update"],
        "observe_active": observe,
    }
    return build_step_flops(
        operation_flops=operations,
        operation_sections=operation_sections,
        section_flops=sections,
        physical_norm_flops=0,
    )
