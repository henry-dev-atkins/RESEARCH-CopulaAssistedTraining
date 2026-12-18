"""Pure ordinary quality metrics; this module defines no recorder base class."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import exp, isfinite
from numbers import Real


def _count(value: int, name: str, *, positive: bool = False) -> int:
    """Require one exact non-negative metric count."""

    minimum = 1 if positive else 0
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an exact integer >= {minimum}")
    return value


def _finite_real(value: float, name: str) -> float:
    """Require one finite real metric input."""

    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class ScalarMetric:
    """One finite named quality value at a scientific evaluation boundary."""

    name: str
    value: float
    unit: str
    higher_is_better: bool
    step: int | None = None

    def __post_init__(self) -> None:
        """Validate one metric record before it enters a result payload."""

        if type(self.name) is not str or not self.name:
            raise ValueError("metric name must be a non-empty string")
        if type(self.value) is not float or not isfinite(self.value):
            raise ValueError("metric value must be a finite float")
        if type(self.unit) is not str or not self.unit:
            raise ValueError("metric unit must be a non-empty string")
        if type(self.higher_is_better) is not bool:
            raise ValueError("higher_is_better must be Boolean")
        if self.step is not None and (type(self.step) is not int or self.step < 0):
            raise ValueError("metric step must be a non-negative integer or None")


def mean(values: Iterable[float]) -> float:
    """Return the arithmetic mean of a non-empty finite sequence."""

    materialized = tuple(values)
    if not materialized:
        raise ValueError("mean requires at least one value")
    return sum(_finite_real(value, "mean value") for value in materialized) / len(materialized)


def accuracy(correct: int, total: int) -> float:
    """Return correct predictions divided by evaluated examples."""

    _count(correct, "correct")
    total = _count(total, "total", positive=True)
    if correct > total:
        raise ValueError("correct cannot exceed total")
    return correct / total


def perplexity(validation_nll: float) -> float:
    """Return ``exp(min(validation_nll, 20))``."""

    return exp(min(_finite_real(validation_nll, "validation_nll"), 20.0))


def binary_f1(*, true_positive: int, false_positive: int, false_negative: int) -> float:
    """Return positive-class F1 with a zero-denominator result of zero."""

    true_positive = _count(true_positive, "true_positive")
    false_positive = _count(false_positive, "false_positive")
    false_negative = _count(false_negative, "false_negative")
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else 2 * true_positive / denominator


def matthews_correlation(
    *,
    true_positive: int,
    true_negative: int,
    false_positive: int,
    false_negative: int,
) -> float:
    """Return binary Matthews correlation from one confusion matrix."""

    true_positive = _count(true_positive, "true_positive")
    true_negative = _count(true_negative, "true_negative")
    false_positive = _count(false_positive, "false_positive")
    false_negative = _count(false_negative, "false_negative")
    numerator = true_positive * true_negative - false_positive * false_negative
    denominator = (
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    return 0.0 if denominator <= 0 else numerator / (denominator**0.5)


def mann_whitney_auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Return global Mann--Whitney AUC with deterministic tie handling."""

    if not positive_scores or not negative_scores:
        raise ValueError("AUC requires at least one positive and one negative score")
    positive_scores = tuple(_finite_real(value, "positive score") for value in positive_scores)
    negative_scores = tuple(_finite_real(value, "negative score") for value in negative_scores)
    wins = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positive_scores) * len(negative_scores))


def ndcg_at_10(rows: Sequence[tuple[int, int, float]]) -> tuple[float, int]:
    """Return macro user NDCG@10 and the excluded-user count."""

    by_user: dict[int, list[tuple[int, float]]] = {}
    for user_id, relevance, score in rows:
        if type(user_id) is not int:
            raise ValueError("user_id must be an exact integer")
        relevance = _count(relevance, "relevance")
        score = _finite_real(score, "score")
        by_user.setdefault(user_id, []).append((relevance, score))
    if not by_user:
        raise ValueError("NDCG@10 requires at least one scored row")
    total = 0.0
    included = 0
    excluded = 0
    for user_rows in by_user.values():
        ideal = sorted((rel for rel, _ in user_rows), reverse=True)[:10]
        ideal_dcg = _dcg(ideal)
        if ideal_dcg == 0.0:
            excluded += 1
            continue
        ranked = [rel for rel, _ in sorted(user_rows, key=lambda item: item[1], reverse=True)[:10]]
        total += _dcg(ranked) / ideal_dcg
        included += 1
    if included == 0:
        return 0.0, excluded
    return total / included, excluded


def pooled_conditional_error(
    predictions: Sequence[float],
    targets: Sequence[float],
) -> dict[str, float]:
    """Return pooled dormant MSE, MAE, and signed bias."""

    if len(predictions) != len(targets):
        raise ValueError("conditional error predictions and targets must have equal length")
    if not predictions:
        raise ValueError("conditional error requires at least one value")
    errors = [
        float(prediction) - float(target)
        for prediction, target in zip(predictions, targets, strict=True)
    ]
    return {
        "conditional_mse": sum(error * error for error in errors) / len(errors),
        "conditional_mae": sum(abs(error) for error in errors) / len(errors),
        "conditional_bias": sum(errors) / len(errors),
    }


def gamma_alignment_components(
    true_gradient: Sequence[float],
    reconstructed_update: Sequence[float],
    active_mask: Sequence[bool],
) -> dict[str, float]:
    """Return workbook held-out active, dormant, and complete-update gamma terms."""

    if not (
        len(true_gradient)
        == len(reconstructed_update)
        == len(active_mask)
    ):
        raise ValueError("gamma alignment inputs must have equal length")
    if not true_gradient:
        raise ValueError("gamma alignment requires at least one coordinate")
    true_values = [_finite_real(value, "true_gradient value") for value in true_gradient]
    update_values = [_finite_real(value, "reconstructed_update value") for value in reconstructed_update]
    if any(type(value) is not bool for value in active_mask):
        raise ValueError("active_mask values must be booleans")
    denominator = sum(value * value for value in true_values)
    if denominator == 0.0:
        return {
            "gamma_active_contribution": 0.0,
            "gamma_dormant_contribution": 0.0,
            "gamma_alignment": 0.0,
        }
    active = 0.0
    dormant = 0.0
    alignment = 0.0
    for true_value, update_value, is_active in zip(
        true_values,
        update_values,
        active_mask,
        strict=True,
    ):
        alignment += true_value * update_value
        if type(is_active) is not bool:
            raise ValueError("active_mask values must be booleans")
        if is_active:
            active += true_value * true_value
        else:
            dormant += true_value * update_value
    return {
        "gamma_active_contribution": active / denominator,
        "gamma_dormant_contribution": dormant / denominator,
        "gamma_alignment": alignment / denominator,
    }


def _dcg(relevance_values: Sequence[int]) -> float:
    """Implement the dcg operation for the supplied inputs."""
    from math import log2

    return sum((2**rel - 1) / log2(index + 2) for index, rel in enumerate(relevance_values))
