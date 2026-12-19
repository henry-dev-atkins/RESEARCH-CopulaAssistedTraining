"""Deterministic empirical-margin primitives shared by non-Gaussian estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EmpiricalMargin:
    """Immutable mid-rank empirical CDF and inverse-CDF knots."""

    values: np.ndarray
    probabilities: np.ndarray
    variance: float
    count: int

    @classmethod
    def fit(cls, observations: Any) -> "EmpiricalMargin":
        """Fit the schema-1.0 ``empirical_forward_cdf_v1`` map."""

        values = np.asarray(observations, dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("empirical margin requires at least one finite observation")
        ordered = np.sort(values, kind="mergesort")
        probabilities = (np.arange(ordered.size, dtype=np.float64) + 0.5) / float(ordered.size)
        ordered.setflags(write=False)
        probabilities.setflags(write=False)
        return cls(
            values=ordered,
            probabilities=probabilities,
            variance=float(np.var(ordered, ddof=0)),
            count=int(ordered.size),
        )

    def forward(self, query: Any, *, clip: float = 1.0e-6) -> np.ndarray:
        """Evaluate the versioned mid-rank forward map with tie averaging."""

        y = np.asarray(query, dtype=np.float64)
        flat = y.reshape(-1)
        if not np.isfinite(flat).all():
            raise ValueError("empirical forward query must be finite")
        values = self.values
        probabilities = self.probabilities
        left = np.searchsorted(values, flat, side="left")
        right = np.searchsorted(values, flat, side="right")
        out = np.empty_like(flat)
        lower_endpoint = flat <= values[0]
        upper_endpoint = flat >= values[-1]
        interior = ~(lower_endpoint | upper_endpoint)
        out[lower_endpoint] = probabilities[0]
        out[upper_endpoint] = probabilities[-1]

        exact = interior & (right > left)
        out[exact] = 0.5 * (probabilities[left[exact]] + probabilities[right[exact] - 1])

        between = interior & ~exact
        if np.any(between):
            lower = left[between] - 1
            upper = left[between]
            denominator = values[upper] - values[lower]
            fraction = (flat[between] - values[lower]) / denominator
            out[between] = probabilities[lower] + fraction * (
                probabilities[upper] - probabilities[lower]
            )
        return np.clip(out.reshape(y.shape), clip, 1.0 - clip)

    def inverse(self, probabilities: Any, *, clip: float = 1.0e-6) -> np.ndarray:
        """Evaluate the non-extrapolating linearly interpolated inverse map."""

        q = np.asarray(probabilities, dtype=np.float64)
        if not np.isfinite(q).all():
            raise ValueError("empirical inverse query must be finite")
        clipped = np.clip(q, clip, 1.0 - clip)
        return np.interp(
            clipped,
            self.probabilities,
            self.values,
            left=float(self.values[0]),
            right=float(self.values[-1]),
        ).astype(np.float64, copy=False)


def immutable_array(values: Any, *, dtype: Any = np.float64) -> np.ndarray:
    """Return an owned, read-only NumPy array for committed fit state."""

    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


__all__ = ["EmpiricalMargin", "immutable_array"]
