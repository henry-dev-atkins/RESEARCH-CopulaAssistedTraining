"""Fixed depth-two vine-copula probability primitives and sampling."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy import special

from cat.common import CATConfigurationError, derive_seed

from .base import Distribution


_FAMILIES = frozenset({"independence", "gaussian", "student_t"})


def _seed128(root_seed: int, domain: str, step: int) -> int:
    """Implement the seed128 operation for the supplied inputs."""
    child = derive_seed(int(root_seed), domain, int(step))
    return int.from_bytes(hashlib.sha256(int(child).to_bytes(8, "little")).digest()[:16], "little")


def _rho(parameters: Any) -> float:
    """Implement the rho operation for the supplied inputs."""
    if isinstance(parameters, dict):
        value = parameters.get("rho", 0.0)
    else:
        value = parameters
    result = float(value)
    if not np.isfinite(result) or abs(result) > 0.95 + 1.0e-12:
        raise CATConfigurationError("vine pair rho must be finite and in [-0.95, 0.95]")
    return result


class VineCopulaDistribution(Distribution):
    """Pure pair h/inverse-h and fixed depth-two conditional recursion."""

    def h_function(self, u: Any, v: Any, *, family: str, parameters: Any) -> np.ndarray:
        """Evaluate one pair-copula conditional CDF in its first argument."""

        if family not in _FAMILIES:
            raise CATConfigurationError(f"unsupported vine pair family: {family!r}")
        first = np.clip(np.asarray(u, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
        second = np.clip(np.asarray(v, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
        if family == "independence":
            return first.copy()
        rho = _rho(parameters)
        root = np.sqrt(1.0 - rho * rho)
        if family == "gaussian":
            z_first = special.ndtri(first)
            z_second = special.ndtri(second)
            result = special.ndtr((z_first - rho * z_second) / root)
        else:
            z_first = special.stdtrit(5.0, first)
            z_second = special.stdtrit(5.0, second)
            argument = (z_first - rho * z_second) * np.sqrt(
                6.0 / ((5.0 + z_second * z_second) * (1.0 - rho * rho))
            )
            result = special.stdtr(6.0, argument)
        if not np.isfinite(result).all():
            raise CATConfigurationError("vine h-function produced non-finite values")
        return np.clip(np.asarray(result, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)

    def inverse_h_function(self, q: Any, v: Any, *, family: str, parameters: Any) -> np.ndarray:
        """Evaluate the algebraic inverse h-function in its first argument."""

        if family not in _FAMILIES:
            raise CATConfigurationError(f"unsupported vine pair family: {family!r}")
        probability = np.clip(np.asarray(q, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
        conditioning = np.clip(np.asarray(v, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)
        if family == "independence":
            return probability.copy()
        rho = _rho(parameters)
        if family == "gaussian":
            latent = rho * special.ndtri(conditioning) + np.sqrt(1.0 - rho * rho) * special.ndtri(
                probability
            )
            result = special.ndtr(latent)
        else:
            z_conditioning = special.stdtrit(5.0, conditioning)
            latent = rho * z_conditioning + special.stdtrit(6.0, probability) * np.sqrt(
                (5.0 + z_conditioning * z_conditioning) * (1.0 - rho * rho) / 6.0
            )
            result = special.stdtr(5.0, latent)
        if not np.isfinite(result).all():
            raise CATConfigurationError("vine inverse h-function produced non-finite values")
        return np.clip(np.asarray(result, dtype=np.float64), 1.0e-6, 1.0 - 1.0e-6)

    def conditional_samples(
        self,
        estimator: Any,
        active_indices: np.ndarray,
        dormant_indices: np.ndarray,
        active_values: np.ndarray,
        *,
        step: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Sample both dormant tails around one contiguous active vine window."""

        state = estimator.fit_state
        if state is None or not state.fit_ready:
            raise CATConfigurationError("vine fit is not ready for a dormant query")
        if dormant_indices.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, 0.0, 0.0, 0.0
        order = tuple(int(value) for value in state.order)
        position_of = {coordinate: position for position, coordinate in enumerate(order)}
        try:
            active_positions = np.asarray([position_of[int(index)] for index in active_indices], dtype=np.int64)
            dormant_positions = np.asarray([position_of[int(index)] for index in dormant_indices], dtype=np.int64)
        except KeyError as exc:
            raise CATConfigurationError("vine query index is outside the committed order") from exc
        sorted_active_positions = np.sort(active_positions)
        if sorted_active_positions.size < 2 or not np.array_equal(
            sorted_active_positions,
            np.arange(sorted_active_positions[0], sorted_active_positions[-1] + 1),
        ):
            raise CATConfigurationError("vine active coordinates must form one contiguous window of length >= 2")
        left = int(sorted_active_positions[0])
        right = int(sorted_active_positions[-1])
        clip = float(estimator.uniform_clip)
        active_uniform_by_position: dict[int, float] = {}
        for coordinate, value in zip(active_indices, active_values, strict=True):
            position = position_of[int(coordinate)]
            margin = state.margins[int(coordinate)]
            if margin is None:
                raise CATConfigurationError("vine query references an uncommitted empirical margin")
            active_uniform_by_position[position] = float(margin.forward(np.array([value]), clip=clip)[0])

        ascending_dormant_positions = np.sort(dormant_positions)
        rng = np.random.Generator(np.random.PCG64(_seed128(estimator.root_seed, "vine_conditional", step)))
        base_uniforms = rng.random((32, dormant_indices.size), dtype=np.float64)
        antithetic_uniforms = 1.0 - base_uniforms
        all_draws = np.concatenate((base_uniforms, antithetic_uniforms), axis=0)
        samples = np.empty((64, dormant_indices.size), dtype=np.float64)
        dormant_column = {int(position): column for column, position in enumerate(ascending_dormant_positions)}

        for sample_id in range(64):
            uniforms_by_position = dict(active_uniform_by_position)
            random_by_position = {
                int(position): float(all_draws[sample_id, column])
                for column, position in enumerate(ascending_dormant_positions)
            }
            for position in range(right + 1, len(order)):
                a = self.h_function(
                    uniforms_by_position[position - 2],
                    uniforms_by_position[position - 1],
                    family=state.tree1_families[position - 2],
                    parameters=state.tree1_parameters[position - 2],
                )
                conditional = self.inverse_h_function(
                    random_by_position[position],
                    a,
                    family=state.tree2_families[position - 2],
                    parameters=state.tree2_parameters[position - 2],
                )
                uniforms_by_position[position] = float(
                    self.inverse_h_function(
                        conditional,
                        uniforms_by_position[position - 1],
                        family=state.tree1_families[position - 1],
                        parameters=state.tree1_parameters[position - 1],
                    )
                )
            for position in range(left - 1, -1, -1):
                a = self.h_function(
                    uniforms_by_position[position + 2],
                    uniforms_by_position[position + 1],
                    family=state.tree1_families[position + 1],
                    parameters=state.tree1_parameters[position + 1],
                )
                conditional = self.inverse_h_function(
                    random_by_position[position],
                    a,
                    family=state.tree2_families[position],
                    parameters=state.tree2_parameters[position],
                )
                uniforms_by_position[position] = float(
                    self.inverse_h_function(
                        conditional,
                        uniforms_by_position[position + 1],
                        family=state.tree1_families[position],
                        parameters=state.tree1_parameters[position],
                    )
                )
            for position in ascending_dormant_positions:
                coordinate = order[int(position)]
                margin = state.margins[coordinate]
                if margin is None:
                    raise CATConfigurationError("vine sampler references an uncommitted empirical margin")
                column = dormant_column[int(position)]
                samples[sample_id, column] = float(
                    margin.inverse(np.array([uniforms_by_position[int(position)]]), clip=clip)[0]
                )
        if not np.isfinite(samples).all():
            raise CATConfigurationError("vine conditional sampler produced non-finite observations")

        # Reorder from ascending vine positions to the factual input S prefix.
        position_to_sorted_column = {
            int(position): column for column, position in enumerate(ascending_dormant_positions)
        }
        reordered = np.empty_like(samples)
        for output_column, position in enumerate(dormant_positions):
            reordered[:, output_column] = samples[:, position_to_sorted_column[int(position)]]
        mean = reordered.mean(axis=0, dtype=np.float64)
        pair_means = 0.5 * (reordered[:32] + reordered[32:])
        pair_variances = np.var(pair_means, axis=0, ddof=1).astype(np.float64, copy=False)
        standard_errors = np.sqrt(pair_variances / 32.0)
        pair_variance = float(pair_variances.mean(dtype=np.float64))
        standard_error = float(standard_errors.mean(dtype=np.float64))
        standard_error_max = float(standard_errors.max(initial=0.0))
        marginal_variance = np.fromiter(
            (float(state.margins[int(index)].variance) for index in dormant_indices),
            dtype=np.float64,
            count=dormant_indices.size,
        )
        return mean, marginal_variance, pair_variance, standard_error, standard_error_max

    def conditional_mean(self, estimator: Any, A: Any, n_A: Any, S: Any, n_S: Any, g_A: Any) -> Any:
        """Return a deterministic conditional mean for the estimator's current step."""

        return estimator._distribution_query(A, n_A, S, n_S, g_A, step=estimator.query_step)[0]

    def conditional_variance_diag(
        self,
        estimator: Any,
        A: Any,
        n_A: Any,
        S: Any,
        n_S: Any,
    ) -> Any:
        """Vine rows intentionally expose no generic conditional variance."""

        del estimator, A, n_A, S, n_S
        return None


__all__ = ["VineCopulaDistribution"]
