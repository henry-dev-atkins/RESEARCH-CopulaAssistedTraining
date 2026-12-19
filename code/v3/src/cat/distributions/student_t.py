"""Student-t copula marginal and conditional-law primitives."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy import stats

from cat.common import CATConfigurationError, derive_seed

from .base import Distribution


def _seed128(root_seed: int, domain: str, step: int) -> int:
    """Implement the seed128 operation for the supplied inputs."""
    child = derive_seed(int(root_seed), domain, int(step))
    return int.from_bytes(hashlib.sha256(int(child).to_bytes(8, "little")).digest()[:16], "little")


class StudentTDistribution(Distribution):
    """Pure fixed-df Student-t copula probability operations."""

    def cdf(self, values: Any, *, degrees_of_freedom: float) -> np.ndarray:
        """Map latent values to Student-t probabilities in FP64 SciPy."""

        result = stats.t.cdf(np.asarray(values, dtype=np.float64), df=float(degrees_of_freedom))
        if not np.isfinite(result).all():
            raise CATConfigurationError("Student-t CDF produced a non-finite value")
        return np.asarray(result, dtype=np.float64)

    def ppf(self, probabilities: Any, *, degrees_of_freedom: float) -> np.ndarray:
        """Map probabilities through the Student-t inverse CDF in FP64 SciPy."""

        values = np.asarray(probabilities, dtype=np.float64)
        df = float(degrees_of_freedom)
        result = np.asarray(stats.t.ppf(values, df=df), dtype=np.float64)
        if not np.isfinite(result).all():
            raise CATConfigurationError("Student-t inverse CDF produced a non-finite value")
        interior = (values > 0.0) & (values < 1.0)
        if np.any(interior):
            corrected = result[interior]
            probabilities = values[interior]
            corrected -= (stats.t.cdf(corrected, df=df) - probabilities) / stats.t.pdf(
                corrected,
                df=df,
            )
            result[interior] = corrected
        return result

    def conditional_samples(
        self,
        estimator: Any,
        active_indices: np.ndarray,
        dormant_indices: np.ndarray,
        active_values: np.ndarray,
        *,
        step: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Draw the exact 32 base/antithetic conditional sample pairs."""

        state = estimator.fit_state
        if state is None or not state.fit_ready:
            raise CATConfigurationError("Student-t copula fit is not ready for a dormant query")
        if dormant_indices.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, 0.0, 0.0, 0.0
        margins = state.margins
        if any(margins[int(index)] is None for index in np.concatenate((active_indices, dormant_indices))):
            raise CATConfigurationError("Student-t query references an uncommitted empirical margin")
        clip = float(estimator.uniform_clip)
        df = float(estimator.degrees_of_freedom)
        active_uniforms = np.fromiter(
            (
                float(margins[int(index)].forward(np.array([value]), clip=clip)[0])
                for index, value in zip(active_indices, active_values, strict=True)
            ),
            dtype=np.float64,
            count=active_indices.size,
        )
        z_active = self.ppf(active_uniforms, degrees_of_freedom=df)
        correlation = state.correlation
        r_aa = correlation[np.ix_(active_indices, active_indices)]
        r_sa = correlation[np.ix_(dormant_indices, active_indices)]
        r_ss = correlation[np.ix_(dormant_indices, dormant_indices)]
        if active_indices.size:
            try:
                solve_z = np.linalg.solve(r_aa, z_active)
                solve_as = np.linalg.solve(r_aa, r_sa.T)
            except np.linalg.LinAlgError as exc:
                raise CATConfigurationError("Student-t conditional correlation solve failed") from exc
            delta = float(z_active @ solve_z)
            conditional_location = r_sa @ solve_z
            schur = r_ss - r_sa @ solve_as
        else:
            delta = 0.0
            conditional_location = np.zeros(dormant_indices.size, dtype=np.float64)
            schur = r_ss.copy()
        conditional_df = df + float(active_indices.size)
        conditional_scale = ((df + delta) / conditional_df) * schur
        conditional_scale = 0.5 * (conditional_scale + conditional_scale.T)
        try:
            factor = np.linalg.cholesky(conditional_scale)
        except np.linalg.LinAlgError as exc:
            raise CATConfigurationError(
                "Student-t conditional covariance is not positive definite"
            ) from exc

        rng = np.random.Generator(np.random.PCG64(_seed128(estimator.root_seed, "student_conditional", step)))
        normals = rng.standard_normal((32, dormant_indices.size), dtype=np.float64)
        chi_square = rng.chisquare(conditional_df, size=32)
        latent_base = conditional_location[None, :] + (normals @ factor.T) * np.sqrt(
            conditional_df / chi_square
        )[:, None]
        latent_antithetic = conditional_location[None, :] - (normals @ factor.T) * np.sqrt(
            conditional_df / chi_square
        )[:, None]
        latent_samples = np.concatenate((latent_base, latent_antithetic), axis=0)
        unclipped_uniforms = self.cdf(latent_samples, degrees_of_freedom=df)
        uniforms = np.clip(unclipped_uniforms, clip, 1.0 - clip)
        estimator.uniform_clip_count += int(np.count_nonzero(uniforms != unclipped_uniforms))
        observed_samples = np.empty_like(uniforms)
        for column, index in enumerate(dormant_indices):
            observed_samples[:, column] = margins[int(index)].inverse(uniforms[:, column], clip=clip)
        if not np.isfinite(observed_samples).all():
            raise CATConfigurationError("Student-t conditional sampler produced non-finite observations")
        mean = observed_samples.mean(axis=0, dtype=np.float64)
        pair_means = 0.5 * (observed_samples[:32] + observed_samples[32:])
        pair_variances = (
            np.var(pair_means, axis=0, ddof=1).astype(np.float64, copy=False)
            if pair_means.shape[0] > 1
            else np.zeros(dormant_indices.size, dtype=np.float64)
        )
        standard_errors = np.sqrt(pair_variances / 32.0)
        pair_variance = float(pair_variances.mean(dtype=np.float64))
        standard_error = float(standard_errors.mean(dtype=np.float64))
        standard_error_max = float(standard_errors.max(initial=0.0))
        marginal_variance = np.fromiter(
            (float(margins[int(index)].variance) for index in dormant_indices),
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
        """Student rows intentionally expose no generic conditional variance."""

        del estimator, A, n_A, S, n_S
        return None


__all__ = ["StudentTDistribution"]
