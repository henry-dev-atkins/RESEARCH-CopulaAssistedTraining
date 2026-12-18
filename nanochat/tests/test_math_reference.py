"""Independent NumPy mathematical oracles; these DO NOT run nanochat.cat.

Run without PyTorch or pytest:
    python -m unittest discover -s tests -p test_math_reference.py -v

These checks establish the identities underlying the estimator, including
shared latent factors across storage chunks and per-update rank truncation.
They cannot establish that the separate PyTorch implementation executes,
backpropagates, resumes, or improves training quality or runtime.
"""

import unittest

import numpy as np


def conditional_by_chunks(mean, diagonal, factor, observed, active, chunk_size):
    rank = factor.shape[1]
    matrix, rhs = np.eye(rank), np.zeros(rank)
    for start in range(0, len(mean), chunk_size):
        stop = min(start + chunk_size, len(mean))
        use = np.flatnonzero(active[start:stop]) + start
        weighted = factor[use] / diagonal[use, None]
        matrix += factor[use].T @ weighted
        rhs += weighted.T @ (observed[use] - mean[use])
    latent = np.linalg.solve(matrix, rhs)
    return mean[~active] + factor[~active] @ latent


def compress_by_chunks(factor, innovation, beta, rank_limit, chunk_size):
    """A streaming factor update; the dense reference below is independent."""
    width = factor.shape[1] + 1
    gram = np.zeros((width, width))
    augmented_chunks = []
    for start in range(0, len(innovation), chunk_size):
        stop = min(start + chunk_size, len(innovation))
        augmented = np.column_stack((factor[start:stop] * np.sqrt(beta),
                                     innovation[start:stop] * np.sqrt(beta * (1 - beta))))
        augmented_chunks.append(augmented)
        gram += augmented.T @ augmented
    _, eigenvectors = np.linalg.eigh(gram)
    rank = min(width, rank_limit, len(innovation))
    projection = eigenvectors[:, -rank:]
    return np.concatenate([augmented @ projection for augmented in augmented_chunks])


class GaussianReferenceTests(unittest.TestCase):
    def test_latent_conditionals_equal_dense_gaussian_for_domains_and_empty_active_set(self):
        random = np.random.default_rng(912)
        comparisons = 0
        # The active subsets represent all-domain, eligible-only and zero-active
        # observation domains. Chunk boundaries deliberately split active sets.
        for dimension in (1, 9, 27):
            for rank in (0, 1, 4):
                mean = random.normal(size=dimension)
                factor = random.normal(size=(dimension, rank)) * 0.5
                diagonal = np.exp(random.uniform(-3, 2, dimension))
                observed = random.normal(size=dimension)
                covariance = np.diag(diagonal) + factor @ factor.T
                masks = (np.zeros(dimension, dtype=bool), np.ones(dimension, dtype=bool),
                         np.arange(dimension) % 3 == 0, np.arange(dimension) % 2 == 0)
                for active in masks:
                    expected = mean[~active] + covariance[np.ix_(~active, active)] @ np.linalg.solve(
                        covariance[np.ix_(active, active)], observed[active] - mean[active])
                    for chunk_size in (1, 5, 100):
                        with self.subTest(dimension=dimension, rank=rank, active=int(active.sum()),
                                          chunk_size=chunk_size):
                            actual = conditional_by_chunks(mean, diagonal, factor, observed, active, chunk_size)
                            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
                            comparisons += 1
        self.assertEqual(comparisons, 108)

    def test_streaming_factors_equal_dense_recurrence_with_rank_truncation_each_probe(self):
        random = np.random.default_rng(193)
        comparisons = 0
        for dimension in (3, 11):
            gradients = random.normal(size=(12, dimension))
            for beta in (0.0, 0.7, 0.99):
                for rank_limit in (1, 3, 20):
                    for chunk_size in (1, 4, 100):
                        covariance = np.zeros((dimension, dimension))
                        mean = gradients[0].copy()
                        factor = np.empty((dimension, 0))
                        for step, gradient in enumerate(gradients[1:], start=1):
                            innovation = gradient - mean
                            # Truncate the DENSE covariance at each step, not only
                            # at the end; those are distinct estimators at low rank.
                            covariance = beta * covariance + beta * (1 - beta) * np.outer(innovation, innovation)
                            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                            use = min(step, rank_limit, dimension)
                            covariance = ((eigenvectors[:, -use:] * np.maximum(eigenvalues[-use:], 0))
                                          @ eigenvectors[:, -use:].T)
                            factor = compress_by_chunks(factor, innovation, beta, rank_limit, chunk_size)
                            mean = mean + (1 - beta) * innovation
                            with self.subTest(dimension=dimension, beta=beta, rank=rank_limit,
                                              chunk_size=chunk_size, probe=step):
                                np.testing.assert_allclose(factor @ factor.T, covariance,
                                                           atol=2e-11, rtol=2e-10)
                                self.assertLessEqual(factor.shape[1], min(rank_limit, dimension))
                                comparisons += 1
        self.assertEqual(comparisons, 594)

    def test_rank_truncation_retains_optimal_trace_at_each_update(self):
        random = np.random.default_rng(602)
        factor = random.normal(size=(17, 3))
        innovation = random.normal(size=17)
        beta = 0.81
        covariance = beta * factor @ factor.T + beta * (1 - beta) * np.outer(innovation, innovation)
        eigenvalues = np.linalg.eigvalsh(covariance)
        compressed = compress_by_chunks(factor, innovation, beta, rank_limit=2, chunk_size=4)
        residual = covariance - compressed @ compressed.T
        np.testing.assert_allclose(np.trace(compressed @ compressed.T), eigenvalues[-2:].sum(), rtol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(residual).min(), -1e-12)
        np.testing.assert_allclose(np.linalg.norm(residual, "fro"), np.linalg.norm(eigenvalues[:-2]), rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
