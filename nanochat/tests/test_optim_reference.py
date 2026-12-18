"""NumPy-only mathematical checks; these DO NOT execute the PyTorch optimizer.

The oracle evaluates Polar Express on singular values instead of using the
production Gram-matrix iteration. Tensor tests in test_optim.py separately
compare the actual optimizer to this independent numerical implementation.
Run these without PyTorch: python -m unittest discover -s tests -p test_optim_reference.py
"""

import math
import unittest

import numpy as np


COEFFICIENTS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def muon_direction_numpy(gradient, momentum_state, variance_state,
                         momentum=0.95, beta2=0.95, steps=5):
    """FP64 oracle for one unbatched matrix; returns new state without mutation."""
    gradient = np.asarray(gradient, dtype=np.float64)
    updated_momentum = momentum * momentum_state + (1 - momentum) * gradient
    nesterov = (1 - momentum) * gradient + momentum * updated_momentum
    rows, columns = gradient.shape
    row_lengths = np.linalg.norm(nesterov, axis=1, keepdims=True)
    target_row_length = np.linalg.norm(nesterov) / math.sqrt(rows)
    balanced = nesterov * target_row_length / np.maximum(row_lengths, 1e-6)
    normalized = balanced / (1.01 * np.linalg.norm(balanced) + 1e-6)

    # A polynomial in XX^T (or X^TX) acts on singular values as a*s+b*s^3+c*s^5.
    # This avoids duplicating either production branch's matrix multiplication.
    left, singular_values, right = np.linalg.svd(normalized, full_matrices=False)
    for a, b, c in COEFFICIENTS[:steps]:
        singular_values = (a * singular_values + b * singular_values ** 3
                           + c * singular_values ** 5)
    polar = (left * singular_values) @ right
    polar *= math.sqrt(min(rows, columns)) / max(np.linalg.norm(polar), 1e-6)

    axis = 1 if rows >= columns else 0
    current_variance = np.mean(polar ** 2, axis=axis, keepdims=True)
    updated_variance = beta2 * variance_state + (1 - beta2) * current_variance
    whitened = polar / np.sqrt(np.maximum(updated_variance, 1e-10))
    direction = whitened * np.linalg.norm(polar) / max(np.linalg.norm(whitened), 1e-10)
    return direction, updated_momentum, updated_variance


def empty_state(shape):
    rows, columns = shape
    return np.zeros(shape), np.zeros((rows, 1) if rows >= columns else (1, columns))


class MuonMathematicalReferenceTests(unittest.TestCase):
    def test_direction_norm_for_square_tall_and_wide_matrices(self):
        rng = np.random.default_rng(199)
        for shape in ((4, 4), (9, 3), (3, 9), (1, 7), (7, 1)):
            for steps in range(1, 6):
                with self.subTest(shape=shape, steps=steps):
                    direction, _, variance = muon_direction_numpy(
                        rng.normal(size=shape), *empty_state(shape), steps=steps)
                    self.assertTrue(np.isfinite(direction).all())
                    self.assertAlmostEqual(np.linalg.norm(direction), math.sqrt(min(shape)), places=11)
                    self.assertTrue((variance >= 0).all())

    def test_zero_gradient_and_zero_history_give_exact_zero(self):
        for shape in ((4, 4), (9, 3), (3, 9)):
            states = empty_state(shape)
            result = muon_direction_numpy(np.zeros(shape), *states)
            for tensor in result:
                np.testing.assert_array_equal(tensor, np.zeros_like(tensor))

    def test_momentum_history_still_updates_when_current_gradient_is_zero(self):
        rng = np.random.default_rng(42)
        for shape in ((8, 4), (4, 8)):
            _, momentum, variance = muon_direction_numpy(rng.normal(size=shape), *empty_state(shape))
            direction, next_momentum, _ = muon_direction_numpy(np.zeros(shape), momentum, variance)
            self.assertGreater(np.linalg.norm(direction), 0)
            np.testing.assert_allclose(next_momentum, 0.95 * momentum)

    def test_rank_deficient_matrices_stay_finite(self):
        for shape in ((6, 3), (3, 6)):
            gradient = np.zeros(shape)
            gradient[0, 0] = 1
            direction, _, variance = muon_direction_numpy(gradient, *empty_state(shape))
            self.assertTrue(np.isfinite(direction).all())
            self.assertTrue(np.isfinite(variance).all())
            self.assertAlmostEqual(np.linalg.norm(direction), math.sqrt(min(shape)), places=11)
            self.assertEqual(np.count_nonzero(direction), 1)

    def test_direction_is_odd_when_gradient_and_momentum_change_sign(self):
        rng = np.random.default_rng(63)
        shape = (5, 7)
        gradient, momentum = rng.normal(size=shape), rng.normal(size=shape)
        variance = np.abs(rng.normal(size=(1, 7)))
        positive = muon_direction_numpy(gradient, momentum, variance)
        negative = muon_direction_numpy(-gradient, -momentum, variance)
        np.testing.assert_allclose(positive[0], -negative[0], atol=1e-12)
        np.testing.assert_allclose(positive[1], -negative[1], atol=1e-12)
        np.testing.assert_allclose(positive[2], negative[2], atol=1e-12)

    def test_constant_gradient_momentum_matches_closed_form_without_input_mutation(self):
        rng = np.random.default_rng(187)
        gradient = rng.normal(size=(4, 3))
        original_gradient = gradient.copy()
        momentum, variance = empty_state(gradient.shape)
        for step in range(1, 8):
            old_momentum, old_variance = momentum.copy(), variance.copy()
            _, next_momentum, next_variance = muon_direction_numpy(gradient, momentum, variance)
            np.testing.assert_array_equal(momentum, old_momentum)
            np.testing.assert_array_equal(variance, old_variance)
            np.testing.assert_allclose(next_momentum, (1 - 0.95 ** step) * gradient, atol=1e-15)
            momentum, variance = next_momentum, next_variance
        np.testing.assert_array_equal(gradient, original_gradient)


if __name__ == "__main__":
    unittest.main()
