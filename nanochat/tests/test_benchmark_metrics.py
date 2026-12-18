import unittest

import torch

from nanochat.benchmark_metrics import (
    dense_equivalent_flops,
    linear_execution_flops,
    token_accuracy,
)


class BenchmarkMetricTests(unittest.TestCase):
    def test_token_accuracy_ignores_negative_targets(self):
        logits = torch.tensor(
            [[[3.0, 1.0], [1.0, 4.0], [2.0, 1.0]]]
        )
        targets = torch.tensor([[0, 0, -1]])

        correct, count = token_accuracy(logits, targets)

        self.assertEqual((correct, count), (1, 2))

    def test_dense_equivalent_flops_uses_six_parameter_token_rule(self):
        self.assertEqual(dense_equivalent_flops(10, 20), 1200)

    def test_linear_execution_flops_counts_execution_flags(self):
        sizes = [10, 20]
        forward = [True, False]
        input_backward = [True, False]
        weight_backward = [True, False]

        result = linear_execution_flops(
            sizes,
            tokens=5,
            forward=forward,
            input_backward=input_backward,
            weight_backward=weight_backward,
        )

        self.assertEqual(result, 300)


if __name__ == "__main__":
    unittest.main()
