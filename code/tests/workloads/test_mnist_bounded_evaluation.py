"""Host checks for the image evaluator's validation-batch limit."""

from collections.abc import Iterator
import inspect
import math

import pytest
import torch

from cat.common import CATConfigurationError
from experiments.workloads import mnist
from experiments.workloads.mnist import _evaluate


class LogitModel(torch.nn.Module):
    """Return supplied two-class logits using one CPU parameter for device selection."""

    def __init__(self) -> None:
        """Create a deterministic model without random initialisation."""

        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the input logits without changing their values."""

        return inputs + self.anchor * 0


def _first_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Return two examples with one correct and one incorrect prediction."""

    return torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.tensor([0, 0])


def _second_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Return one example with equal class logits."""

    return torch.tensor([[0.0, 0.0]]), torch.tensor([0])


def test_positive_limit_does_not_request_excluded_batch() -> None:
    """A limit of one stops before the iterator's excluded-batch error."""

    requests: list[int] = []

    def batches() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield one valid batch and fail if another batch is requested."""

        requests.append(1)
        yield _first_batch()
        requests.append(2)
        raise RuntimeError("excluded batch was requested")

    model = LogitModel()
    metrics = _evaluate(model, batches(), 1)

    assert requests == [1]
    assert metrics["validation_accuracy"] == pytest.approx(0.5)
    assert metrics["validation_cross_entropy"] == pytest.approx(math.log1p(math.exp(-2)) + 1)


@pytest.mark.parametrize("limit", [0, 3])
@pytest.mark.parametrize("initial_training", [True, False])
def test_unbounded_and_short_loaders_keep_weighted_metrics_and_mode(
        limit: int, initial_training: bool,
) -> None:
    """Evaluate all examples when unlimited or the finite loader ends early."""

    model = LogitModel()
    model.train(initial_training)
    metrics = _evaluate(model, [_first_batch(), _second_batch()], limit)
    expected_loss = (2 * (math.log1p(math.exp(-2)) + 1) + math.log(2)) / 3

    assert set(metrics) == {"validation_accuracy", "validation_cross_entropy"}
    assert metrics["validation_accuracy"] == pytest.approx(2 / 3)
    assert metrics["validation_cross_entropy"] == pytest.approx(expected_loss)
    assert model.training is initial_training


def test_positive_limit_excludes_later_metrics() -> None:
    """A later batch with different losses and predictions cannot affect the result."""

    metrics = _evaluate(LogitModel(), [_first_batch(), _second_batch()], 1)

    assert metrics["validation_accuracy"] == pytest.approx(0.5)
    assert metrics["validation_cross_entropy"] == pytest.approx(math.log1p(math.exp(-2)) + 1)


def test_included_batch_error_propagates() -> None:
    """An iterator error within the requested prefix remains visible."""

    error = RuntimeError("included batch failed")

    def batches() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Fail while requesting the first included batch."""

        raise error
        yield _first_batch()

    with pytest.raises(RuntimeError, match="included batch failed") as captured:
        _evaluate(LogitModel(), batches(), 1)
    assert captured.value is error


def test_negative_limit_rejects_before_iterator_request() -> None:
    """Invalid limits fail before the loader is accessed."""

    def batches() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Raise if the invalid-limit path requests a batch."""

        raise AssertionError("loader was requested")
        yield _first_batch()

    with pytest.raises(CATConfigurationError, match="validation_max_batches must be non-negative"):
        _evaluate(LogitModel(), batches(), -1)


def test_empty_loader_reports_missing_samples() -> None:
    """An empty evaluation prefix is an error rather than a zero metric."""

    with pytest.raises(CATConfigurationError, match="Evaluation loader produced no MNIST samples"):
        _evaluate(LogitModel(), [], 1)


def test_heldout_evidence_uses_public_boundary() -> None:
    """Held-out producer evidence is resolved by the output-owned boundary."""

    source = inspect.getsource(mnist._load_and_verify_producer)

    assert "from ..outputs import" in source
    assert "heldout_producer_evidence" in source
    assert "contained_heldout_snapshot" in source
    assert "experiments.runner" not in source
    assert all(
        private_name not in source
        for private_name in (
            "_contained_heldout_snapshot",
            "_heldout_index_entry",
            "_heldout_producer_evidence",
            "_heldout_sha256",
        )
    )
