"""CPU checks for deterministic single-epoch quantum loaders."""

from types import SimpleNamespace

import pytest
import torch

from experiments import runner, training
from experiments.workloads import quantum, _reference


@pytest.mark.parametrize("kind", ["vqc252", "vqc120"])
@pytest.mark.parametrize("limit,expected", [(0, 4), (3, 3), (4, 4), (5, 4)])
def test_quantum_epoch_order_and_horizon(kind, limit, expected):
    inputs = torch.arange(5, dtype=torch.float32).reshape(5, 1)
    targets = torch.arange(5)
    config = SimpleNamespace(training=SimpleNamespace(epochs=2, max_steps=limit))
    def make_loader():
        kwargs = dict(inputs=inputs, targets=targets, batch_size=3, root_seed=7, epochs=2)
        if kind == "vqc120":
            return quantum._VQC120EpochLoader(**kwargs, source_ids=tuple(range(100, 105)))
        return quantum._VQCEpochLoader(**kwargs)

    expected_batches = []
    for epoch in range(2):
        generator = torch.Generator().manual_seed(quantum.derive_seed(7, "dataloader_order", epoch))
        order = torch.randperm(5, generator=generator).tolist()
        for index, offset in enumerate((0, 3)):
            positions = order[offset:offset + 3]
            ids = tuple(100 + position for position in positions) if kind == "vqc120" else tuple(
                32 * (epoch * 2 + index) + i for i in range(len(positions)))
            expected_batches.append((positions, ids))

    def trajectory():
        loader = make_loader()
        assert len(loader) == 2
        assert _reference.planned_steps(config, loader) == expected
        assert training._planned_optimizer_steps(config, SimpleNamespace(train_loader=loader)) == expected
        if kind == "vqc252":
            assert quantum._planned_vqc252_optimizer_steps(config, steps_per_epoch=len(loader)) == expected
        batches = list(runner._training_batches(loader, config))
        return [(batch.inputs.flatten().int().tolist(),
                 batch.stable_example_ids if kind == "vqc120" else batch.example_draw_ids) for batch in batches]

    assert trajectory() == expected_batches[:expected]
    assert trajectory() == expected_batches[:expected]
