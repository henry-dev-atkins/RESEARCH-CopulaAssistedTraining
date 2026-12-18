"""Exercise the shared dense Adam owner through host result publication."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.options import CosineSchedule, OptimizerOptions
from experiments import outputs, runner
from experiments.config import load_and_validate_config
from experiments.workloads import _reference, mnist
from tests.experiments import test_partial_flop_transaction_publication as fixture


def test_dense_adam_real_host_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run actual dense updates, snapshots and reuse with synthetic FLOP evidence."""

    class DenseTransaction(fixture._Transaction):
        def __init__(self, kind: str) -> None:
            super().__init__(kind)
            config = load_and_validate_config(Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml"))
            self.model = mnist.MNISTLinear()
            self.oracle = mnist.MNISTLinear()
            self.oracle.load_state_dict(self.model.state_dict())
            geometry = mnist._build_linear_geometry(self.model, config)
            self.options = OptimizerOptions(rule="adamw", learning_rate=0.07, weight_decay=0.03,
                weight_decay_mode="decoupled", weight_decay_scope="declared_parameter_group",
                grad_clip_norm=0.5, grad_clip_scope="exact_only", momentum=None,
                beta1=0.9, beta2=0.999, eps=1e-8,
                lr_schedule=CosineSchedule(kind="cosine", min_learning_rate=0.0))
            self.optimiser, _, self.spans = _reference.build_dense_optimiser(self.model, geometry, config, self.options)
            oracle_params = tuple(self.oracle.parameters())
            self.oracle_optimiser = torch.optim.AdamW([
                {"params": [oracle_params[0]], "weight_decay": 0.03},
                {"params": [oracle_params[1]], "weight_decay": 0.0},
            ], lr=0.07, betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False, capturable=False)
            self.initial = copy.deepcopy(self.model.state_dict())
            self.scales = []
            self.gradients = tuple(p.grad for p in self.model.parameters())

        def forward(self, selection, batch, *, step):
            self.inputs = batch[0].expand(-1, 784)
            return self.model(self.inputs)

        def acquire_exact(self, selection, loss, *, step):
            self.optimiser.zero_grad(set_to_none=False)
            loss.backward()
            self.oracle_optimiser.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(self.oracle(self.inputs), self.target).backward()
            return torch.cat([p.grad.flatten().clone() for p in self.model.parameters()])

        def loss(self, prediction, batch, *, step):
            self.target = batch[1].expand(-1, 10)
            return torch.nn.functional.mse_loss(prediction, self.target)

        def apply_update(self, selection, exact_active, estimate, *, step):
            oracle_parameters = tuple(self.oracle.parameters())
            norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten().double() for p in oracle_parameters]))
            scale = min(1.0, 0.5 / (norm.item() + 1e-12))
            self.scales.append(scale)
            for parameter in oracle_parameters:
                parameter.grad.mul_(scale)
            rate = 0.5 * 0.07 * (1.0 + math.cos(math.pi * step / 2))
            for group in self.oracle_optimiser.param_groups:
                group["lr"] = rate
            self.oracle_optimiser.step()
            _reference.apply_dense_optimiser(self.optimiser, self.spans, exact_active, self.options,
                step=step, planned_steps=3, decay_membership=(True, False))
            assert [group["lr"] for group in self.optimiser.param_groups] == [rate, rate]
            for actual, expected, original in zip(self.model.parameters(), oracle_parameters, self.gradients, strict=True):
                assert actual.grad is original
                torch.testing.assert_close(actual.grad, expected.grad)
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(self.optimiser.state[actual][key], self.oracle_optimiser.state[expected][key])
            return SimpleNamespace(successful_commit=True)

    monkeypatch.setattr(fixture, "_Transaction", DenseTransaction)
    root = tmp_path / "result"
    workload, facts = fixture._transaction(root, "immediate", "partial")
    assert len(workload.scales) == 3 and min(workload.scales) < 1.0
    assert any(not torch.equal(workload.initial[k], v) for k, v in workload.model.state_dict().items())
    assert outputs.load_ordinary_status(root).state == "completed"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["quality"]["state"] == "ok"
    assert summary["checks"]["flops"]["state"] == "error"
    assert [json.loads(row)["global_step"] for row in (root / "steps.jsonl").read_text().splitlines()] == [0, 1, 2]
    runner._validate_vision_snapshot_index(root, config=facts["config"], resolved_digest=facts["digest"])
    kwargs = {"expected_digest": facts["digest"], "expected_execution_identity": facts["identity"],
              "required_artifacts": facts["required"]}
    before = {name: (root / name).read_bytes() for name in outputs._actual_relative_files(root)}
    assert outputs.verify_ordinary_reusable_or_block(root, **kwargs) == root
    assert before == {name: (root / name).read_bytes() for name in before}
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    for name, data in before.items():
        path = damaged / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    summary["checks"]["flops"]["errors"][0]["code"] = "invented"
    outputs.write_json_atomic(damaged / "summary.json", summary)
    with pytest.raises(outputs.ExistingResultError, match="FLOP"):
        outputs.verify_ordinary_reusable_or_block(damaged, **kwargs)
