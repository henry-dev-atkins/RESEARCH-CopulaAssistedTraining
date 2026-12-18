"""Exercise temporal checkpoint routing from the real linear vision builder."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments import measurements, runner
from experiments.config import load_and_validate_config
from experiments.training import CANONICAL_SECTION_IDS, run_training
from experiments.workloads import _reference, mnist
from tests.experiments.test_training_sections import _Event, _terminal_metadata
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader


@pytest.mark.parametrize("maximum,steps", [(0, 20), (5, 5)])
def test_temporal_builder_routes_checkpoint_and_live_quality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maximum: int, steps: int,
) -> None:
    """Run the builder and recorder with a simulated native CAT transaction."""
    source = Path("configs/diagnostics/temporal_fill/linear_mnist/ema/seed0/experiment.toml")
    original = load_and_validate_config(source)
    config = replace(original, training=replace(original.training, max_steps=maximum))
    (tmp_path / "resolved.toml").write_text('schema_version = "1.0"\n', encoding="utf-8")
    def forbid_cuda_initialisation() -> None:
        raise AssertionError("host fixture attempted CUDA initialisation")

    def unavailable_memory(*args, **kwargs):
        raise RuntimeError("CUDA memory counters unavailable in host fixture")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda_initialisation)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", unavailable_memory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    loader = VerifiedTestLoader(range(2))
    monkeypatch.setattr(mnist, "build_mnist_data", lambda config: (loader, ()))
    monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
    monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
    monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, optimiser: {})
    for name in ("empty", "zeros", "full"):
        original_factory = getattr(torch, name)

        def host_factory(*args, _original=original_factory, **kwargs):
            device = kwargs.get("device")
            if isinstance(device, (str, torch.device)) and torch.device(device).type == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, host_factory)
        args = ((1,), 0) if name == "full" else ((1,),)
        for device in ("cuda", "cuda:0", torch.device("cuda"), "cpu"):
            assert getattr(torch, name)(*args, device=device).device.type == "cpu"
        assert getattr(torch, name)(*args).device.type == "cpu"
    original_tensor_to = torch.Tensor.to

    def host_tensor_to(self, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        if isinstance(device, (str, torch.device)) and torch.device(device).type == "cuda":
            if "device" in kwargs:
                kwargs["device"] = "cpu"
            elif args:
                args = ("cpu", *args[1:])
        return original_tensor_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", host_tensor_to)
    class HostRecorder(measurements.UnifiedMeasurements):
        def __init__(self, *args, **kwargs):
            with monkeypatch.context() as host:
                host.setattr(torch.cuda, "is_available", lambda: False)
                super().__init__(*args, **kwargs, event_factory=_Event, synchronizer=lambda: None,
                                 elapsed_ms=lambda *_: 1.0)

    monkeypatch.setattr(measurements, "UnifiedMeasurements", HostRecorder)
    evaluations = []

    def quality(model, loader, limit):
        value = float(next(model.parameters()).detach().flatten()[0])
        evaluations.append(value)
        return {"validation_accuracy": value / 100, "validation_cross_entropy": value}

    monkeypatch.setattr(mnist, "_evaluate", quality)

    class HostCAT:
        last_selection = None
        last_estimate = None
        last_flop_facts = None

        def __init__(self, model, recorder, options):
            self.model = model
            self.recorder = recorder
            self.options = options
            self.optimiser = object()
            self.estimator = SimpleNamespace(
                options=SimpleNamespace(name="host_fixture"),
                    fatal_estimator_status=torch.zeros((), dtype=torch.int32, device="cpu"),
                report=lambda: {},
            )
            self.selector = SimpleNamespace(fatal_selector_status=torch.zeros((), dtype=torch.int32, device="cpu"))
            self.completed = -1
            monkeypatch.setattr(recorder, "record_completed_cat_step", lambda **kwargs: None)

        def step(self, batch, *, global_step):
            self.recorder.begin_step(global_step)
            self.recorder.write_value("train_loss", torch.tensor(float(global_step)))
            for section in CANONICAL_SECTION_IDS:
                self.recorder.begin_section(section, global_step)
                self.recorder.end_section(section, global_step, outcome="completed")
            with torch.no_grad():
                next(self.model.parameters()).fill_(global_step + 1)
            self.recorder.end_step(global_step, outcome="completed")
            self.completed = global_step
            return SimpleNamespace(prediction=None, loss=None)

        def report(self):
            return {"completed_global_step": self.completed, "first_failed_step": -1,
                    "runtime_error": None, "estimator_error": None, "estimator": {}}

    monkeypatch.setattr(_reference, "build_cat_step",
                        lambda model, **kwargs: HostCAT(model, kwargs["recorder"], kwargs["options"]))
    workload = mnist.build_mnist_workload(config, recorder_factory=runner._ordinary_recorder_factory(config, tmp_path))
    assert workload.metadata["vision_raw_data_identity"] is loader.vision_raw_data_identity
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    recorder = workload.cat_step.recorder
    assert workload.cat_step.options.planned_steps == steps
    assert recorder.event_capacity == 2
    batches = [
        (torch.zeros((2, 1, 28, 28)), torch.zeros(2, dtype=torch.long))
        for _ in range(steps)
    ]
    run_training(workload=workload, batches=batches, recorder=recorder, cat_step=workload.cat_step,
                 terminal_metadata=_terminal_metadata(), planned_steps=steps,
                 snapshot_after_steps=workload.snapshot_after_steps, snapshot_writer=workload.snapshot_writer)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    checkpoints = [row for row in rows if row.get("checkpoint_id")]
    boundaries = list(range(2, steps + 1, 2))
    assert [row["checkpoint_id"] for row in checkpoints] == [f"epoch_{step // 2}" for step in boundaries]
    assert [row["completed_global_step"] for row in checkpoints] == boundaries
    assert [row["checkpoint_validation_cross_entropy"] for row in checkpoints] == boundaries
    index = json.loads((tmp_path / "snapshots" / "index.json").read_text())
    assert [entry["checkpoint_id"] for entry in index["snapshots"]] == [
        f"epoch_{step // 2}" for step in boundaries]
    assert [entry["completed_global_step"] for entry in index["snapshots"]] == boundaries
    assert evaluations == [steps, *boundaries]
    assert float(next(workload.model.parameters()).flatten()[0]) == steps
    assert workload.model.training
    epochs = [row for row in rows if "completed_epoch" in row]
    assert [row["completed_epoch"] for row in epochs] == (list(range(1, 11)) if maximum == 0 else [])
    assert [row["train_loss"] for row in epochs] == (
        [step + 0.5 for step in range(0, 20, 2)] if maximum == 0 else [])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["checks"]["memory"]["state"] == "error"
    assert any(error["code"] == "cuda_peak_memory_unavailable"
               for error in summary["checks"]["memory"]["errors"])
