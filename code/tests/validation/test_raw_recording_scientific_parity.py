"""Numerical parity of the two raw recording modes on the fixed workload."""

import random
from typing import Any

import numpy as np
import pytest
import torch

from validation.case_worker import _note_secondary, _prepare_raw_workload


def _run_member(raw: Any, enabled: bool) -> dict[str, Any]:
    """Run and join one member, retaining its owner if completion is unknown."""

    recorder = None
    phase = "setup"
    joined = False
    try:
        raw.reset()
        recorder = raw.new_recorder(enabled)
        phase = "pre_join"
        raw.synchronize()
        phase = "body"
        raw.run_step(recorder)
        phase = "join"
        recorder.join_diagnostic_step(0)
        joined = True
        phase = "capture"
        model = raw.workload.model
        state = {
            "loss": recorder.recorder._train_loss_values[0].detach().cpu().clone(),
            "parameters": {name: value.detach().cpu().clone()
                           for name, value in model.named_parameters()},
            "gradients": {name: None if value.grad is None else value.grad.detach().cpu().clone()
                          for name, value in model.named_parameters()},
            "update": {name: raw.workload.optimiser.state[value]["momentum_buffer"].detach().cpu().clone()
                       for name, value in model.named_parameters()},
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "cpu_rng": torch.get_rng_state().clone(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }
        recorder.release_diagnostic_slot(0)
        return state
    except BaseException as primary:
        if phase in {"setup", "pre_join"}:
            member_recorder = getattr(raw, "member_recorder", None)
            if member_recorder is not None:
                member_recorder.seal_diagnostic()
            stream = getattr(raw, "stream", None)
            if phase == "setup" and stream is not None and not getattr(raw, "setup_join_failed", False):
                try:
                    stream.synchronize()
                    joined = True
                except BaseException as secondary:
                    _note_secondary(primary, "diagnostic setup join", secondary)
        elif phase == "body":
            try:
                outcome = recorder.closed_step_outcome(0)
            except BaseException as secondary:
                _note_secondary(primary, "diagnostic step state", secondary)
                outcome = None
            try:
                if outcome is None:
                    recorder.join_diagnostic_stream()
                else:
                    recorder.join_diagnostic_step(0)
                joined = True
            except BaseException as secondary:
                _note_secondary(primary, "diagnostic join", secondary)
        if not joined:
            BaseException.__setattr__(primary, "_raw_diagnostic_owner", (raw, recorder))
            BaseException.add_note(primary, "CUDA stream join is unknown. Retain this exception and its owner.")
        raise


@pytest.mark.parametrize("phase", ["setup", "pre_join", "body", "open_body", "join"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_member_failure_joins_or_retains_owner(phase: str, cleanup_fails: bool) -> None:
    """A failed member retains its primary error and unknown stream ownership."""

    from types import SimpleNamespace

    primary = RuntimeError(phase)
    cleanup = RuntimeError("cleanup join failed")
    calls: list[str] = []

    class Stream:
        def synchronize(self) -> None:
            calls.append("setup_join")
            if cleanup_fails:
                raise cleanup

    class Recorder:
        def closed_step_outcome(self, step: int) -> str | None:
            return None if phase == "open_body" else "failed"

        def join_diagnostic_stream(self) -> None:
            calls.append("stream_join")
            if cleanup_fails:
                raise cleanup

        def join_diagnostic_step(self, step: int) -> None:
            calls.append("step_join")
            if phase == "join":
                raise primary
            if cleanup_fails:
                raise cleanup

    class Workload:
        stream = Stream()
        class MemberRecorder:
            """Expose the diagnostic sealing boundary used by the raw worker."""

            def __init__(self) -> None:
                self.sealed = False

            def seal_diagnostic(self) -> None:
                """Record that diagnostic recovery has sealed the recorder."""

                self.sealed = True

        member_recorder = MemberRecorder()
        setup_join_failed = False

        def reset(self) -> None:
            if phase == "setup":
                raise primary

        def new_recorder(self, enabled: bool) -> Recorder:
            return Recorder()

        def synchronize(self) -> None:
            if phase == "pre_join":
                raise primary

        def run_step(self, recorder: Recorder) -> None:
            if phase in {"body", "open_body"}:
                raise primary

    raw = Workload()
    with pytest.raises(RuntimeError) as caught:
        _run_member(raw, True)
    assert caught.value is primary
    expected = {"setup": ["setup_join"], "pre_join": [], "body": ["step_join"],
                "open_body": ["stream_join"], "join": ["step_join"]}
    assert calls == expected[phase]
    unknown = cleanup_fails or phase in {"pre_join", "join"}
    if unknown:
        assert getattr(primary, "_raw_diagnostic_owner")[0] is raw
    else:
        assert not hasattr(primary, "_raw_diagnostic_owner")
    if phase == "pre_join":
        assert raw.member_recorder.sealed
    if cleanup_fails and phase not in {"pre_join", "join"}:
        assert any("cleanup join failed" in note for note in primary.__notes__)


@pytest.mark.cuda
def test_raw_recording_modes_preserve_scientific_state() -> None:
    """Compare real one-step MNIST state after full and reduced recording."""

    payload = {
        "case": "selected_linear_rows",
        "dimensions": {"batch": 32, "input_width": 784, "output_width": 10,
                       "active_rows": 10, "bias": True},
    }
    raw = _prepare_raw_workload(payload)
    full = _run_member(raw, True)
    reduced = _run_member(raw, False)
    assert torch.isfinite(full["loss"]).all()
    assert torch.equal(full["loss"], reduced["loss"])
    assert any(not torch.equal(value, raw.model_state[name])
               for name, value in full["parameters"].items())
    assert set(full["gradients"]) == set(full["parameters"])
    assert all(value is not None for value in full["gradients"].values())
    for category in ("parameters", "gradients", "update"):
        assert full[category].keys() == reduced[category].keys()
        for name, value in full[category].items():
            other = reduced[category][name]
            if value is None:
                assert other is None
            else:
                assert other is not None and torch.isfinite(value).all(), (category, name)
                assert torch.isfinite(other).all() and torch.equal(value, other), (category, name)
    assert full["python_rng"] == reduced["python_rng"]
    full_numpy, reduced_numpy = full["numpy_rng"], reduced["numpy_rng"]
    assert full_numpy[0] == reduced_numpy[0]
    assert np.array_equal(full_numpy[1], reduced_numpy[1])
    assert full_numpy[2:] == reduced_numpy[2:]
    assert torch.equal(full["cpu_rng"], reduced["cpu_rng"])
    assert len(full["cuda_rng"]) == len(reduced["cuda_rng"]) > 0
    assert all(torch.equal(left, right) for left, right in zip(full["cuda_rng"], reduced["cuda_rng"]))
