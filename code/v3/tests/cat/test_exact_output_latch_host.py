"""Host dispatch checks for CAT exact-output initialisation."""

from types import SimpleNamespace

import torch
import pytest

from cat.common import CATConfigurationError
from cat.step import CATStep


def test_exact_initialisation_dispatches_both_latches(monkeypatch) -> None:
    """Pass both original status tensors to the guard before the callback."""
    output = torch.tensor([3.0, 4.0])
    selector_status = torch.tensor(0, dtype=torch.int32)
    estimator_status = torch.tensor(0, dtype=torch.int32)
    active = torch.tensor([1, 0])
    count = torch.tensor(1)
    calls = []

    def initialise(values, selector, estimator):
        calls.append(("initialise", values, selector, estimator))

    def acquire(batch, prediction, loss, **kwargs):
        calls.append(("acquire", kwargs["exact_out"], kwargs["active_indices"], kwargs["active_count"]))

    monkeypatch.setattr(torch.ops.CAT, "prepare_exact_output_out", initialise, raising=False)
    step = SimpleNamespace(
        _geometry=SimpleNamespace(exact_values=output),
        _selector=SimpleNamespace(fatal_selector_status=selector_status),
        _estimator=SimpleNamespace(fatal_estimator_status=estimator_status),
        _exact_values_fn=acquire,
        _recorder=None,
    )
    CATStep._call_exact(step, None, None, None, active, count, 0)

    assert [call[0] for call in calls] == ["initialise", "acquire"]
    assert calls[0][1] is output
    assert calls[0][2] is selector_status
    assert calls[0][3] is estimator_status
    assert calls[1][1] is output
    assert calls[1][2] is active
    assert calls[1][3] is count


def test_exact_callback_must_return_none(monkeypatch) -> None:
    """Reject a callback that returns a value after the guarded initialisation."""
    monkeypatch.setattr(torch.ops.CAT, "prepare_exact_output_out", lambda *_: None, raising=False)
    step = SimpleNamespace(
        _geometry=SimpleNamespace(exact_values=torch.zeros(2)),
        _selector=SimpleNamespace(fatal_selector_status=torch.tensor(0, dtype=torch.int32)),
        _estimator=SimpleNamespace(fatal_estimator_status=torch.tensor(0, dtype=torch.int32)),
        _exact_values_fn=lambda *args, **kwargs: 1,
        _recorder=None,
    )
    with pytest.raises(CATConfigurationError, match="return None"):
        CATStep._call_exact(step, None, None, None, torch.arange(2), torch.tensor(2), 0)


def test_step_does_not_return_after_post_acquisition_marks_failure() -> None:
    """A failed CAT transaction raises before the caller can record completed work."""

    step = object.__new__(CATStep)
    step._recorder = None
    step._host_failed_step = -1
    step._next_submitted_step = 0
    step._prepare_batch = None
    step._geometry = SimpleNamespace(exact_values=torch.zeros(1))
    step._selector = SimpleNamespace(_last_diagnostics=None)
    step._last_selection = SimpleNamespace(diagnostics=SimpleNamespace())
    step._write_value = None
    step._select = lambda _global_step: (
        torch.zeros(1, dtype=torch.int64),
        torch.tensor(1),
        torch.zeros(0, dtype=torch.int64),
        torch.tensor(0),
    )
    step._begin_section = lambda *_args: None
    step._end_section = lambda *_args, **_kwargs: None
    step._move_batch = lambda batch, _device: batch
    step._call_model = lambda _batch, _active, _count, _step: torch.tensor(1.0)
    step._call_loss = lambda _prediction, _batch: torch.tensor(1.0)
    step._call_exact = lambda *_args: None

    def mark_failed(global_step: int, **_kwargs: object) -> None:
        step._host_failed_step = global_step

    step._post_acquisition = mark_failed
    step._end_step = lambda *_args, **_kwargs: None
    step._raise_if_device_failure = lambda global_step, **_kwargs: (_ for _ in ()).throw(
        RuntimeError(f"CAT device transaction failed at step {global_step}")
    )

    with pytest.raises(RuntimeError, match="CAT device transaction failed at step 0"):
        step.step(torch.tensor(0.0), global_step=0)
