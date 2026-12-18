"""In-process checks for training exception identity and cleanup evidence."""

from types import SimpleNamespace
from typing import Any

import pytest

from experiments import training


class Recorder:
    """Record calls and inject errors at selected recorder boundaries."""

    def __init__(self, calls: list[str], errors: dict[str, BaseException] | None = None) -> None:
        self.calls = calls
        self.errors = errors or {}

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if name in self.errors:
            raise self.errors[name]

    def begin_step(self, step: int) -> None:
        self._call("begin_step")

    def begin_section(self, section: str, step: int) -> None:
        self._call("begin_section")

    def end_section(self, section: str, step: int, *, outcome: str) -> None:
        self._call(f"end_section:{outcome}")

    def end_step(self, step: int, *, outcome: str) -> None:
        self._call(f"end_step:{outcome}")

    def record_completed_work(self, *, step: int, examples: int, tokens: int) -> None:
        self._call(f"work:{examples}:{tokens}")

    def record_calculated_step_flops(self, **kwargs: Any) -> None:
        self._call("flops")

    def record_language_activity(self, *args: Any, **kwargs: Any) -> None:
        self._call("language")


def _tokens(monkeypatch: pytest.MonkeyPatch, calls: list[str], clear_error: BaseException | None = None) -> None:
    """Replace both token boundaries with finite in-memory functions."""

    def set_token(step: int, section: str) -> None:
        calls.append("set")

    def clear_token() -> None:
        calls.append("clear")
        if clear_error is not None:
            raise clear_error

    monkeypatch.setattr(training, "set_verification_section_token", set_token)
    monkeypatch.setattr(training, "clear_verification_section_token", clear_token)


def _body(calls: list[str], error: BaseException | None = None) -> Any:
    """Return a body that records execution and optionally raises the supplied error."""

    def run(*args: Any) -> str:
        calls.append("body")
        if error is not None:
            raise error
        return "value"
    return run


def _resolved(body: Any) -> SimpleNamespace:
    """Supply every operation resolved by the actual transaction."""

    return SimpleNamespace(data_to_device=body, select_active=body, forward=body,
                           loss=body, exact_values=body, prepare_exact_values=body,
                           estimate_dormant=body, optimizer_state=body,
                           apply_update=body, observe_active=body, runtime=None)


def _transaction(recorder: Recorder, body: Any) -> Any:
    """Execute the production transaction with an in-memory workload."""

    workload = SimpleNamespace(completed_work_counts=lambda batch: (1, 0))
    return training._run_step_transaction(workload=workload, batch="batch", step=0,
                                          recorder=recorder, resolved_step=_resolved(body))


def _notes(error: BaseException, *messages: str) -> None:
    """Require each cleanup error and its type in the primary exception notes."""

    notes = getattr(error, "__notes__", [])
    for message in messages:
        assert any("RuntimeError" in note and message in note for note in notes)


def _origin(error: BaseException, name: str) -> None:
    """Require the original raising function to remain in the traceback."""

    trace = error.__traceback__
    names = []
    while trace is not None:
        names.append(trace.tb_frame.f_code.co_name)
        trace = trace.tb_next
    assert name in names


@pytest.mark.parametrize("clear_fails", [False, True])
def test_section_begin_failure_clears_token_and_preserves_error(monkeypatch: pytest.MonkeyPatch, clear_fails: bool) -> None:
    """Failed section opening clears the token without attempting a section close."""

    calls: list[str] = []
    primary = RuntimeError("begin failure")
    clear = RuntimeError("clear failure") if clear_fails else None
    _tokens(monkeypatch, calls, clear)
    recorder = Recorder(calls, {"begin_section": primary})
    with pytest.raises(RuntimeError) as caught:
        training._run_section(recorder, "data_to_device", 0, _body(calls))
    assert caught.value is primary
    _origin(primary, "_call")
    assert calls == ["set", "begin_section", "clear"]
    if clear_fails:
        _notes(primary, "clear failure")
    else:
        assert not getattr(primary, "__notes__", [])


def test_transaction_begin_section_failure_preserves_cleanup_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Begin, token-clear and step-close failures retain their order and identity."""

    calls: list[str] = []
    primary = RuntimeError("begin failure")
    _tokens(monkeypatch, calls, RuntimeError("clear failure"))
    recorder = Recorder(calls, {"begin_section": primary, "end_step:failed": RuntimeError("step failure")})
    with pytest.raises(RuntimeError) as caught:
        _transaction(recorder, _body(calls))
    assert caught.value is primary
    _origin(primary, "_call")
    _notes(primary, "clear failure", "step failure")
    assert calls == ["begin_step", "set", "begin_section", "clear", "end_step:failed"]


def test_section_preserves_body_error_when_failed_close_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed close does not replace the body failure."""

    calls: list[str] = []
    primary = RuntimeError("body failure")
    _tokens(monkeypatch, calls)
    recorder = Recorder(calls, {"end_section:failed": RuntimeError("close failure")})
    with pytest.raises(RuntimeError) as caught:
        training._run_section(recorder, "data_to_device", 0, _body(calls, primary))
    assert caught.value is primary
    _origin(primary, "run")
    _notes(primary, "close failure")
    assert calls == ["set", "begin_section", "body", "end_section:failed", "clear"]


def test_section_preserves_body_error_when_token_clear_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed token clear does not replace the body failure."""

    calls: list[str] = []
    primary = RuntimeError("body failure")
    _tokens(monkeypatch, calls, RuntimeError("clear failure"))
    with pytest.raises(RuntimeError) as caught:
        training._run_section(Recorder(calls), "data_to_device", 0, _body(calls, primary))
    assert caught.value is primary
    _origin(primary, "run")
    _notes(primary, "clear failure")
    assert calls == ["set", "begin_section", "body", "end_section:failed", "clear"]


def test_section_preserves_all_three_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both failed cleanup calls remain visible on the body exception."""

    calls: list[str] = []
    primary = RuntimeError("body failure")
    _tokens(monkeypatch, calls, RuntimeError("clear failure"))
    recorder = Recorder(calls, {"end_section:failed": RuntimeError("close failure")})
    with pytest.raises(RuntimeError) as caught:
        training._run_section(recorder, "data_to_device", 0, _body(calls, primary))
    assert caught.value is primary
    _origin(primary, "run")
    _notes(primary, "close failure", "clear failure")
    assert calls == ["set", "begin_section", "body", "end_section:failed", "clear"]


@pytest.mark.parametrize("primary", [RuntimeError("body failure"), KeyboardInterrupt("body interrupt")])
def test_step_preserves_original_when_failed_step_close_raises(monkeypatch: pytest.MonkeyPatch, primary: BaseException) -> None:
    """Step cleanup preserves ordinary errors and interrupts."""

    calls: list[str] = []
    _tokens(monkeypatch, calls)
    recorder = Recorder(calls, {"end_step:failed": RuntimeError("step failure")})
    with pytest.raises(type(primary)) as caught:
        _transaction(recorder, _body(calls, primary))
    assert caught.value is primary
    _origin(primary, "run")
    _notes(primary, "step failure")
    assert calls == ["begin_step", "set", "begin_section", "body", "end_section:failed", "clear", "end_step:failed"]


def test_transaction_retains_section_and_step_cleanup_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """All nested cleanup failures remain attached to the original exception."""

    calls: list[str] = []
    primary = RuntimeError("body failure")
    _tokens(monkeypatch, calls, RuntimeError("clear failure"))
    recorder = Recorder(calls, {"end_section:failed": RuntimeError("close failure"),
                                "end_step:failed": RuntimeError("step failure")})
    with pytest.raises(RuntimeError) as caught:
        _transaction(recorder, _body(calls, primary))
    assert caught.value is primary
    _origin(primary, "run")
    _notes(primary, "close failure", "clear failure", "step failure")
    assert calls == ["begin_step", "set", "begin_section", "body", "end_section:failed", "clear", "end_step:failed"]


@pytest.mark.parametrize("close_fails", [True, False])
def test_success_close_error_survives_token_clear_error(monkeypatch: pytest.MonkeyPatch, close_fails: bool) -> None:
    """The first error after a successful body remains primary."""

    calls: list[str] = []
    close = RuntimeError("close failure")
    clear = RuntimeError("clear failure")
    _tokens(monkeypatch, calls, clear)
    recorder = Recorder(calls, {"end_section:completed": close} if close_fails else {})
    with pytest.raises(RuntimeError) as caught:
        training._run_section(recorder, "data_to_device", 0, _body(calls))
    assert caught.value is (close if close_fails else clear)
    _origin(caught.value, "_call" if close_fails else "clear_token")
    if close_fails:
        _notes(close, "clear failure")
    assert calls == ["set", "begin_section", "body", "end_section:completed", "clear"]


def test_successful_section_and_transaction_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Successful section and full transaction retain their result and call order."""

    calls: list[str] = []
    _tokens(monkeypatch, calls)
    recorder = Recorder(calls)
    assert training._run_section(recorder, "data_to_device", 0, _body(calls)) == "value"
    assert calls == ["set", "begin_section", "body", "end_section:completed", "clear"]
    calls.clear()
    result = _transaction(recorder, _body(calls))
    assert result == {"prediction": "value", "loss": "value", "selection": "value",
                      "exact_active": "value", "estimate": "value"}
    assert calls == ["begin_step", *(["set", "begin_section", "body", "end_section:completed", "clear"] * 9),
                     "set", "begin_section", "body", "flops", "language", "end_section:completed", "clear",
                     "end_step:completed", "work:1:0"]


class UnprintableCleanupError(RuntimeError):
    """Reject formatting so cleanup reporting cannot rely on exception strings."""

    def __str__(self) -> str:
        raise RuntimeError("cleanup formatting failed")


class NoteOverrideError(RuntimeError):
    """Reject the overridable note method on the original exception."""

    def add_note(self, note: str) -> None:
        raise RuntimeError("overridden add_note called")


@pytest.mark.parametrize("begin_failure", [True, False])
def test_unprintable_cleanup_keeps_primary_and_attempts_all_cleanup(
        monkeypatch: pytest.MonkeyPatch, begin_failure: bool
        ) -> None:
    """Unprintable cleanup errors cannot stop token or step cleanup."""

    calls: list[str] = []
    primary = RuntimeError("primary failure")
    _tokens(monkeypatch, calls, UnprintableCleanupError("token"))
    errors: dict[str, BaseException] = {
        "end_step:failed": UnprintableCleanupError("step"),
    }
    if begin_failure:
        errors["begin_section"] = primary
    else:
        errors["end_section:failed"] = UnprintableCleanupError("section")
    with pytest.raises(RuntimeError) as caught:
        _transaction(Recorder(calls, errors), _body(calls, primary))
    assert caught.value is primary
    assert calls == (["begin_step", "set", "begin_section", "clear", "end_step:failed"]
                     if begin_failure else
                     ["begin_step", "set", "begin_section", "body", "end_section:failed", "clear", "end_step:failed"])
    notes = BaseException.__getattribute__(primary, "__notes__")
    expected = ("token clear", "failed step close") if begin_failure else (
        "failed section close", "token clear", "failed step close")
    assert all(any(operation in note and "UnprintableCleanupError" in note for note in notes)
               for operation in expected)


def test_overridden_add_note_cannot_mask_primary_or_stop_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """The original exception's overridden add_note is never needed for cleanup."""

    calls: list[str] = []
    primary = NoteOverrideError("body failure")
    _tokens(monkeypatch, calls, RuntimeError("clear failure"))
    recorder = Recorder(calls, {"end_section:failed": RuntimeError("close failure"),
                                "end_step:failed": RuntimeError("step failure")})
    with pytest.raises(NoteOverrideError) as caught:
        _transaction(recorder, _body(calls, primary))
    assert caught.value is primary
    assert calls == ["begin_step", "set", "begin_section", "body", "end_section:failed", "clear", "end_step:failed"]
    notes = BaseException.__getattribute__(primary, "__notes__")
    assert all(any(message in note for note in notes)
               for message in ("close failure", "clear failure", "step failure"))


@pytest.mark.parametrize("malformed_notes", [None, "existing note", ("existing note",)],
                         ids=["none", "string", "tuple"])
def test_malformed_notes_keep_primary_and_cleanup_evidence(
        monkeypatch: pytest.MonkeyPatch, malformed_notes: object
        ) -> None:
    """Malformed notes do not hide cleanup failures or interrupt later cleanup."""

    calls: list[str] = []
    primary = RuntimeError("body failure")
    primary.__notes__ = malformed_notes
    _tokens(monkeypatch, calls, RuntimeError("clear failure"))
    recorder = Recorder(calls, {"end_section:failed": RuntimeError("close failure"),
                                "end_step:failed": RuntimeError("step failure")})
    with pytest.raises(RuntimeError) as caught:
        _transaction(recorder, _body(calls, primary))
    assert caught.value is primary
    _origin(primary, "run")
    assert calls == ["begin_step", "set", "begin_section", "body", "end_section:failed", "clear", "end_step:failed"]
    _notes(primary, "close failure", "clear failure", "step failure")
