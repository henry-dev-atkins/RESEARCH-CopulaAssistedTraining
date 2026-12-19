"""Host controls for historical selection publication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from experiments.measurements import UnifiedMeasurements
from tests.experiments.test_partial_flop_transaction_publication import _transaction


def test_competing_flop_owner_never_accepts_provisional_row(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Keep the confirmed step bytes when terminal FLOP ownership conflicts."""

    original = UnifiedMeasurements.finalize
    reached: list[bytes] = []

    def conflicting_finalize(self: UnifiedMeasurements, *, terminal_metadata: Any, terminal_metrics: Any) -> Any:
        """Inject a second owner through the actual finalisation input."""

        path = self.result_dir / "steps.jsonl"
        before = path.read_bytes()
        reached.append(before)
        metrics = dict(terminal_metrics or {})
        metrics["_calculated_flop_rows"] = [{"global_step": 0}]
        with pytest.raises(RuntimeError, match="calculated FLOP rows have multiple owners"):
            original(self, terminal_metadata=terminal_metadata, terminal_metrics=metrics)
        assert path.read_bytes() == before
        raise RuntimeError("observed terminal FLOP ownership conflict")

    monkeypatch.setattr(UnifiedMeasurements, "finalize", conflicting_finalize)
    with pytest.raises(RuntimeError, match="observed terminal FLOP ownership conflict"):
        _transaction(tmp_path / "conflict", "deferred", "complete")
    assert len(reached) == 1
