"""Host regressions for large numbers in saved vision quality evidence."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import runner


@pytest.mark.parametrize("field", ["validation_accuracy", "validation_cross_entropy"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_saved_vision_huge_integer_has_controlled_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, sign: int,
) -> None:
    """Keep huge integer loss exact and reject accuracy outside its domain."""

    config = SimpleNamespace(
        use_case=SimpleNamespace(protocol_id="fashion_linear"),
        training=SimpleNamespace(epochs=3, max_steps=1),
        data=SimpleNamespace(batch_size=3, subset=SimpleNamespace(train_examples=5)),
    )
    monkeypatch.setattr(runner, "load_ordinary_status", lambda root: SimpleNamespace(
        state="completed", completed_global_step=0))
    row = {"completed_global_step": 1, "validation_accuracy": 0.5, "validation_cross_entropy": 0.5}
    row[field] = sign * 10**400
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("", encoding="utf-8")
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"final_quality": row, "checks": {"quality": {
        "state": "ok", "errors": []}}}), encoding="utf-8")
    before = metrics.read_bytes(), summary.read_bytes()
    if field == "validation_accuracy":
        with pytest.raises(runner.ExistingResultError):
            runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    else:
        runner._validate_vision_snapshot_index(tmp_path, config=config, resolved_digest="digest")
    assert (metrics.read_bytes(), summary.read_bytes()) == before
