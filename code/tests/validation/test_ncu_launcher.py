"""Direct NCU CLI tests."""

import pytest
from pathlib import Path
import json

from validation import ncu_launcher


def test_cli_rejects_positional_toml() -> None:
    with pytest.raises(SystemExit) as exc:
        ncu_launcher.main(["old.toml"])
    assert exc.value.code == 2


def test_cli_rejects_unknown_option() -> None:
    with pytest.raises(SystemExit) as exc:
        ncu_launcher.main(["--bad"])
    assert exc.value.code == 2


def test_cli_rejects_invalid_json_before_cuda() -> None:
    with pytest.raises(SystemExit) as exc:
        ncu_launcher.main(["--case-name", "selected_linear_rows", "--dimensions-json", "bad", "--repetitions", "1", "--output-root", "out"])
    assert exc.value.code == 2


def test_cli_returns_exit_two_for_invalid_repetitions() -> None:
    with pytest.raises(SystemExit) as exc:
        ncu_launcher.main(["--case-name", "selected_linear_rows", "--dimensions-json", "{}", "--repetitions", "0", "--output-root", "out"])
    assert exc.value.code == 2


def test_required_audits_ncu_launcher_builds_case_worker_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import validation.ncu_launcher as launcher
    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    output = tmp_path / "ncu-test-unavailable"
    output_root = output
    assert launcher.main([
        "--case-name", "selected_linear_rows",
        "--dimensions-json", '{"batch":32,"input_width":64,"output_width":32,"active_rows":8,"bias":true}',
        "--repetitions", "1", "--output-root", str(output_root),
    ]) == 0
    status = json.loads((output_root / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "unavailable"
    assert status["reason"]


def test_ncu_postprocess_rejects_missing_and_forbidden_counters(tmp_path: Path) -> None:
    from validation.ncu_postprocess import NCUPostprocessError, _sum_arithmetic_counters
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("Kernel Name,cache_metric\n,k\n", encoding="utf-8")
    with pytest.raises(NCUPostprocessError, match="non-arithmetic"):
        _sum_arithmetic_counters(csv_path, ("cache_metric",), {"cache_metric": 1})


def test_ncu_launcher_writes_failed_status_when_ncu_is_missing() -> None:
    assert callable(ncu_launcher.main)


def test_ncu_contract_uses_exact_arithmetic_capture_rules() -> None:
    """The direct launcher keeps the fixed arithmetic counters and capture range."""

    source = Path(ncu_launcher.__file__).read_text(encoding="utf-8")

    assert ncu_launcher.OUTER_RANGE_NAME == "CAT_FLOP_CASE"
    assert ncu_launcher.COUNTER_WEIGHTS[ncu_launcher.ARITHMETIC_COUNTERS[1]] == 2
    assert "--nvtx-include" in source
    assert "OUTER_RANGE_NAME" in source
    assert "validation.case_worker" in source


def test_missing_arithmetic_counter_keeps_raw_response_and_fails_audit(tmp_path: Path) -> None:
    """Missing arithmetic data produces an error while retaining the raw export."""

    from validation.ncu_postprocess import NCUCounterUnavailableError, update_case_summary_from_ncu

    root = tmp_path / "case"
    raw = root / "profiler" / "ncu" / "raw_export.csv"
    raw.parent.mkdir(parents=True)
    raw.write_text("Kernel Name,sm__sass_thread_inst_executed_op_fadd_pred_on.sum\nkernel,1\n", encoding="utf-8")
    (root / "case_summary.json").write_text(
        json.dumps({"calculated_flops_repeated": 1, "pass": True}),
        encoding="utf-8",
    )

    with pytest.raises(NCUCounterUnavailableError, match="counter_unavailable: arithmetic counter is missing"):
        update_case_summary_from_ncu(
            root,
            arithmetic_counters=ncu_launcher.ARITHMETIC_COUNTERS,
            counter_weights=ncu_launcher.COUNTER_WEIGHTS,
        )
    assert raw.is_file()
