"""Per-case Nsight Compute arithmetic checks."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping

from experiments.outputs import write_json_atomic


class NCUPostprocessError(RuntimeError):
    """Raised when arithmetic evidence is incomplete or invalid."""


class NCUCounterUnavailableError(NCUPostprocessError):
    """Raised when arithmetic counter coverage cannot be established."""


_FORBIDDEN = ("cache", "l2", "dram", "memory", "launch", "time", "duration", "cycle")


def update_case_summary_from_ncu(output_root: Path, *, arithmetic_counters: Iterable[str], counter_weights: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Read one CSV export, calculate arithmetic work, and update its summary."""
    summary_path = output_root / "case_summary.json"
    raw_path = output_root / "profiler" / "ncu" / "raw_export.csv"
    if not summary_path.is_file() or not raw_path.is_file():
        raise NCUPostprocessError("case summary or arithmetic export is missing")
    try:
        summary = json.loads(
            summary_path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise NCUPostprocessError("case summary must contain strict JSON") from exc
    if not isinstance(summary, dict):
        raise NCUPostprocessError("case summary must be an object")
    counters = tuple(arithmetic_counters)
    weights = dict(counter_weights or {name: 1 for name in counters})
    if (any(type(name) is not str or not name for name in counters)
            or len(set(counters)) != len(counters)):
        raise NCUPostprocessError("arithmetic counter names must be unique non-empty strings")
    if set(weights) != set(counters):
        raise NCUPostprocessError("counter weights must match arithmetic counters exactly")
    if any(type(value) is not int or isinstance(value, bool) or value < 0 for value in weights.values()):
        raise NCUPostprocessError("counter weights must be nonnegative integers")
    observed = _sum_arithmetic_counters(raw_path, counters, weights)
    calculated = summary.get("calculated_flops_repeated")
    if type(calculated) is not int or calculated < 0:
        raise NCUPostprocessError("calculated arithmetic must be a nonnegative integer")
    tolerance = summary.get("tolerance_class")
    if type(tolerance) is not str or tolerance not in {"custom", "vendor", "solver"}:
        raise NCUPostprocessError("tolerance class is missing or unsupported")
    difference = abs(observed - calculated)
    ratio = None if calculated == 0 else observed / calculated
    if tolerance == "solver" and calculated == 0:
        summary.update({"observed_arithmetic_repeated": observed, "absolute_difference": difference, "relative_difference": None, "observed_to_calculated_ratio": None, "counter_qualification": {"status": "unqualified", "reason": "solver_zero_tolerance_unspecified", "arithmetic_counters": list(counters), "weights": weights}, "case_pass_before_counter_qualification": summary.get("pass"), "pass": False})
        write_json_atomic(summary_path, summary)
        raise NCUPostprocessError("solver_zero_tolerance_unspecified")
    if tolerance == "custom":
        passed = difference <= 32 or 100 * difference <= 2 * calculated
    elif tolerance == "vendor":
        passed = difference <= 128 or 100 * difference <= 15 * calculated
    else:
        passed = 3 * calculated <= 4 * observed <= 5 * calculated
    summary.update({"observed_arithmetic_repeated": observed, "absolute_difference": difference, "relative_difference": None if calculated == 0 else difference / calculated, "observed_to_calculated_ratio": ratio, "counter_qualification": {"status": "passed" if passed else "failed", "arithmetic_counters": list(counters), "weights": weights}, "pass": bool(summary.get("pass") is True and passed)})
    write_json_atomic(summary_path, summary)
    return summary


def _sum_arithmetic_counters(path: Path, counters: tuple[str, ...], weights: Mapping[str, int]) -> int:
    """Sum only named arithmetic counters from wide or long CSV output."""
    if not counters:
        raise NCUPostprocessError("no arithmetic counters were supplied")
    if any(any(term in name.lower() for term in _FORBIDDEN) for name in counters):
        raise NCUPostprocessError("non-arithmetic counter requested")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        operation = next((name for name in ("Kernel Name", "Name", "Range Name") if name in fields), None)
        if operation is None:
            raise NCUCounterUnavailableError("counter_unavailable: operation identity is missing")
        if "Metric Name" in fields:
            raise NCUCounterUnavailableError("counter_unavailable: long-format launch coverage cannot be established")
        missing = [name for name in counters if name not in fields]
        if missing:
            raise NCUCounterUnavailableError(f"counter_unavailable: arithmetic counter is missing: {', '.join(missing)}")
        duplicates = [name for name in (operation, *counters) if fields.count(name) > 1]
        if duplicates:
            raise NCUCounterUnavailableError(f"counter_unavailable: duplicate required column: {', '.join(duplicates)}")
        total = 0
        row_count = 0
        for row in reader:
            row_count += 1
            if None in row:
                raise NCUCounterUnavailableError(f"counter_unavailable: extra unnamed fields in row {row_count}")
            if not (row.get(operation) or "").strip():
                raise NCUCounterUnavailableError(f"counter_unavailable: operation identity is missing in row {row_count}")
            for name in counters:
                value = row.get(name)
                if value is None or not value.strip():
                    raise NCUCounterUnavailableError(f"counter_unavailable: arithmetic counter {name} is missing in row {row_count}")
                total += _counter(value, name) * weights[name]
        if row_count == 0:
            raise NCUCounterUnavailableError("counter_unavailable: arithmetic counter observations are missing")
        return total


def _counter(value: Any, name: str) -> int:
    """Parse one integral counter value."""
    text = str(value).strip()
    if "," in text and re.fullmatch(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?", text) is None:
        raise NCUCounterUnavailableError(f"counter_unavailable: ambiguous grouping in counter {name}")
    try:
        parsed = Decimal(text.replace(",", ""))
    except InvalidOperation as exc:
        raise NCUPostprocessError(f"counter {name} is not numeric") from exc
    if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
        raise NCUPostprocessError(f"counter {name} must be a finite nonnegative integer")
    return int(parsed)


def write_ncu_artifact_hashes(root: Path) -> None:
    """Write hashes for profiler files."""
    rows = []
    for path in sorted(root.iterdir()):
        if path.name == "artifact_hashes.json" or not path.is_file():
            continue
        data = path.read_bytes()
        rows.append({"path": path.name, "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    write_json_atomic(root / "artifact_hashes.json", {"format_version": "cat_ncu_hashes_v1", "artifacts": rows})
