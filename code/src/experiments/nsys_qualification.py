"""Ops-only Nsight Systems qualification parsing and evidence writing."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .outputs import sha256_file, write_atomic, write_json_atomic
from cat.recording import CANONICAL_SECTION_IDS

OUTER_RANGE_NAME = "CAT_ROUTE_VALIDATION"
SUMMARY_FORMAT_VERSION = "cat_nsys_qualification_summary_v1"
ARTIFACT_HASH_FORMAT_VERSION = "cat_nsys_qualification_artifact_hashes_v1"

_SECTION_PREFIX = "CAT/SECTION/"
_STEP_PATTERN = re.compile(r"^CAT/STEP/(?P<step>[0-9]+)$")
_SYNC_API_NAMES = frozenset(
    {
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
        "cudaEventSynchronize",
        "cuCtxSynchronize",
        "cuStreamSynchronize",
        "cuEventSynchronize",
    }
)
_DEVICE_SELECTION_API_NAMES = frozenset(
    {
        "cudaSetDevice",
        "cudaSetDeviceFlags",
        "cuCtxSetCurrent",
        "cuDevicePrimaryCtxRetain",
    }
)
_ALLOWED_H2D_SECTIONS = frozenset({"data_to_device", "exact_values"})


class NSYSQualificationError(RuntimeError):
    """Raised when an NSYS export is malformed or violates the closed policy."""


def _checked_step(step: int) -> int:
    """Require an exact non-negative integer trace step."""

    if type(step) is not int or step < 0:
        raise NSYSQualificationError("NSYS trace step must be a non-negative integer")
    return step




class NSYSQualificationRecorder:
    """Emit only NVTX/structural trace evidence for the ops-only NSYS workflow."""

    def __init__(self, result_dir: str | Path) -> None:
        """Create one route-validation recorder."""

        self.result_dir = Path(result_dir)
        self.section_trace: list[dict[str, Any]] = []
        self._active_step: int | None = None
        self._section_ordinal = 0
        self._active_section: str | None = None

    @staticmethod
    def _push_range(name: str) -> None:
        """Open one NVTX range for the structural profiler."""

        import torch

        torch.cuda.nvtx.range_push(name)

    @staticmethod
    def _pop_range() -> None:
        """Close one NVTX range for the structural profiler."""

        import torch

        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()

    def begin_trajectory(self) -> None:
        """Open the bounded route-validation range."""

        self._push_range(OUTER_RANGE_NAME)

    def end_trajectory(self, *, outcome: str) -> None:
        """Close the bounded route-validation range."""

        self._pop_range()
        if outcome != "completed":
            raise NSYSQualificationError("NSYS route validation worker failed")

    def begin_step(self, step: int) -> None:
        """Open one bounded step."""

        self._active_step = _checked_step(step)
        self._section_ordinal = 0
        self._push_range(f"CAT/STEP/{self._active_step}")

    def end_step(self, step: int, *, outcome: str) -> None:
        """Close one bounded step."""

        if outcome != "completed" or self._active_step != _checked_step(step):
            raise NSYSQualificationError("NSYS route validation step failed")
        self._pop_range()
        self._active_step = None

    def begin_section(self, section: str, step: int) -> None:
        """Open one canonical section."""

        if self._active_step != _checked_step(step):
            raise NSYSQualificationError("NSYS route validation section outside step")
        expected = CANONICAL_SECTION_IDS[self._section_ordinal]
        if section != expected:
            raise NSYSQualificationError("NSYS route validation section order mismatch")
        self._push_range(f"{_SECTION_PREFIX}{section}")
        self._active_section = section

    def end_section(self, section: str, step: int, *, outcome: str) -> None:
        """Record one completed canonical section."""

        if outcome != "completed":
            raise NSYSQualificationError("NSYS route validation section failed")
        if self._active_section != section:
            raise NSYSQualificationError("NSYS route validation section close mismatch")
        self._pop_range()
        self._active_section = None
        self.section_trace.append(
            {
                "section_trace_row_id": len(self.section_trace),
                "global_step": _checked_step(step),
                "section_ordinal": self._section_ordinal,
                "section_id": section,
                "section_outcome": outcome,
            }
        )
        self._section_ordinal += 1

    def record_completed_work(self, *, step: int, examples: int = 0, tokens: int = 0) -> None:
        """Accept ordinary training work counts without writing a product."""

        return None

    def write_value(self, name: str, value: Any) -> None:
        """Discard ordinary scalar metrics during structural qualification."""

        del name, value

    def record_calculated_step_flops(self, **kwargs: Any) -> None:
        """Discard ordinary FLOP rows during structural qualification."""

        del kwargs

    def record_language_activity(self, *args: Any, **kwargs: Any) -> None:
        """Discard workload activity during structural qualification."""

        del args, kwargs

    def record_completed_cat_step(self, **kwargs: Any) -> None:
        """Discard CAT result rows during structural qualification."""

        del kwargs

    def abort_active_ranges(self) -> None:
        """Close no-op structural ranges after a worker failure."""

        if self._active_section is not None:
            self._pop_range()
            self._active_section = None
        if self._active_step is not None:
            self._pop_range()
        self._active_step = None

    def snapshot_boundary(self) -> float:
        """Return a structural boundary timestamp without recording metrics."""

        return 0.0

    def finalize_trace(self) -> Path:
        """Write the bounded route-validation section trace."""

        path = self.result_dir / "section_trace.jsonl"
        payload = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            for row in self.section_trace
        ).encode("utf-8")
        write_atomic(path, payload)
        return path

    def finalize(
        self,
        *,
        terminal_metadata: Any | None = None,
        terminal_metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the finalize result for the supplied inputs."""
        if terminal_metadata is not None:
            raise NSYSQualificationError(
                "NSYS qualification cannot finalize a canonical scientific result"
            )
        del terminal_metrics
        trace_path = self.finalize_trace()
        summary = {
            "format_version": "cat_nsys_worker_trace_v1",
            "completed_section_rows": len(self.section_trace),
            "section_trace": trace_path.name,
        }
        write_json_atomic(self.result_dir / "qualification_trace_summary.json", summary)
        return summary

@dataclass(frozen=True, slots=True)
class _Range:
    """Represent Range state and behaviour."""
    text: str
    start: int
    end: int
    global_tid: int | None

    def contains(self, start: int, end: int) -> bool:
        """Return the contains result for the supplied inputs."""
        return self.start <= start and end <= self.end


@dataclass(frozen=True, slots=True)
class _CUDAActivity:
    """Represent CUDAActivity state and behaviour."""
    kind: str
    start: int
    end: int
    device_id: int | None
    name: str | None
    bytes: int | None
    copy_kind: str | None


@dataclass(frozen=True, slots=True)
class _RuntimeCall:
    """Represent RuntimeCall state and behaviour."""
    start: int
    end: int
    name: str
    global_tid: int | None


def summarize_nsys_sqlite(
    sqlite_path: str | Path,
    *,
    section_trace_path: str | Path | None = None,
    expectations_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse one exported NSYS SQLite database into structural qualification facts."""

    source = Path(sqlite_path)
    if not source.is_file():
        raise NSYSQualificationError(f"NSYS SQLite export is missing: {source}")
    expected_trace = _load_expected_section_trace(section_trace_path)
    expectations = _load_expectations(expectations_path)

    connection = sqlite3.connect(source)
    connection.row_factory = sqlite3.Row
    try:
        tables = _table_names(connection)
        strings = _load_string_ids(connection, tables)
        ranges = _load_nvtx_ranges(connection, tables, strings)
        activities = _load_cuda_activities(connection, tables, strings)
        runtime_calls = _load_runtime_calls(connection, tables, strings)
    finally:
        connection.close()

    outer_ranges = tuple(row for row in ranges if row.text == OUTER_RANGE_NAME)
    step_ranges = tuple(row for row in ranges if _STEP_PATTERN.fullmatch(row.text))
    section_ranges = tuple(row for row in ranges if row.text.startswith(_SECTION_PREFIX))

    reasons: list[str] = []
    if len(outer_ranges) != 1:
        reasons.append(f"outer_range_count:{len(outer_ranges)}")
        outer = None
    else:
        outer = outer_ranges[0]

    parsed_sections: list[dict[str, Any]] = []
    invalid_section_names: list[str] = []
    unbound_sections: list[str] = []
    for section_range in section_ranges:
        section_id = section_range.text.removeprefix(_SECTION_PREFIX)
        if section_id not in CANONICAL_SECTION_IDS:
            invalid_section_names.append(section_id)
            continue
        containing_steps = [
            step_range
            for step_range in step_ranges
            if _same_thread_or_unknown(step_range, section_range)
            and step_range.contains(section_range.start, section_range.end)
        ]
        if not containing_steps:
            unbound_sections.append(section_range.text)
            continue
        step_range = min(containing_steps, key=lambda row: row.end - row.start)
        match = _STEP_PATTERN.fullmatch(step_range.text)
        assert match is not None
        parsed_sections.append(
            {
                "step": int(match.group("step")),
                "section_id": section_id,
                "start": section_range.start,
                "end": section_range.end,
                "global_tid": section_range.global_tid,
            }
        )

    if invalid_section_names:
        reasons.append("unknown_canonical_section_range")
    if unbound_sections:
        reasons.append("section_range_without_step")

    parsed_sections.sort(key=lambda row: (int(row["step"]), int(row["start"]), int(row["end"])))
    section_order_failures: list[dict[str, Any]] = []
    by_step: dict[int, list[dict[str, Any]]] = {}
    for row in parsed_sections:
        by_step.setdefault(int(row["step"]), []).append(row)
    for step, rows in sorted(by_step.items()):
        observed = tuple(str(row["section_id"]) for row in rows)
        if observed != CANONICAL_SECTION_IDS:
            section_order_failures.append(
                {
                    "step": step,
                    "observed": observed,
                    "expected": CANONICAL_SECTION_IDS,
                }
            )
    if section_order_failures:
        reasons.append("canonical_section_sequence_mismatch")

    expected_trace_mismatch: list[dict[str, Any]] = []
    if expected_trace:
        expected_by_step: dict[int, tuple[str, ...]] = {}
        for row in expected_trace:
            expected_by_step.setdefault(int(row["global_step"]), tuple())
            expected_by_step[int(row["global_step"])] += (str(row["section_id"]),)
        observed_by_step = {
            step: tuple(str(row["section_id"]) for row in rows)
            for step, rows in sorted(by_step.items())
        }
        for step in sorted(set(expected_by_step) | set(observed_by_step)):
            if expected_by_step.get(step) != observed_by_step.get(step):
                expected_trace_mismatch.append(
                    {
                        "step": step,
                        "worker_trace": expected_by_step.get(step, ()),
                        "nsys_trace": observed_by_step.get(step, ()),
                    }
                )
        if expected_trace_mismatch:
            reasons.append("worker_and_nsys_section_trace_mismatch")

    activity_rows: list[dict[str, Any]] = []
    unassigned_cuda_activities: list[dict[str, Any]] = []
    device_ids: set[int] = set()
    h2d_rows: list[dict[str, Any]] = []
    d2h_rows: list[dict[str, Any]] = []
    d2d_rows: list[dict[str, Any]] = []
    unknown_transfer_rows: list[dict[str, Any]] = []
    rejected_transfer_rows: list[dict[str, Any]] = []
    for activity in activities:
        if outer is not None and not outer.contains(activity.start, activity.end):
            continue
        assigned = _containing_section(activity.start, activity.end, parsed_sections)
        transfer_class = _transfer_class(activity.copy_kind) if activity.kind == "memcpy" else None
        row = {
            "kind": activity.kind,
            "name": activity.name,
            "start": activity.start,
            "end": activity.end,
            "device_id": activity.device_id,
            "bytes": activity.bytes,
            "copy_kind": activity.copy_kind,
            "transfer_class": transfer_class,
            "step": None if assigned is None else assigned["step"],
            "section_id": None if assigned is None else assigned["section_id"],
        }
        activity_rows.append(row)
        if activity.device_id is not None:
            device_ids.add(activity.device_id)
        if (activity.kind in {"kernel", "memcpy", "memset"} and assigned is None
                and transfer_class != "telemetry"):
            unassigned_cuda_activities.append(row)
        if activity.kind == "memcpy" and transfer_class == "h2d":
            h2d_rows.append(row)
            if row["section_id"] not in _ALLOWED_H2D_SECTIONS:
                rejected_transfer_rows.append(row)
        elif activity.kind == "memcpy" and transfer_class == "d2h":
            d2h_rows.append(row)
            rejected_transfer_rows.append(row)
        elif activity.kind == "memcpy" and transfer_class == "d2d":
            d2d_rows.append(row)
            rejected_transfer_rows.append(row)
        elif activity.kind == "memcpy" and transfer_class == "telemetry":
            pass
        elif activity.kind == "memcpy":
            unknown_transfer_rows.append(row)
            rejected_transfer_rows.append(row)

    if unassigned_cuda_activities:
        reasons.append("cuda_activity_outside_canonical_section")
    if not activity_rows:
        reasons.append("no_cuda_activity_observed")
    if len(device_ids) > 1:
        reasons.append("multiple_cuda_devices_observed")
    expected_device_id = expectations.get("device_id")
    if expected_device_id is not None and device_ids != {int(expected_device_id)}:
        reasons.append("cuda_device_does_not_match_worker_expectation")

    h2d_unreconciled = [
        row
        for row in h2d_rows
        if row["section_id"] not in _ALLOWED_H2D_SECTIONS
    ]
    if h2d_unreconciled:
        reasons.append("h2d_site_not_reconciled")
    if d2h_rows:
        reasons.append("undeclared_d2h_transfer")
    if d2d_rows:
        reasons.append("undeclared_d2d_transfer")
    if unknown_transfer_rows:
        reasons.append("unknown_or_unclassified_transfer")

    synchronization_rows: list[dict[str, Any]] = []
    forbidden_per_step_sync: list[dict[str, Any]] = []
    device_selection_rows: list[dict[str, Any]] = []
    allocation_rows: list[dict[str, Any]] = []
    free_rows: list[dict[str, Any]] = []
    for call in runtime_calls:
        if outer is not None and not outer.contains(call.start, call.end):
            continue
        assigned = _containing_section(call.start, call.end, parsed_sections)
        runtime_class = _allocator_or_free_class(call.name)
        row = {
            "name": call.name,
            "start": call.start,
            "end": call.end,
            "global_tid": call.global_tid,
            "runtime_class": runtime_class,
            "step": None if assigned is None else assigned["step"],
            "section_id": None if assigned is None else assigned["section_id"],
        }
        if call.name in _SYNC_API_NAMES:
            synchronization_rows.append(row)
            if assigned is not None:
                forbidden_per_step_sync.append(row)
        if call.name in _DEVICE_SELECTION_API_NAMES:
            device_selection_rows.append(row)
        if runtime_class == "allocation":
            allocation_rows.append(row)
        elif runtime_class == "free":
            free_rows.append(row)
    if forbidden_per_step_sync:
        reasons.append("undeclared_per_step_synchronization")
    if len(device_selection_rows) > 1:
        reasons.append("device_reselection_or_extra_selection")
    if allocation_rows:
        reasons.append("undeclared_allocation_call")
    if free_rows:
        reasons.append("undeclared_free_call")
    if allocation_rows or free_rows:
        reasons.append("undeclared_allocator_or_free_call")

    counts_by_section = {
        section_id: sum(1 for row in parsed_sections if row["section_id"] == section_id)
        for section_id in CANONICAL_SECTION_IDS
    }
    cuda_by_section = {
        section_id: sum(1 for row in activity_rows if row["section_id"] == section_id)
        for section_id in CANONICAL_SECTION_IDS
    }
    h2d_by_section = {
        section_id: sum(1 for row in h2d_rows if row["section_id"] == section_id)
        for section_id in CANONICAL_SECTION_IDS
    }
    expected_cuda_sections = tuple(str(item) for item in expectations.get("expected_cuda_sections", ()))
    invalid_expected_sections = tuple(
        section for section in expected_cuda_sections if section not in CANONICAL_SECTION_IDS
    )
    if invalid_expected_sections:
        reasons.append("worker_expectations_name_unknown_section")
    missing_expected_cuda_sections = tuple(
        section for section in expected_cuda_sections if cuda_by_section.get(section, 0) == 0
    )
    # Missing CUDA activity is evidence of missing activity only.  A CPU
    # fallback count requires an observed CPU execution row, which this
    # structural export does not infer from absent CUDA rows.
    cpu_fallback_event_count = 0

    unique_reasons = tuple(dict.fromkeys(reasons))
    summary: dict[str, Any] = {
        "format_version": SUMMARY_FORMAT_VERSION,
        "source_sqlite": source.name,
        "source_sqlite_sha256": sha256_file(source),
        "outer_range_name": OUTER_RANGE_NAME,
        "outer_range_count": len(outer_ranges),
        "outer_range_exactly_once": len(outer_ranges) == 1,
        "step_range_count": len(step_ranges),
        "parsed_step_count": len(by_step),
        "canonical_section_ids": CANONICAL_SECTION_IDS,
        "canonical_section_range_count": len(parsed_sections),
        "canonical_section_counts": counts_by_section,
        "canonical_sections_parseable": not invalid_section_names and not unbound_sections,
        "canonical_section_sequences_complete": not section_order_failures and bool(by_step),
        "section_sequence_failures": section_order_failures,
        "worker_section_trace_sha256": (
            None if section_trace_path is None else sha256_file(Path(section_trace_path))
        ),
        "worker_and_nsys_section_traces_match": not expected_trace_mismatch,
        "worker_trace_mismatches": expected_trace_mismatch,
        "cuda_activity_count": len(activity_rows),
        "cuda_activity_counts_by_section": cuda_by_section,
        "unassigned_cuda_activities": unassigned_cuda_activities,
        "observed_device_ids": tuple(sorted(device_ids)),
        "expected_device_id": expected_device_id,
        "single_device_observed": len(device_ids) == 1,
        "expected_device_observed": (
            expected_device_id is None or device_ids == {int(expected_device_id)}
        ),
        "h2d_activity_count": len(h2d_rows),
        "h2d_activity_counts_by_section": h2d_by_section,
        "h2d_sites_reconciled": not h2d_unreconciled,
        "unreconciled_h2d_activities": h2d_unreconciled,
        "d2h_activity_count": len(d2h_rows),
        "d2h_activities": d2h_rows,
        "d2d_activity_count": len(d2d_rows),
        "d2d_activities": d2d_rows,
        "unknown_or_unclassified_transfer_count": len(unknown_transfer_rows),
        "unknown_or_unclassified_transfer_activities": unknown_transfer_rows,
        "rejected_transfer_activity_count": len(rejected_transfer_rows),
        "rejected_transfer_activities": rejected_transfer_rows,
        "synchronization_calls": synchronization_rows,
        "undeclared_per_step_synchronization_count": len(forbidden_per_step_sync),
        "allocation_calls": allocation_rows,
        "undeclared_allocation_call_count": len(allocation_rows),
        "free_calls": free_rows,
        "undeclared_free_call_count": len(free_rows),
        "allocator_free_calls": allocation_rows + free_rows,
        "undeclared_allocator_free_call_count": len(allocation_rows) + len(free_rows),
        "device_selection_calls": device_selection_rows,
        "expected_cuda_sections": expected_cuda_sections,
        "missing_expected_cuda_sections": missing_expected_cuda_sections,
        "cpu_fallback_event_count": cpu_fallback_event_count,
        "expectations_sha256": (
            None if expectations_path is None else sha256_file(Path(expectations_path))
        ),
        "device_reselection_event_count": max(0, len(device_selection_rows) - 1),
        "qualification_passed": not unique_reasons,
        "reasons": unique_reasons,
    }
    return summary


def _load_expected_section_trace(path: str | Path | None) -> tuple[dict[str, Any], ...]:
    """Implement the load expected section trace operation for the supplied inputs."""
    if path is None:
        return ()
    source = Path(path)
    if not source.is_file():
        raise NSYSQualificationError(f"NSYS worker section trace is missing: {source}")
    rows = tuple(
        json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not rows:
        raise NSYSQualificationError("NSYS worker section trace is empty")
    for row in rows:
        if not isinstance(row, dict):
            raise NSYSQualificationError("NSYS worker section trace rows must be objects")
        if row.get("section_outcome") != "completed":
            raise NSYSQualificationError("NSYS worker trace contains an incomplete section")
        if row.get("section_id") not in CANONICAL_SECTION_IDS:
            raise NSYSQualificationError("NSYS worker trace names an unknown canonical section")
    return rows


def _load_expectations(path: str | Path | None) -> dict[str, Any]:
    """Implement the load expectations operation for the supplied inputs."""
    if path is None:
        return {}
    source = Path(path)
    if not source.is_file():
        raise NSYSQualificationError(f"NSYS worker expectations are missing: {source}")
    payload = json.loads(
        source.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    if not isinstance(payload, dict):
        raise NSYSQualificationError("NSYS worker expectations must be an object")
    if payload.get("format_version") != "cat_nsys_worker_expectations_v1":
        raise NSYSQualificationError("NSYS worker expectations have the wrong format")
    if payload.get("device_type") != "cuda" or type(payload.get("device_id")) is not int:
        raise NSYSQualificationError("NSYS worker expectations do not name one CUDA device")
    expected = payload.get("expected_cuda_sections")
    if not isinstance(expected, list) or not all(isinstance(item, str) for item in expected):
        raise NSYSQualificationError("NSYS worker expectations lack expected CUDA sections")
    return payload


def write_nsys_summary(sqlite_path: str | Path, output_path: str | Path) -> Path:
    """Write one stable NSYS qualification summary."""

    return write_json_atomic(output_path, summarize_nsys_sqlite(sqlite_path))


def write_nsys_artifact_hashes(
    output_path: str | Path,
    *,
    root: str | Path,
    relative_paths: Sequence[str],
) -> Path:
    """Write hashes for the explicit NSYS qualification artifacts only."""

    root_path = Path(root)
    rows: list[dict[str, Any]] = []
    for relative in tuple(dict.fromkeys(relative_paths)):
        path = root_path / relative
        if not path.is_file():
            raise NSYSQualificationError(f"missing NSYS qualification artifact: {path}")
        rows.append(
            {
                "path": relative,
                "byte_length": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return write_json_atomic(
        output_path,
        {
            "format_version": ARTIFACT_HASH_FORMAT_VERSION,
            "artifacts": rows,
        },
    )


def _table_names(connection: sqlite3.Connection) -> frozenset[str]:
    """Implement the table names operation for the supplied inputs."""
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return frozenset(str(row[0]) for row in rows)


def _columns(connection: sqlite3.Connection, table: str) -> tuple[str, ...]:
    """Implement the columns operation for the supplied inputs."""
    return tuple(str(row[1]) for row in connection.execute(f'PRAGMA table_info("{table}")'))


def _load_string_ids(
    connection: sqlite3.Connection,
    tables: frozenset[str],
) -> dict[int, str]:
    """Implement the load string ids operation for the supplied inputs."""
    if "StringIds" not in tables:
        return {}
    columns = set(_columns(connection, "StringIds"))
    if not {"id", "value"}.issubset(columns):
        return {}
    return {
        int(row["id"]): str(row["value"])
        for row in connection.execute('SELECT "id", "value" FROM "StringIds"')
    }


def _load_nvtx_ranges(
    connection: sqlite3.Connection,
    tables: frozenset[str],
    strings: Mapping[int, str],
) -> tuple[_Range, ...]:
    """Implement the load nvtx ranges operation for the supplied inputs."""
    table = next((name for name in ("NVTX_EVENTS", "NVTX_EVENTS_V2") if name in tables), None)
    if table is None:
        raise NSYSQualificationError("NSYS SQLite export lacks NVTX_EVENTS")
    columns = set(_columns(connection, table))
    if not {"start", "end"}.issubset(columns):
        raise NSYSQualificationError("NVTX_EVENTS lacks start/end columns")
    rows: list[_Range] = []
    for row in connection.execute(f'SELECT * FROM "{table}"'):
        start = _integer(row, "start")
        end = _integer(row, "end")
        if start is None or end is None or end < start:
            continue
        text = _text_value(row, columns, strings)
        if text is None:
            continue
        rows.append(
            _Range(
                text=text,
                start=start,
                end=end,
                global_tid=_first_integer(row, columns, ("globalTid", "global_tid", "threadId")),
            )
        )
    return tuple(rows)


def _load_cuda_activities(
    connection: sqlite3.Connection,
    tables: frozenset[str],
    strings: Mapping[int, str],
) -> tuple[_CUDAActivity, ...]:
    """Implement the load cuda activities operation for the supplied inputs."""
    specifications = (
        ("CUPTI_ACTIVITY_KIND_KERNEL", "kernel"),
        ("CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL", "kernel"),
        ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"),
        ("CUPTI_ACTIVITY_KIND_MEMCPY2", "memcpy"),
        ("CUPTI_ACTIVITY_KIND_MEMSET", "memset"),
    )
    activities: list[_CUDAActivity] = []
    for table, kind in specifications:
        if table not in tables:
            continue
        columns = set(_columns(connection, table))
        if not {"start", "end"}.issubset(columns):
            continue
        for row in connection.execute(f'SELECT * FROM "{table}"'):
            start = _integer(row, "start")
            end = _integer(row, "end")
            if start is None or end is None or end < start:
                continue
            name = _name_value(row, columns, strings)
            activities.append(
                _CUDAActivity(
                    kind=kind,
                    start=start,
                    end=end,
                    device_id=_first_integer(row, columns, ("deviceId", "device_id")),
                    name=name,
                    bytes=_first_integer(row, columns, ("bytes", "byteCount", "size")),
                    copy_kind=_copy_kind_value(row, columns, strings),
                )
            )
    return tuple(activities)


def _load_runtime_calls(
    connection: sqlite3.Connection,
    tables: frozenset[str],
    strings: Mapping[int, str],
) -> tuple[_RuntimeCall, ...]:
    """Implement the load runtime calls operation for the supplied inputs."""
    candidates = (
        "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_DRIVER",
        "OSRT_API",
    )
    calls: list[_RuntimeCall] = []
    for table in candidates:
        if table not in tables:
            continue
        columns = set(_columns(connection, table))
        if not {"start", "end"}.issubset(columns):
            continue
        for row in connection.execute(f'SELECT * FROM "{table}"'):
            start = _integer(row, "start")
            end = _integer(row, "end")
            name = _name_value(row, columns, strings)
            if start is None or end is None or name is None or end < start:
                continue
            calls.append(
                _RuntimeCall(
                    start=start,
                    end=end,
                    name=name,
                    global_tid=_first_integer(row, columns, ("globalTid", "global_tid", "threadId")),
                )
            )
    return tuple(calls)


def _text_value(
    row: sqlite3.Row,
    columns: set[str],
    strings: Mapping[int, str],
) -> str | None:
    """Implement the text value operation for the supplied inputs."""
    for field in ("text", "message", "name"):
        if field in columns and row[field] is not None:
            return str(row[field])
    for field in ("textId", "messageId", "nameId"):
        if field in columns and row[field] is not None:
            return strings.get(int(row[field]))
    return None


def _name_value(
    row: sqlite3.Row,
    columns: set[str],
    strings: Mapping[int, str],
) -> str | None:
    """Implement the name value operation for the supplied inputs."""
    for field in ("name", "demangledName", "shortName", "apiName"):
        if field in columns and row[field] is not None:
            value = row[field]
            if isinstance(value, int):
                return strings.get(value, str(value))
            return str(value)
    for field in ("nameId", "demangledNameId", "shortNameId"):
        if field in columns and row[field] is not None:
            return strings.get(int(row[field]))
    return None


def _copy_kind_value(
    row: sqlite3.Row,
    columns: set[str],
    strings: Mapping[int, str],
) -> str | None:
    """Implement the copy kind value operation for the supplied inputs."""
    for field in ("copyKind", "copy_kind", "kind", "srcKind", "dstKind"):
        if field in columns and row[field] is not None:
            value = row[field]
            if isinstance(value, int):
                return strings.get(value, str(value))
            return str(value)
    return None


def _integer(row: sqlite3.Row, field: str) -> int | None:
    """Implement the integer operation for the supplied inputs."""
    value = row[field]
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_integer(
    row: sqlite3.Row,
    columns: set[str],
    fields: Iterable[str],
) -> int | None:
    """Implement the first integer operation for the supplied inputs."""
    for field in fields:
        if field in columns:
            value = _integer(row, field)
            if value is not None:
                return value
    return None


def _same_thread_or_unknown(left: _Range, right: _Range) -> bool:
    """Implement the same thread or unknown operation for the supplied inputs."""
    return left.global_tid is None or right.global_tid is None or left.global_tid == right.global_tid


def _containing_section(
    start: int,
    end: int,
    sections: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Implement the containing section operation for the supplied inputs."""
    candidates = [
        row
        for row in sections
        if int(row["start"]) <= start and end <= int(row["end"])
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: int(row["end"]) - int(row["start"]))


def _transfer_class(copy_kind: str | None) -> str:
    """Classify one NSYS copy kind into the route transfer policy names."""

    if copy_kind is None:
        return "unknown"
    normalised = copy_kind.lower().replace("_", "").replace("-", "").replace(" ", "")
    if normalised in {
        "htod",
        "hosttodevice",
        "cudamemcpyhosttodevice",
        "cuptiactivitymemorykindpinnedtocuptiactivitymemorykinddevice",
        "1",
    }:
        return "h2d"
    if normalised in {
        "dtoh",
        "devicetohost",
        "cudamemcpydevicetohost",
        "cuptiactivitymemorykinddevicetocuptiactivitymemorykindpinned",
        "2",
    }:
        return "d2h"
    if normalised in {
        "dtod",
        "devicetodevice",
        "cudamemcpydevicetodevice",
        "cuptiactivitymemorykinddevicetocuptiactivitymemorykinddevice",
        "3",
    }:
        return "d2d"
    if normalised == "socmetrics":
        return "telemetry"
    return "unknown"


def _allocator_or_free_class(api_name: str) -> str | None:
    """Classify one CUDA allocation or free API name."""

    if api_name in {
        "cudaMalloc",
        "cudaMallocAsync",
        "cudaMallocManaged",
        "cudaHostAlloc",
        "cuMemAlloc",
        "cuMemAllocAsync",
    }:
        return "allocation"
    if api_name in {
        "cudaFree",
        "cudaFreeAsync",
        "cuMemFree",
        "cuMemFreeAsync",
    }:
        return "free"
    return None
