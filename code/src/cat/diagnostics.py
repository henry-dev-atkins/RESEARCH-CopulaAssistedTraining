"""Small CAT diagnostic records and boundary-only reducers."""

from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import math
import threading
from types import MappingProxyType
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cat.common import CATConfigurationError
from cat.dense_guard import DenseGuard


@dataclass(frozen=True)
class ActiveBudgetDiagnostics:
    """Requested and realised coordinate-budget facts."""

    requested_ratio: float
    requested_candidate_count: int
    realised_active_count: int
    forced_active_count: int
    whole_unit_overshoot: int

    def __post_init__(self) -> None:
        """Reject non-factual budget values before diagnostic publication."""

        if type(self.requested_ratio) is not float or not math.isfinite(self.requested_ratio):
            raise CATConfigurationError("requested_ratio must be a finite float")
        if not 0.0 <= self.requested_ratio <= 1.0:
            raise CATConfigurationError("requested_ratio must be within [0, 1]")
        for field_name in (
            "requested_candidate_count",
            "realised_active_count",
            "forced_active_count",
            "whole_unit_overshoot",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise CATConfigurationError(f"{field_name} must be a non-negative integer")
        if self.forced_active_count > self.realised_active_count:
            raise CATConfigurationError("forced_active_count exceeds realised_active_count")


@dataclass(frozen=True)
class EstimatorStateSummary:
    """Boundary-safe summary of committed estimator state."""

    observation_count: int
    factor_width: int | None
    state_digest: str
    psd_valid: bool | None
    counters: Mapping[str, int]

    def __post_init__(self) -> None:
        """Freeze diagnostic counters at the summary boundary."""

        if type(self.observation_count) is not int or self.observation_count < 0:
            raise CATConfigurationError("observation_count must be a non-negative integer")
        if self.factor_width is not None and (
            type(self.factor_width) is not int or self.factor_width < 0
        ):
            raise CATConfigurationError("factor_width must be a non-negative integer or None")
        if (
            type(self.state_digest) is not str
            or len(self.state_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.state_digest)
        ):
            raise CATConfigurationError("state_digest must be a lowercase SHA-256 digest")
        if self.psd_valid is not None and type(self.psd_valid) is not bool:
            raise CATConfigurationError("psd_valid must be Boolean or None")
        if not isinstance(self.counters, Mapping):
            raise CATConfigurationError("counters must be a mapping")
        counters: dict[str, int] = {}
        for key, value in self.counters.items():
            if type(key) is not str or not key:
                raise CATConfigurationError("counter names must be non-empty strings")
            if type(value) is not int or value < 0:
                raise CATConfigurationError("counter values must be non-negative integers")
            counters[key] = value
        object.__setattr__(self, "counters", MappingProxyType(counters))


_VERIFICATION_GUARD_DEPTH = 0
_TENSOR_PATCH_LOCK = threading.RLock()
_TENSOR_PATCH_DEPTH = 0
_TENSOR_PATCH_OWNER: "DensePathGuard | None" = None
_TENSOR_PATCH_ORIGINAL_TO: Any | None = None
_TENSOR_PATCH_ORIGINAL_CPU: Any | None = None


class DensePathGuard(TorchDispatchMode):
    """Test-only direct guard for forbidden dense paths in claim-bearing fixtures."""

    def __init__(
        self,
        dense_guard: DenseGuard,
        *,
        fixture_id: str,
        section: str = "dense_path_fixture",
        full_domain_size: int | None = None,
        output_dir: str | Path | None = None,
        persistent_buffer_data_ptrs: tuple[int, ...] = (),
        enable_allocator_history: bool = True,
        enable_native_cuda_api: bool,
        cuda_api_record_capacity: int = 4096,
    ) -> None:
        """Initialise the DensePathGuard from the supplied arguments."""
        if not isinstance(dense_guard, DenseGuard):
            raise CATConfigurationError("DensePathGuard requires a DenseGuard counter sink.")
        if type(fixture_id) is not str or not fixture_id:
            raise CATConfigurationError("DensePathGuard fixture_id must be non-empty.")
        if type(section) is not str or not section:
            raise CATConfigurationError("DensePathGuard section must be a non-empty string.")
        if full_domain_size is not None and (type(full_domain_size) is not int or full_domain_size < 0):
            raise CATConfigurationError("DensePathGuard full_domain_size must be a non-negative integer or None.")
        if type(enable_allocator_history) is not bool:
            raise CATConfigurationError("DensePathGuard enable_allocator_history must be a bool.")
        if type(cuda_api_record_capacity) is not int or cuda_api_record_capacity <= 0:
            raise CATConfigurationError("DensePathGuard cuda_api_record_capacity must be positive.")
        self.dense_guard = dense_guard
        self.fixture_id = fixture_id
        self.section = section
        self.full_domain_size = full_domain_size
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.persistent_buffer_data_ptrs = set(persistent_buffer_data_ptrs)
        self.enable_allocator_history = enable_allocator_history
        if type(enable_native_cuda_api) is not bool:
            raise CATConfigurationError("DensePathGuard enable_native_cuda_api must be a bool.")
        self.enable_native_cuda_api = enable_native_cuda_api
        self.cuda_api_record_capacity = cuda_api_record_capacity
        self._active_selection_seen = False
        self._dense_backward_seen = False
        self._cat_result_data_ptrs: set[int] = set()
        self._memory_snapshot: Any | None = None
        self._cuda_api_records: tuple[dict[str, Any], ...] = ()
        self._original_tensor_to: Any | None = None
        self._original_tensor_cpu: Any | None = None
        self._tensor_patch_nested = False
        self._entered = False

    def __enter__(self) -> "DensePathGuard":
        """Implement the enter   operation for the supplied inputs."""
        global _VERIFICATION_GUARD_DEPTH
        if self._entered:
            raise CATConfigurationError("DensePathGuard contexts cannot be re-entered.")
        self._entered = True
        if self.enable_allocator_history:
            self._start_allocator_history()
        self._install_tensor_transfer_hooks()
        if self.enable_native_cuda_api:
            self._start_native_cuda_api_recording()
            _VERIFICATION_GUARD_DEPTH += 1
        super().__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        """Implement the exit   operation for the supplied inputs."""
        cleanup_error: BaseException | None = None
        try:
            if self.enable_native_cuda_api:
                self._finish_native_cuda_api_recording()
            if self.enable_allocator_history:
                self._finish_allocator_history()
        except BaseException as error:
            cleanup_error = error
        finally:
            self._restore_tensor_transfer_hooks()
            if self.enable_native_cuda_api:
                global _VERIFICATION_GUARD_DEPTH
                _VERIFICATION_GUARD_DEPTH = max(0, _VERIFICATION_GUARD_DEPTH - 1)
            super().__exit__(exc_type, exc, tb)
            self._entered = False
        if cleanup_error is not None and exc is None:
            raise cleanup_error
        if cleanup_error is not None and exc is not None:
            exc.add_note(f"DensePathGuard cleanup also failed: {cleanup_error}")
        return False

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Mapping[str, Any] | None = None) -> Any:
        """Implement the torch dispatch   operation for the supplied inputs."""
        kwargs = {} if kwargs is None else dict(kwargs)
        name = _torch_op_name(func)
        self._observe_before_call(name, args, kwargs)
        result = func(*args, **kwargs)
        self._observe_after_call(name, args, kwargs, result)
        return result

    def _install_tensor_transfer_hooks(self) -> None:
        """Catch explicit host transfers that TorchDispatch cannot see when they are no-ops."""

        global _TENSOR_PATCH_DEPTH, _TENSOR_PATCH_OWNER
        global _TENSOR_PATCH_ORIGINAL_TO, _TENSOR_PATCH_ORIGINAL_CPU
        with _TENSOR_PATCH_LOCK:
            if _TENSOR_PATCH_OWNER is not None:
                if _TENSOR_PATCH_OWNER.fixture_id != self.fixture_id:
                    raise CATConfigurationError(
                        "DensePathGuard cannot nest different fixture identities."
                    )
                _TENSOR_PATCH_DEPTH += 1
                self._tensor_patch_nested = True
                return
            _TENSOR_PATCH_ORIGINAL_TO = torch.Tensor.to
            _TENSOR_PATCH_ORIGINAL_CPU = torch.Tensor.cpu
            _TENSOR_PATCH_OWNER = self
            _TENSOR_PATCH_DEPTH = 1
            self._tensor_patch_nested = False
            original_to = _TENSOR_PATCH_ORIGINAL_TO
            original_cpu = _TENSOR_PATCH_ORIGINAL_CPU

            def guarded_to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                """Return the guarded to result for the supplied inputs."""
                owner = _TENSOR_PATCH_OWNER
                if owner is not None and _to_request_targets_cpu(args, kwargs):
                    owner._record(
                        "cpu_or_implicit_transfer_count",
                        detail="torch.Tensor.to(cpu)",
                    )
                return original_to(tensor, *args, **kwargs)

            def guarded_cpu(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                """Return the guarded cpu result for the supplied inputs."""
                owner = _TENSOR_PATCH_OWNER
                if owner is not None:
                    owner._record(
                        "cpu_or_implicit_transfer_count",
                        detail="torch.Tensor.cpu()",
                    )
                return original_cpu(tensor, *args, **kwargs)

            torch.Tensor.to = guarded_to
            torch.Tensor.cpu = guarded_cpu

    def _restore_tensor_transfer_hooks(self) -> None:
        """Restore Tensor transfer methods patched for this guard context."""

        global _TENSOR_PATCH_DEPTH, _TENSOR_PATCH_OWNER
        global _TENSOR_PATCH_ORIGINAL_TO, _TENSOR_PATCH_ORIGINAL_CPU
        with _TENSOR_PATCH_LOCK:
            if _TENSOR_PATCH_OWNER is not self and not self._tensor_patch_nested:
                return
            if _TENSOR_PATCH_DEPTH <= 0:
                return
            _TENSOR_PATCH_DEPTH -= 1
            self._tensor_patch_nested = False
            if _TENSOR_PATCH_DEPTH:
                return
            torch.Tensor.to = _TENSOR_PATCH_ORIGINAL_TO
            torch.Tensor.cpu = _TENSOR_PATCH_ORIGINAL_CPU
            _TENSOR_PATCH_ORIGINAL_TO = None
            _TENSOR_PATCH_ORIGINAL_CPU = None
            _TENSOR_PATCH_OWNER = None

    def note_active_selection(self, selection: Any, *, full_domain_size: int | None = None) -> None:
        """Mark that selector-owned coordinates have been published."""

        self._active_selection_seen = True
        if full_domain_size is not None:
            self.full_domain_size = int(full_domain_size)
            return
        for name in ("domain_size", "total_coordinates"):
            value = getattr(selection, name, None)
            if value is not None:
                self.full_domain_size = int(value)
                return
        active = getattr(selection, "active_indices", None)
        dormant = getattr(selection, "dormant_indices", None)
        if isinstance(active, torch.Tensor) and isinstance(dormant, torch.Tensor):
            self.full_domain_size = max(int(active.numel()), int(dormant.numel()))

    def feed_cuda_api_records(self, records: Any) -> None:
        """Map verification-only CUDA API records into dense guard counters."""

        if isinstance(records, (str, bytes, Mapping)):
            raise CATConfigurationError("CUDA API records must be an iterable of record objects.")
        for record in records:
            if isinstance(record, str):
                try:
                    parsed = json.loads(record)
                except json.JSONDecodeError as exc:
                    raise CATConfigurationError("CUDA API record must contain valid JSON.") from exc
            elif isinstance(record, Mapping):
                parsed = dict(record)
            else:
                raise CATConfigurationError("CUDA API records must be mappings or JSON objects.")
            if not isinstance(parsed, dict) or not any(
                type(parsed.get(key)) is str and parsed[key] for key in ("kind", "name", "cbid")
            ):
                raise CATConfigurationError("CUDA API record requires a non-empty kind, name or cbid.")
            counter = _cuda_api_counter(parsed)
            if counter is None:
                raise CATConfigurationError("CUDA API record has an unclassified event kind.")
            self._record(
                counter,
                detail=f"CUDA API {parsed.get('kind', parsed.get('cbid', 'unknown'))}",
                section=parsed.get("section", self.section),
            )

    def memory_snapshot(self) -> Any | None:
        """Return the allocator snapshot captured after final synchronisation."""

        return self._memory_snapshot

    def cuda_api_records(self) -> tuple[dict[str, Any], ...]:
        """Return native CUDA API records captured by the verification extension."""

        return tuple(copy.deepcopy(record) for record in self._cuda_api_records)

    def _observe_before_call(self, name: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
        """Implement the observe before call operation for the supplied inputs."""
        if "_local_scalar_dense" in name:
            self._record("per_step_host_scalar_read_count", detail=name)
        if self._active_selection_seen and "backward" in name:
            self._dense_backward_seen = True
        if self._active_selection_seen and _is_allocation_op(name):
            if self._allocation_matches_domain(args, kwargs):
                self._record_many(
                    (
                        ("dense_exact_or_staging_tensor_count", f"full-domain allocation by {name}"),
                        ("forbidden_hot_path_cuda_allocation_count", f"measured-step allocation by {name}"),
                    )
                )
            else:
                self._record("forbidden_hot_path_cuda_allocation_count", detail=name)
        if _is_cat_sort_or_split(name, args, self._cat_result_data_ptrs):
            self._record("global_concat_sort_split_count", detail=name)
        elif self._active_selection_seen and _is_post_selection_membership_or_sort(name):
            self._record("post_selection_membership_or_sort_count", detail=name)
        if self._active_selection_seen and _has_full_domain_bool_mask(args, kwargs, self.full_domain_size):
            self._record_many(
                (
                    ("full_domain_mask_count", f"full-domain Boolean mask in {name}"),
                    *(
                        (("dense_backward_then_mask_count", f"dense backward followed by mask in {name}"),)
                        if self._dense_backward_seen
                        else ()
                    ),
                )
            )

    def _observe_after_call(
        self,
        name: str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        result: Any,
    ) -> None:
        """Implement the observe after call operation for the supplied inputs."""
        if _is_cat_op(name):
            self._cat_result_data_ptrs.update(_tensor_data_ptrs(result))
        if _is_device_transfer(name, args, kwargs, result) or (_has_cuda_tensor(args, kwargs) and _has_cpu_tensor(result)):
            self._record("cpu_or_implicit_transfer_count", detail=name)

    def _allocation_matches_domain(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
        """Implement the allocation matches domain operation for the supplied inputs."""
        if self.full_domain_size is None:
            return False
        size = _allocation_size(args, kwargs)
        return size is not None and size >= self.full_domain_size

    def _record(self, counter: str, *, detail: str, section: str | None = None) -> None:
        """Implement the record operation for the supplied inputs."""
        self.dense_guard.record_forbidden_event(
            counter,
            section=self.section if section is None else section,
            detail=f"{self.fixture_id}: {detail}",
        )

    def _record_many(self, records: tuple[tuple[str, str], ...]) -> None:
        """Implement the record many operation for the supplied inputs."""
        if not records:
            return
        for counter, detail in records[:-1]:
            self.dense_guard.record_forbidden_event(
                counter,
                section=self.section,
                detail=f"{self.fixture_id}: {detail}",
                fatal=False,
            )
        counter, detail = records[-1]
        self._record(counter, detail=detail)

    def _start_allocator_history(self) -> None:
        """Implement the start allocator history operation for the supplied inputs."""
        if not torch.cuda.is_available():
            raise CATConfigurationError("DensePathGuard allocator history requires CUDA.")
        recorder = getattr(torch.cuda.memory, "_record_memory_history", None)
        if not callable(recorder):
            raise CATConfigurationError("Torch allocator history API is unavailable.")
        try:
            recorder(enabled="all", context="all", stacks="python")
        except TypeError:
            recorder(True)

    def _finish_allocator_history(self) -> None:
        """Implement the finish allocator history operation for the supplied inputs."""
        torch.cuda.synchronize()
        snapshot = getattr(torch.cuda.memory, "_snapshot", None)
        if not callable(snapshot):
            snapshot = getattr(torch.cuda, "memory_snapshot", None)
        if not callable(snapshot):
            snapshot = getattr(torch.cuda.memory, "memory_snapshot", None)
        if not callable(snapshot):
            raise CATConfigurationError("Torch memory_snapshot API is unavailable.")
        self._memory_snapshot = snapshot()
        recorder = getattr(torch.cuda.memory, "_record_memory_history", None)
        if callable(recorder):
            try:
                recorder(enabled=None)
            except TypeError:
                recorder(False)

    def _start_native_cuda_api_recording(self) -> None:
        """Implement the start native cuda api recording operation for the supplied inputs."""
        if not torch.cuda.is_available():
            raise CATConfigurationError("DensePathGuard native CUDA API verification requires CUDA.")
        op = _cat_verification_op("verification_start")
        op(self.cuda_api_record_capacity)

    def _finish_native_cuda_api_recording(self) -> None:
        """Implement the finish native cuda api recording operation for the supplied inputs."""
        records = _cat_verification_op("verification_records")()
        overflow = bool(_cat_verification_op("verification_had_overflow")())
        try:
            _cat_verification_op("verification_stop")()
        finally:
            self._cuda_api_records = tuple(
                json.loads(record) if isinstance(record, str) else dict(record)
                for record in records
            )
        if overflow:
            raise CATConfigurationError("DensePathGuard CUDA API record ring overflowed.")
        self.feed_cuda_api_records(self._cuda_api_records)


def set_verification_section_token(step: int, section: str) -> None:
    """Set the verification-only native step and section token when active."""

    if _VERIFICATION_GUARD_DEPTH <= 0:
        return
    _cat_verification_op("verification_set_section")(int(step), str(section))


def clear_verification_section_token() -> None:
    """Clear the verification-only native step and section token when active."""

    if _VERIFICATION_GUARD_DEPTH <= 0:
        return
    _cat_verification_op("verification_clear_section")()


def dense_path_fixture_id(support_key: Any) -> str:
    """Build the stable dense-path fixture id for one support tuple."""

    if not isinstance(support_key, tuple) or len(support_key) != 4:
        raise CATConfigurationError(f"support key must be a four-field tuple: {support_key!r}")
    parts = tuple(str(value) for value in support_key)
    if any(not value for value in parts):
        raise CATConfigurationError(f"support key fields must be non-empty: {support_key!r}")
    return "dense_path_guard__" + "__".join(_fixture_slug(value) for value in parts)


def _fixture_slug(value: str) -> str:
    """Implement the fixture slug operation for the supplied inputs."""
    return "".join(char if char.isalnum() else "_" for char in value.lower()).strip("_")


def _torch_op_name(func: Any) -> str:
    """Implement the torch op name operation for the supplied inputs."""
    return str(func).lower()


def _cat_verification_op(name: str) -> Any:
    """Implement the cat verification op operation for the supplied inputs."""
    namespace = getattr(torch.ops, "CAT", None)
    op = getattr(namespace, name, None) if namespace is not None else None
    if not callable(op):
        raise CATConfigurationError(
            f"CAT verification op {name!r} is unavailable; build with CAT_VERIFY_CUDA_API=1."
        )
    return op


def _is_cat_op(name: str) -> bool:
    """Return whether cat op holds."""
    return name.startswith("aten.cat")


def _is_cat_sort_or_split(name: str, args: tuple[Any, ...], cat_result_data_ptrs: set[int]) -> bool:
    """Return whether cat sort or split holds."""
    if not cat_result_data_ptrs:
        return False
    if not any(token in name for token in ("sort", "split", "chunk")):
        return False
    return any(data_ptr in cat_result_data_ptrs for data_ptr in _tensor_data_ptrs(args))


def _is_post_selection_membership_or_sort(name: str) -> bool:
    """Return whether post selection membership or sort holds."""
    return any(token in name for token in ("sort", "argsort", "unique", "isin", "nonzero"))


def _is_device_transfer(
    name: str,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    result: Any,
) -> bool:
    """Return whether device transfer holds."""
    if not any(token in name for token in ("_to_copy", ".to.", "copy_")):
        return False
    return _has_cuda_tensor(args, kwargs) and _has_cpu_tensor(result)


def _to_request_targets_cpu(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
    """Implement the to request targets cpu operation for the supplied inputs."""
    requested = kwargs.get("device")
    if requested is None and args:
        requested = args[0]
    if isinstance(requested, torch.Tensor):
        return requested.device.type == "cpu"
    if isinstance(requested, torch.device):
        return requested.type == "cpu"
    if isinstance(requested, str):
        return torch.device(requested).type == "cpu"
    return False


def _is_allocation_op(name: str) -> bool:
    """Return whether allocation op holds."""
    return any(
        name.startswith(f"aten.{token}")
        for token in (
            "empty",
            "zeros",
            "ones",
            "full",
            "rand",
            "randn",
            "arange",
        )
    )


def _iter_tensors(value: Any) -> tuple[torch.Tensor, ...]:
    """Implement the iter tensors operation for the supplied inputs."""
    output: list[torch.Tensor] = []
    if isinstance(value, torch.Tensor):
        return (value,)
    if isinstance(value, Mapping):
        for item in value.values():
            output.extend(_iter_tensors(item))
    elif isinstance(value, (tuple, list)):
        for item in value:
            output.extend(_iter_tensors(item))
    return tuple(output)


def _tensor_data_ptrs(value: Any) -> set[int]:
    """Implement the tensor data ptrs operation for the supplied inputs."""
    return {int(tensor.data_ptr()) for tensor in _iter_tensors(value) if tensor.numel() >= 0}


def _has_cuda_tensor(*values: Any) -> bool:
    """Implement the has cuda tensor operation for the supplied inputs."""
    return any(tensor.is_cuda for value in values for tensor in _iter_tensors(value))


def _has_cpu_tensor(value: Any) -> bool:
    """Implement the has cpu tensor operation for the supplied inputs."""
    return any(not tensor.is_cuda for tensor in _iter_tensors(value))


def _has_full_domain_bool_mask(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    full_domain_size: int | None,
) -> bool:
    """Implement the has full domain bool mask operation for the supplied inputs."""
    if full_domain_size is None:
        return False
    return any(
        tensor.dtype == torch.bool and int(tensor.numel()) >= int(full_domain_size)
        for value in (args, kwargs)
        for tensor in _iter_tensors(value)
    )


def _allocation_size(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int | None:
    """Implement the allocation size operation for the supplied inputs."""
    size = kwargs.get("size")
    if size is None and args:
        size = args[0]
    if isinstance(size, torch.Tensor):
        return int(size.numel())
    if type(size) is int and size >= 0:
        return size
    if isinstance(size, (tuple, list)):
        total = 1
        for value in size:
            if type(value) is not int or value < 0:
                raise CATConfigurationError("Allocation dimensions must be non-negative integers.")
            total *= value
        return total
    return None


def _cuda_api_counter(record: Mapping[str, Any]) -> str | None:
    """Implement the cuda api counter operation for the supplied inputs."""
    text = " ".join(str(record.get(key, "")) for key in ("kind", "name", "cbid")).lower()
    if any(token in text for token in ("malloc", "alloc", "free", "memset")):
        return "forbidden_hot_path_cuda_allocation_count"
    if any(token in text for token in ("memcpy", "synchron", "sync")):
        return "cpu_or_implicit_transfer_count"
    return None


def selected_variance_mass(variances: Any, selection: Any) -> Any:
    """Return selected variance mass using the counted active prefix."""

    _require_1d_cuda_tensor(variances, "variances")
    indices, count = _selected_prefix(selection, variances, name="selection")
    selected = variances.index_select(0, indices.narrow(0, 0, count))
    _require_finite(selected, "selected variances")
    return selected.to(dtype=torch.float64).sum()


def variance_mass_report(
    estimator: Any,
    selector_name: str,
    diagnostics: Any,
    *,
    defer_device_values: bool = False,
    fidelity_device: Any | None = None,
) -> dict[str, Any]:
    """Report candidate-normalised variance mass and its covariance-fidelity label."""

    if selector_name not in {"max_var", "min_var"}:
        return {}
    available = bool(getattr(estimator, "variance_score_available", False))
    source = getattr(getattr(estimator, "options", None), "name", type(estimator).__name__)
    report: dict[str, Any] = {
        "variance_source_estimator": str(source),
        "variance_available": available,
        "variance_mass_selected": None,
        "variance_mass_applicability": "not_applicable",
        "variance_mass_reason": "variance_score_unavailable_or_degenerate",
        "variance_mass_interpretation": None,
    }
    if not available or diagnostics is None:
        return report
    requested = getattr(diagnostics, "requested_variance_mass_device", None)
    selected = getattr(diagnostics, "selected_variance_mass_device", None)
    if requested is None or selected is None:
        return report
    if defer_device_values:
        report.update(
            {
                "variance_mass_selected": None,
                "variance_mass_applicability": "deferred",
                "variance_mass_reason": None,
                "variance_mass_interpretation": "deferred",
                "_variance_requested_device": requested,
                "_variance_selected_device": selected,
                "_variance_fidelity_device": getattr(
                    estimator, "rank_projection_block_fidelity", None
                ) if fidelity_device is None else fidelity_device,
            }
        )
        return report
    try:
        requested_value = float(requested.detach().cpu().item())
        selected_value = float(selected.detach().cpu().item())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return report
    if (
        not math.isfinite(requested_value)
        or not math.isfinite(selected_value)
        or requested_value <= 0.0
        or selected_value < 0.0
    ):
        return report
    report["variance_mass_selected"] = selected_value / requested_value
    report["variance_mass_applicability"] = "applicable"
    report["variance_mass_reason"] = None
    fidelity = (
        getattr(estimator, "rank_projection_block_fidelity", None)
        if fidelity_device is None
        else fidelity_device
    )
    if isinstance(fidelity, torch.Tensor):
        fidelity = bool(fidelity.detach().cpu().item())
    report["variance_mass_interpretation"] = (
        "qualified_covariance_score" if bool(fidelity) else "heuristic_only"
    )
    return report


def selected_mean_energy_fraction(
    active_indices: Any,
    active_count: Any,
    exact_values: Any,
    candidate_indices: Any,
    dormant_means: Any,
    dormant_count: Any,
    fatal_selector_status: Any,
    fatal_estimator_status: Any,
    fraction_out: Any | None = None,
    applicable_out: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce counted selected and dormant FP32 streams into FP64 fraction outputs."""

    _require_1d_cuda_tensor(active_indices, "active_indices")
    _require_1d_cuda_tensor(exact_values, "exact_values")
    _require_1d_cuda_tensor(candidate_indices, "candidate_indices")
    _require_1d_cuda_tensor(dormant_means, "dormant_means")
    for tensor, name, dtype in (
        (active_count, "active_count", torch.int64),
        (dormant_count, "dormant_count", torch.int64),
        (fatal_selector_status, "fatal_selector_status", torch.int32),
        (fatal_estimator_status, "fatal_estimator_status", torch.int32),
    ):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or tensor.dtype != dtype or not tensor.is_contiguous() or tensor.numel() != 1:
            raise CATConfigurationError(f"{name} must be one contiguous CUDA scalar of dtype {dtype}.")
    if active_indices.device != dormant_means.device:
        raise CATConfigurationError("selected and dormant streams must share a CUDA device.")
    if fraction_out is None:
        fraction_out = torch.zeros((), dtype=torch.float64, device=active_indices.device)
    if applicable_out is None:
        applicable_out = torch.zeros((), dtype=torch.bool, device=active_indices.device)
    native_op = getattr(getattr(torch.ops, "CAT", None), "selected_mean_energy_fraction_out", None)
    if native_op is not None:
        native_op(
            active_indices,
            active_count,
            exact_values,
            candidate_indices,
            dormant_means,
            dormant_count,
            fatal_selector_status,
            fatal_estimator_status,
            fraction_out,
            applicable_out,
        )
        return fraction_out, applicable_out
    raise CATConfigurationError(
        "selected_mean_energy_fraction_out native operation is unavailable."
    )


def summarize_estimator_state(estimator: Any) -> EstimatorStateSummary:
    """Build a serializable summary at an allowed synchronization boundary."""

    if estimator is None:
        raise CATConfigurationError("estimator must be present for state summarization.")
    from cat.estimators.lowrank_diagonal import LowRankDiagonalEstimator

    if isinstance(estimator, LowRankDiagonalEstimator):
        psd_report = estimator.report()
    else:
        psd_report = _call_optional_mapping(estimator, "report")
    summary_metrics = None
    counters: dict[str, int] = {}
    _collect_int_counters(counters, psd_report)
    _collect_int_counters(counters, summary_metrics)
    observation_count = _estimator_int(
        estimator,
        ("observation_count_device", "observation_count", "_observation_count"),
    )
    factor_width = _estimator_int(estimator, ("factor_width", "rank", "_history_numerical_rank"))
    psd_valid = _psd_valid(psd_report)
    state_digest = _estimator_state_digest(estimator, psd_report, summary_metrics)
    return EstimatorStateSummary(
        observation_count=0 if observation_count is None else observation_count,
        factor_width=factor_width,
        state_digest=state_digest,
        psd_valid=psd_valid,
        counters=counters,
    )


def _require_1d_cuda_tensor(tensor: Any, name: str) -> None:
    """Implement the require 1d cuda tensor operation for the supplied inputs."""
    if not isinstance(tensor, torch.Tensor):
        raise CATConfigurationError(f"{name} must be a torch.Tensor.")
    if not tensor.is_cuda:
        raise CATConfigurationError(f"{name} must be a CUDA tensor; CPU fallback is unsupported.")
    if tensor.ndim != 1:
        raise CATConfigurationError(f"{name} must be one-dimensional.")
    if not tensor.is_contiguous():
        raise CATConfigurationError(f"{name} must be contiguous.")


def _selected_prefix(selection: Any, domain_tensor: torch.Tensor, *, name: str) -> tuple[torch.Tensor, int]:
    """Implement the selected prefix operation for the supplied inputs."""
    indices, count_tensor = _selection_fields(selection)
    if indices is None or count_tensor is None:
        raise CATConfigurationError(f"{name} is malformed; selected indices and count are required.")
    if not isinstance(indices, torch.Tensor) or not isinstance(count_tensor, torch.Tensor):
        raise CATConfigurationError(f"{name} selected indices and count must be torch.Tensor objects.")
    if not indices.is_cuda or not count_tensor.is_cuda:
        raise CATConfigurationError(f"{name} tensors must be CUDA tensors; CPU fallback is unsupported.")
    if indices.device != domain_tensor.device or count_tensor.device != domain_tensor.device:
        raise CATConfigurationError(f"{name} tensors must be on the same CUDA device as the reduced tensor.")
    if indices.dtype != torch.int64 or count_tensor.dtype != torch.int64:
        raise CATConfigurationError(f"{name} indices and count must use int64.")
    if indices.ndim != 1 or count_tensor.numel() != 1:
        raise CATConfigurationError(f"{name} selected indices must be 1-D and count must be scalar.")
    if not indices.is_contiguous() or not count_tensor.is_contiguous():
        raise CATConfigurationError(f"{name} tensors must be contiguous.")
    count = int(count_tensor.detach().cpu().item())
    if count < 0 or count > indices.numel():
        raise CATConfigurationError(f"{name} selected count is outside the index-buffer capacity.")
    prefix = indices.narrow(0, 0, count)
    if count and (
        _scalar_cuda_bool(torch.any(prefix < 0))
        or _scalar_cuda_bool(torch.any(prefix >= domain_tensor.numel()))
    ):
        raise CATConfigurationError(f"{name} selected indices are outside the reduced tensor domain.")
    return indices, count


def _selection_fields(selection: Any) -> tuple[Any | None, Any | None]:
    """Implement the selection fields operation for the supplied inputs."""
    containers = (selection, getattr(selection, "diagnostics", None))
    found: list[tuple[Any | None, Any | None]] = []
    for container in containers:
        if container is None:
            continue
        indices = getattr(container, "flat_indices_selected", None)
        count = getattr(container, "selected_index_count_device", None)
        if indices is not None or count is not None:
            found.append((indices, count))
    if found:
        first = found[0]
        for candidate in found[1:]:
            for left, right, name in zip(first, candidate, ("indices", "count"), strict=True):
                if left is None or right is None:
                    if left is not right:
                        raise CATConfigurationError(f"selection {name} aliases conflict")
                elif isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
                    if not torch.equal(left, right):
                        raise CATConfigurationError(f"selection {name} aliases conflict")
                elif left != right:
                    raise CATConfigurationError(f"selection {name} aliases conflict")
        return first
    diagnostics = getattr(selection, "diagnostics", None)
    active_indices = getattr(selection, "active_indices", None)
    active_count = getattr(diagnostics, "active_count_device", None)
    if active_indices is not None or active_count is not None:
        return active_indices, active_count
    return getattr(selection, "indices", None), getattr(selection, "count", None)


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    """Implement the require finite operation for the supplied inputs."""
    if tensor.numel() and not _scalar_cuda_bool(torch.isfinite(tensor).all()):
        raise CATConfigurationError(f"{name} contain non-finite values.")


def _scalar_cuda_bool(value: torch.Tensor) -> bool:
    """Implement the scalar cuda bool operation for the supplied inputs."""
    if not isinstance(value, torch.Tensor) or not value.is_cuda or value.numel() != 1:
        raise CATConfigurationError("internal diagnostic predicate must be a scalar CUDA tensor.")
    return bool(value.detach().cpu().item())


def _call_optional_mapping(owner: Any, method_name: str) -> Mapping[str, Any] | None:
    """Implement the call optional mapping operation for the supplied inputs."""
    method = getattr(owner, method_name, None)
    if method is None:
        return None
    report = method()
    if report is None:
        return None
    if not isinstance(report, Mapping):
        raise CATConfigurationError(f"{method_name} must return a mapping or None.")
    return report


def _estimator_int(estimator: Any, names: tuple[str, ...]) -> int | None:
    """Implement the estimator int operation for the supplied inputs."""
    for name in names:
        if hasattr(estimator, name):
            value = getattr(estimator, name)
            return _to_int(value, name)
    return None


def _to_int(value: Any, name: str) -> int:
    """Implement the to int operation for the supplied inputs."""
    if isinstance(value, bool):
        raise CATConfigurationError(f"{name} must be an integer counter, not bool.")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise CATConfigurationError(f"{name} must be a scalar tensor counter.")
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise CATConfigurationError(f"{name} must be an integer tensor counter.")
        return int(value.detach().cpu().item())
    raise CATConfigurationError(f"{name} must be an integer counter.")


def _collect_int_counters(target: dict[str, int], report: Mapping[str, Any] | None) -> None:
    """Implement the collect int counters operation for the supplied inputs."""
    if report is None:
        return
    for key, value in report.items():
        if type(key) is not str:
            raise CATConfigurationError("diagnostic counter keys must be strings")
        if isinstance(value, bool):
            continue
        if type(value) is int:
            if value < 0:
                raise CATConfigurationError(f"{key} must be a non-negative counter.")
            target[key] = value
        elif isinstance(value, torch.Tensor) and value.numel() == 1 and value.dtype in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            counter = int(value.detach().cpu().item())
            if counter < 0:
                raise CATConfigurationError(f"{key} must be a non-negative counter.")
            target[key] = counter


def _psd_valid(report: Mapping[str, Any] | None) -> bool | None:
    """Implement the psd valid operation for the supplied inputs."""
    if report is None:
        return None
    for key in ("psd_valid", "is_psd", "rank_projection_block_fidelity"):
        if key in report:
            valid = _to_bool(report[key], key)
            status = report.get("fatal_estimator_status")
            if status is not None and _to_int(status, "fatal_estimator_status") != 0:
                return False
            return valid
    return None


def _to_bool(value: Any, name: str) -> bool:
    """Implement the to bool operation for the supplied inputs."""
    if isinstance(value, bool):
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise CATConfigurationError(f"{name} must be a scalar boolean-compatible tensor.")
        scalar = value.detach().cpu().item()
        if scalar not in (0, 1):
            raise CATConfigurationError(f"{name} must contain Boolean-compatible 0 or 1.")
        return bool(scalar)
    raise CATConfigurationError(f"{name} must be boolean-compatible.")


def _estimator_state_digest(
    estimator: Any,
    psd_report: Mapping[str, Any] | None,
    summary_metrics: Mapping[str, Any] | None,
) -> str:
    """Implement the estimator state digest operation for the supplied inputs."""
    digest = hashlib.sha256()
    digest.update(type(estimator).__module__.encode("utf-8"))
    digest.update(b":")
    digest.update(type(estimator).__qualname__.encode("utf-8"))
    digest.update(b"\0")
    _digest_value(digest, "dimension", getattr(estimator, "dimension", None))
    _digest_mapping(digest, "psd_report", psd_report)
    _digest_mapping(digest, "summary_metrics", summary_metrics)
    for key in sorted(vars(estimator)):
        if _skip_digest_field(key):
            continue
        value = getattr(estimator, key)
        if callable(value):
            continue
        _digest_value(digest, key, value)
    return digest.hexdigest()


def _skip_digest_field(name: str) -> bool:
    """Implement the skip digest field operation for the supplied inputs."""
    lowered = name.lower()
    return (
        lowered in {"settings", "options", "distribution", "device", "index_dtype", "value_dtype"}
        or lowered in {"runtime", "fit_state"}
        or lowered in {"state_token", "state_token_seed", "previous_state_token"}
        or lowered.endswith("_executor")
        or "workspace" in lowered
        or lowered.endswith("_out")
        or lowered in {"estimate_out", "variance_buffer", "zero_length_query_output"}
    )


def _digest_mapping(digest: "hashlib._Hash", name: str, value: Mapping[str, Any] | None) -> None:
    """Implement the digest mapping operation for the supplied inputs."""
    digest.update(name.encode("utf-8"))
    digest.update(b"={")
    if value is not None:
        if any(type(key) is not str for key in value):
            raise CATConfigurationError("diagnostic digest mapping keys must be strings")
        for key in sorted(value):
            _digest_value(digest, key, value[key])
    digest.update(b"}")


def _digest_value(digest: "hashlib._Hash", name: str, value: Any) -> None:
    """Implement the digest value operation for the supplied inputs."""
    digest.update(name.encode("utf-8"))
    digest.update(b":")
    if isinstance(value, torch.Tensor):
        tensor = value.detach().contiguous()
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tensor.device).encode("ascii"))
        digest.update(tensor.cpu().numpy().tobytes())
    elif isinstance(value, np.ndarray):
        digest.update(str(value.shape).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.tobytes())
    elif isinstance(value, np.generic):
        item = value.item()
        if isinstance(item, float) and not math.isfinite(item):
            raise CATConfigurationError("diagnostic digest values must be finite")
        digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode("utf-8"))
    elif isinstance(value, Mapping):
        _digest_mapping(digest, name, value)
    elif isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            raise CATConfigurationError("diagnostic digest values must be finite")
        digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8"))
    elif isinstance(value, (tuple, list)):
        digest.update(json.dumps(_jsonable(value), sort_keys=True).encode("utf-8"))
    else:
        raise CATConfigurationError(
            "diagnostic digest contains an unsupported value type: "
            f"{type(value).__module__}.{type(value).__qualname__}"
        )
    digest.update(b"\0")


def _jsonable(value: Any) -> Any:
    """Implement the jsonable operation for the supplied inputs."""
    if isinstance(value, torch.Tensor):
        return {
            "shape": tuple(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "values": value.detach().cpu().tolist(),
        }
    if isinstance(value, np.ndarray):
        return {
            "shape": tuple(value.shape),
            "dtype": str(value.dtype),
            "values": value.tolist(),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise CATConfigurationError("diagnostic digest mapping keys must be strings")
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    from experiments.outputs import ExistingResultError, _strict_identity_value

    try:
        return _strict_identity_value(value)
    except ExistingResultError as exc:
        raise CATConfigurationError(str(exc)) from exc
