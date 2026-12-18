"""Sparse claim guard counters for forbidden dense and host-side evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Mapping

from cat.common import CATConfigurationError


DENSE_GUARD_COUNTER_FIELDS: Final[tuple[str, ...]] = (
    "param_grad_materialised_count",
    "dense_backward_then_mask_count",
    "dense_exact_or_staging_tensor_count",
    "global_concat_sort_split_count",
    "post_selection_membership_or_sort_count",
    "full_domain_mask_count",
    "dormant_activation_cache_count",
    "cpu_or_implicit_transfer_count",
    "autograd_fallback_count",
    "forbidden_kernel_count",
    "forbidden_hot_path_cuda_allocation_count",
    "per_step_host_scalar_read_count",
)


_COUNTER_REASONS: Final[dict[str, str]] = {
    "param_grad_materialised_count": "param_grad_materialised",
    "dense_backward_then_mask_count": "dense_backward_then_mask",
    "dense_exact_or_staging_tensor_count": "dense_exact_or_staging_tensor",
    "global_concat_sort_split_count": "global_concat_sort_split",
    "post_selection_membership_or_sort_count": "post_selection_membership_or_sort",
    "full_domain_mask_count": "full_domain_mask",
    "dormant_activation_cache_count": "dormant_activation_cache",
    "cpu_or_implicit_transfer_count": "cpu_or_implicit_transfer",
    "autograd_fallback_count": "autograd_fallback",
    "forbidden_kernel_count": "forbidden_kernel",
    "forbidden_hot_path_cuda_allocation_count": "forbidden_hot_path_cuda_allocation",
    "per_step_host_scalar_read_count": "per_step_host_scalar_read",
}


@dataclass
class DenseGuard:
    """Record sparse-claim guard evidence without pretending it is profiler data."""

    _counters: dict[str, int] = field(
        default_factory=lambda: {field_name: 0 for field_name in DENSE_GUARD_COUNTER_FIELDS},
        init=False,
        repr=False,
    )
    _events: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    @property
    def counters(self) -> Mapping[str, int]:
        """Return an immutable view of all guard counters."""

        return MappingProxyType(self._counters)

    @property
    def events(self) -> tuple[Mapping[str, Any], ...]:
        """Return immutable copies of recorded guard events."""

        return tuple(MappingProxyType(dict(event)) for event in self._events)

    @property
    def passed(self) -> bool:
        """Return the passed result for the supplied inputs."""
        return all(self.counters[field_name] == 0 for field_name in DENSE_GUARD_COUNTER_FIELDS)

    def record_forbidden_event(
        self,
        counter_name: str,
        *,
        section: str,
        detail: str,
        count: int = 1,
        fatal: bool = True,
    ) -> None:
        """Increment one closed counter and fail claim-bearing paths immediately."""

        if counter_name not in self._counters:
            raise CATConfigurationError(f"Unknown dense guard counter: {counter_name!r}.")
        if type(count) is not int or count <= 0:
            raise CATConfigurationError("Dense guard counter increments must be positive.")
        if type(section) is not str or not section:
            raise CATConfigurationError("Dense guard event section must be a non-empty string.")
        if type(detail) is not str or not detail:
            raise CATConfigurationError("Dense guard event detail must be a non-empty string.")
        increment = count
        self._counters[counter_name] += increment
        self._events.append(
            {
                "counter": counter_name,
                "section": section,
                "detail": detail,
                "count": increment,
            }
        )
        if fatal:
            raise CATConfigurationError(
                "Sparse route violated dense guard: "
                f"{_COUNTER_REASONS[counter_name]} in {section}: {detail}"
            )

    def summary(self) -> dict[str, Any]:
        """Return the exact train-step dense guard payload."""

        violated = tuple(
            field_name for field_name in DENSE_GUARD_COUNTER_FIELDS if self._counters[field_name] != 0
        )
        reason_codes = tuple(_COUNTER_REASONS[field_name] for field_name in violated)
        return {
            "format_version": "cat_dense_guard",
            "evidence_source": "runtime_explicit_guard_counters",
            "passed": self.passed,
            **{field_name: self._counters[field_name] for field_name in DENSE_GUARD_COUNTER_FIELDS},
            "reason_codes": list(reason_codes),
            "violated_counters": list(violated),
            "event_count": len(self._events),
        }


__all__ = ["DENSE_GUARD_COUNTER_FIELDS", "DenseGuard"]
