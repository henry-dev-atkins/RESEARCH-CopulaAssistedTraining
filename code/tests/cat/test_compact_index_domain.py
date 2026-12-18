"""Compact coordinate-domain behaviour for large workload parameter maps."""

from __future__ import annotations

import inspect

import pytest


def test_strided_domain_equality_and_compact_complement() -> None:
    """Equivalent strides compare by values and alternating gaps stay compact."""
    from cat.index_domain import _CompactIndexDomain as CompactIndexDomain

    left = CompactIndexDomain(((0, 6, 2),))
    right = CompactIndexDomain(((0, 5, 2),))
    assert left == right
    assert tuple(left.complement(6)) == (1, 3, 5)
    assert len(left.complement(1000000).runs) <= 2
import torch

from cat.index_domain import (
    _CompactIndexDomain as CompactIndexDomain,
    _IndexRun as IndexRun,
    compact_domain,
    domains_partition,
    index_tensor,
)


def test_compact_domain_indexes_large_runs_without_python_materialisation() -> None:
    domain = CompactIndexDomain((IndexRun(0, 100_000_000), IndexRun(200_000_000, 200_000_004)))

    assert len(domain) == 100_000_004
    assert domain[0] == 0
    assert domain[99_999_999] == 99_999_999
    assert domain[-1] == 200_000_003
    assert 50_000_000 in domain
    assert 150_000_000 not in domain
    assert domain.descriptor() == ((0, 100_000_000, 1), (200_000_000, 200_000_004, 1))


def test_compact_domain_normalises_adjacent_runs_and_rejects_overlap() -> None:
    domain = CompactIndexDomain((IndexRun(0, 3), IndexRun(3, 6), IndexRun(10, 12)))
    assert domain.descriptor() == ((0, 6, 1), (10, 12, 1))
    assert tuple(domain) == (0, 1, 2, 3, 4, 5, 10, 11)

    with pytest.raises(ValueError, match="overlap"):
        CompactIndexDomain((IndexRun(0, 4), IndexRun(3, 5)))


def test_compact_domain_conversion_and_partition_are_exact() -> None:
    trainable = CompactIndexDomain.full(12)
    forced = compact_domain((0, 1, 10, 11))
    candidates = CompactIndexDomain((IndexRun(2, 10),))

    assert domains_partition(trainable, forced, candidates)
    assert not domains_partition(trainable, forced, CompactIndexDomain((IndexRun(2, 9),)))
    assert torch.equal(index_tensor(candidates, device="cpu"), torch.arange(2, 10))


def test_compact_positions_address_global_values_without_reindexing() -> None:
    domain = CompactIndexDomain((IndexRun(2, 5), IndexRun(9, 11)))
    global_values = torch.arange(12, dtype=torch.float32) * 10
    compact_values = global_values.index_select(0, index_tensor(domain, device="cpu"))

    assert [domain[position] for position in range(len(domain))] == [2, 3, 4, 9, 10]
    assert compact_values.tolist() == [20.0, 30.0, 40.0, 90.0, 100.0]


def test_compact_domain_rejects_unsorted_or_duplicate_sequences() -> None:
    with pytest.raises(ValueError, match="sorted and unique"):
        compact_domain((0, 2, 1))
    with pytest.raises(ValueError, match="sorted and unique"):
        compact_domain((0, 1, 1))


def test_compact_domain_rejects_boolean_and_fractional_indices() -> None:
    from cat.index_domain import _CompactIndexDomain as CompactIndexDomain, _IndexRun as IndexRun

    with pytest.raises(TypeError, match="exact integer"):
        IndexRun(True, 2)
    with pytest.raises(TypeError, match="exact integer"):
        CompactIndexDomain.full(2.5)
    domain = CompactIndexDomain.full(3)
    with pytest.raises(TypeError, match="exact integer"):
        _ = domain[1.5]
    with pytest.raises(TypeError, match="exact integer"):
        index_tensor((0, True), device="cpu")
    with pytest.raises(TypeError, match="exact integer"):
        index_tensor((0, 1.5), device="cpu")


def test_strided_partition_is_rejected_without_expansion() -> None:
    trainable = CompactIndexDomain((IndexRun(0, 100_000_000, 2),))
    forced = CompactIndexDomain((IndexRun(0, 50_000_000, 2),))
    candidates = CompactIndexDomain((IndexRun(100_000_000, 100_000_000, 2),))

    assert not domains_partition(trainable, forced, candidates)


def test_cat_report_consumes_counted_prefix_without_reconstructing_membership() -> None:
    """Downstream reporting reads the selector-owned counted prefix directly."""

    from cat.step import CATStep

    source = inspect.getsource(CATStep.report)
    assert "selection.active_indices[:active_count]" in source
    assert "torch.arange" not in source
    assert "torch.isin" not in source
