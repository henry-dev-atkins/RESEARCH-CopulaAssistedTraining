"""Compact sorted coordinate domains used by large natural-unit parameter maps."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any


def _exact_int(value: Any, *, name: str) -> int:
    """Implement the exact int operation for the supplied inputs."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an exact integer")
    return value


@dataclass(frozen=True, order=True)
class _IndexRun:
    """One half-open arithmetic coordinate run."""

    start: int
    stop: int
    step: int = 1

    def __post_init__(self) -> None:
        """Implement the post init   operation for the supplied inputs."""
        _exact_int(self.start, name="start")
        _exact_int(self.stop, name="stop")
        _exact_int(self.step, name="step")
        if self.start < 0 or self.stop < self.start or self.step <= 0:
            raise ValueError("IndexRun requires 0 <= start <= stop and step > 0")

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        if self.stop <= self.start:
            return 0
        return (self.stop - self.start + self.step - 1) // self.step


class _CompactIndexDomain(Sequence[int]):
    """An immutable sorted unique sequence backed by compact arithmetic runs.

    Runs are normalized to ascending coordinate order and may not overlap.  The
    current workload maps use step-1 runs; a positive step remains supported for
    small diagnostic domains.
    """

    __slots__ = ("_runs", "_prefix", "_length")

    def __init__(self, runs: Iterable[_IndexRun | tuple[int, int] | tuple[int, int, int]]) -> None:
        """Initialise the _CompactIndexDomain from the supplied arguments."""
        parsed: list[_IndexRun] = []
        for raw in runs:
            run = raw if isinstance(raw, _IndexRun) else _IndexRun(*raw)
            if len(run):
                parsed.append(run)
        parsed.sort(key=lambda item: (item.start, item.stop, item.step))
        normalized: list[_IndexRun] = []
        for run in parsed:
            if normalized:
                previous = normalized[-1]
                if run.start < previous.stop:
                    raise ValueError(
                        f"CompactIndexDomain runs overlap: {previous!r} and {run!r}"
                    )
                if previous.step == run.step == 1 and previous.stop == run.start:
                    normalized[-1] = _IndexRun(previous.start, run.stop)
                    continue
            normalized.append(run)
        prefix: list[int] = []
        total = 0
        for run in normalized:
            total += len(run)
            prefix.append(total)
        self._runs = tuple(normalized)
        self._prefix = tuple(prefix)
        self._length = total

    @classmethod
    def full(cls, stop: int, *, start: int = 0) -> "_CompactIndexDomain":
        """Return the full result for the supplied inputs."""
        return cls((_IndexRun(_exact_int(start, name="start"), _exact_int(stop, name="stop")),))

    @classmethod
    def empty(cls) -> "_CompactIndexDomain":
        """Return the empty result for the supplied inputs."""
        return cls(())

    @property
    def runs(self) -> tuple[_IndexRun, ...]:
        """Return the runs result for the supplied inputs."""
        return self._runs

    def __len__(self) -> int:
        """Implement the len   operation for the supplied inputs."""
        return self._length

    def __eq__(self, other: object) -> bool:
        """Compare coordinates without allocating an expanded Python sequence."""
        if isinstance(other, _CompactIndexDomain):
            left = tuple((run.start, len(run), run.step) for run in self._runs)
            right = tuple((run.start, len(run), run.step) for run in other._runs)
            if left == right:
                return True
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(left == right for left, right in zip(self, other))
        return NotImplemented

    def complement(self, stop: int) -> "_CompactIndexDomain":
        """Return missing coordinates of a contiguous setup domain [0, stop)."""
        missing: list[_IndexRun] = []
        cursor = 0
        for run in self._runs:
            end = run.start + (len(run) - 1) * run.step + 1
            if end > stop:
                raise ValueError("Coordinate domain exceeds complement bounds")
            if cursor < run.start:
                missing.append(_IndexRun(cursor, run.start))
            if run.step == 2 and run.start + 1 < end:
                missing.append(_IndexRun(run.start + 1, end, 2))
            elif run.step > 2:
                for value in range(run.start, end - 1, run.step):
                    missing.append(_IndexRun(value + 1, min(value + run.step, end)))
            cursor = end
        if cursor < stop:
            missing.append(_IndexRun(cursor, stop))
        return _CompactIndexDomain(missing)

    def __iter__(self) -> Iterator[int]:
        """Implement the iter   operation for the supplied inputs."""
        for run in self._runs:
            yield from range(run.start, run.stop, run.step)

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        """Implement the getitem   operation for the supplied inputs."""
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            return tuple(self[position] for position in range(start, stop, step))
        position = _exact_int(index, name="index")
        if position < 0:
            position += self._length
        if position < 0 or position >= self._length:
            raise IndexError(position)
        run_index = bisect_right(self._prefix, position)
        prior = 0 if run_index == 0 else self._prefix[run_index - 1]
        run = self._runs[run_index]
        return run.start + (position - prior) * run.step

    def __contains__(self, value: object) -> bool:
        """Implement the contains   operation for the supplied inputs."""
        if type(value) is not int:
            return False
        coordinate = int(value)
        # Number of runs is small relative to coordinates; binary search by starts.
        starts = [run.start for run in self._runs]
        position = bisect_right(starts, coordinate) - 1
        if position < 0:
            return False
        run = self._runs[position]
        return coordinate < run.stop and (coordinate - run.start) % run.step == 0

    def to_tensor(self, *, device: Any, dtype: Any = None) -> Any:
        """Return the to tensor result for the supplied inputs."""
        import torch

        resolved_dtype = torch.int64 if dtype is None else dtype
        if not self._runs:
            return torch.empty(0, dtype=resolved_dtype, device=device)
        tensors = [
            torch.arange(run.start, run.stop, run.step, dtype=resolved_dtype, device=device)
            for run in self._runs
        ]
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors)

    def descriptor(self) -> tuple[tuple[int, int, int], ...]:
        """Return the descriptor result for the supplied inputs."""
        return tuple((run.start, run.stop, run.step) for run in self._runs)


def compact_domain(
    value: Sequence[int] | Iterable[_IndexRun | tuple[int, int] | tuple[int, int, int]] | _CompactIndexDomain,
) -> _CompactIndexDomain:
    """Convert sorted coordinates or half-open runs to a compact domain."""

    if isinstance(value, _CompactIndexDomain):
        return value
    values = tuple(value)
    if values and isinstance(values[0], (tuple, _IndexRun)):
        return _CompactIndexDomain(values)
    values = tuple(_exact_int(item, name="index") for item in values)
    if not values:
        return _CompactIndexDomain.empty()
    runs: list[_IndexRun] = []
    start = previous = values[0]
    for item in values[1:]:
        if item <= previous:
            raise ValueError("Index sequences must be sorted and unique")
        if item != previous + 1:
            runs.append(_IndexRun(start, previous + 1))
            start = item
        previous = item
    runs.append(_IndexRun(start, previous + 1))
    return _CompactIndexDomain(runs)


def index_tensor(value: Sequence[int] | _CompactIndexDomain, *, device: Any) -> Any:
    """Materialize a coordinate sequence directly on the requested device."""

    import torch

    if isinstance(value, _CompactIndexDomain):
        return value.to_tensor(device=device)
    values = tuple(_exact_int(item, name="index") for item in value)
    return torch.as_tensor(values, dtype=torch.int64, device=device)


def domains_partition(
    trainable: Sequence[int] | _CompactIndexDomain,
    forced: Sequence[int] | _CompactIndexDomain,
    candidates: Sequence[int] | _CompactIndexDomain,
) -> bool:
    """Validate a disjoint exact partition without per-coordinate Python sets."""

    train = compact_domain(trainable)
    left = compact_domain(forced)
    right = compact_domain(candidates)
    if len(left) + len(right) != len(train):
        return False
    merged = sorted((*left.runs, *right.runs), key=lambda run: run.start)
    if not merged and len(train) == 0:
        return True
    # Workload domains use contiguous step-1 runs. Refuse strided partitions
    # rather than expanding them into an unbounded Python coordinate set.
    if any(run.step != 1 for run in (*train.runs, *merged)):
        return False
    collapsed: list[_IndexRun] = []
    for run in merged:
        if collapsed and run.start < collapsed[-1].stop:
            return False
        if collapsed and run.start == collapsed[-1].stop:
            collapsed[-1] = _IndexRun(collapsed[-1].start, run.stop)
        else:
            collapsed.append(run)
    return tuple(collapsed) == train.runs


__all__ = ["compact_domain", "domains_partition", "index_tensor"]
