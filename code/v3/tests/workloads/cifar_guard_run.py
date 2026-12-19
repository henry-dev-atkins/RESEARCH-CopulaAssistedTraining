"""Run guarded CIFAR host tests and check violations after pytest shutdown."""

from __future__ import annotations

import sys

import pytest

import cifar_preparation_guard_plugin as guard


def main() -> int:
    """Return pytest's exit unless any guarded operation was attempted."""
    exit_status = int(pytest.main(sys.argv[1:]))
    print(f"CIFAR post-pytest: pytest_exit={exit_status} unexpected={len(guard._unexpected)} "
          f"events={guard._unexpected}")
    return 1 if guard._unexpected else exit_status


if __name__ == "__main__":
    raise SystemExit(main())
