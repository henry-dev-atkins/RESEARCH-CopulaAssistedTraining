"""Host source checks for LowRank rescue failure precedence."""

import re
from pathlib import Path


def test_floor_eigensolve_failure_preserves_factorisation_precedence() -> None:
    """The floor failure retains the factorisation history used by the final exit."""

    source = Path("src/cat/kernels/cuda/estimation.cu").read_text(encoding="utf-8")
    assert re.search(r"\bkStatusNoFactorisation\s*=\s*35\s*;", source)
    assert re.search(r"\bkStatusIllConditioned\s*=\s*36\s*;", source)
    solve = source.split("__global__ void solve_small_system_kernel", 1)[1]
    solve = solve.split("__global__ void ", 1)[0]
    floor = re.search(r"if\s*\(!jacobi_eigh\([^;]*?\)\)\s*\{([^{}]*)\}", solve)
    assert floor is not None
    before_floor = solve[:floor.start()]
    assert re.search(r"bool\s+any_factorised\s*=\s*false\s*;", before_floor)
    assert re.search(r"any_factorised\s*=\s*any_factorised\s*\|\|\s*factorised\s*;", before_floor)
    assert len(re.findall(r"\bany_factorised\s*=", before_floor)) == 2
    decision = r"any_factorised\s*\?\s*kStatusIllConditioned\s*:\s*kStatusNoFactorisation"
    assignment = r"\*fatal_estimator_status\s*=\s*" + decision + r"\s*;\s*return\s*;"
    assert re.search(assignment, floor.group(1))
    assert re.search(assignment, solve[floor.end():])
