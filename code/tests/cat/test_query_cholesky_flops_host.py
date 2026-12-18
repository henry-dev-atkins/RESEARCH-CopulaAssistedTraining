"""Source-level regression for the native query Cholesky ledger."""

from pathlib import Path
import re


def test_query_cholesky_formula_is_not_linear_shortcut() -> None:
    """Reject the known linear shortcut in the query FLOP ledger."""

    path = Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/estimation.cu"
    source = path.read_text(encoding="utf-8")
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    ledger = source.split("__global__ void record_query_flops_kernel(", 1)[1].split(
                        "__device__ bool cholesky_factor(", 1)[0]

    assert not re.search(r"checked_query_product\s*\(\s*r\s*-\s*1\s*,\s*3\s*,", ledger)


def test_query_cholesky_zero_attempt_guards_formula() -> None:
    """The zero-attempt guard encloses the formula without skipping the ledger."""

    path = Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/estimation.cu"
    source = path.read_text(encoding="utf-8")
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    ledger = source.split("__global__ void record_query_flops_kernel(", 1)[1].split(
                        "__global__ void lowrank_query_checked_add_probe_kernel(", 1)[0]
    guard = re.search(r"if\s*\(\s*cholesky_attempts\s*!=\s*0\s*\)\s*\{", ledger)
    assert guard is not None
    depth = 1
    end = guard.end()
    while end < len(ledger) and depth:
        if ledger[end] == "{":
            depth += 1
        elif ledger[end] == "}":
            depth -= 1
        end += 1
    assert depth == 0
    guarded = ledger[guard.end():end - 1]
    after = ledger[end:]
    assert "checked_query_product(first, second" in guarded
    assert "checked_query_product(product, third" in guarded
    assert re.search(r"checked_query_add_product\s*\(\s*&total\s*,\s*cholesky\s*,\s*cholesky_attempts", after)
    assert "kFactJitterDiagonalUpdates" in after
