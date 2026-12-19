"""Source-level regression for the low-rank query symmetry check."""

from pathlib import Path
import re


def test_symmetry_rejects_pairwise_shortcut() -> None:
    """Reject the pairwise tolerance shortcut for a whole-matrix contract."""

    path = Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/estimation.cu"
    source = path.read_text(encoding="utf-8")
    kernel = source.split("__global__ void validate_and_symmetrise_query_matrix_kernel(", 1)[1].split(
                        "__global__ void copy_condition_matrix_kernel(", 1)[0]
    assert "fabs(lhs - rhs_sym) > symmetry_atol + reference_rtol * norm" not in kernel


def test_query_symmetry_checks_full_matrix_before_writing() -> None:
    """Require a complete read pass and failure decision before matrix writes."""

    path = Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/estimation.cu"
    source = path.read_text(encoding="utf-8")
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    kernel = source.split("__global__ void validate_and_symmetrise_query_matrix_kernel(", 1)[1].split(
                        "__global__ void copy_condition_matrix_kernel(", 1)[0]

    first_loop = re.search(r"for\s*\(\s*long long\s+row\s*=\s*0\s*;[^)]*\)\s*\{", kernel)
    assert first_loop is not None
    depth = 1
    end = first_loop.end()
    while depth and end < len(kernel):
        if kernel[end] == "{":
            depth += 1
        elif kernel[end] == "}":
            depth -= 1
        end += 1
    assert depth == 0
    read_pass = kernel[first_loop.start():end]
    assert re.search(r"for\s*\(\s*long long\s+col\s*=\s*0\s*;", read_pass)
    assert "matrix[row * r_max + col]" in read_pass
    assert "matrix[col * r_max + row]" in read_pass
    assignment = re.search(r"\bmatrix\s*\[[^\]]+\]\s*=(?!=)", kernel)
    assert assignment is not None
    decision = kernel.find("kStatusSymmetryFailure", end)
    assert end <= decision < assignment.start()
    assert "symmetry_atol" in kernel[end:decision]
    assert "reference_rtol" in kernel[end:decision]
    assert not re.search(r"\bmatrix\s*\[[^\]]+\]\s*=(?!=)", kernel[:decision])
