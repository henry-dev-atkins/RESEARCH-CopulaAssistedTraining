"""Source-level checks for low-rank observation coefficient rounding."""

from pathlib import Path
import re


def test_projected_coefficients_are_rounded_before_candidate_product() -> None:
    """Check the projector conversion and the order of its shared-workspace consumers."""

    source_path = Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/observation.cu"
    source = source_path.read_text(encoding="utf-8")
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    projector = source.split("__global__ void project_core_kernel(", 1)[1].split(
                        "__global__ void validate_core_products_kernel(", 1)[0]
    assignment = re.search(r"coefficients\s*\[\s*row\s*\*\s*r_max\s*\+\s*out_col\s*\]\s*=\s*([^;]+);", projector)
    assert assignment is not None
    assert re.search(
                    r"__double2float_rn\s*\(\s*eigenvectors\s*\[\s*row\s*\*\s*k\s*\+\s*eig_col\s*\]\s*\*\s*scale\s*\)",
                    assignment.group(1),
                    )

    candidate = source.split("__global__ void form_projected_candidate_kernel(", 1)[1].split(
                        "__global__ void compact_post_cast_candidate_kernel(", 1)[0]
    assert re.search(r"coefficients\s*\[\s*basis\s*\*\s*r_max\s*\+\s*col\s*\]", candidate)
    projector_launch = re.search(r"project_core_kernel\s*<<<.*?>>>\s*\((.*?)\);", source, re.DOTALL)
    candidate_launch = re.search(r"form_projected_candidate_kernel\s*<<<.*?>>>\s*\((.*?)\);", source, re.DOTALL)
    assert projector_launch is not None and candidate_launch is not None
    assert "ws.coefficients" in projector_launch.group(1)
    assert "ws.coefficients" in candidate_launch.group(1)
    assert projector_launch.start() < candidate_launch.start()
