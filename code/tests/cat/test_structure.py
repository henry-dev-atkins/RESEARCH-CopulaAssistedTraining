"""Reject removed software-framework surfaces."""

from __future__ import annotations

from pathlib import Path


FORBIDDEN_PATHS = (
    "src/cat/architecture.py",
    "src/cat/update_rules.py",
    "src/experiments/monitoring.py",
    "src/experiments/suite.py",
    "src/experiments/registry.py",
    "src/experiments/execution",
)


def test_forbidden_framework_files_are_absent(repository_root: Path) -> None:
    """Keep the repository on the direct ownership model."""
    assert not [path for path in FORBIDDEN_PATHS if (repository_root / path).exists()]


def test_section_9_native_source_names_are_current(repository_root: Path) -> None:
    """Keep active native sources grouped by operation family."""

    cpp_sources = {
        path.name for path in (repository_root / "src/cat/kernels/cpp").glob("*.cpp")
    }
    cuda_sources = {
        path.name for path in (repository_root / "src/cat/kernels/cuda").glob("*.cu")
    }

    assert cpp_sources == {
        "bindings.cpp",
        "selection.cpp",
        "exact_linear.cpp",
        "exact_convolution.cpp",
        "exact_pooling.cpp",
        "exact_batchnorm.cpp",
        "exact_attention.cpp",
        "exact_moe.cpp",
        "exact_dropout.cpp",
        "exact_embedding.cpp",
        "exact_residual.cpp",
        "estimation.cpp",
        "optimisation.cpp",
        "observation.cpp",
        "verification.cpp",
        "graph_scaling.cpp",
    }
    assert cuda_sources == {
        "selection.cu",
        "exact_acquisition.cu",
        "estimation.cu",
        "optimisation.cu",
        "observation.cu",
        "graph_scaling.cu",
    }
