"""Current-state audit guards for removed round-two helper scripts."""

from __future__ import annotations

from pathlib import Path


def test_removed_round2_scripts_are_not_active_entrypoints(repository_root: Path) -> None:
    """The current spec has no round-two audit script entrypoint."""

    assert not (repository_root / "scripts" / "audit_round2_alignment.py").exists()
    assert not (repository_root / "scripts" / "qualify_round2_target.py").exists()


def test_gpu_env_readme_does_not_reference_removed_round2_entrypoints(
    repository_root: Path,
) -> None:
    """The GPU guide must not direct users to removed round-two helper scripts."""

    readme = (repository_root / "GPU_env" / "README.md").read_text(encoding="utf-8")

    assert "audit_round2_alignment.py" not in readme
    assert "qualify_round2_target.py" not in readme


def test_current_validation_entrypoints_fail_closed_without_cpu_fallback(
    repository_root: Path,
) -> None:
    """Current validation entrypoints keep explicit CUDA and tool qualification files."""

    assert (repository_root / "scripts" / "qualify_gpu.py").is_file()
    assert not (repository_root / "GPU_env" / "env.toml").exists()
    assert not (repository_root / "GPU_env" / "nsys" / "qualify.toml").exists()
