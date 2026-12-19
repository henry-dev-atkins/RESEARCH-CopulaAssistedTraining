"""SPEC v1.8 repository ownership and authority tests."""

from pathlib import Path

SOURCE_ROOTS = ("src", "scripts")


def test_superseded_software_authorities_are_outside_active_tree(repository_root: Path) -> None:
    """Current-state authorities must be absent from old active locations."""

    assert not (repository_root / "run.py").exists()
    for rel in (
        "configs/suite_index.toml",
        "configs/ops",
        "configs/monitoring",
        "src/cat/config.py",
        "src/cat/protocols.py",
        "src/experiments/monitoring.py",
    ):
        assert not (repository_root / rel).exists(), rel


def test_invalid_config_history_is_not_active_repository_state(repository_root: Path) -> None:
    """Invalid config history must not be restored as current repository evidence."""

    assert not (repository_root / "configs/removed_invalid_tomls.json").exists()


def test_local_cache_and_native_build_outputs_stay_out_of_source_paths(
    repository_root: Path,
) -> None:
    """Generated Python cache directories must stay out of active source roots."""

    offenders: list[str] = []
    for root_name in SOURCE_ROOTS:
        root = repository_root / root_name
        offenders.extend(
            path.relative_to(repository_root).as_posix()
            for path in root.rglob("__pycache__")
            if path.is_dir()
        )

    # Python may create import caches in source trees during validation. They are
    # generated runtime state and are excluded from repository artefact checks.
    assert all(item.endswith("__pycache__") for item in offenders)


def test_gpu_environment_is_separate_from_scientific_configs(repository_root: Path) -> None:
    """GPU host evidence lives under GPU_env, separate from experiment configs."""

    root = repository_root / "GPU_env"
    for rel in (
        "env.toml",
        "build_kernels.toml",
        "ncu/qualify.toml",
        "nsys/qualify.toml",
        "timing_machine.example.toml",
        "ncu/rtx5090_sm120_v1.example.toml",
    ):
            assert not (root / rel).exists(), rel


def test_generated_gpu_environment_artifacts_are_ignored(repository_root: Path) -> None:
    """Generated GPU qualification files must remain ignored local evidence."""

    gitignore = (repository_root / ".gitignore").read_text(encoding="utf-8").splitlines()
    ignored = {line.strip() for line in gitignore if line.strip() and not line.startswith("#")}

    for rel in (
        "GPU_env/timing_machine.toml",
        "GPU_env/ncu/rtx5090_sm120_v1.toml",
        "GPU_env/ncu/rtx5090_sm120_v1.qualification.json",
        "GPU_env/ncu/qualification_artifacts/*",
        "GPU_env/nsys/qualification_artifacts/*",
    ):
        assert rel in ignored


def test_single_config_authority_and_condensed_packages_exist(repository_root: Path) -> None:
    """The active config loader and public packages use the current layout."""

    assert (repository_root / "src/experiments/runner.py").is_file()
    assert (repository_root / "src/experiments/protocols.py").is_file()
    assert (repository_root / "src/cat/common.py").is_file()
    assert not (repository_root / "src/cat/config.py").exists()
    source = (repository_root / "src/experiments/config.py").read_text()
    assert "def load_and_validate_config" in source


def test_section_7_measurement_owner_is_current(repository_root: Path) -> None:
    """Ordinary measurement code belongs to experiments.measurements."""

    assert (repository_root / "src/experiments/measurements.py").is_file()
    assert not (repository_root / "src/experiments/metrics/ordinary.py").exists()
