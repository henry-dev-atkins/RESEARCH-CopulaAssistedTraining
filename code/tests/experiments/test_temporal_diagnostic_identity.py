"""Option-D temporal/history diagnostic identity conformance."""

from __future__ import annotations

from pathlib import Path

from experiments.config import load_and_validate_config


def test_temporal_and_history_configs_use_closed_diagnostic_subtypes(repository_root: Path) -> None:
    temporal = sorted((repository_root / "configs" / "diagnostics" / "temporal_fill").rglob("*.toml"))
    assert len(temporal) == 18
    for path in temporal:
        config = load_and_validate_config(path)
        assert config.use_case.protocol_id == "mnist_linear"
        assert config.diagnostic.kind == "linear_mnist_temporal_fill"
        assert config.diagnostic.enabled is True

    history = sorted(
        path
        for path in (repository_root / "configs" / "paper-suite" / "linear_mnist").rglob("experiment.toml")
        if any(token in path.as_posix() for token in ("_cyclic_", "history_svd_ridge"))
        and "cat_ar0p1" in path.as_posix()
    )
    assert len(history) == 9
    for path in history:
        config = load_and_validate_config(path)
        assert config.diagnostic.kind == "linear_mnist_history"
        assert config.diagnostic.enabled is True


def test_temporal_diagnostic_kind_is_currently_supported(repository_root: Path) -> None:
    runner = (repository_root / "src" / "experiments" / "runner.py").read_text(encoding="utf-8")
    assert "linear_mnist_temporal_fill" in runner
