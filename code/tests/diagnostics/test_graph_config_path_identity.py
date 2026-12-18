"""Graph protocol path identity through the shared parser and runner."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from diagnostics import graph_scaling


@pytest.fixture
def graph_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Create active and lookalike configurations in a private miniature repository."""

    source = graph_scaling.REPO_ROOT / "configs/diagnostics/graph_scaling/graph_closed.toml"
    canonical = source.read_text(encoding="utf-8")
    repo = tmp_path / "repo"
    lookalike = tmp_path / "lookalike"
    relative_dir = Path("configs/diagnostics/graph_scaling")
    for root in (repo, lookalike):
        (root / relative_dir).mkdir(parents=True)
    for name, contents in (
            ("canonical.toml", canonical),
            ("short_steps.toml", canonical.replace("steps = 2048", "steps = 1")),
            ("short_batch.toml", canonical.replace("batch_size = 256", "batch_size = 2")),
            ):
        (repo / relative_dir / name).write_text(contents, encoding="utf-8")
    (lookalike / relative_dir / "short_steps.toml").write_text(
            canonical.replace("steps = 2048", "steps = 1"), encoding="utf-8"
            )
    bounded = repo / "fixtures/bounded.toml"
    bounded.parent.mkdir()
    bounded.write_text(canonical.replace("steps = 2048", "steps = 1"), encoding="utf-8")
    monkeypatch.setattr(graph_scaling, "REPO_ROOT", repo)
    return {"repo": repo, "lookalike": lookalike, "dir": relative_dir, "bounded": bounded}


@pytest.mark.parametrize("name,expected", [
        ("short_steps.toml", "steps = 2048"),
        ("short_batch.toml", "batch_size = 256"),
        ])
@pytest.mark.parametrize("absolute", [False, True])
def test_shared_parser_rejects_active_invalid_paths(
        graph_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
        name: str, expected: str, absolute: bool,
        ) -> None:
    """Reject either invalid protocol value for relative and absolute active paths."""

    monkeypatch.chdir(graph_paths["repo"])
    path = graph_paths["dir"] / name
    if absolute:
        path = graph_paths["repo"] / path
    with pytest.raises(graph_scaling.GraphScalingConfigError, match=expected):
        graph_scaling.load_graph_scaling_config(path)


@pytest.mark.parametrize("absolute", [False, True])
def test_shared_parser_preserves_active_source_path(
        graph_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch, absolute: bool,
        ) -> None:
    """Canonical active configs retain the exact spelling supplied by the caller."""

    monkeypatch.chdir(graph_paths["repo"])
    path = graph_paths["dir"] / "canonical.toml"
    if absolute:
        path = graph_paths["repo"] / path
    config = graph_scaling.load_graph_scaling_config(path)
    assert config.source_config == path
    assert (config.steps, config.batch_size) == (2048, 256)


def test_shared_parser_uses_current_directory_and_resolved_target(
        graph_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A lookalike stays bounded while a relative traversal to the real tree is active."""

    monkeypatch.chdir(graph_paths["lookalike"])
    path = graph_paths["dir"] / "short_steps.toml"
    fixture = Path(__file__).resolve().parents[2] / "tests/fixtures/config/current/graph_scaling/graph_closed.toml"
    for candidate in (path, graph_paths["lookalike"] / path, graph_paths["bounded"], fixture):
        config = graph_scaling.load_graph_scaling_config(candidate)
        assert config.steps == 1
        assert config.source_config == candidate
    active_from_lookalike = Path("..") / "repo" / path
    with pytest.raises(graph_scaling.GraphScalingConfigError, match="steps = 2048"):
        graph_scaling.load_graph_scaling_config(active_from_lookalike)


@pytest.mark.parametrize("name,expected", [
        ("short_steps.toml", "steps = 2048"),
        ("short_batch.toml", "batch_size = 256"),
        ])
def test_runner_rejects_active_invalid_paths_from_other_cwd(
        graph_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
        name: str, expected: str,
        ) -> None:
    """Reject active invalid values before reserving output or launching a worker."""

    monkeypatch.chdir(graph_paths["lookalike"])
    monkeypatch.setattr(graph_scaling, "validate_notebook_output_root", lambda *args, **kwargs: Path("output"))
    def unexpected(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("result boundary reached before validation")
    monkeypatch.setattr(graph_scaling, "result_path", unexpected)
    monkeypatch.setattr(graph_scaling, "reserve_result_directory", unexpected)
    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", unexpected)
    with pytest.raises(graph_scaling.GraphScalingConfigError, match=expected):
        graph_scaling.run_graph_scaling(graph_paths["dir"] / name, "output")


@pytest.mark.parametrize("active", [False, True])
def test_runner_retains_repository_relative_provenance(
        graph_paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch, active: bool,
        ) -> None:
    """Reuse the real runner while preserving relative provenance for both path classes."""

    monkeypatch.chdir(graph_paths["lookalike"])
    source = graph_paths["dir"] / "canonical.toml" if active else Path("fixtures/bounded.toml")
    calls: dict[str, Any] = {}
    validate = graph_scaling.validate_graph_scaling_config
    def validate_spy(*args: Any, **kwargs: Any) -> Any:
        result = validate(*args, **kwargs)
        calls["validated"] = result
        return result
    def replace_spy(config: Any, **changes: Any) -> Any:
        result = replace(config, **changes)
        calls["validated"] = result
        return result
    def result_spy(root: Path, **kwargs: Any) -> Path:
        calls["result_source"] = kwargs["source_config"]
        return Path("existing-result")
    def verify_spy(**kwargs: Any) -> None:
        calls["verified_source"] = kwargs["expected_source_config"]
    def unexpected(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("worker or reservation reached")
    monkeypatch.setattr(graph_scaling, "validate_graph_scaling_config", validate_spy)
    monkeypatch.setattr(graph_scaling, "replace", replace_spy, raising=False)
    monkeypatch.setattr(graph_scaling, "validate_notebook_output_root", lambda *args, **kwargs: Path("output"))
    monkeypatch.setattr(graph_scaling, "result_path", result_spy)
    monkeypatch.setattr(graph_scaling, "_path_is_dir", lambda path: True)
    monkeypatch.setattr(graph_scaling, "_verify_graph_scaling_worker_result", verify_spy)
    monkeypatch.setattr(graph_scaling, "reserve_result_directory", unexpected)
    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", unexpected)
    result = graph_scaling.run_graph_scaling(source, "output")
    assert result == graph_paths["repo"] / "existing-result"
    assert calls["validated"].source_config == source
    assert calls["validated"].steps == (2048 if active else 1)
    assert calls["result_source"] == source
    assert calls["verified_source"] == source.as_posix()
