"""Graph parent behaviour when worker cleanup is unknown."""

from pathlib import Path

import pytest

from diagnostics import graph_scaling
from experiments.subprocess_control import BoundedSubprocessCleanupError


def test_unknown_cleanup_preserves_graph_result(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        ) -> None:
    """Keep the original error and worker-accessible files when cleanup is unknown."""

    repository = tmp_path / "repo"
    config = repository / "configs" / "graph.toml"
    config.parent.mkdir(parents=True)
    config.write_bytes(Path("tests/fixtures/config/current/graph_scaling/graph_closed.toml").read_bytes())
    notebook = repository / "notebooks" / "graph.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(graph_scaling, "REPO_ROOT", repository)
    original = BoundedSubprocessCleanupError("worker cleanup is unknown")
    observed: dict[str, object] = {}

    def fail_launch(**kwargs: object) -> None:
        """Record the worker-visible files and report unknown cleanup."""
        result = kwargs["result_dir"]
        assert isinstance(result, Path)
        (result / "steps.jsonl").write_bytes(b'partial worker output\n')
        observed["result"] = result
        observed["files"] = {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()}
        raise original

    monkeypatch.setattr(graph_scaling, "_launch_graph_scaling_worker", fail_launch)
    with pytest.raises(BoundedSubprocessCleanupError) as caught:
        graph_scaling.run_graph_scaling("configs/graph.toml", "outputs/notebooks/graph")

    assert caught.value is original
    result = observed["result"]
    assert isinstance(result, Path)
    assert {path.name: path.read_bytes() for path in result.iterdir() if path.is_file()} == observed["files"]
