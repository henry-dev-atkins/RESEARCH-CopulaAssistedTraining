"""Check bounded vision epoch validation against the fixed paper horizon."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from cat.common import CATConfigurationError
from experiments.config import (
    ConfigError, _source_allows_bounded_horizon, load_toml, resolve_extends,
    validate_resolved_config,
)
from experiments.workloads.movielens import _require_movielens_config


VISION_HORIZONS = [
    ("linear_mnist", 10), ("fashion_linear", 20), ("mnist_mlp", 20),
    ("fashion_mlp", 20), ("mnist_convnet", 10), ("fashion_convnet", 20),
    ("cifar10_resnet18", 100),
]


@pytest.mark.parametrize("family,horizon", VISION_HORIZONS)
@pytest.mark.parametrize("route", ["baseline_torch", "baseline_cpp", "reference_condition"])
def test_bounded_vision_accepts_shorter_epochs(family: str, horizon: int, route: str) -> None:
    """Test and diagnostic configurations retain their route with fewer epochs."""
    path = Path("configs/test-suite") / family / route / "experiment.toml"
    document: dict[str, Any] = deepcopy(dict(resolve_extends(path, load_toml(path))))
    document["training"]["epochs"] = horizon - 1
    config = validate_resolved_config(document, source_config=path)
    assert config.training.epochs == horizon - 1


@pytest.mark.parametrize("family,horizon", VISION_HORIZONS)
@pytest.mark.parametrize("route", ["baseline_torch", "baseline_cpp", "cat_ar0p1_lre_random_gradient_cpp"])
def test_vision_horizon_rejects_unbounded_and_oversized_changes(family: str, horizon: int, route: str) -> None:
    """Paper configurations stay fixed and bounded horizons cannot exceed the paper horizon."""
    paper = Path("configs/paper-suite") / family / route / "seed0/experiment.toml"
    test = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    document: dict[str, Any] = deepcopy(dict(resolve_extends(paper, load_toml(paper))))
    assert validate_resolved_config(document, source_config=paper).training.epochs == horizon
    document["training"]["epochs"] = horizon - 1
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config=paper)
    document["training"]["epochs"] = horizon + 1
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config=test)
    document["training"]["epochs"] = 0
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config=test)


@pytest.mark.parametrize("family,horizon", VISION_HORIZONS)
def test_nested_bounded_root_cannot_shorten_paper_horizon(family: str, horizon: int) -> None:
    paper = Path("configs/paper-suite") / family / "baseline_torch/seed0/experiment.toml"
    document = deepcopy(dict(resolve_extends(paper, load_toml(paper))))
    document["training"]["epochs"] = horizon - 1
    impostor = Path("configs/paper-suite/configs/test-suite/experiment.toml")
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config=impostor)


@pytest.mark.parametrize("source,expected", [
    ("configs/test-suite/example/experiment.toml", True),
    ("configs/diagnostics/example/experiment.toml", True),
    ("configs/paper-suite/configs/test-suite/experiment.toml", False),
    ("other/configs/diagnostics/experiment.toml", False),
    ("configs/test-suite-extra/experiment.toml", False),
    ("configs/test-suite/../paper-suite/experiment.toml", False),
])
def test_bounded_roots_are_exact(source: str, expected: bool) -> None:
    assert _source_allows_bounded_horizon(source) is expected


def test_absolute_bounded_root_must_belong_to_repository() -> None:
    root = Path(__file__).resolve().parents[2]
    assert _source_allows_bounded_horizon(root / "configs/test-suite/example/experiment.toml")
    assert not _source_allows_bounded_horizon(root.parent / "other/configs/test-suite/experiment.toml")


def test_bounded_root_rejects_resolved_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[2]
    source = root / "configs/test-suite/link/experiment.toml"
    original_resolve = Path.resolve

    def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        if path == source:
            return root / "configs/paper-suite/experiment.toml"
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    assert not _source_allows_bounded_horizon(source)


@pytest.mark.parametrize("directory", [".", "src"])
@pytest.mark.parametrize("family,horizon", VISION_HORIZONS)
def test_vision_relative_source_is_independent_of_cwd(
        monkeypatch: pytest.MonkeyPatch, directory: str, family: str, horizon: int,
        ) -> None:
    """Validate the runner's repository-relative source from different directories."""
    root = Path(__file__).resolve().parents[2]
    source = Path("configs/test-suite") / family / "baseline_torch/experiment.toml"
    absolute = root / source
    document = deepcopy(dict(resolve_extends(absolute, load_toml(absolute))))
    document["training"]["epochs"] = horizon - 1
    monkeypatch.chdir(root / directory)
    assert validate_resolved_config(document, source_config=source).training.epochs == horizon - 1
    assert validate_resolved_config(document, source_config=absolute).training.epochs == horizon - 1
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config="configs/paper-suite/configs/test-suite/experiment.toml")


@pytest.mark.parametrize("directory", [".", "src"])
@pytest.mark.parametrize("source", [
    "configs/test-suite/movielens_dlrm/reference_condition/experiment.toml",
    "configs/diagnostics/movielens_dlrm_zero_33_sparse_boundary_seed1_evaluation_current/experiment.toml",
])
def test_movielens_relative_source_is_independent_of_cwd(
        monkeypatch: pytest.MonkeyPatch, directory: str, source: str,
        ) -> None:
    """The shared workload check uses the same repository-relative identity."""
    root = Path(__file__).resolve().parents[2]
    absolute = root / source
    document = deepcopy(dict(resolve_extends(absolute, load_toml(absolute))))
    document["training"].update(epochs=1, max_steps=0)
    monkeypatch.chdir(root / directory)
    for identity in (source, absolute):
        _require_movielens_config(validate_resolved_config(document, source_config=identity))
    with pytest.raises(ConfigError, match="training.epochs"):
        validate_resolved_config(document, source_config="configs/paper-suite/movielens/experiment.toml")


@pytest.mark.parametrize("directory", [".", "src"])
@pytest.mark.parametrize("source", [
    "configs/paper-suite/configs/test-suite/experiment.toml",
    "other/configs/diagnostics/experiment.toml",
    "configs/test-suite/../paper-suite/experiment.toml",
])
def test_hostile_source_stays_unbounded_across_cwd(
        monkeypatch: pytest.MonkeyPatch, directory: str, source: str,
        ) -> None:
    """Reject path impersonation and traversal from each caller directory."""
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root / directory)
    assert not _source_allows_bounded_horizon(source)
