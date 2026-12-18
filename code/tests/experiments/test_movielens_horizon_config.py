"""Check that MovieLens paper limits retain the full trajectory and validation set."""

from copy import deepcopy
from pathlib import Path

import pytest

from experiments.config import ConfigError, load_toml, resolve_extends, validate_resolved_config


PAPER = Path("configs/paper-suite/movielens_dlrm")
BASELINE = PAPER / "baseline_full_update/seed0/experiment.toml"
CAT = PAPER / "cat_ar0p25_gaussian_lre_random_sparse_architectural_embedding_dimension_tile_none_dense/seed0/experiment.toml"
REFERENCE = Path("configs/test-suite/movielens_dlrm/reference_condition/experiment.toml")
DIAGNOSTIC = Path("configs/diagnostics/movielens_dlrm_zero_33_sparse_boundary_seed1_evaluation_current/experiment.toml")


def document(path: Path) -> dict:
    return deepcopy(dict(resolve_extends(path, load_toml(path))))


@pytest.mark.parametrize("path", [BASELINE, CAT])
@pytest.mark.parametrize("field,value,allowed", [
    ("max_steps", 0, True), ("max_steps", 1, False),
    ("max_steps", 34499, False), ("max_steps", 34500, True),
    ("max_steps", 34501, True), ("validation_max_batches", 0, True),
    ("validation_max_batches", 1, False), ("validation_max_batches", 87, False),
    ("validation_max_batches", 88, True), ("validation_max_batches", 89, True),
])
def test_paper_limit_boundaries(path: Path, field: str, value: int, allowed: bool) -> None:
    config = document(path)
    config["training"][field] = value
    if allowed:
        validate_resolved_config(config, source_config=path)
    else:
        with pytest.raises(ConfigError, match=rf"training\.{field}.*{value}"):
            validate_resolved_config(config, source_config=path)


@pytest.mark.parametrize("steps,batches,bad", [
    (0, 0, None), (34500, 88, None), (34501, 89, None),
    (1, 88, "max_steps"), (34500, 87, "validation_max_batches"),
])
def test_paper_limits_together(steps: int, batches: int, bad: str | None) -> None:
    config = document(BASELINE)
    config["training"].update(max_steps=steps, validation_max_batches=batches)
    if bad is None:
        validate_resolved_config(config, source_config=BASELINE)
    else:
        value = config["training"][bad]
        with pytest.raises(ConfigError, match=rf"training\.{bad}.*{value}"):
            validate_resolved_config(config, source_config=BASELINE)


@pytest.mark.parametrize("epochs", [99, 100, 101])
def test_paper_epochs(epochs: int) -> None:
    config = document(BASELINE)
    config["training"]["epochs"] = epochs
    if epochs == 100:
        validate_resolved_config(config, source_config=BASELINE)
    else:
        with pytest.raises(ConfigError, match=rf"training\.epochs.*{epochs}"):
            validate_resolved_config(config, source_config=BASELINE)


@pytest.mark.parametrize("path", [BASELINE, REFERENCE, DIAGNOSTIC])
@pytest.mark.parametrize("field", ["batch_size", "eval_batch_size"])
def test_batch_sizes_are_fixed(path: Path, field: str) -> None:
    config = document(path)
    config["data"][field] = 128
    with pytest.raises(ConfigError, match=rf"data\.{field}.*128"):
        validate_resolved_config(config, source_config=path)


def test_all_paper_configs() -> None:
    paths = sorted(PAPER.rglob("experiment.toml"))
    assert len(paths) == 18
    for path in paths:
        config = document(path)
        assert config["training"]["epochs"] == 100
        assert config["training"]["max_steps"] == 0
        assert config["training"]["validation_max_batches"] == 0
        validate_resolved_config(config, source_config=path)


def test_movie_lens_learned_lre_uses_full_fixed_rank_capacity() -> None:
    paths = sorted(PAPER.glob("cat_*gaussian_lre*/seed*/experiment.toml"))
    assert len(paths) == 12
    for path in paths:
        config = document(path)
        rank = config["CAT"]["estimator"]["lowrank"]["r_max"]
        assert rank == 31
        assert 2 * rank + 1 < 64
        validate_resolved_config(config, source_config=path)


@pytest.mark.parametrize("path", [REFERENCE, DIAGNOSTIC])
def test_bounded_routes(path: Path) -> None:
    config = document(path)
    if path == REFERENCE:
        assert config["training"]["validation_max_batches"] == 88
        validate_resolved_config(config, source_config=path)
    config["training"].update(epochs=1, max_steps=1, validation_max_batches=1)
    validate_resolved_config(config, source_config=path)
    config["training"]["epochs"] = 101
    with pytest.raises(ConfigError, match=r"training\.epochs.*101"):
        validate_resolved_config(config, source_config=path)


@pytest.mark.parametrize("path", [
    Path("unrelated/experiment.toml"),
    Path("configs/test-suite/../paper-suite/experiment.toml"),
    Path("configs/paper-suite/configs/test-suite/experiment.toml"),
    Path(__file__).resolve().parents[3] / "outside/configs/test-suite/experiment.toml",
])
def test_untrusted_source_cannot_shorten(path: Path) -> None:
    config = document(BASELINE)
    config["training"]["max_steps"] = 1
    with pytest.raises(ConfigError, match=r"training\.max_steps.*1"):
        validate_resolved_config(config, source_config=path)
