"""Graph-scaling diagnostics must stay outside ordinary training routes."""

from __future__ import annotations

import inspect
import tomllib
from pathlib import Path

import pytest

from experiments import runner
from experiments.runner import ConfigError, validate_resolved_config

BASELINE = Path("configs/test-suite/linear_mnist/baseline_torch/experiment.toml")


OLD_ROUTE_TERMS = (
    "build_" + "graph_closed_workload",
    "graph_" + "control",
    "mask_" + "after_backward",
    "full_" + "backward",
)


def _ordinary_graph_document(control_kind: str) -> dict[str, object]:
    """Return one old ordinary graph-scaling document shape.

    Args:
        control_kind: Old ordinary control kind.

    Returns:
        Schema-1.1 document that must be rejected before execution.
    """

    return {
        "control": {"kind": control_kind},
        "data": {
            "batch_size": 256,
            "dataset": "synthetic_16expert",
            "eval_batch_size": 512,
            "num_workers": 4,
            "pin_memory": True,
            "prepared_manifest": "data/manifest.json",
            "root": "data",
        },
        "experiment": {"device": "cuda", "name": "old_graph_route", "seed": 0},
        "model": {
            "activation": "gelu_exact",
            "bias": True,
            "hidden_dims": [128],
            "input_dim": 64,
            "name": "graph_closed_16expert",
            "output_dim": 64,
        },
        "optimizer": {
            "grad_clip_scope": "none",
            "weight_decay_mode": "none",
            "weight_decay_scope": "none",
        },
        "training": {
            "allow_tf32": False,
            "deterministic_algorithms": False,
            "epochs": 1,
            "grad_clip_norm": 0.0,
            "learning_rate": 0.001,
            "loss": "mean_squared_error",
            "max_steps": 1,
            "update_rule": "sgd",
            "validation_max_batches": 0,
            "weight_decay": 0.0,
            "lr_schedule": {"kind": "constant"},
            "precision": {"policy": "fp32"},
        },
        "use_case": {
            "name": "graph_closed_16expert",
            "protocol_id": "graph_closed_16expert",
        },
    }


def test_runner_source_has_no_executable_graph_scaling_route() -> None:
    """Reject the old ordinary graph-scaling dispatch surface."""

    source = inspect.getsource(runner)

    for term in OLD_ROUTE_TERMS:
        assert term not in source


@pytest.mark.parametrize("control_kind", ("full_backward", "mask_after_backward"))
def test_ordinary_config_validation_rejects_old_graph_controls(control_kind: str) -> None:
    """Old graph controls cannot enter ordinary config validation."""

    document = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    document["control"]["kind"] = control_kind

    with pytest.raises(ConfigError, match="unsupported control.kind"):
        validate_resolved_config(
            document,
            source_config=BASELINE,
        )


def test_ordinary_config_validation_rejects_old_graph_protocol() -> None:
    """The old graph protocol is no longer an ordinary use case."""

    document = _ordinary_graph_document("baseline_torch")

    with pytest.raises(ConfigError, match="unsupported use_case/protocol_id pair"):
        validate_resolved_config(
            document,
            source_config=Path("configs/test-suite/graph/experiment.toml"),
        )


def test_active_configs_contain_no_old_graph_scaling_ordinary_tomls(
    repository_root: Path,
) -> None:
    """Scan active configs for old ordinary graph-scaling TOMLs."""

    matches: list[str] = []
    for path in (repository_root / "configs" / "test-suite").rglob("*.toml"):
        text = path.read_text(encoding="utf-8")
        if "graph_closed_16expert" in text:
            matches.append(path.relative_to(repository_root).as_posix())
        elif 'kind = "full_backward"' in text:
            matches.append(path.relative_to(repository_root).as_posix())
        elif 'kind = "mask_after_backward"' in text:
            matches.append(path.relative_to(repository_root).as_posix())

    assert matches == []


def test_archived_graph_configs_are_outside_active_inventory(repository_root: Path) -> None:
    """Archived old configs must stay outside the active config tree."""

    archive_root = repository_root / "archive" / "ws005_graph_scaling_ordinary_configs"
    if not archive_root.exists():
        return
    archived = list(archive_root.rglob("*.toml"))

    assert archived
    assert not any(
        path.relative_to(repository_root).as_posix().startswith("configs/")
        for path in archived
    )


def test_graph_scaling_diagnostic_configs_are_closed(repository_root: Path) -> None:
    """Committed diagnostic configs use the closed graph-scaling shape."""

    root = repository_root / "configs" / "diagnostics" / "graph_scaling"
    for algorithm in ("full_backward", "mask_after_backward", "graph_closed"):
        document = tomllib.loads((root / f"{algorithm}.toml").read_text(encoding="utf-8"))

        assert set(document) == {"experiment", "diagnostic", "graph_scaling"}
        assert document["diagnostic"] == {"kind": "graph_scaling"}
        assert document["graph_scaling"]["algorithm"] == algorithm
