"""Closed workload routing and literal support-surface tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.config import load_and_validate_config
from experiments import runner
from experiments.workloads import cifar10, fashion_mnist, mnist

BASELINE_VISION_CASES = (
    (Path("configs/paper-suite/mnist_mlp/baseline_torch/seed0/experiment.toml"), mnist, "build_mnist_workload"),
    (Path("configs/paper-suite/mnist_convnet/baseline_torch/seed0/experiment.toml"), mnist, "build_mnist_workload"),
    (Path("configs/paper-suite/fashion_mlp/baseline_torch/seed0/experiment.toml"), fashion_mnist, "build_fashion_mnist_workload"),
    (Path("configs/paper-suite/fashion_convnet/baseline_torch/seed0/experiment.toml"), fashion_mnist, "build_fashion_mnist_workload"),
)


def test_supported_non_linear_config_passes_before_workload_construction() -> None:
    config = load_and_validate_config(
        Path("configs/test-suite/fashion_mlp/reference_condition/experiment.toml")
    )
    assert config.use_case.protocol_id == "fashion_mlp"
    assert config.cat is not None
    assert config.control is None


def test_evaluation_only_heldout_route_does_not_use_ordinary_workload_builder() -> None:
    config = load_and_validate_config(
        Path("configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml")
    )
    assert config.diagnostic is not None
    assert config.diagnostic.kind == "heldout_gradient"
    # The runner selects the dedicated diagnostic path before ordinary construction.
    assert runner._is_heldout_gradient(config) is True


@pytest.mark.parametrize(("path", "module", "builder_name"), BASELINE_VISION_CASES)
def test_baseline_torch_vision_configs_route_to_module_builders(
    path: Path,
    module: object,
    builder_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_and_validate_config(path)
    sentinel = object()
    assert config.control.kind == "baseline_torch"
    assert config.cat is None
    monkeypatch.setattr(module, builder_name, lambda routed: sentinel)
    assert runner._build_workload(config) is sentinel


def test_claim_bearing_families_have_active_baseline_cpp_rows() -> None:
    families = (
        "mnist_mlp",
        "mnist_convnet",
        "fashion_mlp",
        "fashion_convnet",
        "cifar10_resnet18",
        "cifar10_kd",
        "cifar10_loss_sampling",
        "transformer_wikitext2",
        "moe_wikitext2",
    )
    for family in families:
        rows = list((Path("configs/paper-suite") / family).rglob("*.toml"))
        native_controls = [
            path for path in rows if 'kind = "baseline_cpp"' in path.read_text(encoding="utf-8")
        ]
        assert native_controls, family
        assert all('compute_level = "cpp_kernel"' in path.read_text(encoding="utf-8") for path in native_controls)


def test_public_workload_modules_own_expected_builders() -> None:
    assert callable(cifar10.build_cifar10_workload)
    assert callable(mnist.build_mnist_workload)
    assert callable(fashion_mnist.build_fashion_mnist_workload)
