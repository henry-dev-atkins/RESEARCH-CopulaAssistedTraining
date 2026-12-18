"""Check the bounded CIFAR-10 ResNet-18 reference condition."""

import tomllib
from pathlib import Path


def test_cifar10_resnet18_bounded_reference_reaches_sparse_selection() -> None:
    """Keep the paper condition while allowing a step after its full-active warmup."""

    root = Path("configs")
    bounded_path = root / "test-suite/cifar10_resnet18/reference_condition/experiment.toml"
    paper_path = root / "paper-suite/cifar10_resnet18/cat_ar0p1_lre_max_var_gradient_cpp/seed0/experiment.toml"
    bounded = tomllib.loads(bounded_path.read_text(encoding="utf-8"))
    paper = tomllib.loads(paper_path.read_text(encoding="utf-8"))

    assert bounded["CAT"] == paper["CAT"]
    assert bounded["CAT"]["warmup_steps"] == 32
    assert bounded["training"]["max_steps"] > bounded["CAT"]["warmup_steps"]
    for section in ("data", "model", "optimizer", "use_case"):
        assert bounded[section] == paper[section]
    assert bounded["experiment"]["seed"] == paper["experiment"]["seed"] == 0
    assert bounded["experiment"]["device"] == paper["experiment"]["device"]
    for key in ("epochs", "loss", "allow_tf32", "deterministic_algorithms", "precision"):
        assert bounded["training"][key] == paper["training"][key]
