"""Check bounded CIFAR CAT conditions reach a post-warmup batch."""

from pathlib import Path

import pytest

from experiments.config import load_and_validate_config, load_toml
from experiments.workloads.cifar10 import _EpochAwareDataLoader, _EpochBatchPlan, _EpochIndexedDataset


CONDITIONS = (
    ("cifar10_kd", "kd_cat_ar0p1_lre_random_gradient_cpp"),
    ("cifar10_loss_sampling", "loss_prioritised_sampler_cat_ar0p1_lre_random_gradient_cpp"),
)


@pytest.mark.parametrize(("workload", "paper_condition"), CONDITIONS)
def test_bounded_condition_reaches_sparse_step_and_matches_selected_paper_fields(
    repository_root: Path, workload: str, paper_condition: str
) -> None:
    bounded_path = repository_root / "configs" / "test-suite" / workload / "reference_condition" / "experiment.toml"
    load_and_validate_config(bounded_path)
    bounded = load_toml(bounded_path)
    paper = load_toml(repository_root / "configs" / "paper-suite" / workload / paper_condition / "seed0" / "experiment.toml")

    assert bounded["CAT"] == paper["CAT"]
    assert bounded["experiment"]["seed"] == paper["experiment"]["seed"]
    assert bounded["experiment"]["device"] == paper["experiment"]["device"]
    for section in ("model", "optimizer", "protocol", "use_case"):
        assert bounded[section] == paper[section]
    assert {k: v for k, v in bounded["data"].items() if k != "subset"} == paper["data"]
    assert {k: v for k, v in bounded["training"].items() if k not in {"max_steps", "validation_max_batches"}} == {
        k: v for k, v in paper["training"].items() if k not in {"max_steps", "validation_max_batches"}
    }

    warmup = bounded["CAT"]["warmup_steps"]
    max_steps = bounded["training"]["max_steps"]
    assert max_steps > warmup

    if workload == "cifar10_kd":
        count = bounded["data"]["subset"]["train_examples"]
        dataset = _EpochIndexedDataset(
            [(index, 0) for index in range(count)],
            lambda image, **kwargs: image,
            indices=range(count),
        )
        loader = _EpochAwareDataLoader(
            dataset,
            batch_size=bounded["data"]["batch_size"],
            drop_last=False,
            num_workers=0,
            root_seed=bounded["experiment"]["seed"],
            order_domain="cifar10_train",
        )
    else:
        loader = _EpochBatchPlan(
            draws_per_epoch=bounded["protocol"]["draws_per_epoch"],
            batch_size=bounded["data"]["batch_size"],
        )
    batches = 0
    for _ in range(bounded["training"]["epochs"]):
        for _batch in loader:
            batches += 1
            if batches == max_steps:
                break
        if batches == max_steps:
            break
    assert batches == max_steps
