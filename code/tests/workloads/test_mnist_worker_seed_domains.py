"""Host checks for MNIST and Fashion worker seed domains."""

import os
import random
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cat.common import derive_seed
from experiments.workloads import _reference, fashion_mnist, mnist


@pytest.mark.parametrize("root_seed", [0, 123])
@pytest.mark.parametrize("deterministic", [False, True])
def test_worker_seed_domains(root_seed: int, deterministic: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check real host RNG state and recorded device seeds for each root and policy."""

    seeds = {domain: derive_seed(root_seed, domain) for domain in ("python", "torch_cpu", "torch_cuda")}
    assert len({root_seed, *seeds.values()}) == 4
    config = SimpleNamespace(
                            experiment=SimpleNamespace(seed=root_seed),
                            training=SimpleNamespace(allow_tf32=False, deterministic_algorithms=deterministic),
                            )
    device_seeds: list[int] = []
    precision: list[bool] = []
    deterministic_calls: list[bool] = []
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", device_seeds.append)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", deterministic_calls.append)
    monkeypatch.setattr(mnist, "set_backend_precision_policy", precision.append, raising=False)
    monkeypatch.setattr(_reference, "set_backend_precision_policy", precision.append)
    try:
        mnist._seed_process(config)
        actual_python = random.random()
        actual_torch = torch.rand(4)
        workspace_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    finally:
        random.setstate(python_state)
        torch.set_rng_state(torch_state)

    expected_python = random.Random(seeds["python"]).random()
    generator = torch.Generator(device="cpu").manual_seed(seeds["torch_cpu"])
    expected_torch = torch.rand(4, generator=generator)
    assert actual_python == expected_python
    torch.testing.assert_close(actual_torch, expected_torch, rtol=0, atol=0)
    assert device_seeds == [seeds["torch_cuda"]]
    assert precision == [False]
    assert deterministic_calls == [deterministic]
    assert workspace_config == (":4096:8" if deterministic else None)


@pytest.mark.parametrize(
                        ("builder", "name"),
                        [
                            (mnist.build_mnist_workload, "linear_mnist"),
                            (mnist.build_mnist_workload, "mnist_mlp"),
                            (mnist.build_mnist_workload, "mnist_convnet"),
                            (fashion_mnist.build_fashion_mnist_workload, "fashion_linear"),
                            (fashion_mnist.build_fashion_mnist_workload, "fashion_mlp"),
                            (fashion_mnist.build_fashion_mnist_workload, "fashion_convnet"),
                        ],
                        )
def test_public_builder_seeds_worker_before_device_check(
                                                        builder: Callable[..., Any],
                                                        name: str,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        ) -> None:
    """Exercise each public route through real seeding and stop before CUDA setup."""

    root_seed = 123
    config = SimpleNamespace(
                            use_case=SimpleNamespace(name=name),
                            experiment=SimpleNamespace(seed=root_seed),
                            training=SimpleNamespace(allow_tf32=False, deterministic_algorithms=False),
                            )
    device_seeds: list[int] = []
    reached: list[object] = []
    seed_process = mnist._seed_process

    def observe_seed(config: object) -> None:
        """Record the builder call and forward to the real seeding function."""

        reached.append(config)
        seed_process(config)

    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    monkeypatch.setattr(mnist, "_require_linear_image_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist, "_require_vision_image_model_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(mnist, "_seed_process", observe_seed)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", device_seeds.append)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda value: None)
    monkeypatch.setattr(mnist, "set_backend_precision_policy", lambda value: None, raising=False)
    monkeypatch.setattr(_reference, "set_backend_precision_policy", lambda value: None)
    try:
        with pytest.raises(mnist.CATConfigurationError, match="require CUDA"):
            builder(config)
        actual_python = random.random()
        actual_torch = torch.rand(4)
    finally:
        random.setstate(python_state)
        torch.set_rng_state(torch_state)

    expected_python = random.Random(derive_seed(root_seed, "python")).random()
    generator = torch.Generator(device="cpu").manual_seed(derive_seed(root_seed, "torch_cpu"))
    assert reached == [config]
    assert actual_python == expected_python
    torch.testing.assert_close(actual_torch, torch.rand(4, generator=generator), rtol=0, atol=0)
    assert device_seeds == [derive_seed(root_seed, "torch_cuda")]
