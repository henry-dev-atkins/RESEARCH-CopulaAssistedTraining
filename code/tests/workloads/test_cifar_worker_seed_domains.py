"""Host checks for standard CIFAR worker seed domains."""

import os
import random
from types import SimpleNamespace

import pytest
import torch

from cat.common import derive_seed
from experiments.workloads import _reference, cifar10


@pytest.mark.parametrize("root_seed", [0, 123])
@pytest.mark.parametrize("deterministic", [False, True])
def test_worker_seed_domains(root_seed: int, deterministic: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check CPU RNG state, recorded device seed and deterministic workspace policy."""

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
    monkeypatch.setattr(cifar10, "set_backend_precision_policy", precision.append, raising=False)
    monkeypatch.setattr(_reference, "set_backend_precision_policy", precision.append)
    try:
        cifar10._seed_process(config)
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


def test_public_builder_seeds_worker_before_device_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the standard builder through real seeding before CUDA setup."""

    root_seed = 123
    config = SimpleNamespace(
                            experiment=SimpleNamespace(seed=root_seed),
                            training=SimpleNamespace(allow_tf32=False, deterministic_algorithms=False),
                            )
    device_seeds: list[int] = []
    reached: list[object] = []
    seed_process = cifar10._seed_process

    def observe_seed(config: object) -> None:
        """Record the builder call and forward to the real seeding function."""

        reached.append(config)
        seed_process(config)

    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    monkeypatch.setattr(cifar10, "_require_cifar10_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(cifar10, "_seed_process", observe_seed)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", device_seeds.append)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda value: None)
    monkeypatch.setattr(cifar10, "set_backend_precision_policy", lambda value: None, raising=False)
    monkeypatch.setattr(_reference, "set_backend_precision_policy", lambda value: None)
    try:
        with pytest.raises(cifar10.CATConfigurationError, match="require CUDA"):
            cifar10.build_cifar10_workload(config)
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
