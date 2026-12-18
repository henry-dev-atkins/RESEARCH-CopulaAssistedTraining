"""Host accounting checks for linear image softmax recomputation."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from experiments.config import load_and_validate_config
from experiments.workloads import fashion_mnist, mnist
from tests.experiments.test_vision_loaded_data_identity import VerifiedTestLoader


@pytest.mark.parametrize("family", ["linear_mnist", "fashion_linear", "student_mnist49"])
@pytest.mark.parametrize("route", ["baseline", "cpp", "tensor", "dense"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("full", [False, True])
def test_linear_softmax_route_counts(family: str, route: str, batch: int, full: bool) -> None:
    """Count the explicit logit softmax for each actual linear route."""
    if family == "student_mnist49" and route in {"tensor", "dense"}:
        pytest.skip("Student MNIST49 has no tensor or dense CAT route")
    if family == "student_mnist49":
        folder = ("baseline_full_exact" if route == "baseline" else
                  "cat_ar0p1_zero_random_sparse_architectural_linear_row_gradient_cpp")
        path = Path(f"configs/paper-suite/student_mnist49/{folder}/seed0/experiment.toml")
        model = mnist.StudentMNIST49Linear()
    else:
        folder = {"baseline": "baseline_torch", "cpp": "cat_ar0p5_zero_random_gradient_cpp",
                  "tensor": "cat_ar0p1_lre_random_gradient_tensor",
                  "dense": "cat_ar0p1_lre_random_gradient_dense"}[route]
        path = Path(f"configs/paper-suite/{family}/{folder}/seed0/experiment.toml")
        model = mnist.MNISTLinear() if family == "linear_mnist" else fashion_mnist.FashionMNISTLinear()
    config = load_and_validate_config(path)
    ids = tuple(f"linear:linear_row:{index}" for index in range(10))
    width = model.linear.in_features
    runtime = selection = None
    rows = 10
    if route != "baseline":
        rows = 10 if full else 1
        facts = {"retained_rank": 0, "projection_count": 1,
                 "rank_truncation_step_count": 0, "diagonal_projection_counts": (0,)}
        query = {"rescue_count": 0, "eigen_floor_rescue_count": 0, "jitter_retry_count": 0,
                 "rescue_arithmetic_flops": 0, "active_diagonal_clamp_count": 0,
                 "conditional_variance_roundoff_clamp_count": 0, "psd_jitter_used_last": 0.0}
        diagnostics = SimpleNamespace(active_count_device=rows * (width + 1),
                                      selected_unit_ids=ids[:rows], lre_observe_facts=facts,
                                      lre_query_facts=query)
        selection = SimpleNamespace(diagnostics=diagnostics)
        runtime = SimpleNamespace(selector=SimpleNamespace(selection_is_full_active=lambda step: full),
                                  estimator=SimpleNamespace(options=mnist.estimator_options(config),
                                                            settings={"projection_ridge": 1e-6}))
    ledger = mnist._linear_image_flop_provider(
        config=config, model=model, coordinate_count=10 * (width + 1), unit_ids=ids,
        step=0, examples=batch, runtime=runtime, selection=selection, estimate=None)
    recomputation = 39 * batch if route in {"cpp", "tensor"} else 0
    assert ledger.operation_flops["cross_entropy_loss"] == 41 * batch
    assert ledger.operation_flops["cross_entropy_logit_backward"] == 20 * batch
    assert ledger.operation_flops["selected_linear_gradient"] == rows * (2 * batch * width + batch - 1)
    assert ledger.section_flops["exact_values"] == 20 * batch + rows * (2 * batch * width + batch - 1) + recomputation
    assert ledger.step_flops == sum(ledger.section_flops.values()) == sum(ledger.operation_flops.values())


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_fashion_linear_baseline_bound_provider(monkeypatch: pytest.MonkeyPatch, native: bool, batch: int) -> None:
    """Check the real C512/C513 provider without executing training or native code."""
    route = "baseline_cpp" if native else "baseline_torch"
    config = load_and_validate_config(Path(f"configs/test-suite/fashion_linear/{route}/experiment.toml"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mnist, "_seed_process", lambda config: None)
    monkeypatch.setattr(mnist, "_build_model_with_initialisation_stream", lambda factory, root_seed: factory())
    for name in ("empty", "zeros"):
        original = getattr(torch, name)
        def host_allocation(*args: Any, _original: Any = original, **kwargs: Any) -> Any:
            """Keep the builder's setup allocation on the host."""
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _original(*args, **kwargs)
        monkeypatch.setattr(torch, name, host_allocation)
    if native:
        monkeypatch.setattr(mnist, "ensure_lowrank_extension_loaded", lambda *args: None)
        monkeypatch.setattr(mnist, "require_registered_ops", lambda *args: None)
        monkeypatch.setattr(mnist, "build_native_full_control_state", lambda *args, **kwargs:
                            SimpleNamespace(fatal_selector_status=torch.zeros((), dtype=torch.int32),
                                            fatal_estimator_status=torch.zeros((), dtype=torch.int32),
                                            optimizer_applier=object()))
        monkeypatch.setattr(mnist, "_model_applier_provenance", lambda model, owner: {})
    data = (torch.zeros(2, 1, 28, 28), torch.tensor([0, 1]))
    train = VerifiedTestLoader([data])
    workload = mnist.build_linear_image_workload(
        config, dataset_name="FashionMNIST", model_factory=fashion_mnist.FashionMNISTLinear,
        data_builder=lambda config: (train, [data]), allowed_use_cases={"fashion_linear"})
    assert workload.metadata["vision_raw_data_identity"] is train.vision_raw_data_identity
    ledger = workload.step_flops(step=0, examples=batch, runtime=None, selection=None, estimate=None)
    gradient = 10 * (2 * batch * 784 + batch - 1)
    assert ledger.operation_flops["cross_entropy_loss"] == 41 * batch
    assert ledger.operation_flops["cross_entropy_logit_backward"] == 20 * batch
    assert ledger.operation_flops["selected_linear_gradient"] == gradient
    assert ledger.section_flops["exact_values"] == gradient + 20 * batch + (39 * batch if native else 0)
    assert ledger.step_flops == sum(ledger.section_flops.values()) == sum(ledger.operation_flops.values())
