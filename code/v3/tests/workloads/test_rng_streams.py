"""Private NumPy RNG stream tests for workload setup code."""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import pytest


def _config() -> SimpleNamespace:
    """Return the minimal config shape needed by seed helpers."""

    return SimpleNamespace(
        experiment=SimpleNamespace(seed=0),
        training=SimpleNamespace(
            allow_tf32=False,
            deterministic_algorithms=False,
        ),
    )


def test_lowrank_flop_helpers_reject_malformed_configuration_without_a_rank_fallback() -> None:
    """Malformed LowRank settings must fail instead of using rank 16."""
    from experiments.workloads import cifar10, glue, mnist, wikitext2
    from cat.common import CATConfigurationError

    config = SimpleNamespace(
        cat=SimpleNamespace(
            estimator={"name": "lowrank_diagonal", "lowrank": "invalid"}
        )
    )
    for helper in (
        mnist._cat_rank,
        cifar10._cifar_rank,
        glue._glue_rank,
        wikitext2._wikitext_rank,
    ):
        with pytest.raises(CATConfigurationError, match="must be a table"):
            helper(config)


def test_reference_seed_process_does_not_seed_numpy_global_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`seed_numpy` means private streams are controlled."""

    np = pytest.importorskip("numpy")
    from experiments.workloads import _reference

    monkeypatch.setattr(
        np.random,
        "seed",
        lambda *_args, **_kwargs: pytest.fail("np.random.seed was called"),
    )

    _reference.seed_process(_config())


def test_reference_seed_process_sets_cuda_determinism_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deterministic CUDA runs provide the cuBLAS workspace before seeding."""

    from experiments.workloads import _reference

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    config = _config()
    config.training.deterministic_algorithms = True
    previous = _reference.torch.are_deterministic_algorithms_enabled()

    try:
        _reference.seed_process(config)
    finally:
        _reference.torch.use_deterministic_algorithms(previous)

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_seed_process_rejects_conflicting_cublas_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A conflicting deterministic CUDA workspace fails before backend setup."""

    from cat.common import CATConfigurationError
    from experiments.workloads import _reference

    config = _config()
    config.training.deterministic_algorithms = True
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setattr(_reference.torch, "use_deterministic_algorithms", lambda *_: pytest.fail("backend setup ran"))
    with pytest.raises(CATConfigurationError, match="conflicts"):
        _reference.seed_process(config)


def test_reference_seed_process_disables_cudnn_tf32_for_fp32_routes() -> None:
    """The configured FP32 policy must reach the current cuDNN convolution API."""

    from experiments.workloads import _reference

    if not _reference.torch.cuda.is_available():
        pytest.skip("CUDA is required for the cuDNN precision policy check")
    convolution = getattr(_reference.torch.backends.cudnn, "conv", None)
    if convolution is None or not hasattr(convolution, "fp32_precision"):
        pytest.fail("the installed PyTorch cuDNN API has no convolution precision policy")
    previous = convolution.fp32_precision
    previous_global = _reference.torch.backends.cudnn.fp32_precision
    try:
        _reference.seed_process(_config())
        assert convolution.fp32_precision == "ieee"
        assert _reference.torch.backends.cudnn.fp32_precision == "ieee"
    finally:
        convolution.fp32_precision = previous
        _reference.torch.backends.cudnn.fp32_precision = previous_global


def test_synthetic_numpy_rng_uses_shared_private_generator() -> None:
    """Synthetic workloads use the common private PCG64 helper."""

    from cat.common import derive_seed
    from experiments.workloads.synthetic import _numpy_rng

    np = pytest.importorskip("numpy")

    generator = _numpy_rng(0, "synthetic_update", 1, 2)

    assert isinstance(generator.bit_generator, np.random.PCG64)
    assert generator.bit_generator.state == np.random.PCG64(
        derive_seed(0, "synthetic_update", 1, 2)
    ).state


def test_stochastic_consumers_use_the_experiment_root_seed() -> None:
    """Dataloader, dropout, selector, estimator and model routes share one root seed."""
    from cat.estimators.base import build_estimator
    from cat.selectors.base import SelectorEngine
    from cat import step as cat_step_module
    import experiments.workloads as workload_base
    from experiments.workloads import cifar10, glue, mnist, movielens, quantum, synthetic, wikitext2

    workload_sources = "\n".join(
        inspect.getsource(module)
        for module in (cifar10, glue, mnist, movielens, quantum, synthetic, wikitext2)
    )
    assert "seed_offset" not in workload_sources
    assert "initialisation_seed" not in workload_sources
    assert "root_seed" in workload_sources
    assert "root_seed" in inspect.signature(workload_base.StepSeededDropout).parameters
    assert "root_seed" in inspect.signature(SelectorEngine).parameters
    assert "seed" in inspect.signature(build_estimator).parameters
    assert "seed=options.seed" in inspect.getsource(cat_step_module.build_cat_step)
    assert "derive_seed(int(root_seed), \"model_initialisation\")" in workload_sources


def test_vision_builders_scope_model_initialisation_to_its_child_stream() -> None:
    """Vision builders must isolate module initialisation from the root stream."""

    from experiments.workloads import cifar10, mnist

    sources = (
        inspect.getsource(mnist.build_vision_image_workload),
        inspect.getsource(mnist.build_linear_image_workload),
        inspect.getsource(cifar10.build_cifar10_workload),
    )
    assert all("_build_model_with_initialisation_stream" in source for source in sources[:2])
    assert "torch.random.fork_rng" in sources[2]
    helper_source = inspect.getsource(mnist._build_model_with_initialisation_stream)
    assert "torch.random.fork_rng" in helper_source
    assert '"model_initialisation"' in helper_source


def test_local_generator_consumers_do_not_advance_shared_streams() -> None:
    """Per-example, epoch and synthetic draws use owned generators and domains."""
    from experiments.workloads import cifar10, mnist, synthetic, wikitext2

    sources = (
        inspect.getsource(cifar10._SeededCIFAR10TrainTransform.__call__),
        inspect.getsource(cifar10._EpochAwareDataLoader.__iter__),
        inspect.getsource(mnist._EpochSeededLinearImageLoader.__iter__),
        inspect.getsource(wikitext2._EpochSeededLoader.__iter__),
        inspect.getsource(synthetic.SyntheticUpdateTarget64.__init__),
    )
    source = "\n".join(sources)
    assert source.count("torch.Generator") >= 2
    assert "manual_seed(_derive_seed" in source or "manual_seed(derive_seed" in source
    assert "torch.manual_seed(" not in source
    assert "torch.cuda.manual_seed_all(" not in source


def test_method_specific_random_consumers_use_isolated_domains() -> None:
    """Monte Carlo and negative-sampling consumers use their own declared seed domains."""
    from experiments.workloads import cifar10, movielens, quantum

    sources = (
        inspect.getsource(cifar10.LossPrioritisedSampler.__post_init__),
        inspect.getsource(movielens._negative_pairs),
        inspect.getsource(quantum.VQC252StatevectorShotBackend.sampled_shifted_probabilities),
    )
    source = "\n".join(sources)
    for domain in ("loss_sampler", "movielens_negative_pair", "vqc_shots"):
        assert domain in source
    assert '"selector"' not in source
    assert '"model_initialisation"' not in source


def test_federated_client_order_stream_is_independent_of_estimator_choice() -> None:
    """Federated client ordering owns one fixed seed domain and counter contract."""
    from experiments.workloads import federated

    loader_init = inspect.signature(federated._FederatedEpochLoader).parameters
    epoch_source = inspect.getsource(federated._FederatedEpochLoader._iter_epoch)
    assert "estimator" not in loader_init
    assert '"federated_client_order"' in epoch_source
    assert "self.root_seed" in epoch_source
    assert "client_id" in epoch_source
    assert "epoch" in epoch_source
    assert "derive_seed(\n                    self.root_seed,\n                    \"federated_client_order\",\n                    client_id,\n                    epoch,\n                )" in epoch_source


def test_conditional_adam_requests_no_unused_trace_or_gain_reductions() -> None:
    """Estimator option resolution disables trace and gain reductions for conditional Adam."""
    from experiments.workloads import _reference

    source = inspect.getsource(_reference.estimator_options)
    start = source.index('if update_rule == "conditional_adam"')
    block = source[start : source.index("return EstimatorOptions", start)]
    assert "write_conditional_variance=partial_active_selection" in block
    assert "write_unconditional_variance=False" in block
    assert "write_conditional_trace=False" in block
    assert "write_unconditional_trace=False" in block
    assert "write_rb_gain=False" in block


def test_missing_dormant_variance_never_relabels_conditional_adam_as_adamw() -> None:
    """Conditional Adam rejects a missing dormant variance instead of silently changing rule semantics."""

    from experiments.workloads import _reference

    source = inspect.getsource(_reference.ReferenceOptimiser._apply_partition)
    assert 'self.rule == "conditional_adam" and dormant_indices.numel() and dormant_variance is None' in source
    assert "requires conditional variance for every dormant coordinate" in source
    assert 'self.rule = "adamw"' not in source
