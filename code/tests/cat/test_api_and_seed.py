"""Public CAT API and deterministic seed-contract tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import cat
import pytest
import torch

from cat.common import CATConfigurationError, derive_seed, numpy_generator
from cat.options import ConstantSchedule, OptimizerOptions
from cat.selectors.base import SelectorEngine


@pytest.mark.parametrize("domain", ["", b"bytes", True, object()])
def test_derive_seed_rejects_invalid_domain(domain: object) -> None:
    """Seed domains are exact non-empty strings."""

    with pytest.raises(CATConfigurationError, match="domain"):
        derive_seed(0, domain)  # type: ignore[arg-type]


def test_derive_seed_valid_domain_remains_stable() -> None:
    """The established seed ABI remains byte-for-byte stable for valid input."""

    assert derive_seed(0, "selector") == 472135002899473926


def test_build_estimator_rejects_cpu_before_zero_dispatch() -> None:
    """The public factory must reject unsupported devices before allocation."""

    with pytest.raises(CATConfigurationError, match="CUDA device"):
        cat.build_estimator(
            cat.EstimatorOptions(name="zero"),
            distribution=cat.DistributionOptions(),
            dimension=4,
            device=torch.device("cpu"),
            seed=0,
        )


def test_build_estimator_rejects_untyped_distribution() -> None:
    """The public factory must reject an untyped distribution record."""

    with pytest.raises(TypeError, match="DistributionOptions"):
        cat.build_estimator(
            cat.EstimatorOptions(name="zero"),
            distribution=object(),
            dimension=4,
            device=torch.device("cpu"),
            seed=0,
        )


def test_optimizer_options_reject_unknown_schedule_type() -> None:
    """The typed optimiser boundary must reject schedule-shaped arbitrary objects."""

    values = dict(
        rule="sgd",
        learning_rate=0.01,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=object(),
    )
    with pytest.raises(TypeError, match="supported schedule"):
        OptimizerOptions(**values)
    assert isinstance(OptimizerOptions(**{**values, "lr_schedule": ConstantSchedule()}), OptimizerOptions)


def test_build_cat_step_validates_computation_hooks_before_setup() -> None:
    """Callable hooks are checked before geometry or native allocation can begin."""

    from cat.step import build_cat_step

    source = inspect.getsource(build_cat_step)
    hook_check = source.index("if not callable(loss_fn)")
    geometry_setup = source.index("geometry = _prepare_geometry")
    assert hook_check < geometry_setup


def test_public_api_is_small() -> None:
    """Expose only the normative construction surface."""

    assert cat.__all__ == [
        "CATOptions",
        "SelectorOptions",
        "EstimatorOptions",
        "DistributionOptions",
        "CATStep",
        "StepOutputs",
        "StepRecorder",
        "build_cat_step",
        "Estimator",
        "EstimateResult",
        "build_estimator",
        "ops",
        ]


def test_experiment_modules_do_not_inspect_fitted_estimator_state() -> None:
    root = Path(__file__).parents[2] / "src" / "experiments"
    source = "\n".join(path.read_text(encoding="utf-8") for path in root.rglob("*.py"))
    assert ".fit_state" not in source
    assert "_fit_state" not in source


def test_cat_builder_requests_only_partial_conditional_variance() -> None:
    from cat.step import build_cat_step

    source = inspect.getsource(build_cat_step)
    assert "active_set_regime == \"may_be_partial\"" in source
    assert "conditional_trace=False" in source
    assert "unconditional_trace=False" in source
    assert "gain=False" in source


def test_cat_has_no_fixed_last_64_active_history_buffer() -> None:
    from cat.options import LowRankOptions
    import cat.estimators.base as estimator_base

    assert LowRankOptions().observation_history_capacity == 1
    assert not hasattr(estimator_base, "EstimatorRuntime")
    source = inspect.getsource(LowRankOptions)
    assert "last_64" not in source
    assert "[-64:]" not in source


def test_private_estimator_runtime_rejects_invalid_setup() -> None:
    """Reject unsupported runtime state before estimator construction."""

    from cat.common import CATConfigurationError
    from cat.estimators.base import _EstimatorRuntime

    with pytest.raises(CATConfigurationError, match="CUDA"):
        _EstimatorRuntime(device=torch.device("cpu"))


@pytest.mark.parametrize(
                        "name",
                        [
                            "DenseGlobalValues",
                            "EstimateResult",
                            ],
                        )
def test_helper_records_are_not_top_level_lazy_exports(name: str) -> None:
    """Keep concrete helper records inside cat.cat."""

    with pytest.raises(AttributeError):
        cat.__getattr__(name)


def test_build_cat_step_signature_is_explicit() -> None:
    """Require the current model and computation boundary."""

    assert tuple(inspect.signature(cat.build_cat_step).parameters) == (
        "model",
        "options",
        "selector",
        "estimator",
        "distribution",
        "loss_fn",
        "exact_values_fn",
            "recorder",
        )


def test_cat_seed_known_answer_vectors() -> None:
    """Match every seed vector fixed by the specification."""

    assert derive_seed(0, "selector") == 472135002899473926
    assert derive_seed(0, "selector", 0) == 6822401781943259324
    assert derive_seed(1, "selector", 0) == 2135975786930007304
    assert derive_seed(0, "dataloader_order", 0) == 6068198616567141378
    assert derive_seed(0, "vqc_shots", 3, 7, 1, 0, 1) == 400042804765805460
    assert derive_seed(0, "movielens_negative_pair", 0, 0) == 5487896338264216520


def test_selector_seed_uses_root_and_bound_step_or_group_counters() -> None:
    """Selector randomness uses the shared root stream and the current counters."""

    engine = SelectorEngine.__new__(SelectorEngine)
    engine.root_seed = 123
    engine.selector_name = "random"
    engine._selection_seed_counters = None
    assert engine._selector_seed(7) == derive_seed(123, "selector", 7)

    engine._set_selection_context(seed_counters=(4, 9), warmup_step=0)
    assert engine._selector_seed(7) == derive_seed(123, "selector", 4, 9)
    assert "selector_seed" not in {field.name for field in engine.__dataclass_fields__.values()}


def test_selector_warmup_uses_full_active_mode_without_selector_seed() -> None:
    """Warmup selection uses the full-active native mode and seed zero."""

    native_source = inspect.getsource(SelectorEngine._select_native)
    select_source = inspect.getsource(SelectorEngine.select)
    assert "selector_seed = 0 if mode == 0 else self._selector_seed(step)" in native_source
    assert "mode = 0 if self._selection_is_full_active(step)" in select_source


@pytest.mark.parametrize("root_seed", [-1, 2**64, "0", 0.0, True])
def test_derive_seed_rejects_invalid_root_seed(root_seed: object) -> None:
    with pytest.raises(CATConfigurationError, match="root_seed must be an unsigned 64-bit integer"):
        derive_seed(root_seed, "selector")  # type: ignore[arg-type]


@pytest.mark.parametrize("counter", [-1, 2**64, "0", 0.0, True])
def test_derive_seed_rejects_invalid_counters(counter: object) -> None:
    with pytest.raises(CATConfigurationError, match="seed counters must be unsigned 64-bit integers"):
        derive_seed(0, "selector", counter)  # type: ignore[arg-type]


def test_derive_seed_accepts_uint64_counter_edges() -> None:
    assert isinstance(derive_seed(0, "selector", 0), int)
    assert isinstance(derive_seed(0, "selector", 2**64 - 1), int)


def test_numpy_generator_uses_private_pcg64_child_seed() -> None:
    """NumPy child streams use the shared seed ABI without global state."""

    np = pytest.importorskip("numpy")

    generator = numpy_generator(0, "selector", 0)

    assert isinstance(generator.bit_generator, np.random.PCG64)
    assert generator.bit_generator.state == np.random.PCG64(
        derive_seed(0, "selector", 0)
    ).state


def test_numpy_version_is_exactly_pinned_in_uv_lock() -> None:
    """Keep the NumPy probability-law dependency reproducible from the lockfile."""

    lock_text = (Path(__file__).parents[2] / "uv.lock").read_text(encoding="utf-8")
    package_start = lock_text.index('[[package]]\nname = "numpy"')
    package_end = lock_text.find('\n[[package]]', package_start)
    package = lock_text[package_start:package_end if package_end != -1 else None]
    assert 'version = "2.5.1"' in package
