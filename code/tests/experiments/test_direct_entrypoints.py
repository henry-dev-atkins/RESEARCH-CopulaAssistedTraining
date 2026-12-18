"""Public SPEC v1.8 direct-entrypoint import tests."""

from __future__ import annotations

import inspect


def test_direct_entrypoints_import_from_public_modules() -> None:
    """The four public entrypoints are direct imports from their owning modules."""

    from diagnostics.graph_scaling import run_graph_scaling
    from experiments.runner import run_experiment
    from validation import profile_flop_validation, run_flop_validation

    assert callable(run_experiment)
    assert callable(run_graph_scaling)
    assert callable(run_flop_validation)
    assert callable(profile_flop_validation)


def test_ncu_profiling_is_owned_by_the_separate_validation_entrypoint() -> None:
    """Keep NCU invocation behind validation.ncu_launcher rather than ordinary experiments."""

    import experiments.runner as experiment_runner
    from validation import ncu_launcher

    assert "profile_flop_validation(" in inspect.getsource(ncu_launcher.main)
    assert "profile_flop_validation(" not in inspect.getsource(experiment_runner)


def test_experiments_package_does_not_export_run_experiment() -> None:
    """The ordinary runner belongs to experiments.runner only."""

    import experiments

    legacy_name = "run_" + "toml"

    assert not hasattr(experiments, "run_experiment")
    assert "run_experiment" not in getattr(experiments, "__all__", [])
    assert not hasattr(experiments, legacy_name)
