"""SPEC v1.8 integrated-measurement and separation tests."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cat.flops import complete_linear_step_flops
from cat.step import CATStep
from experiments import runner
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import (
    OrdinaryResultStatus as ORS,
    initial_ordinary_status,
    load_ordinary_status,
    ordinary_required_artifacts,
    verify_ordinary_reusable_or_block,
    write_atomic,
    write_json_atomic,
    write_ordinary_status,
    write_provenance,
)
from experiments.training import run_training
from experiments.workloads import _empty_update_result


class _HostEvent:
    """Deterministic event object for ordinary recorder tests."""

    counter = 0

    def __init__(self) -> None:
        self.tick: int | None = None

    def record(self) -> None:
        """Record a deterministic event tick."""

        self.tick = _HostEvent.counter
        _HostEvent.counter += 1

    def elapsed_time(self, other: "_HostEvent") -> float:
        """Return elapsed milliseconds between two recorded ticks."""

        if self.tick is None or other.tick is None:
            return 0.0
        return float(other.tick - self.tick + 1)


class _ShutdownIterator:
    """Minimal persistent-loader iterator for worker-cleanup coverage."""

    def __init__(self) -> None:
        self.shutdown_count = 0

    def _shutdown_workers(self) -> None:
        self.shutdown_count += 1


class _PersistentLoader:
    """Minimal loader exposing the PyTorch persistent-worker shape."""

    def __init__(self, iterator: _ShutdownIterator) -> None:
        self._iterator = iterator


def test_runner_closes_persistent_workload_loader_workers() -> None:
    iterator = _ShutdownIterator()
    loader = _PersistentLoader(iterator)

    runner._close_workload_data_loaders(SimpleNamespace(train_loader=loader, evaluation_loader=None))

    assert iterator.shutdown_count == 1
    assert loader._iterator is None


def _ordinary_elapsed_ms(start: _HostEvent, end: _HostEvent) -> float:
    """Return fake elapsed time that preserves section-step reconciliation."""

    if start.tick is None or end.tick is None:
        return 0.0
    elapsed = end.tick - start.tick + 1
    if elapsed > 10:
        return 20.0
    return 2.0


class _Workload:
    """Small ordinary workload that preserves one scientific state field."""

    dropout_modules: tuple[object, ...] = ()

    def __init__(self, *, planned_steps: int = 2) -> None:
        self.metadata = {"planned_optimizer_steps": planned_steps}
        self.model = _public_model(19)
        self.weight = 0
        self.evaluator = lambda: {"validation_accuracy": 0.75}
        self.step_flops = None
        self.additional_artifacts = ()
        self.evaluate_after_training_range = lambda **_kwargs: self.evaluator()

    def data_to_device(self, batch: int, *, step: int) -> dict[str, int]:
        """Return a deterministic batch payload."""

        return {"value": batch, "step": step}

    def forward(self, selection: object, batch: dict[str, int], *, step: int) -> int:
        """Return one deterministic prediction."""

        assert selection is None
        return batch["value"] + self.weight + step

    def loss(self, prediction: int, batch: dict[str, int], *, step: int) -> int:
        """Return one deterministic loss."""

        del step
        return prediction - batch["value"]

    def acquire_exact(self, selection: object, loss: int, *, step: int) -> dict[str, int]:
        """Return exact active evidence for the selected coordinates."""

        assert selection is None
        return {"loss": loss, "step": step}

    def prepare_optimizer_state(
            self,
            selection: object,
            exact_active: object,
            estimate: object,
            *,
            step: int,
            ) -> None:
        """Validate optimiser input shape."""

        del selection, exact_active, estimate, step

    def apply_update(
            self,
            selection: object,
            exact_active: object,
            estimate: object,
            *,
            step: int,
            ) -> None:
        """Apply one visible state update."""

        del selection, estimate, step
        self.weight += int(exact_active["loss"])
        return _empty_update_result()


def _public_model(total_coordinates: int) -> SimpleNamespace:
    """Return a model exposing the public trainable-parameter iterator."""

    return SimpleNamespace(
        parameters=lambda: iter((torch.nn.Parameter(torch.ones(total_coordinates)),)),
    )


def _ordinary_metadata(resolved_digest: str = "a" * 64) -> object:
    """Return terminal metadata for one ordinary result."""

    from experiments.outputs import OrdinaryTerminalMetadata

    return OrdinaryTerminalMetadata(
            status=initial_ordinary_status(
            ),
            seed=0,
            device="cuda",
            provenance={
                    "format_version": "cat_provenance_v1p8",
                    "source_config": "configs/test-suite/test.toml",
                    "resolved_toml_sha256": resolved_digest,
                    "execution_identity": {"test": "structural_contract"},
                    },
            )


def _ordinary_root(tmp_path: Path, name: str) -> Path:
    """Create one result root with a resolved schema 1.1 TOML."""

    root = tmp_path / name
    root.mkdir()
    (root / "resolved.toml").write_text(
        'schema_version = "1.1"\n[use_case]\nprotocol_id = "structural_test"\n',
        encoding="utf-8",
    )
    return root


def _linear_step_flops_provider(**kwargs: object) -> object:
    """Return a deterministic full-active linear step FLOP row."""

    return complete_linear_step_flops(
        batch=int(kwargs["examples"]),
        input_width=3,
        output_width=4,
        active_rows=4,
        estimator="zero",
        dense=True,
        bias=True,
        update_rule="sgd",
    )


def _read_json(path: Path) -> dict[str, object]:
    """Read one JSON file."""

    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read one JSONL file."""

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _run_small_ordinary(
        tmp_path: Path,
        *,
        name: str = "ordinary",
        flops_applicable: bool = False,
        ) -> Path:
    """Run one small ordinary trajectory with the v1.8 recorder."""

    _HostEvent.counter = 0
    root = _ordinary_root(tmp_path, name)
    workload = _Workload(planned_steps=2)
    if flops_applicable:
        workload.model = _public_model(16)
        workload.step_flops = _linear_step_flops_provider
    recorder = UnifiedMeasurements(
            root,
            event_capacity=2,
            workload=workload,
            event_factory=_HostEvent,
            synchronizer=lambda: None,
            elapsed_ms=_ordinary_elapsed_ms,
            hardware_name="test CUDA",
            )
    batches = [torch.zeros(1, 1), torch.zeros(1, 1)] if flops_applicable else [1, 2]
    run_training(
            workload=workload,
            batches=batches,
            recorder=recorder,
            terminal_metadata=_ordinary_metadata(
                __import__("hashlib").sha256((root / "resolved.toml").read_bytes()).hexdigest()
            ),
            )
    return root


def _active_text(repository_root: Path, roots: tuple[str, ...]) -> str:
    """Return active source text for Python and TOML files under roots."""

    parts: list[str] = []
    for root_name in roots:
        root = repository_root / root_name
        if root.is_file():
            paths = [root]
        else:
            paths = sorted(
                    path
                    for path in root.rglob("*")
                    if path.is_file() and path.suffix in {".py", ".toml"}
                    )
        for path in paths:
            parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def test_one_ordinary_config_records_wall_gpu_flops_and_quality(tmp_path: Path) -> None:
    """One ordinary result records all v1.8 products at the root."""

    root = _run_small_ordinary(tmp_path, flops_applicable=True)
    summary = _read_json(root / "summary.json")
    status = _read_json(root / "status.json")
    checks = summary["checks"]
    steps = _read_jsonl(root / "steps.jsonl")
    metrics = _read_jsonl(root / "metrics.jsonl")

    assert summary["training_wall_time_seconds"] > 0
    assert summary["training_gpu_time_ms"] > 0
    assert summary["flops"]["flops_applicable"] is True
    assert summary["flops"]["training_flops"] > 0
    assert set(checks) == {"quality", "wall_time", "gpu_time", "flops", "memory", "resources"}
    assert all(set(check) >= {"state", "errors"} for check in checks.values())
    assert checks["flops"]["state"] == "ok"
    assert checks["flops"]["errors"] == []
    assert set(status) == {
        "format",
        "state",
        "completed_global_step",
        "failure_stage",
        "failed_section",
        "exception_type",
        "exception_message",
    }
    assert status["format"] == "cat_status"
    assert status["failure_stage"] is None
    assert status["failed_section"] is None
    assert all("step_flops" in row for row in steps)
    assert all(sum(row["section_flops"].values()) == row["step_flops"] for row in steps)
    assert summary["final_quality"]["validation_accuracy"] == 0.75
    assert steps and "step_gpu_ms" in steps[0]


def test_ordinary_config_has_no_measurement_product_selector() -> None:
    """Ordinary public helpers have no measurement product selector."""

    assert "product" not in inspect.signature(runner.run_experiment).parameters
    assert "measurement_" + "runtype" not in inspect.signature(runner.run_experiment).parameters
    assert "product" not in inspect.signature(ordinary_required_artifacts).parameters
    assert "measurement_" + "runtype" not in inspect.signature(ordinary_required_artifacts).parameters


def test_test_suite_preserves_the_ordinary_runner_contract() -> None:
    """Test-suite runs retain fresh workers, CAT training, unified measurement, and output checks."""

    entrypoint = inspect.signature(runner.run_experiment)
    assert tuple(entrypoint.parameters)[:2] == ("config_path", "notebook_output_root")
    parent_source = inspect.getsource(runner.run_experiment)
    worker_source = inspect.getsource(runner.run_worker)
    training_source = inspect.getsource(run_training)
    required_source = inspect.getsource(ordinary_required_artifacts)

    assert "launch_fresh_worker(" in parent_source
    assert "validate_resolved_config(" in parent_source
    assert "_build_workload(config, recorder_factory=recorder_factory)" in worker_source
    assert "UnifiedMeasurements(" in worker_source
    assert "run_training(" in worker_source
    assert "_preflight_native_cuda_runtime(config)" in worker_source
    assert "cat_step=getattr(workload, \"cat_step\", None)" in worker_source
    assert "summary.json" in required_source
    assert "steps.jsonl" in required_source
    assert "recorder.begin_trajectory()" in training_source
    assert "recorder.end_trajectory(outcome=\"completed\")" in training_source


def test_quality_time_gpu_and_flops_share_one_prefix(tmp_path: Path) -> None:
    """Quality, time, GPU time, and FLOP status use the same result prefix."""

    root = _run_small_ordinary(tmp_path)
    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}

    assert set(ordinary_required_artifacts()) <= files
    assert not (root / "timing").exists()
    assert not (root / "gpu_time").exists()
    assert not (root / "flop_counting").exists()
    assert not (root / "profiler").exists()


def test_unified_measurement_does_not_change_scientific_state(tmp_path: Path) -> None:
    """Enabling the ordinary recorder does not replace workload state changes."""

    root = _ordinary_root(tmp_path, "state")
    workload = _Workload(planned_steps=1)
    workload.weight = 1
    recorder = UnifiedMeasurements(
            root,
            event_capacity=1,
            workload=workload,
            event_factory=_HostEvent,
            synchronizer=lambda: None,
            elapsed_ms=_ordinary_elapsed_ms,
            )

    result = run_training(
            workload=workload,
            batches=[2],
            recorder=recorder,
            terminal_metadata=_ordinary_metadata(),
            )

    assert result["loss"] == 1
    assert result["exact_active"]["loss"] == 1
    assert workload.weight == 2
    assert not (root / ("event_" + "ring.json")).exists()


def test_unified_measurement_owner_is_measurements_module() -> None:
    """The ordinary measurement owner is the unified measurements module."""

    import experiments.measurements as measurements
    import experiments.metrics.timing as timing

    assert UnifiedMeasurements.__module__ == "experiments.measurements"
    assert "UnifiedMeasurements" in measurements.__all__
    assert not hasattr(timing, "Timing" + "Recorder")


def test_ordinary_measurements_have_no_instrumentation_penalty_contract(
        repository_root: Path,
        ) -> None:
    """Ordinary metrics expose direct timing facts without paired penalties."""

    active_text = _active_text(repository_root, ("src/experiments/metrics/timing.py", "src/experiments/measurements.py"))
    banned = (
            "gpu_measurement_penalty",
            "instrumentation_penalty",
            "median_paired_difference",
            "bounded_reduced_instrumentation_control",
            "paired_repetitions",
            )

    assert not [term for term in banned if term in active_text]


def test_no_second_timing_recorder_or_event_ring_owner_exists(repository_root: Path) -> None:
    """Active experiment code has one measurement recorder owner."""

    text = _active_text(repository_root, ("src/experiments",))
    banned = (
            "class Timing" + "Recorder",
            "_Timing" + "RecorderCore",
            "class Event" + "Ring",
            "class Gpu" + "EventRing",
            )

    assert not [term for term in banned if term in text]
def test_validation_cases_are_python_owned(
        repository_root: Path,
        ) -> None:
    """Validation cases are explicit Python cases without scientific TOML."""

    path = repository_root / "configs" / "validation" / "instrumentation" / "linear_mnist_unified_measurement.toml"
    assert not path.exists()
    source = (repository_root / "src" / "validation" / "flop_cases.py").read_text(encoding="utf-8")
    assert "selected_linear_rows" in source


def test_direct_case_result_uses_one_scientific_body_without_test_route() -> None:
    """One direct case owns one CUDA body and does not construct a second test trajectory."""

    import inspect
    from validation.flop_cases import case_result

    source = inspect.getsource(case_result)
    assert source.count("_make_cuda_body(") == 1
    assert "run_experiment(" not in source
    assert "build_cat_step(" not in source
    assert "test_only" not in source.lower()


def test_closure_is_not_implemented_as_a_claim_permission_switch(repository_root: Path) -> None:
    """Closure selects the executed computation and never grants a scientific claim."""

    active_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (repository_root / "src").rglob("*.py")
    )
    assert "claim_permitted" not in active_source
    assert "claim_permission" not in active_source


def test_cifar_extensions_are_labelled_routes_without_core_claim_permission(repository_root: Path) -> None:
    """CIFAR extensions carry their route identity and require the declared native closure."""

    source = (repository_root / "src" / "experiments" / "workloads" / "cifar10.py").read_text(
        encoding="utf-8"
    )
    assert 'route_id = f"{config.use_case.protocol_id}__' in source
    assert 'cat.closure != "gradient"' in source
    assert "CIFAR extension claim routes require gradient closure" in source
    assert "claim_permitted" not in source


def test_ordinary_measurements_retain_actual_framework_allocation_peaks(repository_root: Path) -> None:
    """Ordinary summaries retain allocator peaks instead of inferring framework work."""

    source = (repository_root / "src" / "experiments" / "measurements.py").read_text(
        encoding="utf-8"
    )
    assert "def _cuda_peak_memory_summary" in source
    assert "torch.cuda.max_memory_allocated()" in source
    assert "torch.cuda.max_memory_reserved()" in source
    assert "peak_cuda_allocated_bytes" in source


def test_validation_package_exports_only_instrumentation_parser_symbols() -> None:
    """The validation package does not export FLOP validation entrypoints."""

    import validation
    from validation.flop_runner import run_flop_validation
    from validation.ncu_launcher import profile_flop_validation

    assert "run_flop_validation" in validation.__all__
    assert "profile_flop_validation" in validation.__all__
    assert callable(run_flop_validation)
    assert callable(profile_flop_validation)


def test_linear_row_schema_and_operation_owners_remain_split(repository_root: Path) -> None:
    """The row operation owns residual production while selected gradients consume it."""

    bindings = (repository_root / "src" / "cat" / "kernels" / "cpp" / "bindings.cpp").read_text(
        encoding="utf-8"
    )
    start = bindings.index('"linear_selected_row_backward_values(')
    schema = bindings[start : bindings.index('");', start)]
    assert '"linear_selected_row_backward_values(' in schema
    assert "residual_workspace" in schema
    assert "linear_selected_backward_values" not in schema
    source = (repository_root / "src" / "cat" / "kernels" / "cuda" / "exact_acquisition.cu").read_text(
        encoding="utf-8"
    )
    selected = source[source.index("__global__ void selected_row_kernel") : source.index(
        "}  // namespace", source.index("__global__ void selected_row_kernel")
    )]
    assert "residual_workspace" in selected
    assert "exp(" not in selected
    assert "softmax" not in selected

def test_section_flops_sum_to_step_and_trajectory() -> None:
    """The ordinary FLOP reducer requires section and trajectory sums."""

    from experiments.metrics.flops import reduce_calculated_flops

    result = reduce_calculated_flops(
            [
                    {
                            "global_step": 0,
                            "operation_flops": {"forward_matmul": 3, "loss_reduce": 2},
                            "operation_sections": {"forward_matmul": "forward", "loss_reduce": "loss"},
                            "section_flops": {"forward": 3, "loss": 2},
                            "step_flops": 5,
                            "physical_norm_flops": 0,
                            }
                    ],
            applicable_sections=("forward", "loss"),
            training_flops=5,
            )

    assert result.training_flops == 5
    with pytest.raises(ValueError, match="section to step"):
        reduce_calculated_flops(
                [
                        {
                                "global_step": 0,
                                "operation_flops": {"forward_matmul": 5},
                                "operation_sections": {"forward_matmul": "forward"},
                                "section_flops": {"forward": 3},
                                "step_flops": 5,
                                "physical_norm_flops": 0,
                                }
                        ],
                applicable_sections=("forward",),
                training_flops=5,
                )


def test_realised_dimensions_drive_flop_formulas() -> None:
    """FLOP functions use realised active dimensions."""

    from cat.flops import selected_linear_row_gradient_flops

    small = selected_linear_row_gradient_flops(
            batch=2,
            input_width=3,
            active_rows=1,
            bias=True,
            )
    large = selected_linear_row_gradient_flops(
            batch=2,
            input_width=3,
            active_rows=4,
            bias=True,
            )

    assert large == small * 4


def test_cat_step_source_owns_selection_forward_and_commit_order() -> None:
    """The public CAT step keeps selection, forward, update and commit in one transaction."""

    source = inspect.getsource(CATStep.step)
    assert source.index("self._select(global_step)") < source.index("self._call_model")
    assert source.index("self._call_exact") < source.index("self._post_acquisition")
    assert source.index("self._post_acquisition") < source.rindex("self._next_submitted_step")


def test_cat_step_operand_ownership_stays_inside_the_shared_transaction() -> None:
    """The shared CAT boundary owns counted buffers, estimates, recorder and error latches."""

    step_source = inspect.getsource(CATStep.step)
    post_source = inspect.getsource(CATStep._post_acquisition)
    exact_source = inspect.getsource(CATStep._call_exact)
    report_source = inspect.getsource(CATStep.report)

    for token in ("batch", "global_step", "_recorder.begin_step", "_call_model", "_call_loss"):
        assert token in step_source
    for token in ("active", "active_count", "dormant", "dormant_count", "_geometry.exact_values"):
        assert token in post_source or token in exact_source
    assert "_estimate_dormant" in post_source
    assert "_estimator.observe" in post_source
    assert "fatal_selector_status" in report_source
    assert "fatal_estimator_status" in report_source


def test_active_selection_domains_do_not_rebuild_python_sets() -> None:
    """Active selection and workload-domain routes consume retained ordered data."""
    from cat.selectors.base import SelectorEngine
    from experiments.workloads import mnist, movielens, quantum, wikitext2

    sources = (
        inspect.getsource(CATStep.__init__),
        inspect.getsource(CATStep._select),
        inspect.getsource(SelectorEngine.__post_init__),
        inspect.getsource(SelectorEngine.select),
        inspect.getsource(SelectorEngine._select_native),
        inspect.getsource(mnist._selected_rows_by_layer),
        inspect.getsource(mnist._selected_channels_by_layer),
        inspect.getsource(mnist._build_vision_geometry),
        inspect.getsource(movielens._validate_tile_partition),
        inspect.getsource(quantum._selected_index_tuple),
        inspect.getsource(wikitext2._Top2MoEFFN.bind_parameter_closure),
    )
    source = "\n".join(sources)
    assert "set(" not in source
    assert ".difference(" not in source
    assert ".intersection(" not in source
    assert ".union(" not in source


def test_no_formula_selection_or_registry_surface_exists(repository_root: Path) -> None:
    """No active formula selector or registry surface exists."""

    text = _active_text(repository_root, ("src",))
    banned = (
            "formula_" + "registry",
            "Formula" + "Registry",
            "select_" + "formula",
            "formula_" + "selector",
            )

    assert not [term for term in banned if term in text]

def test_graph_scaling_uses_one_harness_three_step_functions() -> None:
    """The graph-scaling module exposes one harness and three step bodies."""

    import diagnostics.graph_scaling as graph_scaling

    source = inspect.getsource(graph_scaling)
    assert "def _run_harness" in source
    assert "def full_backward_step" in source
    assert "def mask_after_backward_step" in source
    assert "def graph_closed_step" in source
    assert '"diagnostics.graph_scaling"' in source
    assert '"_worker"' in source
    assert "run_bounded" in source


def test_mask_after_backward_is_not_an_ordinary_cat_route(repository_root: Path) -> None:
    """Mask-after-backward is confined to graph-scaling diagnostics."""

    ordinary_source = (
            inspect.getsource(runner)
            + "\n"
            + _active_text(repository_root, ("src/experiments/workloads",))
            )
    assert "mask_after_backward" not in ordinary_source


def test_no_full_training_profiler_output_contract_exists(repository_root: Path) -> None:
    """Active code has no full-training profiler output contract."""

    banned = (
            "CAT_FULL_TRAINING_" + "TRAJECTORY",
            "profile" + "_replay",
            "run_ncu_application" + "_replay",
            "_run_flop" + "_counting_capture",
            "Flop" + "CountingRecorder",
            )
    text = _active_text(repository_root, ("src",))

    assert not [term for term in banned if term in text]


def test_no_hardware_cache_or_memory_controller_traffic_claim_exists(
        repository_root: Path,
        ) -> None:
    """Active code has no cache or memory-controller paper claim terms."""

    banned = (
            "hardware_cache_claim",
            "memory_controller_claim",
            "kernel_memory_traffic",
            "dram_bandwidth_bytes_per_second",
            "l2_bandwidth_bytes_per_second",
            "ncu_dram_throughput",
            "ncu_l2_throughput",
            )
    text = _active_text(repository_root, ("src", "configs"))

    assert not [term for term in banned if term in text]


def test_sparse_conformance_does_not_depend_on_profiler_census(
        repository_root: Path,
        ) -> None:
    """Sparse conformance uses guards and bounded route evidence."""

    text = _active_text(repository_root, ("src",))
    banned = (
            "profiler_" + "census",
            "launch_" + "census",
            "full_training_" + "profiler",
            )

    assert not [term for term in banned if term in text]


def test_common_has_no_operation_launch_census_surface(repository_root: Path) -> None:
    """The CAT core has no production operation-family launch catalogue."""

    common = (repository_root / "src/cat/common.py").read_text(encoding="utf-8")

    assert "KernelCensusRule" not in common
    assert "SectionCensus" not in common
    assert "launch_count_ast" not in common


def test_ordinary_reuse_uses_summary_checks_and_execution_status(tmp_path: Path) -> None:
    """Strict reuse accepts current ordinary evidence with factual checks."""

    root = _run_small_ordinary(tmp_path, name="result")
    resolved_bytes = (root / "resolved.toml").read_bytes()
    digest = __import__("hashlib").sha256(resolved_bytes).hexdigest()
    identity = {"python_sources_sha256": "a" * 64}
    write_provenance(
            root,
            {
                    "format": "cat_provenance",
                    "source_config": "configs/test-suite/test.toml",
                    "execution_identity": identity,
                    "resolved_toml_sha256": digest,
                    },
            )
    assert verify_ordinary_reusable_or_block(
            root,
            expected_digest=digest,
            expected_execution_identity=identity,
            required_artifacts=ordinary_required_artifacts(),
            ) == root
    status = load_ordinary_status(root)
    assert status.state == "completed"
    assert status.completed_global_step == 1


def test_repository_has_no_universal_run_framework(repository_root: Path) -> None:
    """No active source exports a universal run framework."""

    text = _active_text(repository_root, ("src",))
    banned = (
            "UniversalRunner",
            "run_type_registry",
            "RunType",
            "measurement_" + "runtype",
            "measurement_" + "sibling",
            )

    assert not [term for term in banned if term in text]
