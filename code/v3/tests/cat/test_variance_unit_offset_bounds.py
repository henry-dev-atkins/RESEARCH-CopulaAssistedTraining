"""Variance selector unit-offset bounds and first-error behaviour."""

from pathlib import Path
import os

import pytest
import torch


def test_variance_score_checks_unit_index_capacity_before_read() -> None:
    """The scorer checks the actual index capacity before arithmetic or reads."""
    source = (Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    scorer = source.split("__global__ void score_variance_units_kernel(", 1)[1].split(
        "__global__ void validate_unit_indices_kernel(", 1
    )[0]
    launch = source.split("score_variance_units_kernel<<<", 1)[1].split("}", 1)[0]
    assert "long long unit_index_count" in scorer
    assert scorer.index("end > unit_index_count") < scorer.index("end - begin")
    assert scorer.index("end > unit_index_count") < scorer.index("unit_indices[position]")
    assert "unit_indices.numel()" in launch


def test_parallel_selector_status_reads_are_atomic() -> None:
    """Parallel error writers and status readers use device-scope atomic access."""
    root = Path(__file__).resolve().parents[2] / "src/cat/kernels"
    source = (root / "cuda/selection.cu").read_text(encoding="utf-8")
    binding = (root / "cpp/selection.cpp").read_text(encoding="utf-8")
    assert "#include <cuda/atomic>" in source
    assert "cuda::atomic_ref<int, cuda::thread_scope_device>" in source
    assert ".load(cuda::memory_order_relaxed)" in source
    for name in ("score_variance_units_kernel", "validate_unit_indices_kernel", "validate_sparse_inputs_kernel"):
        kernel = source.split(f"__global__ void {name}(", 1)[1].split("__global__ void", 1)[0]
        assert "load_selector_status(fatal_status)" in kernel
        assert "*fatal_status" not in kernel
        assert "*fatal_estimator_status" in kernel
    selector_binding = binding.split("void selector_select_out(", 1)[1].split("void ", 1)[0]
    assert "reinterpret_cast<std::uintptr_t>(fatal_status.data_ptr<int>()) % alignof(int) == 0" in selector_binding
    assert selector_binding.index("alignof(int)") < selector_binding.index("launch_selector_select_out(")


def test_selector_preset_latches_guard_count_initialisation() -> None:
    """Count initialisation and sparse validation honour both fatal latches."""
    source = (Path(__file__).resolve().parents[2] / "src/cat/kernels/cuda/selection.cu").read_text(encoding="utf-8")
    selector = source.split("__global__ void selector_kernel(", 1)[1].split("__global__ void", 1)[0]
    guard = selector.index("if (*fatal_status != 0 || *fatal_estimator_status != 0) return;")
    assert "*active_count_out = 0" not in selector[:guard]
    assert "*dormant_count_out = 0" not in selector[:guard]
    initializer = source.split("__global__ void initialise_selector_counts_kernel(", 1)[1].split("__global__ void", 1)[0]
    assert initializer.index("*fatal_status != 0 || *fatal_estimator_status != 0") < initializer.index("*active_count_out = 0")
    assert initializer.index("*fatal_status != 0 || *fatal_estimator_status != 0") < initializer.index("*dormant_count_out = 0")
    launch = source.split("initialise_selector_counts_kernel<<<", 1)[1]
    assert launch.index("fatal_estimator_status.data_ptr<int>()") < launch.index("score_variance_units_kernel<<<")
    assert launch.index("fatal_estimator_status.data_ptr<int>()") < launch.index("validate_unit_indices_kernel<<<")
    validation = source.split("__global__ void validate_sparse_inputs_kernel(", 1)[1].split("__global__ void", 1)[0]
    assert validation.index("load_selector_status(fatal_status) != 0 || *fatal_estimator_status != 0") < validation.index("trainable[ordinal]")
    validation_launch = source.split("validate_sparse_inputs_kernel<<<", 1)[1].split(";", 1)[0]
    assert "fatal_estimator_status.data_ptr<int>()" in validation_launch


def _select(mode: int, offsets: tuple[int, int], cost: int, fatal_value: int = 0,
            estimator_value: int = 0, *, two_units: bool = False,
            bad_index: bool = False, bad_trainable: bool = False,
            many_units: bool = False) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run the native selector with caller-owned outputs and configurable input faults."""
    from cat.kernels import build

    build.ensure_lowrank_extension_loaded(".", os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"))
    device = "cuda"
    long = lambda values: torch.tensor(values, dtype=torch.int64, device=device)
    fatal = torch.tensor(fatal_value, dtype=torch.int32, device=device)
    estimator = torch.tensor(estimator_value, dtype=torch.int32, device=device)
    size = 600 if many_units else 4
    units = size if many_units else (2 if two_units else 1)
    trainable = list(range(size))
    indices = list(range(size))
    if bad_trainable:
        for index in range(0, size, 100):
            trainable[index] = size + index
    if bad_index:
        for index in range(0, size, 100):
            indices[index] = size + index
    def filled(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.full(shape, 99, dtype=dtype, device=device)
    outputs = {
        "active": filled((size,), torch.int64), "dormant": filled((size,), torch.int64),
        "active_count": long(99), "dormant_count": long(99),
        "scores": filled((units,), torch.float64), "keys": filled((units,), torch.int64),
        "order": filled((units,), torch.int64), "mask": filled((units,), torch.float32),
        "operation_counts": filled((8,), torch.int64), "requested_mass": filled((), torch.float64),
        "selected_mass": filled((), torch.float64), "overshoot": long(99),
        "digest": filled((4,), torch.int64), "scan_sums": filled(((size + 255) // 256,), torch.int64),
        "scan_offsets": filled(((size + 255) // 256,), torch.int64),
    }
    for index in range(8):
        outputs[f"descriptor_{index}"] = filled((1, 2), torch.int64)
    before = {name: value.clone() for name, value in outputs.items()}
    torch.ops.CAT.selector_select_out(
        long(trainable), long([]), long(list(range(size))),
        long(list(range(size)) if many_units else ([0, 0, 1, 1] if two_units else [0, 0, 0, 0])),
        long(list(range(size + 1)) if many_units else ([0, 2, 4] if two_units else offsets)), long(indices),
        long([1] * size if many_units else ([2, 2] if two_units else [cost])), long([-1] * units), long([0]), long([size]),
        torch.arange(1, size + 1, dtype=torch.float32, device=device), mode, 0, 0, 1 if many_units else (2 if two_units else 4), 123, 0,
        fatal, estimator, outputs["active"], outputs["dormant"], outputs["active_count"], outputs["dormant_count"],
        outputs["scores"], outputs["keys"], outputs["order"], outputs["mask"], outputs["operation_counts"],
        outputs["requested_mass"], outputs["selected_mass"], outputs["overshoot"],
        *(outputs[f"descriptor_{index}"] for index in range(8)), outputs["digest"], outputs["scan_sums"], outputs["scan_offsets"],
    )
    torch.cuda.synchronize()
    outputs.update(fatal=fatal, estimator=estimator)
    return outputs, before


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [3, 4])
@pytest.mark.parametrize("offsets,cost", [((0, 5), 5), ((-1, 4), 5), ((2, 1), 1),
                                         ((0, 9223372036854775807), 9223372036854775807)])
def test_variance_score_rejects_invalid_unit_offsets(mode: int, offsets: tuple[int, int], cost: int) -> None:
    """Malformed ranges latch 704 and publish zero counts in either variance mode."""
    result, _ = _select(mode, offsets, cost)
    assert result["fatal"].item() == 704
    assert result["active_count"].item() == 0
    assert result["dormant_count"].item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [3, 4])
def test_variance_score_accepts_exact_capacity(mode: int) -> None:
    """An endpoint at capacity preserves scores and selected coordinates."""
    result, _ = _select(mode, (0, 4), 4)
    assert result["fatal"].item() == 0
    assert result["scores"].tolist() == [2.5]
    assert result["mask"].tolist() == [1.0]
    assert result["selected_mass"].item() == 10.0
    assert result["active_count"].item() == 4
    assert result["dormant_count"].item() == 0
    assert result["active"].tolist() == [0, 1, 2, 3]


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [1, 3, 4])
@pytest.mark.parametrize("fatal,estimator", [(17, 0), (0, 19)])
def test_variance_score_preserves_preset_latches(mode: int, fatal: int, estimator: int) -> None:
    """Preset latches preserve all mutable outputs despite malformed inputs."""
    result, before = _select(mode, (0, 5), 5, fatal, estimator, bad_index=True, bad_trainable=True)
    assert result["fatal"].item() == fatal
    assert result["estimator"].item() == estimator
    for name, original in before.items():
        assert torch.equal(result[name], original), name


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [1, 3, 4])
def test_selector_fresh_early_validation_failure_clears_counts(mode: int) -> None:
    """Fresh unit-index validation failures leave empty published prefixes."""
    result, _ = _select(mode, (0, 4), 4, bad_index=True)
    assert result["fatal"].item() == 705
    assert result["active_count"].item() == 0
    assert result["dormant_count"].item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [1, 3, 4])
def test_selector_fresh_selection_failure_clears_counts(mode: int) -> None:
    """A valid score range with an invalid first offset fails in the selector."""
    result, _ = _select(mode, (1, 4), 3)
    assert result["fatal"].item() == 701
    assert result["active_count"].item() == 0
    assert result["dormant_count"].item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("mode,expected", [(3, [2, 3]), (4, [0, 1])])
def test_variance_modes_choose_opposite_scored_units(mode: int, expected: list[int]) -> None:
    """Maximum and minimum variance modes select different two-coordinate units."""
    result, _ = _select(mode, (0, 4), 4, two_units=True)
    assert result["fatal"].item() == 0
    assert result["scores"].tolist() == [1.5, 3.5]
    assert result["active_count"].item() == 2
    assert result["dormant_count"].item() == 2
    assert result["active"][:2].tolist() == expected


@pytest.mark.cuda
def test_random_selector_valid_route() -> None:
    """Random selection publishes a valid whole-unit partition."""
    result, _ = _select(1, (0, 4), 4, two_units=True)
    assert result["fatal"].item() == 0
    assert result["active_count"].item() == 2
    assert result["dormant_count"].item() == 2
    assert result["active"][:2].tolist() in ([0, 1], [2, 3])


@pytest.mark.cuda
@pytest.mark.parametrize("fatal,estimator", [(17, 0), (0, 19)])
def test_native_mode_zero_preserves_outputs_under_preset_latch(fatal: int, estimator: int) -> None:
    """Native mode zero preserves every output under either preset latch."""
    result, before = _select(0, (0, 5), 5, fatal, estimator, bad_trainable=True)
    assert result["fatal"].item() == fatal
    assert result["estimator"].item() == estimator
    for name, original in before.items():
        assert torch.equal(result[name], original), name


@pytest.mark.cuda
def test_native_mode_zero_fresh_failure_and_valid_partition() -> None:
    """Native mode zero handles a fresh offset error and a valid full partition."""
    failed, _ = _select(0, (1, 4), 3)
    assert failed["fatal"].item() == 701
    assert failed["active_count"].item() == 0
    assert failed["dormant_count"].item() == 0
    valid, _ = _select(0, (0, 4), 4)
    assert valid["fatal"].item() == 0
    assert valid["active_count"].item() == 4
    assert valid["dormant_count"].item() == 0
    assert valid["active"][:4].tolist() == [0, 1, 2, 3]


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [1, 3, 4])
def test_multiblock_unit_validation_preserves_first_error(mode: int) -> None:
    """Many invalid units retain their first error across parallel blocks."""
    result, _ = _select(mode, (0, 4), 4, many_units=True, bad_index=True)
    assert result["fatal"].item() == 705
    assert result["active_count"].item() == 0
    assert result["dormant_count"].item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize("mode", [1, 3, 4])
def test_multiblock_late_sparse_failure_preserves_first_error(mode: int) -> None:
    """Later sparse validation latches one of its concurrent errors and clears counts."""
    result, _ = _select(mode, (0, 4), 4, many_units=True, bad_trainable=True)
    assert result["fatal"].item() in (711, 716)
    assert result["active_count"].item() == 0
    assert result["dormant_count"].item() == 0
