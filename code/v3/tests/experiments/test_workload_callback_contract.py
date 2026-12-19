"""Static callback contracts for every ordinary workload family."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from cat import CATOptions
from cat.common import CATConfigurationError
from experiments.workloads import _reference


WORKLOAD_FAMILIES = (
    "cifar10",
    "mnist",
    "wikitext2",
    "glue",
    "federated",
    "movielens",
    "quantum",
    "synthetic",
)


def test_all_workload_routes_share_the_reference_cat_step_boundary(repository_root: Path) -> None:
    """Workload routes resolve through the single shared CAT construction boundary."""

    reference_source = (repository_root / "src/experiments/workloads/_reference.py").read_text(
        encoding="utf-8"
    )
    reference_tree = ast.parse(reference_source)
    imported_builders = {
        alias.name
        for node in ast.walk(reference_tree)
        if isinstance(node, ast.ImportFrom) and node.module == "cat"
        for alias in node.names
        if alias.name == "build_cat_step"
    }
    called_builders = {
        node.func.id
        for node in ast.walk(reference_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }

    assert imported_builders == {"build_cat_step"}
    assert "build_cat_step" in called_builders

    for path in sorted((repository_root / "src/experiments/workloads").glob("*.py")):
        if path.name == "_reference.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert not any(
            isinstance(node, ast.ImportFrom)
            and node.module == "cat"
            and any(alias.name == "build_cat_step" for alias in node.names)
            for node in ast.walk(tree)
        ), path


def test_workload_callbacks_receive_counted_coordinates_without_cat_internals(repository_root: Path) -> None:
    """The shared workload boundary exposes selected coordinates and counts without estimator internals."""

    source = (repository_root / "src/experiments/workloads/_reference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    callbacks = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in {"forward", "public_exact"}
    }
    assert set(callbacks) == {"forward", "public_exact"}
    for name, node in callbacks.items():
        arguments = {argument.arg for argument in node.args.args + node.args.kwonlyargs}
        assert {"active_indices", "active_count"} <= arguments, name
        assert "estimator" not in arguments
        assert "cat_step" not in arguments
    forward_source = ast.get_source_segment(source, callbacks["forward"])
    exact_source = ast.get_source_segment(source, callbacks["public_exact"])
    assert forward_source is not None and "active_indices=active_indices" in forward_source
    assert exact_source is not None and '"active_indices": active_indices' in exact_source


def _prepared_linear_owner(kind: str, *, failure: str = "", recorder: object = None) -> tuple:
    """Bind real Linear-MNIST computation with observable private batch ownership."""
    import weakref
    from dataclasses import replace
    from experiments.config import load_and_validate_config
    from experiments.workloads.mnist import MNISTLinear
    from experiments.workloads.quantum import VQC252Batch, VQC120Batch
    config = load_and_validate_config(Path("configs/paper-suite/linear_mnist/cat_ar0p1_zero_random_gradient_cpp/seed0/experiment.toml"))
    config = replace(config, data=replace(config.data, batch_size=2), cat=replace(config.cat, warmup_steps=0))
    model = MNISTLinear().cuda()
    observed: dict = {"preparations": 0, "forward_ids": [], "loss_ids": [], "weak": []}
    saved: dict = {}
    residual = torch.empty((2, 10), device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")

    def tensors(batch: object) -> tuple:
        """Read existing container shapes without changing the batch object."""
        if isinstance(batch, dict):
            return batch["inputs"], batch["targets"]
        if isinstance(batch, tuple):
            return batch
        return batch.inputs, batch.targets

    def prepare(batch: tuple, *, step: int) -> object:
        """Materialise one input allocation and preserve its reference for the test."""
        observed["preparations"] += 1
        if failure == "prepare":
            raise RuntimeError("injected prepare")
        inputs, targets = tensors(batch)
        inputs = inputs.clone()
        observed["weak"].append(weakref.ref(inputs))
        if kind == "mapping":
            batch["inputs"] = inputs
            return batch
        if kind == "tuple":
            return inputs, targets
        if kind == "vqc252":
            return VQC252Batch(inputs, targets, (2 * step, 2 * step + 1))
        if kind == "vqc120":
            return VQC120Batch(inputs, targets, (2 * step, 2 * step + 1))
        return {"inputs": inputs, "targets": targets}

    def forward(batch: object, *, step: int, **kwargs: object) -> torch.Tensor:
        """Run the actual classifier and save only its acquisition inputs."""
        observed["forward_ids"].append((step, id(batch), tuple(id(x) for x in tensors(batch))))
        if failure == "forward":
            raise RuntimeError("injected forward")
        inputs, targets = tensors(batch)
        logits = model(inputs)
        if failure != "recorder":
            saved.update(inputs=inputs, targets=targets, logits=logits)
        return logits

    def loss(prediction: torch.Tensor, batch: object, *, step: int) -> torch.Tensor:
        """Require the exact forward object before evaluating real cross entropy."""
        observed["loss_ids"].append((step, id(batch), tuple(id(x) for x in tensors(batch))))
        assert observed["loss_ids"][-1] == observed["forward_ids"][-1]
        if failure == "loss":
            saved.clear()
            raise RuntimeError("injected loss")
        return torch.nn.functional.cross_entropy(prediction, tensors(batch)[1])

    def exact(loss_value: torch.Tensor, *, active_indices: torch.Tensor, active_count: torch.Tensor,
              exact_out: torch.Tensor, step: int) -> None:
        """Emit actual native compact gradients and clear workload-owned sources."""
        if failure == "exact":
            saved.clear()
            raise RuntimeError("injected exact")
        torch.ops.CAT.linear_selected_row_backward_values(saved["inputs"].flatten(1).contiguous(),
            saved["logits"].detach().contiguous(), saved["targets"], residual,
            active_indices, active_count, owner.selector.fatal_selector_status,
            owner.estimator.fatal_estimator_status, exact_out)
        expected = torch.autograd.grad(loss_value, tuple(model.parameters()))
        dense = torch.cat([value.flatten() for value in expected])
        count = int(active_count)
        torch.testing.assert_close(exact_out[:count], dense[active_indices[:count]], rtol=1e-5, atol=1e-6)
        saved.clear()

    owner = _reference.build_public_cat_step(config=config, model=model, forward_fn=forward,
        loss_fn=loss, exact_fn=exact, planned_steps=3, recorder=recorder,
        prepare_batch_fn=None if kind == "none" else prepare)
    return owner, observed


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ("dict", "mapping", "tuple", "vqc252", "vqc120"))
def test_public_prepared_batch_is_materialised_once_and_shared(kind: str) -> None:
    """Three public steps consume the same prepared object once per callback chain."""
    owner, observed = _prepared_linear_owner(kind)
    for step in range(3):
        inputs = torch.linspace(-0.5, 0.5, 1568, device="cuda").reshape(2, 1, 28, 28) + step / 10
        targets = torch.tensor([step, step + 1], device="cuda")
        batch = {"inputs": inputs, "targets": targets} if kind == "mapping" else (inputs, targets)
        output = owner.step(batch, global_step=step)
        assert isinstance(output.prediction, torch.Tensor)
        assert observed["preparations"] == step + 1
    torch.cuda.synchronize()
    assert owner.report()["completed_global_step"] == 2
    assert owner._prepare_batch is not None
    assert owner._host_failed_step < 0
    source_root = Path(__file__).parents[2] / "src/experiments/workloads"
    consumers = []
    for source in source_root.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "build_public_cat_step":
                keywords = {keyword.arg for keyword in node.keywords}
                if "prepare_batch_fn" in keywords:
                    consumers.append(source.name)
    assert consumers.count("cifar10.py") == 2


@pytest.mark.cuda
@pytest.mark.parametrize("failure", ("prepare", "forward", "loss", "exact"))
def test_public_prepared_batch_failure_releases_handoff(failure: str) -> None:
    """Callback exceptions release composition state before any attempted resubmission."""
    import gc
    owner, observed = _prepared_linear_owner("dict", failure=failure)
    batch = (torch.ones((2, 1, 28, 28), device="cuda"), torch.tensor([0, 1], device="cuda"))
    with pytest.raises(RuntimeError, match="injected " + failure):
        owner.step(batch, global_step=0)
    assert owner._host_failed_step == 0
    with pytest.raises(RuntimeError, match="cannot submit after a synchronous failure"):
        owner.step(batch, global_step=1)
    assert observed["preparations"] == 1
    gc.collect()
    assert all(reference() is None for reference in observed["weak"])


@pytest.mark.cuda
def test_public_prepared_batch_recorder_failure_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorder interruption terminates the step and releases prepared input storage."""
    import gc
    import weakref
    from cat.recording import StepRecorder
    recorder = StepRecorder(None)
    original = recorder.end_section

    def fail_after_forward(section: str, **kwargs: object) -> None:
        """Inject the recorder boundary failure after the actual forward completes."""
        original(section, **kwargs)
        if section == "forward":
            raise RuntimeError("injected recorder")

    monkeypatch.setattr(recorder, "end_section", fail_after_forward)
    owner, observed = _prepared_linear_owner("dict", failure="recorder", recorder=recorder)
    owner_ref = weakref.ref(owner)
    batch = (torch.ones((2, 1, 28, 28), device="cuda"), torch.tensor([0, 1], device="cuda"))
    with pytest.raises(RuntimeError, match="injected recorder"):
        owner.step(batch, global_step=0)
    assert owner._host_failed_step == 0
    assert len(observed["weak"]) == 1 and observed["weak"][0]() is None
    with pytest.raises(RuntimeError, match="cannot submit after a synchronous failure"):
        owner.step(batch, global_step=1)
    assert observed["preparations"] == 1
    del owner
    gc.collect()
    assert owner_ref() is None
    assert observed["weak"][0]() is None


@pytest.mark.cuda
def test_public_unprepared_batch_keeps_callback_identity() -> None:
    """No-preparer composition keeps the actual device batch and native numerical path."""
    owner, observed = _prepared_linear_owner("none")
    batch = (torch.ones((2, 1, 28, 28), device="cuda"), torch.tensor([0, 1], device="cuda"))
    output = owner.step(batch, global_step=0)
    torch.cuda.synchronize()
    assert observed["preparations"] == 0
    assert observed["forward_ids"] == observed["loss_ids"]
    assert observed["forward_ids"][0][2] == tuple(id(value) for value in batch)
    assert isinstance(output.prediction, torch.Tensor)
    assert owner._prepare_batch is None
    assert owner.report()["completed_global_step"] == 0


def test_estimator_settings_have_single_public_owner() -> None:
    import ast
    import os
    from pathlib import Path

    root = Path(__file__).parents[2]

    def parse(relative: str) -> ast.Module:
        return ast.parse((root / relative).read_text(encoding="utf-8"), filename=relative)

    def fields(tree: ast.Module, class_name: str) -> set[str]:
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
        assert len(classes) == 1
        result: set[str] = set()
        for node in classes[0].body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                result.add(node.target.id)
            if isinstance(node, ast.Assign):
                result.update(target.id for target in node.targets if isinstance(target, ast.Name))
        return result

    def imports(tree: ast.AST) -> set[str]:
        result: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                result.update(alias.name for alias in node.names)
        return result

    def assignments(tree: ast.AST) -> set[str]:
        result: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        result.add(target.id)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                result.add(node.target.id)
        return result

    source_paths: list[str] = []
    for directory, _, filenames in os.walk(root / "src"):
        for filename in filenames:
            if filename.endswith(".py"):
                source_paths.append((Path(directory) / filename).relative_to(root).as_posix())
    source_paths.sort()
    resolver_definitions: list[str] = []
    helper_references: list[tuple[str, str]] = []
    for relative in source_paths:
        text = (root / relative).read_text(encoding="utf-8")
        tree = ast.parse(text, filename=relative)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "estimator_options":
                resolver_definitions.append(relative)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and any(alias.name == "lowrank_estimator_settings" for alias in node.names):
                helper_references.append((relative, "import"))
            if isinstance(node, ast.Name) and node.id == "lowrank_estimator_settings":
                helper_references.append((relative, "name"))
            if isinstance(node, ast.Attribute) and node.attr == "lowrank_estimator_settings":
                helper_references.append((relative, "attribute"))
        if "lowrank_estimator_settings" in text:
            helper_references.append((relative, "export-or-text"))
    assert resolver_definitions == ["src/experiments/workloads/_reference.py"]
    assert helper_references == []
    options = parse("src/cat/options.py")
    assert fields(options, "EstimatorOptions") == {
        "name",
        "lowrank",
        "psd",
        "history",
        "student_t_copula",
        "vine_copula",
        "analytic_gaussian",
    }
    assert fields(options, "LowRankOptions") >= {
        "r_max",
        "projection_ridge",
        "write_conditional_variance",
        "write_unconditional_variance",
        "write_conditional_trace",
        "write_unconditional_trace",
        "write_rb_gain",
    }
    assert "settings" not in fields(options, "EstimatorOptions")
    assert "settings" not in fields(options, "CATOptions")
    assert "estimator_settings" not in fields(options, "CATOptions")
    consumers = ("src/experiments/workloads/cifar10.py", "src/experiments/workloads/federated.py", "src/experiments/workloads/glue.py", "src/experiments/workloads/mnist.py", "src/experiments/workloads/movielens.py", "src/experiments/workloads/quantum.py", "src/experiments/runner.py", "src/experiments/measurements.py", "src/experiments/workloads/wikitext2.py")
    stale = {"src/experiments/workloads/cifar10.py", "src/experiments/workloads/glue.py", "src/experiments/workloads/movielens.py", "src/experiments/workloads/wikitext2.py"}
    for relative in consumers:
        tree = parse(relative)
        assert not [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "estimator_options"]
        assert not [node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "estimator_settings"]
        assert "estimator_settings" not in assignments(tree)
        assert "lowrank_estimator_settings" not in imports(tree)
        if relative in stale:
            assert "estimator_options" not in imports(tree)
    assert "estimator_options" in imports(parse("src/experiments/workloads/mnist.py"))


def _apply_update_definitions(module_name: str) -> tuple[ast.FunctionDef, ...]:
    source_path = Path(__file__).parents[2] / "src" / "experiments" / "workloads" / f"{module_name}.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    return tuple(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "apply_update"
    )


def _return_expressions(function: ast.FunctionDef) -> tuple[ast.expr | None, ...]:
    return tuple(
        statement.value
        for node in ast.walk(function)
        if isinstance(node, ast.Return)
        for statement in (node,)
    )


@pytest.mark.parametrize("module_name", WORKLOAD_FAMILIES)
def test_every_workload_route_callback_returns_shared_step_result(module_name: str) -> None:
    """CAT, dense and disabled branches must return the common result type."""

    callbacks = _apply_update_definitions(module_name)
    assert callbacks, f"{module_name} must define an apply_update callback"
    module_source = (
        Path(__file__).parents[2]
        / "src"
        / "experiments"
        / "workloads"
        / f"{module_name}.py"
    ).read_text(encoding="utf-8")
    assert "_StepResult" in module_source
    assert "_StepResult" in module_source

    for callback in callbacks:
        assert ast.unparse(callback.returns) == "_StepResult"
        returns = _return_expressions(callback)
        assert returns
        assert all(value is not None for value in returns)
        for value in returns:
            text = ast.unparse(value)
            assert (
                "_empty_update_result" in text
                or "_completed_update_result" in text
                or "_StepResult(" in text
                or "_apply_" in text
                or "result" in text
            )


@pytest.mark.cuda
def test_direct_compact_exact_out_non_prefix_zero_count_poison_suffix_and_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write selected non-prefix CUDA values directly into the compact output."""

    if not torch.cuda.is_available():
        pytest.fail("CUDA is required; CPU fallback is unsupported.")
    captured: dict[str, object] = {}
    from types import SimpleNamespace
    from cat.options import ConstantSchedule, OptimizerOptions
    optimizer = OptimizerOptions(
        rule="sgd",
        learning_rate=0.1,
        weight_decay=0.0,
        weight_decay_mode="none",
        weight_decay_scope="none",
        grad_clip_norm=0.0,
        grad_clip_scope="none",
        momentum=None,
        beta1=None,
        beta2=None,
        eps=None,
        lr_schedule=ConstantSchedule(),
    )

    def fake_build_cat_step(model: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        _reference,
        "public_cat_options",
            lambda _config: (CATOptions(seed=0, closure="gradient", compute_level="tensor", planned_steps=1, active_ratio=1.0, optimizer=optimizer), object(), object(), object()),
    )
    monkeypatch.setattr(_reference, "build_cat_step", fake_build_cat_step)
    dense = torch.arange(16, dtype=torch.float32, device="cuda")
    active = torch.tensor([3, 9, 12, 1000], dtype=torch.int64, device="cuda")
    count = torch.tensor(3, dtype=torch.int64, device="cuda")

    def exact_fn(loss: object, *, active_indices: torch.Tensor, active_count: torch.Tensor, exact_out: torch.Tensor, step: int) -> None:
        del loss, active_count, step
        exact_out.fill_(float("nan"))
        exact_out[:3].copy_(dense.index_select(0, active_indices[:3]))

    _reference.build_public_cat_step(
        config=object(), model=torch.nn.Linear(1, 1, device="cuda"),
        forward_fn=lambda batch, **kwargs: batch,
        loss_fn=lambda prediction, batch, *, step: torch.zeros((), device="cuda"),
        exact_fn=exact_fn, planned_steps=1,
    )
    exact_values_fn = captured["exact_values_fn"]
    exact_out = torch.empty(16, dtype=torch.float32, device="cuda")
    exact_values_fn(object(), object(), object(), active_indices=active, active_count=count, exact_out=exact_out, global_step=0, recorder=None)
    torch.cuda.synchronize()
    torch.testing.assert_close(exact_out[:3], dense.index_select(0, torch.tensor([3, 9, 12], device="cuda")))
    assert bool(torch.isnan(exact_out[3:]).all().detach().cpu().item())

    def returning_exact(loss: object, **kwargs: object) -> torch.Tensor:
        del loss, kwargs
        return torch.zeros(16, device="cuda")

    _reference.build_public_cat_step(
        config=object(), model=torch.nn.Linear(1, 1, device="cuda"),
        forward_fn=lambda batch, **kwargs: batch,
        loss_fn=lambda prediction, batch, *, step: torch.zeros((), device="cuda"),
        exact_fn=returning_exact, planned_steps=1,
    )
    with pytest.raises(CATConfigurationError, match="return None"):
        captured["exact_values_fn"](object(), object(), object(), active_indices=active, active_count=count, exact_out=exact_out, global_step=0, recorder=None)


def test_multiline_callback_and_active_selection_source_has_no_host_reads_or_synchronisation() -> None:
    """CAT callbacks and active-selection bridges stay on CUDA until their caller-owned output is written."""

    root = Path(__file__).parents[2]
    callback_sources: list[str] = []
    for path in (root / "src" / "cat" / "step.py", *(root / "src" / "experiments" / "workloads").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
                "_call_exact",
                "_select",
                "cat_exact",
                "public_exact",
                "_selection_for_quantum_helper",
                "wikitext_cat_exact",
            }:
                callback_sources.append(ast.get_source_segment(path.read_text(encoding="utf-8"), node) or "")
    joined = "\n".join(callback_sources)
    for token in (".item(", ".tolist(", "torch.cuda.synchronize(", ".synchronize(", "wait_stream("):
        assert token not in joined
    for name in ("sampled_probability", "probability"):
        module_root = root / "src" / "experiments" / "workloads"
        source_path = module_root / ("quantum_vqc_120.py" if name == "sampled_probability" else "quantum.py")
        source = source_path.read_text(encoding="utf-8")
        if name == "probability":
            tree = ast.parse(source)
            source = next(
                ast.get_source_segment(source, node) or ""
                for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef) and node.name == "VQC252StatevectorShotBackend"
            )
            assert name in source
            if name == "sampled_probability":
                assert ".cpu()" in source
            else:
                assert "sampled_probability" in source
                assert ".cpu()" in source
