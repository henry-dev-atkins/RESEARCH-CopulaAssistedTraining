"""Closed support cells and public workload dispatch for repaired families."""

from __future__ import annotations
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
from experiments.config import UseCaseConfig, load_and_validate_config
from experiments import runner
from experiments.runner import _build_workload


def test_wikitext_native_fp32_route_remains_explicit() -> None:
    """Native acquisition keeps its existing FP32 operand route when mixed mode is off."""

    source = Path("src/experiments/workloads/wikitext2.py").read_text(encoding="utf-8")
    start = source.index("        if native_mixed:")
    branch = source[start : source.index("        if op_name ==", start)]
    assert "native_mixed: bool = False" in source
    assert "graph_adjoint = graph_adjoint.to(dtype=torch.float32)" in branch
    assert "graph_source = graph_source.to(dtype=torch.float32)" in branch
    assert "torch.float16" not in branch[branch.index("        else:") :]


current_ROOT = Path("configs/test-suite")

TARGETS = (
    (
        "configs/test-suite/linear_mnist/reference_condition/experiment.toml",
        "experiments.workloads.mnist",
        "build_mnist_workload",
    ),
    (
        "configs/test-suite/heldout_linear_mnist/diagnostic/experiment.toml",
        "experiments.workloads.mnist",
        "build_mnist_workload",
    ),
    (
        "configs/test-suite/non_gaussian/student_mnist49/reference_condition/experiment.toml",
        "experiments.workloads.mnist",
        "build_mnist_workload",
    ),
    (
        "configs/test-suite/mnist_mlp/reference_condition/experiment.toml",
        "experiments.workloads.mnist",
        "build_mnist_workload",
    ),
    (
        "configs/test-suite/mnist_convnet/reference_condition/experiment.toml",
        "experiments.workloads.mnist",
        "build_mnist_workload",
    ),
    (
        "configs/test-suite/fashion_linear/reference_condition/experiment.toml",
        "experiments.workloads.fashion_mnist",
        "build_fashion_mnist_workload",
    ),
    (
        "configs/test-suite/fashion_mlp/reference_condition/experiment.toml",
        "experiments.workloads.fashion_mnist",
        "build_fashion_mnist_workload",
    ),
    (
        "configs/test-suite/fashion_convnet/reference_condition/experiment.toml",
        "experiments.workloads.fashion_mnist",
        "build_fashion_mnist_workload",
    ),
    (
        "configs/test-suite/cifar10_resnet18/reference_condition/experiment.toml",
        "experiments.workloads.cifar10",
        "build_cifar10_workload",
    ),
    (
        current_ROOT / "bert_glue_full/reference_condition/experiment.toml",
        "experiments.workloads.glue",
        "build_bert_glue_workload",
    ),
    (
        current_ROOT / "bert_glue_houlsby_peft/reference_condition/experiment.toml",
        "experiments.workloads.glue",
        "build_houlsby_peft_workload",
    ),
    (
        "configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml",
        "experiments.workloads.wikitext2",
        "build_transformer_workload",
    ),
    (
        "configs/test-suite/moe_wikitext2/reference_condition/experiment.toml",
        "experiments.workloads.wikitext2",
        "build_moe_workload",
    ),
    (
        "configs/test-suite/cifar10_kd/reference_condition/experiment.toml",
        "experiments.workloads.cifar10",
        "build_knowledge_distillation_workload",
    ),
    (
        "configs/test-suite/cifar10_loss_sampling/reference_condition/experiment.toml",
        "experiments.workloads.cifar10",
        "build_loss_prioritised_sampling_workload",
    ),
    (
        "configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml",
        "experiments.workloads.federated",
        "build_federated_workload",
    ),
    (
        "configs/test-suite/synthetic_binary_vqc120/reference_condition/experiment.toml",
        "experiments.workloads.quantum",
        "build_quantum_workload",
    ),
    (
        "configs/test-suite/quantum_vqc/reference_condition/experiment.toml",
        "experiments.workloads.quantum",
        "build_quantum_workload",
    ),
    (
        "configs/test-suite/non_gaussian/quantum_vqc_vine_252/reference_condition/experiment.toml",
        "experiments.workloads.quantum",
        "build_quantum_workload",
    ),
    (
        "configs/test-suite/movielens_dlrm/reference_condition/experiment.toml",
        "experiments.workloads.movielens",
        "build_movielens_workload",
    ),
    (
        "configs/test-suite/synthetic_gradient/reference_condition/experiment.toml",
        "experiments.workloads.synthetic",
        "build_generated_gradient_workload",
    ),
    (
        "configs/test-suite/synthetic_gradient_quadratic/reference_condition/experiment.toml",
        "experiments.workloads.synthetic",
        "build_generated_gradient_workload",
    ),
    (
        "configs/test-suite/synthetic_gradient_toeplitz/reference_condition/experiment.toml",
        "experiments.workloads.synthetic",
        "build_generated_gradient_workload",
    ),
    (
        "configs/test-suite/non_gaussian/synthetic_heavy_tail_copula/reference_condition/experiment.toml",
        "experiments.workloads.synthetic",
        "build_generated_gradient_workload",
    ),
    (
        "configs/test-suite/non_gaussian/vine_d8_synthetic/reference_condition/experiment.toml",
        "experiments.workloads.synthetic",
        "build_vine_d8_workload",
    ),
)


def test_movielens_and_federated_cat_routes_do_not_use_dense_exact_acquisition() -> None:
    from experiments.workloads import federated, movielens

    movielens_source = inspect.getsource(movielens._run_movielens_dlrm_cat)
    federated_source = inspect.getsource(federated._acquire_federated_selected_exact)
    assert "dense_exact_gradients" not in movielens_source
    assert "loss_value.backward()" not in movielens_source
    assert "_flatten_current_grads" not in movielens_source
    assert "dense_exact_gradients" not in federated_source
    assert "loss_value.backward()" not in federated_source
    assert "_flatten_current_grads" not in federated_source


def test_federated_test_suite_reference_route_uses_current_family_folder() -> None:
    """The federated bounded config uses the protocol-specific family folder."""

    old_path = Path("configs/test-suite/federated_cifar10/reference_condition/experiment.toml")
    new_path = Path(
            "configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml"
            )
    config = load_and_validate_config(new_path)

    assert not old_path.exists()
    assert new_path.is_file()
    assert config.use_case.name == "federated_cifar10_resnet18"
    assert config.use_case.protocol_id == "federated_cifar10_resnet18"
    assert config.protocol.values["card_id"] == "federated_cifar10_resnet18"


def test_unknown_protocol_fails_instead_of_selecting_a_workload_builder() -> None:
    """The public dispatcher must reject an unsupported protocol explicitly."""
    config = SimpleNamespace(
        use_case=UseCaseConfig(name="unknown", protocol_id="unknown")
    )
    with pytest.raises(runner.ConfigError, match="unsupported executable workload"):
        _build_workload(config)


@pytest.mark.parametrize(("path", "module_name", "builder_name"), TARGETS)
def test_target_reference_route_resolves_and_reaches_one_public_builder(
    path, module_name, builder_name, monkeypatch
) -> None:
    config = load_and_validate_config(Path(path))
    module = __import__(module_name, fromlist=[builder_name])
    sentinel = SimpleNamespace()
    monkeypatch.setattr(module, builder_name, lambda routed, **kwargs: sentinel)
    assert _build_workload(config) is sentinel


def test_claim_bearing_native_acquisition_bodies_do_not_use_dense_exact_gradients() -> None:
    from experiments.workloads import cifar10, mnist, quantum, wikitext2
    from experiments.workloads import quantum_vqc_120
    from experiments.workloads import quantum as quantum_vqc_252

    acquisition_functions = (
        mnist._acquire_vision_native_exact,
        cifar10._acquire_cifar10_native_exact,
        wikitext2._wikitext_native_exact,
        quantum_vqc_120.selected_vqc120_parameter_shift_gradient,
        quantum_vqc_252.selected_parameter_shift_gradient,
        quantum.build_quantum_workload,
    )
    for function in acquisition_functions:
        source = inspect.getsource(function)
        assert "dense_exact_gradients" not in source


def test_claim_bearing_native_cat_branches_do_not_call_dense_exact_gradients() -> None:
    """Check native CAT branches stay on native exact acquisition."""

    paths = (
        Path("src/experiments/workloads/mnist.py"),
        Path("src/experiments/workloads/cifar10.py"),
        Path("src/experiments/workloads/federated.py"),
        Path("src/experiments/workloads/wikitext2.py"),
    )
    bad: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or ast.unparse(node.func) != "dense_exact_gradients":
                continue
            chain: list[ast.AST] = []
            parent = parents.get(node)
            while parent is not None:
                chain.append(parent)
                parent = parents.get(parent)
            tests = [
                ast.get_source_segment(text, item.test) or ""
                for item in chain
                if isinstance(item, ast.If)
            ]
            if any("native_cat" in test or "selection_is_full_active" in test for test in tests):
                bad.append(f"{path}:{node.lineno}")

    assert bad == []


def test_selected_neural_acquisition_helpers_do_not_stage_full_gradients() -> None:
    """Selected neural acquisition helpers avoid full-gradient and dense-staging APIs."""

    from experiments.workloads import cifar10, federated, mnist

    functions = (
        mnist._acquire_vision_native_exact,
        cifar10._acquire_cifar10_native_exact,
        federated._acquire_federated_selected_exact,
    )
    forbidden = (
        "dense_exact_gradients",
        "torch.autograd.grad",
        "torch.autograd.backward",
        ".backward(",
        "_flatten_current_grads",
    )
    for function in functions:
        source = inspect.getsource(function)
        assert not any(token in source for token in forbidden), function.__name__


def test_selected_native_paths_do_not_interleave_dense_optimiser_work() -> None:
    from experiments.workloads import cifar10, federated, mnist, wikitext2

    functions = (
        mnist._acquire_vision_native_exact,
        cifar10._acquire_cifar10_native_exact,
        federated._acquire_federated_selected_exact,
        wikitext2._wikitext_native_exact,
    )
    forbidden = ("build_dense_optimiser", "torch.optim", "_flatten_current_grads")
    for function in functions:
        source = inspect.getsource(function)
        assert not any(token in source for token in forbidden), function.__name__


def test_federated_selected_acquisition_never_exposes_dormant_dense_values() -> None:
    """The federated neural CAT acquisition stays on its selected native path."""

    from experiments.workloads import federated

    source = inspect.getsource(federated._acquire_federated_selected_exact)
    assert "dense_exact_gradients" not in source
    assert "loss_value.backward()" not in source
    assert "_flatten_current_grads" not in source


def test_experiment_sources_do_not_restore_forbidden_runtime_hooks() -> None:
    """Check source files do not restore removed runtime hook names."""

    forbidden = (
        "after_" + "observe",
        "post_" + "evaluation",
        "checkpoint_" + "boundary",
        "calculated_step_" + "flops_provider",
    )
    paths = Path("src/experiments").rglob("*.py")
    hits: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                hits.append(f"{path}:{token}")

    assert hits == []


def test_claim_bearing_native_acquisition_bodies_do_not_use_autograd_grad() -> None:
    from experiments.workloads import wikitext2

    functions = (
        wikitext2._wikitext_native_exact,
        wikitext2._wikitext_explicit_adjoint,
        wikitext2._flat_parameter_value,
        wikitext2._copy_parameter_value,
        wikitext2._linear_adjoint,
        wikitext2._emit_linear_parameter_values,
        wikitext2._layer_norm_adjoint,
        wikitext2._gelu_adjoint,
        wikitext2._cross_entropy_logits_adjoint,
        wikitext2._attention_adjoint,
        wikitext2._dense_ffn_adjoint,
        wikitext2._moe_ffn_adjoint,
    )
    forbidden = (
        "torch.autograd.grad",
        "torch.autograd.backward",
        "torch.func.grad",
        "torch.func.vjp",
        "torch.func.jacrev",
        "torch.autograd.functional",
        ".backward(",
        "register_hook",
        "dense_exact_gradients",
        ".grad",
    )
    for function in functions:
        source = inspect.getsource(function)
        for token in forbidden:
            assert token not in source, (function.__name__, token)


def test_wikitext_native_selected_linear_branch_does_not_call_dense_parameter_helpers() -> None:
    from experiments.workloads import wikitext2

    source = inspect.getsource(wikitext2._emit_linear_parameter_values)
    native_start = source.index("if name in native_names:")
    fallback_start = source.index(
        "    weight_adjoint, bias_adjoint = _linear_parameter_adjoint", native_start
    )
    native_branch = source[native_start:fallback_start]

    assert "_linear_adjoint" not in native_branch
    assert "_linear_parameter_adjoint" not in native_branch
    assert "_copy_parameter_value" not in native_branch
def test_f010_vqc252_owner_and_seed_behaviour():
    import ast
    from experiments.workloads import quantum
    cat_tree = ast.parse((Path("src/cat/quantum_vqc_252.py")).read_text(encoding="utf-8"))
    workload_tree = ast.parse((Path("src/experiments/workloads/quantum.py")).read_text(encoding="utf-8"))
    public = {"VQC252Model", "VQC252StatevectorShotBackend", "vqc252_sampled_bce_and_selected_parameter_shift", "selected_parameter_shift_gradient"}
    assert {"VQC252Model", "VQC252StatevectorShotBackend", "vqc252_sampled_bce_and_selected_parameter_shift", "selected_parameter_shift_gradient"} <= {node.name for node in workload_tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assert not public & {node.name for node in cat_tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assert quantum.vqc252_sampled_bce_and_selected_parameter_shift.__module__ == "experiments.workloads.quantum"
    first = quantum.derive_seed(0, "python")
    second = quantum.derive_seed(0, "python")
    assert first == second and 0 <= first < 2**63


def test_f035_quantum_workload_owns_scientific_helpers() -> None:
    """VQC252 scientific helpers must not be imported from cat."""

    cat_source = Path("src/cat/quantum_vqc_252.py").read_text(encoding="utf-8")
    workload_source = Path("src/experiments/workloads/quantum.py").read_text(encoding="utf-8")

    assert "from cat.quantum_vqc_252 import" not in workload_source
    assert "QuantumParameterBlockMarker" not in cat_source
    assert "QuantumParameterBlockMarker" not in workload_source

