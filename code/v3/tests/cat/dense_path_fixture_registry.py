"""Executable dense-path guard fixtures for claim-bearing support tuples."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import partial
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Mapping

import torch

from cat.common import CATConfigurationError, SupportKey
from cat.dense_guard import DenseGuard
from cat.diagnostics import DensePathGuard, dense_path_fixture_id
from cat.kernels import build
from cat.kernels.build import BuildOptions, ensure_lowrank_extension_loaded
from experiments import runner
from experiments.measurements import UnifiedMeasurements
from experiments.outputs import initial_ordinary_status
from experiments.training import run_training


DensePathFixture = Callable[[], dict[str, Any]]


DENSE_PATH_SUPPORT_KEYS: tuple[SupportKey, ...] = (
    ("mnist_linear", "linear_row", "gradient", "cpp_kernel"),
    ("fashion_linear", "linear_row", "gradient", "cpp_kernel"),
    ("mnist_mlp", "linear_row", "gradient", "cpp_kernel"),
    ("fashion_mlp", "linear_row", "gradient", "cpp_kernel"),
    ("mnist_convnet", "convnet_natural_component", "gradient", "cpp_kernel"),
    ("mnist_convnet", "conv_out_channel", "gradient", "cpp_kernel"),
    ("mnist_convnet", "conv_out_channel", "parameter", "cpp_kernel"),
    ("fashion_convnet", "convnet_natural_component", "gradient", "cpp_kernel"),
    ("fashion_convnet", "conv_out_channel", "gradient", "cpp_kernel"),
    ("fashion_convnet", "conv_out_channel", "parameter", "cpp_kernel"),
    ("cifar10_resnet18", "resnet_natural_component", "gradient", "cpp_kernel"),
    ("cifar10_resnet18", "residual_block", "gradient", "cpp_kernel"),
    ("cifar10_resnet18", "residual_block", "parameter", "cpp_kernel"),
    ("transformer_wikitext2", "transformer_natural_component", "gradient", "cpp_kernel"),
    ("transformer_wikitext2", "ffn_block", "parameter", "cpp_kernel"),
    ("transformer_wikitext2", "attention_head", "gradient", "cpp_kernel"),
    ("moe_wikitext2", "expert", "gradient", "cpp_kernel"),
    ("moe_wikitext2", "expert", "parameter", "cpp_kernel"),
    ("moe_wikitext2", "attention_head", "gradient", "cpp_kernel"),
    ("cifar10_kd", "resnet_natural_component", "gradient", "cpp_kernel"),
    ("cifar10_loss_sampling", "resnet_natural_component", "gradient", "cpp_kernel"),
)


_REFERENCE_CONFIGS: dict[str, Path] = {
    "mnist_linear": Path("configs/test-suite/linear_mnist/cat_ar0p1_lre_random_gradient_cpp/experiment.toml"),
    "fashion_linear": Path("configs/test-suite/fashion_linear/reference_condition/experiment.toml"),
    "mnist_mlp": Path("configs/test-suite/mnist_mlp/reference_condition/experiment.toml"),
    "fashion_mlp": Path("configs/test-suite/fashion_mlp/reference_condition/experiment.toml"),
    "mnist_convnet": Path("configs/test-suite/mnist_convnet/reference_condition/experiment.toml"),
    "fashion_convnet": Path("configs/test-suite/fashion_convnet/reference_condition/experiment.toml"),
    "cifar10_resnet18": Path("configs/test-suite/cifar10_resnet18/reference_condition/experiment.toml"),
    "transformer_wikitext2": Path("configs/test-suite/transformer_wikitext2/reference_condition/experiment.toml"),
    "moe_wikitext2": Path("configs/test-suite/moe_wikitext2/reference_condition/experiment.toml"),
    "cifar10_kd": Path("configs/test-suite/cifar10_kd/reference_condition/experiment.toml"),
    "cifar10_loss_sampling": Path("configs/test-suite/cifar10_loss_sampling/reference_condition/experiment.toml"),
}

_SPARSIFY_FIELDS = (
    "adapters",
    "attention_heads",
    "conv",
    "embedding",
    "experts",
    "ffn_blocks",
    "layernorm",
    "linear",
    "lm_head",
    "quantum_parameters",
    "residual_blocks",
)


def _ordinary_fixture_config(support_key: SupportKey) -> Any:
    """Build one current schema config for the requested claim-bearing route."""

    protocol_id, unit, closure, compute_level = support_key
    source = _REFERENCE_CONFIGS.get(protocol_id)
    if source is None:
        raise CATConfigurationError(f"No ordinary fixture config is registered for {protocol_id!r}.")
    document = deepcopy(runner.resolve_extends(source, runner.load_toml(source)))
    cat = document["CAT"]
    cat["closure"] = closure
    cat["compute_level"] = compute_level
    cat["warmup_steps"] = 0
    cat["selector"]["unit"] = unit
    if protocol_id == "moe_wikitext2" and closure == "parameter":
        cat["selector"]["name"] = "random_sparse_architectural"
    document["data"]["num_workers"] = 0
    document["training"]["max_steps"] = 1
    document["training"]["validation_max_batches"] = 0
    return runner.validate_resolved_config(
        document,
        source_config=source,
        enforce_filename_product=False,
    )


def _workload_state_digest(workload: Any) -> str:
    """Hash the post-step model state after the guard has stopped monitoring."""

    digest = hashlib.sha256()
    for name, value in workload.model.state_dict().items():
        digest.update(str(name).encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def require_ordinary_fixture_evidence(evidence: Mapping[str, Any]) -> None:
    """Reject evidence that does not prove one ordinary workload step."""

    required = {
        "support_key",
        "trajectory_kind",
        "completed_steps",
        "state_digest",
        "guard_summary",
        "native_records",
    }
    missing = sorted(required - set(evidence))
    if missing:
        raise CATConfigurationError(
            "ordinary dense-path fixture evidence is incomplete: " + ", ".join(missing)
        )
    command_path = str(evidence.get("command_path", ""))
    if "smoke" in command_path.lower():
        raise CATConfigurationError("smoke-only dense-path evidence is not claim-bearing evidence")
    if evidence["trajectory_kind"] != "ordinary_training" or int(evidence["completed_steps"]) != 1:
        raise CATConfigurationError("ordinary dense-path fixture requires one completed training step")
    if not isinstance(evidence["state_digest"], str) or len(evidence["state_digest"]) != 64:
        raise CATConfigurationError("ordinary dense-path fixture state digest is malformed")


def _fixture_id(support_key: SupportKey) -> str:
    return dense_path_fixture_id(support_key)


def run_dense_path_fixture(support_key: SupportKey) -> dict[str, Any]:
    if _needs_isolated_verification_build():
        return _run_fixture_subprocess(support_key)
    return _run_dense_path_fixture(support_key)


def _needs_isolated_verification_build() -> bool:
    return build._cat_ops_have(("probe_cuda",)) and not build._cat_ops_have(
        build._REQUIRED_VERIFICATION_OPS
    )


def _run_fixture_subprocess(support_key: SupportKey) -> dict[str, Any]:
    payload = json.dumps({"support_key": list(support_key)})
    code = (
        "import json, pathlib, sys; "
        "root = pathlib.Path.cwd(); "
        "sys.path.insert(0, str(root / 'src')); "
        "sys.path.insert(0, str(root)); "
        "from tests.cat.dense_path_fixture_registry import _run_dense_path_fixture; "
        f"payload = json.loads({payload!r}); "
        "result = _run_dense_path_fixture(tuple(payload['support_key'])); "
        "print(json.dumps(result, sort_keys=True))"
    )
    environment = dict(os.environ)
    environment["CAT_VERIFY_CUDA_API"] = "1"
    existing = environment.get("PYTHONPATH")
    prefix = os.pathsep.join((str(Path.cwd() / "src"), str(Path.cwd())))
    environment["PYTHONPATH"] = prefix if not existing else os.pathsep.join((prefix, existing))
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path.cwd(),
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise CATConfigurationError(f"Dense path fixture subprocess failed: {detail}")
    output_lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not output_lines:
        raise CATConfigurationError("Dense path fixture subprocess produced no JSON evidence.")
    result = json.loads(output_lines[-1])
    # normalize support_key to tuple for in-process compatibility
    if isinstance(result, dict) and "support_key" in result and isinstance(result["support_key"], list):
        result["support_key"] = tuple(result["support_key"])
    return result


def _run_dense_path_fixture(support_key: SupportKey) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise CATConfigurationError("Dense path fixture requires CUDA.")
    fixture_id = _fixture_id(support_key)
    config = _ordinary_fixture_config(support_key)
    workload = runner._build_workload(config)
    result_dir = Path("temp/dense_path_fixtures") / fixture_id
    result_dir.mkdir(parents=True, exist_ok=True)
    resolved_digest = hashlib.sha256(
        runner.serialize_resolved_toml_utf8(config.raw)
    ).hexdigest()
    status = initial_ordinary_status(
        source_config=config.source_config,
        resolved_toml_sha256=resolved_digest,
    )
    terminal_metadata = runner._ordinary_terminal_metadata(
        config,
        result_dir,
        status,
        {},
    )
    recorder = UnifiedMeasurements(
        result_dir,
        event_capacity=1,
        config=config,
        workload=workload,
        claim_role=None,
        required_flop_validation_cases=(),
        claim_flop_validation_evidence_validated=False,
    )
    dense_guard = DenseGuard()
    path_guard = DensePathGuard(
        dense_guard,
        fixture_id=fixture_id,
        section="dense_path_fixture",
        full_domain_size=64,
        enable_allocator_history=True,
        enable_native_cuda_api=True,
    )
    native_cuda_api_recording_enabled = bool(path_guard.enable_native_cuda_api)
    # if claim-bearing fixture requires native CUDA API recording, raise before loading compiled extensions
    if not native_cuda_api_recording_enabled:
        raise CATConfigurationError("Dense path fixture requires native CUDA API recording.")
    # The extension is setup work. DensePathGuard monitors only the ordinary
    # training step, so extension loading completes before guard entry.
    ensure_lowrank_extension_loaded(
        ".",
        os.environ.get("TORCH_EXTENSIONS_DIR", "temp/torch_extensions"),
        BuildOptions("release", (), verification_callbacks=True),
    )
    with path_guard:
        run_training(
            workload=workload,
            batches=runner._training_batches(workload.train_loader, config),
            recorder=recorder,
            runtime=workload.metadata.get("cat_runtime"),
            terminal_metadata=terminal_metadata,
            planned_steps=1,
            snapshot_after_steps=workload.snapshot_after_steps,
            snapshot_writer=workload.snapshot_writer,
        )
    allocation_count = _allocator_history_allocation_count(path_guard)
    if allocation_count != 0:
        dense_guard.record_forbidden_event(
            "forbidden_hot_path_cuda_allocation_count",
            section="dense_path_fixture",
            detail=f"{fixture_id}: allocator history recorded {allocation_count} allocation events",
        )
    records = path_guard.cuda_api_records()
    evidence = {
        "fixture_id": fixture_id,
        "support_key": support_key,
        "command_path": "experiments.runner._build_workload -> experiments.training.run_training",
        "trajectory_kind": "ordinary_training",
        "completed_steps": 1,
        "state_digest": _workload_state_digest(workload),
        "guard_summary": dense_guard.summary(),
        "allocator_history_recorded": True,
        "allocator_history_allocation_count": allocation_count,
        "native_cuda_api_recording_enabled": native_cuda_api_recording_enabled,
        "native_records": list(records),
        "outcome": "violated_dense_guard" if not dense_guard.passed else "passed",
    }
    require_ordinary_fixture_evidence(evidence)
    return evidence


def _prepare_native_route_smoke(support_key: SupportKey) -> dict[str, Any]:
    """Prepare CUDA tensors before guarded native sparse operations run."""

    if support_key[0] in {"transformer_wikitext2", "moe_wikitext2"}:
        return _prepare_wikitext_native_route_smoke(support_key)
    if support_key[1] in {"convnet_natural_component", "conv_out_channel", "resnet_natural_component", "residual_block"}:
        return _prepare_vision_native_route_smoke()
    if support_key[1] != "linear_row":
        raise CATConfigurationError(f"Dense path fixture has no native smoke for {support_key!r}.")
    generator = torch.Generator(device="cuda")
    generator.manual_seed(17)
    batch = 4
    features = 8
    classes = 3
    domain = classes * features + classes
    input_flat = torch.randn((batch, features), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((batch, classes), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.tensor([0, 1, 2, 1], dtype=torch.int64, device="cuda")
    selected = torch.tensor([0, 7, 8, domain - 1], dtype=torch.int64, device="cuda")
    active_indices = torch.arange(domain, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(selected.numel(), dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.full((domain,), -12345.0, dtype=torch.float32, device="cuda")
    residual_workspace = torch.empty((batch, classes), dtype=torch.float32, device="cuda")
    return {
        "kind": "linear_row",
        "domain": domain,
        "input_flat": input_flat,
        "logits": logits,
        "target": target,
        "active_indices": active_indices,
        "active_count": active_count,
        "fatal": fatal,
        "fatal_estimator": torch.zeros_like(fatal),
        "values_out": values_out,
        "residual_workspace": residual_workspace,
        "selected": selected,
    }


def _execute_native_route_smoke(smoke_result: dict[str, Any], path_guard: DensePathGuard) -> None:
    """Run prepared native sparse operations inside the dense-path guard."""

    if smoke_result["kind"] == "wikitext":
        _execute_wikitext_native_route_smoke(smoke_result, path_guard)
        return
    if smoke_result["kind"] == "vision":
        _execute_vision_native_route_smoke(smoke_result, path_guard)
        return
    path_guard.note_active_selection(object(), full_domain_size=int(smoke_result["domain"]))
    torch.ops.CAT.linear_selected_row_backward_values(
        smoke_result["input_flat"],
        smoke_result["logits"],
        smoke_result["target"],
        smoke_result["residual_workspace"],
        smoke_result["active_indices"],
        smoke_result["active_count"],
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["values_out"],
    )


def _prepare_vision_native_route_smoke() -> dict[str, Any]:
    """Prepare CUDA tensors for vision native adjoint fixture calls."""

    generator = torch.Generator(device="cuda")
    generator.manual_seed(23)
    batch = 2
    channels = 3
    out_channels = 4
    height = 6
    width = 6
    kernel = 3
    conv_domain = out_channels * channels * kernel * kernel + out_channels
    batchnorm_domain = out_channels * 2
    linear_features = out_channels * height * width
    linear_classes = 5
    linear_domain = linear_classes * linear_features + linear_classes
    input_image = torch.randn((batch, channels, height, width), dtype=torch.float32, device="cuda", generator=generator)
    conv_grad = torch.randn((batch, out_channels, height, width), dtype=torch.float32, device="cuda", generator=generator)
    conv_weight = torch.randn((out_channels, channels, kernel, kernel), dtype=torch.float32, device="cuda", generator=generator)
    conv_input_adjoint = torch.empty_like(input_image)
    conv_values = torch.full((conv_domain,), -12345.0, dtype=torch.float32, device="cuda")
    conv_indices = torch.arange(conv_domain, dtype=torch.int64, device="cuda")
    conv_count = torch.tensor(conv_domain, dtype=torch.int64, device="cuda")
    normalized = torch.randn(conv_grad.shape, dtype=torch.float32, device="cuda", generator=generator)
    batchnorm_mean = torch.zeros(out_channels, dtype=torch.float32, device="cuda")
    batchnorm_invstd = torch.ones(out_channels, dtype=torch.float32, device="cuda")
    batchnorm_values = torch.full((batchnorm_domain,), -12345.0, dtype=torch.float32, device="cuda")
    batchnorm_indices = torch.arange(batchnorm_domain, dtype=torch.int64, device="cuda")
    batchnorm_count = torch.tensor(batchnorm_domain, dtype=torch.int64, device="cuda")
    linear_input = torch.randn((batch, linear_features), dtype=torch.float32, device="cuda", generator=generator)
    linear_grad = torch.randn((batch, linear_classes), dtype=torch.float32, device="cuda", generator=generator)
    linear_values = torch.full((linear_domain,), -12345.0, dtype=torch.float32, device="cuda")
    linear_indices = torch.arange(linear_domain, dtype=torch.int64, device="cuda")
    linear_count = torch.tensor(linear_domain, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    return {
        "kind": "vision",
        "domain": max(conv_domain, batchnorm_domain, linear_domain),
        "input_image": input_image,
        "conv_grad": conv_grad,
        "conv_weight": conv_weight,
        "conv_input_adjoint": conv_input_adjoint,
        "conv_values": conv_values,
        "conv_indices": conv_indices,
        "conv_count": conv_count,
        "normalized": normalized,
        "batchnorm_mean": batchnorm_mean,
        "batchnorm_invstd": batchnorm_invstd,
        "batchnorm_values": batchnorm_values,
        "batchnorm_indices": batchnorm_indices,
        "batchnorm_count": batchnorm_count,
        "linear_input": linear_input,
        "linear_grad": linear_grad,
        "linear_values": linear_values,
        "linear_indices": linear_indices,
        "linear_count": linear_count,
        "out_channels": out_channels,
        "channels": channels,
        "kernel": kernel,
        "height": height,
        "width": width,
        "linear_classes": linear_classes,
        "linear_features": linear_features,
        "fatal": fatal,
        "fatal_estimator": fatal_estimator,
    }


def _execute_vision_native_route_smoke(smoke_result: dict[str, Any], path_guard: DensePathGuard) -> None:
    """Run real vision native adjoint calls for a claim-bearing fixture."""

    path_guard.note_active_selection(object(), full_domain_size=int(smoke_result["domain"]))
    torch.ops.CAT.conv2d_selected_output_channel_backward_values(
        smoke_result["input_image"],
        smoke_result["conv_grad"],
        smoke_result["conv_indices"],
        smoke_result["conv_count"],
        int(smoke_result["out_channels"]) * (int(smoke_result["channels"]) * int(smoke_result["kernel"]) ** 2 + 1),
        0,
        int(smoke_result["out_channels"]) * int(smoke_result["channels"]) * int(smoke_result["kernel"]) ** 2,
        int(smoke_result["out_channels"]),
        int(smoke_result["kernel"]),
        int(smoke_result["kernel"]),
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        True,
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["conv_values"],
    )
    torch.ops.CAT.conv2d_input_adjoint_out(
        smoke_result["conv_grad"],
        smoke_result["conv_weight"],
        2,
        int(smoke_result["channels"]),
        int(smoke_result["height"]),
        int(smoke_result["width"]),
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["conv_input_adjoint"],
    )
    torch.ops.CAT.batchnorm2d_selected_affine_backward_values(
        smoke_result["normalized"],
        smoke_result["conv_grad"],
        smoke_result["batchnorm_mean"],
        smoke_result["batchnorm_invstd"],
        smoke_result["batchnorm_indices"],
        smoke_result["batchnorm_count"],
        2 * int(smoke_result["out_channels"]),
        0,
        int(smoke_result["out_channels"]),
        int(smoke_result["out_channels"]),
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["batchnorm_values"],
    )
    torch.ops.CAT.linear_selected_backward_values(
        smoke_result["linear_input"],
        smoke_result["linear_grad"],
        smoke_result["linear_indices"],
        smoke_result["linear_count"],
        int(smoke_result["linear_classes"]) * (int(smoke_result["linear_features"]) + 1),
        0,
        int(smoke_result["linear_classes"]) * int(smoke_result["linear_features"]),
        int(smoke_result["linear_classes"]),
        int(smoke_result["linear_features"]),
        True,
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["linear_values"],
    )


def _prepare_wikitext_native_route_smoke(support_key: SupportKey) -> dict[str, Any]:
    """Prepare CUDA tensors for WikiText native adjoint fixture calls."""

    generator = torch.Generator(device="cuda")
    generator.manual_seed(29)
    batch = 4
    heads = 2
    length = 8
    width = 8
    hidden = heads * width
    classes = 32
    domain = 4096
    graph_domain = classes * hidden + classes
    active_indices = torch.arange(domain, dtype=torch.int64, device="cuda")
    active_count = torch.tensor(domain, dtype=torch.int64, device="cuda")
    graph_indices = torch.arange(graph_domain, dtype=torch.int64, device="cuda")
    graph_count = torch.tensor(graph_domain, dtype=torch.int64, device="cuda")
    fatal = torch.zeros((), dtype=torch.int32, device="cuda")
    fatal_estimator = torch.zeros((), dtype=torch.int32, device="cuda")
    values_out = torch.zeros(domain, dtype=torch.float32, device="cuda")
    graph_values = torch.zeros(graph_domain, dtype=torch.float32, device="cuda")
    graph_input = torch.randn((batch * length, hidden), dtype=torch.float32, device="cuda", generator=generator)
    graph_grad = torch.randn((batch * length, classes), dtype=torch.float32, device="cuda", generator=generator)
    logits = torch.randn((batch * length, classes), dtype=torch.float32, device="cuda", generator=generator)
    target = torch.remainder(torch.arange(batch * length, dtype=torch.int64, device="cuda"), classes)
    logits_adjoint = torch.empty_like(logits)
    weight = torch.randn((classes, hidden), dtype=torch.float32, device="cuda", generator=generator)
    input_adjoint = torch.empty((batch * length, hidden), dtype=torch.float32, device="cuda")
    layer_input = torch.randn((batch, length, hidden), dtype=torch.float32, device="cuda", generator=generator)
    layer_weight = torch.randn((hidden,), dtype=torch.float32, device="cuda", generator=generator)
    layer_grad = torch.randn(layer_input.shape, dtype=torch.float32, device="cuda", generator=generator)
    layer_adjoint = torch.empty_like(layer_input)
    gelu_adjoint = torch.empty_like(layer_input)
    query = torch.randn((batch, heads, length, width), dtype=torch.float32, device="cuda", generator=generator)
    key = torch.randn(query.shape, dtype=torch.float32, device="cuda", generator=generator)
    value = torch.randn(query.shape, dtype=torch.float32, device="cuda", generator=generator)
    probabilities = torch.softmax(torch.matmul(query, key.transpose(-1, -2)) / float(width) ** 0.5, dim=-1).contiguous()
    context_grad = torch.randn(query.shape, dtype=torch.float32, device="cuda", generator=generator)
    probability_adjoint = torch.empty_like(probabilities)
    value_adjoint = torch.empty_like(value)
    query_adjoint = torch.empty_like(query)
    key_adjoint = torch.empty_like(key)
    rows = torch.remainder(torch.arange(batch * length, dtype=torch.int64, device="cuda"), 16)
    embedding_grad = torch.randn((batch * length, hidden), dtype=torch.float32, device="cuda", generator=generator)
    moe_payload = None
    if support_key[0] == "moe_wikitext2":
        moe_tokens = 16
        experts = 4
        grad_flat = torch.randn((moe_tokens, hidden), dtype=torch.float32, device="cuda", generator=generator)
        weights = torch.softmax(torch.randn((moe_tokens, 2), dtype=torch.float32, device="cuda", generator=generator), dim=-1)
        positions = torch.arange(0, moe_tokens, 2, dtype=torch.int64, device="cuda")
        ranks = torch.remainder(torch.arange(positions.numel(), dtype=torch.int64, device="cuda"), 2)
        expert_adjoint = torch.empty((positions.numel(), hidden), dtype=torch.float32, device="cuda")
        router_weight = torch.randn((experts, hidden), dtype=torch.float32, device="cuda", generator=generator)
        router_logits_adjoint = torch.randn((moe_tokens, experts), dtype=torch.float32, device="cuda", generator=generator)
        router_input_adjoint = torch.empty_like(grad_flat)
        moe_domain = experts * hidden + experts
        moe_indices = torch.arange(moe_domain, dtype=torch.int64, device="cuda")
        moe_count = torch.tensor(moe_domain, dtype=torch.int64, device="cuda")
        moe_values = torch.zeros(moe_domain, dtype=torch.float32, device="cuda")
        moe_payload = (
            grad_flat,
            router_logits_adjoint,
            moe_indices,
            moe_count,
            moe_values,
            experts,
            torch.tensor(moe_tokens, dtype=torch.int64, device="cuda"),
        )

    return {
        "kind": "wikitext",
        "domain": domain,
        "support_key": support_key,
        "graph_input": graph_input,
        "graph_grad": graph_grad,
        "graph_indices": graph_indices,
        "graph_count": graph_count,
        "graph_values": graph_values,
        "graph_classes": classes,
        "graph_hidden": hidden,
        "logits": logits,
        "target": target,
        "fatal": fatal,
        "fatal_estimator": fatal_estimator,
        "logits_adjoint": logits_adjoint,
        "weight": weight,
        "input_adjoint": input_adjoint,
        "layer_grad": layer_grad,
        "layer_input": layer_input,
        "layer_weight": layer_weight,
        "layer_adjoint": layer_adjoint,
        "gelu_adjoint": gelu_adjoint,
        "context_grad": context_grad,
        "probabilities": probabilities,
        "value": value,
        "probability_adjoint": probability_adjoint,
        "value_adjoint": value_adjoint,
        "query": query,
        "key": key,
        "query_adjoint": query_adjoint,
        "key_adjoint": key_adjoint,
        "rows": rows,
        "embedding_grad": embedding_grad,
        "active_indices": active_indices,
        "active_count": active_count,
        "hidden": hidden,
        "values_out": values_out,
        "moe_payload": moe_payload,
    }


def _execute_wikitext_native_route_smoke(smoke_result: dict[str, Any], path_guard: DensePathGuard) -> None:
    """Run real WikiText native adjoint calls for a claim-bearing fixture."""

    path_guard.note_active_selection(object(), full_domain_size=int(smoke_result["domain"]))
    torch.ops.CAT.attention_head_backward_values_out(
        smoke_result["graph_input"],
        smoke_result["graph_grad"],
        smoke_result["graph_indices"],
        smoke_result["graph_count"],
        int(smoke_result["graph_classes"]) * (int(smoke_result["graph_hidden"]) + 1),
        0,
        int(smoke_result["graph_classes"]) * int(smoke_result["graph_hidden"]),
        int(smoke_result["graph_classes"]),
        int(smoke_result["graph_hidden"]),
        True,
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["graph_values"],
    )
    torch.ops.CAT.ffn_block_backward_values_out(
        smoke_result["graph_input"],
        smoke_result["graph_grad"],
        smoke_result["graph_indices"],
        smoke_result["graph_count"],
        int(smoke_result["graph_classes"]) * (int(smoke_result["graph_hidden"]) + 1),
        0,
        int(smoke_result["graph_classes"]) * int(smoke_result["graph_hidden"]),
        int(smoke_result["graph_classes"]),
        int(smoke_result["graph_hidden"]),
        True,
        smoke_result["fatal"],
        smoke_result["fatal_estimator"],
        smoke_result["graph_values"],
    )

    moe_payload = smoke_result["moe_payload"]
    if moe_payload is not None:
        (
            grad_flat,
            router_logits_adjoint,
            moe_indices,
            moe_count,
            moe_values,
            experts,
            route_count,
        ) = moe_payload
        torch.ops.CAT.moe_active_expert_backward_values_from_state_out(
            grad_flat,
            router_logits_adjoint,
            moe_indices,
            moe_count,
            route_count,
            int(moe_values.numel()),
            0,
            int(experts) * int(smoke_result["graph_hidden"]),
            int(experts),
            int(smoke_result["graph_hidden"]),
            True,
            smoke_result["fatal"],
            smoke_result["fatal_estimator"],
            moe_values,
        )


def _validate_native_route_smoke(support_key: SupportKey, smoke_result: dict[str, Any]) -> None:
    """Check native smoke outputs after dense-path monitoring has stopped."""

    fatal = smoke_result["fatal"]
    if int(fatal.detach().cpu()) != 0:
        raise CATConfigurationError(f"Native route smoke failed for {support_key!r}.")
    if smoke_result["kind"] == "linear_row":
        values_out = smoke_result["values_out"]
        selected = smoke_result["selected"]
        if not torch.isfinite(values_out.index_select(0, selected)).all().item():
            raise CATConfigurationError("linear selected native route smoke produced non-finite values.")


def _allocator_history_allocation_count(path_guard: DensePathGuard) -> int:
    """Count allocation events in a captured CUDA allocator snapshot."""

    snapshot = path_guard.memory_snapshot()
    if not isinstance(snapshot, dict):
        raise CATConfigurationError("Dense path fixture allocator history snapshot is unavailable.")
    traces = snapshot.get("device_traces")
    if not isinstance(traces, list):
        raise CATConfigurationError("Dense path fixture allocator history device_traces are unavailable.")
    allocation_count = 0
    for trace in traces:
        if not isinstance(trace, list):
            raise CATConfigurationError("Dense path fixture allocator history trace is malformed.")
        for event in trace:
            if not isinstance(event, dict):
                raise CATConfigurationError("Dense path fixture allocator history event is malformed.")
            if event.get("action") in {"alloc", "segment_alloc"}:
                allocation_count += 1
    return allocation_count


DENSE_PATH_FIXTURE_REGISTRY: dict[SupportKey, DensePathFixture] = {
    key: partial(run_dense_path_fixture, key) for key in DENSE_PATH_SUPPORT_KEYS
}


def expected_runtime_calls() -> tuple[dict[str, str], ...]:
    return ()
