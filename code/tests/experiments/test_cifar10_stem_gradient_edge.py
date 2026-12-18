"""CPU checks of the exact-source CIFAR stem and its retained graph edge."""

import copy
from types import SimpleNamespace

import pytest
import torch

from experiments.workloads import cifar10, federated
from cat.common import CATConfigurationError


@pytest.mark.parametrize("retain_block_state", [False, True])
@pytest.mark.parametrize("retain_normalized", [False, True])
def test_exact_forward_uses_inplace_stem_without_copy(monkeypatch, retain_block_state, retain_normalized):
    """The actual stem applies ReLU in place for both federated retention modes."""
    def cpu_batchnorm(name, layer, inputs, sources, exact, *, retain_normalized):
        output = layer(inputs)
        source = inputs.detach()
        sources[name] = (source, output)
        exact[name] = {"input": source}
        return output

    monkeypatch.setattr(cifar10, "_batchnorm2d_forward_with_source", cpu_batchnorm)
    relu = torch.nn.functional.relu
    calls = []
    def record_relu(inputs, inplace=False):
        output = relu(inputs, inplace=inplace)
        calls.append((inplace, inputs.data_ptr() == output.data_ptr()))
        return output
    monkeypatch.setattr(torch.nn.functional, "relu", record_relu)
    model = cifar10.CIFAR10ResNet18().train()
    state = {}
    cifar10._forward_resnet18_with_exact_sources(
        model, torch.randn(2, 3, 8, 8), state,
        retain_batchnorm_normalized=retain_normalized, retain_block_state=retain_block_state)
    assert calls[0] == (True, True)


@pytest.mark.parametrize("retain_normalized", [False, True])
def test_full_forward_edge_matches_reference_across_steps(monkeypatch, retain_normalized):
    """The retained stem edge yields correct adjoints with federated retention settings."""
    def cpu_batchnorm(name, layer, inputs, sources, exact, *, retain_normalized):
        output = layer(inputs)
        source = inputs.detach()
        sources[name] = (source, output)
        exact[name] = {"input": source}
        return output

    monkeypatch.setattr(cifar10, "_batchnorm2d_forward_with_source", cpu_batchnorm)
    torch.manual_seed(91)
    model = cifar10.CIFAR10ResNet18().train()
    reference = copy.deepcopy(model)
    reference_sources = {}
    reference.stem_conv.register_forward_hook(lambda module, inputs, output: reference_sources.update(conv=output))
    reference.stem_bn.register_forward_hook(lambda module, inputs, output: reference_sources.update(bn=output))
    relu = torch.nn.functional.relu
    reference_aliases = []
    def out_of_place(inputs):
        result = relu(inputs, inplace=False)
        reference_aliases.append(inputs.data_ptr() == result.data_ptr())
        return result
    reference.relu.forward = out_of_place
    batch = torch.randn(2, 3, 8, 8)
    rng = torch.random.get_rng_state().clone()
    for _ in range(2):
        state = {}
        output = cifar10._forward_resnet18_with_exact_sources(
            model, batch, state, retain_batchnorm_normalized=retain_normalized, retain_block_state=False)
        expected = reference(batch)
        torch.testing.assert_close(output, expected)
        expected_grad = torch.autograd.grad(expected.square().sum(),
                                             (reference_sources["bn"], reference_sources["conv"],
                                              reference.stem_conv.weight, reference.stem_bn.weight, reference.stem_bn.bias))
        grads = cifar10._cifar10_graph_output_adjoint(
            output.square().sum(), conv_sources=state["conv_sources"],
            batchnorm_sources=state["batchnorm_sources"], linear_sources=state["linear_sources"])
        stem_bn_grad = grads["stem_bn"]
        stem_conv_grad = torch.nn.grad.conv2d_weight(batch, model.stem_conv.weight.shape, grads["stem_conv"], padding=1)
        conv_values = state["batchnorm_sources"]["stem_bn"][0]
        mean = conv_values.mean((0, 2, 3), keepdim=True)
        variance = conv_values.var((0, 2, 3), unbiased=False, keepdim=True)
        normalized = (conv_values - mean) * torch.rsqrt(variance + model.stem_bn.eps)
        torch.testing.assert_close(stem_bn_grad, expected_grad[0], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(grads["stem_conv"], expected_grad[1], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(stem_conv_grad, expected_grad[2], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close((stem_bn_grad * normalized).sum((0, 2, 3)), expected_grad[3], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(stem_bn_grad.sum((0, 2, 3)), expected_grad[4], rtol=2e-5, atol=2e-5)
        assert stem_bn_grad.shape == (2, 64, 8, 8)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[name])
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert reference_aliases == [False, False]


def test_adjoint_edge_matches_reference_and_rejects_bad_sources():
    """Preserve mixed edge/tensor adjoints and reject invalid or disconnected inputs."""
    x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
    conv = x * 1
    bn = conv * 1
    edge = torch.autograd.graph.get_gradient_edge(bn)
    activated = torch.nn.functional.relu(bn, inplace=True)
    logits = activated * torch.tensor([2.0, 4.0, 7.0])
    result = cifar10._cifar10_graph_output_adjoint(
        logits.sum(), conv_sources={"conv": (x, conv)}, batchnorm_sources={"stem_bn": (x, edge)},
        linear_sources={"fc": (activated, logits)})
    torch.testing.assert_close(result["stem_bn"], torch.tensor([0.0, 0.0, 7.0]))
    torch.testing.assert_close(result["conv"], torch.tensor([0.0, 0.0, 7.0]))
    with pytest.raises(CATConfigurationError, match="graph-backed"):
        cifar10._cifar10_graph_output_adjoint(
            logits.sum(), conv_sources={}, batchnorm_sources={"bad": (x, object())},
            linear_sources={"fc": (activated, logits)})
    other = torch.tensor(1.0, requires_grad=True)
    disconnected = torch.autograd.graph.get_gradient_edge(other * 2)
    with pytest.raises(RuntimeError, match="not have been used"):
        cifar10._cifar10_graph_output_adjoint(
            logits.sum(), conv_sources={}, batchnorm_sources={"bad": (x, disconnected)},
            linear_sources={"fc": (activated, logits)})


def test_relu_adjoint_mask_accepts_post_relu_values():
    """The manual adjoint uses the same mask before and after in-place ReLU."""
    original = torch.tensor([-2.0, 0.0, 3.0])
    activated = original.clamp_min(0)
    gradient = torch.tensor([2.0, 4.0, 7.0])
    torch.testing.assert_close(cifar10._relu_adjoint(gradient, original),
                               cifar10._relu_adjoint(gradient, activated))


def test_post_relu_tensor_is_not_stem_bn_adjoint():
    x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
    bn = x * 1
    activated = torch.nn.functional.relu(bn, inplace=True)
    logits = activated * torch.tensor([2.0, 4.0, 7.0])
    result = cifar10._cifar10_graph_output_adjoint(
        logits.sum(), conv_sources={}, batchnorm_sources={"stem_bn": (x, activated)},
        linear_sources={"fc": (activated, logits)})
    torch.testing.assert_close(result["stem_bn"], torch.tensor([2.0, 4.0, 7.0]))
    with pytest.raises(AssertionError):
        torch.testing.assert_close(result["stem_bn"], torch.tensor([0.0, 0.0, 7.0]))


@pytest.mark.parametrize("all_active", [False, True])
def test_federated_dispatch_adjoint_with_substituted_native_boundary(monkeypatch, all_active):
    """Exercise federated dispatch on CPU, substituting cuDNN and native acquisition."""
    def cpu_batchnorm(name, layer, inputs, sources, exact, *, retain_normalized):
        output = layer(inputs)
        source = inputs.detach()
        sources[name] = (source, output)
        exact[name] = {"input": source}
        return output

    monkeypatch.setattr(cifar10, "_batchnorm2d_forward_with_source", cpu_batchnorm)
    torch.manual_seed(117)
    model = cifar10.CIFAR10ResNet18().train()
    reference = copy.deepcopy(model)
    reference_sources = {}
    reference.stem_conv.register_forward_hook(lambda module, inputs, output: reference_sources.update(conv=output))
    reference.stem_bn.register_forward_hook(lambda module, inputs, output: reference_sources.update(bn=output))
    aliases = []
    def reference_relu(inputs):
        output = torch.nn.functional.relu(inputs, inplace=False)
        aliases.append(inputs.data_ptr() == output.data_ptr())
        return output
    reference.relu.forward = reference_relu
    batch = torch.randn(2, 3, 8, 8)
    state = {}
    logits = cifar10._forward_resnet18_with_exact_sources(
        model, batch, state, retain_batchnorm_normalized=not all_active, retain_block_state=False)
    expected = reference(batch)
    torch.testing.assert_close(logits, expected)
    expected_adjoints = torch.autograd.grad(expected.square().sum(),
                                            (reference_sources["bn"], reference_sources["conv"]))
    config = SimpleNamespace(use_case=SimpleNamespace(name="cifar10_resnet18", protocol_id="cifar10_resnet18_v3"))
    geometry = cifar10._build_cifar_geometry(model, config)
    count = geometry.total_coordinates if all_active else 4
    indices = torch.arange(count, dtype=torch.int64)
    active_count = torch.tensor(count)
    status = torch.tensor(0, dtype=torch.int32)
    estimator_status = torch.tensor(0, dtype=torch.int32)
    output = torch.empty(count, dtype=torch.float32)
    loss = logits.square().sum()
    proxy = SimpleNamespace(device=SimpleNamespace(type="cuda"), value=loss)
    calls = []
    def native_boundary_spy(**kwargs):
        calls.append(kwargs)
        assert kwargs["state"] is state
        assert isinstance(state["batchnorm_sources"]["stem_bn"][1], torch.autograd.graph.GradientEdge)
        assert state["native_values"] is output
        adjoints = cifar10._cifar10_graph_output_adjoint(
            kwargs["loss_value"].value, conv_sources=state["conv_sources"],
            batchnorm_sources=state["batchnorm_sources"], linear_sources=state["linear_sources"])
        torch.testing.assert_close(adjoints["stem_bn"], expected_adjoints[0], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(adjoints["stem_conv"], expected_adjoints[1], rtol=2e-5, atol=2e-5)

    monkeypatch.setattr(federated, "_acquire_cifar10_native_exact", native_boundary_spy)
    federated._acquire_federated_selected_exact(
        state=state, model=model, geometry=geometry, active_indices=indices, active_count=active_count,
        fatal_selector_status=status, fatal_estimator_status=estimator_status,
        loss_value=proxy, exact_out=output, all_active_backend=all_active)
    assert len(calls) == 1
    call = calls[0]
    assert call["parameter_spans"] == tuple((e.name, e.offset_start, e.offset_end) for e in geometry.entries)
    assert call["model"] is model
    assert call["active_indices"] is indices
    assert call["active_count"] is active_count
    assert call["fatal_selector_status"] is status
    assert call["fatal_estimator_status"] is estimator_status
    assert call["exact_out"] is output
    assert call["all_active_backend"] is all_active
    assert state["native_values"] is output
    assert aliases == [False]
