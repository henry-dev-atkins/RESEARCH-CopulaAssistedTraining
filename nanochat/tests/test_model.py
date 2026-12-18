"""Architecture invariants; run with python -m pytest tests/test_model.py."""

import copy
from dataclasses import replace

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig, Linear, norm


def tiny(**kwargs):
    config = GPTConfig(sequence_len=32, vocab_size=67, n_layer=3,
                       n_head=2, n_kv_head=2, n_embd=64, **kwargs)
    torch.manual_seed(123)
    model = GPT(config)
    model.init_weights()
    # Nonzero projections ensure attention tests exercise actual inter-token mixing.
    with torch.no_grad():
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
            torch.nn.init.normal_(block.mlp.c_proj.weight, std=0.02)
        model.smear_lambda.fill_(0.1)
    return model


def test_causality_and_loss_contract():
    model = tiny().eval()
    x = torch.randint(0, 67, (2, 12))
    y = torch.randint(0, 67, (2, 12))
    y[:, :2] = -1
    changed = x.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % 67
    logits = model(x)
    assert logits.shape == (2, 12, 67)  # padded vocabulary must be cropped
    torch.testing.assert_close(logits[:, :7], model(changed)[:, :7], atol=1e-6, rtol=1e-5)
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 67), y.reshape(-1),
                                               ignore_index=-1)
    torch.testing.assert_close(model(x, y), expected)
    assert model(x, y, loss_reduction="none").shape == (24,)


def test_active_layers_preserve_forward_and_limit_backward_to_suffix():
    model = tiny(activation_checkpointing=True)
    dense = copy.deepcopy(model)
    x = torch.randint(0, 67, (2, 12))
    y = torch.randint(0, 67, (2, 12))
    full_loss = dense(x, y)
    partial_loss = model(x, y, active_layers=(2,))
    torch.testing.assert_close(partial_loss, full_loss)
    full_loss.backward()
    partial_loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith(("transformer.h.0.", "transformer.h.1.")):
            assert parameter.grad is None, name
        elif name.startswith("transformer.h.2."):
            assert parameter.grad is not None, name
            dense_parameter = dict(dense.named_parameters())[name]
            torch.testing.assert_close(parameter.grad, dense_parameter.grad)


def test_active_layers_can_run_inactive_prefix_without_backward_state():
    model = tiny(activation_checkpointing=True)
    dense = copy.deepcopy(model)
    calls = []
    hooks = [model.transformer.h[i].register_forward_hook(
        lambda module, inputs, output, i=i: calls.append(i)) for i in range(3)]
    try:
        x = torch.randint(0, 67, (2, 12))
        y = torch.randint(0, 67, (2, 12))
        dense_loss = dense(x, y)
        loss = model(x, y, active_layers=(2,), skip_inactive_layers=True)
        torch.testing.assert_close(loss, dense_loss)
        dense_loss.backward()
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [0, 1, 2]
    for name, parameter in model.named_parameters():
        if name.startswith(("transformer.h.0.", "transformer.h.1.")):
            assert parameter.grad is None, name
        elif name.startswith("transformer.h.2."):
            assert parameter.grad is not None, name
            dense_parameter = dict(dense.named_parameters())[name]
            torch.testing.assert_close(parameter.grad, dense_parameter.grad)


def test_active_suffix_reuses_a_prefix_cache_without_changing_loss():
    model = tiny()
    x = torch.randint(0, 67, (2, 12))
    y = torch.randint(0, 67, (2, 12))
    combined = torch.cat((x, x), dim=0)
    cached = model.prepare_prefix(combined, first_active=2)
    sliced = tuple(value[:2] if value is not None else None for value in cached)

    direct = model(x, y, active_layers=(2,), skip_inactive_layers=True)
    reused = model(x, y, active_layers=(2,), skip_inactive_layers=True,
                   prefix_cache=sliced)

    torch.testing.assert_close(reused, direct)


def test_active_layers_can_skip_arbitrary_inactive_blocks():
    model = tiny(activation_checkpointing=True)
    x = torch.randint(0, 67, (2, 12))
    y = torch.randint(0, 67, (2, 12))
    with pytest.raises(ValueError, match="contiguous active suffix"):
        model(x, y, active_layers=(0, 2), skip_inactive_layers=True)


def test_active_layers_preserve_full_forward_for_arbitrary_masks():
    model = tiny()
    calls = []
    hooks = [model.transformer.h[i].register_forward_hook(
        lambda module, inputs, output, i=i: calls.append(i)) for i in range(3)]
    x = torch.randint(0, 67, (2, 12))
    y = torch.randint(0, 67, (2, 12))
    try:
        loss = model(x, y, active_layers=(0, 2))
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [0, 1, 2]
    assert model.transformer.h[1].attn.c_q.weight.grad is None
    assert model.transformer.h[0].attn.c_q.weight.grad is not None
    assert model.transformer.h[2].attn.c_q.weight.grad is not None


def test_frozen_linear_reuses_cast_weight_and_invalidates_after_update():
    linear = Linear(4, 3, bias=False)
    linear.weight.requires_grad_(False)
    x = torch.ones((2, 4), dtype=torch.bfloat16)

    first = linear(x)
    cached_weight = next(iter(linear._frozen_weight_cache.values()))[1]
    second = linear(x)
    assert linear._frozen_weight_cache
    assert next(iter(linear._frozen_weight_cache.values()))[1] is cached_weight
    torch.testing.assert_close(first, second)

    with torch.no_grad():
        linear.weight.add_(1.0)
    third = linear(x)
    assert next(iter(linear._frozen_weight_cache.values()))[1] is not cached_weight
    assert not torch.equal(first, third)


def test_frozen_linear_clears_cast_cache_when_module_moves():
    linear = Linear(4, 3, bias=False)
    linear.weight.requires_grad_(False)
    linear(torch.ones((1, 4), dtype=torch.bfloat16))
    assert linear._frozen_weight_cache

    linear.to(dtype=torch.float64)
    assert not linear._frozen_weight_cache


def test_checkpoint_and_chunked_loss_match_dense_gradients():
    dense = tiny()
    checkpointed = copy.deepcopy(dense)
    checkpointed.config = replace(dense.config, activation_checkpointing=True, logit_chunk_size=7)
    x, y = torch.randint(0, 67, (2, 11)), torch.randint(0, 67, (2, 11))
    y[:, 0] = -1
    loss_dense, loss_chunked = dense(x, y), checkpointed(x, y)
    torch.testing.assert_close(loss_dense, loss_chunked)
    loss_dense.backward()
    loss_chunked.backward()
    for (name, p), (other_name, other_p) in zip(dense.named_parameters(), checkpointed.named_parameters()):
        assert name == other_name
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, other_p.grad, atol=2e-6, rtol=2e-4, msg=name)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_chunked_loss_reductions(reduction):
    model = tiny().eval()
    x = torch.randint(0, 67, (2, 9))
    y = x.clone()
    y[:, :2] = -1
    expected = model(x, y, loss_reduction=reduction)
    model.config.logit_chunk_size = 5
    torch.testing.assert_close(model(x, y, loss_reduction=reduction), expected)


def test_gqa_and_cpu_autocast():
    model = tiny()
    config = replace(model.config, n_kv_head=1)
    model = GPT(config)
    model.init_weights()
    x = torch.randint(0, config.vocab_size, (2, 10))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(x, x)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.transformer.h[0].attn.c_k.weight.grad is not None


def test_meta_initialization_and_state_dict_roundtrip():
    first = tiny()
    with torch.device("meta"):
        second = GPT(first.config)
    second.to_empty(device="cpu")
    second.init_weights()
    second.load_state_dict(first.state_dict(), strict=True)
    x = torch.randint(0, 67, (1, 8))
    torch.testing.assert_close(first(x), second(x))
    assert "cos" not in first.state_dict()


def test_generation_one_token_prompt_and_context_rollover():
    model = tiny()
    model.config.sequence_len = 4
    result = list(model.generate([1], max_tokens=6, temperature=0))
    assert len(result) == 6
    assert all(0 <= token < 67 for token in result)
    assert model.training


@pytest.mark.parametrize("chunk_size", [0, 5])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_entirely_masked_loss_has_zero_finite_gradients(chunk_size, reduction):
    model = tiny(logit_chunk_size=chunk_size, activation_checkpointing=True)
    x = torch.randint(0, 67, (2, 9))
    ignored = torch.full_like(x, -1)
    loss = model(x, ignored, loss_reduction=reduction)
    assert torch.isfinite(loss).all()
    assert torch.count_nonzero(loss) == 0
    loss.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert torch.count_nonzero(p.grad) == 0, name


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1e-3, 6e4])
def test_norm_uses_float32_reduction_and_preserves_activation_dtype(dtype, scale):
    x = torch.full((2, 8), scale, dtype=dtype, requires_grad=True)
    actual = norm(x)
    reference = torch.nn.functional.rms_norm(x.float(), (8,)).to(dtype)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, reference)
    assert torch.isfinite(actual).all()
    actual.float().sum().backward()
    assert torch.isfinite(x.grad).all()


def test_paused_generation_restores_model_and_caller_modes():
    model = tiny().train()
    seen = []
    hook = model.register_forward_pre_hook(
        lambda module, args: seen.append((module.training, torch.is_grad_enabled(),
                                         torch.is_inference_mode_enabled()))
    )
    generator = model.generate([1, 2], max_tokens=3, temperature=0)
    with torch.enable_grad():
        next(generator)
        assert model.training
        assert torch.is_grad_enabled()
        assert not torch.is_inference_mode_enabled()
        # A caller may switch the model's mode while generation is suspended.
        model.eval()
        next(generator)
        assert not model.training
        generator.close()
        assert not model.training
    hook.remove()
    assert seen == [(False, False, True), (False, False, True)]


def test_generation_error_restores_training_state():
    model = tiny().train()

    def fail_forward(module, args):
        raise RuntimeError("injected forward failure")

    hook = model.register_forward_pre_hook(fail_forward)
    with pytest.raises(RuntimeError, match="injected forward failure"):
        next(model.generate([1], max_tokens=1))
    hook.remove()
    assert model.training
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("kwargs", [dict(temperature=float("nan")),
                                    dict(temperature=float("inf")),
                                    dict(top_k=-1), dict(top_k=1.5),
                                    dict(max_tokens=1.5)])
def test_invalid_generation_settings_fail_before_forward(kwargs):
    model = tiny()
    settings = dict(max_tokens=1)
    settings.update(kwargs)
    with pytest.raises(ValueError):
        next(model.generate([1], **settings))


def test_empty_batch_is_rejected():
    with pytest.raises(ValueError, match="batch >= 1"):
        tiny()(torch.empty((0, 4), dtype=torch.long))


@pytest.mark.parametrize("kwargs", [dict(n_embd=16), dict(n_head=3), dict(n_kv_head=3),
                                    dict(window_pattern=""), dict(logit_chunk_size=-1)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        config = dict(sequence_len=32, vocab_size=67, n_layer=3,
                      n_head=2, n_kv_head=2, n_embd=64)
        config.update(kwargs)
        GPTConfig(**config)
