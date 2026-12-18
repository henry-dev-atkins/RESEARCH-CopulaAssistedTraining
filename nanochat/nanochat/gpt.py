"""Single-device adaptation of karpathy/nanochat's GPT architecture.

Adapted from https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py
(source inspected 2026-09-12), copyright Andrej Karpathy, MIT license.
This is an adapted implementation, not a byte-identical upstream snapshot.

Preserved: RoPE convention, QK RMSNorm, ReLU-squared MLPs, value embeddings,
smear/backout, per-layer residual scalars, parameter names and initialization.
Changes: native PyTorch SDPA, float32 master parameters with caller-controlled
autocast, optional activation/loss checkpointing, single-device generation.
"""

from dataclasses import dataclass
from functools import partial
import math
from typing import Callable, Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "L"
    activation_checkpointing: bool = False
    logit_chunk_size: int = 0

    def __post_init__(self):
        if min(self.sequence_len, self.vocab_size, self.n_layer, self.n_head,
               self.n_kv_head) < 1:
            raise ValueError("Sequence length, vocabulary, layers and heads must be positive")
        if self.n_embd < 24 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be at least 24 and divisible by n_head")
        if (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE requires an even head dimension")
        if self.n_head % self.n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        self.window_pattern = self.window_pattern.upper()
        if not self.window_pattern or any(c not in "SL" for c in self.window_pattern):
            raise ValueError("window_pattern must be a nonempty string of S and L")
        if self.logit_chunk_size < 0:
            raise ValueError("logit_chunk_size must be nonnegative")


def norm(x: Tensor) -> Tensor:
    # FP32 reductions avoid half-precision overflow and the much larger default
    # BF16 epsilon. Return the activation dtype explicitly: Q/K and V must have
    # the same dtype for SDPA, including under autocast on different backends.
    accumulation = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    return F.rms_norm(accumulation, (x.shape[-1],)).to(x.dtype)


class Linear(nn.Linear):
    """Keep master weights while also supporting explicitly cast activations."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        """Create a linear projection with a cache for unchanged frozen casts."""
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)
        self._frozen_weight_cache: dict[torch.dtype, tuple[int, Tensor]] = {}

    def _apply(
        self,
        fn: Callable[[Tensor], Tensor],
        recurse: bool = True,
    ) -> "Linear":
        """Move parameters and discard casts tied to the previous storage."""
        self._frozen_weight_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def forward(self, x: Tensor) -> Tensor:
        """Project ``x`` while reusing a detached cast for frozen weights."""
        if self.weight.requires_grad:
            weight = self.weight.to(x.dtype)
        else:
            cached = self._frozen_weight_cache.get(x.dtype)
            if (cached is None or cached[0] != self.weight._version
                    or cached[1].device != self.weight.device):
                cached = (self.weight._version, self.weight.detach().to(x.dtype))
                self._frozen_weight_cache[x.dtype] = cached
            weight = cached[1]
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, weight, bias)


def has_ve(layer_idx: int, n_layer: int) -> bool:
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Use upstream's negative-angle half-split rotary convention."""
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos + x2 * sin, -x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        kv_dim = self.n_kv_head * self.head_dim
        self.c_q = Linear(self.n_embd, self.n_embd, bias=False)
        self.c_k = Linear(self.n_embd, kv_dim, bias=False)
        self.c_v = Linear(self.n_embd, kv_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = (Linear(12, self.n_kv_head, bias=False)
                        if has_ve(layer_idx, config.n_layer) else None)

    def forward(self, x, ve, cos_sin, window_size, kv_cache=None):
        if kv_cache is not None:
            raise NotImplementedError("This single-device adaptation uses uncached generation")
        batch, length, _ = x.shape
        q = self.c_q(x).view(batch, length, self.n_head, self.head_dim)
        k = self.c_k(x).view(batch, length, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(batch, length, self.n_kv_head, self.head_dim)
        if ve is not None:
            gate = 3.0 * torch.sigmoid(self.ve_gate(x[..., :12]))
            ve = ve.view(batch, length, self.n_kv_head, self.head_dim).to(v.dtype)
            v = v + gate.unsqueeze(-1).to(v.dtype) * ve
        cos, sin = cos_sin
        q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
        k = norm(apply_rotary_emb(k, cos, sin)) * 1.2
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        # Repeating K/V keeps the fallback portable across CPU/CUDA SDPA kernels.
        # Default presets use equal head counts, avoiding this allocation entirely.
        if self.n_head != self.n_kv_head:
            repeats = self.n_head // self.n_kv_head
            k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        left = window_size[0]
        if left < 0 or left >= length - 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            pos = torch.arange(length, device=x.device)
            distance = pos[:, None] - pos[None, :]
            allowed = (distance >= 0) & (distance <= left)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.c_proj(y.transpose(1, 2).contiguous().view(batch, length, -1))


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self._mlp_diagonal_cache: tuple[tuple[int, int], Tensor] | None = None

    @torch.no_grad()
    def mlp_diagonal(self, dtype: torch.dtype) -> Tensor:
        """Return a cached diagonal linearisation of the frozen MLP.

        The diagonal of ``c_proj @ c_fc`` is a cheap token-wise surrogate for
        the inactive MLP, and the weight-version key invalidates it after an
        optimiser update.
        """
        fc_weight = self.mlp.c_fc.weight
        proj_weight = self.mlp.c_proj.weight
        versions = (fc_weight._version, proj_weight._version)
        cached = self._mlp_diagonal_cache
        if (cached is None or cached[0] != versions
                or cached[1].device != fc_weight.device):
            diagonal = (proj_weight.detach() * fc_weight.detach().transpose(0, 1)).sum(dim=1)
            self._mlp_diagonal_cache = (versions, diagonal)
        return self._mlp_diagonal_cache[1].to(dtype=dtype)

    def forward(self, x, ve, cos_sin, window_size, kv_cache=None):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        return x + self.mlp(norm(x))


class GPT(nn.Module):
    """Create, then explicitly call init_weights() or load a checkpoint.

    Construction also supports torch.device('meta'); call to_empty(device=...)
    and then init_weights() to materialize a large model without a CPU copy.
    """

    def __init__(self, config: GPTConfig, pad_vocab_size_to: int = 64):
        super().__init__()
        if pad_vocab_size_to < 1:
            raise ValueError("pad_vocab_size_to must be positive")
        self.config = config
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1)
                        // pad_vocab_size_to) * pad_vocab_size_to
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab, bias=False)
        self.resid_lambdas = nn.Parameter(torch.empty(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.empty(config.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.empty(1))
        self.backout_lambda = nn.Parameter(torch.empty(1))
        kv_dim = config.n_kv_head * (config.n_embd // config.n_head)
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(padded_vocab, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        self.window_sizes = self._compute_window_sizes(config)
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len,
                                                     config.n_embd // config.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        nn.init.normal_(self.transformer.wte.weight, std=0.8)
        nn.init.normal_(self.lm_head.weight, std=0.001)
        bound = (3.0 / self.config.n_embd) ** 0.5
        for block in self.transformer.h:
            for projection in (block.attn.c_q, block.attn.c_k, block.attn.c_v):
                nn.init.uniform_(projection.weight, -bound, bound)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * bound, 0.4 * bound)
            nn.init.zeros_(block.mlp.c_proj.weight)
            if block.attn.ve_gate is not None:
                nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        for i in range(self.config.n_layer):
            depth_fraction = i / max(self.config.n_layer - 1, 1)
            self.resid_lambdas[i] = 1.15 - 0.10 * depth_fraction
            self.x0_lambdas[i] = 0.20 - 0.15 * depth_fraction
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, 0.2)
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        for embedding in self.value_embeds.values():
            nn.init.uniform_(embedding.weight, -bound, bound)
        self.cos, self.sin = self._precompute_rotary_embeddings(
            self.rotary_seq_len, self.config.n_embd // self.config.n_head)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channels = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
        inverse_frequency = base ** (-channels / head_dim)
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse_frequency)
        return frequencies.cos()[None, :, None, :], frequencies.sin()[None, :, None, :]

    @staticmethod
    def _compute_window_sizes(config):
        short = ((config.sequence_len + 511) // 512) * 128
        windows = [(config.sequence_len if config.window_pattern[i % len(config.window_pattern)]
                    == "L" else short, 0) for i in range(config.n_layer)]
        windows[-1] = (config.sequence_len, 0)
        return windows

    def get_device(self):
        return self.transformer.wte.weight.device

    def _logits(self, x):
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        return 15.0 * torch.tanh(logits / 15.0)

    def _chunk_loss(self, x, targets, reduction):
        # Mean cross_entropy returns NaN for an entirely masked batch. Define
        # its loss as a differentiable zero, for dense and chunked loss alike.
        summed = "sum" if reduction == "mean" else reduction
        loss = F.cross_entropy(self._logits(x), targets,
                               ignore_index=-1, reduction=summed)
        return loss / targets.ne(-1).sum().clamp_min(1) if reduction == "mean" else loss

    def _initial_activations(self, idx):
        x = norm(self.transformer.wte(idx))
        if idx.shape[1] > 1:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat((x[:, :1], x[:, 1:] + gate * x[:, :-1]), dim=1)
        return x

    @torch.no_grad()
    def prepare_prefix(self, idx, first_active):
        """Compute a detached inactive prefix for reuse across accumulation microbatches."""
        if idx.ndim != 2 or idx.shape[0] < 1 or not 0 < idx.shape[1] <= self.config.sequence_len:
            raise ValueError("idx must be [batch, tokens] with batch >= 1 and 1 <= tokens <= sequence_len")
        if isinstance(first_active, bool) or not isinstance(first_active, int):
            raise ValueError("first_active must be an integer layer index")
        if not 0 <= first_active <= self.config.n_layer:
            raise ValueError("first_active must be within the transformer layer range")
        cos_sin = self.cos[:, :idx.shape[1]], self.sin[:, :idx.shape[1]]
        x0 = self._initial_activations(idx)
        x, x_backout = x0, None
        for i in range(first_active):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i])
            if i == self.config.n_layer // 2:
                x_backout = x
        return x.detach(), None if x_backout is None else x_backout.detach()

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean", active_layers=None,
                skip_inactive_layers=False, prefix_cache=None):
        if kv_cache is not None:
            raise NotImplementedError("Use generate(); KV-cache serving is outside this adaptation")
        if idx.ndim != 2 or idx.shape[0] < 1 or not 0 < idx.shape[1] <= self.config.sequence_len:
            raise ValueError("idx must be [batch, tokens] with batch >= 1 and 1 <= tokens <= sequence_len")
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as idx")
        if loss_reduction not in ("mean", "sum", "none"):
            raise ValueError("loss_reduction must be mean, sum or none")
        length = idx.shape[1]
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        x = self._initial_activations(idx)
        if not isinstance(skip_inactive_layers, bool):
            raise ValueError("skip_inactive_layers must be a boolean")
        if active_layers is not None:
            active_layers = frozenset(active_layers)
            if not active_layers:
                raise ValueError("active_layers must contain at least one transformer layer")
            if any(layer < 0 or layer >= len(self.transformer.h) for layer in active_layers):
                raise ValueError("active_layers contains an invalid transformer layer")
            if skip_inactive_layers:
                first_active = min(active_layers)
                expected_suffix = frozenset(range(first_active, len(self.transformer.h)))
                if active_layers != expected_suffix:
                    raise ValueError(
                        "skip_inactive_layers requires a contiguous active suffix"
                    )
        inactive_parameters = []
        if active_layers is not None and not skip_inactive_layers:
            for i in range(len(self.transformer.h)):
                if i in active_layers:
                    continue
                modules = [self.transformer.h[i]]
                if str(i) in self.value_embeds:
                    modules.append(self.value_embeds[str(i)])
                for module in modules:
                    for parameter in module.parameters():
                        if parameter.requires_grad:
                            parameter.requires_grad_(False)
                            inactive_parameters.append(parameter)
        x0 = x
        first_active = min(active_layers) if active_layers is not None else 0
        if prefix_cache is not None:
            if active_layers is None or not skip_inactive_layers:
                raise ValueError("prefix_cache requires skip_inactive_layers with an active suffix")
            expected_suffix = frozenset(range(first_active, len(self.transformer.h)))
            if active_layers != expected_suffix:
                raise ValueError("prefix_cache requires a contiguous active suffix")
            if not isinstance(prefix_cache, tuple) or len(prefix_cache) != 2:
                raise ValueError("prefix_cache must be a (prefix, backout) tuple")
            cached_x, cached_backout = prefix_cache
            if not torch.is_tensor(cached_x) or cached_x.shape != x.shape:
                raise ValueError("prefix_cache prefix shape must match idx activations")
            if cached_x.device != x.device or cached_x.dtype != x.dtype:
                raise ValueError("prefix_cache prefix must match idx activation device and dtype")
            if cached_backout is not None and (
                    not torch.is_tensor(cached_backout)
                    or cached_backout.shape != x.shape
                    or cached_backout.device != x.device
                    or cached_backout.dtype != x.dtype):
                raise ValueError("prefix_cache backout must match idx activation shape, device and dtype")
            x, x_backout = cached_x, cached_backout
            start_layer = first_active
        else:
            x_backout = None
            start_layer = 0
        try:
            for i, block in enumerate(self.transformer.h):
                if i < start_layer:
                    continue
                layer_active = active_layers is None or i in active_layers
                with torch.set_grad_enabled(torch.is_grad_enabled()):
                    x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
                    if active_layers is None or layer_active or not skip_inactive_layers:
                        ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
                        if (self.config.activation_checkpointing and active_layers is None
                                and self.training and torch.is_grad_enabled()):
                            # Binding the current block/window avoids late-binding loop closures on recompute.
                            call = partial(block, cos_sin=cos_sin, window_size=self.window_sizes[i])
                            x = checkpoint(call, x, ve, use_reentrant=False)
                        else:
                            x = block(x, ve, cos_sin, self.window_sizes[i])
                    else:
                        with torch.no_grad():
                            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
                            x = block(x, ve, cos_sin, self.window_sizes[i])
                if i == self.config.n_layer // 2:
                    x_backout = x
        finally:
            for parameter in inactive_parameters:
                parameter.requires_grad_(True)
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)
        if targets is None:
            return self._logits(x)
        chunk_size = self.config.logit_chunk_size
        if chunk_size == 0:
            return self._chunk_loss(
                x.reshape(-1, x.shape[-1]), targets.reshape(-1), loss_reduction,
            )
        # Loss checkpointing releases per-token vocabulary activations; plain chunking alone
        # would retain every chunk's softmax graph until backward and save little memory.
        flat_x, flat_y = x.reshape(-1, x.shape[-1]), targets.reshape(-1)
        chunk_reduction = "none" if loss_reduction == "none" else "sum"
        losses = []
        call = partial(self._chunk_loss, reduction=chunk_reduction)
        for start in range(0, flat_y.numel(), chunk_size):
            xx, yy = flat_x[start:start + chunk_size], flat_y[start:start + chunk_size]
            if self.training and torch.is_grad_enabled():
                losses.append(checkpoint(call, xx, yy, use_reentrant=False))
            else:
                losses.append(call(xx, yy))
        if loss_reduction == "none":
            return torch.cat(losses)
        loss = torch.stack(losses).sum()
        return loss / flat_y.ne(-1).sum().clamp_min(1) if loss_reduction == "mean" else loss

    def generate(self, tokens: list[int], max_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, seed: int = 42) -> Iterator[int]:
        """Yield tokens without changing caller grad mode or model training mode.

        Generation uses a sliding context and no KV cache. Evaluation and
        inference mode end before each yield, including a partially consumed
        generator that the caller keeps alive.
        """
        if not tokens or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("Need nonempty tokens and integer max_tokens >= 0")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
            raise ValueError("top_k must be a positive integer or None")
        device = self.get_device()
        rng = torch.Generator(device=device).manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_tokens):
            was_training = self.training
            with torch.inference_mode():
                self.eval()
                try:
                    logits = self(ids[:, -self.config.sequence_len:])[:, -1]
                    if top_k is not None:
                        cutoff = torch.topk(logits, min(top_k, logits.shape[-1])).values[:, -1:]
                        logits = logits.masked_fill(logits < cutoff, -torch.inf)
                    if temperature == 0:
                        next_id = logits.argmax(dim=-1, keepdim=True)
                    else:
                        probabilities = F.softmax(logits / temperature, dim=-1)
                        next_id = torch.multinomial(probabilities, 1, generator=rng)
                    ids = torch.cat((ids, next_id), dim=1)
                    next_token = next_id.item()
                finally:
                    self.train(was_training)
            yield next_token
