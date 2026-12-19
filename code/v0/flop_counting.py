import torch
import torch.nn as nn

def _conv2d_flops(module: nn.Conv2d, x, y):
    """
    x: input tensor (N, Cin, H_in, W_in)
    y: output tensor (N, Cout, H_out, W_out)
    """
    batch_size = x.shape[0]
    Cin = module.in_channels
    Cout = module.out_channels
    kernel_h, kernel_w = module.kernel_size
    groups = module.groups
    H_out, W_out = y.shape[2], y.shape[3]

    # multiplications per output = Cin/groups * Kh * Kw
    # + maybe bias (we'll treat bias as 1 add)
    kernel_mul_add = (Cin // groups) * kernel_h * kernel_w
    bias_ops = 1 if module.bias is not None else 0

    # Total MACs: N * Cout * H_out * W_out * kernel_mul_add
    macs = batch_size * Cout * H_out * W_out * kernel_mul_add
    # Convert MACs to FLOPs (mul+add)
    flops = 2 * macs + bias_ops * batch_size * Cout * H_out * W_out
    return flops


def _linear_flops(module: nn.Linear, x, y):
    """
    x: input tensor (..., in_features)
    y: output tensor (..., out_features)
    """
    batch_size = x.shape[0]
    in_features = module.in_features
    out_features = module.out_features

    # x is (N, in_features) after flatten; just in case we’ll compute as N * in * out
    macs = batch_size * in_features * out_features
    bias_ops = 1 if module.bias is not None else 0
    flops = 2 * macs + bias_ops * batch_size * out_features
    return flops


def _bn_flops(module: nn.modules.batchnorm._BatchNorm, x, y):
    # Per element: (x - mean)/sqrt(var+eps) * gamma + beta = ~4 FLOPs per element
    # This is small compared to conv/linear, but we can count it.
    num_elements = x.numel()
    return 4 * num_elements


def _activation_flops(x, y):
    # Roughly 1 FLOP per element (e.g., ReLU: max(x,0); GELU more expensive).
    return x.numel()


def _pool_flops(x, y, kernel_size):
    # Max/avgpool: ~ kernel_size elements scanned per output
    # kernel_size may be int or tuple
    if isinstance(kernel_size, int):
        k = kernel_size * kernel_size
    elif isinstance(kernel_size, tuple):
        k = kernel_size[0] * kernel_size[1]
    else:
        k = 1
    return y.numel() * k


def compute_forward_flops(model: nn.Module, inputs: torch.Tensor, cache: dict = None) -> int:
    """
    Compute forward FLOPs for a single batch through `model` on given `inputs`.
    Caches 'per_sample_flops' so subsequent calls can be cheap.

    Usage in training:
        forward_flops = compute_forward_flops(model, images, cache=flop_cache)
    """
    if cache is None:
        cache = {}

    # If we've already computed per-sample flops for this model, reuse
    if "per_sample_flops" in cache:
        per_sample = cache["per_sample_flops"]
        return per_sample * inputs.shape[0]

    flops = 0
    handles = []

    def hook_fn(module, inp, out):
        nonlocal flops
        x = inp[0]
        y = out

        if isinstance(module, nn.Conv2d):
            flops_local = _conv2d_flops(module, x, y)
        elif isinstance(module, nn.Linear):
            flops_local = _linear_flops(module, x, y)
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            flops_local = _bn_flops(module, x, y)
        elif isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.GELU, nn.SiLU, nn.ELU)):
            flops_local = _activation_flops(x, y)
        elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
            flops_local = _pool_flops(x, y, getattr(module, "kernel_size", 1))
        elif isinstance(module, nn.MultiheadAttention):
            # x: (L, N, E)
            L, N, E = x.shape
            num_heads = module.num_heads
            head_dim = E // num_heads
            # Q, K, V projections + output projection
            proj_flops = 4 * L * N * E * E
            # Attention scores and weighted values
            attn_flops = 2 * N * num_heads * L * L * head_dim
            flops_local = proj_flops + attn_flops
        elif isinstance(module, nn.LayerNorm):
            # (x - mean) / sqrt(var + eps) * weight + bias: ~5 FLOPs per element
            flops_local = 5 * x.numel()
        elif isinstance(module, nn.Embedding):
            # Embedding lookup: 0 FLOPs (no multiply/add, just table lookup)
            flops_local = 0
        elif isinstance(module, nn.Dropout):
            # Dropout is just masking, no FLOPs
            flops_local = 0
        elif isinstance(module, nn.Identity):
            # Dropout is just masking, no FLOPs
            flops_local = 0
        else:
            raise NotImplementedError(f"FLOP counting not implemented for module type: {type(module)}")

        flops += flops_local

    # Register hooks on leaf modules
    for m in model.modules():
        # Skip the top-level model and containers; only count leaf modules with parameters or obvious compute
        if len(list(m.children())) == 0:
            handles.append(m.register_forward_hook(hook_fn))

    # Run a single forward pass
    with torch.no_grad():
        _ = model(inputs)

    # Remove hooks
    for h in handles:
        h.remove()

    # Cache per-sample flops
    batch_size = inputs.shape[0]
    per_sample_flops = flops // max(batch_size, 1)
    cache["per_sample_flops"] = per_sample_flops
    return flops
