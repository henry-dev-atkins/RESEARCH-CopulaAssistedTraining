"""Single-device baselines, including nanochat's modern Muon matrix update.

The ``muon`` baseline follows the matrix mathematics in karpathy/nanochat's
``nanochat/optim.py`` (read September 2026): Nesterov EMA, MuonEq row
equilibration, Polar Express, Muon+ renormalization, NorMuon variance reduction,
and cautious weight decay. Matrix learning rates are multiplied by
``sqrt(max(1, rows / columns))``. Embeddings, output head, gates, and scalars
use AdamW. Source: https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py

This implementation batches equal-shaped matrices on one device and retains
FP32 optimizer state. It deliberately has no distributed communication or
optimizer-state sharding. CUDA orthogonalization uses BF16 when supported;
otherwise it uses FP32. Compared with upstream, FP32 state is mandatory and
parameter-group learning rates are exposed directly rather than applying
upstream's model-width and embedding/head-specific training recipe. Therefore
this is an upstream-inspired optimizer baseline, not a reproduction of an
upstream speedrun. Compilation of the direction kernel is optional.

All returned optimizers subclass torch.optim.Optimizer, so native GradScaler,
gradient clipping, zero_grad(set_to_none=True), and checkpoints work normally.
Parameters with grad=None are skipped; a zero gradient still advances momentum
and weight decay, just as it does for the dense optimizers.

Adapted from MIT-licensed nanochat by Andrej Karpathy and contributors; see the
repository's attribution and license files.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Callable, Iterable

import torch
from torch import Tensor
from torch.optim.adam import adam as _adam_step


POLAR_EXPRESS_COEFFICIENTS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _muon_direction(
    grads: Tensor,
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
    momentum: float,
    beta2: float,
    ns_steps: int,
    use_bfloat16: bool,
) -> Tensor:
    """Update stacked state in place and return FP32 normalized directions."""
    momentum_buffer.lerp_(grads, 1.0 - momentum)
    g = grads.lerp(momentum_buffer, momentum)
    x = g.bfloat16() if use_bfloat16 else g

    # Equilibrate original rows before using the smaller Gram matrix.
    target = x.float().norm(dim=(-2, -1), keepdim=True) / math.sqrt(x.size(-2))
    row_norm = x.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    x = x * (target / row_norm).to(x.dtype)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    tall = x.size(-2) > x.size(-1)
    for a, b, c in POLAR_EXPRESS_COEFFICIENTS[:ns_steps]:
        if tall:
            gram = x.mT @ x
            correction = b * gram + c * (gram @ gram)
            x = a * x + x @ correction
        else:
            gram = x @ x.mT
            correction = b * gram + c * (gram @ gram)
            x = a * x + correction @ x

    g = x.float()
    target_norm = math.sqrt(min(g.size(-2), g.size(-1)))
    current_norm = g.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm)

    # NorMuon uses a factored variance along the shorter matrix dimension.
    reduction_dim = -1 if g.size(-2) >= g.size(-1) else -2
    second_moment = g.square().mean(dim=reduction_dim, keepdim=True)
    reduction_size = g.size(reduction_dim)
    norm = (second_moment.sum(dim=(-2, -1), keepdim=True) * reduction_size).sqrt()
    second_momentum_buffer.lerp_(second_moment, 1.0 - beta2)
    inverse_std = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_norm = (
        second_moment * reduction_size * inverse_std.square()
    ).sum(dim=(-2, -1), keepdim=True).sqrt()
    scale = inverse_std * (norm / scaled_norm.clamp_min(1e-10))
    return g * scale


class CATAdamW(torch.optim.AdamW):
    """Apply AdamW to exact gradients and cached CAT predictions."""

    def __init__(self, params, *, lr, betas, eps, cat_controller):
        if cat_controller is None or cat_controller.config.method != "cat" or cat_controller.bypass:
            raise ValueError("CATAdamW requires a partial CAT controller")
        params = list(params)
        fused = all(parameter.is_cuda for group in params for parameter in group["params"])
        super().__init__(params, lr=lr, betas=betas, eps=eps, fused=fused)
        self.cat_controller = cat_controller
        self._groups = {
            parameter: group
            for group in self.param_groups
            for parameter in group["params"]
        }

    @torch.no_grad()
    def step(self, closure=None):
        """Update exact and cached CAT gradients in one native AdamW call per group."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        virtual_ready = self.cat_controller._virtual_ready
        virtual = self.cat_controller.virtual_gradients() if virtual_ready else {}
        inactive = (
            set(self.cat_controller._predicted_inactive_names)
            if self.cat_controller.config.update_inactive else set()
        )
        inactive_parameters = {
            self.cat_controller.params[name]: name for name in inactive
        }
        for group in self.param_groups:
            parameters, gradients, exp_avgs, exp_avg_sqs, state_steps = [], [], [], [], []
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None and parameter in inactive_parameters:
                    gradient = virtual[inactive_parameters[parameter]] * self.cat_controller._virtual_scale
                if gradient is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.zeros(
                        (), dtype=torch.float32,
                        device=parameter.device if group["capturable"] or group["fused"] else "cpu",
                    )
                    state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                parameters.append(parameter)
                gradients.append(gradient)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                state_steps.append(state["step"])
            if parameters:
                _adam_step(
                    parameters, gradients, exp_avgs, exp_avg_sqs, [], state_steps,
                    foreach=group["foreach"], capturable=group["capturable"],
                    differentiable=group["differentiable"], fused=group["fused"], amsgrad=False,
                    beta1=group["betas"][0], beta2=group["betas"][1], lr=group["lr"],
                    weight_decay=group["weight_decay"], eps=group["eps"], maximize=group["maximize"],
                    decoupled_weight_decay=True,
                )
        if virtual_ready:
            if set(virtual) != inactive:
                raise RuntimeError("CAT virtual gradients did not cover every inactive parameter")
            self.cat_controller.finish_virtual_step()
        return loss


class MuonAdamW(torch.optim.Optimizer):
    """One GradScaler-compatible optimizer for Muon and auxiliary AdamW.

    Groups contain ``kind`` (``muon`` or ``adamw``), ``lr``, ``weight_decay``,
    and the ordinary optimizer-specific settings. Muon groups must contain
    equal-shaped matrices. FP32 model parameters are recommended; FP16/BF16
    parameters have FP32 states but no separate FP32 master weights.
    """

    def __init__(
        self,
        param_groups: Iterable[dict],
        *,
        compile_step: bool = False,
        cat_controller=None,
    ):
        super().__init__(param_groups, defaults={})
        self.cat_controller = cat_controller
        self._cat_names = (
            {parameter: name for name, parameter in cat_controller.params.items()}
            if cat_controller is not None else {}
        )
        for group in self.param_groups:
            kind = group.get("kind")
            if kind not in ("muon", "adamw"):
                raise ValueError(f"Invalid optimizer group kind: {kind!r}")
            if not math.isfinite(group["lr"]) or group["lr"] < 0:
                raise ValueError("Learning rates must be finite and nonnegative")
            if not math.isfinite(group["weight_decay"]) or group["weight_decay"] < 0:
                raise ValueError("Weight decay must be finite and nonnegative")
            group.setdefault("initial_lr", group["lr"])
            if kind == "muon":
                if (not isinstance(group["ns_steps"], int)
                        or not 1 <= group["ns_steps"] <= len(POLAR_EXPRESS_COEFFICIENTS)):
                    raise ValueError("Polar Express requires muon_steps between 1 and 5")
                if not (0 <= group["momentum"] < 1 and 0 <= group["beta2"] < 1):
                    raise ValueError("Muon momentum and beta2 must be in [0, 1)")
                shapes = {tuple(p.shape) for p in group["params"]}
                devices = {p.device for p in group["params"]}
                dtypes = {p.dtype for p in group["params"]}
                if (len(shapes) > 1 or len(devices) > 1 or len(dtypes) > 1
                        or any(p.ndim < 2 or p.numel() == 0 for p in group["params"])):
                    raise ValueError("Each Muon group must have nonempty, equal-shaped matrices of one device and dtype")
            else:
                if len(group["betas"]) != 2 or not all(0 <= b < 1 for b in group["betas"]):
                    raise ValueError("AdamW requires two betas in [0, 1)")
                if not math.isfinite(group["eps"]) or group["eps"] <= 0:
                    raise ValueError("AdamW epsilon must be finite and positive")
        self._direction: Callable = _muon_direction
        if compile_step:
            self._direction = torch.compile(_muon_direction, dynamic=False, fullgraph=True)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict normally casts floating buffers to p.dtype.
        # Recover original FP32 values, not a rounded BF16 intermediate.
        for saved_group, current_group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, p in zip(saved_group["params"], current_group["params"]):
                original = state_dict["state"].get(saved_id, {})
                for name in ("momentum_buffer", "second_momentum_buffer", "exp_avg", "exp_avg_sq"):
                    if name in original:
                        self.state[p][name] = original[name].to(device=p.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure=None):
        """Apply Muon or AdamW updates, including CAT virtual gradients.

        CAT supplies a detached gradient for every predicted inactive parameter.
        The optimiser consumes those values without materialising them in
        ``parameter.grad``, preserving the point of the virtual update path.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        virtual_ready = bool(self.cat_controller and self.cat_controller._virtual_ready)
        virtual = self.cat_controller.virtual_gradients() if virtual_ready else {}
        consumed_virtual = set()
        for group in self.param_groups:
            active, gradients = [], []
            for parameter in group["params"]:
                gradient = parameter.grad
                name = self._cat_names.get(parameter)
                if gradient is None and name in virtual:
                    gradient = virtual[name] * self.cat_controller._virtual_scale
                    consumed_virtual.add(name)
                if gradient is not None:
                    active.append(parameter)
                    gradients.append(gradient)
            if not active:
                continue
            if any(gradient.is_sparse for gradient in gradients):
                raise RuntimeError("MuonAdamW requires dense gradients")
            if group["kind"] == "muon":
                self._step_muon(group, active, gradients)
            else:
                self._step_adamw(group, active, gradients)
        if virtual_ready:
            if consumed_virtual != set(virtual):
                missing = sorted(set(virtual) - consumed_virtual)
                raise RuntimeError(f"Muon CAT virtual gradients were not consumed: {missing[:5]}")
            self.cat_controller.finish_virtual_step()
        return loss

    def _step_muon(self, group: dict, params: list[Tensor], gradients: list[Tensor]):
        rows = params[0].shape[0]
        cols = params[0].numel() // rows
        variance_shape = (rows, 1) if rows >= cols else (1, cols)
        states = []
        for p in params:
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["momentum_buffer"] = torch.zeros((rows, cols), device=p.device, dtype=torch.float32)
                state["second_momentum_buffer"] = torch.zeros(variance_shape, device=p.device, dtype=torch.float32)
            state["step"] += 1
            states.append(state)
        grads = torch.stack([gradient.float().reshape(rows, cols) for gradient in gradients])
        momentum = torch.stack([state["momentum_buffer"] for state in states])
        variance = torch.stack([state["second_momentum_buffer"] for state in states])
        use_bfloat16 = grads.is_cuda and torch.cuda.is_bf16_supported()
        direction = self._direction(
            grads, momentum, variance, group["momentum"], group["beta2"],
            group["ns_steps"], use_bfloat16,
        )
        lr = group["lr"] * math.sqrt(max(1.0, rows / cols))
        weight_decay = group["weight_decay"]
        for index, (p, state) in enumerate(zip(params, states)):
            update = direction[index].reshape_as(p)
            p32 = p.float()
            # Decay is cautious only on the Muon groups, as in upstream.
            if weight_decay:
                decay_mask = (update * p32) >= 0
                p32.add_(p32 * decay_mask, alpha=-lr * weight_decay)
            p32.add_(update, alpha=-lr)
            p.copy_(p32)
            state["momentum_buffer"].copy_(momentum[index])
            state["second_momentum_buffer"].copy_(variance[index])

    def _step_adamw(self, group: dict, params: list[Tensor], gradients: list[Tensor]):
        beta1, beta2 = group["betas"]
        lr, weight_decay, eps = group["lr"], group["weight_decay"], group["eps"]
        for p, gradient in zip(params, gradients):
            grad = gradient.float()
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            state["step"] += 1
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.lerp_(grad.square(), 1.0 - beta2)
            bias1, bias2 = 1.0 - beta1 ** state["step"], 1.0 - beta2 ** state["step"]
            denom = (exp_avg_sq / bias2).sqrt().add_(eps)
            p32 = p.float()
            p32.mul_(1.0 - lr * weight_decay)
            p32.addcdiv_(exp_avg, denom, value=-lr / bias1)
            p.copy_(p32)


def build_optimizer(
    model: torch.nn.Module,
    name: str,
    learning_rate: float,
    weight_decay: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
    muon_steps: int = 5,
    aux_learning_rate: float = 3e-4,
    muon_momentum: float = 0.95,
    muon_beta2: float = 0.95,
    compile_step: bool = False,
    cat_controller=None,
    optimizer_profile: str = "local",
    embedding_learning_rate: float = 0.3,
    unembedding_learning_rate: float = 0.008,
    scalar_learning_rate: float = 0.5,
) -> torch.optim.Optimizer:
    """Build a dense optimizer with explicit, schedulable learning-rate groups.

    ``adamw`` uses torch's AdamW (fused when all parameters are on CUDA).
    ``sgd`` uses torch SGD with beta1 momentum and Nesterov when beta1 > 0;
    its weight decay is ordinary coupled L2, matching torch.optim.SGD.
    Both apply weight decay to tensors of dimension >= 2 and exclude scalars
    and vectors. ``muon`` uses modern Muon for transformer.h matrices except
    gates, with AdamW at aux_learning_rate for all remaining parameters.
    ``learning_rate`` is the Muon matrix LR when name="muon" (typically .02).
    Schedulers should multiply each group's initial_lr by a common factor.
    """
    name = name.lower()
    optimizer_profile = optimizer_profile.lower()
    beta1, beta2 = float(beta1), float(beta2)
    if name not in ("adamw", "sgd", "muon"):
        raise ValueError(f"Unknown optimizer {name!r}; choose adamw, sgd, or muon")
    if optimizer_profile not in ("local", "nanochat_reference"):
        raise ValueError("optimizer_profile must be local or nanochat_reference")
    if optimizer_profile == "nanochat_reference" and name != "muon":
        raise ValueError("nanochat_reference profile requires optimizer=muon")
    if not all(math.isfinite(x) and x >= 0 for x in (learning_rate, weight_decay, aux_learning_rate)):
        raise ValueError("Learning rates and weight decay must be finite and nonnegative")
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError("beta1 and beta2 must be in [0, 1)")
    named_params = [(n.removeprefix("_orig_mod."), p) for n, p in model.named_parameters() if p.requires_grad]
    if not named_params:
        raise ValueError("Model has no trainable parameters")
    if any(p.is_complex() or not p.is_floating_point() for _, p in named_params):
        raise ValueError("Only real floating-point parameters are supported")

    groups = []
    if name in ("adamw", "sgd"):
        for decay in (True, False):
            params = [p for _, p in named_params if (p.ndim >= 2) == decay]
            if params:
                groups.append(dict(params=params, lr=learning_rate, initial_lr=learning_rate,
                                   weight_decay=weight_decay if decay else 0.0,
                                   label="decay" if decay else "no_decay"))
        if name == "adamw":
            fused = all(p.is_cuda for _, p in named_params)
            if cat_controller is not None:
                return CATAdamW(
                    groups,
                    lr=learning_rate,
                    betas=(beta1, beta2),
                    eps=1e-8,
                    cat_controller=cat_controller,
                )
            return torch.optim.AdamW(groups, lr=learning_rate, betas=(beta1, beta2), eps=1e-8, fused=fused)
        return torch.optim.SGD(groups, lr=learning_rate, momentum=beta1, nesterov=beta1 > 0)

    if optimizer_profile == "nanochat_reference":
        return _build_nanochat_reference_optimizer(
            model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            embedding_learning_rate=embedding_learning_rate,
            unembedding_learning_rate=unembedding_learning_rate,
            scalar_learning_rate=scalar_learning_rate,
            cat_controller=cat_controller,
            compile_step=compile_step,
        )

    matrix_groups = defaultdict(list)
    auxiliary = {True: [], False: []}
    for param_name, p in named_params:
        if param_name.startswith("transformer.h.") and p.ndim >= 2 and "gate" not in param_name:
            matrix_groups[(tuple(p.shape), p.device, p.dtype)].append(p)
        else:
            auxiliary[p.ndim >= 2].append(p)
    if not matrix_groups:
        raise ValueError("Muon requires matrix parameters under model.transformer.h")
    for params in matrix_groups.values():
        groups.append(dict(params=params, kind="muon", lr=learning_rate, initial_lr=learning_rate,
                           weight_decay=weight_decay, momentum=muon_momentum,
                           beta2=muon_beta2, ns_steps=muon_steps, label="muon"))
    for decay, params in auxiliary.items():
        if params:
            groups.append(dict(params=params, kind="adamw", lr=aux_learning_rate,
                               initial_lr=aux_learning_rate, weight_decay=weight_decay if decay else 0.0,
                               betas=(beta1, beta2), eps=1e-8,
                               label="adamw_decay" if decay else "adamw_no_decay"))
    return MuonAdamW(groups, compile_step=compile_step, cat_controller=cat_controller)


def _build_nanochat_reference_optimizer(
    model: torch.nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    embedding_learning_rate: float,
    unembedding_learning_rate: float,
    scalar_learning_rate: float,
    cat_controller=None,
    compile_step: bool = False,
) -> torch.optim.Optimizer:
    """Build the current upstream nanochat Muon plus auxiliary AdamW groups.

    The profile follows ``GPT.setup_optimizer`` in upstream nanochat. Matrix
    tensors in transformer blocks use Muon. Embeddings, value embeddings,
    output weights and scalar controls use their explicit AdamW groups.
    """
    named = {name: parameter for name, parameter in model.named_parameters()
             if parameter.requires_grad}
    model_dim = getattr(getattr(model, "config", None), "n_embd", None)
    if not isinstance(model_dim, int) or model_dim < 1:
        raise ValueError("nanochat_reference requires model.config.n_embd")
    scale = (model_dim / 768) ** -0.5

    def take(prefix: str) -> list[Tensor]:
        return [parameter for name, parameter in named.items() if name.startswith(prefix)]

    matrix_params = [parameter for name, parameter in named.items()
                     if name.startswith("transformer.h.") and parameter.ndim >= 2]
    embedding_params = take("transformer.wte.")
    value_embedding_params = take("value_embeds.")
    lm_head_params = take("lm_head.")
    residual_params = [named[name] for name in ("resid_lambdas",) if name in named]
    x0_params = [named[name] for name in ("x0_lambdas",) if name in named]
    smear_params = [named[name] for name in ("smear_gate.weight", "smear_lambda", "backout_lambda")
                    if name in named]
    assigned = {id(parameter) for parameter in (
        matrix_params + embedding_params + value_embedding_params + lm_head_params
        + residual_params + x0_params + smear_params
    )}
    if assigned != {id(parameter) for parameter in named.values()}:
        raise ValueError("nanochat_reference optimiser groups do not cover the model exactly")

    groups = [
        dict(kind="adamw", label="lm_head", params=lm_head_params,
             lr=unembedding_learning_rate * scale,
             initial_lr=unembedding_learning_rate * scale,
             betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
        dict(kind="adamw", label="embedding", params=embedding_params,
             lr=embedding_learning_rate * scale,
             initial_lr=embedding_learning_rate * scale,
             betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
        dict(kind="adamw", label="value_embeddings", params=value_embedding_params,
             lr=embedding_learning_rate * scale * 0.5,
             initial_lr=embedding_learning_rate * scale * 0.5,
             betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
        dict(kind="adamw", label="residual_scalars", params=residual_params,
             lr=scalar_learning_rate * 0.01,
             initial_lr=scalar_learning_rate * 0.01,
             betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
        dict(kind="adamw", label="x0_scalars", params=x0_params,
             lr=scalar_learning_rate, initial_lr=scalar_learning_rate,
             betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        dict(kind="adamw", label="smear_scalars", params=smear_params,
             lr=0.2, initial_lr=0.2,
             betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
    ]
    by_shape = defaultdict(list)
    for parameter in matrix_params:
        by_shape[tuple(parameter.shape)].append(parameter)
    for parameters in by_shape.values():
        groups.append(dict(kind="muon", label="muon", params=parameters,
                           lr=learning_rate, initial_lr=learning_rate,
                           weight_decay=weight_decay, momentum=0.95,
                           beta2=0.9, ns_steps=5))
    return MuonAdamW(groups, compile_step=compile_step, cat_controller=cat_controller)
