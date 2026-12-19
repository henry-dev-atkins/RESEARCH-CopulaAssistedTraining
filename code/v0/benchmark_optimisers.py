from __future__ import annotations

import logging
import math
from typing import Iterable, List, Optional, Dict, Any
import torch
from torch import nn, Tensor
from torch.optim import Optimizer

from galore_torch import GaLoreAdamW as _GaLoreAdamW  # type: ignore[attr-defined]


logger = logging.getLogger(__name__)

def _matrix_inverse_root(mat: Tensor, eps: float) -> Tensor:
    """
    For the Shampoo optimiser
    Compute (mat + eps I)^(-1/2) for a symmetric, PSD matrix.

    mat_sym = 0.5 (mat + mat^T)
    mat_reg = mat_sym + eps I
    mat_reg = Q Sigma Q^T
    mat_reg^(-1/2) = Q Sigma^(-1/2) Q^T

    mat is 2D, square.
    mat is approximately symmetric PSD (as it comes from Gram matrices).
    """
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"_matix_inverse_root expects a square 2D matrix, got {mat.shape}")

    device = mat.device
    dtype = mat.dtype
    n = mat.shape[0]

    # Symmetrise and regularise
    mat_sym = 0.5 * (mat + mat.t())
    mat_reg = mat_sym + eps * torch.eye(n, device=device, dtype=dtype)

    eigvals, eigvecs = torch.linalg.eigh(mat_reg)
    eigvals_clamped = torch.clamp(eigvals, min=eps)
    inv_sqrt = eigvals_clamped.pow(-0.5)
    inv_root = eigvecs @ torch.diag(inv_sqrt) @ eigvecs.t()
    return inv_root


class ShampooOptimizer(Optimizer):
    """
    Minimal Shampoo optimizer for 2D parameters (matrix Shampoo).

    This implementation only preconditions 2D tensors.
    Non-2D parameters are updated with plain SGD + weight decay.

    For a weight matrix W in R^{out x in} and gradient G = dL/dW:
        - Left factor:
              L_t = E[G G^T] in R^{out x out}
        - Right factor:
              R_t = E[G^T G] in R^{in x in}
        - We maintain exponential moving averages:
              L_t from beta L_{t-1} + (1 - beta) (G G^T)
              R_t from beta R_{t-1} + (1 - beta) (G^T G)
        - Preconditioned gradient:
              G = L_t^{-1/2}  G  R_t^{-1/2}
        - Update:
              W from W - lr * G

    params : iterable of Tensor
        Model parameters.
    lr : float
        Learning rate.
    weight_decay : float
        L2 weight decay (applied before preconditioning).
    precond_decay : float
        Exponential decay beta for the preconditioner statistics (0 < beta < 1).
        beta close to 1.0 = slow update, long memory.
    epsilon : float
        Diagonal regularisation for inverse roots.
    update_freq : int
        How often to recompute the inverse roots (L^{-1/2}, R^{-1/2}).
    momentum : float
        Optional momentum applied on the preconditioned gradient.
    """

    def __init__(
                self,
                params: Iterable[Tensor],
                lr: float = 1e-3,
                weight_decay: float = 0.0,
                precond_decay: float = 0.9,
                epsilon: float = 1e-4,
                update_freq: int = 1,
                momentum: float = 0.0,
                ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not 0.0 < precond_decay <= 1.0:
            raise ValueError(f"Invalid precond_decay: {precond_decay}")
        if epsilon <= 0.0:
            raise ValueError(f"Invalid epsilon: {epsilon}")
        if update_freq < 1:
            raise ValueError(f"Invalid update_freq: {update_freq}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum: {momentum}")

        defaults = dict(
                        lr=lr,
                        weight_decay=weight_decay,
                        precond_decay=precond_decay,
                        epsilon=epsilon,
                        update_freq=update_freq,
                        momentum=momentum,
                        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """
        For each parameter p:
          - If p.grad is None: skip.
          - If p.grad is 2D:
                update left/right statistics (L, R),
                recompute inverse roots occasionally,
                precondition gradient and apply SGD(+momentum).
          - Else:
                apply plain SGD(+momentum) with weight decay.
        
        return:
            dict
                FLOP cost breakdown: {'gram_flops', 'ema_flops', 'inverse_flops', 
                'precond_flops', 'update_flops'}
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        flop_cost = {
                    'gram_flops': 0,
                    'ema_flops': 0,
                    'inverse_flops': 0,
                    'precond_flops': 0,
                    'update_flops': 0,
                    }

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            precond_decay = group["precond_decay"]
            epsilon = group["epsilon"]
            update_freq = group["update_freq"]
            momentum = group["momentum"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if not torch.isfinite(grad).all():
                    # Skip non-finite gradients to avoid corrupting stats.
                    logger.warning(f"Shampoo: non-finite gradient for param {p.shape}, skipping.")
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if grad.ndim == 2:
                        out_dim, in_dim = grad.shape
                        eye_out = torch.eye(out_dim, device=grad.device, dtype=grad.dtype)
                        eye_in = torch.eye(in_dim, device=grad.device, dtype=grad.dtype)
                        state["L"] = epsilon * eye_out.clone()
                        state["R"] = epsilon * eye_in.clone()
                        # Inverse roots
                        state["L_inv"] = eye_out.clone()
                        state["R_inv"] = eye_in.clone()
                    if momentum > 0.0:
                        state["momentum_buffer"] = torch.zeros_like(grad)

                state["step"] += 1
                step = state["step"]

                numel = p.numel()

                # Plain SGD fall-back for non-2D params
                if grad.ndim != 2:
                    logger.debug(f"Shampoo: parameter {p.shape} is not 2D, using SGD update.")
                    d_p = grad
                    if weight_decay > 0.0:
                        d_p = d_p + weight_decay * p.data
                        flop_cost['update_flops'] += 2 * numel
                    if momentum > 0.0:
                        buf = state["momentum_buffer"]
                        buf.mul_(momentum).add_(d_p)
                        d_p = buf
                        flop_cost['update_flops'] += 3 * numel
                    p.data.add_(d_p, alpha=-lr)
                    flop_cost['update_flops'] += 2 * numel
                    continue

                # Shampoo for 2D params 
                out_dim, in_dim = grad.shape
                
                # Apply weight decay on gradient before curvature stats
                if weight_decay > 0.0:
                    grad = grad + weight_decay * p.data
                    flop_cost['update_flops'] += 2 * numel

                L = state["L"]     # (out_dim, out_dim)
                R = state["R"]     # (in_dim, in_dim)
                L_inv = state["L_inv"]
                R_inv = state["R_inv"]

                # Update second-moment statistics with exponential decay
                # G G^T: 2 * out * out * in FLOPs
                # G^T G: 2 * in * in * out FLOPs
                gram_left = grad @ grad.t()       # (out, out)
                gram_right = grad.t() @ grad      # (in, in)
                flop_cost['gram_flops'] += 2 * out_dim * out_dim * in_dim
                flop_cost['gram_flops'] += 2 * in_dim * in_dim * out_dim

                # EMA updates: 2 * (out^2 + in^2) for mul + add
                L.mul_(precond_decay).add_(gram_left, alpha=1.0 - precond_decay)
                R.mul_(precond_decay).add_(gram_right, alpha=1.0 - precond_decay)
                flop_cost['ema_flops'] += 2 * (out_dim ** 2 + in_dim ** 2)

                # Recompute (L + eps I)^(-1/2), (R + eps I)^(-1/2) every update_freq steps
                # Eigendecomposition is O(n^3)
                if step % update_freq == 0:
                    L_inv.copy_(_matrix_inverse_root(L, eps=epsilon))
                    R_inv.copy_(_matrix_inverse_root(R, eps=epsilon))
                    flop_cost['inverse_flops'] += out_dim ** 3 + in_dim ** 3

                # Precondition gradient: G = L_inv @ grad @ R_inv
                # L_inv @ grad: out x out @ out x in = 2 * out * out * in
                # result @ R_inv: out x in @ in x in = 2 * out * in * in
                precond_grad = L_inv @ grad @ R_inv
                flop_cost['precond_flops'] += 2 * out_dim * out_dim * in_dim
                flop_cost['precond_flops'] += 2 * out_dim * in_dim * in_dim

                # Momentum on preconditioned gradient (optional)
                d_p = precond_grad
                if momentum > 0.0:
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(d_p)
                    d_p = buf
                    flop_cost['update_flops'] += 3 * numel

                # Parameter update
                p.data.add_(d_p, alpha=-lr)
                flop_cost['update_flops'] += 2 * numel

        return flop_cost



# K-FAC Optimiser (Linear layers only)
class _KFACLinearState:
    """
    Per-layer state for K-FAC on nn.Linear
    Attributes
    a : Tensor
        Last-forward activations (inputs) of shape (N, in_features).
    g : Tensor
        Last-backward output gradients of shape (N, out_features).
    A : Tensor
        Kronecker factor for inputs: E[a^T a] in R^{in x in}.
    G : Tensor
        Kronecker factor for output grads: E[g^T g] in R^{out x out}.
    """
    __slots__ = ("a", "g", "A", "G")
    def __init__(self):
        self.a: Optional[Tensor] = None
        self.g: Optional[Tensor] = None
        self.A: Optional[Tensor] = None
        self.G: Optional[Tensor] = None


class KFACOptimizer(Optimizer):
    """
    Minimal K-FAC optimiser for fully-connected (Linear) layers.
    This is a single-GPU, Linear-only implementation intended for benchmarking.
    Mathematical idea, not production replacement of open source K-FAC libraries.
    For a Linear layer y = W x + b with W in R^{out x in}:
        - Let a = x be the input activations, (N, in)
        - Let g = dL/dy be the output gradients, (N, out)
    K-FAC approximates the Fisher Information Matrix (FIM) for vec(W) as:
        F = G x A (tensir product)
    where:
        A = E[a^T a] in R^{in x in}
        G = E[g^T g] in R^{out x out}
    Given the gradient of weights d_W L (out x in), the natural (precond-)gradient update is:
        dW = (G + Sigma I_out)^{-1}  d_W L  (A + Sigma I_in)^{-1}
    where Sigma > 0 is a damping parameter.
    In this implementation:
        - A and G are tracked as exponential moving averages.
        - On each step:
            (a) update A and G from the latest mini-batch,
            (b) every 'update_freq' steps, precondition gradients with A,G,
            (c) apply an SGD-style update with optional momentum and weight decay.
    Restrictions
    - Supports only nn.Linear layers (weights must be 2D).
    - Single-GPU only.
    """

    def __init__(
                self,
                model: nn.Module,
                lr: float = 1e-3,
                momentum: float = 0.9,
                stat_decay: float = 0.95,
                damping: float = 1e-3,
                weight_decay: float = 0.0,
                update_freq: int = 1,
                ) -> None:

        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if not 0.0 < stat_decay < 1.0:
            raise ValueError(f"Invalid stat_decay: {stat_decay}")
        if damping <= 0.0:
            raise ValueError(f"Invalid damping: {damping}")
        if update_freq < 1:
            raise ValueError(f"Invalid update_freq: {update_freq}")

        params = [p for p in model.parameters() if p.requires_grad]
        defaults = dict(
                        lr=lr,
                        momentum=momentum,
                        stat_decay=stat_decay,
                        damping=damping,
                        weight_decay=weight_decay,
                        update_freq=update_freq,
                        )
        super().__init__(params, defaults)

        self.model = model
        self._layer_states: Dict[nn.Linear, _KFACLinearState] = {}
        self._handles: List[Any] = []
        self._step_count: int = 0

        # Register hooks on Linear layers
        self._register_hooks()

        # Momentum buffers (per-parameter) if momentum > 0
        if momentum > 0.0:
            for group in self.param_groups:
                for p in group["params"]:
                    self.state[p]["momentum_buffer"] = torch.zeros_like(p.data)

    # Register hooks
    def _register_hooks(self) -> None:
        """
        Attach forward-pre and backward hooks to nn.Linear layers
        to capture activations 'a' and output gradients 'g'.
        """
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                self._layer_states[module] = _KFACLinearState()

                # Save activations (inputs to Linear)
                handle_fwd = module.register_forward_pre_hook(self._save_input)
                # Save output gradients
                handle_bwd = module.register_full_backward_hook(self._save_grad_output)
                self._handles.extend([handle_fwd, handle_bwd])

    def _save_input(self, module: nn.Module, inputs: tuple) -> None:
        """
        Forward-pre hook: store activations for this module.

        inputs[0] is the input tensor to nn.Linear, shape (N, in_features, ...)
        We reshape to 2D (N_total, in_features).
        """
        if module not in self._layer_states:
            return
        a = inputs[0]
        if a is None:
            return
        a = a.detach()
        if a.dim() > 2:
            a = a.view(-1, a.size(-1))
        self._layer_states[module].a = a

    def _save_grad_output(
                        self,
                        module: nn.Module,
                        grad_input: tuple,
                        grad_output: tuple,
                        ) -> None:
        """
        Backward hook: store output gradients for this module.

        grad_output[0] has the same shape as layer output y.
        We reshape to 2D (N_total, out_features).
        """
        if module not in self._layer_states:
            return
        g = grad_output[0]
        if g is None:
            return
        g = g.detach()
        if g.dim() > 2:
            g = g.view(-1, g.size(-1))
        self._layer_states[module].g = g

    def _update_kron_factors(
                            self,
                            group: Dict[str, Any],
                            ) -> None:
        """
        Update Kronecker factors A and G for each Linear layer
        using the most recent activations and output gradients.

        A := stat_decay * A + (1 - stat_decay) * (a^T a / N)
        G := stat_decay * G + (1 - stat_decay) * (g^T g / N)

        where N is the batch dimension (after flattening).
        """
        stat_decay: float = group["stat_decay"]

        for module, state in self._layer_states.items():
            a = state.a
            g = state.g
            if a is None or g is None:
                continue

            # a: (N, in), g: (N, out)
            N = a.size(0)
            if N == 0:
                continue

            A_new = (a.t() @ a) / float(N)  # (in, in)
            G_new = (g.t() @ g) / float(N)  # (out, out)

            if state.A is None:
                state.A = A_new
            else:
                state.A.mul_(stat_decay).add_(A_new, alpha=1.0 - stat_decay)

            if state.G is None:
                state.G = G_new
            else:
                state.G.mul_(stat_decay).add_(G_new, alpha=1.0 - stat_decay)

    # Actual logic now
    @torch.no_grad()
    def step(self, closure=None):
        """
        - Optionally evaluate closure.
        - Update Kronecker factors A,G (every step).
        - Every update_freq steps, precondition gradients for Linear layers.
        - Apply SGD-style update with momentum and weight decay.
        
        return:
        dict
            FLOP cost breakdown: {'factor_flops', 'ema_flops', 'solve_flops', 'precond_flops', 'update_flops'}
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1

        flop_cost = {
                    'factor_flops': 0,
                    'ema_flops': 0,
                    'solve_flops': 0,
                    'precond_flops': 0,
                    'update_flops': 0,
                    }

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            damping = group["damping"]
            weight_decay = group["weight_decay"]
            update_freq = group["update_freq"]

            # Update Kronecker factors and FLOPs
            stat_decay = group["stat_decay"]
            for module, state in self._layer_states.items():
                a = state.a
                g = state.g
                if a is None or g is None:
                    continue
                
                N = a.size(0)
                if N == 0:
                    continue
                
                in_dim = a.size(1)
                out_dim = g.size(1)
                
                # A = a^T @ a: 2 * in^2 * N FLOPs
                # G = g^T @ g: 2 * out^2 * N FLOPs
                A_new = (a.t() @ a) / float(N)
                G_new = (g.t() @ g) / float(N)
                flop_cost['factor_flops'] += 2 * in_dim * in_dim * N
                flop_cost['factor_flops'] += 2 * out_dim * out_dim * N
                
                # EMA update: 2 * (in^2 + out^2)
                if state.A is None:
                    state.A = A_new
                else:
                    state.A.mul_(stat_decay).add_(A_new, alpha=1.0 - stat_decay)
                    flop_cost['ema_flops'] += 2 * in_dim * in_dim
                
                if state.G is None:
                    state.G = G_new
                else:
                    state.G.mul_(stat_decay).add_(G_new, alpha=1.0 - stat_decay)
                    flop_cost['ema_flops'] += 2 * out_dim * out_dim

            # Precondition gradients with A,G every 'update_freq' steps
            do_precondition = (self._step_count % update_freq == 0)

            if do_precondition:
                for module, layer_state in self._layer_states.items():
                    if layer_state.A is None or layer_state.G is None:
                        continue

                    weight = module.weight
                    if weight.grad is None:
                        continue

                    grad_w = weight.grad.data  # (out, in)
                    if grad_w.dim() != 2:
                        raise RuntimeError("KFACOptimizer currently only supports Linear with 2D weight.")
                    
                    out_features, in_features = grad_w.shape

                    # Apply weight decay to gradient (as in SGD-with-decay)
                    if weight_decay > 0.0:
                        grad_w = grad_w + weight_decay * weight.data
                        flop_cost['update_flops'] += 2 * out_features * in_features

                    A = layer_state.A
                    G = layer_state.G

                    # Damped factors for numerical stability:
                    #  A_d = A + Sigma I_in
                    #  G_d = G + Sigma I_out
                    # Cast to float32 for linalg.solve (Half not supported)
                    A_f = A.float()
                    G_f = G.float()
                    I_in = torch.eye(in_features, device=A_f.device, dtype=A_f.dtype)
                    I_out = torch.eye(out_features, device=G_f.device, dtype=G_f.dtype)
                    A_d = A_f + damping * I_in
                    G_d = G_f + damping * I_out

                    # Cast gradient to float32 for linalg.solve
                    grad_w_f = grad_w.float()

                    # Precondition grad_w with two linear solves: grad' = (G_d^{-1}) @ grad_w @ (A_d^{-1})
                    X = torch.linalg.solve(G_d, grad_w_f)
                    # right-solve: solve A_d Y^T = X^T  -> Y = X A_d^{-1}
                    Y = torch.linalg.solve(A_d, X.t()).t()
                    
                    # Cost: O(n^3) for each factor + O(out * in * (out + in))
                    flop_cost['solve_flops'] += out_features ** 3 + in_features ** 3
                    flop_cost['precond_flops'] += 2 * out_features * in_features * out_features
                    flop_cost['precond_flops'] += 2 * out_features * in_features * in_features

                    # Original dtype, copy gradient
                    weight.grad.data.copy_(Y.to(weight.grad.dtype))
            else:
                # Even if we skip preconditioning this step, apply weight decay directly to the gradient for Linear weights.
                for module, layer_state in self._layer_states.items():
                    weight = module.weight
                    if weight.grad is None:
                        continue
                    if weight_decay > 0.0:
                        weight.grad.data.add_(weight.data, alpha=weight_decay)
                        flop_cost['update_flops'] += 2 * weight.numel()

            # Apply SGD + momentum for all params (Linear and others)
            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                numel = p.numel()

                if momentum > 0.0:
                    buf = self.state[p]["momentum_buffer"]
                    buf.mul_(momentum).add_(d_p)
                    d_p = buf
                    flop_cost['update_flops'] += 3 * numel

                # Parameter update
                p.data.add_(d_p, alpha=-lr)
                flop_cost['update_flops'] += 2 * numel

        return flop_cost



def make_galore_adamw(
                    param_groups: List[Dict[str, Any]],
                    lr: float,
                    **kwargs: Any,
                    ):
    """
    Construct GaLoreAdamW from galore_torch (if installed).

    This is a wrapper, not a re-implementation. It avoids re-creating a complex algorithm with multiple low-rank and quantisation options, which is better delegated to the official library.
    param_groups : list of dict
        Same structure as PyTorch optimizers. For GaLore, each param
        group that should use GaLore MUST include keys like 'rank',
        'update_proj_gap', 'scale', 'proj_type', etc. See GaLore docs.
    lr : float
        Learning rate passed to GaLoreAdamW.
    kwargs : dict
        Any extra keyword args forwarded to GaLoreAdamW.

    return
    optimizer : torch.optim.Optimizer
        Instance of galore_torch.GaLoreAdamW.

    RuntimeError
        If galore_torch is not installed.
    """
    return _GaLoreAdamW(param_groups, lr=lr, **kwargs)

